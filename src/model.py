import math
from typing import Any, cast

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

from .aoe import low_rank_dim
from .moe import MoEFeedForward, Router, build_moe_block

MUP_CONFIG_KEYS = (
    "base_hidden_size",
    "base_intermediate_size",
    "base_num_hidden_layers",
    "base_moe_intermediate_size",
    "embedding_multiplier",
)


class ScalingLlamaConfig(LlamaConfig):
    def __init__(
        self,
        base_hidden_size: int | None = None,
        base_intermediate_size: int | None = None,
        base_num_hidden_layers: int | None = None,
        embedding_multiplier: float = 1.0,
        num_experts: int = 0,
        num_experts_per_tok: int = 0,
        num_shared_experts: int = 0,
        moe_intermediate_size: int = 0,
        base_moe_intermediate_size: int | None = None,
        router: str = "softmax_topk",
        router_options: dict[str, Any] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(**kwargs)
        # None means "this model is its own base": every multiplier is 1 and we get plain SP
        self.base_hidden_size = base_hidden_size or self.hidden_size
        self.base_intermediate_size = base_intermediate_size or self.intermediate_size
        self.base_num_hidden_layers = base_num_hidden_layers or self.num_hidden_layers
        self.embedding_multiplier = embedding_multiplier

        # Mixture of experts (src/moe.py). num_experts = 0 is the dense model; above 0,
        # every decoder layer's MLP is a MoEFeedForward and intermediate_size goes
        # unused. num_experts_per_tok is the number of routed experts a token is meant
        # to use: top-k routers take it as k, others read it as their target
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.base_moe_intermediate_size = (
            base_moe_intermediate_size or moe_intermediate_size
        )
        self.router = router
        self.router_options = router_options or {}
        if self.num_experts > 0:
            if not 0 < self.num_experts_per_tok <= self.num_experts:
                raise ValueError(
                    f"num_experts_per_tok {self.num_experts_per_tok} must be in "
                    f"1..num_experts ({self.num_experts})"
                )
            if self.moe_intermediate_size <= 0:
                raise ValueError("a MoE model needs moe_intermediate_size > 0")

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    def base_fan_in(self, fan_in: int) -> int:
        """
        The base model's fan_in for a hidden matrix of this fan_in, for the muP init
        and Muon's weight decay. Matrices are told apart by fan_in alone, so two kinds
        of matrix with the same fan_in must also share their base fan_in
        """
        pairs = [(self.hidden_size, self.base_hidden_size)]
        if self.is_moe:
            pairs.append((self.moe_intermediate_size, self.base_moe_intermediate_size))
            # R2's low-rank expert gates (src/aoe.py): fan_in r has no width to
            # transfer from, so it is its own base
            rank = low_rank_dim(self)
            if rank is not None:
                pairs.append((rank, rank))
            if self.num_shared_experts > 0:
                pairs.append(
                    (
                        self.num_shared_experts * self.moe_intermediate_size,
                        self.num_shared_experts * self.base_moe_intermediate_size,
                    )
                )
        else:
            pairs.append((self.intermediate_size, self.base_intermediate_size))

        bases = {base for size, base in pairs if size == fan_in}
        if not bases:
            raise ValueError(f"unexpected fan_in {fan_in}")
        if len(bases) > 1:
            raise ValueError(
                f"fan_in {fan_in} is shared by matrices with different base fan_ins "
                f"{sorted(bases)}; give them different sizes"
            )
        return bases.pop()


class TableRotaryEmbedding(LlamaRotaryEmbedding):
    """
    LlamaRotaryEmbedding with cos and sin looked up in a table of every position, built
    once, instead of computed on every forward.

    Under torch.compile, the computed version doesn't stay a separate [T, head_dim]
    tensor: inductor inlines the cos and sin into each layer's RoPE kernel, forward and
    backward, which then evaluates them once per head for every (position, dim), e.g.
    28x over for q at 1B. That made RoPE's kernels compute-bound, several times slower
    than reading q and k. A table lookup is a load that stays in cache.

    The table holds exactly what LlamaRotaryEmbedding.forward returns for positions
    0 .. max_position_embeddings - 1 (in fp32), so the model computes the same function
    for those. A position past them indexes out of bounds (a device-side assert on
    CUDA), where the computed version would extrapolate; train.py sets
    max_position_embeddings to seq_len, which packed rows and eval windows never exceed.
    Only the default rope type: the others rescale inv_freq as positions grow
    """

    def __init__(self, config: LlamaConfig) -> None:
        if (config.rope_parameters or {}).get("rope_type", "default") != "default":
            raise ValueError("TableRotaryEmbedding supports only the default rope type")
        super().__init__(config)
        positions = torch.arange(config.max_position_embeddings)[None]
        cos, sin = super().forward(torch.empty((), dtype=torch.float32), positions)
        # Not persistent: rebuilt from the config, never saved in checkpoints
        self.cos_table = nn.Buffer(cos[0], persistent=False)
        self.sin_table = nn.Buffer(sin[0], persistent=False)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [B, T] positions -> [B, T, head_dim], as LlamaRotaryEmbedding returns them
        return (
            self.cos_table[position_ids].to(x.dtype),
            self.sin_table[position_ids].to(x.dtype),
        )


class MoEDecoderLayer(LlamaDecoderLayer):
    """
    A Llama decoder layer whose MLP is a MoEFeedForward. Its forward is
    LlamaDecoderLayer's, except that it takes the batch's token ids (routing_input_ids,
    which LlamaModel passes to every layer with its other keyword arguments) and hands
    them to the MoE block for its router, instead of passing them on to attention
    """

    def __init__(self, config: ScalingLlamaConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        # HF types the attribute as LlamaMLP; any [B, T, d] -> [B, T, d] block works
        self.mlp = build_moe_block(config, layer_idx)  # ty: ignore[invalid-assignment]

    def forward(  # ty: ignore[invalid-method-override]
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,  # noqa: ANN401
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        routing_input_ids: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, routing_input_ids)
        return residual + hidden_states


class LlamaCausalLM(LlamaForCausalLM):
    config_class = ScalingLlamaConfig

    def __init__(self, config: ScalingLlamaConfig) -> None:
        # muP width multiplier m_d and CompleteP depth multiplier m_L, both 1 at the base
        self.width_multiplier = config.hidden_size / config.base_hidden_size
        self.depth_multiplier = config.num_hidden_layers / config.base_num_hidden_layers

        super().__init__(config)
        self.model.rotary_emb = TableRotaryEmbedding(config)

        for layer in self.model.layers:
            assert isinstance(layer, LlamaDecoderLayer)
            layer.self_attn.o_proj.register_forward_hook(self._scale_branch)
            # A MoE block's output is the sum over its routed and shared experts, so the
            # hook goes on the whole block; a dense MLP's output is its down_proj's
            mlp_output = (
                layer.mlp
                if isinstance(layer.mlp, MoEFeedForward)
                else layer.mlp.down_proj
            )
            mlp_output.register_forward_hook(self._scale_branch)

        # Not registered as submodules (a plain list), only for after_optimizer_step
        self._routers = [m for m in self.modules() if isinstance(m, Router)]

    def post_init(self) -> None:
        # HF builds every decoder layer with a dense LlamaMLP, then calls post_init at
        # the end of LlamaForCausalLM.__init__, which initializes the weights. A MoE
        # model swaps in its MoE blocks first, so they are initialized like the rest
        # and no dense MLP it never uses goes through our init
        config = cast(ScalingLlamaConfig, self.config)
        if config.is_moe:
            for index in range(len(self.model.layers)):
                self.model.layers[index] = MoEDecoderLayer(config, index)
        super().post_init()

    def _scale_branch(
        self, module: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor:
        return output / self.depth_multiplier

    def initialize_weights(self) -> None:
        # HF's version dispatches every submodel (here self.model, a LlamaModel) to its own
        # generic _init_weights, so ours would only ever see lm_head. Apply ours everywhere
        self.apply(self._init_weights)
        self._zero_residual_branches()

    @torch.no_grad()
    def _zero_residual_branches(self) -> None:
        # Every residual branch starts at exactly 0 (as in the CompleteP + Muon reference
        # code), so h_L = embedding at init and the stream carries no depth-dependent noise.
        # In a MoE block, every expert's down_proj, routed and shared
        for layer in self.model.layers:
            assert isinstance(layer, LlamaDecoderLayer)
            nn.init.zeros_(layer.self_attn.o_proj.weight)
            for name, module in layer.mlp.named_modules():
                if name == "down_proj" or name.endswith(".down_proj"):
                    nn.init.zeros_(module.weight)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range

        if module is self.lm_head:
            # tied to the embedding right after init, so its own init never matters
            return
        if isinstance(module, nn.Linear):
            base_fan_in = self.config.base_fan_in(module.in_features)
            # A module may set its own init std (R2's low-rank gate_proj, src/aoe.py)
            module_std = getattr(module, "init_std", None)
            nn.init.normal_(
                module.weight,
                std=module_std
                if module_std is not None
                else std * math.sqrt(base_fan_in / module.in_features),
            )
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
        elif isinstance(module, LlamaRMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool | None = False,
        return_logits: bool = True,
        **kwargs: Any,  # noqa: ANN401
    ) -> CausalLMOutputWithPast | BaseModelOutputWithPast:
        # alpha_emb: a tunable constant on the input side (Cerebras 10, MiniCPM 12). Passing
        # inputs_embeds makes HF skip its own embedding lookup
        inputs_embeds = (
            self.model.embed_tokens(input_ids) * self.config.embedding_multiplier
        )
        if self.config.is_moe:
            # For the routers, through LlamaModel's keyword arguments to every layer
            kwargs["routing_input_ids"] = input_ids
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )
        # muP readout: logits scaled by 1/m_d, applied in the forward pass rather than the
        # weight, since the weight is the tied embedding. lm_head is linear with no bias, so
        # we scale its [B,T,d] input instead of the [B,T,V] logits; the division then fuses
        # into the final RMSNorm kernel instead of costing an extra pass over the logits
        readout_hidden = outputs.last_hidden_state / self.width_multiplier
        if not return_logits:
            # Training and eval stop here: LinearCrossEntropySum applies lm_head.weight
            # chunk by chunk, so the full [B,T,V] logits are never materialized
            return BaseModelOutputWithPast(last_hidden_state=readout_hidden)
        return CausalLMOutputWithPast(logits=self.lm_head(readout_hidden))

    def after_optimizer_step(self) -> None:
        """
        Called by the trainer on every rank after each optimizer step: routers update
        their non-gradient state (src/moe.py, Router.after_optimizer_step)
        """
        for router in self._routers:
            router.after_optimizer_step()

    @torch.no_grad()
    def export_plain_llama(self) -> LlamaForCausalLM:
        """
        Fold the muP/CompleteP multipliers into the weights, giving a plain Llama that
        computes the same function, for the HF upload / flock eval
        """
        if self.config.is_moe:
            raise NotImplementedError("a MoE model has no plain Llama equivalent")
        plain_config = LlamaConfig(
            **{
                k: v
                for k, v in self.config.to_dict().items()
                if k not in MUP_CONFIG_KEYS
            }
        )
        plain = LlamaForCausalLM(plain_config)
        plain.load_state_dict(self.state_dict())

        # The branches are linear with no bias, so 1/m_L folds into their last weight
        for layer in plain.model.layers:
            layer = cast(LlamaDecoderLayer, layer)
            layer.self_attn.o_proj.weight.div_(self.depth_multiplier)
            layer.mlp.down_proj.weight.div_(self.depth_multiplier)

        # The embedding is tied, so alpha_emb scaled into it also scales the logits by
        # alpha_emb. Both that and the 1/m_d readout fold into the final RMSNorm gain
        alpha = self.config.embedding_multiplier
        plain.model.embed_tokens.weight.mul_(alpha)
        plain.model.norm.weight.div_(self.width_multiplier * alpha)
        return plain
