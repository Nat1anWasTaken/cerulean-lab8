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

MUP_CONFIG_KEYS = (
    "base_hidden_size",
    "base_intermediate_size",
    "base_num_hidden_layers",
    "embedding_multiplier",
)


class ScalingLlamaConfig(LlamaConfig):
    def __init__(
        self,
        base_hidden_size: int | None = None,
        base_intermediate_size: int | None = None,
        base_num_hidden_layers: int | None = None,
        embedding_multiplier: float = 1.0,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(**kwargs)
        # None means "this model is its own base": every multiplier is 1 and we get plain SP
        self.base_hidden_size = base_hidden_size or self.hidden_size
        self.base_intermediate_size = base_intermediate_size or self.intermediate_size
        self.base_num_hidden_layers = base_num_hidden_layers or self.num_hidden_layers
        self.embedding_multiplier = embedding_multiplier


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
            layer.mlp.down_proj.register_forward_hook(self._scale_branch)

    def _scale_branch(
        self, module: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor:
        return output / self.depth_multiplier

    def initialize_weights(self) -> None:
        # HF's version dispatches every submodel (here self.model, a LlamaModel) to its own
        # generic _init_weights, so ours would only ever see lm_head. Apply ours everywhere
        self.apply(self._init_weights)

        # Every residual branch starts at exactly 0 (as in the CompleteP + Muon reference
        # code), so h_L = embedding at init and the stream carries no depth-dependent noise
        for layer in self.model.layers:
            assert isinstance(layer, LlamaDecoderLayer)
            nn.init.zeros_(layer.self_attn.o_proj.weight)
            nn.init.zeros_(layer.mlp.down_proj.weight)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range

        if module is self.lm_head:
            # tied to the embedding right after init, so its own init never matters
            return
        if isinstance(module, nn.Linear):
            if module.in_features == self.config.hidden_size:
                base_fan_in = self.config.base_hidden_size
            elif module.in_features == self.config.intermediate_size:
                base_fan_in = self.config.base_intermediate_size
            else:
                raise ValueError(f"unexpected fan_in {module.in_features}")
            nn.init.normal_(
                module.weight, std=std * math.sqrt(base_fan_in / module.in_features)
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

    @torch.no_grad()
    def export_plain_llama(self) -> LlamaForCausalLM:
        """
        Fold the muP/CompleteP multipliers into the weights, giving a plain Llama that
        computes the same function, for the HF upload / flock eval
        """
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
