"""
Model FLOPs per trained token and the accelerator's peak, for the train/mfu metric.

MFU (model FLOPs utilization, PaLM appendix B) = achieved model FLOPs per second / peak.
"Model FLOPs" counts only the math the architecture requires, not recomputation, so it
compares implementations fairly: a faster kernel raises MFU, recomputing activations
does not.
"""

import torch
from transformers import LlamaConfig

from .aoe import low_rank_dim

# Dense (no sparsity) BF16 tensor core peak per GPU, from NVIDIA's datasheets. Matched
# against torch.cuda.get_device_name() by substring, so "NVIDIA H200" matches "H200"
# Matched by substring of the device name, longest key first, so the PCIe/NVL cards
# (lower clocks and power) are told apart from the SXM ones ("NVIDIA H100 80GB HBM3")
PEAK_BF16_FLOPS = {
    "GB200": 2.5e15,
    "B200": 2.25e15,
    "H200 NVL": 835.5e12,
    "H200": 989e12,
    "H100 NVL": 835.5e12,
    "H100 PCIe": 756e12,
    "H100": 989e12,
}


def active_parameters(config: LlamaConfig) -> int:
    """
    The weights one token's forward pass uses in a matmul, Lab 8's "active" parameters
    (LAB.md): every attention matrix, the MoE routers, the routed experts a token goes
    through (num_experts_per_tok of them) and the shared experts, or the dense MLP, and
    the lm_head. The embedding lookup is no matmul, but the tied embedding is also the
    lm_head, so it counts once; RMSNorm gains are elementwise and don't.

    A router whose number of experts per token varies counts num_experts_per_tok, its
    target; check its measured train/moe/experts_per_token against that.

    R2 (Autonomy-of-Experts, src/aoe.py) has no router; instead every token runs all
    num_experts experts' low-rank gate_down [d -> r], so all of them are active, and
    each selected expert has gate_proj [r -> f], up_proj and down_proj
    """
    d = config.hidden_size
    head_dim = d // config.num_attention_heads
    # No num_key_value_heads means plain multi-head attention, as in LlamaConfig
    kv_dim = head_dim * (config.num_key_value_heads or config.num_attention_heads)
    vocab = config.vocab_size
    assert vocab is not None, "set in every Llama config"

    # q and o are d x d, k and v are d x kv_dim, gate/up/down are d x f each
    attention = 2 * d * d + 2 * d * kv_dim
    num_experts = getattr(config, "num_experts", 0)
    rank = low_rank_dim(config)
    if num_experts > 0 and rank is not None:
        f = config.moe_intermediate_size
        routed = config.num_experts_per_tok * (rank * f + 2 * d * f)
        shared = config.num_shared_experts * 3 * d * f
        feed_forward = num_experts * d * rank + routed + shared
    elif num_experts > 0:
        expert = 3 * d * config.moe_intermediate_size
        experts = config.num_experts_per_tok + config.num_shared_experts
        feed_forward = d * num_experts + experts * expert
    else:
        intermediate = config.intermediate_size
        assert intermediate is not None, "set in every Llama config"
        feed_forward = 3 * d * intermediate

    return config.num_hidden_layers * (attention + feed_forward) + d * vocab


def training_flops_per_token(config: LlamaConfig, seq_len: int) -> float:
    """
    Forward + backward FLOPs per token of a Llama decoder with GQA and SwiGLU (dense, or
    MoE with its active experts), plus its lm_head: tied or not, the lm_head matmul runs,
    while the embedding lookup costs no FLOPs. A matmul with P weights costs 2P FLOPs per
    token forward and 4P backward, over the active_parameters.

    Attention scores and the weighted sum cost 4 * seq_len * d per token and layer
    forward over all keys; causal masking halves that, and backward doubles it, so
    6 * L * d * seq_len in total. This counts the full causal window of a seq_len row
    even when packing masks attention at document boundaries, as is conventional, so
    MFU stays comparable across data with different document lengths.

    A MoE's dispatch (sort, gather, combine) does no matmul and isn't counted, as
    model FLOPs leave out everything but the architecture's math
    """
    attention_scores = 6 * config.num_hidden_layers * config.hidden_size * seq_len
    return 6 * active_parameters(config) + attention_scores


def peak_flops(device: torch.device) -> float | None:
    """BF16 dense peak per GPU, or None for a device this table doesn't know"""
    if device.type != "cuda":
        return None

    name = torch.cuda.get_device_name(device)
    # Longest key first, so "GB200" wins over "B200"
    for key in sorted(PEAK_BF16_FLOPS, key=len, reverse=True):
        if key in name:
            return PEAK_BF16_FLOPS[key]

    return None
