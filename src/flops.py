"""
Model FLOPs per trained token and the accelerator's peak, for the train/mfu metric.

MFU (model FLOPs utilization, PaLM appendix B) = achieved model FLOPs per second / peak.
"Model FLOPs" counts only the math the architecture requires, not recomputation, so it
compares implementations fairly: a faster kernel raises MFU, recomputing activations
does not.
"""

import torch
from transformers import LlamaConfig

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


def training_flops_per_token(config: LlamaConfig, seq_len: int) -> float:
    """
    Forward + backward FLOPs per token of a Llama decoder with GQA and SwiGLU, plus its
    lm_head: tied or not, the lm_head matmul runs, while the embedding lookup costs no
    FLOPs. A matmul with P weights costs 2P FLOPs per token forward and 4P backward.

    Attention scores and the weighted sum cost 4 * seq_len * d per token and layer
    forward over all keys; causal masking halves that, and backward doubles it, so
    6 * L * d * seq_len in total. This counts the full causal window of a seq_len row
    even when packing masks attention at document boundaries, as is conventional, so
    MFU stays comparable across data with different document lengths
    """
    d = config.hidden_size
    head_dim = d // config.num_attention_heads
    # No num_key_value_heads means plain multi-head attention, as in LlamaConfig
    kv_dim = head_dim * (config.num_key_value_heads or config.num_attention_heads)
    layers = config.num_hidden_layers

    intermediate, vocab = config.intermediate_size, config.vocab_size
    assert intermediate is not None and vocab is not None, "set in every Llama config"
    # q and o are d x d, k and v are d x kv_dim, gate/up/down are d x f
    layer_weights = 2 * d * d + 2 * d * kv_dim + 3 * d * intermediate
    matmul_weights = layers * layer_weights + d * vocab

    return 6 * matmul_weights + 6 * layers * d * seq_len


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
