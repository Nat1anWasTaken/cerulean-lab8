"""
Packed (varlen) causal attention through PyTorch's own torch.nn.attention.varlen, for
GPUs without FlashAttention-3 (Blackwell: GB200, B200).

FA3 is Hopper-only. On Blackwell, PyTorch's varlen_attn dispatches to cuDNN's fused
attention, which measured ~1.9x faster than its FlashAttention-2 fallback for our head
shapes (head_dim 64, GQA) on a GB200. It is a regular PyTorch op with a fake
implementation, so torch.compile traces the whole decoder layer as one graph, unlike the
hub FA3 kernel, which splits every layer into frames.

FlashAttention-4 was tried both ways it plugs in. The transformers hub kernel made a
1B step slower (graph breaks). PyTorch's dispatcher override, which routes varlen_attn
to FA4, ran ~2% faster than cuDNN on synthetic documents but no faster on the training
data, so it isn't worth its pre-release package and prototype API.

Like flash_attention_3, it takes packed documents as one flat sequence plus their
boundaries (cu_seq_lens), so no [T, T] mask is ever built: the trainer flattens each
batch to [1, B*T] the same way for both (see trainer.forward_batch).
"""

import torch
from torch import nn
from torch.nn.attention.varlen import varlen_attn
from transformers import AttentionInterface, PretrainedConfig
from transformers.utils.generic import is_flash_attention_requested

VARLEN_ATTENTION = "varlen"


def varlen_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    cu_seq_lens_q: torch.Tensor,
    cu_seq_lens_k: torch.Tensor,
    max_length_q: int,
    max_length_k: int,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """
    The transformers attention interface: query [1, H, N, D] and key/value [1, H_kv, N,
    D] for N packed positions, attention output [1, N, H, D]. Causal within each
    document [cu_seq_lens[i], cu_seq_lens[i + 1])
    """
    if attention_mask is not None:
        raise ValueError(f"{VARLEN_ATTENTION} takes cu_seq_lens, not an attention mask")
    if dropout != 0.0:
        raise ValueError(f"{VARLEN_ATTENTION} has no attention dropout")
    if query.size(0) != 1:
        raise ValueError(f"{VARLEN_ATTENTION} expects packed inputs of batch size 1")

    # Under autocast, RoPE's fp32 cos/sin promote the bf16 q and k to fp32, and the fused
    # kernels take only bf16/fp16: cast back, as transformers' flash path does
    device_type = query.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        query, key, value = (tensor.to(dtype) for tensor in (query, key, value))

    # [1, H, N, D] -> [N, H, D], the layout varlen_attn takes
    query, key, value = (tensor[0].transpose(0, 1) for tensor in (query, key, value))
    output = varlen_attn(
        query,
        key,
        value,
        cu_seq_lens_q,
        cu_seq_lens_k,
        max_length_q,
        max_length_k,
        scale=scaling,
        # (left, right) = (unbounded, 0): each position sees itself and everything
        # before it in its document, i.e. causal
        window_size=(-1, 0),
        enable_gqa=True,
    )
    # A plain tensor: return_aux, which would add the logsumexp, isn't asked for
    assert isinstance(output, torch.Tensor)
    return output[None], None


# Registering a name with no attention-mask function also tells transformers to build no
# mask for it, as for the flash implementations
AttentionInterface.register(VARLEN_ATTENTION, varlen_attention_forward)


def packed_attention_kwargs(
    position_ids: torch.Tensor, max_length: int, device: torch.device
) -> dict[str, torch.Tensor | int]:
    """
    The document boundaries of a packed [1, N] sequence, as the varlen kernels take
    them: every document starts at position 0, so its starts are where position_ids is
    0, and cu_seq_lens is those starts plus N. max_length bounds a document's length;
    an upper bound is enough, and a constant one avoids a recompile for every batch
    """
    starts = (position_ids[0] == 0).nonzero().flatten()
    end = torch.tensor([position_ids.numel()], device=starts.device)
    cu_seq_lens = torch.cat([starts, end]).to(torch.int32)
    # A host-to-device copy from pageable memory waits for every kernel already queued,
    # non_blocking or not: the CPU could then never run ahead of the GPU, and on several
    # ranks any one rank's slower kernel launches stalled them all at the next all-reduce.
    # From pinned memory the copy is queued like a kernel (the caching host allocator
    # keeps the buffer alive until the copy has run)
    if cu_seq_lens.device.type == "cpu" and device.type == "cuda":
        cu_seq_lens = cu_seq_lens.pin_memory()
    cu_seq_lens = cu_seq_lens.to(device, non_blocking=True)
    return {
        "cu_seq_lens_q": cu_seq_lens,
        "cu_seq_lens_k": cu_seq_lens,
        "max_length_q": max_length,
        "max_length_k": max_length,
    }


def uses_varlen_attention(config: PretrainedConfig) -> bool:
    """
    Whether the model takes packed documents as one flat sequence plus their
    boundaries (FlashAttention or varlen) rather than as rows and a mask
    """
    return (
        is_flash_attention_requested(config)
        or config._attn_implementation == VARLEN_ATTENTION
    )
