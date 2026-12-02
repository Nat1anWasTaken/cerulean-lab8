"""
Cross entropy over a chunk of logits, and its gradient, in one Triton kernel that
writes the gradient over the logits in place.

The fused lm_head + loss (src/loss.py) materializes one chunk of logits [C, V] at a time.
After the lm_head matmul, everything up to the gradient matmuls is memory-bound: read
the bf16 logits to get each row's logsumexp, read them again for softmax - onehot, write
that gradient. With V = 128k that is ~0.8 GB per 1k rows, and at 150M it was the largest
non-matmul kernel of a step: torch.compile's version of it ran at under half the GPU's
memory bandwidth.

This kernel does the minimum, two reads and one write per logit: one program per row,
an online (running max) logsumexp over the row in blocks, then a second pass that
overwrites each logit with its gradient. Overwriting saves a [C, V] allocation, and the
logits aren't needed once their gradient exists.
"""

# Triton kernel conventions: pointer and size arguments are untyped (Triton specializes on
# them itself) and compile-time constants are UPPER_CASE tl.constexpr
# ruff: noqa: ANN001, N803

import torch
import triton
import triton.language as tl
from torch import Tensor

# Fixed rather than autotuned: autotuning runs the kernel once per candidate, which
# overwrites the logits, so it would have to keep a copy of a whole [C, V] chunk (4 GB at
# 16k rows) the first time. Of 16 configs swept on a GB200 at V = 128k this was the
# fastest, with and without the gradient pass: ~1.9 ms per 16k rows, 6.5 TB/s, about
# what a plain copy reaches
BLOCK = 4096
NUM_WARPS = 4


@triton.jit
def _cross_entropy_kernel(
    logits_ptr,
    labels_ptr,
    loss_ptr,
    logsumexp_ptr,
    max_ptr,
    row_stride,
    vocab_size,
    ignore_index,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_logits = logits_ptr + row * row_stride
    label = tl.load(labels_ptr + row)

    # Pass 1: running max m and sum s of exp(x - m), rescaled whenever m grows
    running_max = -float("inf")
    running_sum = 0.0
    for start in range(0, vocab_size, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        x = tl.load(
            row_logits + columns, mask=columns < vocab_size, other=-float("inf")
        ).to(tl.float32)
        new_max = tl.maximum(running_max, tl.max(x, axis=0))
        running_sum = running_sum * tl.exp(running_max - new_max) + tl.sum(
            tl.exp(x - new_max), axis=0
        )
        running_max = new_max
    logsumexp = running_max + tl.log(running_sum)

    scored = label != ignore_index
    target = tl.load(row_logits + tl.where(scored, label, 0)).to(tl.float32)
    tl.store(loss_ptr + row, tl.where(scored, logsumexp - target, 0.0))
    tl.store(logsumexp_ptr + row, logsumexp)
    tl.store(max_ptr + row, running_max)

    if COMPUTE_GRAD:
        # Pass 2: d(logsumexp - x_label)/dx = softmax(x) - onehot(label), 0 on rows
        # with no target, written over the logits in their own dtype
        for start in range(0, vocab_size, BLOCK):
            columns = start + tl.arange(0, BLOCK)
            in_row = columns < vocab_size
            x = tl.load(row_logits + columns, mask=in_row).to(tl.float32)
            grad = tl.exp(x - logsumexp) - tl.where(columns == label, 1.0, 0.0)
            grad = tl.where(scored, grad, 0.0)
            tl.store(
                row_logits + columns,
                grad.to(logits_ptr.dtype.element_ty),
                mask=in_row,
            )


def cross_entropy_(
    logits: Tensor, labels: Tensor, ignore_index: int, compute_grad: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Per row loss, logsumexp and max logit of logits [C, V] (fp32 math, any float
    input dtype) against labels [C], rows labeled ignore_index scoring 0. With
    compute_grad, logits is overwritten with the gradient of the summed loss w.r.t.
    it, in its own dtype
    """
    if logits.stride(-1) != 1:
        raise ValueError("logits must be contiguous along the vocabulary")

    rows, vocab_size = logits.shape
    loss, logsumexp, row_max = (
        torch.empty(rows, device=logits.device, dtype=torch.float32) for _ in range(3)
    )
    # A Triton launch: ty reads the kernel's Python signature, where the constexprs are
    # typed tl.constexpr and launch options like num_warps don't exist
    _cross_entropy_kernel[(rows,)](
        logits,
        labels,
        loss,
        logsumexp,
        row_max,
        logits.stride(0),
        vocab_size,
        ignore_index,
        COMPUTE_GRAD=compute_grad,  # ty: ignore[invalid-argument-type]
        BLOCK=BLOCK,  # ty: ignore[invalid-argument-type]
        num_warps=NUM_WARPS,  # ty: ignore[unknown-argument]
    )
    return loss, logsumexp, row_max
