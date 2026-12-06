"""Tiled 2-D FlashAttention in Triton (triton-msl Metal backend)."""

import math

import torch
import triton
import triton.language as tl

try:
    from _compat import prepare_metal_backend
except ImportError:
    from ._compat import prepare_metal_backend

prepare_metal_backend()


@triton.jit(do_not_specialize=["seq_len"])
def flashattention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    seq_len,
    head_dim,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    q_rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    kv_tile = tl.arange(0, BLOCK_KV)
    d_cols = tl.arange(0, BLOCK_D)

    q_valid = q_rows[:, None] < seq_len
    q = tl.load(
        q_ptr + q_rows[:, None] * head_dim + d_cols[None, :],
        mask=q_valid,
        other=0.0,
    )
    q = (q * scale).to(q_ptr.dtype.element_ty)

    running_max = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    output = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

    for kv_start in range(0, seq_len, BLOCK_KV):
        kv_rows = kv_start + kv_tile
        k_t = tl.load(
            k_ptr + d_cols[:, None] + kv_rows[None, :] * head_dim,
            mask=kv_rows[None, :] < seq_len,
            other=0.0,
        )
        v = tl.load(
            v_ptr + kv_rows[:, None] * head_dim + d_cols[None, :],
            mask=kv_rows[:, None] < seq_len,
            other=0.0,
        )

        scores = tl.where(
            kv_rows[None, :] < seq_len, tl.dot(q, k_t), -float("inf")
        )
        new_max = tl.maximum(running_max, tl.max(scores, axis=1))
        rescale = tl.exp(running_max - new_max)
        weights = tl.exp(scores - new_max[:, None])

        running_sum = running_sum * rescale + tl.sum(weights, axis=1)
        output = tl.dot(weights.to(v.dtype), v, output * rescale[:, None])
        running_max = new_max

    output = output / running_sum[:, None]
    tl.store(
        out_ptr + q_rows[:, None] * head_dim + d_cols[None, :],
        output.to(out_ptr.dtype.element_ty),
        mask=q_valid,
    )


def flashattention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 32,
    block_kv: int = 32,
) -> torch.Tensor:
    """Compute ``softmax((q @ k.T) / sqrt(head_dim)) @ v`` for 2-D self-attention tensors."""
    # ponytail: assumes q, k, v share shape (seq_len, head_dim); add separate seq_q/seq_kv for cross-attention.
    if q.ndim != 2 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"Expected matching 2-D shapes for q, k, v, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}."
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"Mismatched dtypes: {q.dtype}, {k.dtype}, {v.dtype}.")

    seq_len, head_dim = q.shape
    if seq_len == 0 or head_dim == 0:
        return torch.empty_like(q)

    # ponytail: generic triton-msl path hits the 32 KB threadgroup limit at BLOCK_D=64;
    # upgrade to triton-msl's 4-D (Z, H, N_CTX, head_dim) template ABI for head_dim >= 64.
    block_d = 32
    if head_dim > block_d:
        raise ValueError(
            f"head_dim > {block_d} is not supported on this Metal path (got {head_dim})."
        )

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if head_dim < block_d:
        pad = (0, block_d - head_dim)
        q, k, v = (torch.nn.functional.pad(t, pad) for t in (q, k, v))

    out = torch.empty((seq_len, block_d), device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(seq_len, block_q),)
    flashattention_kernel[grid](
        q,
        k,
        v,
        out,
        seq_len,
        block_d,
        1.0 / math.sqrt(head_dim),
        BLOCK_Q=block_q,
        BLOCK_KV=block_kv,
        BLOCK_D=block_d,
    )
    return out[:, :head_dim]


if __name__ == "__main__":
    torch.manual_seed(0)
    for seq_len, head_dim in [(64, 32), (33, 19), (1, 5)]:
        q = torch.randn(seq_len, head_dim, device="mps", dtype=torch.float32)
        k = torch.randn(seq_len, head_dim, device="mps", dtype=torch.float32)
        v = torch.randn(seq_len, head_dim, device="mps", dtype=torch.float32)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[None], k[None], v[None]
        )[0]
        err = (flashattention(q, k, v) - ref).abs().max().item()
        assert err < 1e-4, f"({seq_len}, {head_dim}) err={err}"
        print(f"({seq_len}, {head_dim}) fp32 max err: {err:.2e}")

    q16 = torch.randn(65, 29, device="mps", dtype=torch.float16)
    k16 = torch.randn(65, 29, device="mps", dtype=torch.float16)
    v16 = torch.randn(65, 29, device="mps", dtype=torch.float16)
    ref16 = torch.nn.functional.scaled_dot_product_attention(
        q16[None], k16[None], v16[None]
    )[0]
    err16 = (flashattention(q16, k16, v16) - ref16).abs().max().item()
    assert err16 < 5e-2, f"fp16 err={err16}"
    print(f"float16 max err: {err16:.2e}")
