"""Tiled 2-D matmul + softmax in Triton (triton-msl Metal backend)."""

import torch
import triton
import triton.language as tl

try:
    from _compat import prepare_metal_backend
except ImportError:
    from ._compat import prepare_metal_backend

prepare_metal_backend()


@triton.jit()
def flashattention_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n,
    k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * k + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * n + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, k, BLOCK_K):
        k_mask = (k_start + offs_k) < k
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < m) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < n), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * n

    acc = tl.where(offs_n[None, :] < n, acc, -float("inf"))
    row_max = tl.max(acc, axis=1)[:, None]
    exp_acc = tl.exp(acc - row_max)
    acc = exp_acc / tl.sum(exp_acc, axis=1)[:, None]

    c_ptrs = c_ptr + offs_m[:, None] * n + offs_n[None, :]
    c_mask = (offs_m[:, None] < m) & (offs_n[None, :] < n)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def flashattention(
    a: torch.Tensor,
    b: torch.Tensor,
    block_m: int = 32,
    block_k: int = 32,
) -> torch.Tensor:
    """Compute ``softmax(a @ b, dim=-1)`` for 2-D tensors using a tiled Triton kernel."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(
            f"Incompatible shapes for flashattention: {tuple(a.shape)} and {tuple(b.shape)}."
        )
    if a.dtype != b.dtype:
        raise ValueError(f"Mismatched dtypes: {a.dtype} and {b.dtype}.")

    a, b = a.contiguous(), b.contiguous()
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if m == 0 or n == 0:
        return out

    # ponytail: single tile over n via next_power_of_2; tile n in two passes if n exceeds SRAM.
    block_n = max(16, triton.next_power_of_2(n))
    grid = (triton.cdiv(m, block_m),)
    flashattention_kernel[grid](
        a, b, out, m, n, k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k
    )
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for shape_a, shape_b in [
        ((64, 64), (64, 64)),
        ((33, 77), (77, 19)),
        ((1, 5), (5, 1)),
    ]:
        a = torch.randn(*shape_a, device="mps", dtype=torch.float32)
        b = torch.randn(*shape_b, device="mps", dtype=torch.float32)
        ref = torch.softmax(a @ b, dim=-1)
        err = (flashattention(a, b) - ref).abs().max().item()
        assert err < 1e-4, f"{shape_a} @ {shape_b} err={err}"
        print(f"{shape_a} @ {shape_b} fp32 max err: {err:.2e}")

    a16 = torch.randn(48, 37, device="mps", dtype=torch.float16)
    b16 = torch.randn(37, 29, device="mps", dtype=torch.float16)
    ref16 = torch.softmax(a16 @ b16, dim=-1)
    err16 = (flashattention(a16, b16) - ref16).abs().max().item()
    assert err16 < 5e-2, f"fp16 err={err16}"
    print(f"float16 max err: {err16:.2e}")
