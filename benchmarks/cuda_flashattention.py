"""CUDA: the project's Triton FlashAttention vs torch SDPA.

The Metal benchmark in ``benchmarks/kernels/flashattention.py`` needs MLX, so it
cannot run on a CUDA box. This is the same comparison with torch-only inputs:

    python benchmarks/cuda_flashattention.py
    python benchmarks/cuda_flashattention.py --head-dims 32,64,128 --dtypes fp16,fp32
    python benchmarks/cuda_flashattention.py --seq-lens 512,1024,2048,4096

Timing is ``triton.testing.do_bench`` (CUDA events + L2 flush), median ms.
TFLOP/s counts the two matmuls only: ``4 * seq^2 * head_dim``.
"""

from __future__ import annotations

import argparse
import math

import torch
import triton
import triton.testing as tt

from tritron_kernels.flashattention import flashattention

# (BLOCK_Q, BLOCK_KV) candidates for the Triton kernel. The shipped default is
# 32x32 (the Metal threadgroup limit); CUDA can use bigger tiles.
BLOCKS = [(32, 32), (64, 32), (64, 64), (128, 64), (128, 128)]


def _make(seq: int, head_dim: int, dtype: torch.dtype, device: str):
    return tuple(
        torch.randn(seq, head_dim, device=device, dtype=dtype) for _ in range(3)
    )


def _ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
    """fp32 reference, independent of the input dtype."""
    scores = (q.float() @ k.float().transpose(-1, -2)) * scale
    return torch.softmax(scores, dim=-1) @ v.float()


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backend):
    from torch.nn.attention import sdpa_kernel

    with sdpa_kernel(backend):
        return torch.nn.functional.scaled_dot_product_attention(
            q[None], k[None], v[None]
        )[0]


def _eager(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
    return torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1) @ v


def _bench(fn, warmup: float = 50, rep: float = 200) -> float:
    return tt.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")


def _tflops(seq: int, head_dim: int, ms: float) -> float:
    return 4 * seq * seq * head_dim / (ms * 1e-3) / 1e12


def _fmt(ms: float) -> str:
    return f"{ms:.4f}" if ms < 1 else f"{ms:.3f}"


def _backend_for(dtype: torch.dtype):
    from torch.nn.attention import SDPBackend

    if dtype in (torch.float16, torch.bfloat16):
        return SDPBackend.FLASH_ATTENTION
    return SDPBackend.EFFICIENT_ATTENTION


def run(seq: int, head_dim: int, dtype: torch.dtype, sweep: bool) -> list[str]:
    device = "cuda"
    q, k, v = _make(seq, head_dim, dtype, device)
    scale = 1.0 / math.sqrt(head_dim)
    ref = _ref(q, k, v, scale)

    # Triton: pick the fastest tile if asked, else the shipped 32x32.
    configs = BLOCKS if sweep else [(32, 32)]
    results = []
    for bq, bkv in configs:
        try:
            ms = _bench(lambda bq=bq, bkv=bkv: flashattention(q, k, v, bq, bkv))
        except Exception as exc:
            if "OutOfResources" not in type(exc).__name__:
                raise
            continue  # tile too big for this head_dim; try the next one
        results.append((ms, bq, bkv))
    if not results:
        raise RuntimeError(f"every tile OOMs at head_dim={head_dim}")
    tri_ms, bq, bkv = min(results)
    tri_err = (flashattention(q, k, v, bq, bkv).float() - ref).abs().max().item()

    # torch SDPA with the strongest available backend for this dtype.
    backend = _backend_for(dtype)
    sdpa_ms = _bench(lambda: _sdpa(q, k, v, backend))
    eager_ms = _bench(lambda: _eager(q, k, v, scale))

    rows = []
    for name, ms, err in [
        (f"triton {bq}x{bkv}", tri_ms, tri_err),
        (f"torch sdpa ({backend.name.lower()})", sdpa_ms, None),
        ("torch eager", eager_ms, None),
    ]:
        speedup = sdpa_ms / ms
        err_s = "—" if err is None else f"{err:.2e}"
        rows.append(
            f"| {str(dtype).replace('torch.', '')} | {head_dim} | {seq:,} "
            f"| `{name}` | {_fmt(ms)} | {_tflops(seq, head_dim, ms):.1f} "
            f"| {speedup:.2f}x | {err_s} |"
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq-lens", default="256,512,1024,2048,4096")
    ap.add_argument("--head-dims", default="32,64,128")
    ap.add_argument("--dtypes", default="fp16,fp32")
    ap.add_argument(
        "--no-sweep",
        action="store_true",
        help="only time the shipped 32x32 tile instead of the best of "
        + ", ".join(f"{a}x{b}" for a, b in BLOCKS),
    )
    args = ap.parse_args()

    seq_lens = [int(s) for s in args.seq_lens.split(",") if s]
    head_dims = [int(s) for s in args.head_dims.split(",") if s]
    dtypes = [
        {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[d]
        for d in args.dtypes.split(",")
        if d
    ]

    name = torch.cuda.get_device_name()
    cap = torch.cuda.get_device_capability()
    print(f"\nGPU: {name} (sm_{cap[0]}{cap[1]})")
    print(
        f"torch {torch.__version__} (cuda {torch.version.cuda}), triton {triton.__version__}"
    )
    print(f"sweep: {'off' if args.no_sweep else 'on'}\n")

    print(
        "| dtype | head_dim | seq | backend | median ms | TFLOP/s | vs sdpa | max err |"
    )
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    for dtype in dtypes:
        for head_dim in head_dims:
            for seq in seq_lens:
                for line in run(seq, head_dim, dtype, not args.no_sweep):
                    print(line)
    print()


if __name__ == "__main__":
    main()
