"""Square 2-D float32 matmul across MLX, Metal, Triton, and torch MPS."""

import math
from typing import Any

import mlx.core as mx
import torch

from benchmarks.harness import Case
from metal_kernels.matmul import matmul as metal_matmul
from tritron_kernels.matmul import matmul as triton_matmul

DIMS = (512, 1024, 2048)
SIZES = tuple(n * n for n in DIMS)


class Kernel:
    TITLE = "matmul (float32, N x N)"
    SIZES = SIZES

    def cases(self) -> list[Case]:
        return cases()


def _dim(elements: int) -> int:
    return max(1, round(math.sqrt(elements)))


def _mlx_inputs(elements: int) -> tuple[mx.array, mx.array]:
    n = _dim(elements)
    scale = 1.0 / math.sqrt(n)
    return (
        mx.random.normal((n, n), dtype=mx.float32) * scale,
        mx.random.normal((n, n), dtype=mx.float32) * scale,
    )


def _torch_inputs(elements: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = _dim(elements)
    scale = 1.0 / math.sqrt(n)
    return (
        torch.randn(n, n, device="mps") * scale,
        torch.randn(n, n, device="mps") * scale,
    )


def cases() -> list[Case]:
    def mlx_run(a: Any, b: Any) -> Any:
        out = a @ b
        mx.async_eval(out)
        return out

    def metal_run(a: Any, b: Any) -> Any:
        out = metal_matmul(a, b)
        mx.async_eval(out)
        return out

    def triton_run(a: Any, b: Any) -> Any:
        return triton_matmul(a, b)

    def torch_run(a: Any, b: Any) -> Any:
        return a @ b

    def check_mlx(out: Any, a: Any, b: Any) -> None:
        ref = a @ b
        err = mx.abs(out - ref).max().item()
        scale = max(1.0, mx.abs(ref).max().item())
        assert err / scale < 5e-3, f"mlx matmul rel err {err / scale}"

    def check_torch(out: Any, a: Any, b: Any) -> None:
        ref = a @ b
        err = (out - ref).abs().max().item()
        scale = max(1.0, ref.abs().max().item())
        assert err / scale < 5e-3, f"torch matmul rel err {err / scale}"

    return [
        Case("mlx", _mlx_inputs, mlx_run, mx.synchronize, check_mlx),
        Case("metal", _mlx_inputs, metal_run, mx.synchronize, check_mlx),
        Case("triton", _torch_inputs, triton_run, torch.mps.synchronize, check_torch),
        Case("torch", _torch_inputs, torch_run, torch.mps.synchronize, check_torch),
    ]
