"""2-D float32 FlashAttention across MLX, Metal, Triton, and torch MPS."""

import math
from typing import Any

import mlx.core as mx
import torch

from benchmarks.harness import Case
from metal_kernels.flashattention import flashattention as metal_flashattention
from tritron_kernels.flashattention import flashattention as triton_flashattention

HEAD_DIM = 32
SEQ_LENS = (256, 512, 1024, 2048)
SIZES = tuple(seq * HEAD_DIM for seq in SEQ_LENS)


class Kernel:
    TITLE = f"flashattention (float32, seq x {HEAD_DIM})"
    SIZES = SIZES

    def cases(self) -> list[Case]:
        return cases()


def _seq_len(elements: int) -> int:
    return max(1, round(elements / HEAD_DIM))


def _mlx_inputs(elements: int) -> tuple[mx.array, tuple[mx.array, mx.array]]:
    seq = _seq_len(elements)
    return (
        mx.random.normal((seq, HEAD_DIM), dtype=mx.float32),
        (
            mx.random.normal((seq, HEAD_DIM), dtype=mx.float32),
            mx.random.normal((seq, HEAD_DIM), dtype=mx.float32),
        ),
    )


def _torch_inputs(elements: int) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    seq = _seq_len(elements)
    return (
        torch.randn(seq, HEAD_DIM, device="mps"),
        (
            torch.randn(seq, HEAD_DIM, device="mps"),
            torch.randn(seq, HEAD_DIM, device="mps"),
        ),
    )


def cases() -> list[Case]:
    scale = 1.0 / math.sqrt(HEAD_DIM)

    def mlx_run(q: Any, kv: tuple[Any, Any]) -> Any:
        k, v = kv
        out = mx.fast.scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None], scale=scale
        )[0, 0]
        mx.async_eval(out)
        return out

    def metal_run(q: Any, kv: tuple[Any, Any]) -> Any:
        out = metal_flashattention(q, kv[0], kv[1])
        mx.async_eval(out)
        return out

    def triton_run(q: Any, kv: tuple[Any, Any]) -> Any:
        return triton_flashattention(q, kv[0], kv[1])

    def torch_run(q: Any, kv: tuple[Any, Any]) -> Any:
        return torch.nn.functional.scaled_dot_product_attention(
            q[None], kv[0][None], kv[1][None]
        )[0]

    def check_mlx(out: Any, q: Any, kv: tuple[Any, Any]) -> None:
        k, v = kv
        ref = mx.softmax((q @ k.T) * scale, axis=-1) @ v
        err = mx.abs(out - ref).max().item()
        assert err < 5e-3, f"mlx flashattention err {err}"

    def check_torch(out: Any, q: Any, kv: tuple[Any, Any]) -> None:
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[None], kv[0][None], kv[1][None]
        )[0]
        err = (out - ref).abs().max().item()
        assert err < 5e-3, f"torch flashattention err {err}"

    # 3 reads (Q, K, V) + 1 write (O) in fp32.
    bpe = 16
    return [
        Case("mlx", _mlx_inputs, mlx_run, mx.synchronize, check_mlx, bpe),
        Case("metal", _mlx_inputs, metal_run, mx.synchronize, check_mlx, bpe),
        Case("triton", _torch_inputs, triton_run, torch.mps.synchronize, check_torch, bpe),
        Case("torch", _torch_inputs, torch_run, torch.mps.synchronize, check_torch, bpe),
    ]
