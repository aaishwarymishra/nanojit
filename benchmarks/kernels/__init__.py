"""Benchmark kernels. Each module exports ``OPS``/``cases()`` and ``SIZES``."""

from benchmarks.kernels import binary_ops, flashattention, matmul, softmax

KERNELS = {op: binary_ops.Kernel(op) for op in binary_ops.OPS}
KERNELS["flashattention"] = flashattention.Kernel()
KERNELS["matmul"] = matmul.Kernel()
KERNELS["softmax"] = softmax.Kernel()
