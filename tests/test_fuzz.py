"""Differential tests: the compiled IR must agree with eager NumPy.

This is the correctness oracle. If a pass or a dtype rule breaks, these fail.
"""

import random

import numpy as np
import pytest

from nanojit import execute, optimize, trace

BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
}
SCALARS = (0, 1, 2, -1, 3, 0.5, 2.0, -1.5)


def _random_fn(rng: random.Random):
    steps = [
        (rng.choice(list(BINARY)), rng.choice(("y", "scalar")), rng.choice(SCALARS))
        for _ in range(rng.randint(1, 8))
    ]

    def fn(x, y):
        value = x
        for name, source, scalar in steps:
            other = y if source == "y" else scalar
            value = BINARY[name](value, other)
        return value

    return fn


@pytest.mark.parametrize("seed", range(60))
def test_random_elementwise_graphs_match_numpy(seed: int) -> None:
    rng = random.Random(seed)
    x = np.random.default_rng(seed).standard_normal((2, 3)).astype(np.float32)
    y = np.random.default_rng(seed + 1000).standard_normal((3,)).astype(np.float32)

    fn = _random_fn(rng)
    program = trace(fn, x, y)
    expected = fn(x, y)

    for candidate in (program, optimize(program)):
        result = execute(candidate, x, y)
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        np.testing.assert_allclose(result, expected)


def test_weak_scalar_keeps_integer_dtype() -> None:
    x = np.arange(6, dtype=np.int32).reshape(2, 3)

    def fn(x):
        return x * 2 + 1

    result = execute(trace(fn, x), x)
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, fn(x))


def test_matmul_chain_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3)).astype(np.float32)
    w = rng.standard_normal((3, 4)).astype(np.float32)

    def fn(x, w):
        return (x @ w) * 2 + 1

    result = execute(trace(fn, x, w), x, w)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, fn(x, w))
