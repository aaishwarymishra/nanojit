"""Prebuilt kernels the optimizer can dispatch fused subgraphs to.

Kernels are keyed by the IR op they implement. The reference kernel below
evaluates a fused tree of elementwise ops on NumPy; a Triton or Metal target
can register the same key with its own implementation.
"""

from collections.abc import Callable, Mapping
from typing import Any

from nanojit.ops import OPS

# A chain is a register name (leaf) or (op, lhs, rhs) with chains underneath.
type Chain = str | tuple[str, Chain, Chain]


def fused_elementwise(chain: Chain, env: Mapping[str, Any]) -> Any:
    """Evaluate an elementwise chain built by the ``fuse`` pass."""
    if isinstance(chain, str):
        return env[chain]
    op, lhs, rhs = chain
    return OPS[op](fused_elementwise(lhs, env), fused_elementwise(rhs, env))


KERNELS: dict[str, Callable[[Chain, Mapping[str, Any]], Any]] = {
    "fused_elementwise": fused_elementwise,
}
