from .backend import compile, execute
from .compiler import (
    Expr,
    Instruction,
    Program,
    TensorSpec,
    lower_to_ir,
    trace,
)
from .passes import constant_fold, cse, dce, fuse, optimize, verify

__all__ = [
    "Expr",
    "Instruction",
    "Program",
    "TensorSpec",
    "compile",
    "constant_fold",
    "cse",
    "dce",
    "execute",
    "fuse",
    "lower_to_ir",
    "optimize",
    "trace",
    "verify",
]


def main() -> None:
    print("nanojit: a tiny ML compiler")
