from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from nanojit import (
    Expr,
    Instruction,
    Program,
    TensorSpec,
    constant_fold,
    cse,
    dce,
    execute,
    fuse,
    lower_to_ir,
    optimize,
    trace,
    verify,
)


def tensor(name: str, shape: tuple[int, ...], dtype: DTypeLike = np.float32) -> Expr:
    return Expr(op="input", name=name, spec=TensorSpec(shape, dtype))


# --- verifier ------------------------------------------------------------------


def test_verify_accepts_valid_program() -> None:
    program = lower_to_ir(tensor("x", (3,)) * 2 + 1)
    verify(program)


def test_verify_rejects_undefined_operand() -> None:
    program = Program(
        instructions=[Instruction("%0", "add", ("%9", "%0"), TensorSpec((2,)))],
        output="%0",
    )
    try:
        verify(program)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for undefined operand")


def test_verify_rejects_duplicate_register() -> None:
    program = Program(
        instructions=[
            Instruction("%0", "input", (), TensorSpec((2,))),
            Instruction("%0", "input", (), TensorSpec((2,))),
        ],
        output="%0",
    )
    try:
        verify(program)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for duplicate register")


def test_verify_rejects_missing_output() -> None:
    program = Program(
        instructions=[Instruction("%0", "input", (), TensorSpec((2,)))],
        output="%1",
    )
    try:
        verify(program)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for missing output")


# --- constant folding ----------------------------------------------------------


def test_constant_fold_collapses_const_subgraph() -> None:
    x = tensor("x", (3,), np.float32)
    program = lower_to_ir(x + Expr.as_expr(2) * Expr.as_expr(3))
    folded = constant_fold(program)

    consts = [i for i in folded.instructions if i.op == "const"]
    assert any(int(i.attrs[0]) == 6 for i in consts)
    # The folded literal stays weak, so the add does not widen to float64.
    assert folded.instructions[-1].spec.dtype == np.float32


def test_constant_fold_matches_execution() -> None:
    x = tensor("x", (3,), np.float32)
    program = lower_to_ir(x * Expr.as_expr(2) + Expr.as_expr(3) * Expr.as_expr(4))
    array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    np.testing.assert_allclose(
        execute(constant_fold(program), array), execute(program, array)
    )


# --- common subexpression elimination ------------------------------------------


def test_cse_merges_identical_mul() -> None:
    program = Program(
        instructions=[
            Instruction("%0", "input", (), TensorSpec((3,), np.float32)),
            Instruction("%1", "const", (), TensorSpec((), np.int64, True), attrs=(2,)),
            Instruction("%2", "mul", ("%0", "%1"), TensorSpec((3,), np.float32)),
            Instruction("%3", "mul", ("%0", "%1"), TensorSpec((3,), np.float32)),
            Instruction("%4", "add", ("%2", "%3"), TensorSpec((3,), np.float32)),
        ],
        output="%4",
    )
    merged = cse(program)
    assert [i.op for i in merged.instructions] == ["input", "const", "mul", "add"]
    assert merged.instructions[-1].inputs == ("%2", "%2")


# --- dead code elimination -----------------------------------------------------


def test_dce_drops_dead_instructions_but_keeps_inputs() -> None:
    program = Program(
        instructions=[
            Instruction("%0", "input", (), TensorSpec((3,), np.float32)),
            Instruction("%1", "input", (), TensorSpec((3,), np.float32)),
            Instruction("%2", "const", (), TensorSpec((), np.int64, True), attrs=(99,)),
            Instruction("%3", "mul", ("%0", "%2"), TensorSpec((3,), np.float32)),
            Instruction("%4", "const", (), TensorSpec((), np.int64, True), attrs=(1,)),
            Instruction("%5", "add", ("%0", "%4"), TensorSpec((3,), np.float32)),
        ],
        output="%5",
    )
    trimmed = dce(program)
    assert [i.output for i in trimmed.instructions] == ["%0", "%1", "%4", "%5"]


# --- elementwise fusion --------------------------------------------------------


def test_fuse_collapses_single_use_chain() -> None:
    x = tensor("x", (3,), np.float32)
    fused = fuse(lower_to_ir(x * 2 + 1))
    verify(fused)

    ops = [i.op for i in fused.instructions]
    assert ops.count("fused_elementwise") == 1
    assert "mul" not in ops and "add" not in ops


def test_fuse_keeps_shared_intermediate() -> None:
    def model(x: Any) -> Any:
        t = x * 2
        return t + t

    fused = fuse(trace(model, np.zeros((3,), np.float32)))
    ops = [i.op for i in fused.instructions]
    assert "mul" in ops and "add" in ops
    assert "fused_elementwise" not in ops


def test_fuse_does_not_cross_matmul() -> None:
    x = tensor("x", (2, 3), np.float32)
    y = tensor("y", (3, 4), np.float32)
    fused = fuse(lower_to_ir(x @ y + 1))

    ops = [i.op for i in fused.instructions]
    assert "matmul" in ops and "add" in ops
    assert "fused_elementwise" not in ops


# --- pipeline ------------------------------------------------------------------


def test_optimize_matches_eager() -> None:
    def model(x: Any, y: Any) -> Any:
        return (x * 2 + 3) * y - 1

    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = np.array([0.5, 1.0, 1.5], dtype=np.float32)

    program = optimize(trace(model, x, y))
    verify(program)
    assert any(i.op == "fused_elementwise" for i in program.instructions)
    np.testing.assert_allclose(execute(program, x, y), model(x, y))
