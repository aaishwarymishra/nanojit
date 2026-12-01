"""Semantics-preserving transformations over the SSA ``Program``.

This is the compiler half of the project: a verifier plus a few small passes.
Each pass takes a valid ``Program`` and returns a new one.
"""

from typing import Any

import numpy as np

from nanojit.compiler import Instruction, Program
from nanojit.ops import OPS


def verify(program: Program) -> None:
    """Raise if ``program`` is not well-formed SSA in topological order."""
    defined: set[str] = set()
    for inst in program.instructions:
        if inst.output in defined:
            raise ValueError(f"Register {inst.output} is defined more than once.")
        if inst.op == "input":
            if inst.inputs:
                raise ValueError(f"Input {inst.output} must not have operands.")
        elif inst.op == "const":
            if inst.inputs or len(inst.attrs) != 1:
                raise ValueError(
                    f"Const {inst.output} must have exactly one attribute and no operands."
                )
        else:
            if inst.op not in OPS:
                raise ValueError(f"Unsupported op: {inst.op!r}")
            for operand in inst.inputs:
                if operand not in defined:
                    raise ValueError(
                        f"{inst.output} uses {operand} before it is defined."
                    )
        defined.add(inst.output)

    if program.output not in defined:
        raise ValueError(f"Output {program.output} is never defined.")


def constant_fold(program: Program) -> Program:
    """Evaluate any instruction whose operands are all constants."""
    values: dict[str, Any] = {}
    weak: dict[str, bool] = {}
    folded: list[Instruction] = []

    for inst in program.instructions:
        if inst.op == "input":
            folded.append(inst)
            continue
        if inst.op == "const":
            values[inst.output] = inst.attrs[0]
            weak[inst.output] = inst.spec.weak
            folded.append(inst)
            continue

        if all(operand in values for operand in inst.inputs):
            args = [values[operand] for operand in inst.inputs]
            result = OPS[inst.op](*args)
            is_weak = all(weak[operand] for operand in inst.inputs)
            if is_weak and np.ndim(result) == 0:
                result = result.item()
            values[inst.output] = result
            weak[inst.output] = is_weak
            folded.append(
                Instruction(
                    output=inst.output,
                    op="const",
                    inputs=(),
                    spec=inst.spec,
                    attrs=(result,),
                )
            )
        else:
            folded.append(inst)

    return Program(instructions=folded, output=program.output)


def cse(program: Program) -> Program:
    """Merge instructions that compute the same value from the same operands."""
    canonical: dict[tuple[Any, ...], str] = {}
    rewrite: dict[str, str] = {}

    def resolve(register: str) -> str:
        while register in rewrite:
            register = rewrite[register]
        return register

    kept: list[Instruction] = []
    for inst in program.instructions:
        if inst.op in ("input", "const"):
            kept.append(inst)
            continue
        inputs = tuple(resolve(operand) for operand in inst.inputs)
        key = (inst.op, inputs, inst.spec)
        if key in canonical:
            rewrite[inst.output] = canonical[key]
            continue
        canonical[key] = inst.output
        kept.append(
            Instruction(
                output=inst.output,
                op=inst.op,
                inputs=inputs,
                spec=inst.spec,
                name=inst.name,
            )
        )

    return Program(instructions=kept, output=resolve(program.output))


def dce(program: Program) -> Program:
    """Drop instructions that do not contribute to the output.

    Inputs are kept: they define the compiled function's calling convention.
    """
    live = {program.output}
    kept: list[Instruction] = []
    for inst in reversed(program.instructions):
        if inst.op == "input" or inst.output in live:
            kept.append(inst)
            live.update(inst.inputs)
    kept.reverse()
    return Program(instructions=kept, output=program.output)


def optimize(program: Program) -> Program:
    """Run the default pipeline: fold, CSE, then dead-code elimination."""
    verify(program)
    program = constant_fold(program)
    program = cse(program)
    program = dce(program)
    verify(program)
    return program
