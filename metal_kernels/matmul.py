"""Tiled 2-D matrix multiplication in raw Metal using ``simdgroup_matrix``."""

import math

import mlx.core as mx

TILE = 32

SOURCE = """
    uint group_row = threadgroup_position_in_grid.y * 32;
    uint group_col = threadgroup_position_in_grid.x * 32;
    uint tid = thread_position_in_threadgroup.x;

    alignas(16) threadgroup T shared_a[32][8];
    alignas(16) threadgroup T shared_b[8][32];
    alignas(16) threadgroup float shared_c[32][32];

    simdgroup_matrix<float, 8, 8> acc[4][4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint a_row = group_row + tid;
    uint b_col = group_col + tid;

    for (uint k0 = 0; k0 < (uint)K; k0 += 8) {
        for (uint k = 0; k < 8; k++) {
            uint k_idx = k0 + k;
            shared_a[tid][k] =
                (a_row < (uint)M && k_idx < (uint)K) ? a[a_row * (uint)K + k_idx] : T(0);
            shared_b[k][tid] =
                (k_idx < (uint)K && b_col < (uint)N) ? b[k_idx * (uint)N + b_col] : T(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<T, 8, 8> a_tiles[4];
        simdgroup_matrix<T, 8, 8> b_tiles[4];
        for (uint i = 0; i < 4; i++) {
            simdgroup_load(a_tiles[i], &shared_a[i * 8][0], 8);
            simdgroup_load(b_tiles[i], &shared_b[0][i * 8], 32);
        }

#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                simdgroup_multiply_accumulate(acc[i][j], a_tiles[i], b_tiles[j], acc[i][j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], &shared_c[i * 8][j * 8], 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b_col < (uint)N) {
        for (uint row = 0; row < 32; row++) {
            if (group_row + row < (uint)M) {
                out[(group_row + row) * (uint)N + b_col] = T(shared_c[row][tid]);
            }
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="matmul_simdgroup",
    source=SOURCE,
    header="#include <metal_simdgroup_matrix>\n",
    input_names=["a", "b", "M", "N", "K"],
    output_names=["out"],
)


def matmul(a: mx.array, b: mx.array) -> mx.array:
    """Compute ``a @ b`` for 2-D arrays using a 32x32 simdgroup Metal kernel."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for matmul: {a.shape} and {b.shape}.")
    if a.dtype != b.dtype:
        raise ValueError(f"Mismatched dtypes: {a.dtype} and {b.dtype}.")
    if a.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("Supports float16, bfloat16, or float32 inputs.")

    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return mx.zeros((m, n), dtype=a.dtype)

    (out,) = _kernel(
        inputs=[a, b, m, n, k],
        template=[("T", a.dtype)],
        grid=(math.ceil(n / TILE) * 32, math.ceil(m / TILE), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[a.dtype],
    )
    return out


if __name__ == "__main__":
    import numpy as np

    for shape_a, shape_b in [
        ((64, 64), (64, 64)),
        ((65, 65), (65, 65)),
        ((64, 17), (17, 64)),
        ((33, 77), (77, 19)),
        ((1, 5), (5, 1)),
    ]:
        a = mx.random.normal(shape_a, dtype=mx.float32)
        b = mx.random.normal(shape_b, dtype=mx.float32)
        err = float(np.abs(np.array(matmul(a, b)) - (np.array(a) @ np.array(b))).max())
        assert err < 1e-4, f"{shape_a} @ {shape_b} err={err}"
        print(f"{shape_a} @ {shape_b} fp32 max err vs numpy: {err:.2e}")

    for dtype in (mx.float16, mx.bfloat16):
        a16 = mx.random.normal((65, 37), dtype=dtype)
        b16 = mx.random.normal((37, 67), dtype=dtype)
        err16 = (matmul(a16, b16) - (a16 @ b16)).abs().max().item()
        assert err16 < 5e-2, f"{dtype} err={err16}"
        print(f"{dtype} max err vs mlx: {err16:.2e}")
