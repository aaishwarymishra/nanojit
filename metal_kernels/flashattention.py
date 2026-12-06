"""Tiled 2-D FlashAttention in raw Metal using shared K/V tiles and online softmax.

Each threadgroup launches 8 simdgroups (256 threads): one simdgroup per query
row, holding ``q_reg`` and ``out_reg`` in registers while all 8 simdgroups share
cooperative ``threadgroup`` tiles of ``K`` and ``V``.
"""

import math

import mlx.core as mx

SIMD_WIDTH = 32
SIMDS_PER_GROUP = 8
THREADS = SIMD_WIDTH * SIMDS_PER_GROUP  # 256

SOURCE = """
    uint group_row = threadgroup_position_in_grid.x * (uint)NSG;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    threadgroup T shared_k[BKV * BD];
    threadgroup T shared_v[BKV * BD];

    uint row = group_row + sg;
    bool row_valid = row < (uint)seq_len;
    float inv_sqrt_d = 1.0f / sqrt(float(head_dim));

    float q_reg[READ];
    float out_reg[READ];
    for (int j = 0; j < READ; j++) {
        uint d = lane + (uint)j * 32u;
        q_reg[j] = (row_valid && d < (uint)head_dim)
            ? float(q[row * (uint)head_dim + d]) * inv_sqrt_d
            : 0.0f;
        out_reg[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint kv_start = 0; kv_start < (uint)seq_len; kv_start += (uint)BKV) {
        // Cooperatively load one (BKV x head_dim) tile of K and V into threadgroup memory.
        for (uint idx = tid; idx < (uint)(BKV * BD); idx += (uint)NTHREADS) {
            uint r = idx / (uint)BD;
            uint d = idx % (uint)BD;
            uint gkv = kv_start + r;
            bool valid = (gkv < (uint)seq_len) && (d < (uint)head_dim);
            shared_k[idx] = valid ? k[gkv * (uint)head_dim + d] : T(0);
            shared_v[idx] = valid ? v[gkv * (uint)head_dim + d] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tile_len = min((uint)BKV, (uint)seq_len - kv_start);
        for (uint j = 0; j < tile_len; j++) {
            uint base = j * (uint)BD;
            float dot_part = 0.0f;
            for (int r = 0; r < READ; r++) {
                uint d = lane + (uint)r * 32u;
                dot_part += q_reg[r] * float(shared_k[base + d]);
            }
            float score = simd_sum(dot_part);

            bool first = (kv_start == 0) && (j == 0);
            float new_max = first ? score : max(running_max, score);
            float rescale = first ? 0.0f : exp(running_max - new_max);
            float weight = exp(score - new_max);

            running_sum = running_sum * rescale + weight;
            for (int r = 0; r < READ; r++) {
                uint d = lane + (uint)r * 32u;
                out_reg[r] = out_reg[r] * rescale + weight * float(shared_v[base + d]);
            }
            running_max = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_valid) {
        float inv_sum = 1.0f / running_sum;
        for (int j = 0; j < READ; j++) {
            uint d = lane + (uint)j * 32u;
            if (d < (uint)head_dim) {
                out[row * (uint)head_dim + d] = T(out_reg[j] * inv_sum);
            }
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="flashattention_shared_kv",
    source=SOURCE,
    input_names=["q", "k", "v", "seq_len", "head_dim"],
    output_names=["out"],
)


def flashattention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """Compute ``softmax((q @ k.T) / sqrt(head_dim)) @ v`` for 2-D self-attention arrays."""
    if q.ndim != 2 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"Expected matching 2-D shapes for q, k, v, got {q.shape}, {k.shape}, {v.shape}."
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"Mismatched dtypes: {q.dtype}, {k.dtype}, {v.dtype}.")
    if q.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("Supports float16, bfloat16, or float32 inputs.")

    seq_len, head_dim = q.shape
    if seq_len == 0 or head_dim == 0:
        return mx.zeros_like(q)

    reads = math.ceil(head_dim / SIMD_WIDTH)
    bd = reads * SIMD_WIDTH
    # ponytail: cap shared_k + shared_v at <= 16 KB (bkv=16 for large head_dim);
    # add simdgroup_matrix tiling if compute throughput matters more than simplicity.
    bkv = 16 if bd > 64 else 32
    if 2 * bkv * bd * 4 > 32768:
        raise ValueError(f"head_dim={head_dim} exceeds threadgroup memory budget.")

    groups = math.ceil(seq_len / SIMDS_PER_GROUP)
    (out,) = _kernel(
        inputs=[q, k, v, seq_len, head_dim],
        template=[
            ("T", q.dtype),
            ("READ", reads),
            ("BD", bd),
            ("BKV", bkv),
            ("NSG", SIMDS_PER_GROUP),
            ("NTHREADS", THREADS),
        ],
        grid=(groups * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )
    return out


if __name__ == "__main__":
    import numpy as np

    for seq_len, head_dim in [(64, 32), (33, 19), (1, 5), (65, 64), (48, 128)]:
        q = mx.random.normal((seq_len, head_dim), dtype=mx.float32)
        k = mx.random.normal((seq_len, head_dim), dtype=mx.float32)
        v = mx.random.normal((seq_len, head_dim), dtype=mx.float32)
        qn, kn, vn = (np.array(t, dtype=np.float64) for t in (q, k, v))
        scores = (qn @ kn.T) / math.sqrt(head_dim)
        scores -= scores.max(axis=1, keepdims=True)
        weights = np.exp(scores)
        ref = (weights / weights.sum(axis=1, keepdims=True)) @ vn
        err = float(np.abs(np.array(flashattention(q, k, v)) - ref).max())
        assert err < 1e-4, f"({seq_len}, {head_dim}) err={err}"
        print(f"({seq_len}, {head_dim}) fp32 max err vs numpy: {err:.2e}")

    for dtype in (mx.float16, mx.bfloat16):
        q16 = mx.random.normal((65, 64), dtype=dtype)
        k16 = mx.random.normal((65, 64), dtype=dtype)
        v16 = mx.random.normal((65, 64), dtype=dtype)
        scale = 1.0 / math.sqrt(64)
        ref16 = mx.softmax((q16 @ k16.T) * scale, axis=-1) @ v16
        err16 = (flashattention(q16, k16, v16) - ref16).abs().max().item()
        assert err16 < 5e-2, f"{dtype} err={err16}"
        print(f"{dtype} max err vs mlx: {err16:.2e}")
