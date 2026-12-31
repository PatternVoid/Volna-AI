// Volna: Q4_0 x float projections for short LFM3 decode batches.
// The same file is compiled in the standalone validator and in ggml-metal.
#include <metal_stdlib>
using namespace metal;

struct VolnaShape {
    uint k; // input channels (multiple of 32)
    uint m; // weight rows
    uint n; // independent token vectors
};

// One SIMD group owns a weight row. Four adjacent lanes decode one block,
// each loading four bytes in two naturally aligned 16-bit transactions.
// Q4_0 has a 2-byte scale, so 32-bit loads are not generally aligned.
// x is aligned to 16 bytes. Neither expanded weights nor partial sums
// need a device-memory scratch buffer.
template <uint Width>
inline void volna_project(constant VolnaShape & shape,
                          device const ushort * weights,
                          device const float4 * x,
                          device float * out,
                          uint row, uint first, uint lane) {
    if (row >= shape.m || first >= shape.n) return; // uniform within a SIMD group
    const uint blocks = shape.k / 32;
    const uint quarter = lane & 3u;
    const uint stride = shape.k / 4;
    // The eight-position entry point guarantees a full tile. Its unrolled
    // accumulators do not need the per-position tail checks of the 4-wide path.
    const uint count = Width == 8 ? 8u : min(Width, shape.n - first);
    device const ushort * w = weights + row * (9u * blocks);
    float partial[Width] = {};

    for (uint b = lane / 4; b < blocks; b += 8) {
        device const ushort * q = w + 9u * b;
        const float d = float(as_type<half>(q[0]));
        const uint a = q[1 + 2 * quarter];
        const uint c = q[2 + 2 * quarter];
        const float4 lo = float4(a & 15u, (a >> 8) & 15u, c & 15u, (c >> 8) & 15u) - 8.0f;
        const float4 hi = float4((a >> 4) & 15u, a >> 12, (c >> 4) & 15u, c >> 12) - 8.0f;
        const uint base = first * stride + 8 * b + quarter;

        // Each lane decodes the nibbles only once per block, for the whole tile.
        #pragma clang loop unroll(full)
        for (uint t = 0; t < Width; ++t) {
            if (t < count) {
                const uint i = base + t * stride;
                const float v = dot(lo, x[i]) + dot(hi, x[i + 4]);
                partial[t] = fma(d, v, partial[t]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < Width; ++t) {
        if (t < count) {
            const float sum = simd_sum(partial[t]);
            if (lane == 0) out[(first + t) * shape.m + row] = sum;
        }
    }
}

kernel void kernel_mul_mv_volna_q4_single(
        constant VolnaShape & shape   [[buffer(0)]],
        device const ushort * weights [[buffer(1)]],
        device const float4 * x       [[buffer(2)]],
        device float * out            [[buffer(3)]],
        uint3 group                   [[threadgroup_position_in_grid]],
        uint sg                       [[simdgroup_index_in_threadgroup]],
        uint lane                     [[thread_index_in_simdgroup]]) {
    volna_project<1>(shape, weights, x, out, group.x * 4 + sg, 0, lane);
}

kernel void kernel_mul_mv_volna_q4_tile(
        constant VolnaShape & shape   [[buffer(0)]],
        device const ushort * weights [[buffer(1)]],
        device const float4 * x       [[buffer(2)]],
        device float * out            [[buffer(3)]],
        uint3 group                   [[threadgroup_position_in_grid]],
        uint sg                       [[simdgroup_index_in_threadgroup]],
        uint lane                     [[thread_index_in_simdgroup]]) {
    volna_project<4>(shape, weights, x, out, group.x * 4 + sg, group.y * 4, lane);
}

// Fixed-size speculative verification. One group along Y instead of two,
// with the same FP32 arithmetic and lane reduction order for each token.
kernel void kernel_mul_mv_volna_q4_eight(
        constant VolnaShape & shape   [[buffer(0)]],
        device const ushort * weights [[buffer(1)]],
        device const float4 * x       [[buffer(2)]],
        device float * out            [[buffer(3)]],
        uint3 group                   [[threadgroup_position_in_grid]],
        uint sg                       [[simdgroup_index_in_threadgroup]],
        uint lane                     [[thread_index_in_simdgroup]]) {
    if (shape.n != 8 || group.y != 0) return;
    volna_project<8>(shape, weights, x, out, group.x * 4 + sg, 0, lane);
}
