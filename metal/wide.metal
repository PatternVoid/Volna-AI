// Specialization for one full verification batch, compiled with kernels.metal.
// A threadgroup covers 64 output rows x 40 positions. Two groups along Y
// exactly cover 80. Each of four SIMD groups owns 16 rows and all 40 columns.
// Stage tiles as contiguous 8x8 matrices, ordered by K slice, then by row.
// Static threadgroup storage: (64 + 40) * 32 * sizeof(half) = 6656 bytes.
inline half4 volna_wide_unpack(ushort a, ushort b, half scale, uint shift) {
    const uint4 bytes = uint4(uint(a), uint(a) >> 8, uint(b), uint(b) >> 8);
    return (half4((bytes >> shift) & 15u) - half(8)) * scale;
}

inline void volna_wide_stage(device const ushort *weights, device const float4 *x,
                              threadgroup half4 *wtiles, threadgroup half4 *xtiles,
                              uint tid, uint row0, uint col0, uint block, uint blocks) {
    // Each pair of threads decodes one 18-byte block. Q4_0 packs weights
    // i and i+16 in one byte. Only two-byte alignment is guaranteed.
    const uint row = tid / 2, side = tid & 1;
    device const ushort *q = weights + ((row0 + row) * blocks + block) * 9;
    const half scale = as_type<half>(q[0]);
    q += 1 + 4 * side;
    const ushort a = q[0], b = q[1], c = q[2], d = q[3];
    const uint wi = side * 128 + row * 2;
    wtiles[wi]       = volna_wide_unpack(a, b, scale, 0);
    wtiles[wi + 1]   = volna_wide_unpack(c, d, scale, 0);
    wtiles[wi + 256] = volna_wide_unpack(a, b, scale, 4);
    wtiles[wi + 257] = volna_wide_unpack(c, d, scale, 4);

    // 320 vector loads. The third iteration is uniform within each SIMD group.
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
        const uint i = tid + 128 * j;
        if (i < 320) {
            const uint col = i / 8, k4 = i % 8;
            const uint xi = (k4 / 2) * 80 + col * 2 + k4 % 2;
            xtiles[xi] = half4(x[((col0 + col) * blocks + block) * 8 + k4]);
        }
    }
}

inline void volna_wide_mma(threadgroup const half *w, threadgroup const half *x,
                            thread simdgroup_float8x8 *acc, uint sg) {
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t) {
        simdgroup_half8x8 a, b, v;
        // [8 tokens x 8 channels] times [8 channels x 8 rows].
        simdgroup_load(a, w + t * 512 + sg * 128,      8, 0, true);
        simdgroup_load(b, w + t * 512 + sg * 128 + 64, 8, 0, true);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 5; ++j) {
            simdgroup_load(v, x + t * 320 + j * 64, 8, 0, false);
            simdgroup_multiply_accumulate(acc[j*2],     v, a, acc[j*2]);
            simdgroup_multiply_accumulate(acc[j*2 + 1], v, b, acc[j*2 + 1]);
        }
    }
}

inline void volna_wide_store(device float *out, thread simdgroup_float8x8 *acc,
                              uint m, uint row0, uint col0, uint sg) {
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 10; ++j) {
        const uint offset = (col0 + (j / 2) * 8) * m + row0 + sg * 16 + (j % 2) * 8;
        simdgroup_store(acc[j], out + offset, m, 0, false);
    }
}

kernel void kernel_mul_mm_volna_q4_wide80(
        constant VolnaShape &shape    [[buffer(0)]],
        device const ushort *weights  [[buffer(1)]],
        device const float4 *x        [[buffer(2)]],
        device float *out             [[buffer(3)]],
        uint3 group                   [[threadgroup_position_in_grid]],
        uint sg                       [[simdgroup_index_in_threadgroup]],
        uint tid                      [[thread_index_in_threadgroup]]) {
    threadgroup half4 wtiles[512];
    threadgroup half4 xtiles[320];
    simdgroup_float8x8 acc[10];
    const uint row0 = group.x * 64, col0 = group.y * 40;
    const uint blocks = shape.k / 32;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 10; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint b = 0; b < blocks; ++b) {
        if (b != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        volna_wide_stage(weights, x, wtiles, xtiles, tid, row0, col0, b, blocks);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        volna_wide_mma((threadgroup const half *)wtiles, (threadgroup const half *)xtiles, acc, sg);
    }
    volna_wide_store(out, acc, shape.m, row0, col0, sg);
}
