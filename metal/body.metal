// 8-row Q4_0 verifier. Each SIMD group owns a contiguous run of packed
// vectors, in exactly the order of its original strided K slice. Pairing
// independent dot products never combines the FP32 running sums.
template<short NT, short NSG, short STEPS, typename Q, typename S>
inline void volna_body_project(device const Q * w, device const S * d,
                               device const float2 * input, threadgroup float2 * sums,
                               uint group, ushort lane, ushort sg) {
    constexpr uint K2 = NSG*STEPS*16;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint offset = (group*NSG+sg)*STEPS;
    w += offset*32 + lane;
    d += offset*8 + m;
    input += n*K2 + sg*16 + m;
    float2 acc[NT] = {};
    // 8 steps in the gate/up, 15 in down. Last down step is scalar.
    #pragma clang loop unroll(disable)
    for (uint j = 0; j < STEPS; j += 2) {
        Q packed[2];
        S scales[2];
        float2 x[2][4];
        simdgroup_float8x8 dot[2][NT];
        FOR_UNROLL (short b = 0; b < 2; ++b) {
            if (b && j+1 >= STEPS) continue;
            packed[b] = w[(j+b)*32];
            scales[b] = d[(j+b)*8];
            device const float2 * a = input + (j+b)*(16*NSG);
            x[b][0] = a[0];
            x[b][1] = a[K2];
            x[b][2] = a[8]*(1.0f/16);
            x[b][3] = a[K2+8]*(1.0f/16);
            FOR_UNROLL (short t = 0; t < NT; ++t)
                dot[b][t] = make_filled_simdgroup_matrix<float,8>(0.0f);
        }
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const uint mask = (s & 1) ? 0x00f000f0u : 0x000f000fu;
            const half zero = (s & 1) ? 1152.0h : 1032.0h;
            FOR_UNROLL (short b = 0; b < 2; ++b) {
                if (b && j+1 >= STEPS) continue;
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = x[b][(s&1)*2][s/2];
                mb.thread_elements()[1] = x[b][(s&1)*2+1][s/2];
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const uint bits = (packed[b][t] >> (8*(s/2))) & mask;
                    const half2 v = as_type<half2>(bits | 0x64006400u) - zero;
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = v.x;
                    ma.thread_elements()[1] = v.y;
                    simdgroup_multiply_accumulate(dot[b][t], ma, mb, dot[b][t]);
                }
            }
        }
        FOR_UNROLL (short b = 0; b < 2; ++b) {
            if (b && j+1 >= STEPS) continue;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 v(dot[b][t].thread_elements()[0], dot[b][t].thread_elements()[1]);
                acc[t] = fma(float2(float(scales[b][t])), v, acc[t]);
            }
        }
    }
    FOR_UNROLL (short t = 0; t < NT; ++t)
        sums[(sg*NT+t)*32 + lane] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void kernel_volna_body_ffn(
        device const uint4 * weights [[buffer(0)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 sums[8*4*32];
    device const half4 * d = (device const half4 *)(weights + 480*64*32);
    volna_body_project<4,8,8>(weights, d, input, sums, group.x, lane, sg);
    threadgroup float * red = (threadgroup float *)sums;
    const ushort idx = sg*32+lane;
    if (idx < 128) {
        float v = 0.0f, u = 0.0f;
        for (short s = 0; s < 8; ++s) {
            v += red[s*256+idx];
            u += red[s*256+128+idx];
        }
        const uint row = group.x*16 + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
        const uint col = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
        output[col*7680+row] = (v / (1.0f + exp(-v))) * u;
    }
}

kernel void kernel_volna_body_down(
        constant ggml_metal_kargs_mul_mv_ext & args [[buffer(0)]],
        device const uint2 * weights [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        device const float * residual [[buffer(4)]],
        threadgroup float2 * sums [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const half2 * d = (device const half2 *)(weights + 128*240*32);
    volna_body_project<2,16,15>(weights, d, input, sums, group.x, lane, sg);
    if (sg < 2) {
        float2 sum = 0.0f;
        for (short s = 0; s < 16; ++s) sum += sums[(s*2+sg)*32+lane];
        const uint i = mul_mv_mma_lane_fn(lane)*args.ne0 + group.x*16 + sg*8 + mul_mv_mma_lane_fm(lane);
        output[i]      = FC_mul_mv_mma_add ? sum.x + residual[i]      : sum.x;
        output[i+2048] = FC_mul_mv_mma_add ? sum.y + residual[i+2048] : sum.y;
    }
}
