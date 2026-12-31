// Q4_0 gate and up share each F32 input tile. Each of the four lanes
// computing a row supplies one scale, eliminating replicated scale loads.
kernel void kernel_volna_reuse(
        device const ushort * gate  [[buffer(0)]],
        device const ushort * up    [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output       [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT = 4, NSG = 8, K = 2048;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint first = group.x*16;
    const uint base = (first + m)*576 + sg*9;
    // fn = 0,2,4,6 on the four lanes of this row. Assign them gate[0],
    // gate[8], up[0] and up[8], respectively.
    const ushort row_lane = lane & 22;
    device const ushort * owner = (n < 4 ? gate : up) + base + (n & 2)*4*576;
    device const float2 * x = input + n*1024 + sg*16 + m;

    float2 acc[NT] = {};
    #pragma clang loop unroll_count(2)
    for (uint j = 0; j < K/(32*NSG); ++j) {
        device const float2 * a = x + j*(16*NSG);
        const float2 a0 = a[0];
        const float2 a1 = a[K/2];
        const float2 b0 = a[8]*(1.0f/16);
        const float2 b1 = a[K/2+8]*(1.0f/16);
        uint packed[NT];
        const float scale = float(as_type<half>(owner[j*72]));
        simdgroup_float8x8 dot[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * q = (t < 2 ? gate : up) + base + j*72 + (t & 1)*8*576;
            packed[t] = as_type<uint>(ushort2(q[n+1], q[n+2]));
            dot[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = (s & 1) ? b0[s/2] : a0[s/2];
            mb.thread_elements()[1] = (s & 1) ? b1[s/2] : a1[s/2];
            // Build both F16 bit patterns with a single 32-bit mask.
            // The high nibble stays scaled by 16, just as in b13368.
            const uint mask = (s & 1) ? 0x00f000f0u : 0x000f000fu;
            const half zero = (s & 1) ? 1152.0h : 1032.0h;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const uint bits = (packed[t] >> (8*(s/2))) & mask;
                const half2 pair = as_type<half2>(bits | 0x64006400u) - zero;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = pair.x;
                ma.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(dot[t], ma, mb, dot[t]);
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 value(dot[t].thread_elements()[0], dot[t].thread_elements()[1]);
            const ushort source = row_lane | (t & 1) | ((t & 2) << 2);
            const float d = simd_shuffle(scale, source);
            acc[t] = fma(float2(d), value, acc[t]);
        }
    }

    // Keep a gate/up pair together across the ordered eight-slice sum.
    threadgroup float4 partial[8*2*32];
    FOR_UNROLL (short t = 0; t < 2; ++t) {
        partial[(sg*2+t)*32+lane] = float4(acc[t].x, acc[t+2].x, acc[t].y, acc[t+2].y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
        float4 sum = 0.0f;
        for (short s = 0; s < 8; ++s) {
            sum += partial[(s*2+sg)*32+lane];
        }
        const uint i = n*7680 + first + sg*8 + m;
        output[i]      = (sum.x/(1.0f + exp(-sum.x)))*sum.y;
        output[i+7680] = (sum.z/(1.0f + exp(-sum.z)))*sum.w;
    }
}
