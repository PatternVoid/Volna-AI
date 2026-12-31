// Each SIMD group owns the same 8 blocks, in the same order, as the
// reference FFN. A pair of adjacent 18-byte Q4_0 blocks is nine aligned
// words. Even and odd groups consume different halves of each pair.
template<short T>
inline void volna_tile8_compute(
        device const uint * gate, device const uint * up,
        device const float2 * input, device float * output,
        threadgroup float2 * partial, uint group, ushort lane, ushort sg) {
    constexpr short NT = T*2;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint first = group*T*8;
    const uint base = (first + m)*288 + (sg/2)*9;
    const bool odd = sg & 1;
    const uint lo_idx = odd ? 4 : n/2;
    const uint hi_idx = (odd ? 5 : 1) + n/2;
    device const float2 * x = input + n*1024 + sg*16 + m;
    float2 acc[NT] = {};
    #pragma clang loop unroll_count(2)
    for (uint j = 0; j < 8; ++j) {
        device const float2 * a = x + j*128;
        const float2 a0 = a[0], a1 = a[1024];
        const float2 b0 = a[8]*(1.0f/16), b1 = a[1032]*(1.0f/16);
        uint packed[NT];
        float scale[NT];
        simdgroup_float8x8 dot[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const uint * p = (t < T ? gate : up) + base + j*36 + (t%T)*2304;
            // Two aligned reads per fragment, including the scale. Even
            // groups recover it from the lane reading the start of the row.
            const uint lo = p[lo_idx], hi = p[hi_idx];
            packed[t] = odd ? hi : (lo >> 16) | (hi << 16);
            const uint d = odd ? lo >> 16 : simd_shuffle(lo, ushort(lane & 22));
            scale[t] = float(as_type<half>(ushort(d)));
            dot[t] = make_filled_simdgroup_matrix<float,8>(0.0f);
        }
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = (s & 1) ? b0[s/2] : a0[s/2];
            mb.thread_elements()[1] = (s & 1) ? b1[s/2] : a1[s/2];
            const uint mask = (s & 1) ? 0x00f000f0u : 0x000f000fu;
            const half zero = (s & 1) ? 1152.0h : 1032.0h;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const uint bits = (packed[t] >> (8*(s/2))) & mask;
                const half2 h = as_type<half2>(bits | 0x64006400u) - zero;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(dot[t], ma, mb, dot[t]);
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 value(dot[t].thread_elements()[0], dot[t].thread_elements()[1]);
            acc[t] = fma(float2(scale[t]), value, acc[t]);
        }
    }
    // One aligned store per tile. Finish two token columns per lane,
    // reducing the gate and up independently in ascending slice order.
    FOR_UNROLL (short t = 0; t < NT; ++t)
        partial[(sg*NT+t)*32+lane] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < T) {
        float2 v = 0.0f, u = 0.0f;
        for (short s = 0; s < 8; ++s) {
            const uint index = (s*NT+sg)*32+lane;
            v += partial[index];
            u += partial[index+T*32];
        }
        const uint i = n*7680 + first + 8*sg + m;
        output[i]      = (v.x/(1.0f + exp(-v.x)))*u.x;
        output[i+7680] = (v.y/(1.0f + exp(-v.y)))*u.y;
    }
}

kernel void kernel_volna_tile8(
        device const uint * gate [[buffer(0)]],
        device const uint * up [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 partial[8*4*32];
    volna_tile8_compute<2>(gate, up, input, output, partial, group.x, lane, sg);
}

kernel void kernel_volna_tile8_small(
        device const uint * gate [[buffer(0)]],
        device const uint * up [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 partial[8*2*32];
    volna_tile8_compute<1>(gate, up, input, output, partial, group.x, lane, sg);
}
