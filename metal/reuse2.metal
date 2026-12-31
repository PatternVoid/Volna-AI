// Fixed eight-step pipeline. Each lane loads the two halfwords of a Q4_0
// fragment and its own scale, with no inter-lane dependency before MMA.
struct volna_ffn_step {
    uint q[4];
    half d[4];
    float2 a0, a1, b0, b1;
};

inline void volna_prefetch_ffn(device const ushort * gate, device const ushort * up,
                               device const float2 * x, uint n, uint offset,
                               thread volna_ffn_step & next) {
    FOR_UNROLL (short t = 0; t < 4; ++t) {
        device const ushort * block = (t < 2 ? gate : up) + offset + (t & 1)*4608;
        next.q[t] = as_type<uint>(ushort2(block[n+1], block[n+2]));
        next.d[t] = as_type<half>(block[0]);
    }
    next.a0 = x[0];
    next.a1 = x[1024];
    next.b0 = x[8];
    next.b1 = x[1032];
}

kernel void kernel_volna_reuse2(
        device const ushort * gate  [[buffer(0)]],
        device const ushort * up    [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output       [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint base = (group.x*16 + m)*576 + sg*9;
    device const float2 * x = input + n*1024 + sg*16 + m;
    float2 acc[4] = {};
    volna_ffn_step next;
    volna_prefetch_ffn(gate, up, x, n, base, next);
    #pragma clang loop unroll_count(2)
    for (uint j = 0; j < 8; ++j) {
        const volna_ffn_step step = next;
        if (j < 7) {
            volna_prefetch_ffn(gate, up, x + (j+1)*128, n, base + (j+1)*72, next);
        }
        const float2 b0 = step.b0*(1.0f/16), b1 = step.b1*(1.0f/16);
        simdgroup_float8x8 dot[4];
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            dot[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = (s & 1) ? b0[s/2] : step.a0[s/2];
            mb.thread_elements()[1] = (s & 1) ? b1[s/2] : step.a1[s/2];
            const uint mask = (s & 1) ? 0x00f000f0u : 0x000f000fu;
            const half zero = (s & 1) ? 1152.0h : 1032.0h;
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                const uint bits = (step.q[t] >> (8*(s/2))) & mask;
                const half2 h = as_type<half2>(bits | 0x64006400u) - zero;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(dot[t], ma, mb, dot[t]);
            }
        }
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            const float2 value(dot[t].thread_elements()[0], dot[t].thread_elements()[1]);
            acc[t] = fma(float2(float(step.d[t])), value, acc[t]);
        }
    }
    // Each lane completes one gate/up pair, independent of its neighbors.
    threadgroup float2 partial[8*128];
    FOR_UNROLL (short t = 0; t < 2; ++t) {
        const uint i = sg*128 + t*64 + 2*lane;
        partial[i]   = float2(acc[t].x, acc[t+2].x);
        partial[i+1] = float2(acc[t].y, acc[t+2].y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = sg*32 + lane;
    if (idx < 128) {
        float2 sum = 0.0f;
        for (short s = 0; s < 8; ++s) {
            sum += partial[s*128+idx];
        }
        const uint r = group.x*16 + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
        const uint c = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
        output[c*7680+r] = (sum.x/(1.0f + exp(-sum.x)))*sum.y;
    }
}
