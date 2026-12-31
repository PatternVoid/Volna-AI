// Eight F32 columns, two Q4_0 projections. Each physical SIMD group
// accumulates two of the original eight dot products. A pair of
// 32-element blocks is aligned to 4 bytes even with 18-byte blocks.
kernel void kernel_volna_gate(
        device const uint * gate [[buffer(0)]],
        device const uint * up [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    typedef mul_mv_mma_q4_0 Q;
    const uint fm = mul_mv_mma_lane_fm(lane);
    const uint fn = mul_mv_mma_lane_fn(lane);
    const uint row = group.x*16 + fm;
    const uint field = fn/2;
    device const float2 * a = input + fn*1024 + fm;
    float2 acc[2][4] = {};
    #pragma clang loop unroll(disable)
    for (uint pair = sg; pair < 32; pair += 4) {
        ushort2 weights[2][4];
        float scale[2][4];
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            device const uint * p = (t < 2 ? gate : up) + ((row + (t%2)*8)*32 + pair)*9;
            uint lo = p[field], hi = p[field+1];
            weights[0][t] = ushort2(ushort(lo >> 16),ushort(hi));
            weights[1][t] = as_type<ushort2>(p[field+5]);
            scale[0][t] = float(as_type<half>(ushort(simd_shuffle(lo,ushort(lane & 22)))));
            scale[1][t] = float(as_type<half>(ushort(simd_shuffle(hi,ushort(lane | 9)) >> 16)));
        }
        FOR_UNROLL (short b = 0; b < 2; ++b) {
            device const float2 * x = a + pair*32 + b*16;
            float2 even[2] = { x[0], Q::prep_b1(x[8]) };
            float2 odd[2] = { x[1024], Q::prep_b1(x[1032]) };
            simdgroup_float8x8 dot[4];
            FOR_UNROLL (short t=0; t<4; ++t)
                dot[t] = make_filled_simdgroup_matrix<float,8>(0.0f);
            FOR_UNROLL (short s=0; s<4; ++s) {
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = even[s%2][s/2];
                mb.thread_elements()[1] = odd[s%2][s/2];
                FOR_UNROLL (short t=0; t<4; ++t) {
                    const half2 h = Q::frag(weights[b][t],s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(dot[t],ma,mb,dot[t]);
                }
            }
            FOR_UNROLL (short t=0; t<4; ++t) {
                const float2 v(dot[t].thread_elements()[0],dot[t].thread_elements()[1]);
                acc[b][t] = fma(float2(scale[b][t]),v,acc[b][t]);
            }
        }
    }
    // Interleave gate and up in the reduction only, leaving the model
    // buffers untouched. Every lane writes one activated result.
    threadgroup float2 pairs[8*128];
    FOR_UNROLL (short b=0; b<2; ++b) {
        FOR_UNROLL (short t=0; t<2; ++t) {
            uint index = (sg*2+b)*128 + t*64 + 2*lane;
            pairs[index] = float2(acc[b][t].x,acc[b][t+2].x);
            pairs[index+1] = float2(acc[b][t].y,acc[b][t+2].y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort i = sg*32 + lane;
    float2 result = 0.0f;
    for (short s=0; s<8; ++s) result += pairs[s*128+i];
    const uint r = group.x*16 + (i/64)*8 + mul_mv_mma_lane_fm((i%64)/2);
    const uint c = mul_mv_mma_lane_fn((i%64)/2) + i%2;
    output[c*7680+r] = (result.x/(1.0f+exp(-result.x)))*result.y;
}
