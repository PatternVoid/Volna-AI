// Split gate/up into an 8-row output tile with one pair of register
// accumulators per SIMD group. Eight logical slices and their exact order
// stay unchanged. Read no speculative block past the end of a row.
kernel void kernel_volna_slim(
        device const ushort * gate [[buffer(0)]],
        device const ushort * up [[buffer(1)]],
        device const float2 * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    typedef mul_mv_mma_q4_0 Q;
    const uint fm = mul_mv_mma_lane_fm(lane);
    const uint fn = mul_mv_mma_lane_fn(lane);
    const uint base = (group.x*8+fm)*576 + sg*9;
    const uint x0 = fn*1024 + fm + sg*16;
    float2 accum[2] = {};
    #pragma clang loop unroll_count(2)
    for (short i=0; i<8; ++i) {
        uint block = base + i*72;
        device const float2 * x = input + x0 + i*128;
        ushort2 q[2] = { Q::load(gate+block+1+fn), Q::load(up+block+1+fn) };
        half scales[2] = { as_type<half>(gate[block]),as_type<half>(up[block]) };
        float2 lo[2] = {x[0],x[1024]};
        float2 hi[2] = {Q::prep_b1(x[8]),Q::prep_b1(x[1032])};
        simdgroup_float8x8 dots[2];
        FOR_UNROLL (short t=0; t<2; ++t)
            dots[t] = make_filled_simdgroup_matrix<float,8>(0.0f);
        FOR_UNROLL (short s=0; s<4; ++s) {
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = (s%2 ? hi[0] : lo[0])[s/2];
            mb.thread_elements()[1] = (s%2 ? hi[1] : lo[1])[s/2];
            FOR_UNROLL (short t=0; t<2; ++t) {
                const half2 v = Q::frag(q[t],s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = v.x;
                ma.thread_elements()[1] = v.y;
                simdgroup_multiply_accumulate(dots[t],ma,mb,dots[t]);
            }
        }
        FOR_UNROLL (short t=0; t<2; ++t) {
            const float2 v(dots[t].thread_elements()[0],dots[t].thread_elements()[1]);
            accum[t] = fma(float2(scales[t]),v,accum[t]);
        }
    }
    threadgroup float4 partial[8*32];
    partial[sg*32+lane] = float4(accum[0].x,accum[1].x,accum[0].y,accum[1].y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        float4 sum = 0.0f;
        for (short i=0; i<8; ++i) sum += partial[i*32+lane];
        const uint dest = fn*7680+group.x*8+fm;
        const float2 v = sum.xz;
        const float2 result = (v/(1.0f+exp(-v)))*sum.yw;
        output[dest] = result.x;
        output[dest+7680] = result.y;
    }
}
