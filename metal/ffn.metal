// Specialize b13368's 8-row Q4_0 multiplication. The first two tiles
// project the gate, the next two project up from the same input fragment.
// Keep the stock 8-way K split and the order of all 8 partial sums.
kernel void kernel_volna_ffn(
        device const ushort * gate [[buffer(0)]],
        device const ushort * up [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    typedef mul_mv_mma_q4_0 Q;
    constexpr short NT = 4, RT = 1, NSG = 8;
    mul_mv_mma_tile tile = {};
    tile.fm = mul_mv_mma_lane_fm(tiisg);
    tile.fn = mul_mv_mma_lane_fn(tiisg);
    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const uint row = group.x*16 + (t%2)*8 + tile.fm;
        x[t] = (t < 2 ? gate : up) + row*(2048/32*9) + Q::a_off(tile.fn);
    }
    device const float2 * y[RT][2];
    FOR_UNROLL (short e = 0; e < 2; ++e)
        y[0][e] = (device const float2 *)(input + (tile.fn+e)*2048 + Q::b_off(tile.fm));

    // VOLNA_MMA_BODY

    threadgroup float2 sums[NSG*NT*32];
    FOR_UNROLL (short t = 0; t < NT; ++t)
        sums[(sgitg*NT+t)*32 + tiisg] = float2(acc[0][t][0], acc[0][t][1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Keep the two 8-way reductions in one lane, no second exchange.
    threadgroup float * red = (threadgroup float *)sums;
    const ushort idx = sgitg*32+tiisg;
    if (idx < 128) {
        float v = 0.0f, u = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            v += red[sg*256+idx];
            u += red[sg*256+128+idx];
        }
        const uint row = group.x*16 + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
        const uint col = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
        output[col*7680+row] = (v / (1.0f + exp(-v))) * u;
    }
}
