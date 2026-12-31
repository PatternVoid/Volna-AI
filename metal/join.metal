// The original Q, K and V multiplications use 16 independent K slices.
// Each physical SIMD group handles two adjacent slices and each threadgroup
// owns 16 output rows. No weight copies or concatenations are required.
kernel void kernel_volna_join(
        device const uint * wq [[buffer(0)]],
        device const uint * wk [[buffer(1)]],
        device const uint * wv [[buffer(2)]],
        device const float2 * input [[buffer(3)]],
        device float * output [[buffer(4)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    typedef mul_mv_mma_q4_0 Q;
    constexpr short NT = 2, NSG = 16;
    constexpr uint K = 2048;
    const uint fm = mul_mv_mma_lane_fm(lane);
    const uint fn = mul_mv_mma_lane_fn(lane);
    const uint quarter = fn/2;
    const uint origin = group.x < 128 ? 0 : group.x < 160 ? 2048 : 2560;
    const uint stride = origin == 0 ? 2048 : 512;
    const uint first = group.x*16 - origin;
    device const uint * matrix_w = origin == 0 ? wq : origin == 2048 ? wk : wv;
    device const uint * weights = matrix_w + (first + fm)*(K/64)*9;
    device const float2 * x = input + fn*(K/2) + fm;

    // VOLNA_DOWN_BODY

    threadgroup float red[NSG*NT*64];
    FOR_UNROLL (short b = 0; b < 2; ++b) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const uint i = ((sg*2+b)*NT+t)*64 + lane*2;
            red[i]   = acc[b][t][0];
            red[i+1] = acc[b][t][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort idx = sg*32 + lane;
    if (idx < NT*64) {
        float sum = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sum += red[s*(NT*64) + idx];
        }
        const uint r = first + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
        const uint c = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
        output[origin*8 + c*stride + r] = sum;
    }
}
