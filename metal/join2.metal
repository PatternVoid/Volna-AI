// Each SIMD group computes one of the 16 original K slices. Share the
// striped kernel's inner loop but keep Q, K and V in separate planes.
template<short NT>
inline void volna_join2_project(
        device const ushort * weights, device const float2 * input,
        device float * out, threadgroup float2 * red,
        uint first, ushort lane, ushort sg) {
    constexpr uint K = 2048;
    constexpr short NSG = 16;
    constexpr uint row_words = 9*(K/32);
    constexpr uint stride = NT == 2 ? 2048 : 512;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    device const ushort * w = weights + (first+m)*row_words + sg*9;
    device const float2 * x = input + n*(K/2) + sg*16 + m;

    // VOLNA_STRIPE_BODY

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[(sg*NT + t)*32 + lane] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NT) {
        float2 sum = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sum += red[(s*NT + sg)*32 + lane];
        }
        const uint i = n*stride + first + 8*sg + m;
        out[i] = sum.x;
        out[i+stride] = sum.y;
    }
}

kernel void kernel_volna_join2(
        device const ushort * wq [[buffer(0)]],
        device const ushort * wk [[buffer(1)]],
        device const ushort * wv [[buffer(2)]],
        device const float2 * input [[buffer(3)]],
        device float * output [[buffer(4)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 red[16*2*32];
    // Uniform across each threadgroup, including the barrier in project().
    if (group.x < 128) {
        volna_join2_project<2>(wq, input, output, red, group.x*16, lane, sg);
    } else {
        const bool key = group.x < 192;
        volna_join2_project<1>(key ? wk : wv, input, output + (key ? 2048 : 2560)*8,
                               red, (group.x % 64)*8, lane, sg);
    }
}
