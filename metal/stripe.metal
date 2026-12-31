// Q4_0 by eight contiguous F32 positions. One physical SIMD group per
// original K slice. Both supported K sizes are multiples of 32*NSG.
template<short NT>
kernel void kernel_volna_stripe(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  group [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    const uint K = FC_mul_mv_mma_ne00;
    const short NSG = FC_mul_mv_mma_nsg;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint first = group.x*(NT*8);
    const uint row_words = 9*(K/32);
    device const ushort * w = (device const ushort *)src0 + (first+m)*row_words + sg*9;
    device const float2 * x = (device const float2 *)src1 + n*(K/2) + sg*16 + m;

    // Uniform trip count. The compiler can issue the next independent
    // loads without computing a clamped last block or reading it twice.
    float2 acc[NT] = {};
    #pragma clang loop unroll_count(2)
    for (uint j = 0; j < K/(32*NSG); ++j) {
        device const float2 * a = x + j*(16*NSG);
        const float2 a0 = a[0];
        const float2 a1 = a[K/2];
        const float2 b0 = a[8]*(1.0f/16);
        const float2 b1 = a[K/2+8]*(1.0f/16);
        uint packed[NT];
        float scale[NT];
        simdgroup_float8x8 dot[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * q = w + j*(9*NSG) + t*(8*row_words);
            scale[t] = float(as_type<half>(q[0]));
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
            acc[t] = fma(float2(scale[t]), value, acc[t]);
        }
    }

    // Use one aligned write per output pair, then let a single SIMD group
    // finish each tile. No reordering of the NSG floating-point additions.
    threadgroup float2 * red = (threadgroup float2 *) shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[(sg*NT + t)*32 + lane] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NT) {
        float2 sum = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sum += red[(s*NT + sg)*32 + lane];
        }
        const uint stride = args.ne0;
        const uint i = n*stride + first + 8*sg + m;
        device float * out = (device float *) dst;
        device const float * residual = (device const float *) src2;
        out[i]        = FC_mul_mv_mma_add ? sum.x + residual[i]        : sum.x;
        out[i+stride] = FC_mul_mv_mma_add ? sum.y + residual[i+stride] : sum.y;
    }
}

template [[host_name("kernel_volna_stripe_1")]] kernel mul_mv_mma_t kernel_volna_stripe<1>;
template [[host_name("kernel_volna_stripe_2")]] kernel mul_mv_mma_t kernel_volna_stripe<2>;
template [[host_name("kernel_volna_stripe_4")]] kernel mul_mv_mma_t kernel_volna_stripe<4>;
