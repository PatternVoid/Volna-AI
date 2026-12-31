// Q4_0 x eight F32 tokens. Pair neighboring logical K slices in one
// SIMD group, retaining the original per-slice FMA chains and reduction.
// Two 18-byte blocks are nine aligned uints, including both F16 scales.
template<short NT>
kernel void kernel_volna_down(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  group [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    typedef mul_mv_mma_q4_0 Q;
    const short NSG = FC_mul_mv_mma_nsg; // logical K slices, 8 or 16
    const uint K = FC_mul_mv_mma_ne00;
    const uint fm = mul_mv_mma_lane_fm(lane);
    const uint fn = mul_mv_mma_lane_fn(lane);
    const uint row = group.x*(8*NT) + fm;
    const uint quarter = fn/2;
    device const uint * weights = (device const uint *) src0 + row*(K/64)*9;
    device const float2 * x = (device const float2 *) src1 + fn*(K/2) + fm;

    float acc[2][NT][2] = {};
    for (uint pair = sg; pair < K/64; pair += NSG/2) {
        ushort2 q[2][NT];
        float d[2][NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const uint * p = weights + (pair + t*8*(K/64))*9 + quarter;
            // Words 0..4 hold [d0,q0], [q1,q2], ... [q7,d1].
            // Words 5..8 hold the four aligned pairs of the second block.
            const uint lo = p[0];
            const uint hi = p[1];
            q[0][t] = ushort2(ushort(lo >> 16), ushort(hi));
            q[1][t] = as_type<ushort2>(p[5]);
            // The four lanes of a matrix row differ in bits 0 and 3.
            const uint first = simd_shuffle(lo, ushort(lane & 22));
            const uint last = simd_shuffle(hi, ushort(lane | 9));
            d[0][t] = float(as_type<half>(ushort(first)));
            d[1][t] = float(as_type<half>(ushort(last >> 16)));
        }

        FOR_UNROLL (short b = 0; b < 2; ++b) {
            device const float2 * xp = x + pair*32 + b*16;
            const float2 a0 = xp[0];
            const float2 a1 = xp[K/2];
            const float2 h0 = Q::prep_b1(xp[8]);
            const float2 h1 = Q::prep_b1(xp[K/2 + 8]);
            simdgroup_float8x8 sums[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                sums[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = (s & 1) ? h0[s/2] : a0[s/2];
                mb.thread_elements()[1] = (s & 1) ? h1[s/2] : a1[s/2];
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 val = Q::frag(q[b][t], s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = val.x;
                    ma.thread_elements()[1] = val.y;
                    simdgroup_multiply_accumulate(sums[t], ma, mb, sums[t]);
                }
            }
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    acc[b][t][e] = fma(d[b][t], sums[t].thread_elements()[e], acc[b][t][e]);
                }
            }
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short b = 0; b < 2; ++b) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const uint i = ((sg*2+b)*NT+t)*64 + lane*2;
            red[i]   = acc[b][t][0];
            red[i+1] = acc[b][t][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // At least 128 physical threads, one for every output of a 16x8 tile.
    const ushort idx = sg*32 + lane;
    if (idx < NT*64) {
        float sum = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sum += red[s*(NT*64) + idx];
        }
        const uint r = group.x*(8*NT) + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
        const uint c = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
        const uint i = c*args.ne0 + r;
        device float * out = (device float *) dst;
        device const float * residual = (device const float *) src2;
        out[i] = FC_mul_mv_mma_add ? sum + residual[i] : sum;
    }
}

template [[host_name("kernel_volna_down_1")]] kernel mul_mv_mma_t kernel_volna_down<1>;
template [[host_name("kernel_volna_down_2")]] kernel mul_mv_mma_t kernel_volna_down<2>;
