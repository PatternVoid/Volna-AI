// LFM3 Q6_K head, 16 vocabulary rows by eight verified positions.
// Adjacent 64-column K slices share their lower and upper quant bytes.
// Let each SIMD group decode both slices, with separate F32 accumulators
// so the original eight partial sums keep their original order.
kernel void kernel_volna_native_head(
        device const block_q6_K * weights [[buffer(0)]],
        device const float4 * input       [[buffer(1)]],
        device float * logits             [[buffer(2)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT = 2;
    const uint m = mul_mv_mma_lane_fm(lane);
    const uint n = mul_mv_mma_lane_fn(lane);
    const uint p = n/2;
    const uint il = (sg & 1)*8 + p;
    const uint lo_offset = (sg & 1)*32 + p*8;
    const uint hi_offset = (sg & 1)*16 + (p & 1)*8;
    const uint first = group.x*16 + m;

    simdgroup_float8x8 acc[NT][2];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short b = 0; b < 2; ++b) {
            acc[t][b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    // Physical SIMD group sg handles logical groups 2*sg and 2*sg+1.
    // The next pair for the same group starts 512 columns later.
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 4; ++step) {
        const uint ib = step*2 + sg/2;
        const uint j = n*512 + step*128 + sg*32 + m*2;
        float4 a[2][2], b[2][2];
        FOR_UNROLL (short slice = 0; slice < 2; ++slice) {
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                a[slice][i] = input[j + slice*16 + i];
                b[slice][i] = input[j + slice*16 + i + 512];
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const block_q6_K * block = weights + (first + 8*t)*8 + ib;
            // Blocks have 210-byte stride. Only ushort alignment is guaranteed.
            device const ushort * ql = (device const ushort *) block->ql + lo_offset;
            device const ushort * qh = (device const ushort *) block->qh + hi_offset;
            const float d0 = float(block->d) * float(block->scales[il]);
            const float d1 = float(block->d) * float(block->scales[il+4]);
            FOR_UNROLL (short part = 0; part < 2; ++part) {
                float4 w[2][2];
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const short k = 2*part + 4*e;
                    const uint lo = as_type<uint>(ushort2(ql[k], ql[k+1]));
                    const uint hi = as_type<uint>(ushort2(qh[k], qh[k+1])) >> (p & 2);
                    const uint v0 = (lo & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4);
                    const uint v1 = ((lo >> 4) & 0x0f0f0f0fu) | (hi & 0x30303030u);
                    w[0][e] = d0*float4(as_type<uchar4>(v0)) - d0*32.0f;
                    w[1][e] = d1*float4(as_type<uchar4>(v1)) - d1*32.0f;
                }
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    FOR_UNROLL (short slice = 0; slice < 2; ++slice) {
                        simdgroup_float8x8 ma, mb;
                        ma.thread_elements()[0] = w[slice][0][i];
                        ma.thread_elements()[1] = w[slice][1][i];
                        mb.thread_elements()[0] = a[slice][part][i];
                        mb.thread_elements()[1] = b[slice][part][i];
                        simdgroup_multiply_accumulate(acc[t][slice], ma, mb, acc[t][slice]);
                    }
                }
            }
        }
    }

    threadgroup float2 sums[8*NT*32];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short slice = 0; slice < 2; ++slice) {
            sums[((sg*2+slice)*NT+t)*32 + lane] =
                float2(acc[t][slice].thread_elements()[0], acc[t][slice].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * red = (threadgroup float *) sums;
    const ushort idx = sg*32 + lane;
    float sum = 0.0f;
    for (short s = 0; s < 8; ++s) {
        sum += red[s*128 + idx];
    }
    const uint row = group.x*16 + (idx/64)*8 + mul_mv_mma_lane_fm((idx%64)/2);
    const uint col = mul_mv_mma_lane_fn((idx%64)/2) + idx%2;
    logits[col*128000 + row] = sum;
}
