// One weight tile, two confirmed positions. Preserve both the scalar
// quantized dot product and its single-token SIMD reduction.
kernel void kernel_volna_duo(
        constant ggml_metal_kargs_mul_mv & args,
        device const block_q4_0 * w,
        device const float * x,
        device float * out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr = N_R0_Q4_0;
    const int row = (group.x*N_SG_Q4_0+sg)*nr;
    const int pos = group.y*2;
    const int blocks = args.ne00/32;
    const short il = (lane%2)*8;
    float sum[2][nr] = {};
    for (int ib=lane/2; ib<blocks; ib+=16) {
        FOR_UNROLL (short v=0; v<2; ++v) {
            device const float * y=x+(pos+v)*args.ne00+ib*32+il;
            float yl[16], partial[2]={};
            FOR_UNROLL (short i=0; i<8; i+=2) {
                partial[0] += y[i]+y[i+1];
                yl[i] = y[i];
                yl[i+1] = y[i+1]/256.f;
                partial[1] += y[i+16]+y[i+17];
                yl[i+8] = y[i+16]/16.f;
                yl[i+9] = y[i+17]/4096.f;
            }
            FOR_UNROLL (short j=0; j<nr; ++j)
                sum[v][j] += block_q_n_dot_y(w+(row+j)*blocks+ib,partial[0]+partial[1],yl,il);
        }
    }
    FOR_UNROLL (short v=0; v<2; ++v) {
        FOR_UNROLL (short j=0; j<nr; ++j) {
            const float total=simd_sum(sum[v][j]);
            if (!lane) out[(pos+v)*args.ne0+row+j]=total;
        }
    }
}
