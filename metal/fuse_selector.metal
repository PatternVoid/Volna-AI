// One SIMD group per (predecessor, successor), 8 groups per threadgroup.
// Each lane visits the same component of all eight Q8_0 blocks.
kernel void kernel_volna_selector(
        device const block_q8_0 * predecessor [[buffer(0)]],
        device const block_q8_0 * successor   [[buffer(1)]],
        device const float * gate             [[buffer(2)]],
        device const int * ids                [[buffer(3)]],
        device const float * unary            [[buffer(4)]],
        device const int * tokens             [[buffer(5)]],
        device float * lattice                [[buffer(6)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint pos = group.y;
    device float * row = lattice + pos*2048;
    const uint pair_idx = group.x*8 + sg;
    const uint slot = pair_idx*32 + lane;
    if (pos == 0) {
        if (slot < 2048) row[slot] = 0.0f;
        return;
    }
    if (slot < 16) row[slot] = float(ids[pos*16 + slot]);
    if (slot >= 272 && slot < 2048) row[slot] = 0.0f;

    const uint pred = pair_idx / 16;
    const uint succ = pair_idx % 16;
    if (pos == 1 && pred != 0) return;
    const uint a = uint(pos == 1 ? tokens[0] : ids[(pos-1)*16 + pred]);
    const uint b = uint(ids[pos*16 + succ]);
    float sum = 0.0f;
    if (a < 128000 && b < 128000) {
        FOR_UNROLL (uint k = 0; k < 8; ++k) {
            device const block_q8_0 & x = predecessor[a*8 + k];
            device const block_q8_0 & y = successor[b*8 + k];
            const float u = float(x.d) * float(x.qs[lane]);
            const float v = float(y.d) * float(y.qs[lane]);
            sum += (u * gate[pos*256 + k*32 + lane]) * v;
        }
    }
    const float value = simd_sum(sum) + unary[pos*16 + succ];
    if (pos == 1) {
        // A single anchor conditions all 16 predecessor slots at position 1.
        if (lane < 16) row[16 + 16*lane + succ] = value;
    } else if (lane == 0) {
        row[16 + pair_idx] = value;
    }
}
