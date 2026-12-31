// One DFlash2 causal block. A coefficient is shared by 16 channels.
// Keep both products rounded to F32 before adding the second tap.
kernel void kernel_volna_draft_conv(
        device const float * x      [[buffer(0)]],
        device const float * coeff  [[buffer(1)]],
        device const float * base   [[buffer(2)]],
        device float * dst          [[buffer(3)]],
        constant uint2 & shape      [[buffer(4)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    #pragma clang fp contract(off) reassociate(off)
    const uint h = gid.x, t = gid.y;
    const uint i = t*2048 + h;
    const uint a = shape.x*4096 + h;
    const uint b = t*512 + shape.x*256 + h/16;
    const float first = (coeff[b] + base[a])*x[i];
    if (shape.y == 1) {
        dst[i] = first;
    } else {
        const float prev = t ? x[i-2048] : 0.0f;
        const float second = (coeff[b+128] + base[a+2048])*prev;
        dst[i] = first + second;
    }
}
