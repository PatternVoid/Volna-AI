// Same arithmetic as volna_convolve<7>. Planes already start at the
// sequence's cache head. Their stride can exceed one snapshot's size.
kernel void kernel_volna_conv_store(
        constant uint4 & shape    [[buffer(0)]],
        device const float * bcx  [[buffer(1)]],
        device const float * old  [[buffer(2)]],
        device const float * w    [[buffer(3)]],
        device const int * ids    [[buffer(4)]],
        device float * out        [[buffer(5)]],
        device float * planes     [[buffer(6)]],
        uint2 gid                 [[thread_position_in_grid]]) {
    constexpr uint taps = 7, d = taps-1;
    const uint e = shape.x, width = shape.y;
    const uint h = gid.x, i = gid.y;
    if (h >= e || i >= width) return;
    device float * snapshot = planes + (width-1-i)*shape.z + h*d;
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < taps; ++j) {
        const uint p = uint(ids[taps*i + j]);
        float v;
        if (p < d) {
            v = old[d*h + p];
        } else {
            const uint k = (p-d)*3*e + h;
            v = bcx[k] * bcx[k + 2*e];
        }
        sum += w[taps*h + j] * v;
        if (j > 0) snapshot[j-1] = v;
    }
    out[i*e + h] = sum * bcx[(3*i+1)*e + h];
}
