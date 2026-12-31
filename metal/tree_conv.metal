// One fused pass over B,C,X and the gathered state. Nodes at the same
// depth do not communicate: ids identifies each complete causal window.
#include <metal_stdlib>
using namespace metal;

template<uint taps>
inline void volna_convolve(uint2 shape, device const float * bcx, device const float * old,
                           device const float * w, device const int * ids, device float * out, uint2 gid) {
    constexpr uint d = taps-1;
    const uint e = shape.x, width = shape.y;
    const uint h = gid.x, i = gid.y;
    if (h >= e || i >= width) return;
    device float * snapshot = out + width*e + ((width-1-i)*e + h)*d;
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

kernel void kernel_volna_tree_conv(
        constant uint2 & shape    [[buffer(0)]],
        device const float * bcx  [[buffer(1)]],
        device const float * old  [[buffer(2)]],
        device const float * w    [[buffer(3)]],
        device const int * ids    [[buffer(4)]],
        device float * out        [[buffer(5)]],
        uint2 gid                 [[thread_position_in_grid]]) {
    volna_convolve<7>(shape, bcx, old, w, ids, out, gid);
}

kernel void kernel_volna_tree_conv3(
        constant uint2 & shape    [[buffer(0)]],
        device const float * bcx  [[buffer(1)]],
        device const float * old  [[buffer(2)]],
        device const float * w    [[buffer(3)]],
        device const int * ids    [[buffer(4)]],
        device float * out        [[buffer(5)]],
        uint2 gid                 [[thread_position_in_grid]]) {
    volna_convolve<3>(shape, bcx, old, w, ids, out, gid);
}
