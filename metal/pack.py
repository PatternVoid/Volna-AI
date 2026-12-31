"""Optional immutable Q4_0 layout for native tree8 after stream.py."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def once(text, key, value):
    if text.count(key) != 1:
        raise ValueError("Unexpected b13368 source near "+key)
    return text.replace(key, value)


LOAD = """
struct volna_tile {
    uint4 values[32];
    half4 scales[8];
};

inline void volna_load(device const volna_tile * x, int ib, ushort lane, ushort fm,
                       thread ushort2 * q, thread float * d) {
    const uint4 v = x[ib].values[lane];
    const float4 s = float4(x[ib].scales[fm]);
    FOR_UNROLL (short i=0;i<4;++i) {
        q[i] = as_type<ushort2>(v[i]);
        d[i] = s[i];
    }
}
"""
DISPATCH = """
    struct ggml_metal_buffer_id packed = {};
    static const bool enabled = [] {
        const char * flag = std::getenv("VOLNA_PACK");
        return flag && std::strcmp(flag, "1")==0;
    }();
    if (enabled && volna_tree_parents() && op->src[0]->buffer && op->src[1]->buffer &&
        ggml_backend_buffer_get_usage(op->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_get_usage(op->src[1]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        packed = volna_pack_pair(ggml_metal_get_buffer_id(op->src[0]), ggml_metal_get_buffer_id(op->src[1]));
    }
    const char * name = packed.metal ? "kernel_volna_pack" : "kernel_volna_ffn";"""
BIND = """
    if (packed.metal) {
        ggml_metal_encoder_set_buffer(ctx->enc,packed,0);
        static const int logged = std::fprintf(stderr, "VOLNA_PACK active\\n");
        (void)logged;
    }
    for (int i=packed.metal ? 2 : 0; i<3; ++i)"""


def integrate(root):
    m=root/'ggml/src/ggml-metal'
    dev, ops, shader = (m/f for f in ('ggml-metal-device.m', 'ggml-metal-ops.cpp', 'kernels/mul_mv_mma.metal'))
    s=shader.read_text()
    begin=s.index('kernel void kernel_volna_ffn(')
    k=s[begin:s.index('\n}',begin)+2]
    k=once(k,"kernel_volna_ffn","kernel_volna_pack")
    k=k[:k.index('        device const ushort * gate')]+'        device const volna_tile * packed [[buffer(0)]],\n'+k[k.index('        device const float * input'):]
    k=k[:k.index('    device const ushort * x[NT]')]+'    device const volna_tile * x = packed + group.x*64;\n'+k[k.index('    device const float2 * y[RT]'):]
    k=once(k,'    constexpr short us_blk = sizeof(typename Q::block)/2;', '')
    for i in ('ib0','ibn'):
        k=once(k,f'load_mma_blk_a<Q, NT>(x, {i}*us_blk, tile.fn, q, d);',
               f'volna_load(x, {i}, tiisg, tile.fm, q, d);')
    src=ops.read_text()
    i,j=src.index('static int volna_ffn_encode('),src.index('static int ggml_metal_op_encode_impl(')
    f=once(src[i:j],'    const char * name = "kernel_volna_ffn";',DISPATCH)
    f=once(f,'    for (int i=0; i<3; ++i)',BIND)
    header='extern "C" ggml_metal_buffer_id volna_pack_pair(ggml_metal_buffer_id, ggml_metal_buffer_id);\n'
    if 'volna_pack_pair' in src or 'kernel_volna_pack' in s: raise ValueError('Already patched')
    ops.write_text(src[:i]+header+f+src[j:])
    dev.write_text(dev.read_text()+'\n'+(HERE/'pack.inc').read_text())
    shader.write_text(s+'\n'+LOAD+k+'\n')


if __name__=='__main__':
    integrate(Path(sys.argv[1]))
