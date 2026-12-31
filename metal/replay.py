"""Retile the b13368 dispatch grid without modifying a single vector reduction."""
from pathlib import Path
import sys


SELECT = r'''
    // Run a short strip of output rows for each known position before moving
    // on to the next strip. nr0 is a compile-time constant in these kernels.
    static const int strip = [] {
        const char * v = std::getenv("VOLNA_RECHECK_STRIP");
        if (!v) return 0;
        if (!std::strcmp(v,"4")) return 4;
        if (!std::strcmp(v,"16")) return 16;
        if (!std::strcmp(v,"64")) return 64;
        return 0;
    }();
    const bool interleave = strip && ne11 > 1 && ne11 <= 16 && nr1 == 1 &&
        ne12 == 1 && ne13 == 1 && op->src[1]->type == GGML_TYPE_F32 &&
        (op->src[0]->type==GGML_TYPE_Q4_0 || op->src[0]->type==GGML_TYPE_Q6_K) &&
        ne01 % (strip * nr0 * nsg) == 0 && volna_control_vectors();
    if (interleave) args.nr0 = -strip;
'''

DISPATCH = r'''
    if (interleave) {
        // One Y group per strip. The X coordinate enumerates positions
        // and rows inside a strip. There are no speculative or padded rows.
        ggml_metal_encoder_dispatch_threadgroups(enc, strip*ne11, ne01/(nr0*nsg*strip), 1, 32, nsg, 1);
        static const int log = std::fprintf(stderr,"VOLNA_RECHECK_STRIP active %d\n",strip);
        (void)log;
        return 1;
    }
'''

REMAP = r'''
    if (args.nr0 < 0) {
        const uint strip = uint(-args.nr0);
        tgpig = uint3(tgpig.y * strip + tgpig.x % strip, tgpig.x / strip, 0);
    }
'''


def once(code, key, new):
    if code.count(key)!=1:
        raise ValueError('Unexpected b13368 source near '+key)
    return code.replace(key, new)


def integrate(root):
    metal=Path(root)/'ggml/src/ggml-metal'
    ops=metal/'ggml-metal-ops.cpp'
    shader=metal/'kernels/mul_mv.metal'
    code, source=ops.read_text(), shader.read_text()
    if 'VOLNA_RECHECK vectors' not in code or 'VOLNA_RECHECK_STRIP' in code or 'VOLNA_LOCALITY' in code:
        raise ValueError('Apply once after recheck, without locality')
    start='static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {'
    i=code.index(start)
    j=code.index('\n}',i)
    bind='    ggml_metal_encoder_set_pipeline(enc, pipeline);'
    route='    if (op->src[0]->type == GGML_TYPE_F32 ||'
    part=once(code[i:j],bind,SELECT+bind)
    part=once(part,route,DISPATCH+route)
    code=code[:i]+'extern "C" bool volna_control_vectors();\n'+part+code[j:]
    for typ in ('q4_0','q6_K'):
        i=source.index('kernel void kernel_mul_mv_'+typ+'_f32(')
        j=source.index('\n}',i)
        body=once(source[i:j],'[[simdgroup_index_in_threadgroup]]) {',
                  '[[simdgroup_index_in_threadgroup]]) {'+REMAP)
        source=source[:i]+body+source[j:]
    ops.write_text(code)
    shader.write_text(source)


if __name__=='__main__':
    integrate(sys.argv[1])
