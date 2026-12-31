"""Apply an opt-in paired Q4_0 gate/up kernel to a Volna Fusion build."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ENTRY = r"""
    static const bool use_gate = [] {
        const char * flag = std::getenv("VOLNA_GATE");
        return flag && std::strcmp(flag,"1")==0;
    }();
    bool paired = use_gate && volna_tree_parents() &&
        ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size >= 8192 &&
        ggml_metal_get_buffer_id(op->src[0]).offs%4==0 && ggml_metal_get_buffer_id(op->src[1]).offs%4==0 &&
        ggml_metal_get_buffer_id(op->src[2]).offs%8==0;
    const char * name = paired ? "kernel_volna_gate" : "kernel_volna_ffn";"""
DISPATCH = r"""    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,480,1,1,32,paired ? 4 : 8,1);
    if (paired) {
        static const int logged = std::fprintf(stderr,"VOLNA_GATE active\n");
        (void) logged;
    }"""


def integrate(root):
    m = root/'ggml/src/ggml-metal'
    ops, shader = m/'ggml-metal-ops.cpp', m/'kernels/mul_mv_mma.metal'
    src, msl = ops.read_text(), shader.read_text()
    if 'kernel_volna_ffn(' not in msl or 'kernel_volna_gate(' in msl:
        raise ValueError("Apply once after ffn.py without pack.py")
    i = src.index('static int volna_ffn_encode(')
    j = src.index('\n}', i)
    prefix, src, suffix = src[:i], src[i:j], src[j:]
    for key, value in (('    const char * name = "kernel_volna_ffn";', ENTRY),
                       ('ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= 256);',
                        'ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= (paired ? 128 : 256));'),
                       ('    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,480,1,1,32,8,1);', DISPATCH)):
        if src.count(key) != 1:
            raise ValueError("Expected single Q4_0 dispatch near "+key)
        src = src.replace(key, value)
    ops.write_text(prefix+src+suffix)
    shader.write_text(msl+'\n'+(HERE/'gate.metal').read_text())


if __name__ == '__main__':
    integrate(Path(sys.argv[1]))
