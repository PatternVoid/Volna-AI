"""Optional verifier Q4_0 layouts for a fast build after recheck.py."""
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent

HELPERS = r'''
extern "C" ggml_metal_buffer_id volna_body_weights(ggml_metal_buffer_id, ggml_metal_buffer_id);

static int volna_body_mode() {
    static const int mode = [] {
        const char * flag = std::getenv("VOLNA_BODY");
        return flag && flag[0] >= '1' && flag[0] <= '3' && !flag[1] ? flag[0]-'0' : 0;
    }();
    return mode;
}
static bool volna_body_constant(const ggml_tensor * t) {
    return t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
static void volna_body_log() {
    static const int logged = std::fprintf(stderr, "VOLNA_BODY active %d\n", volna_body_mode());
    (void) logged;
}
'''

GATE = r'''    ggml_metal_buffer_id packed = {};
    if (!paired && (volna_body_mode() & 1) && volna_tree_parents() &&
        volna_body_constant(op->src[0]) && volna_body_constant(op->src[1]) &&
        ggml_metal_get_buffer_id(op->src[2]).offs%8 == 0) {
        const auto g = ggml_metal_get_buffer_id(op->src[0]);
        const auto u = ggml_metal_get_buffer_id(op->src[1]);
        if (g.metal && u.metal) packed = volna_body_weights(g, u);
    }
    const char * name = packed.metal ? "kernel_volna_body_ffn" :
                       paired ? "kernel_volna_gate" : "kernel_volna_ffn";'''

DOWN = r'''    auto body_weights = ggml_metal_get_buffer_id(op->src[0]);
    bool body_down = false;
    if ((volna_body_mode() & 2) && down && ne00 == 7680 && ne01 == 2048 &&
        volna_striped() && pipeline.nsg == 16 && pipeline.nr0 == 16 &&
        pipeline.smem == 8192 && volna_body_constant(op->src[0])) {
        const char * base = "kernel_volna_body_down";
        const char * name = fuse_add ? "kernel_volna_body_down_add" : base;
        auto bp = ggml_metal_library_get_pipeline(lib, name);
        if (!bp.pipeline) {
            auto cv = ggml_metal_cv_init();
            ggml_metal_cv_set_bool(cv, fuse_add, FC_MUL_MV_MMA + 5);
            bp = ggml_metal_library_compile_pipeline(lib, base, name, cv);
            ggml_metal_cv_free(cv);
        }
        if (bp.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(bp) >= 512) {
            const auto p = volna_body_weights(body_weights, {});
            if (p.metal) {
                body_weights = p;
                pipeline.pipeline = bp.pipeline;
                body_down = true;
            }
        }
    }'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected fast source near " + old)
    return text.replace(old, new)


def integrate(root):
    m = Path(root)/"ggml/src/ggml-metal"
    ops, device, shader = m/"ggml-metal-ops.cpp", m/"ggml-metal-device.m", m/"kernels/mul_mv_mma.metal"
    cpp, objc, msl = ops.read_text(), device.read_text(), shader.read_text()
    if ("VOLNA_RECHECK vectors" not in cpp or "VOLNA_BODY" in cpp or
            "volna_body_weights" in objc or "kernel_volna_body" in msl):
        raise ValueError("Apply once after the fast patches")
    i = cpp.index("static int volna_ffn_encode(")
    j = cpp.index("\n}", i)
    ffn = once(cpp[i:j], '    const char * name = paired ? "kernel_volna_gate" : "kernel_volna_ffn";', GATE)
    ffn = once(ffn, "    for (int i=0; i<3; ++i)", """    if (packed.metal) ggml_metal_encoder_set_buffer(ctx->enc,packed,0);
    for (int i=packed.metal ? 2 : 0; i<3; ++i)""")
    ffn = once(ffn, "    if (paired) {", "    if (packed.metal) volna_body_log();\n    if (paired) {")
    cpp = cpp[:i] + HELPERS + ffn + cpp[j:]
    i = cpp.index("static int ggml_metal_op_mul_mat_mma(")
    j = cpp.index("\n}", i)
    marker = "    const bool down = volna_down_select(ctx, op, fuse_add, pipeline);"
    down = once(cpp[i:j], marker, marker+"\n"+DOWN)
    down = once(down, "ggml_metal_get_buffer_id(op->src[0]), 1);", "body_weights, 1);")
    down = once(down, "    if (down) volna_down_report", "    if (body_down) volna_body_log();\n    if (down) volna_down_report")
    cpp = cpp[:i] + down + cpp[j:]
    objc += "\n" + (HERE/"body_layout.inc").read_text() + "\n" + (HERE/"body_cache.inc").read_text()
    msl += "\n" + (HERE/"body.metal").read_text()
    device.write_text(objc)
    shader.write_text(msl)
    ops.write_text(cpp)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/body.py LLAMA_ROOT")
    integrate(sys.argv[1])
