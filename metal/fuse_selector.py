"""Opt-in Metal lattice for 8-token DFlash2 drafts. Run after --wide."""
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent

GRAPH = r"""
    // Keep the original top-k, unary gather and shortlist translation. Both
    // transition tables expect target vocabulary IDs, including the anchor.
    static const bool fuse_selector = [] {
        const char * value = std::getenv("VOLNA_SELECTOR");
        return value && std::strcmp(value, "1") == 0;
    }();
    auto * prev_w = model.dflash_selector_prev;
    auto * next_w = model.dflash_selector_next;
    auto dense = [](const ggml_tensor * t, ggml_type type, int64_t width, int64_t rows) {
        return t && t->type == type && t->ne[0] == width && t->ne[1] == rows &&
               ggml_is_matrix(t) && ggml_is_contiguous(t);
    };
    if (fuse_selector && n_blocks == 1 && n_tokens == 8 && block_size == 8 &&
        n_embd == 2048 && rank == 256 && top_k == 16 &&
        !(hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) &&
        dense(prev_w, GGML_TYPE_Q8_0, 256, 128000) &&
        dense(next_w, GGML_TYPE_Q8_0, 256, 128000) &&
        dense(gate, GGML_TYPE_F32, 256, 8) && dense(candidates, GGML_TYPE_I32, 16, 8) &&
        dense(unary, GGML_TYPE_F32, 16, 8) && dense(tokens, GGML_TYPE_I32, 8, 1)) {
        ggml_tensor * srcs[] = {prev_w, next_w, gate, candidates, unary, tokens};
        auto * lattice = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2048, 8, 1, 1, srcs, 6,
                [](ggml_tensor *, int, int, void *) { GGML_ABORT("VOLNA_SELECTOR requires Metal"); },
                1, nullptr);
        lattice->op_params[GGML_INTERNAL_OP_PARAMS] = 0x56534c38;
        g.cb(lattice, "dflash2_lattice", -1);
        res->t_h_nextn = lattice;
        ggml_build_forward_expand(g.gf, lattice);
        return;
    }
"""

ACCEPT = """            if (op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56534c38)
                return has_simdgroup_reduction && op->type == GGML_TYPE_F32 &&
                    op->ne[0] == 2048 && op->ne[1] == 8 &&
                    op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] && op->src[5] &&
                    op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_Q8_0 &&
                    op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_I32 &&
                    op->src[4]->type == GGML_TYPE_F32 && op->src[5]->type == GGML_TYPE_I32;
"""

DISPATCH = r"""
static int volna_selector_encode(ggml_metal_op_t ctx, ggml_tensor * op) {
    const char * name = "kernel_volna_selector";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    GGML_ASSERT(pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= 256);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    for (int i = 0; i < 6; ++i)
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[i]), i);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 6);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 32, 8, 1, 32, 8, 1);
    static const int recorded = std::fprintf(stderr, "VOLNA_SELECTOR active\n");
    (void) recorded;
    return 1;
}
"""


def once(code, key, replacement):
    if code.count(key) != 1:
        raise ValueError("Unexpected source near " + key)
    return code.replace(key, replacement)


def integrate(root):
    root = Path(root)
    metal = root / "ggml/src/ggml-metal"
    model = root / "src/models/dflash2.cpp"
    dev = metal / "ggml-metal-device.m"
    ops = metal / "ggml-metal-ops.cpp"
    msl = metal / "kernels/mul_mv.metal"
    cpp = model.read_text()
    if "volna_ids" not in cpp or "VOLNA_SELECTOR" in cpp:
        raise ValueError("Apply once after metal/integrate.py --wide")
    gate = "    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);\n"
    cpp = once(cpp, gate, gate + GRAPH)
    case = "        case GGML_OP_CUSTOM:\n"
    accept = once(dev.read_text(), case, case + ACCEPT)
    call = "            if (node->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56534c38) { n_fuse = volna_selector_encode(ctx, node); break; }\n"
    enc = once(ops.read_text(), case, case + call)
    key = "static int ggml_metal_op_encode_impl("
    enc = once(enc, key, DISPATCH + "\n" + key)
    shader = msl.read_text() + "\n" + (HERE / "fuse_selector.metal").read_text()
    for path, text in ((model, cpp), (dev, accept), (ops, enc), (msl, shader)):
        path.write_text(text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/fuse_selector.py LLAMA_ROOT")
    integrate(sys.argv[1])
