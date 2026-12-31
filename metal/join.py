"""Join the three independent LFM3 attention projections for an eight-token Metal graph."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

GRAPH = r"""
        auto [q, k, v] = [&]() -> llm_graph_qkv {
            static const bool use_join = [] {
                const char * value = std::getenv("VOLNA_JOIN");
                return value && !std::strcmp(value, "1");
            }();
            auto & layer = model.layers[il];
            auto compatible = [&](ggml_tensor * w, int rows) {
                return w && w->type == GGML_TYPE_Q4_0 && w->ne[0] == 2048 && w->ne[1] == rows &&
                       ggml_is_matrix(w) && ggml_is_contiguous(w) && !get_weight_scale(w) &&
                       !get_input_scale(w) && build_hadamard_input(w, cur_in) == cur_in;
            };
            if (!use_join || decision || !volna_tree_graph() || n_tokens != 8 || !loras->empty() ||
                n_embd_head != 128 || n_head_il != 16 || n_head_kv != 4 || layer.wqkv ||
                layer.wq_b || layer.wk_b || layer.wv_b || hparams.f_clamp_kqv > 0.0f ||
                cur_in->type != GGML_TYPE_F32 || cur_in->ne[0] != 2048 || cur_in->ne[1] != 8 ||
                !ggml_is_matrix(cur_in) || !ggml_is_contiguous(cur_in) ||
                !compatible(layer.wq, 2048) || !compatible(layer.wk, 512) || !compatible(layer.wv, 512)) {
                return build_qkv(layer, cur_in, n_embd_head, n_head_il, n_head_kv, il);
            }
            ggml_tensor * inputs[] = {layer.wq, layer.wk, layer.wv, cur_in};
            // Three complete F32 matrices in a single allocation. Each view has
            // exactly the same strides as its independent projection.
            auto * all = ggml_custom_4d(ctx0, GGML_TYPE_F32, 3072, 8, 1, 1, inputs, 4,
                [](ggml_tensor *, int, int, void *) { GGML_ABORT("VOLNA_JOIN requires Metal"); }, 1, nullptr);
            all->op_params[GGML_INTERNAL_OP_PARAMS] = 0x564a5138;
            cb(all, "volna_join", il);
            auto view = [&](int heads, size_t offset) {
                return ggml_view_3d(ctx0, all, 128, heads, 8, 128*sizeof(float),
                                    128*heads*sizeof(float), offset*8*sizeof(float));
            };
            llm_graph_qkv out = {view(16, 0), view(4, 2048), view(4, 2560)};
            cb(out.q, "Qcur", il);
            cb(out.k, "Kcur", il);
            cb(out.v, "Vcur", il);
            return out;
        }();"""

ACCEPT = r"""            if (op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x564a5138) {
                if (!has_simdgroup_mm || op->type != GGML_TYPE_F32 || op->ne[0] != 3072 ||
                    op->ne[1] != 8 || !ggml_is_matrix(op) || !ggml_is_contiguous(op)) return false;
                for (int i = 0; i < 4; ++i) {
                    const struct ggml_tensor * t = op->src[i];
                    if (!t || !ggml_is_contiguous(t) || !ggml_is_matrix(t) || t->ne[0] != 2048 ||
                        t->ne[1] != (i == 0 ? 2048 : i == 3 ? 8 : 512) ||
                        t->type != (i == 3 ? GGML_TYPE_F32 : GGML_TYPE_Q4_0)) return false;
                }
                return true;
            }
"""

DISPATCH = r"""
static int volna_join_encode(ggml_metal_op_t ctx, ggml_tensor * op) {
    static const bool striped = [] {
        const char * value = std::getenv("VOLNA_JOIN2");
        return value && !std::strcmp(value, "1");
    }();
    const char * name = striped ? "kernel_volna_join2" : "kernel_volna_join";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    GGML_ASSERT(pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= (striped ? 512 : 256));
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    for (int i = 0; i < 4; ++i) {
        const auto buffer = ggml_metal_get_buffer_id(op->src[i]);
        GGML_ASSERT(buffer.offs % (i == 3 ? 8 : 4) == 0);
        ggml_metal_encoder_set_buffer(ctx->enc, buffer, i);
    }
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 4);
    if (striped) {
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 256, 1, 1, 32, 16, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 192, 1, 1, 32, 8, 1);
    }
    if (volna_tree_parents()) {
        static const int recorded = std::fprintf(stderr, "VOLNA_JOIN active\n");
        (void) recorded;
        if (striped) {
            static const int v2 = std::fprintf(stderr, "VOLNA_JOIN2 active\n");
            (void) v2;
        }
    }
    return 1;
}
"""


def once(text, key, value):
    if text.count(key) != 1:
        raise ValueError("Unexpected b13368 source near " + key)
    return text.replace(key, value)


def integrate(root):
    root = Path(root)
    metal = root / "ggml/src/ggml-metal"
    model, device = root / "src/models/lfm3.cpp", metal / "ggml-metal-device.m"
    ops, shader = metal / "ggml-metal-ops.cpp", metal / "kernels/mul_mv_mma.metal"
    cpp, dev, enc, msl = (p.read_text() for p in (model, device, ops, shader))
    if ("kernel_volna_down(" not in msl or "kernel_volna_gate(" not in msl or
            "kernel_volna_join" in msl or "volna_down_select(" not in enc):
        raise ValueError("Apply once after down.py and gate.py")
    # Reuse the paired Q4_0 loop, including its accumulation order and aligned reads.
    start = msl.index("    float acc[2][NT][2] = {};", msl.index("kernel void kernel_volna_down("))
    end = msl.index("    threadgroup float * red", start)
    extra = once((HERE / "join.metal").read_text(), "    // VOLNA_DOWN_BODY", msl[start:end])
    start = msl.index("    float2 acc[NT] = {};", msl.index("kernel void kernel_volna_stripe("))
    end = msl.index("    // Use one aligned write", start)
    extra += "\n" + once((HERE / "join2.metal").read_text(), "    // VOLNA_STRIPE_BODY", msl[start:end])
    cpp = once(cpp, "        auto [q, k, v] = build_qkv(model.layers[il], cur_in, n_embd_head, n_head_il, n_head_kv, il);", GRAPH)
    custom = "        case GGML_OP_CUSTOM:\n"
    dev = once(dev, custom, custom + ACCEPT)
    anchor = "static int ggml_metal_op_encode_impl("
    enc = once(enc, anchor, DISPATCH + "\n" + anchor)
    enc = once(enc, custom, custom +
               "            if (node->op_params[GGML_INTERNAL_OP_PARAMS] == 0x564a5138) { n_fuse = volna_join_encode(ctx, node); break; }\n")
    for path, text in ((model, cpp), (device, dev), (ops, enc), (shader, msl + "\n" + extra)):
        path.write_text(text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/join.py LLAMA_ROOT")
    integrate(sys.argv[1])
