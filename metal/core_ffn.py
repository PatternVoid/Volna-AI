"""Install the opt-in, single-position LFM3 Q4_0 gate/up/SwiGLU after metal/ffn.py."""
from argparse import ArgumentParser
from pathlib import Path


def once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Expected b13368 with Volna FFN near " + anchor)
    return text.replace(anchor, replacement)


GRAPH_MODE = r"""
    static const bool enable_single_ffn = [] {
        const char * value = std::getenv("VOLNA_CORE_FFN");
        return value && !std::strcmp(value, "1");
    }();
    bool single_ffn = false;
    if (enable_single_ffn && !decision && n_tokens == 1) {
        // A one-token prefill and a decode can otherwise reuse the same graph.
        // Guard both transitions, including a switch back to ordinary prefill.
        struct decode_mode final : llm_graph_input_i {
            const bool active;
            explicit decode_mode(bool value) : active(value) {}
            void set_input(const llama_ubatch *) override {}
            bool can_reuse(const llm_graph_params &) override {
                return active == volna_single_decode();
            }
        };
        single_ffn = volna_single_decode();
        res->add_input(std::make_unique<decode_mode>(single_ffn));
    }
"""


def graph(text):
    # Keep every existing LoRA, quantization, layout and activation check.
    decl = 'extern "C" bool volna_tree_graph();'
    text = once(text, decl, decl + '\nextern "C" bool volna_single_decode();')
    loop = '    for (int il = 0; il < n_layer; ++il) {'
    text = once(text, loop, GRAPH_MODE + loop)
    text = once(text, 'if (fuse_ffn && !decision && volna_tree_graph() && loras->empty()',
                'if (!decision && (single_ffn || (fuse_ffn && volna_tree_graph())) && loras->empty()')
    text = once(text, 'ffn_norm_out->ne[1] == 8', 'ffn_norm_out->ne[1] == (single_ffn ? 1 : 8)')
    text = once(text, 'GGML_TYPE_F32, 7680, 8, 1, 1, srcs, 3,',
                'GGML_TYPE_F32, 7680, single_ffn ? 1 : 8, 1, 1, srcs, 3,')
    return once(text, 'glu->op_params[GGML_INTERNAL_OP_PARAMS] = 0x56464638;',
                'glu->op_params[GGML_INTERNAL_OP_PARAMS] = single_ffn ? 0x56464631 : 0x56464638;')


ACCEPT = """            if (op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56464631)
                return has_simdgroup_reduction && op->type == GGML_TYPE_F32 &&
                    op->ne[0] == 7680 && ggml_is_vector(op) && ggml_is_contiguous(op) &&
                    op->src[0] && op->src[1] && op->src[2] &&
                    op->src[0]->type == GGML_TYPE_Q4_0 && op->src[1]->type == GGML_TYPE_Q4_0 &&
                    op->src[0]->ne[0] == 2048 && op->src[0]->ne[1] == 7680 &&
                    ggml_is_matrix(op->src[0]) && ggml_are_same_shape(op->src[0], op->src[1]) &&
                    ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                    op->src[2]->type == GGML_TYPE_F32 && op->src[2]->ne[0] == 2048 &&
                    ggml_is_vector(op->src[2]) && ggml_is_contiguous(op->src[2]);
"""

ENCODE = r"""
static int volna_core_ffn_encode(ggml_metal_op_t ctx, ggml_tensor * op) {
    const char * name = "kernel_volna_core_ffn";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    GGML_ASSERT(pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= 64);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    for (int i = 0; i < 3; ++i)
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[i]), i);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 7680 / 4, 1, 1, 32, 2, 1);
    static const int logged = std::fprintf(stderr, "VOLNA_CORE_FFN active\n");
    (void) logged;
    return 1;
}

"""

KERNEL = """
// One SIMD group produces two gate/up pairs. Each lane visits the same halves
// of the same Q4_0 blocks as the b13368 single-vector matmul.
kernel void kernel_volna_core_ffn(
        device const block_q4_0 * gate [[buffer(0)]],
        device const block_q4_0 * up [[buffer(1)]],
        device const float * y [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH, NQ = 16, NR0 = 4;
    constexpr int nb = 2048 / QK4_0;
    const uint row0 = group.x * 4 + sgitg * 2;
    device const block_q4_0 * ax[NR0];
    ax[0] = gate + row0 * nb;
    ax[1] = ax[0] + nb;
    ax[2] = up + row0 * nb;
    ax[3] = ax[2] + nb;
    // CORE_ACCUMULATE
    FOR_UNROLL (short row = 0; row < 2; ++row) {
        const float g = simd_sum(sumf[row]);
        const float u = simd_sum(sumf[row + 2]);
        if (tiisg == 0) {
            const float silu = g / (1.0f + exp(-g));
            dst[row0 + row] = silu * u;
        }
    }
}
"""


def shader(text):
    # Borrow the stock lane mapping, activation loads, scales and dot-product
    # order directly from the scalar matvec, never the eight-position MMA.
    start = text.index('void mul_vec_q_n_f32_impl(')
    begin = text.index('    float sumf[NR0] = {0.f};', start)
    end = text.index('    device float * dst_f32', begin)
    body = text[begin:end].rstrip()
    if ('block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il)' not in body
            or 'ib += NQ)' not in body or 'args.' in body):
        raise ValueError("Unexpected b13368 Q4_0 single-vector kernel")
    return text + once(KERNEL, '    // CORE_ACCUMULATE', body)


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    model = Path(root) / "src/models/lfm3.cpp"
    ops = metal / "ggml-metal-ops.cpp"
    device = metal / "ggml-metal-device.m"
    msl = metal / "kernels/mul_mv.metal"
    custom = "        case GGML_OP_CUSTOM:\n"
    dispatch = ("            if (node->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56464631) "
                "{ n_fuse = volna_core_ffn_encode(ctx, node); break; }\n")
    anchor = "static int volna_ffn_encode("
    code = once(ops.read_text(), anchor, ENCODE + anchor)
    changes = {model: graph(model.read_text()), msl: shader(msl.read_text()),
               device: once(device.read_text(), custom, custom + ACCEPT),
               ops: once(code, custom, custom + dispatch)}
    for path, value in changes.items():
        path.write_text(value)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    integrate(parser.parse_args().root)
