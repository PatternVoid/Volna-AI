"""Opt-in DFlash2 dynamic convolution for Metal, after the Wide patches."""
from pathlib import Path
import sys


GRAPH = r"""
#ifdef __APPLE__
    static const bool volna_draft_fuse = [] {
        const char * env = std::getenv("VOLNA_DRAFT_FUSE");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (volna_draft_fuse && n_blocks == 1 && n_tokens >= 1 && n_tokens <= 16 &&
        hidden_size == 2048 && group_size == 16 && kernel_size == 2 &&
        hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32 &&
        ggml_is_matrix(hidden) && ggml_is_matrix(dynamic) && dynamic->ne[0] == 512 &&
        dynamic->ne[1] == n_tokens && base->ne[0] == 2048 && base->ne[1] == 2 &&
        base->ne[2] == 2 && base->ne[3] == 1 && ggml_is_contiguous(base)) {
        ggml_tensor * args[] = {hidden, dynamic, base};
        auto * fused = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2048, n_tokens, 1, 1, args, 3,
            [](ggml_tensor * out, int ith, int nth, void *) {
                const int s = out->op_params[GGML_INTERNAL_OP_PARAMS + 1];
                const float * x = (const float *) out->src[0]->data;
                const float * c = (const float *) out->src[1]->data + s*256;
                const float * w = (const float *) out->src[2]->data + s*4096;
                float * dst = (float *) out->data;
                for (int t = ith; t < out->ne[1]; t += nth) {
                    for (int h = 0; h < 2048; ++h) {
                        const int i = t*2048 + h, b = t*512 + h/16;
                        const volatile float first = (c[b] + w[h])*x[i];
                        if (out->ne[1] == 1) {
                            dst[i] = first;
                        } else {
                            const volatile float second = (c[b+128] + w[h+2048])*(t ? x[i-2048] : 0.0f);
                            dst[i] = first + second;
                        }
                    }
                }
            }, GGML_N_TASKS_MAX, nullptr);
        fused->op_params[GGML_INTERNAL_OP_PARAMS] = 0x56444332;
        fused->op_params[GGML_INTERNAL_OP_PARAMS + 1] = side;
        return fused;
    }
#endif
"""

ACCEPT = """            if (op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56444332)
                return op->type == GGML_TYPE_F32 && op->ne[0] == 2048 && op->ne[1] >= 1 && op->ne[1] <= 16 &&
                    op->src[0] && op->src[1] && op->src[2] &&
                    op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                    op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
"""

DISPATCH = r"""            if (node->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56444332) {
                const char * name = "kernel_volna_draft_conv";
                auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
                if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
                GGML_ASSERT(pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= 128);
                uint32_t shape[] = {uint32_t(node->op_params[GGML_INTERNAL_OP_PARAMS+1]), uint32_t(node->ne[1])};
                ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
                for (int i = 0; i < 3; ++i)
                    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(node->src[i]), i);
                ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(node), 3);
                ggml_metal_encoder_set_bytes(ctx->enc, shape, sizeof(shape), 4);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 16, shape[1], 1, 128, 1, 1);
                static const int logged = std::fprintf(stderr, "VOLNA_DRAFT_FUSE active\n");
                (void) logged;
                break;
            }
"""


def integrate(root):
    root = Path(root)
    metal = root / "ggml/src/ggml-metal"
    graph = root / "src/models/dflash2.cpp"
    dev = metal / "ggml-metal-device.m"
    ops = metal / "ggml-metal-ops.cpp"
    msl = metal / "kernels/mul_mv.metal"
    key = "        case GGML_OP_CUSTOM:\n"
    anchor = "    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);"
    files = {p: p.read_text() for p in (graph, dev, ops, msl)}
    if any("0x56444332" in s or "kernel_volna_draft_conv" in s for s in files.values()):
        raise ValueError("DFlash2 convolution patch already present")
    for p, old, new in ((dev, key, key+ACCEPT), (ops, key, key+DISPATCH), (graph, anchor, GRAPH+anchor)):
        if files[p].count(old) != 1:
            raise ValueError(f"Unexpected b13368 source in {p}")
        files[p] = files[p].replace(old, new)
    files[graph] = "#include <cstdlib>\n#include <cstring>\n" + files[graph]
    files[msl] += "\n" + Path(__file__).with_suffix(".metal").read_text()
    for p, source in files.items():
        p.write_text(source)


if __name__ == "__main__":
    integrate(sys.argv[1])
