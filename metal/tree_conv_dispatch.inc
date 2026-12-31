#include <cstdio>
extern "C" const int32_t * volna_tree_parents();

static int volna_dispatch_tree_conv(ggml_metal_op_t ctx, ggml_tensor * op) {
    GGML_ASSERT(op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56435438);
    const uint32_t taps = uint32_t(op->src[2]->ne[0]);
    GGML_ASSERT(taps == 3 || taps == 7);
    const char * name = taps == 3 ? "kernel_volna_tree_conv3" : "kernel_volna_tree_conv";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) {
        pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    }
    GGML_ASSERT(pipe.pipeline);
    const uint32_t e = uint32_t(op->ne[0]), width = uint32_t(op->ne[1]/taps);
    GGML_ASSERT((width == 8 || width == 15) && op->src[0]->ne[1] == width &&
                op->src[3]->ne[0] == taps*width);
    uint32_t shape[] = {e, width};
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    ggml_metal_encoder_set_bytes(ctx->enc, shape, sizeof(shape), 0);
    for (int i = 0; i < 4; ++i) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[i]), i + 1);
    }
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 5);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (e + 127)/128, width, 1, 128, 1, 1);
    if (volna_tree_parents()) {
        if (width == 15) {
            static const int logged = std::fprintf(stderr, "VOLNA_METAL active tree15\n");
            (void) logged;
        } else {
            static const int logged = std::fprintf(stderr, "VOLNA_METAL active tree8\n");
            (void) logged;
        }
    }
    return 1;
}
