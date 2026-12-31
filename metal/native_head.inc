// Only replace b13368's unfused, eight-way F32 MMA projection. The
// existing graph owns all tensors, including the complete logits matrix.
static bool volna_native_head(ggml_metal_op_t ctx, int idx, const ggml_tensor * op) {
    const auto * w = op->src[0];
    if (w->type != GGML_TYPE_Q6_K || w->ne[0] != 2048 || w->ne[1] != 128000) return false;
    static const bool enabled = [] {
        const char * value = std::getenv("VOLNA_NATIVE_HEAD");
        return value && std::strcmp(value, "1") == 0;
    }();
    // Like the fused FFN, this is independently enabled from Wide80.
    if (!enabled || !volna_tree_parents()) return false;

    const auto * x = op->src[1];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->ne[1] != 8 ||
        op->type != GGML_TYPE_F32 || op->ne[0] != 128000 || op->ne[1] != 8 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        w->nb[0] != 210 || w->nb[1] != 1680 || ggml_get_src_scale(op, 0) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        !ggml_metal_op_mul_mat_use_mma(op)) return false;
    const auto * dev = ggml_metal_device_get_props(ctx->dev);
    if (dev->gpu_family < 7 || !dev->has_simdgroup_mm || dev->max_theadgroup_memory_size < 4096) return false;
    if (ctx->use_fusion()) {
        int count = 1;
        if (ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &count) && count > 1) return false;
    }
    const auto weights = ggml_metal_get_buffer_id(w);
    const auto input = ggml_metal_get_buffer_id(x);
    const auto output = ggml_metal_get_buffer_id(op);
    if (!weights.metal || !input.metal || !output.metal ||
        weights.offs % 2 || input.offs % 16 || output.offs % 4) return false;
    // ggml can lower NSG on a resource-constrained device. That would
    // change the summation order, so use the original kernel there.
    const auto ref = ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib, op, false);
    if (ref.nsg != 8 || ref.nr1 != 8) return false;
    const char * name = "kernel_volna_native_head";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    if (!pipe.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipe) < 128) return false;
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    ggml_metal_encoder_set_buffer(ctx->enc, weights, 0);
    ggml_metal_encoder_set_buffer(ctx->enc, input, 1);
    ggml_metal_encoder_set_buffer(ctx->enc, output, 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 8000, 1, 1, 32, 4, 1);
    static const int logged = std::fprintf(stderr, "VOLNA_NATIVE_HEAD active\n");
    (void) logged;
    return true;
}
