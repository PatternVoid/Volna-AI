// The intermediate is private to a single producer/consumer pair on one
// encoder. Only change its layout after BOTH kernels have been validated.
extern "C" bool volna_control_vectors();
static bool volna_pass3_prepare(ggml_metal_op_t ctx, int idx, ggml_metal_pipeline_with_params & gate) {
    static const bool enabled = [] {
        const char * f = std::getenv("VOLNA_PASS3");
        return f && std::strcmp(f, "1") == 0;
    }();
    if (!enabled || idx + 1 >= ctx->n_nodes() || !ctx->pass3_private(idx) ||
        !volna_tree_parents() || volna_control_vectors() || ctx->use_capture ||
        !volna_striped() || volna_body_mode() != 1) return false;

    const auto * middle = ctx->node(idx);
    const auto * down = ctx->node(idx + 1);
    if (down->op != GGML_OP_MUL_MAT || !(down->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        down->src[1] != middle || !down->src[0] || down->src[0]->ne[0] != 7680 ||
        down->src[0]->ne[1] != 2048 || down->src[0]->type != GGML_TYPE_Q4_0 ||
        !ggml_metal_op_mul_mat_use_mma(down) || ggml_metal_get_buffer_id(middle).offs % 16 ||
        ggml_get_op_params_i32(down, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;

    int n = 1;
    const auto * fusion = ctx->use_fusion() ?
        ctx->can_fuse(idx + 1, GGML_METAL_FUSION_FULL, &n) : nullptr;
    const bool add = fusion && n > 1 && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_ADD;
    auto ref = ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib, down, add);
    if (!volna_down_select(ctx, down, add, ref) || ref.nsg != 16 || ref.nr0 != 16 ||
        ref.nr1 != 8 || ref.smem != 8192) return false;

    const char * src = "kernel_volna_pass3_gate";
    auto producer = ggml_metal_library_get_pipeline(ctx->lib, src);
    if (!producer.pipeline) producer = ggml_metal_library_compile_pipeline(ctx->lib, src, src, nullptr);
    if (!producer.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(producer) < 256)
        return false;

    const char * base = "kernel_volna_pass3_down";
    const char * name = add ? "kernel_volna_pass3_down_add" : base;
    auto consumer = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!consumer.pipeline) {
        auto cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, add, FC_MUL_MV_MMA + 5);
        consumer = ggml_metal_library_compile_pipeline(ctx->lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    if (!consumer.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(consumer) < 512)
        return false;

    gate = producer;
    ctx->pass3_next = down;
    ctx->pass3_add = add;
    ctx->pass3_pipe = consumer;
    return true;
}
