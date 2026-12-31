// Inserted immediately before ggml_metal_op_mul_mat_impl in b13368.
// Stay inside the ggml encoder so that dependencies, buffer lifetimes and
// Metal command ordering are still handled by the upstream graph scheduler.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef VOLNA_WIDE_BUILD
// Only the statically linked Wide worker exports this. An 80-token prefill
// must neither trigger the experimental path nor count as a verified block.
extern "C" bool volna_is_verifying();
#endif

static bool volna_dispatch(ggml_metal_op_t ctx, int idx, const ggml_tensor * op) {
    static const char * mode = std::getenv("VOLNA_METAL");
#ifdef VOLNA_WIDE_BUILD
    static const bool wide = mode && std::strcmp(mode, "wide") == 0;
    if (!wide || !volna_is_verifying()) return false;
#else
    constexpr bool wide = false;
    static const bool enabled = mode && std::strcmp(mode, "on") == 0;
    if (!enabled) return false;
#endif

    const auto * w = op->src[0];
    const auto * x = op->src[1];
    const auto * dev = ggml_metal_device_get_props(ctx->dev);
    // ggml-metal uses 32-lane SIMD groups on Apple GPUs. The local validator
    // additionally checks threadExecutionWidth on all enabled pipelines.
    if (dev->gpu_family < 7 || !dev->has_simdgroup_reduction ||
        w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 ||
        op->type != GGML_TYPE_F32 || ggml_get_src_scale(op, 0) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;

    const int64_t k = w->ne[0], m = w->ne[1], n = x->ne[1];
    // Restrict indexing and traffic to LFM3 projection sizes. In particular
    // the Q6_K vocabulary head and long prefill stay on the stock backend.
    if (!((k == 2048 && (m == 512 || m == 2048 || m == 6144 || m == 7680)) ||
          ((k == 7680 || k == 6144) && m == 2048))) return false;
    const bool eight = wide && n == 8;
    const bool full = wide && n == 80;
    if (full && ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED &&
                ggml_prec_get_src(op, 1) != GGML_PREC_F16) return false;
    if (full && (!dev->has_simdgroup_mm || dev->max_theadgroup_memory_size < 6656 ||
                 m % 64 || k % 32)) return false;
    if (n < 1 || (n > 16 && !full) || x->ne[0] != k || op->ne[0] != m || op->ne[1] != n ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        w->nb[0] != 18 || x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
    if (ctx->use_fusion() && n > 1) {
        int count = 1;
        if (ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &count) && count > 1) return false;
    }

    const auto weights = ggml_metal_get_buffer_id(w);
    const auto input = ggml_metal_get_buffer_id(x);
    const auto output = ggml_metal_get_buffer_id(op);
    if (!weights.metal || !input.metal || !output.metal ||
        weights.offs % 4 || input.offs % 16 || output.offs % (full ? 16 : 4)) return false;
    const char * name = full ? "kernel_mul_mm_volna_q4_wide80" :
                        eight ? "kernel_mul_mv_volna_q4_eight" :
                        n == 1 ? "kernel_mul_mv_volna_q4_single" : "kernel_mul_mv_volna_q4_tile";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) {
        pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    }
    if (!pipe.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipe) < 128) return false;

    uint32_t dims[] = { uint32_t(k), uint32_t(m), uint32_t(n) };
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    ggml_metal_encoder_set_bytes(ctx->enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, weights, 1);
    ggml_metal_encoder_set_buffer(ctx->enc, input, 2);
    ggml_metal_encoder_set_buffer(ctx->enc, output, 3);
    const int groups_x = full ? int(m / 64) : int((m + 3) / 4);
    const int groups_y = full ? 2 : eight ? 1 : int((n + 3) / 4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, groups_x, groups_y, 1, 32, 4, 1);
    // C++ local static initialization logs just once per pipeline and process.
    if (full) {
        static const int logged = std::fprintf(stderr, "VOLNA_METAL active wide80\n");
        (void) logged;
    } else if (eight) {
        static const int logged = std::fprintf(stderr, "VOLNA_METAL active eight\n");
        (void) logged;
    } else if (n == 1) {
        static const int logged = std::fprintf(stderr, "VOLNA_METAL active single\n");
        (void) logged;
    } else {
        static const int logged = std::fprintf(stderr, "VOLNA_METAL active tile\n");
        (void) logged;
    }
    return true;
}
