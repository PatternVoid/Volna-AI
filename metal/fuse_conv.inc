#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const int32_t * volna_tree_parents();

// A Volna tree's custom op has two views: output activations and a private
// snapshot suffix, consumed only by a copy into the recurrent state. The
// encoder filters out views. Fuse only if that copy is the very next
// executable node of this encoder and refers to the exact private suffix.
static bool volna_conv_store(ggml_metal_op_t ctx, int idx, ggml_tensor * packed) {
    static const bool enabled = [] {
        const char * value = std::getenv("VOLNA_CONV_FUSE");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled || !volna_tree_parents() || !ctx->use_fusion() || idx + 1 >= ctx->n_nodes()) return false;
    auto * copy = ctx->node(idx + 1);
    if (copy->op != GGML_OP_CPY || !(copy->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !copy->src[0] || !copy->src[1] || !copy->view_src) return false;
    const auto * snapshots = copy->src[0];
    const auto * planes = copy->src[1];
    constexpr uint32_t e = 2048;
    const uint32_t width = uint32_t(packed->src[0]->ne[1]);
    if ((width != 8 && width != 15) || packed->ne[0] != e || packed->ne[1] != 7*width ||
        packed->type != GGML_TYPE_F32 || !ggml_is_contiguous(packed) ||
        packed->src[3]->ne[0] != 7*width ||
        ((packed->flags | snapshots->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
        snapshots->op != GGML_OP_VIEW || snapshots->view_src != packed ||
        snapshots->view_offs != width*e*sizeof(float) || !ggml_is_contiguous(snapshots) ||
        snapshots->type != GGML_TYPE_F32 || copy->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(snapshots, copy) || !ggml_are_same_shape(copy, planes) ||
        copy->ne[0] != 6*e || copy->ne[1] != width || !ggml_is_matrix(copy) ||
        copy->nb[0] != sizeof(float) || copy->nb[1] % sizeof(float) ||
        copy->nb[1] < 6*e*sizeof(float) || copy->nb[1]/sizeof(float) > UINT32_MAX/width ||
        planes->view_src != copy->view_src || planes->data != copy->data ||
        std::strncmp(copy->view_src->name, "cache_r_l", 9) != 0) return false;

    // The input state is a prior gather, not an in-place read of the cache.
    // Refuse any overlap even if the graph representation changes later.
    const auto lo = reinterpret_cast<uintptr_t>(copy->data);
    const auto hi = lo + ggml_nbytes(copy);
    for (int j = -1; j < 4; ++j) {
        const auto * t = j < 0 ? packed : packed->src[j];
        const auto start = reinterpret_cast<uintptr_t>(t->data);
        if (start < hi && lo < start + ggml_nbytes(t)) return false;
    }

    const char * name = "kernel_volna_conv_store";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    if (!pipe.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipe) < 128) return false;
    // The ordinary encoder checked the packed tensor. Respect any other
    // accesses to this cache plane before folding its copy into this dispatch.
    if (!ggml_metal_op_concurrency_check(ctx, copy)) ggml_metal_op_concurrency_reset(ctx);
    uint32_t shape[] = {e, width, uint32_t(copy->nb[1]/sizeof(float)), 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);
    ggml_metal_encoder_set_bytes(ctx->enc, shape, sizeof(shape), 0);
    for (int j = 0; j < 4; ++j) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(packed->src[j]), j + 1);
    }
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(packed), 5);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(copy), 6);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, e/128, width, 1, 128, 1, 1);
    static const int logged = std::fprintf(stderr, "VOLNA_CONV_FUSE active\n");
    (void) logged;
    return true;
}
