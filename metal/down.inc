#include <cstdio>
#include <cstdlib>
#include <cstring>

// Use b13368's actual pipeline selection, including any device-specific
// reductions in SIMD group count. Leave its fusion decision, tensor
// bindings, command recording and ADD destination untouched.
static bool volna_striped() {
    static const bool enabled = [] {
        const char * env = std::getenv("VOLNA_STRIPE");
        return env && std::strcmp(env,"1")==0;
    }();
    return enabled;
}

static bool volna_down_select(ggml_metal_op_t ctx, const ggml_tensor * op,
        bool add, ggml_metal_pipeline_with_params & original) {
    static const bool enabled = [] {
        const char * env = std::getenv("VOLNA_DOWN");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (!enabled || !volna_tree_parents() || op->ne[1] != 8) return false;
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    const int64_t k = w->ne[0], m = w->ne[1];
    const int slices = original.nsg;
    if (!((k == 7680 && m == 2048) || (k == 2048 && (m == 512 || m == 2048 || m == 6144))) ||
        (slices != 16 && slices != 8) || original.nr1 != 8 || w->type != GGML_TYPE_Q4_0 ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || x->ne[0] != k ||
        x->ne[1] != 8 || op->ne[0] != m || w->nb[0] != 18 || ggml_get_src_scale(op, 0) ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        ggml_metal_get_buffer_id(w).offs % 4 || ggml_metal_get_buffer_id(x).offs % 8) return false;
    const auto * dev = ggml_metal_device_get_props(ctx->dev);
    const bool stripe = volna_striped();
    const int nt = m == 512 ? 1 : (stripe && m==6144) ? 4 : 2;
    const int groups = stripe ? slices : slices/2;
    const size_t bytes = size_t(slices)*nt*64*sizeof(float);
    if (dev->gpu_family < 7 || !dev->has_simdgroup_reduction ||
        dev->max_theadgroup_memory_size < bytes) return false;
    const char * base = nt == 1 ? "kernel_volna_down_1" : "kernel_volna_down_2";
    if (stripe) base = nt==1 ? "kernel_volna_stripe_1" :
                       nt==2 ? "kernel_volna_stripe_2" : "kernel_volna_stripe_4";
    char name[96];
    std::snprintf(name, sizeof(name), "%s_k%d_s%d_a%d", base, int(k), slices, int(add));
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipe.pipeline) {
        auto cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, int16_t(slices), FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int32(cv, int32_t(k), FC_MUL_MV_MMA + 4);
        ggml_metal_cv_set_bool(cv, add, FC_MUL_MV_MMA + 5);
        pipe = ggml_metal_library_compile_pipeline(ctx->lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    if (!pipe.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipe) < 32*groups) return false;
    pipe.nr0 = 8*nt;
    pipe.nr1 = 8;
    pipe.nsg = groups;
    pipe.smem = bytes;
    original = pipe;
    return true;
}

static void volna_down_report(const ggml_tensor * op, int slices, bool add) {
    if (volna_striped()) {
        static const int logged = std::fprintf(stderr, "VOLNA_STRIPE active\n");
        (void) logged;
    }
    if (op->src[0]->ne[0] == 7680) {
        static const int logged = std::fprintf(stderr, "VOLNA_DOWN active down nsg=%d add=%d\n", slices, int(add));
        (void) logged;
    } else {
        static const int logged = std::fprintf(stderr, "VOLNA_DOWN active projection nsg=%d add=%d\n", slices, int(add));
        (void) logged;
    }
}
