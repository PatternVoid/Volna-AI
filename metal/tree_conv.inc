// Fused causal LFM short convolution over 8 or 15 nodes, in topological order.
// Each node uses two or six entries from its own ancestry, then its own B*X.
// This source is embedded in models/lfm-base.cpp by tree_conv.py.
#include "ggml-backend.h"

extern "C" bool volna_tree_graph();
extern "C" const int32_t * volna_tree_parents();

static void volna_tree_indices(int32_t * ids, const int32_t * parents, int width, int taps) {
    for (int i = 0; i < width; ++i) {
        if (parents) {
            GGML_ASSERT(i == 0 ? parents[i] == -1 : parents[i] >= 0 && parents[i] < i);
        }
        int p = i;
        for (int j = taps-1; j >= 0; --j) {
            // The previous taps-1 entries precede the current input nodes.
            ids[i*taps + j] = taps-1 + p;
            p = parents && p >= 0 ? parents[p] : p - 1;
        }
    }
}

struct volna_tree_input final : llm_graph_input_i {
    volna_tree_input(ggml_tensor * ids, int width, int taps) : ids(ids), width(width), taps(taps) {}
    ggml_tensor * ids;
    const int width, taps;
    void set_input(const llama_ubatch *) override {
        // A cached graph of this size also handles linear inputs. Fill a
        // fresh chain when there is no tree, never reuse the last ancestry.
        int32_t values[15*(7+1)];
        GGML_ASSERT(width == 8 || width == 15);
        GGML_ASSERT(taps == 3 || taps == 7);
        volna_tree_indices(values, volna_tree_parents(), width, taps);
        if (ids->ne[0] == width*(taps+1)) { // x86 also needs reverse plane indices
            for (int i = 0; i < width; ++i) values[width*taps+i] = width-1-i;
        } else {
            GGML_ASSERT(ids->ne[0] == taps*width);
        }
        ggml_backend_tensor_set(ids, values, 0, ids->ne[0]*sizeof(int32_t));
    }
    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == uint32_t(width) && params.ubatch.n_seqs == 1;
    }
};

[[maybe_unused]] static void volna_tree_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * bcx = static_cast<const float *>(dst->src[0]->data);
    const auto * old = static_cast<const float *>(dst->src[1]->data);
    const auto * w   = static_cast<const float *>(dst->src[2]->data);
    const auto * ids = static_cast<const int32_t *>(dst->src[3]->data);
    auto * out = static_cast<float *>(dst->data);
    const int e = int(dst->ne[0]);
    const int taps = int(dst->src[2]->ne[0]);
    GGML_ASSERT(taps == 3 || taps == 7);
    const int width = int(dst->ne[1]/taps);
    const int d = taps-1;
    GGML_ASSERT(width == 8 || width == 15);
    for (int h = e*ith/nth; h < e*(ith+1)/nth; ++h) {
        float x[6+15];
        for (int j = 0; j < d; ++j) x[j] = old[d*h + j];
        for (int i = 0; i < width; ++i) {
            const float * row = bcx + i*3*e + h;
            x[d+i] = row[0] * row[2*e];
        }
        for (int i = 0; i < width; ++i) {
            float sum = 0;
            float * snapshot = out + width*e + ((width-1-i)*e + h)*d;
            for (int j = 0; j < taps; ++j) {
                const float v = x[ids[taps*i + j]];
                sum += w[taps*h + j] * v;
                if (j > 0) snapshot[j-1] = v;
            }
            out[i*e + h] = sum * bcx[(3*i+1)*e + h];
        }
    }
}

static ggml_tensor * volna_tree_conv(ggml_context * ctx, ggml_cgraph * gf,
        llm_graph_result * res, llm_graph_input_rs * inp,
        ggml_tensor * bcx, ggml_tensor * history, ggml_tensor * weights, ggml_tensor * cache) {
    const int64_t e = weights->ne[1];
    const int width = int(bcx->ne[1]);
    GGML_ASSERT(width == 8 || width == 15);
    const int taps = int(weights->ne[0]), d = taps-1;
    GGML_ASSERT((taps == 3 || taps == 7) && bcx->ne[0] == 3*e && history->ne[0] == d);
    for (auto * t : {bcx, history, weights}) {
        GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    }
    if (!inp->volna_windows) {
#ifdef __APPLE__
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*taps);
#else
        GGML_ASSERT(taps == 7);
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*(taps+1));
#endif
        ggml_set_input(ids);
        ggml_set_name(ids, "volna_tree_indices");
        res->add_input(std::make_unique<volna_tree_input>(ids, width, taps));
        inp->volna_windows = ids;
    }
#ifdef __APPLE__
    ggml_tensor * args[] = {bcx, history, weights, inp->volna_windows};
    auto * packed = ggml_custom_4d(ctx, GGML_TYPE_F32, e, width*taps, 1, 1,
            args, 4, volna_tree_cpu, GGML_N_TASKS_MAX, nullptr);
    packed->op_params[GGML_INTERNAL_OP_PARAMS] = 0x56435438; // VCT8
    ggml_set_name(packed, width == 8 ? "volna_tree_conv8" : "volna_tree_conv15");

    auto * snapshots = ggml_view_2d(ctx, packed, d*e, width, d*e*sizeof(float), width*e*sizeof(float));
    auto * output = ggml_view_2d(ctx, packed, e, width, e*sizeof(float), 0);
#else
    // On x86 use the same ggml SSM kernel as greedy. The target and the
    // model builder can be compiled with different FMA/vectorization flags.
    auto * indices = ggml_view_1d(ctx, inp->volna_windows, width*taps, 0);
    auto * reverse = ggml_view_1d(ctx, inp->volna_windows, width, width*taps*sizeof(int32_t));
    auto * b = ggml_view_2d(ctx, bcx, e, width, bcx->nb[1], 0);
    auto * c = ggml_view_2d(ctx, bcx, e, width, bcx->nb[1], e*sizeof(float));
    auto * x = ggml_view_2d(ctx, bcx, e, width, bcx->nb[1], 2*e*sizeof(float));
    auto * bx = ggml_transpose(ctx, ggml_mul(ctx, b, x));
    auto * all = ggml_cont(ctx, ggml_transpose(ctx, ggml_concat(ctx, history, bx, 0)));
    // One independent sequence per candidate, each with its own six ancestors.
    auto * gathered = ggml_reshape_3d(ctx, ggml_get_rows(ctx, all, indices), e, taps, width);
    auto * windows = ggml_cont(ctx, ggml_transpose(ctx, gathered));
    auto * tail = ggml_view_3d(ctx, windows, d, e, width, windows->nb[1], windows->nb[2], sizeof(float));
    auto * snapshots = ggml_get_rows(ctx, ggml_cont_2d(ctx, tail, d*e, width), reverse);
    auto * value = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, windows, weights), e, width);
    auto * output = ggml_mul(ctx, c, value);
#endif
    // Store each node's complete history in its ordinary rollback plane.
    // The cache write is an explicit graph node so the scheduler sees the dependency.
    const auto * mem = inp->mctx;
    auto * planes = ggml_view_2d(ctx, cache, d*e, width,
            mem->get_size()*cache->nb[1], mem->get_head()*cache->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, snapshots, planes));
    return output;
}
