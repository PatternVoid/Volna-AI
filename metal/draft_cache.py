"""Opt-in ordered feature handoff and prediction graph cache for Wide b13368.

Apply after shared_logits.py. No change to the worker API or model graphs.
"""
from pathlib import Path
import sys


FIELDS = r"""
    bool volna_ordered = false;

    // The compact prediction and injection batches both have n_outputs=0.
    // Keep separate scheduler splits and graph storage, but share the pool
    // of compute buffers and the very same backend instances.
    struct volna_predict_slot {
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr res;
        llm_graph_result * active = nullptr;
        bool running = false;

        void clear() {
            GGML_ASSERT(!running);
            active = nullptr;
            sched.reset();
            res.reset();
        }
    } volna_predict;

    void volna_swap_predict() {
        sched.swap(volna_predict.sched);
        gf_res_prev[0].swap(volna_predict.res);
        std::swap(gf_res_prev_active, volna_predict.active);
        volna_predict.running = !volna_predict.running;
    }
"""


HELPERS = r"""
#include <cstdio>
#include <cstdlib>

static bool volna_env_one(const char * key) {
    const char * value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
}

static bool volna_is_mtl(ggml_backend_dev_t dev) {
    auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg && std::strcmp(ggml_backend_reg_name(reg), "MTL") == 0;
}
"""


ORDER = r"""    // This worker synchronizes the target before feature injection and
    // synchronizes the draft before the next target batch. Use the stock
    // no-event synchronization branches instead of three extra Metal
    // command buffers for signal, signal and wait. Keep layer_inp_dev.
    if (layer_inp_backend && !ev_layer_inp_written && !ev_layer_inp_read &&
        model.arch == LLM_ARCH_LFM3 && cparams.n_seq_max == 1 &&
        !cparams.pipeline_parallel && !cparams.training && !cparams.cb_eval &&
        volna_is_mtl(layer_inp_dev_dev) && volna_env_one("VOLNA_ORDERED")) {
        volna_ordered = true;
        return;
    }
"""


ORDER_HIT = r"""            if (inject_src->volna_ordered) {
                static const int logged = std::fprintf(stderr, "VOLNA_ORDERED active\n");
                (void) logged;
            }
"""


SCOPE = r"""
    // Select the prediction scheduler after the memory update and reserve,
    // and retain it through output extraction. Both schedulers synchronize
    // the same backends, so llama_get_embeddings_nextn() still waits for all
    // submitted work after restoration. No outstanding earlier decode here.
    struct prediction_scope {
        llama_context * owner = nullptr;
        bool success = false;
        ~prediction_scope() {
            if (!owner) return;
            owner->volna_swap_predict();
            if (!success) owner->volna_predict.active = nullptr;
        }
    } prediction;

    static const bool cache_predictions = volna_env_one("VOLNA_PREDICT_CACHE");
    if (cache_predictions && model.arch == LLM_ARCH_DFLASH && !graph_reuse_disable &&
        cparams.ctx_other && cparams.ctx_other->model.arch == LLM_ARCH_LFM3 &&
        !sched_params_cur.parallel && !cparams.training && !cparams.cb_eval && !moe_cache &&
        cparams.n_seq_max == 1 && n_outputs_all == 0 && sampling.samplers.empty() &&
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked && !cparams.embeddings_nextn_dev &&
        n_tokens_all > 0 && n_tokens_all <= model.hparams.dflash_block_size &&
        n_tokens_all <= cparams.n_ubatch && n_queued_tokens == n_tokens_all &&
        !has_embd_row && !has_state_row && batch_inp.n_embd == 0 &&
        mctx->get_ubatch().token && mctx->get_ubatch().n_tokens == n_tokens_all &&
        mctx->get_ubatch().n_seqs_unq == 1 && !mctx->get_ubatch().is_mixed() &&
        volna_is_mtl(cparams.ctx_other->layer_inp_dev_dev) &&
        backend_from_dev(cparams.ctx_other->layer_inp_dev_dev)) {
        if (!volna_predict.sched) {
            auto storage = std::make_unique<llm_graph_result>(graph_max_nodes());
            ggml_backend_sched_ptr child(ggml_backend_sched_new_child(sched.get(),
                    backend_ptrs.data(), backend_buft.data(), int(backend_ptrs.size()),
                    sched_params_cur.max_nodes, false, sched_params_cur.op_offload));
            if (child) {
                ggml_backend_sched_set_copy_callback(child.get(), sched_copy_experts, this);
                ggml_backend_sched_set_realloc_callback(child.get(), sched_graph_realloc, this);
                volna_predict.res = std::move(storage);
                volna_predict.sched = std::move(child);
            }
        }
        if (volna_predict.sched) {
            // process_ubatch checks the original shape, mask, input and
            // buffer generation predicates before it permits each reuse.
            volna_swap_predict();
            prediction.owner = this;
        }
    }
"""


PREDICT_HIT = r"""    if (volna_predict_hit) {
        static const int logged = std::fprintf(stderr, "VOLNA_PREDICT_CACHE active\n");
        (void) logged;
    }
"""


def once(code, key, replacement):
    if code.count(key) != 1:
        raise ValueError("Expected b13368 source near " + key)
    return code.replace(key, replacement)


def integrate(root):
    src = Path(root) / "src"
    hdr = src / "llama-context.h"
    cpp = src / "llama-context.cpp"
    h, s = hdr.read_text(), cpp.read_text()
    if "volna_predict_slot" in h or "volna_take_logits" not in s:
        raise ValueError("Apply once after metal/shared_logits.py")
    anchor = "    llm_graph_result * gf_res_prev_active = nullptr;\n"
    h = once(h, anchor, anchor + FIELDS)
    anchor = "#include <unordered_map>\n"
    s = once(s, anchor, anchor + HELPERS)
    anchor = "    layer_inp_backend = nullptr;\n"
    s = once(s, anchor, anchor + "    volna_ordered = false;\n")
    anchor = "    if (layer_inp_backend && !ev_layer_inp_written) {"
    s = once(s, anchor, ORDER + anchor)
    anchor = "            inject_src->synchronize();\n"
    s = once(s, anchor, anchor + ORDER_HIT)
    # Invalidate together with the two stock arenas on reserve, scheduler
    # replacement and memory updates. The scheduler itself checks pool growth.
    for anchor in (
        "    gf_res_reserve->set_max_nodes(max_nodes);",
        "        // reset the previous graph results to make sure that they won't be reused",
        "    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results",
    ):
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        s = once(s, anchor, indent + "volna_predict.clear();\n" + anchor)
    anchor = "    // start a new sampling transaction for this logical batch"
    s = once(s, anchor, SCOPE + "\n" + anchor)
    anchor = "    // wait for the computation to finish (automatically done when obtaining the model output)\n    //synchronize();\n\n    return 0;\n}\n\n//\n// output"
    s = once(s, anchor, "    prediction.success = true;\n" + anchor)
    anchor = "    // the graph is no longer allocated if a context that shares the compute buffers reallocated them"
    s = once(s, anchor, "    bool volna_predict_hit = false;\n" + anchor)
    anchor = "        n_reused++;\n"
    s = once(s, anchor, anchor + "        volna_predict_hit = volna_predict.running;\n")
    anchor = "    ret = GGML_STATUS_SUCCESS;\n\n    return res;"
    s = once(s, anchor, PREDICT_HIT + anchor)
    hdr.write_text(h)
    cpp.write_text(s)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/draft_cache.py LLAMA_ROOT")
    integrate(sys.argv[1])
