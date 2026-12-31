"""Apply after metal/integrate.py --wide to a fresh b13368 checkout."""
from hashlib import sha256
from pathlib import Path
import sys


DFLASH = "50f86f67572363314937773617d3d20cb05437fed013edcb93a9f5d24b019e10"
DSPARK = "77fc5b79481c641dba1a684d8ae985e02c613219ad56a968cd9a18acb0e5c800"


SETUP = r"""
// Call before constructing the context, only for the opt-in Omni Lite draft.
// Keep the GGUF I64 table intact. Both the Markov lookup and the exported
// candidates use the same device-local I32 translation table.
extern "C" bool volna_dspark_compact(llama_model * draft);
extern "C" bool volna_dspark_compact(llama_model * draft) {
    if (!draft || llama_model_dflash_variant(draft) != LLAMA_DFLASH_VARIANT_DSPARK) return false;
    auto * m = static_cast<llama_model_dflash *>(draft);
    auto * d2t = m->d2t;
    constexpr int64_t rows = 32768;
    constexpr int64_t vocab = 128000;
    if (m->backbone != llama_model_dflash::BACKBONE_BASE || m->hparams.dspark_f_rnn ||
        m->hparams.n_embd != 2048 || m->hparams.n_embd_out() != 2048 ||
        m->hparams.dflash_block_size != 5 || m->vocab.n_tokens() != vocab ||
        !d2t || !d2t->buffer || d2t->type != GGML_TYPE_I64 ||
        d2t->ne[0] != rows || !ggml_is_vector(d2t) || !ggml_is_contiguous(d2t) ||
        !m->output || !m->output->buffer || m->output->ne[1] != rows ||
        !m->dspark_markov_w1 || m->dspark_markov_w1->ne[1] != vocab ||
        !m->dspark_markov_w2 || m->dspark_markov_w2->ne[1] != rows) {
        return false;
    }
    const auto anchor = m->gguf_kv.find("dflash.sample_from_anchor");
    if (anchor == m->gguf_kv.end() || anchor->second != "true") return false;
    if (m->volna_ids) return true;

    std::vector<int64_t> input(rows);
    std::vector<int32_t> ids(rows);
    ggml_backend_tensor_get(d2t, input.data(), 0, rows*sizeof(int64_t));
    for (int64_t i = 0; i < rows; ++i) {
        // A strictly increasing map preserves the target-ID tie order in argmax.
        if (input[i] < 0 || input[i] >= vocab || (i && input[i] <= input[i - 1])) return false;
        ids[i] = int32_t(input[i]);
    }
    ggml_context_ptr ctx(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) return false;
    auto * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, rows);
    ggml_set_name(map, "volna.dspark.d2t");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(
            ctx.get(), ggml_backend_buffer_get_type(m->output->buffer)));
    if (!buf) return false;
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(map, ids.data(), 0, rows*sizeof(int32_t));
    m->volna_ctx = std::move(ctx);
    m->volna_buf = std::move(buf);
    m->volna_ids = map;
    return true;
}
"""


EXPORT = r"""    if (volna_ids) {
        // For one sequence cat is already in position order. Only the
        // top 16 pairs leave the draft vocabulary. ggml_top_k is unordered,
        // so the consumer sorts those pairs before walking the greedy chain.
        constexpr int k = 16;
        GGML_ASSERT(!rnn_state && sample_from_anchor && n_embd == 2048);
        GGML_ASSERT(n_vocab == volna_ids->ne[1]);
        auto * scores = cat;
        if (n_blocks > 1) {
            scores = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
            scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 0, 2, 1, 3));
            scores = ggml_reshape_2d(ctx0, scores, n_vocab, n_tok);
        }
        auto * local = ggml_top_k(ctx0, scores, k);
        auto * values = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, scores, 1, n_vocab, n_tok), local);
        auto * global = ggml_get_rows(ctx0, volna_ids, ggml_reshape_1d(ctx0, local, k*n_tok));
        auto * pairs = ggml_concat(ctx0,
                ggml_cast(ctx0, ggml_reshape_2d(ctx0, global, k, n_tok), GGML_TYPE_F32),
                ggml_reshape_2d(ctx0, values, k, n_tok), 0);
        auto * packed = ggml_pad(ctx0, pairs, n_embd - 2*k, 0, 0, 0);
        g.cb(packed, "volna_dspark_candidates", -1);
        res->t_logits = nullptr;
        res->t_h_nextn = packed;
        ggml_build_forward_expand(g.gf, packed);
        return;
    }

"""


def checked(file, digest):
    data = file.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected unmodified b13368 {file.name}")
    return data.decode()


def once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected b13368 model code near {anchor!r}")
    return code.replace(anchor, replacement)


def integrate(root):
    models = Path(root) / "src/models"
    base = models / "dflash.cpp"
    spark = models / "dspark.cpp"
    dflash = checked(base, DFLASH)
    dspark = checked(spark, DSPARK)
    if "ggml_tensor * volna_ids = nullptr;" not in (models / "models.h").read_text():
        raise ValueError("Run metal/integrate.py LLAMA_ROOT --wide first")

    # Graph reservation may build a larger block than runtime. Its Markov
    # head returns early, so leave that graph's ordinary full logits intact.
    dflash = once(dflash, "    if (model.d2t) {", """    if (model.d2t && (
            !static_cast<const llama_model_dflash &>(model).volna_ids ||
            cur->ne[1] > int64_t(ubatch.n_seqs_unq)*hparams.dflash_block_size)) {""")
    dspark = once(dspark, "    const bool has_conf = model.dspark_conf_proj != nullptr;",
                  """    auto * volna_ids = model.d2t ? static_cast<const llama_model_dflash &>(model).volna_ids : nullptr;
    const bool has_conf = !volna_ids && model.dspark_conf_proj != nullptr;""")
    dspark = once(dspark, "        if (model.d2t) {", "        if (model.d2t && !volna_ids) {")
    dspark = once(dspark, "            prev = ggml_argmax(ctx0, col);", """            prev = ggml_argmax(ctx0, col);
            if (volna_ids) {
                // Only the predicted local IDs need translation. The initial
                // anchor is already a target ID supplied by the worker.
                prev = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, volna_ids, prev), n_blocks);
            }""")
    anchor = "    // cat is position-major; restore ubatch block-major order"
    dspark = once(dspark, anchor, EXPORT + anchor)
    base.write_text(dflash)
    spark.write_text(dspark + SETUP)
    (models.parent / "volna-spark-enabled").write_text("DSpark Compact b13368\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/dspark_compact.py LLAMA_ROOT")
    integrate(sys.argv[1])
