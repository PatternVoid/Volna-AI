"""Avoid materializing the rollback index for a single LFM3 position."""
from pathlib import Path
import sys


def integrate(root):
    graph = Path(root) / "src/llama-graph.cpp"
    code = graph.read_text()
    start = code.index("void llm_graph_context::build_conv_state_store(")
    stop = code.index("// [TAG_RECURRENT_ROLLBACK_SPLITS]", start)
    body = code[start:stop]
    key = "    if (cparams.n_rs_seq == 0) {"
    if body.count(key) != 1 or "VOLNA_SOLO" in code:
        raise ValueError("Expected b13368 convolution state storage")
    # With Kw == 1, the last view in slot_order contains precisely [0].
    # No future rollback can read an older slot from this single position.
    body = body.replace(key, r'''    static const bool single = [] {
        const char * v = std::getenv("VOLNA_SOLO");
        return v && !std::strcmp(v, "1");
    }();
    const bool direct = single && n == 1 && n_seqs == 1 && model.arch == LLM_ARCH_LFM3;
    if (direct && cparams.n_rs_seq != 0) {
        static const int log = std::fprintf(stderr, "VOLNA_SOLO active\n");
        (void)log;
    }
    if (direct || cparams.n_rs_seq == 0) {''')
    graph.write_text("#include <cstdio>\n#include <cstdlib>\n" + code[:start] + body + code[stop:])
    coverage(root)
    feature_slots(Path(root))


def once(s, marker, replacement):
    if s.count(marker) != 1:
        raise ValueError("Unexpected b13368 source near " + marker)
    return s.replace(marker, replacement)


def feature_slots(root):
    src = root/"src"
    graph = src/"llama-graph.cpp"
    code = graph.read_text()
    key = "void llm_graph_context::build_layer_inp_dev() const {"
    code = once(code, key, r'''// Override only the feature export index. The logical sequence
// position and the output indices of the target stay unchanged.
static thread_local int volna_slot = 0;
extern "C" void volna_feature_slot(int);
extern "C" void volna_feature_slot(int slot) {
    GGML_ASSERT(slot >= 0 && slot < 16);
    volna_slot = slot;
}
struct volna_feature_idxs final : llm_graph_input_batch_idxs {
    void set_input(const llama_ubatch * ubatch) override {
        llm_graph_input_batch_idxs::set_input(ubatch);
        if (!volna_slot) return;
        GGML_ASSERT(ubatch->n_tokens == 1 && ubatch->data->batch_idxs[0] == 0);
        static_cast<int64_t *>(idxs->data)[0] = volna_slot;
        static const int log = std::fprintf(stderr, "VOLNA_BATCH active\n");
        (void) log;
    }
};

''' + key)
    key = "    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order"
    i, j = code.index("void llm_graph_context::build_layer_inp_dev() const"), code.index(key)
    body = once(code[i:j], "std::make_unique<llm_graph_input_batch_idxs>()", "std::make_unique<volna_feature_idxs>()")
    graph.write_text(code[:i] + body + code[j:])


def coverage(root):
    src = Path(root)/"src"
    spark = src/"models/dspark.cpp"
    code = spark.read_text()
    if code.count("m->volna_ids = map;") != 1 or "volna_dspark_coverage" in code:
        raise ValueError("Apply once after dspark_compact.py")
    spark.write_text(code + r'''
extern "C" bool volna_dspark_coverage(llama_model *, uint8_t *, int);
extern "C" bool volna_dspark_coverage(llama_model * draft, uint8_t * dst, int vocab) {
    if (!draft || !dst || vocab != 128000 ||
            llama_model_dflash_variant(draft) != LLAMA_DFLASH_VARIANT_DSPARK) return false;
    auto * m = static_cast<llama_model_dflash *>(draft);
    if (!m->volna_ids || m->volna_ids->ne[1] != 32768 || m->volna_ids->type != GGML_TYPE_I32) return false;
    std::vector<int32_t> ids(32768);
    ggml_backend_tensor_get(m->volna_ids, ids.data(), 0, ids.size()*sizeof(int32_t));
    for (int id : ids) {
        if (id < 0 || id >= vocab || dst[id]) return false;
        dst[id] = 1;
    }
    return true;
}
''')
    (src/"volna-solo-enabled").write_text("Omni DSpark vocabulary coverage\n")


if __name__ == "__main__":
    integrate(sys.argv[1])
