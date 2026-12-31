"""Opt-in shared Metal logits for b13368 Wide. Apply after the other patches.

The worker must call volna_take_logits() just after llama_get_logits() syncs.
The borrowed rows are read-only and expire at the next target graph execution.
"""
from hashlib import sha256
from pathlib import Path
import sys


CONTEXT = "877df2aa498ca2d906df830dfbec101bd07f1979e2bc30a0352ec637e9e0c0a4"
METAL = "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a"


BACKEND = r"""
// Metal reports is_host=false even for shared allocations. Private buffers
// use a synthetic base address, so test the actual allocation before access.
extern "C" bool volna_metal_shared(ggml_backend_t backend, ggml_backend_buffer_t buffer);
extern "C" bool volna_metal_shared(ggml_backend_t backend, ggml_backend_buffer_t buffer) {
    return ggml_backend_is_metal(backend) && buffer && ggml_backend_buffer_is_metal(buffer) &&
           buffer->context && ggml_metal_buffer_is_shared((ggml_metal_buffer_t) buffer->context);
}
"""


HOOK = r"""
#include <cstdio>
#include <cstdlib>

extern "C" bool volna_metal_shared(ggml_backend_t backend, ggml_backend_buffer_t buffer);
extern "C" int volna_tree_width();
extern "C" const int32_t * volna_tree_parents();

static thread_local const float * volna_pending_logits = nullptr;

// The engine takes the pointer on the same thread after llama_get_logits
// synchronizes the Metal queue. There is no change to logits buffer ownership.
extern "C" const float * volna_take_logits();
extern "C" const float * volna_take_logits() {
    const float * rows = volna_pending_logits;
    volna_pending_logits = nullptr;
    if (rows) {
        static const int logged = std::fprintf(stderr, "VOLNA_SHARED active\n");
        (void) logged;
    }
    return rows;
}

static bool volna_can_share(ggml_backend_t backend, const ggml_tensor * t,
                            int64_t vocab, const std::vector<int32_t> & ids) {
    static const bool enabled = [] {
        const char * env = std::getenv("VOLNA_SHARED");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (!enabled || volna_tree_width() != 8 || !volna_tree_parents() ||
        !t->data || !(t->flags & GGML_TENSOR_FLAG_OUTPUT) || t->type != GGML_TYPE_F32 ||
        t->ne[0] != vocab || t->ne[1] != 8 || !ggml_is_matrix(t) || !ggml_is_contiguous(t) ||
        ids.size() != 8 || !volna_metal_shared(backend, t->buffer)) return false;
    // output_reorder() would swap the host buffer, not these shared rows.
    for (int i = 0; i < 8; ++i) if (ids[i] != i) return false;
    return true;
}
"""


COPY = "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));"
BORROW = r"""                // Restrict the borrow to one complete, ordered target tree.
                // A later ubatch could reuse the graph allocation before sync.
                if (model.arch == LLM_ARCH_LFM3 && n_tokens_all == 8 && n_outputs_all == 8 &&
                    n_outputs_prev == 0 && n_outputs == 8 && ubatch.n_tokens == 8 &&
                    ubatch.n_seqs_unq == 1 && sampling.samplers.empty() &&
                    volna_can_share(backend_res, t_logits, n_vocab, balloc->get_out_ids())) {
                    volna_pending_logits = static_cast<const float *>(t_logits->data);
                } else {
    """ + COPY + """
                }"""


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected unmodified b13368 {path.name}")
    return data.decode()


def once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected b13368 source near {anchor!r}")
    return code.replace(anchor, replacement)


def integrate(root):
    root = Path(root)
    src = root / "src"
    if not (src / "volna-tree-enabled").is_file():
        raise ValueError("Run metal/integrate.py LLAMA_ROOT --wide first")
    context = src / "llama-context.cpp"
    metal = root / "ggml/src/ggml-metal/ggml-metal.cpp"
    cpp = checked(context, CONTEXT)
    backend = checked(metal, METAL)
    headers = "#include <unordered_map>\n"
    decode = "int llama_context::decode(const llama_batch_ext & batch_inp) {\n"
    cpp = once(cpp, headers, headers + HOOK)
    cpp = once(cpp, decode, decode + "    volna_pending_logits = nullptr;\n")
    cpp = once(cpp, COPY, BORROW)
    metal.write_text(backend + BACKEND)
    context.write_text(cpp)
    (src / "volna-shared-enabled").write_text("LFM3 tree8 Metal b13368\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/shared_logits.py LLAMA_ROOT")
    integrate(sys.argv[1])
