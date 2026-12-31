"""Build only the portable CPU parts of the tree verifier from Volna-AI."""
from hashlib import sha256
from pathlib import Path
import sys

stage, source = map(Path, sys.argv[1:3])
repack = sys.argv[3] == "ON"
sys.path.insert(0, str(source / "metal"))
import integrate
import tree_cache
import tree_conv

llama = stage / "llama.cpp-b13368"
integrate.draft_vocab(llama)
tree_cache.integrate(llama)
tree_conv.integrate(llama)

if repack:
    # Only Q4_0 projections may use packed GEMV/GEMM. GGML's packed
    # buffer has no get_tensor callback. In particular, never put the
    # tied Q6_K output or the Q8_0 selector in such a buffer.
    path = llama / "ggml/src/ggml-cpu/repack.cpp"
    if sha256(path.read_bytes()).hexdigest() != "7eab913f56d2aee7b424c7c47cf0d9eebf8f25b4866429b1e8f3ff4c7ca8f503":
        raise SystemExit("Unexpected ggml CPU repack implementation")
    code = path.read_text()
    choose = "static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {"
    done = "    GGML_ASSERT(OK == 0);"
    if code.count(choose) != 1 or code.count(done) != 1:
        raise SystemExit("Unexpected CPU packing hooks")
    code = code.replace(choose, choose + "\n    if (cur->type != GGML_TYPE_Q4_0) return nullptr;")
    code = code.replace(done, done + "\n    GGML_ASSERT(tensor->type == GGML_TYPE_Q4_0);\n    volna_packed_q4();")
    path.write_text('extern "C" void volna_packed_q4();\n' + code)

# The desktop CPU guard covers frequency pruning and wider trees. These
# branches are portable. Never enable the x86 VNNI or custom GEMV patches.
for name, count in [("engine.cpp", 3), ("draft.h", 2)]:
    text = (source / "wide" / name).read_text()
    if text.count("VOLNA_X86_CPU") != count or text.count("mp.n_gpu_layers = 99;") != 1:
        raise SystemExit(f"Unexpected desktop source in {name}")
    text = text.replace("VOLNA_X86_CPU", "VOLNA_ANDROID_CPU")
    extra = "true" if repack else "false"
    text = text.replace("mp.n_gpu_layers = 99;", f"mp.n_gpu_layers = 0; mp.use_extra_bufts = {extra};")
    if name == "engine.cpp":
        callback = "std::function<bool(const Tokens &)> cancel;"
        if text.count(callback) != 1:
            raise SystemExit("Unexpected cancellation callback")
        text = text.replace(callback, """std::function<bool(const Tokens &)> cancel =
            [](const Tokens &) { return android_cancel.load(std::memory_order_relaxed); };""")
        if text.count("static void serve(char ** argv)") != 1:
            raise SystemExit("Unexpected entry point")
        text = text.split("static void serve(char ** argv)")[0]
    else:
        # Linux's 48K file is not the 24K shortlist shared with iOS.
        if text.count("int size=48000;") != 1:
            raise SystemExit("Unexpected shortlist size")
        text = text.replace("int size=48000;", "int size=24576;")
    (stage / name).write_text(text)
