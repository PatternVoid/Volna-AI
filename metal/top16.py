"""Opt-in top-16 pipeline after metal/integrate.py --wide on b13368."""
from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ARGSORT = "f778812c7f6ec087a803917cc65a898bd51c225565a16ffbed3b9e749f61bd47"
OPS = "fd31f716fe9fefc7ea32caea7d500858d92702a38cc100d6398e02ab2f704e38"
DISPATCH = r"""
    // Preserve the original radix thread count and therefore the exact
    // column order of its compaction pass. Only replace threshold search.
    static const bool volna_top16 = [] {
        const char * value = std::getenv("VOLNA_TOP16");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (volna_top16 && nth == 1024 && op->ne[0] == 16 && ne00 >= 10000 && ne00 <= 54000 &&
        ggml_nrows(op->src[0]) <= 8 && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32) {
        const char * name = "kernel_volna_top16_f32_i32";
        auto candidate = ggml_metal_library_get_pipeline(lib, name);
        if (!candidate.pipeline) {
            candidate = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }
        if (candidate.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(candidate) >= nth) {
            pipeline = candidate;
            static const int logged = std::fprintf(stderr, "VOLNA_TOP16 active\n");
            (void) logged;
        }
    }
"""


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Expected b13368 after --wide integration in {path.name}")
    return raw.decode()


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    argsort = metal / "kernels/argsort.metal"
    ops = metal / "ggml-metal-ops.cpp"
    msl = checked(argsort, ARGSORT)
    cpp = checked(ops, OPS)
    start = msl.index("kernel void kernel_top_k_f32_i32(")
    end = msl.index("\n}", start) + 2
    fast = msl[start:end].replace("kernel_top_k_f32_i32", "kernel_volna_top16_f32_i32")
    marker = "    for (int shift = 24; shift >= 0; shift -= 8) {"
    anchor = "    ggml_metal_kargs_top_k args = {"
    if fast.count(marker) != 1 or cpp.count(anchor) != 1:
        raise ValueError("Unexpected Metal top-k implementation")
    code = (HERE / "top16.metal").read_text()
    fast = fast.replace(marker, code + "\n" + marker.replace("shift = 24", "shift = first_shift"))
    cpp = "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n" + cpp.replace(anchor, DISPATCH + "\n" + anchor)
    argsort.write_text(msl[:end] + "\n\n" + fast + msl[end:])
    ops.write_text(cpp)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/top16.py LLAMA_ROOT")
    integrate(sys.argv[1])
