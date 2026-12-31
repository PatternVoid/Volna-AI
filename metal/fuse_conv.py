"""Optional direct LFM3 snapshot stores after metal/integrate.py --wide."""
from hashlib import sha256
from pathlib import Path
from textwrap import indent
import sys


HERE = Path(__file__).resolve().parent
DISPATCH = "c5b1b6592ec6e64b538a1d0af1e2b41ae3684d5d9312327f476f8245fedc19c6"
CONV = "53e0505b1511c8e11b8feaf73709f9ac2db276fe383d97acfaaa90d97d592ba9"


def checked_fragment(name, digest, code):
    # Other parts of these two files can contain independent kernel patches.
    raw = (HERE / name).read_bytes()
    if sha256(raw).hexdigest() != digest or code.count(raw.decode()) != 1:
        raise ValueError(f"Expected b13368 after --wide, missing or changed {name}")
    return raw.decode()


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops, msl = metal / "ggml-metal-ops.cpp", metal / "kernels/mul_mv.metal"
    code, source = ops.read_text(), msl.read_text()
    original = checked_fragment("tree_conv_dispatch.inc", DISPATCH, code)
    checked_fragment("tree_conv.metal", CONV, source)
    call = "n_fuse = volna_dispatch_tree_conv(ctx, node);"
    if code.count(call) != 1 or "kernel_volna_conv_store" in source:
        raise ValueError("Unexpected or previously patched LFM3 tree dispatch")
    dispatch = (HERE / "fuse_conv.inc").read_text()
    kernel = (HERE / "fuse_conv.metal").read_text()
    # Keep the ordinary tree marker on either variant. Returning two also
    # registers the cache destination with ggml's memory range tracking.
    modified = original.replace("ggml_tensor * op) {", "ggml_tensor * op, int idx) {")
    start = modified.index("    const char * name = taps")
    shape = modified.index("    const uint32_t e =")
    encode = modified.index("    uint32_t shape[]")
    marker = modified.index("    if (volna_tree_parents()) {")
    modified = (modified[:start] + modified[shape:encode] +
                "    const bool fused = taps == 7 && volna_conv_store(ctx, idx, op);\n"
                "    if (!fused) {\n" +
                indent(modified[start:shape] + modified[encode:marker], "    ") +
                "    }\n" + modified[marker:])
    modified = modified.replace("    return 1;", "    return fused ? 2 : 1;")
    code = code.replace(original, dispatch + "\n" + modified)
    code = code.replace(call, "n_fuse = volna_dispatch_tree_conv(ctx, node, idx);")
    msl.write_text(source + "\n" + kernel)
    ops.write_text(code)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/fuse_conv.py LLAMA_ROOT")
    integrate(sys.argv[1])
