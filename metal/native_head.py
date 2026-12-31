"""Apply the optional LFM3 8-position Q6_K Metal head after fusion."""
from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def integrate(root):
    base = Path(root) / "ggml/src/ggml-metal"
    ops = base / "ggml-metal-ops.cpp"
    shader = base / "kernels/mul_mv_mma.metal"
    cpp = ops.read_text()
    msl = shader.read_text()
    # The dispatch can contain other projection patches. Pin the existing
    # MMA kernel and guard the two dispatch anchors independently.
    expected = "a843097d8275690ae76ff53af41a1e3af6a913c92bb318be510dea429ecbd314"
    if sha256(msl.encode()).hexdigest() != expected:
        raise ValueError("Expected b13368 mul_mv_mma.metal after ffn.py")
    anchor = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {"
    call = "    if (volna_dispatch(ctx, idx, op)) return 1;"
    if (cpp.count(anchor) != 1 or cpp.count(call) != 1 or
            "volna_native_head" in cpp or "#define VOLNA_WIDE_BUILD 1" not in cpp):
        raise ValueError("Expected Wide Metal dispatch after fusion")
    cpp = cpp.replace(anchor, (HERE / "native_head.inc").read_text() + "\n" + anchor)
    cpp = cpp.replace(call, "    if (volna_native_head(ctx, idx, op)) return 1;\n" + call)
    msl += "\n" + (HERE / "native_head.metal").read_text()
    shader.write_text(msl)
    ops.write_text(cpp)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/native_head.py LLAMA_ROOT")
    integrate(sys.argv[1])
