"""Optional LFM3 Q4_0 projections for tree verification after native_head and stream."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops = metal / "ggml-metal-ops.cpp"
    shader = metal / "kernels/mul_mv_mma.metal"
    code, msl = ops.read_text(), shader.read_text()
    if ("kernel_volna_native_head" not in msl or "volna_native_head(" not in code or
            "kernel_volna_down" in msl or "volna_down_select" in code):
        raise ValueError("Apply once after native_head.py on b13368")
    anchor = "static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {"
    select = "    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);"
    if code.count(anchor) != 1 or code.count(select) != 1:
        raise ValueError("Expected b13368 MMA dispatch")
    i = code.index(anchor)
    j = code.index("\n}", i)
    body = code[i:j]
    if (body.count(select) != 1 or body.count("    return n_fuse;") != 1 or
            body.count("ggml_metal_encoder_dispatch_threadgroups(") != 1):
        raise ValueError("Unexpected b13368 MMA epilogue")
    body = body.replace(select, select +
        "\n    const bool down = volna_down_select(ctx, op, fuse_add, pipeline);")
    body = body.replace("    return n_fuse;",
        "    if (down) volna_down_report(op, pipeline.nsg*(volna_striped() ? 1 : 2), fuse_add);\n    return n_fuse;")
    code = code[:i] + (HERE / "down.inc").read_text() + "\n" + body + code[j:]
    msl += "\n" + (HERE / "down.metal").read_text()
    msl += "\n" + (HERE / "stripe.metal").read_text()
    shader.write_text(msl)
    ops.write_text(code)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/down.py LLAMA_ROOT")
    integrate(sys.argv[1])
