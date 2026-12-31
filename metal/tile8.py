"""Optional eight-slice Q4_0 FFN after gate.py and recheck.py."""
from pathlib import Path
import sys


SELECT = r'''    static const int use_tile8 = [] {
        const char * flag = std::getenv("VOLNA_TILE8");
        return flag && !std::strcmp(flag,"1") ? 1 : flag && !std::strcmp(flag,"2") ? 2 : 0;
    }();
    const auto * tile8_props = ggml_metal_device_get_props(ctx->dev);
    const bool tile8 = use_tile8 && !paired && volna_tree_parents() &&
        tile8_props->gpu_family >= 7 && tile8_props->has_simdgroup_mm &&
        tile8_props->has_simdgroup_reduction &&
        tile8_props->max_theadgroup_memory_size >= (use_tile8 == 2 ? 4096 : 8192) &&
        ggml_metal_get_buffer_id(op->src[0]).offs%4 == 0 &&
        ggml_metal_get_buffer_id(op->src[1]).offs%4 == 0 &&
        ggml_metal_get_buffer_id(op->src[2]).offs%8 == 0;
    const char * name = tile8 ? (use_tile8 == 2 ? "kernel_volna_tile8_small" : "kernel_volna_tile8") :
                       paired ? "kernel_volna_gate" : "kernel_volna_ffn";'''

LAUNCH = r'''    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,tile8 && use_tile8 == 2 ? 960 : 480,1,1,32,paired ? 4 : 8,1);
    if (tile8) {
        static const int logged = std::fprintf(stderr, "VOLNA_TILE8 active mode=%d nsg=8\n", use_tile8);
        (void) logged;
    }'''


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops, shader = metal / "ggml-metal-ops.cpp", metal / "kernels/mul_mv_mma.metal"
    code, msl = ops.read_text(), shader.read_text()
    if ("kernel_volna_gate(" not in msl or "VOLNA_RECHECK vectors" not in code
            or "kernel_volna_tile8" in msl or "VOLNA_TILE8" in code):
        raise ValueError("Apply once after gate.py and recheck.py")
    i = code.index("static int volna_ffn_encode(")
    j = code.index("\n}", i)
    body = code[i:j]
    for old, new in (
        ('    const char * name = paired ? "kernel_volna_gate" : "kernel_volna_ffn";', SELECT),
        ("    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,480,1,1,32,paired ? 4 : 8,1);", LAUNCH),
    ):
        if body.count(old) != 1:
            raise ValueError("Expected fast FFN dispatch without reuse.py")
        body = body.replace(old, new)
    shader.write_text(msl + "\n" + Path(__file__).with_suffix(".metal").read_text())
    ops.write_text(code[:i] + body + code[j:])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/tile8.py LLAMA_ROOT")
    integrate(sys.argv[1])
