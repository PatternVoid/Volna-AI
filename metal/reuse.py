"""Opt-in Q4_0 gate/up with SIMD scale sharing, after down.py and gate.py."""
from pathlib import Path
import sys


SELECT = r"""    static const bool use_reuse = [] {
        const char * env = std::getenv("VOLNA_REUSE");
        return env && std::strcmp(env, "1") == 0;
    }();
    const auto * dev = ggml_metal_device_get_props(ctx->dev);
    const bool reuse = use_reuse && !paired && volna_tree_parents() &&
        dev->gpu_family >= 7 && dev->has_simdgroup_mm && dev->has_simdgroup_reduction &&
        dev->max_theadgroup_memory_size >= 8192 &&
        ggml_metal_get_buffer_id(op->src[0]).offs%2 == 0 &&
        ggml_metal_get_buffer_id(op->src[1]).offs%2 == 0 &&
        ggml_metal_get_buffer_id(op->src[2]).offs%8 == 0;
    static const bool use_reuse2 = [] {
        const char * env = std::getenv("VOLNA_REUSE2");
        return env && std::strcmp(env, "1") == 0;
    }();
    const bool reuse2 = reuse && use_reuse2;
    const char * name = reuse2 ? "kernel_volna_reuse2" :
                       reuse ? "kernel_volna_reuse" :
                       paired ? "kernel_volna_gate" : "kernel_volna_ffn";"""

REPORT = r"""    if (reuse2) {
        static const int logged = std::fprintf(stderr,
            "VOLNA_REUSE active ffn=gate+up k=2048 m=7680 n=8 nsg=8 scale_lanes=1\n"
            "VOLNA_REUSE2 active prefetch=1 reduction_lanes=128\n");
        (void) logged;
    } else if (reuse) {
        static const int logged = std::fprintf(stderr,
            "VOLNA_REUSE active ffn=gate+up k=2048 m=7680 n=8 nsg=8 scale_lanes=4\n");
        (void) logged;
    }
"""


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops = metal / "ggml-metal-ops.cpp"
    shader = metal / "kernels/mul_mv_mma.metal"
    code, msl = ops.read_text(), shader.read_text()
    if ("kernel_volna_stripe_4" not in msl or "kernel_volna_gate(" not in msl or
            "kernel_volna_reuse" in msl or "VOLNA_REUSE" in code):
        raise ValueError("Apply once to a b13368 matrix build after down.py and gate.py")
    i = code.index("static int volna_ffn_encode(")
    j = code.index("\n}", i)
    body = code[i:j]
    branch = '    const char * name = paired ? "kernel_volna_gate" : "kernel_volna_ffn";'
    launch = "    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,480,1,1,32,paired ? 4 : 8,1);\n"
    if body.count(branch) != 1 or body.count(launch) != 1:
        raise ValueError("Expected b13368 gate.py FFN dispatch")
    body = body.replace(branch, SELECT).replace(launch, launch+REPORT)
    msl += "\n" + Path(__file__).with_suffix(".metal").read_text()
    msl += "\n" + Path(__file__).with_name("reuse2.metal").read_text()
    shader.write_text(msl)
    ops.write_text(code[:i] + body + code[j:])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/reuse.py LLAMA_ROOT")
    integrate(sys.argv[1])
