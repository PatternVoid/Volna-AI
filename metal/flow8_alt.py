"""Try four physical SIMD groups for Flow's packed eight-slice Q4_0 FFN."""
from argparse import ArgumentParser
from pathlib import Path


SELECT = r"""
    static const bool flow8_alt = [] {
        const char * flag = std::getenv("VOLNA_FLOW8_ALT");
        return flag && !std::strcmp(flag, "1");
    }();
    bool use_pairs = false;
    if (flow8_alt && packed.metal && op->ne[1] == 8 &&
        ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size >= 8192) {
        const char * alt = "kernel_volna_flow8_ffn";
        auto pair = ggml_metal_library_get_pipeline(ctx->lib, alt);
        if (!pair.pipeline) pair = ggml_metal_library_compile_pipeline(ctx->lib, alt, alt, nullptr);
        if (pair.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pair) >= 128) {
            pipe = pair;
            use_pairs = true;
        }
    }
"""
LOG = r"""    if (use_pairs) {
        static const int logged = std::fprintf(stderr, "VOLNA_FLOW8_ALT active\n");
        (void) logged;
    }
"""


def once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected packed Flow FFN near " + anchor)
    return text.replace(anchor, replacement)


def shader(body):
    # The original threadgroup has 256 threads; only half of them reduce and
    # store. Instead of pairing consecutive steps of one slice, issue the
    # same step of two neighboring slices. Independent FMAs avoid a sequential
    # dependency in each pair. The two K slices never share a running sum.
    block = body[body.index("template<short NT, short NSG"):body.index("kernel void kernel_volna_body_down")]
    block = block.replace("volna_body_project", "volna_flow8_project")
    block = once(block, "kernel_volna_body_ffn", "kernel_volna_flow8_ffn")
    block = once(block, "(group*NSG+sg)*STEPS", "(group*NSG+2*sg)*STEPS")
    block = once(block, "input += n*K2 + sg*16 + m;", "input += n*K2 + sg*32 + m;")
    block = once(block, "float2 acc[NT] = {};", "float2 acc[2][NT] = {};")
    block = once(block, "// 8 steps in the gate/up, 15 in down. Last down step is scalar.",
                 "// Eight steps in both slices, in the original order.")
    block = once(block, "j < STEPS; j += 2", "j < STEPS; ++j")
    block = block.replace("if (b && j+1 >= STEPS) continue;", "")
    block = once(block, "w[(j+b)*32]", "w[(j+b*STEPS)*32]")
    block = once(block, "d[(j+b)*8]", "d[(j+b*STEPS)*8]")
    block = once(block, "input + (j+b)*(16*NSG)", "input + j*(16*NSG) + b*16")
    block = once(block, "acc[t] = fma(float2(float(scales[b][t])), v, acc[t]);",
                 "acc[b][t] = fma(float2(float(scales[b][t])), v, acc[b][t]);")
    block = once(block, """    FOR_UNROLL (short t = 0; t < NT; ++t)
        sums[(sg*NT+t)*32 + lane] = acc[t];""", """    FOR_UNROLL (short b = 0; b < 2; ++b) {
        FOR_UNROLL (short t = 0; t < NT; ++t)
            sums[((2*sg+b)*NT+t)*32 + lane] = acc[b][t];
    }""")
    return once(block, "    if (idx < 128) {", "    {")


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops = metal / "ggml-metal-ops.cpp"
    msl = metal / "kernels/mul_mv_mma.metal"
    cpp, code = ops.read_text(), msl.read_text()
    body = Path(__file__).with_name("body.metal").read_text()
    if ("VOLNA_FLOW8 active" not in cpp or "VOLNA_FLOW8_ALT" in cpp
            or "kernel_volna_flow8_ffn" in code or code.count(body) != 1):
        raise ValueError("Apply once after body.py and flow8.py")
    i = cpp.index("static int volna_ffn_encode(")
    end = cpp.index("\n}", i)
    encoder = cpp[i:end]
    bind = "    ggml_metal_encoder_set_pipeline(ctx->enc,pipe);"
    encoder = once(encoder, bind, SELECT + bind)
    encoder = once(encoder, "32,paired ? 4 : 8,1);", "32,(paired || use_pairs) ? 4 : 8,1);")
    report = "    if (packed.metal) volna_body_log();"
    encoder = once(encoder, report, LOG + report)
    msl.write_text(code + "\n" + shader(body))
    ops.write_text(cpp[:i] + encoder + cpp[end:])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    integrate(parser.parse_args().root)
