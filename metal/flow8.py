"""Add an opt-in packed, full-vocabulary Q6_K head to the Flow tree8 verifier."""
from argparse import ArgumentParser
from pathlib import Path


HERE = Path(__file__).parent

SELECT = r"""
    static const bool flow8 = [] {
        const char * value = std::getenv("VOLNA_FLOW8");
        return value && !std::strcmp(value, "1");
    }();
    bool use_packed = false;
    if (flow8 && volna_body_constant(w)) {
        const char * kernel = "kernel_volna_flow8";
        auto alt = ggml_metal_library_get_pipeline(ctx->lib, kernel);
        if (!alt.pipeline) alt = ggml_metal_library_compile_pipeline(ctx->lib, kernel, kernel, nullptr);
        if (alt.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(alt) >= 128) {
            const auto packed = volna_flow8_weights(weights);
            if (packed.metal) {
                weights = packed;
                pipe = alt;
                use_packed = true;
            }
        }
    }
"""

LOG = r"""    if (use_packed) {
        static const int active = std::fprintf(stderr, "VOLNA_FLOW8 active\n");
        (void) active;
    }
"""

LOAD = """        // Each step reads three aligned 512-byte planes and 128 bytes
        // of signed scales. Two adjacent SIMD groups share the FP16 factors.
        device const uint4 * tile = packet + (step*4 + sg)*104;
        const uint4 plane0 = tile[lane];
        const uint4 plane1 = tile[32 + lane];
        const uint4 plane2 = tile[64 + lane];
        const char4 scale = ((device const char4 *)(tile + 96))[lane];
        const half2 factors = ((device const half2 *)(packet + 1664))[ib*8 + m];
        const uint4 quants[4] = {
            plane0 & 0x3f3f3f3fu, plane1 & 0x3f3f3f3fu, plane2 & 0x3f3f3f3fu,
            ((plane0 >> 6) & 0x03030303u) | ((plane1 >> 4) & 0x0c0c0c0cu) |
            ((plane2 >> 2) & 0x30303030u)
        };
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float d0 = float(factors[t]) * float(scale[2*t]);
            const float d1 = float(factors[t]) * float(scale[2*t+1]);
"""


def once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected Flow source near " + anchor)
    return text.replace(anchor, replacement)


def kernel(native):
    # Keep the native projection's input addressing, dequantization arithmetic,
    # SIMD matrix products, eight ordered partial sums and final stores.
    code = native[native.index("kernel void kernel_volna_native_head("):]
    code = once(code, "kernel_volna_native_head", "kernel_volna_flow8")
    code = once(code, "device const block_q6_K * weights", "device const uint4 * weights")
    i = code.index("    const uint p = n/2;")
    j = code.index("    simdgroup_float8x8 acc", i)
    code = code[:i] + "    device const uint4 * packet = weights + group.x*1680;\n\n" + code[j:]
    i = code.index("        FOR_UNROLL (short t = 0; t < NT; ++t) {\n            device const block_q6_K")
    j = code.index("            FOR_UNROLL (short part", i)
    code = code[:i] + LOAD + code[j:]
    i = code.index("                    const short k =")
    j = code.index("                    w[0][e] =", i)
    return code[:i] + """                    const short k = part + 2*e;
                    const uint v0 = quants[2*t][k];
                    const uint v1 = quants[2*t+1][k];
""" + code[j:]


def dispatch(native):
    # Check all native shape, backing buffer, fusion and SIMD requirements
    # before considering the new path. Keep both native bindings on failure.
    code = once(native, '    const auto weights =', '    auto weights =')
    bind = '    ggml_metal_encoder_set_pipeline(ctx->enc, pipe);'
    code = once(code, bind, SELECT + bind)
    log = '    static const int logged = std::fprintf(stderr, "VOLNA_NATIVE_HEAD active\\n");'
    code = once(code, log, LOG + log)
    return 'extern "C" ggml_metal_buffer_id volna_flow8_weights(ggml_metal_buffer_id);\n' + code


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops = metal / "ggml-metal-ops.cpp"
    device = metal / "ggml-metal-device.m"
    msl = metal / "kernels/mul_mv_mma.metal"
    cpp, objc, shader = ops.read_text(), device.read_text(), msl.read_text()
    if ("volna_body_constant" not in cpp or "volna_body_key" not in objc
            or any("volna_flow8" in text for text in (cpp, objc, shader))):
        raise ValueError("Apply once after the Flow patches")
    native = (HERE / "native_head.inc").read_text()
    original = (HERE / "native_head.metal").read_text()
    cpp = once(cpp, native, dispatch(native))
    shader = once(shader, original, original + "\n" + kernel(original))
    objc += "\n" + (HERE / "flow8_layout.inc").read_text() + "\n" + (HERE / "flow8_cache.inc").read_text()
    device.write_text(objc)
    msl.write_text(shader)
    ops.write_text(cpp)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    integrate(parser.parse_args().root)
