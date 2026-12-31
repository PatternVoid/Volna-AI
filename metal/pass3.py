"""Flow-only LFM3 gate/up -> down passage via a private 8-position MMA layout."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

STORE = """        // Produce the exact fragments consumed by the next SIMD group.
        // Every 16 features form 32 float4s. A lane owns a pair of K
        // values for two adjacent positions. Preserve the rounded FP32
        // SwiGLU result before the exact power-of-two high-nibble scale.
        const uint m = (row >> 1) & 7;
        const uint slot = (m/4)*16 + (m%4)*2 + (col/4)*8 + (col/2)%2;
        const uint at = (row/16)*128 + slot*4 + (col%2)*2 + row%2;
        const float y = (v / (1.0f + exp(-v))) * u;
        output[at] = (row & 16) ? y*(1.0f/16) : y;"""

LOAD = """        // Dual float4 reads replace four distant float2 reads and
        // the two high-nibble rescales in each output threadgroup.
        device const float4 * frag = packet + j*(64*NSG);
        const float4 lo = frag[0], hi = frag[32];
        const float2 a0 = lo.xy;
        const float2 a1 = lo.zw;
        const float2 b0 = hi.xy;
        const float2 b1 = hi.zw;
"""


def once(text, key, value):
    if text.count(key) != 1:
        raise ValueError("Unexpected Flow source near " + key)
    return text.replace(key, value)


def shaders():
    body = (HERE / "body.metal").read_text()
    gate = body[body.index("kernel void kernel_volna_body_ffn"):body.index("kernel void kernel_volna_body_down")]
    gate = once(gate, "kernel_volna_body_ffn", "kernel_volna_pass3_gate")
    gate = once(gate, "        output[col*7680+row] = (v / (1.0f + exp(-v))) * u;", STORE)
    stripe = (HERE / "stripe.metal").read_text()
    down = stripe[stripe.index("kernel void kernel_volna_stripe"):stripe.index("template [[host_name")]
    down = once(down, "kernel_volna_stripe", "kernel_volna_pass3_down")
    for i, arg in enumerate(("args", "src0", "src1", "dst", "src2")):
        down = once(down, arg + ",\n", f"{arg} [[buffer({i})]],\n")
    down = once(down, "const uint K = FC_mul_mv_mma_ne00;", "constexpr uint K = 7680;")
    down = once(down, "const short NSG = FC_mul_mv_mma_nsg;", "constexpr short NSG = 16, NT = 2;")
    down = once(down, "device const float2 * x = (device const float2 *)src1 + n*(K/2) + sg*16 + m;",
                "device const float4 * packet = (device const float4 *)src1 + sg*64 + lane;")
    i = down.index("        device const float2 * a =")
    j = down.index("        uint packed[NT];", i)
    return gate + down[:i] + LOAD + down[j:]


def integrate(root):
    m = Path(root) / "ggml/src/ggml-metal"
    ops, shader = m/"ggml-metal-ops.cpp", m/"kernels/mul_mv_mma.metal"
    cpp, msl = ops.read_text(), shader.read_text()
    if ("VOLNA_PASS3" in cpp or "kernel_volna_pass3" in msl or
            "kernel_volna_body_ffn" not in msl or "kernel_volna_stripe_2" not in msl):
        raise ValueError("Apply once after body.py and down.py")
    key = "    int n_nodes() const {"
    cpp = once(cpp, key, """    const ggml_tensor * pass3_next = nullptr;
    bool pass3_add = false;
    ggml_metal_pipeline_with_params pass3_pipe = {};
    bool pass3_private(int i) const {
        return ggml_node_has_n_uses(gf, idxs[i], 1);
    }

""" + key)
    key = "static int volna_ffn_encode(ggml_metal_op_t ctx, ggml_tensor * op) {"
    cpp = once(cpp, key, """static bool volna_pass3_prepare(ggml_metal_op_t, int, ggml_metal_pipeline_with_params &);
static int volna_ffn_encode(ggml_metal_op_t ctx, ggml_tensor * op, int idx) {""")
    cpp = once(cpp, "volna_ffn_encode(ctx, node);", "volna_ffn_encode(ctx, node, idx);")
    key = "    ggml_metal_encoder_set_pipeline(ctx->enc,pipe);\n    if (packed.metal)"
    cpp = once(cpp, key, "    if (packed.metal) volna_pass3_prepare(ctx, idx, pipe);\n" + key)
    key = "static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {"
    cpp = once(cpp, key, (HERE / "pass3.inc").read_text() + "\n" + key)
    key = "    const bool down = volna_down_select(ctx, op, fuse_add, pipeline);"
    cpp = once(cpp, key, key + """
    const bool pass3 = ctx->pass3_next == op;
    if (pass3) {
        GGML_ASSERT(down && pipeline.nsg == 16 && pipeline.nr0 == 16 && pipeline.nr1 == 8 &&
                    pipeline.smem == 8192 && fuse_add == ctx->pass3_add);
        pipeline.pipeline = ctx->pass3_pipe.pipeline;
        ctx->pass3_next = nullptr;
    }""")
    key = "    if (body_down) volna_body_log();"
    cpp = once(cpp, key, r'''    if (pass3) {
        static const int logged = std::fprintf(stderr, "VOLNA_PASS3 active\n");
        (void)logged;
    }
''' + key)
    key = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {"
    cpp = once(cpp, key, key + """
    if (ctx->pass3_next == ctx->node(idx)) return ggml_metal_op_mul_mat_mma(ctx, idx);""")
    msl += "\n" + shaders()
    shader.write_text(msl)
    ops.write_text(cpp)


if __name__ == "__main__":
    integrate(sys.argv[1])
