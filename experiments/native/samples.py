"""Instrument a separate b13368 + Volna Fusion build for supervised DFlash2 updates."""
from pathlib import Path
from sys import argv


def change(path, pairs):
    src = path.read_text()
    for a,b in pairs:
        if src.count(a) != 1:
            raise ValueError(f"Unexpected source in {path.name} near {a[:50]}")
        src = src.replace(a,b)
    path.write_text(src)


def apply(root, wide):
    metal = root / "ggml/src/ggml-metal"
    change(root/"src/models/dflash2.cpp", [
        ("dense(unary, GGML_TYPE_F32, 16, 8) &&", "dense(res->t_embd, GGML_TYPE_F32, 2048, 8) && dense(unary, GGML_TYPE_F32, 16, 8) &&"),
        ("gate, candidates, unary, tokens};", "gate, candidates, unary, tokens, res->t_embd};"),
        ("2048, 8, 1, 1, srcs, 6,", "2048, 8, 1, 1, srcs, 7,")])
    change(metal/"ggml-metal-ops.cpp", [
        ("ggml_metal_get_buffer_id(op), 6);\n    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 32, 8",
         "ggml_metal_get_buffer_id(op), 6);\n    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[6]), 7);\n    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 32, 8")])
    change(metal/"kernels/mul_mv.metal", [
        ("float * lattice                [[buffer(6)]],", "float * lattice                [[buffer(6)]],\n        device const float * hidden [[buffer(7)]],"),
        ("if (slot >= 272 && slot < 2048) row[slot] = 0.0f;", """
    // These slots are padding in the selector lattice and never consulted by the tree.
    if (slot < 16) row[272+slot] = unary[pos*16+slot];
    if (slot < 256) row[288+slot] = gate[pos*256+slot];
    if (slot < 1024) {
        const int j = pos*2048+2*slot;
        row[544+slot] = as_type<float>(half2(hidden[j], hidden[j+1]));
    }
    if (slot >= 1568 && slot < 2048) row[slot] = 0.0f;""")])
    change(wide/"draft.h", [("        return build_tree(lattice, draft_depth,", """
        if (const char * path = std::getenv("VOLNA_SAMPLES")) {
            if (draft_depth!=8 || stride!=2048 || k!=16) throw std::logic_error("Bad sample layout");
            static std::ofstream data(path, std::ios::binary | std::ios::out | std::ios::app);
            int32_t prefix[2] = {base, last};
            data.write((const char *)prefix, sizeof(prefix));
            for (int j=1;j<8;++j) data.write((const char *)(lattice+stride*j), 1568*sizeof(float));
            data.flush();
            if (!data) throw std::runtime_error("Sample write failed");
        }
        return build_tree(lattice, draft_depth,""")])

if __name__ == "__main__":
    apply(Path(argv[1]), Path(argv[2]))
