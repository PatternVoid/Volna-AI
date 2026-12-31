"""Install the LFM tree short convolution in a b13368 build tree (after integrate.py)."""
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
BRANCH = """    if (volna_tree_graph() && hparams.causal_attn &&
#ifdef __APPLE__
        ((model.arch == LLM_ARCH_LFM3 && d_conv == 6) ||
         (model.arch == LLM_ARCH_LFM2MOE && d_conv == 2)) &&
        (n_seq_tokens == 8 || n_seq_tokens == 15) &&
#else
        model.arch == LLM_ARCH_LFM3 && d_conv == 6 && (n_seq_tokens == 8 || n_seq_tokens == 15) &&
#endif
        n_seqs == 1 && n_seq_tokens <= cparams.n_rs_seq + 1 &&
        mctx_recr->get_rs_snapshots()) {
        auto * y = volna_tree_conv(ctx0, gf, res, inp_recr, bcx, conv,
                                   model.layers[il].shortconv.conv, conv_state);
        cb(y, "volna.tree.shortconv", il);
        y = build_lora_mm(model.layers[il].shortconv.out_proj, y);
        cb(y, "model.layers.{}.conv.out_proj", il);
        return y;
    }

"""
SUPPORT = """        case GGML_OP_CUSTOM:
            return op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56435438 &&
                   op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
                   (op->src[0]->ne[1] == 8 || op->src[0]->ne[1] == 15) &&
                   (op->src[2]->ne[0] == 3 || op->src[2]->ne[0] == 7) &&
                   op->ne[1] == op->src[0]->ne[1]*op->src[2]->ne[0] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_I32;
"""


def integrate(root: Path):
    src = root / "src"
    metal = root / "ggml/src/ggml-metal"
    model = src / "models/lfm-base.cpp"
    graph = src / "llama-graph.h"
    device = metal / "ggml-metal-device.m"
    ops = metal / "ggml-metal-ops.cpp"
    mv = metal / "kernels/mul_mv.metal"
    for path, digest in (
        (model, "506c0e629827f0206adf65fa33224b96694dc040b63a09c337c9cfe1b09f8d55"),
        (graph, "13187cb0c77db14c54c64ef0d2d6cf6c653fd664cfcee5365d43b79bd735409d"),
        (device, "69c8d37b9a52e10876d4e727b2895cdc0a354a3151ee15efa71ab28757b78ede"),
    ):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Ожидалась версия b13368 для {path.name}")
    files = {p: p.read_text(encoding="utf-8") for p in (model, graph, device, ops, mv)}
    if "kernel_volna_tree_conv" in files[mv]:
        raise ValueError("Tree convolution already installed")

    def before(path, anchor, text):
        if files[path].count(anchor) != 1:
            raise ValueError(f"Unexpected b13368 anchor in {path.name}: {anchor}")
        files[path] = files[path].replace(anchor, text + anchor)

    before(graph, "    ggml_tensor * s_copy;  // I32 [n_rs]",
           "    ggml_tensor * volna_windows = nullptr; // shared across LFM shortconv layers\n")
    before(model, "llm_build_lfm_base::llm_build_lfm_base(",
           (HERE / "tree_conv.inc").read_text(encoding="utf-8") + "\n")
    before(model, "    // causal prepends the state,", BRANCH)
    before(device, "        case GGML_OP_SSM_CONV:", SUPPORT)
    before(ops, "static int ggml_metal_op_encode_impl(",
           (HERE / "tree_conv_dispatch.inc").read_text(encoding="utf-8") + "\n")
    before(ops, "        case GGML_OP_SSM_CONV:",
           "        case GGML_OP_CUSTOM:\n            n_fuse = volna_dispatch_tree_conv(ctx, node);\n            break;\n")
    files[mv] += "\n" + (HERE / "tree_conv.metal").read_text(encoding="utf-8")
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
