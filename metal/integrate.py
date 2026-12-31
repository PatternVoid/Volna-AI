"""Integrate Volna into a fresh, pinned llama.cpp source tree in the build cache."""
import hashlib
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
OPS_HASH = "6192bd875b1a0bf947e3e9dd068a79718d90d20c8f5710480bdb16adf3979317"
MV_HASH = "5aea7772e52882485d0b5fe17ff5643419fbe8e703bda2c3e2e8ae4ac15c4036"
FA_HASH = "269395d132317074d1a04014171aac942d0d4ecb27a5c93bfb05afa57c0603cf"


def checked(file, digest):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Ожидался исходный файл llama.cpp b13368: {file.name}")
    return raw.decode()


def tree_attention(metal, ops):
    # At 256 KV slots only 8 of 32 workgroups read any keys. Drop only
    # completely empty groups, keeping the tile and reduction order intact.
    anchor = "            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {"
    if ops.count(anchor) != 1:
        raise ValueError("Unexpected b13368 Flash Attention dispatch")
    ops = ops.replace(anchor, """            if ((ne01 == 8 || ne01 == 15) && ne11_attn >= 256 && ne11_attn < 32*ncpsg &&
                ne11_attn % 256 == 0 && !has_sinks && !has_rows && volna_tree_parents()) {
                nwg = int(ne11_attn / ncpsg);
                static const int logged = std::fprintf(stderr, "VOLNA_TREE_ATTN groups=%d\\n", nwg);
                (void) logged;
            }
""" + anchor)
    # A reduction still uses all 32 SIMD lanes. Missing lanes must neither
    # touch the next row nor contribute to the softmax.
    aux = metal / "kernels/fa_aux.metal"
    code = checked(aux, FA_HASH)
    for source, replacement in (
        ("float S = ss[rid*(2*NWG) + 2*iwg + 0];", "float S = iwg < NWG ? ss[rid*(2*NWG) + 2*iwg + 0] : 0.0f;"),
        ("float M = ss[rid*(2*NWG) + 2*iwg + 1];", "float M = iwg < NWG ? ss[rid*(2*NWG) + 2*iwg + 1] : -FLT_MAX/2;"),
        ("simd_sum(htmp4[i*NWG + iwg]*ms)", "simd_sum(iwg < NWG ? htmp4[i*NWG + iwg]*ms : float4(0.0f))"),
    ):
        if code.count(source) != 1:
            raise ValueError("Unexpected b13368 Flash Attention reduction")
        code = code.replace(source, replacement)
    aux.write_text(code)
    return ops


def draft_vocab(root):
    models = root / "src/models"
    header = models / "models.h"
    selector = models / "dflash2.cpp"
    decl = checked(header, "9159a68ebdb5f740ec7cdfdcde28a318bd73ee6ec5857dea6b95eb487bacf382")
    code = checked(selector, "cafb4ca08efef19c2dd24d40aeb2387f327962b998420bc590d0f0b8f0db451e")
    anchor = "struct llama_model_dflash : public llama_model_base {"
    header.write_text('#include "ggml-cpp.h"\n' + decl.replace(anchor, anchor + """
    ggml_context_ptr volna_ctx;
    ggml_backend_buffer_ptr volna_buf;
    ggml_tensor * volna_ids = nullptr;
"""))
    # Unary scores use compact indices. Both pairwise tables and the exported
    # lattice need the original target token IDs, including for the anchor.
    anchor = "    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);"
    code = code.replace(anchor, """    if (auto * ids = static_cast<const llama_model_dflash &>(model).volna_ids) {
        auto * flat = ggml_reshape_1d(ctx0, candidates, top_k*n_tokens);
        candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ids, flat), top_k, n_tokens);
        // This worker consumes only the lattice. Never export compact logits
        // to llama_context as if each row contained the full vocabulary.
        res->t_logits = nullptr;
    }
""" + anchor)
    selector.write_text(code + "\n" + (HERE / "shortlist.inc").read_text())


def integrate(root, wide=False):
    metal = root / "ggml/src/ggml-metal"
    cpp = metal / "ggml-metal-ops.cpp"
    mv = metal / "kernels/mul_mv.metal"
    ops = checked(cpp, OPS_HASH)
    kernels = checked(mv, MV_HASH)
    anchor = ("static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {\n"
              "    ggml_tensor * op = ctx->node(idx);\n")
    if ops.count(anchor) != 1:
        raise ValueError("Невозможно определить место подключения Metal.")
    hook = (HERE / "dispatch.inc").read_text()
    msl = (HERE / "kernels.metal").read_text()
    verify = ""
    if wide:
        hook = '#define VOLNA_WIDE_BUILD 1\nextern "C" bool volna_moe_verify();\n' + hook
        # LFM2.5-24B changes expert routes under the normal batched MMA
        # projections. Use the single-row kernel for each column in one GPU
        # dispatch. Keep prefill, DSpark, LFM3 and long Wide80 blocks intact.
        verify = """
    if (volna_moe_verify() && op->src[1]->ne[1] > 1 && op->src[1]->ne[1] <= 16 &&
        op->src[1]->type == GGML_TYPE_F32 &&
        (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q6_K ||
         op->src[0]->type == GGML_TYPE_F32)) {
        static const int logged = std::fprintf(stderr, "VOLNA_MOE projection=mv\\n");
        (void) logged;
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }
"""
        msl += "\n" + (HERE / "wide.metal").read_text()
        if sys.platform == "darwin" or sys.platform.startswith("linux"):
            draft_vocab(root)
        ops = tree_attention(metal, ops)
    # The upstream build embeds mul_mv.metal. Its library routes kernels by
    # their public Metal names, so no override dylib or global state is needed.
    ops = ops.replace(anchor, hook + "\n" + anchor + verify + "    if (volna_dispatch(ctx, idx, op)) return 1;\n")
    cpp.write_text(ops)
    mv.write_text(kernels + "\n" + msl)
    if wide:
        if __package__:
            from . import tree_cache, tree_conv
        else:
            import tree_cache, tree_conv
        tree_cache.integrate(root)
        tree_conv.integrate(root)
        if sys.platform.startswith("linux"):
            if __package__:
                from . import cpu_head, cpu_vnni
            else:
                import cpu_head, cpu_vnni
            cpu_head.integrate(root)
            cpu_vnni.integrate(root)
        (root / "src" / "volna-tree-enabled").write_text("LFM3 b13368\n")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or len(sys.argv) == 3 and sys.argv[2] != "--wide":
        sys.exit("Usage: integrate.py LLAMA_SRC [--wide]")
    integrate(Path(sys.argv[1]), wide=len(sys.argv) == 3)
