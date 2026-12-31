"""After integrate.py --wide, add one Metal dispatch for Q4_0 gate, up and SwiGLU."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GRAPH = r"""
        ggml_tensor * ffn_out = nullptr;
        static const bool fuse_ffn = [] {
            const char * flag = std::getenv("VOLNA_FUSE");
            return flag && std::strcmp(flag, "1")==0;
        }();
        auto & layer = model.layers[il];
        auto * gate_w = layer.ffn_gate;
        auto * up_w = layer.ffn_up;
        if (fuse_ffn && !decision && volna_tree_graph() && loras->empty() &&
            hparams.swiglu_clamp_shexp[il] <= 1e-6f && !layer.ffn_gate_b && !layer.ffn_up_b && !layer.ffn_down_b &&
            gate_w && up_w && gate_w->type == GGML_TYPE_Q4_0 && up_w->type == GGML_TYPE_Q4_0 &&
            gate_w->ne[0] == 2048 && gate_w->ne[1] == 7680 && ggml_is_matrix(gate_w) &&
            ggml_are_same_shape(up_w,gate_w) && ggml_is_contiguous(gate_w) && ggml_is_contiguous(up_w) &&
            ffn_norm_out->type == GGML_TYPE_F32 && ggml_is_contiguous(ffn_norm_out) &&
            ggml_is_matrix(ffn_norm_out) && ffn_norm_out->ne[0] == 2048 && ffn_norm_out->ne[1] == 8 &&
            !get_weight_scale(up_w) && !get_weight_scale(gate_w) && !get_input_scale(up_w) && !get_input_scale(gate_w) &&
            build_hadamard_input(gate_w, ffn_norm_out) == ffn_norm_out &&
            build_hadamard_input(up_w, ffn_norm_out) == ffn_norm_out) {
            ggml_tensor * srcs[] = { gate_w, up_w, ffn_norm_out };
            auto * glu = ggml_custom_4d(ctx0, GGML_TYPE_F32, 7680, 8, 1, 1, srcs, 3,
                [](ggml_tensor *, int, int, void *) { GGML_ABORT("VOLNA_FUSE requires Metal"); }, 1, nullptr);
            glu->op_params[GGML_INTERNAL_OP_PARAMS] = 0x56464638;
            cb(glu, "volna_swiglu", il);
            ffn_out = build_lora_mm(layer.ffn_down, glu);
        } else {
            ffn_out = build_lfm_dense_ffn(ffn_norm_out, il);
        }
"""
DISPATCH = r"""
static int volna_ffn_encode(ggml_metal_op_t ctx, ggml_tensor * op) {
    const char * name = "kernel_volna_ffn";
    auto pipe = ggml_metal_library_get_pipeline(ctx->lib,name);
    if (!pipe.pipeline) pipe = ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
    GGML_ASSERT(pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipe) >= 256);
    ggml_metal_encoder_set_pipeline(ctx->enc,pipe);
    for (int i=0; i<3; ++i)
        ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(op->src[i]),i);
    ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(op),3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,480,1,1,32,8,1);
    if (volna_tree_parents()) {
        static const int recorded = std::fprintf(stderr, "VOLNA_FUSE active\n");
        (void) recorded;
    }
    return 1;
}
"""
ACCEPT = """            if (op->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56464638)
                return has_simdgroup_mm && op->type == GGML_TYPE_F32 && op->ne[0] == 7680 && op->ne[1] == 8 &&
                    op->src[0] && op->src[1] && op->src[2] &&
                    op->src[0]->type == GGML_TYPE_Q4_0 && op->src[1]->type == GGML_TYPE_Q4_0 &&
                    op->src[2]->type == GGML_TYPE_F32;
"""

def once(s, key, new):
    if s.count(key)!=1: raise ValueError("Unexpected source near "+key)
    return s.replace(key,new)

def integrate(root):
    g=root/"ggml/src/ggml-metal"
    msl=g/"kernels/mul_mv_mma.metal"
    model=root/"src/models/lfm3.cpp"
    dev=g/"ggml-metal-device.m"
    ops=g/"ggml-metal-ops.cpp"
    for p,h in ((msl,"e3add622cd1a881e810d4abce1397e16c1333519ab5856ccd85280417fc42e9a"),
                (model,"fcdce884b23783ef81d9612c90b0f499f9ddff1e4cff440467c5a97b3c47b4a3")):
        if sha256(p.read_bytes()).hexdigest()!=h: raise ValueError("Expected pristine b13368 "+p.name)
    s=msl.read_text()
    i=s.index("    float acc[RT][NT][2] = {};",s.index("kernel void kernel_mul_mv_mma_blk("))
    j=s.index("    mul_mv_mma_store<NT, RT>", i)
    body=once(s[i:j],"FC_mul_mv_mma_ne00","2048")
    kernel=once((HERE/"ffn.metal").read_text(),"    // VOLNA_MMA_BODY",body)
    cpp='#include <cstdlib>\n#include <cstring>\nextern "C" bool volna_tree_graph();\n'+once(model.read_text(),
            "        ggml_tensor * ffn_out = build_lfm_dense_ffn(ffn_norm_out, il);",GRAPH)
    anchor="        case GGML_OP_CUSTOM:\n"
    accept=once(dev.read_text(),anchor,anchor+ACCEPT)
    enc=once(ops.read_text(),anchor,anchor+"            if (node->op_params[GGML_INTERNAL_OP_PARAMS] == 0x56464638) { n_fuse = volna_ffn_encode(ctx, node); break; }\n")
    key="static int ggml_metal_op_encode_impl("
    enc=once(enc,key,DISPATCH+"\n"+key)
    for p,text in ((msl,s+"\n"+kernel),(model,cpp),(dev,accept),(ops,enc)): p.write_text(text)

if __name__=="__main__":
    integrate(Path(sys.argv[1]))
