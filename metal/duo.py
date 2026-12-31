"""Optional pairwise scalar-order projection in the independent control context."""
from pathlib import Path
import sys

SELECT = r"""
    static const bool duo = [] {
        const char * v = std::getenv("VOLNA_DUO");
        return v && !std::strcmp(v,"1");
    }();
    if (duo && ne11>1 && ne11%2==0 && ne11<=16 && volna_control_vectors() &&
        ne00%512==0 && ne01%8==0 && ne02==1 && ne03==1 && ne12==1 && ne13==1 &&
        op->src[0]->type==GGML_TYPE_Q4_0 && op->src[1]->type==GGML_TYPE_F32 &&
        op->type==GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
        ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op)) {
        const char * name="kernel_volna_duo";
        auto duo_pipe=ggml_metal_library_get_pipeline(lib,name);
        if (!duo_pipe.pipeline) duo_pipe=ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
        GGML_ASSERT(duo_pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(duo_pipe)>=64);
        ggml_metal_encoder_set_pipeline(enc,duo_pipe);
        ggml_metal_encoder_set_bytes(enc,&args,sizeof(args),0);
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[0]),1);
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),2);
        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),3);
        ggml_metal_encoder_dispatch_threadgroups(enc,ne01/8,ne11/2,1,32,2,1);
        static const int logged=std::fprintf(stderr,"VOLNA_DUO vectors\n");
        (void)logged;
        return 1;
    }
"""


def integrate(root):
    metal=Path(root)/"ggml/src/ggml-metal"
    ops=metal/"ggml-metal-ops.cpp"
    shader=metal/"kernels/mul_mv.metal"
    marker="    static const bool reorder = [] {"
    s=ops.read_text()
    if s.count(marker)!=1 or "VOLNA_DUO" in s:
        raise ValueError("Apply once after locality")
    ops.write_text(s.replace(marker,SELECT+marker))
    shader.write_text(shader.read_text()+"\n"+Path(__file__).with_suffix(".metal").read_text())


if __name__=="__main__":
    integrate(sys.argv[1])
