"""Run neighboring check positions against the same weight tile before moving on."""
from pathlib import Path
import sys


def once(text, key, value):
    if text.count(key)!=1:
        raise ValueError("Expected b13368 at "+key)
    return text.replace(key,value)


def integrate(root):
    metal=Path(root)/"ggml/src/ggml-metal"
    ops,shader=metal/"ggml-metal-ops.cpp",metal/"kernels/mul_mv.metal"
    code,source=ops.read_text(),shader.read_text()
    anchor="static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {"
    if "volna_control_vectors" not in code or "VOLNA_LOCALITY" in code:
        raise ValueError("Apply once after recheck")
    code=once(code,anchor,'extern "C" bool volna_control_vectors();\n'+anchor)
    i=code.index(anchor)
    j=code.index("\n}",i)
    f=code[i:j]
    key="    ggml_metal_encoder_set_pipeline(enc, pipeline);"
    f=once(f,key,'''    static const bool reorder = [] {
        const char * value=std::getenv("VOLNA_LOCALITY");
        return value && std::strcmp(value,"1")==0;
    }();
    // For these two kernels nr0 is a template constant. Its negative
    // counterpart in the argument block denotes an exchanged grid.
    const bool exchange = reorder && ne11 > 1 && nr1 == 1 && volna_control_vectors() &&
        (op->src[0]->type==GGML_TYPE_Q4_0 || op->src[0]->type==GGML_TYPE_Q6_K);
    if (exchange) args.nr0 = -nr0;
'''+key)
    key="    if (op->src[0]->type == GGML_TYPE_F32 ||"
    f=once(f,key,'''    if (exchange) {
        ggml_metal_encoder_dispatch_threadgroups(enc,ne11,(ne01+nr0*nsg-1)/(nr0*nsg),ne12*ne13,32,nsg,1);
        static const int logged=std::fprintf(stderr,"VOLNA_LOCALITY vectors\\n");
        (void) logged;
        return 1;
    }
'''+key)
    code=code[:i]+f+code[j:]
    for key in ("kernel_mul_mv_q4_0_f32","kernel_mul_mv_q6_K_f32"):
        start=source.index("kernel void "+key+"(")
        end=source.index("\n}",start)
        kernel=once(source[start:end],", tgpig, tiisg, sgitg);",
                    ", args.nr0<0 ? tgpig.yxz : tgpig, tiisg, sgitg);")
        source=source[:start]+kernel+source[end:]
    shader.write_text(source)
    ops.write_text(code)


if __name__=="__main__":
    integrate(sys.argv[1])
