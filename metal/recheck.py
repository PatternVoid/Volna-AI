"""Dispatch known prefix positions as parallel instances of the single-token kernels."""
from pathlib import Path
import sys


def once(code, old, new):
    if code.count(old)!=1:
        raise ValueError("Expected b13368 Metal backend at "+old)
    return code.replace(old,new)


def integrate(root):
    root = Path(root)
    ops = root/"ggml/src/ggml-metal/ggml-metal-ops.cpp"
    text = ops.read_text()
    if "volna_control_vectors" in text or "volna_down_select" not in text:
        raise ValueError("Apply once after the matrix patches")
    marker = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {"
    text = once(text,marker,'extern "C" bool volna_control_vectors();\n'+marker)
    call = "    if (volna_native_head(ctx, idx, op)) return 1;"
    text = once(text,call,'''    if (volna_control_vectors() && op->src[1]->ne[1] > 1) {
        static const int logged = std::fprintf(stderr,"VOLNA_RECHECK vectors\\n");
        (void) logged;
        return ggml_metal_op_mul_mat_mv(ctx,idx);
    }
'''+call)
    text = once(text,"                          ne11, ne01);",
                     "                          ne11, volna_control_vectors() ? 1 : ne01);")
    ops.write_text(text)
    (root/"src/volna-recheck-enabled").write_text("LFM3 greedy prefix replay\n")


if __name__=="__main__":
    integrate(sys.argv[1])
