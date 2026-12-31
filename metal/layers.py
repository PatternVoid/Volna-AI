"""Diagnostic only. Split a few validated target streams into timed layer segments."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def once(text,src,dst):
    if text.count(src)!=1: raise ValueError(src)
    return text.replace(src,dst)


def integrate(root):
    m=Path(root)/"ggml/src/ggml-metal"
    header=m/"volna-stream.h"
    ctx=m/"ggml-metal-context.m"
    h=once(header.read_text(),"    int count;","    int count, capture_node;")
    h=once(h,"    p->code[p->n++] = command;", """    if (command.op==VS_PIPE) command.index=p->capture_node;
    p->code[p->n++] = command;""")
    c=ctx.read_text()
    key="                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {"
    c=once(c,key,"""                // Mirror ggml_metal_op's filtered index array. Fused ops consume
                // several logical indices. Preserve the original graph coordinates.
                int origin[512], live=0;
                if (vs_recording) {
                    for (int j=i0;j<i1;j++) {
                        const struct ggml_tensor *t=gf->nodes[j];
                        if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) continue;
                        GGML_ASSERT(live<512);
                        origin[live++]=j;
                    }
                    GGML_ASSERT(live==ggml_metal_op_n_nodes(ctx_op));
                }
"""+key+"""
                    if (vs_recording) vs_recording->capture_node=origin[idx];""")
    key="static void vs_run(ggml_metal_t ctx,"
    c=once(c,key,(HERE/"layers.inc").read_text()+"\n"+key)
    key="    const vs_command * end=p->code+p->n;"
    c=once(c,key,key+"""
    if (vs_phase==1 && ctx->volna_runs>1 && ctx->volna_runs<=13 && getenv("VOLNA_LAYERS")) {
        vs_profile(ctx,queue,p,(int)ctx->volna_runs++);
        return;
    }""")
    header.write_text(h)
    ctx.write_text(c)


if __name__=="__main__":
    integrate(sys.argv[1])
