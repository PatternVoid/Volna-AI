"""Isolate down projection scheduling. Same sixteen K lanes and F32 reduction."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def once(text,key,new):
    if text.count(key)!=1: raise ValueError("wrong source version near "+key)
    return text.replace(key,new)


def integrate(root):
    m=Path(root)/"ggml/src/ggml-metal"
    shader,ops=m/"kernels/mul_mv_mma.metal",m/"ggml-metal-ops.cpp"
    s,c=shader.read_text(),ops.read_text()
    if "kernel_volna_panel" in s or "kernel_volna_stripe" not in s:
        raise ValueError("Apply once after down")
    # 7680 / (32 * 16) = 15. A triplet has no incomplete tail.
    stripe=(HERE/"stripe.metal").read_text()
    panel=stripe.replace("kernel_volna_stripe","kernel_volna_panel")
    panel=once(panel,"#pragma clang loop unroll_count(2)","#pragma clang loop unroll_count(3)")
    panel=once(panel,"const uint K = FC_mul_mv_mma_ne00;","const uint K = 7680;")
    panel=once(panel,"const short NSG = FC_mul_mv_mma_nsg;","const short NSG = 16;")
    # Leave add as a function constant. Offsets remain unchanged.
    key="    const int nt = m == 512 ? 1 : (stripe && m==6144) ? 4 : 2;"
    c=once(c,key,r"""    static const int request = [] {
        const char * v = std::getenv("VOLNA_PANEL");
        return v && v[0]>='1' && v[0]<='3' && !v[1] ? v[0]-'0' : 0;
    }();
    const int panel = stripe && k==7680 && slices==16 ? request : 0;
    const int nt = panel ? (1<<(panel-1)) : m == 512 ? 1 : (stripe && m==6144) ? 4 : 2;""")
    key='nt==2 ? "kernel_volna_stripe_2" : "kernel_volna_stripe_4";'
    c=once(c,key,key+'''
    if (panel) base = nt==1 ? "kernel_volna_panel_1" :
                      nt==2 ? "kernel_volna_panel_2" : "kernel_volna_panel_4";''')
    key='    pipe.nr0 = 8*nt;'
    c=once(c,key,r'''    if (panel) {
        static const int logged = std::fprintf(stderr, "VOLNA_PANEL active mode=%d\n",panel);
        (void)logged;
    }
'''+key)
    ops.write_text(c)
    shader.write_text(s+"\n"+panel)


if __name__=="__main__":
    integrate(sys.argv[1])
