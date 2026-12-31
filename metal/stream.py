"""Install the fixed-shape Volna Metal executor on the opt-in Fusion + draft_cache build."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def once(text, key, value):
    if text.count(key)!=1: raise ValueError("Unexpected b13368 source near "+key)
    return text.replace(key,value)


SELECT=r"""
    // Identify actual allocations rather than pointer values alone. A new
    // graph can occupy exactly the same memory as a discarded predecessor.
    static const bool use_stream = volna_env_one("VOLNA_STREAM");
    if (use_stream) {
        static std::atomic<uint64_t> next{1};
        auto & generation = volna_stream_id[volna_predict.running ? 1 : 0];
        if (!volna_reused) generation=next.fetch_add(1,std::memory_order_relaxed);
        const bool target = model.arch==LLM_ARCH_LFM3 && volna_tree_parents() && volna_tree_width()==8;
        const bool draft = model.arch==LLM_ARCH_DFLASH && volna_predict.running;
        // A separate input split can precede the Metal graph. Validate
        // the actual subgraph inside the Metal backend on every call.
        if (volna_reused && generation && (target || draft) && ubatch.n_tokens==8 && ubatch.n_seqs_unq==1 &&
            !cparams.cb_eval && !cparams.training && !sched_params_cur.parallel && !moe_cache &&
            !volna_is_verifying() && ggml_backend_sched_get_n_splits(sched.get())<=2) {
            volna_stream_select(target ? 1 : 2, generation);
        }
    }
"""


def integrate(root):
    root=Path(root)
    src=root/"src"
    m=root/"ggml/src/ggml-metal"
    hdr,cpp=src/"llama-context.h",src/"llama-context.cpp"
    dev,ctx=m/"ggml-metal-device.m",m/"ggml-metal-context.m"
    h,c=hdr.read_text(),cpp.read_text()
    if 'volna_stream_id' in h or 'volna_predict_hit' not in c: raise ValueError("Apply after draft_cache once")
    anchor='    bool volna_ordered = false;'
    h=once(h,anchor,anchor+'\n    uint64_t volna_stream_id[2] = {};')
    anchor='extern "C" int volna_tree_width();'
    c=once(c,anchor,anchor+'\n#include <atomic>\nextern "C" void volna_stream_select(int, uint64_t);\nextern "C" bool volna_is_verifying();')
    c=once(c,"    bool volna_predict_hit = false;","    bool volna_predict_hit = false, volna_reused = false;")
    c=once(c,'        n_reused++;','        n_reused++;\n        volna_reused = true;')
    anchor='    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);'
    c=once(c,anchor,SELECT+anchor+'\n    if (use_stream) volna_stream_select(0,0);')
    d=dev.read_text()
    q=ctx.read_text()
    inc='#import "volna-stream.h"\n'
    d=once(d,'struct ggml_metal_encoder {',inc+'struct ggml_metal_encoder {')
    commands=[
        ('setComputePipelineState:', 'VS_PIPE, .binding={pipeline.pipeline->obj,0}'),
        ('setBytes:', 'VS_BYTES, .index=idx, .bytes={data,size}'),
        ('setBuffer:', 'VS_BUFFER, .index=idx, .binding={(id)buffer.metal,buffer.offs}'),
        ('setThreadgroupMemoryLength:', 'VS_SCRATCH, .index=idx, .binding={nil,size}'),
        ('dispatchThreadgroups:', 'VS_GRID, .grid={tg0,tg1,tg2,tptg0,tptg1,tptg2}'),
        ('memoryBarrierWithScope:', 'VS_SYNC'),
        ('endEncoding]', 'VS_END')]
    for op,payload in commands:
        key='    [encoder->obj '+op
        d=once(d,key,'    if (vs_recording) vs_append((vs_command){.op='+payload+'});\n'+key)
    q=once(q,'struct ggml_metal {',inc+'struct ggml_metal {\n    vs_program volna_program;\n    uint64_t volna_runs;')
    anchor='ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {'
    q=once(q,anchor,(HERE/'stream.inc').read_text()+'\n'+anchor)
    q=once(q,'\n    Block_release(ctx->encode_async);','\n    vs_reset(&ctx->volna_program);\n    Block_release(ctx->encode_async);')
    key='            const int n_nodes_chunk = 256;'
    q=once(q,key,'''            if (vs_epoch && !ctx->debug_graph && gf->n_nodes>40 && !vs_recording) {
                if (vs_same(&ctx->volna_program,gf)) {
                    vs_run(ctx,queue,&ctx->volna_program);
                    return GGML_STATUS_SUCCESS;
                }
                vs_begin(&ctx->volna_program,gf);
            }
'''+key)
    anchor='                i0 = i1;\n            }'
    q=once(q,anchor,anchor+'\n            if (vs_recording == &ctx->volna_program) vs_recording = NULL;')
    (m/"volna-stream.h").write_bytes((HERE/"stream.h").read_bytes())
    for path,text in ((hdr,h),(cpp,c),(dev,d),(ctx,q)):
        path.write_text(text)


if __name__=='__main__':
    integrate(Path(sys.argv[1]))
