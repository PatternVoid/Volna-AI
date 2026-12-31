"""Opt-in second queue for DFlash2 injection on the b13368 stream executor."""
from pathlib import Path
import sys


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError("Unrecognized fast stream near " + old)
    return src.replace(old, new)


def integrate(root):
    root = Path(root)
    model = root / "src/llama-model.cpp"
    metal = root / "ggml/src/ggml-metal"
    header, context = metal/"volna-stream.h", metal/"ggml-metal-context.m"
    m, h, c = model.read_text(), header.read_text(), context.read_text()
    if "vp_pending" in c:
        raise ValueError("Already patched")
    # Expand the device taps ahead of the LM head once. The separate producer
    # check at replay time is necessary because llama.cpp can reuse a graph.
    m = once(m, "    llm->build_layer_inp_dev();", "    if (!vp_early) llm->build_layer_inp_dev();")
    key = "    llm->build_logits();"
    m = once(m, key, '''    const char * vp_mode = std::getenv("VOLNA_PIPE");
    const bool vp_early = arch == LLM_ARCH_LFM3 && params.layer_inp_dev &&
            params.ubatch.n_tokens == 8 && params.n_outputs == 8 && vp_mode && !std::strcmp(vp_mode, "3");
    if (vp_early) llm->build_layer_inp_dev();
''' + key)
    key = "    uint64_t generation;"
    h = once(h, key, key + """
    size_t vp_signal_at;
    const void * vp_features;""")
    key = "    vs_program volna_program;"
    c = once(c, key, key + """
    id<MTLSharedEvent> vp_event;
    id<MTLCommandQueue> vp_queue;
    id<MTLCommandBuffer> vp_signal_cb, vp_tail_cb, vp_inject_cb;
    uint64_t vp_value;
    bool vp_logged;""")
    key = "    vs_reset(&ctx->volna_program);"
    c = once(c, key, """    if (vp_pending == ctx) vp_pending = NULL;
    [ctx->vp_event release];
    [ctx->vp_queue release];
    [ctx->vp_tail_cb release];
    [ctx->vp_signal_cb release];
    [ctx->vp_inject_cb release];
""" + key)
    key = "void ggml_metal_synchronize(ggml_metal_t ctx) {"
    c = once(c, key, key + "\n    if (vp_pending == ctx) vp_pending = NULL;")
    key = "    // check status of all command buffers"
    c = once(c, key, "    if (ctx->vp_inject_cb) vp_report(ctx);\n\n" + key)
    key = "static void vs_run(ggml_metal_t ctx, id<MTLCommandQueue> queue, const vs_program * p) {"
    c = once(c, key, Path(__file__).with_suffix(".inc").read_text() + "\n\n" +
             key[:-3] + ", ggml_metal_t producer) {")
    key = "    const vs_command * end=p->code+p->n;"
    c = once(c, key, key + """
    const bool send = !producer && vs_phase == 1 && p->vp_signal_at && p->vp_signal_at < p->n &&
                      vp_enabled() && volna_flow_target() && vp_prepare(ctx);""")
    key = "            [buf enqueue];"
    c = once(c, key, key + "\n            if (producer && !count) vp_wait(producer, ctx, buf);")
    key = """        if (merge && c+1<end) continue;
        [buf commit];"""
    c = once(c, key, """        const bool signal = send && (size_t)(c+1-p->code) == p->vp_signal_at;
        if (signal) vp_signal(ctx, buf);
        else if (merge && c+1<end) continue;
        [buf commit];
        if (signal) {
            vp_pending = ctx;
            [ctx->vp_signal_cb release];
            ctx->vp_signal_cb = [buf retain];
        }""")
    key = "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {"
    c = once(c, key, key + """
    ggml_metal_t producer = vp_pending;
    vp_pending = NULL;""")
    key = "        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {"
    c = once(c, key, key + """
            if (!vp_accept(producer, ctx, gf)) producer = NULL;
            if (producer) queue = producer->vp_queue;""")
    c = once(c, "vs_run(ctx,queue,&ctx->volna_program);", "vs_run(ctx,queue,&ctx->volna_program,producer);")
    key = "            const int n_nodes_chunk = 256;"
    c = once(c, key, key + """
            const int ready = vs_recording == &ctx->volna_program ? vp_boundary(vs_recording, gf) : 0;""")
    key = "                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {"
    c = once(c, key, """                const int stop = i0 < ready ? ready : gf->n_nodes;
                while (i1 < MIN(i0 + n_nodes_chunk, stop)) {""")
    key = "                [cmd_buf enqueue];\n\n                ggml_metal_op_t ctx_op"
    c = once(c, key, """                [cmd_buf enqueue];
                if (producer && i0 == 0) vp_wait(producer, ctx, cmd_buf);

                ggml_metal_op_t ctx_op""")
    key = "                ggml_metal_op_free(ctx_op);"
    c = once(c, key, key + """
                // Never split through a fused group. If rounding skipped the
                // planned boundary this program keeps using the original FIFO.
                if (ready && i1 == ready && vs_recording && !vs_recording->failed &&
                        vs_recording->n && vs_recording->code[vs_recording->n-1].op == VS_END)
                    vs_recording->vp_signal_at = vs_recording->n;""")
    model.write_text(m)
    header.write_text(h)
    context.write_text(c)


if __name__ == "__main__":
    integrate(sys.argv[1])
