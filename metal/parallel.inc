// The target and the injection have independent allocators. Only the target
// writes layer_inp_dev. The engine drains both backends before reusing it.
extern bool volna_flow_target(void);
extern bool volna_flow_inject(void);

// One-shot handoff on the submitting thread. Never share an event across
// workers or wait for a value which has not already been submitted.
static _Thread_local ggml_metal_t vp_pending;

static bool vp_enabled(void) {
    const char * mode = getenv("VOLNA_PIPE");
    return mode && !strcmp(mode, "3");
}

// Locate the final write after graph optimization. Require all five disjoint
// tap columns in this Metal split and the output head still ahead of them.
static int vp_boundary(vs_program * p, const struct ggml_cgraph * gf) {
    if (vs_phase != 1 || !vp_enabled() || !volna_flow_target()) return 0;
    const struct ggml_tensor * features = NULL;
    int last = 0, head = 0, mask = 0;
    for (int i=0; i<gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT && t->ne[0] == 128000 && t->ne[1] == 8) head = i;
        if (t->op != GGML_OP_SET_ROWS || !t->src[2]) continue;
        const struct ggml_tensor * dst = t->src[2];
        const struct ggml_tensor * base = dst->view_src;
        if (!base || strcmp(base->name,"layer_inp_dev")) continue;
        if ((features && features != base) || !base->data || base->type != GGML_TYPE_F32 ||
            base->ne[0] != 5*2048 || !t->src[0] || t->src[0]->ne[0] != 2048 ||
            t->src[0]->ne[1] != 8 || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) return 0;
        const size_t stride = 2048*sizeof(float);
        const size_t col = dst->view_offs / stride;
        if (col >= 5 || dst->view_offs % stride || (mask & (1 << col))) return 0;
        mask |= 1 << col;
        features = base;
        last = i+1;
    }
    if (mask != 31 || last > head) return 0;
    p->vp_features = features->data;
    return last;
}

static bool vp_prepare(ggml_metal_t ctx) {
    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
    if (!ctx->vp_event) ctx->vp_event = [device newSharedEvent];
    if (!ctx->vp_queue && ctx->vp_event) ctx->vp_queue = [device newCommandQueue];
    return ctx->vp_queue && ctx->vp_event && ctx->vp_value < UINT64_MAX;
}

static void vp_signal(ggml_metal_t ctx, id<MTLCommandBuffer> buf) {
    id<MTLSharedEvent> event = ctx->vp_event;
    const uint64_t value = ++ctx->vp_value;
    [buf encodeSignalEvent:event value:value];
    [buf addCompletedHandler:^(id<MTLCommandBuffer> done) {
        // An errored signal buffer must not strand the second queue. The
        // ordinary ggml_metal_synchronize path still reports the GPU error.
        if (done.status == MTLCommandBufferStatusError && event.signaledValue < value)
            event.signaledValue = value;
    }];
}

static bool vp_accept(ggml_metal_t src, ggml_metal_t dst, const struct ggml_cgraph * gf) {
    if (!src || src == dst || src->dev != dst->dev || !volna_flow_inject() ||
        src->has_error || dst->cmd_buf_last || !src->vp_queue || !src->vp_value ||
        !src->volna_program.vp_features || !vp_enabled()) return false;
    for (int i=0; i<gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_GET_ROWS && t->src[0] &&
            t->src[0]->data == src->volna_program.vp_features &&
            t->ne[0] == 5*2048 && t->ne[1] == 8 && (t->flags & GGML_TENSOR_FLAG_COMPUTE))
            return true;
    }
    return false;
}

// Diagnostic only. GPUStartTime can include the wait for the producer, so
// clamp both windows to the end of the command buffer publishing the taps.
static void vp_report(ggml_metal_t ctx) {
    id<MTLCommandBuffer> a = ctx->vp_tail_cb, b = ctx->vp_inject_cb, s = ctx->vp_signal_cb;
    if (a.status == MTLCommandBufferStatusCompleted && b.status == MTLCommandBufferStatusCompleted &&
        s.status == MTLCommandBufferStatusCompleted && s.GPUEndTime > 0) {
        const double start = MAX(a.GPUStartTime, s.GPUEndTime);
        const double inject = MAX(b.GPUStartTime, s.GPUEndTime);
        const double overlap = MIN(a.GPUEndTime, b.GPUEndTime) - MAX(start, inject);
        fprintf(stderr, "VOLNA_OVERLAP tail_us=%.3f inject_us=%.3f overlap_us=%.3f\n",
                1e6*MAX(0.,a.GPUEndTime-start), 1e6*MAX(0.,b.GPUEndTime-inject), 1e6*MAX(0.,overlap));
    }
    [ctx->vp_tail_cb release]; ctx->vp_tail_cb = nil;
    [ctx->vp_signal_cb release]; ctx->vp_signal_cb = nil;
    [ctx->vp_inject_cb release]; ctx->vp_inject_cb = nil;
}

static void vp_wait(ggml_metal_t src, ggml_metal_t dst, id<MTLCommandBuffer> buf) {
    [buf encodeWaitForEvent:src->vp_event value:src->vp_value];
    const char * trace = getenv("VOLNA_PIPE_TRACE");
    if (trace && !strcmp(trace, "1") && !dst->vp_inject_cb) {
        dst->vp_signal_cb = [src->vp_signal_cb retain];
        dst->vp_tail_cb = [src->cmd_buf_last retain];
        dst->vp_inject_cb = [buf retain];
    }
    if (!src->vp_logged) {
        fprintf(stderr,"VOLNA_PARALLEL active\n");
        src->vp_logged = true;
    }
}
