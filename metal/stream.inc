// Volna Metal runtime for an immutable 8-row verification or proposal graph.
// Only eligible after llama.cpp has checked its scheduler and graph for reuse.
// Capture is thread-local, program ownership is per Metal backend instance.
_Thread_local vs_program * vs_recording;
static _Thread_local uint64_t vs_epoch;
static _Thread_local int vs_phase;

void volna_stream_select(int phase, uint64_t epoch);
void volna_stream_select(int phase, uint64_t epoch) {
    vs_epoch = epoch;
    vs_phase = phase;
}

static void vs_reset(vs_program * p) {
    for (size_t i=0;i<p->n;++i) {
        vs_command * c=p->code+i;
        if (c->op == VS_BYTES) free(c->bytes.data);
        if (c->op == VS_BUFFER || c->op == VS_PIPE) [c->binding.object release];
    }
    free(p->inputs);
    free(p->code);
    *p=(vs_program){0};
}

static bool vs_same(const vs_program * p, const struct ggml_cgraph * gf) {
    if (p->failed || !p->n || p->graph != gf || p->generation != vs_epoch ||
        p->count != gf->n_nodes || p->code[p->n-1].op != VS_END) return false;
    for (int i=0;i<gf->n_nodes;++i) {
        const vs_node * node=p->inputs+i;
        const struct ggml_tensor * t=gf->nodes[i];
        if (node->tensor!=t || node->data!=t->data || node->buffer!=t->buffer ||
            memcmp(t->op_params,node->params,sizeof(node->params))) return false;
        for (int j=0;j<GGML_MAX_SRC;++j) {
            if (node->sources[j] != (t->src[j] ? t->src[j]->data : NULL)) return false;
        }
    }
    return true;
}

static void vs_begin(vs_program * p, const struct ggml_cgraph * gf) {
    vs_reset(p);
    p->inputs=calloc(gf->n_nodes,sizeof(vs_node));
    if (!p->inputs) return;
    for (int i=0;i<gf->n_nodes;++i) {
        vs_node * node=p->inputs+i;
        const struct ggml_tensor * t=gf->nodes[i];
        node->tensor=t;
        node->data=t->data;
        node->buffer=t->buffer;
        for (int j=0;j<GGML_MAX_SRC;++j) {
            node->sources[j] = t->src[j] ? t->src[j]->data : NULL;
        }
        memcpy(node->params,t->op_params,sizeof(node->params));
    }
    p->graph=gf;
    p->generation=vs_epoch;
    p->count=gf->n_nodes;
    vs_recording=p;
}

static void vs_run(ggml_metal_t ctx, id<MTLCommandQueue> queue, const vs_program * p) {
    // Every submission has fresh Metal command buffers. Keep the dependency
    // barriers and encoder boundaries of the validated first execution.
    const vs_command * end=p->code+p->n;
    const char * value=getenv("VOLNA_SUBMIT");
    const bool merge=vs_phase==1 && value && !strcmp(value,"1");
    id<MTLCommandBuffer> buf=nil;
    int count=0;
    for (const vs_command * c=p->code; c<end; ++c) {
        if (!buf) {
            buf=[[queue commandBufferWithUnretainedReferences] retain];
            [buf enqueue];
        }
        ++count;
        id<MTLComputeCommandEncoder> enc=ctx->use_concurrency ?
            [buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [buf computeCommandEncoder];
        for (;c->op!=VS_END;++c) {
            switch (c->op) {
                case VS_PIPE: [enc setComputePipelineState:c->binding.object]; break;
                case VS_BYTES: [enc setBytes:c->bytes.data length:c->bytes.length atIndex:c->index]; break;
                case VS_BUFFER: [enc setBuffer:c->binding.object offset:c->binding.offset atIndex:c->index]; break;
                case VS_SCRATCH: [enc setThreadgroupMemoryLength:c->binding.offset atIndex:c->index]; break;
                case VS_GRID:
                    [enc dispatchThreadgroups:MTLSizeMake(c->grid.x,c->grid.y,c->grid.z)
                        threadsPerThreadgroup:MTLSizeMake(c->grid.w,c->grid.h,c->grid.d)];
                    break;
                case VS_SYNC: [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; break;
                case VS_END: break;
            }
        }
        [enc endEncoding];
        if (merge && c+1<end) continue;
        [buf commit];
        [ctx->cmd_bufs_ext addObject:buf];
        ctx->cmd_buf_last=buf;
        buf=nil;
    }
    if (!ctx->volna_runs++) {
        if (merge && count>1) fprintf(stderr,"VOLNA_SUBMIT active encoders=%d\n",count);
        fprintf(stderr,"VOLNA_STREAM active %s %zu commands\n",vs_phase==1 ? "target" : "draft",p->n);
    }
}
