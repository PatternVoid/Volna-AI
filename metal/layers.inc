// A segment starts only at a fresh pipeline. The production command buffers
// are unchanged. Synchronizing here makes this unsuitable for throughput tests.
static void vs_profile(ggml_metal_t ctx, id<MTLCommandQueue> queue, const vs_program *p, int sample) {
    int layer=-1, part=0, old_layer=-1, old_part=0;
    int n=0, grids=0;
    id<MTLCommandBuffer> segments[512];
    int layers[512], parts[512], sizes[512];
    id<MTLCommandBuffer> buf=nil;
    id<MTLComputeCommandEncoder> enc=nil;
    for (const vs_command *c=p->code; c<p->code+p->n; ++c) {
        if (c->op==VS_PIPE) {
            GGML_ASSERT(c->index>=0 && c->index<p->count);
            const struct ggml_tensor *t=p->inputs[c->index].tensor;
            const struct ggml_tensor *w=t->src[0];
            int found=-1;
            for (int j=0;j<3 && found<0;j++) {
                if (t->src[j] && sscanf(t->src[j]->name,"blk.%d.",&found)==1) layer=found;
            }
            if (w && w->ne[0]==2048 && w->ne[1]==128000 && t->ne[0]==128000) part=4;
            else if (w && w->ne[0]==2048 && w->ne[1]==7680 && t->ne[0]==7680) part=2;
            else if (w && w->ne[0]==7680 && w->ne[1]==2048 && t->ne[0]==2048) part=3;
            else part=1;
        }
        if (buf && (c->op==VS_END || (c->op==VS_PIPE && grids &&
                (old_part!=part || old_layer!=layer)))) {
            [enc endEncoding];
            [buf commit];
            [ctx->cmd_bufs_ext addObject:buf];
            ctx->cmd_buf_last=buf;
            GGML_ASSERT(n<512);
            segments[n]=buf;
            layers[n]=old_layer;
            parts[n]=old_part;
            sizes[n]=grids;
            ++n;
            buf=nil;
            enc=nil;
            grids=0;
        }
        if (c->op==VS_END || (!buf && c->op==VS_SYNC)) continue;
        if (!buf) {
            buf=[[queue commandBufferWithUnretainedReferences] retain];
            [buf enqueue];
            enc=ctx->use_concurrency ? [buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                     : [buf computeCommandEncoder];
        }
        switch (c->op) {
            case VS_PIPE:
                old_layer=layer;
                old_part=part;
                [enc setComputePipelineState:c->binding.object]; break;
            case VS_BYTES: [enc setBytes:c->bytes.data length:c->bytes.length atIndex:c->index]; break;
            case VS_BUFFER: [enc setBuffer:c->binding.object offset:c->binding.offset atIndex:c->index]; break;
            case VS_SCRATCH: [enc setThreadgroupMemoryLength:c->binding.offset atIndex:c->index]; break;
            case VS_GRID:
                [enc dispatchThreadgroups:MTLSizeMake(c->grid.x,c->grid.y,c->grid.z)
                     threadsPerThreadgroup:MTLSizeMake(c->grid.w,c->grid.h,c->grid.d)];
                ++grids;
                break;
            case VS_SYNC: [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; break;
            case VS_END: break;
        }
    }
    GGML_ASSERT(buf==nil && n);
    [segments[n-1] waitUntilCompleted];
    for (int i=0;i<n;++i) {
        GGML_ASSERT(segments[i].status==MTLCommandBufferStatusCompleted);
        const double duration=(segments[i].GPUEndTime-segments[i].GPUStartTime)*1e6;
        fprintf(stderr,"VOLNA_LAYER %d %d %d %d %.4f\n",sample,layers[i],parts[i],sizes[i],duration);
    }
}
