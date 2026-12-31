// One packed block holds the same 32 Q4_0 blocks as the original two
// matrices. No requantization. Interleave gate and up per SIMD lane.
#import <objc/runtime.h>
static char volna_packs_key;
struct ggml_metal_buffer_id volna_pack_pair(struct ggml_metal_buffer_id g, struct ggml_metal_buffer_id u);
struct ggml_metal_buffer_id volna_pack_pair(struct ggml_metal_buffer_id g, struct ggml_metal_buffer_id u) {
    id<MTLBuffer> gate = (id)g.metal, up = (id)u.metal;
    const size_t size = 7680*64*18;
    if (!gate || !up || gate.device!=up.device || gate.storageMode!=MTLStorageModeShared ||
        up.storageMode!=MTLStorageModeShared || gate.length<size || up.length<size ||
        g.offs>gate.length-size || u.offs>up.length-size || !gate.contents || !up.contents)
        return (struct ggml_metal_buffer_id){0};
    @synchronized(gate) {
        // The cache dies with the immutable Metal model buffer. This
        // executable loads a single target and never updates it in place.
        NSMutableDictionary * cache = objc_getAssociatedObject(gate,&volna_packs_key);
        if (!cache) {
            cache = [NSMutableDictionary dictionary];
            objc_setAssociatedObject(gate,&volna_packs_key,cache,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        NSArray * key = @[@(g.offs),[NSValue valueWithPointer:(const void *)up],@(u.offs)];
        id<MTLBuffer> pack = cache[key];
        if (!pack) {
            pack = [gate.device newBufferWithLength:2*size options:MTLResourceStorageModeShared];
            if (!pack) return (struct ggml_metal_buffer_id){0};
            const unsigned char * a[2] = { (const unsigned char *)gate.contents+g.offs,
                                           (const unsigned char *)up.contents+u.offs };
            unsigned char * out = pack.contents;
            for (int group=0; group<480; ++group) {
                for (int k=0; k<64; ++k, out+=576) {
                    for (int row=0; row<8; ++row) {
                        for (int t=0; t<4; ++t) {
                            const int r=group*16+(t%2)*8+row;
                            const unsigned char * block=a[t/2]+(64*r+k)*18;
                            memcpy(out+512+row*8+t*2,block,2);
                            for (int j=0; j<4; ++j) {
                                const int lane=(row/4)*16+(row%4)*2+(j/2)*8+j%2;
                                memcpy(out+lane*16+t*4,block+2+j*4,4);
                            }
                        }
                    }
                }
            }
            cache[key] = pack;
            [pack release];
        }
        return (struct ggml_metal_buffer_id){.metal=(void *)pack,.offs=0};
    }
}
