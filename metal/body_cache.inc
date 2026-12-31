// These shared allocations are owned by the immutable model's MTLBuffer.
// A command recording additionally retains the bindings until invalidated.
#import <objc/runtime.h>
static char volna_body_key;
struct ggml_metal_buffer_id volna_body_weights(struct ggml_metal_buffer_id a, struct ggml_metal_buffer_id b);
struct ggml_metal_buffer_id volna_body_weights(struct ggml_metal_buffer_id a, struct ggml_metal_buffer_id b) {
    id<MTLBuffer> w = (id)a.metal, up = (id)b.metal;
    const size_t bytes = 7680*64*18;
    if (!w || w.storageMode != MTLStorageModeShared || !w.contents ||
        w.length < bytes || a.offs > w.length-bytes ||
        (up && (up.device != w.device || up.storageMode != MTLStorageModeShared || !up.contents ||
                up.length < bytes || b.offs > up.length-bytes))) {
        return (struct ggml_metal_buffer_id){0};
    }
    @autoreleasepool {
        @synchronized (w) {
            NSMutableDictionary * cache = objc_getAssociatedObject(w, &volna_body_key);
            if (!cache) {
                cache = [NSMutableDictionary dictionary];
                objc_setAssociatedObject(w, &volna_body_key, cache, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            NSArray * key = @[@(a.offs), [NSValue valueWithPointer:(const void *)up], @(b.offs)];
            NSArray * entry = cache[key];
            if (!entry) {
                id<MTLBuffer> p = [w.device newBufferWithLength:bytes*(up ? 2 : 1)
                                                       options:MTLResourceStorageModeShared];
                if (!p) return (struct ggml_metal_buffer_id){0};
                volna_body_layout(p.contents, (const char *)w.contents+a.offs,
                                  up ? (const char *)up.contents+b.offs : NULL);
                entry = @[p];
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
                if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
                    MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
                    desc.initialCapacity = 1;
                    id<MTLResidencySet> set = [w.device newResidencySetWithDescriptor:desc error:NULL];
                    [desc release];
                    if (set) {
                        [set addAllocation:p];
                        [set commit];
                        [set requestResidency];
                        entry = @[p, set];
                        [set release];
                    }
                }
#endif
                cache[key] = entry;
                [p release];
            }
            return (struct ggml_metal_buffer_id){.metal = (void *)entry[0], .offs = 0};
        }
    }
}
