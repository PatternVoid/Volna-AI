// Keep the derived buffer alive for the lifetime of the immutable source.
// Stream replay also retains each bound MTLBuffer.
static char volna_flow8_key;
struct ggml_metal_buffer_id volna_flow8_weights(struct ggml_metal_buffer_id a);
struct ggml_metal_buffer_id volna_flow8_weights(struct ggml_metal_buffer_id a) {
    const size_t bytes = 128000 * 1680;
    id<MTLBuffer> w = (id)a.metal;
    if (!w || w.storageMode != MTLStorageModeShared || !w.contents ||
        w.length < bytes || a.offs > w.length - bytes || w.device.maxBufferLength < bytes)
        return (struct ggml_metal_buffer_id){0};
    @autoreleasepool {
        @synchronized (w) {
            NSMutableDictionary * cache = objc_getAssociatedObject(w, &volna_flow8_key);
            if (!cache) {
                cache = [NSMutableDictionary dictionary];
                objc_setAssociatedObject(w, &volna_flow8_key, cache, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            NSNumber * key = @(a.offs);
            NSArray * entry = cache[key];
            if (!entry) {
                id<MTLBuffer> p = [w.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (!p || !p.contents) {
                    [p release];
                    return (struct ggml_metal_buffer_id){0};
                }
                unsigned char * dst = p.contents;
                const unsigned char * src = (const unsigned char *)w.contents + a.offs;
                for (size_t i = 0; i < bytes; i += 26880)
                    volna_flow8_layout(dst + i, src + i);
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
