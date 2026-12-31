// Build with xcrun clang++ -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal check.mm -o check
// Run ./check kernels.metal [wide.metal [tree_conv.metal]]. Inputs are deterministic fixtures.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

struct Args { uint32_t k, m, n; };
static_assert(sizeof(Args) == 12);
constexpr size_t blockBytes = 18;

static uint32_t randomWord(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fillInputs(Args a, uint8_t *weights, float *x) {
    uint32_t seed = 0x3c6ef372u ^ a.k ^ (a.m << 8) ^ (a.n << 24);
    for (size_t b = 0; b < size_t(a.m) * (a.k / 32); ++b) {
        auto *block = weights + b * blockBytes;
        // Normal binary16 scales of both signs, plus a few zero blocks.
        const uint32_t bits = randomWord(seed);
        const uint16_t scale = b % 53 == 17 ? 0 :
            uint16_t(((b & 1) << 15) | ((9 + (bits % 5)) << 10) | ((bits >> 8) & 1023));
        block[0] = uint8_t(scale);
        block[1] = uint8_t(scale >> 8);
        for (size_t i = 0; i < 16; ++i) block[2 + i] = uint8_t(randomWord(seed));
    }
    for (size_t i = 0; i < size_t(a.n) * a.k; ++i)
        x[i] = (int(randomWord(seed) & 65535) - 32768) / 32768.0f;
}

static double roundHalf(double value) {
#if defined(__APPLE__) && defined(__arm64__)
    const __fp16 rounded = static_cast<__fp16>(value);
#else
    const _Float16 rounded = static_cast<_Float16>(value);
#endif
    return static_cast<double>(rounded);
}

static bool verify(Args a, const uint8_t *weights, const float *x, const float *y,
                   size_t capacity, double &maxError) {
    const bool wide = a.n == 80;
    const bool sample = wide && a.k == 2048 && a.m == 2048;
    for (uint32_t col = 0; col < a.n; ++col) {
        for (uint32_t row = 0; row < a.m; ++row) {
            const double actual = y[size_t(col) * a.m + row];
            if (!std::isfinite(actual)) {
                std::fprintf(stderr, "Non-finite or missing output k=%u m=%u n=%u out[%u][%u]\n",
                             a.k, a.m, a.n, col, row);
                return false;
            }
            // Only the largest benchmark samples the oracle. Check both edges
            // of every tile and rotate the interior sample across all columns.
            if (sample && row % 64 != 0 && row % 64 != 63 && row % 16 != col % 16) continue;
            double expected = 0, energy = 0;
            for (uint32_t b = 0; b < a.k / 32; ++b) {
                const auto *block = weights + (size_t(row) * (a.k / 32) + b) * blockBytes;
                const uint16_t h = block[0] | (uint16_t(block[1]) << 8);
                const int exp = (h >> 10) & 31;
                const double d = (h & 0x8000 ? -1.0 : 1.0) *
                    std::ldexp((h & 1023) + (exp ? 1024 : 0), (exp ? exp : 1) - 25);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint8_t q = block[2 + i % 16];
                    const int value = (i < 16 ? q & 15 : q >> 4) - 8;
                    const double activation = x[size_t(col) * a.k + 32 * b + i];
                    // Wide stages both matrix operands in half after dequantization.
                    // Accumulate the exact products in double for an independent oracle.
                    const double term = wide ? roundHalf(d * value) * roundHalf(activation)
                                             : d * value * activation;
                    expected += term;
                    energy += term * term;
                }
            }
            const double error = std::abs(actual - expected);
            // Wide chains more FP32 matrix accumulations than the SIMD reductions.
            const double tolerance = 2e-5 + (wide ? 2e-5 : 5e-6) * std::sqrt(energy);
            if (error > tolerance) {
                std::fprintf(stderr, "Mismatch k=%u m=%u n=%u out[%u][%u]: "
                    "GPU %.10g, CPU %.10g, tolerance %.3g\n",
                    a.k, a.m, a.n, col, row, actual, expected, tolerance);
                return false;
            }
            maxError = std::max(maxError, error);
        }
    }
    for (size_t i = size_t(a.m) * a.n; i < capacity; ++i) {
        if (y[i] != -123456.0f) {
            std::fprintf(stderr, "Tail overwrite k=%u m=%u n=%u index=%zu\n", a.k, a.m, a.n, i);
            return false;
        }
    }
    return true;
}

static bool fail(const char *stage, NSError *error = nil) {
    std::fprintf(stderr, "%s%s%s\n", stage, error ? ": " : "",
                 error ? error.localizedDescription.UTF8String : "");
    return false;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                             NSString *name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        std::fprintf(stderr, "Missing Metal function %s\n", name.UTF8String);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&error];
    if (!state) {
        fail("Pipeline creation failed", error);
        return nil;
    }
    if (state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 128) {
        fail("Expected SIMD width 32 and support for 128 threads per group");
        return nil;
    }
    return state;
}

enum class Projection { regular, eight, wide80 };

static bool runCase(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    id<MTLComputePipelineState> state, Args a, bool benchmark, double &maxError,
                    Projection kind = Projection::regular) {
    const bool wide = kind == Projection::wide80;
    const bool eight = kind == Projection::eight;
    if (eight && (a.n != 8 || !a.m || !a.k || a.k % 32))
        return fail("Invalid eight-position geometry");
    if (wide && (a.n != 80 || !a.m || a.m % 64 || !a.k || a.k % 32))
        return fail("Invalid Wide80 geometry");
    const auto shared = MTLResourceStorageModeShared;
    const size_t count = size_t(a.m) * a.n;
    const size_t guard = (wide || eight) ? size_t(a.m) * 64 : 0;
    const size_t capacity = guard ? count + guard : size_t(a.m + 4) * (a.n + 4);
    id<MTLBuffer> weights = [device newBufferWithLength:size_t(a.m) * (a.k / 32) * blockBytes options:shared];
    id<MTLBuffer> input = [device newBufferWithLength:size_t(a.n) * a.k * sizeof(float) options:shared];
    id<MTLBuffer> output = [device newBufferWithLength:(guard + capacity) * sizeof(float) options:shared];
    if (!weights || !input || !output) return fail("Metal allocation failed");
    auto *w = static_cast<uint8_t *>(weights.contents);
    auto *x = static_cast<float *>(input.contents);
    auto *base = static_cast<float *>(output.contents);
    auto *y = base + guard;
    fillInputs(a, w, x);
    std::fill(base, y, -123456.0f);
    std::fill_n(y, count, std::numeric_limits<float>::quiet_NaN());
    std::fill(y + count, y + capacity, -123456.0f);

    const MTLSize grid = wide ? MTLSizeMake(a.m / 64, 2, 1)
                              : MTLSizeMake((a.m + 3) / 4, eight ? 1 : (a.n + 3) / 4, 1);
    const MTLSize group = MTLSizeMake(32, 4, 1);
    constexpr int samples = 5, repeats = 64;
    double times[samples] = {};
    for (int sample = -1; sample < (benchmark ? samples : 0); ++sample) {
        id<MTLCommandBuffer> buffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (!encoder) return fail("Metal encoder creation failed");
        [encoder setComputePipelineState:state];
        [encoder setBytes:&a length:sizeof(a) atIndex:0];
        [encoder setBuffer:weights offset:0 atIndex:1];
        [encoder setBuffer:input offset:0 atIndex:2];
        [encoder setBuffer:output offset:guard * sizeof(float) atIndex:3];
        for (int repeat = 0; repeat < (sample < 0 ? 1 : repeats); ++repeat)
            [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        [buffer commit];
        [buffer waitUntilCompleted];
        if (buffer.status != MTLCommandBufferStatusCompleted) return fail("Metal command failed", buffer.error);
        if (!std::all_of(base, y, [](float v) { return v == -123456.0f; }))
            return fail("Write before start of output");
        if (sample < 0) {
            if (!verify(a, w, x, y, capacity, maxError)) return false;
        } else {
            const double ms = (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0;
            if (!(ms > 0) || !std::isfinite(ms)) return fail("GPU timestamps unavailable");
            times[sample] = ms / repeats;
        }
    }
    if (benchmark) {
        if (!verify(a, w, x, y, capacity, maxError)) return false;
        std::sort(times, times + samples);
        std::printf("Q4_0%s  m=%u k=%u n=%2u  %.5f ms/dispatch  (GPU, warm, median of %d x %d)\n",
                    eight ? " eight" : "", a.m, a.k, a.n, times[samples / 2], samples, repeats);
    }
    return true;
}

struct TreeCase {
    uint32_t e;
    int32_t parent[15];
    int width = 8;
};

constexpr TreeCase trees[] = {
    {2048, {-1, 0, 1, 2, 3, 4, 5, 6}}, // chain
    {2048, {-1, 0, 0, 0, 0, 0, 0, 0}}, // siblings
    {2048, {-1, 0, 0, 1, 1, 2, 2, 5}},
    {2048, {-1, 0, 1, 0, 2, 3, 4, 5}},
    { 129, {-1, 0, 0, 1, 3, 4, 2, 4}}, // partial last threadgroup
    {2048, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13}, 15},
    {2048, {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 15},
    {2048, {-1, 0, 0, 1, 1, 2, 2, 5, 7, 6, 7, 4, 8, 9,12}, 15},
    {2048, {-1, 0, 1, 0, 2, 3, 4, 5, 6, 8, 9, 7,10,12,13}, 15},
    { 129, {-1, 0, 0, 1, 3, 4, 2, 4, 2, 7, 1, 8, 3,12,10}, 15},
};
constexpr size_t treeGuard = 1024;

static void fillTree(const TreeCase &a, int taps, float *bcx, float *old, float *w, int32_t *ids) {
    const int d = taps-1;
    uint32_t seed = 0xd9e33a1fu ^ a.e;
    // These small multiples of 1/8 keep every product and sum exactly
    // representable in FP32, even if Metal contracts multiply-adds.
    auto fill = [&](float *data, size_t count) {
        for (size_t i = 0; i < count; ++i) data[i] = (int(randomWord(seed) >> 27) - 16) / 8.0f;
    };
    fill(bcx, 3*a.width*a.e);
    fill(old, d*a.e);
    fill(w, taps*a.e);
    for (int i = 0; i < a.width; ++i) {
        int p = i;
        for (int j = d; j >= 0; --j) {
            ids[taps*i + j] = d + p;
            p = p < 0 ? p - 1 : a.parent[p];
        }
    }
}

static bool verifyTree(const TreeCase &a, int taps, const float *bcx, const float *old,
                       const float *w, const float *base) {
    const int d = taps-1;
    const uint32_t e = a.e;
    const float *out = base + treeGuard;
    for (size_t j = 0; j < treeGuard; ++j) {
        if (base[j] != -123456.0f || out[taps*a.width*e+j] != -123456.0f) {
            std::fprintf(stderr, "tree output guard overwritten e=%u index=%zu\n", e, j);
            return false;
        }
    }
    // Replay the direct parent state one step at a time, independent of
    // the flattened indices passed to the GPU.
    for (uint32_t h = 0; h < e; ++h) {
        float history[15][6];
        for (int i = 0; i < a.width; ++i) {
            const float *prev = i == 0 ? old + d*h : history[a.parent[i]];
            const float *row = bcx + 3*i*e + h;
            const float bx = row[0] * row[2*e];
            double sum = 0;
            for (int j = 0; j < d; ++j) sum += double(prev[j]) * w[taps*h+j];
            sum += double(bx) * w[taps*h+d];
            const double expected = sum * row[e];
            const float actual = out[i*e+h];
            if (!std::isfinite(actual) || actual != expected) {
                std::fprintf(stderr, "tree output e=%u node=%d h=%u: GPU %.10g, CPU %.10g\n",
                             e, i, h, actual, expected);
                return false;
            }
            const float *slot = out + a.width*e + ((a.width-1-i)*e+h)*d;
            for (int j = 0; j < d; ++j) {
                history[i][j] = j+1 < d ? prev[j+1] : bx;
                if (!std::isfinite(slot[j]) || slot[j] != history[i][j]) {
                    std::fprintf(stderr, "tree history e=%u slot=%d h=%u j=%d: GPU %.10g, CPU %.10g\n",
                                 e, a.width-1-i, h, j, slot[j], history[i][j]);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool runTree(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    id<MTLComputePipelineState> state, const TreeCase &a, int taps) {
    const auto shared = MTLResourceStorageModeShared;
    const int d = taps-1;
    const uint32_t e = a.e;
    const size_t count = taps*a.width*e;
    id<MTLBuffer> bcx = [device newBufferWithLength:3*a.width*e*sizeof(float) options:shared];
    id<MTLBuffer> old = [device newBufferWithLength:d*e*sizeof(float) options:shared];
    id<MTLBuffer> w = [device newBufferWithLength:taps*e*sizeof(float) options:shared];
    id<MTLBuffer> ids = [device newBufferWithLength:taps*a.width*sizeof(int32_t) options:shared];
    id<MTLBuffer> output = [device newBufferWithLength:(count + 2*treeGuard)*sizeof(float) options:shared];
    if (!bcx || !old || !w || !ids || !output) return fail("tree allocation failed");
    auto *x = static_cast<float *>(bcx.contents);
    auto *history = static_cast<float *>(old.contents);
    auto *weights = static_cast<float *>(w.contents);
    auto *base = static_cast<float *>(output.contents);
    fillTree(a, taps, x, history, weights, static_cast<int32_t *>(ids.contents));
    std::fill_n(base, count + 2*treeGuard, -123456.0f);
    std::fill_n(base + treeGuard, count, std::numeric_limits<float>::quiet_NaN());

    id<MTLCommandBuffer> buffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    if (!encoder) return fail("tree encoder creation failed");
    [encoder setComputePipelineState:state];
    const uint32_t shape[] = {e, uint32_t(a.width)};
    [encoder setBytes:shape length:sizeof(shape) atIndex:0];
    [encoder setBuffer:bcx offset:0 atIndex:1];
    [encoder setBuffer:old offset:0 atIndex:2];
    [encoder setBuffer:w offset:0 atIndex:3];
    [encoder setBuffer:ids offset:0 atIndex:4];
    [encoder setBuffer:output offset:treeGuard*sizeof(float) atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake((e+127)/128, a.width, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder endEncoding];
    [buffer commit];
    [buffer waitUntilCompleted];
    if (buffer.status != MTLCommandBufferStatusCompleted) return fail("tree command failed", buffer.error);
    return verifyTree(a, taps, x, history, weights, base);
}

static bool run(const char *path, const char *widePath, const char *treePath) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return fail("No Metal device");
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) return fail("Cannot create Metal command queue");
    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
                                                encoding:NSUTF8StringEncoding error:&error];
    if (!source) return fail("Cannot read Metal source", error);
    if (widePath) {
        NSString *extra = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:widePath]
                                                   encoding:NSUTF8StringEncoding error:&error];
        if (!extra) return fail("Cannot read Wide80 source", error);
        source = [[source stringByAppendingString:@"\n"] stringByAppendingString:extra];
    }
    if (treePath) {
        NSString *extra = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:treePath]
                                                   encoding:NSUTF8StringEncoding error:&error];
        if (!extra) return fail("Cannot read tree convolution source", error);
        source = [[source stringByAppendingString:@"\n"] stringByAppendingString:extra];
    }
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) return fail("Metal compilation failed", error);
    auto single = pipeline(device, library, @"kernel_mul_mv_volna_q4_single");
    auto tile = pipeline(device, library, @"kernel_mul_mv_volna_q4_tile");
    if (!single || !tile) return false;
    id<MTLComputePipelineState> eight = nil, wide = nil, tree = nil, tree3 = nil;
    if (widePath) {
        eight = pipeline(device, library, @"kernel_mul_mv_volna_q4_eight");
        wide = pipeline(device, library, @"kernel_mul_mm_volna_q4_wide80");
        if (!eight || !wide) return false;
    }
    if (treePath) {
        tree = pipeline(device, library, @"kernel_volna_tree_conv");
        tree3 = pipeline(device, library, @"kernel_volna_tree_conv3");
        if (!tree || !tree3) return false;
    }

    std::printf("Metal device: %s\n", device.name.UTF8String);
    constexpr uint32_t sizes[] = {1, 2, 3, 4, 5, 8, 15, 16};
    constexpr uint32_t inner[] = {32, 64, 96, 224, 512, 992, 1024, 1056, 2048, 6144, 7680, 8192};
    double maxError = 0;
    unsigned cases = 0;
    for (auto k : inner) for (auto m : sizes) for (auto n : sizes) {
        @autoreleasepool {
            if (!runCase(device, queue, n == 1 ? single : tile, {k, m, n}, false, maxError)) return false;
            ++cases;
        }
    }
    constexpr uint32_t batches[] = {1, 2, 4, 8, 16};
    for (auto n : batches) {
        @autoreleasepool {
            if (!runCase(device, queue, n == 1 ? single : tile, {2048, 2048, n}, true, maxError)) return false;
            ++cases;
        }
    }
    std::printf("OK: %u shapes, max absolute error %.6g\n", cases, maxError);
    if (eight) {
        double eightError = 0;
        for (auto k : inner) for (auto m : sizes) {
            @autoreleasepool {
                if (!runCase(device, queue, eight, {k, m, 8}, false, eightError, Projection::eight))
                    return false;
            }
        }
        if (!runCase(device, queue, eight, {2048, 2048, 8}, true, eightError, Projection::eight))
            return false;
        std::printf("OK: eight max absolute error %.6g\n", eightError);
    }
    if (wide) {
        constexpr Args shapes[] = {
            {32, 64, 80}, {64, 128, 80}, {96, 192, 80}, {224, 64, 80},
            {2048, 512, 80}, {6144, 64, 80}, {7680, 64, 80}
        };
        double wideError = 0;
        for (auto a : shapes) {
            @autoreleasepool {
                if (!runCase(device, queue, wide, a, false, wideError, Projection::wide80)) return false;
            }
        }
        if (!runCase(device, queue, wide, {2048, 2048, 80}, true, wideError, Projection::wide80))
            return false;
        std::printf("OK: Wide80 max checked error %.6g (sampled only for 2048 x 2048)\n", wideError);
    }
    if (tree) {
        for (const auto &a : trees) {
            @autoreleasepool {
                if (!runTree(device, queue, tree, a, 7)) return false;
                if (!runTree(device, queue, tree3, a, 3)) return false;
            }
        }
        std::printf("OK: tree8/tree15 %zu cases per kernel (3 and 7 taps), all outputs and rollback planes\n", sizeof(trees)/sizeof(trees[0]));
    }
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2 || argc > 4) {
            std::fprintf(stderr, "Usage: %s kernels.metal [wide.metal [tree_conv.metal]]\n", argv[0]);
            return 1;
        }
        return run(argv[1], argc >= 3 ? argv[2] : nullptr, argc == 4 ? argv[3] : nullptr) ? 0 : 1;
    }
}
