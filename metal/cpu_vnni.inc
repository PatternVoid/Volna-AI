// Q4_0 tiles use ggml's existing AMX packing. For 2..8 rows, share one
// weight load and nibble expansion across M independent VNNI dot products.
// Do not change how the input is quantized or how block scales are applied.
struct volna_vnni_input {
    int32_t qs[8];
    int32_t compensation;
    float scale;
};

template<int M>
static void volna_vnni_rows(int begin, int end, int KB, const block_q8_0 * RESTRICT A,
                            const char * RESTRICT B, float * RESTRICT C, int ldc, bool check) {
    static_assert(TILE_N == 16 && TILE_K == 32 && QK4_0 == 32 && QK8_0 == 32);
    constexpr int tile_size = TILE_N * sizeof(block_q4_0);
    constexpr int scale_offset = TILE_N * TILE_K / 2;
    // Each thread prepares its own input once for all assigned tiles.
    // Interleave activation rows in the same order as the inner dot loop.
    static thread_local std::vector<volna_vnni_input> input;
    if (input.size() < size_t(KB)*M) input.resize(size_t(KB)*M);
    for (int i = 0; i < KB; ++i) {
        for (int r = 0; r < M; ++r) {
            const block_q8_0 & src = A[r*KB + i];
            auto & a = input[i*M + r];
            std::memcpy(a.qs, src.qs, sizeof(a.qs));
            a.scale = GGML_CPU_FP16_TO_FP32(src.d);
            // All 16 lanes of the original VNNI correction are equal.
            __m512i vcomp = _mm512_setzero_si512();
            for (int k = 0; k < 8; ++k) {
                vcomp = _mm512_dpbusd_epi32(vcomp, _mm512_set1_epi8(8), _mm512_set1_epi32(a.qs[k]));
            }
            a.compensation = _mm_cvtsi128_si32(_mm512_castsi512_si128(vcomp));
        }
    }

    const __m512i mask = _mm512_set1_epi8(15);
    for (int tile = begin; tile < end; ++tile) {
        const char * weights = B + size_t(tile)*KB*tile_size;
        float * output = C + tile*TILE_N;
        __m512 acc[M] = {};
        for (int i = 0; i < KB; ++i) {
            const char * block = weights + i*tile_size;
            const auto * rows = input.data() + i*M;
            __m512i sums[M] = {};
            Unroll<4>{}([&](auto pair) {
                const __m512i packed = _mm512_loadu_si512(block + pair*64);
                const __m512i lo = _mm512_and_si512(packed, mask);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask);
                Unroll<M>{}([&](auto r) {
                    sums[r] = _mm512_dpbusd_epi32(sums[r], lo, _mm512_set1_epi32(rows[r].qs[2*pair]));
                    sums[r] = _mm512_dpbusd_epi32(sums[r], hi, _mm512_set1_epi32(rows[r].qs[2*pair+1]));
                });
            });
            const __m512 d = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(block + scale_offset)));
            Unroll<M>{}([&](auto r) {
                const __m512i dot = _mm512_sub_epi32(sums[r], _mm512_set1_epi32(rows[r].compensation));
                const __m512 scale = _mm512_mul_ps(d, _mm512_set1_ps(rows[r].scale));
                acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, acc[r]);
            });
        }
        for (int r = 0; r < M; ++r) {
            float * dst = output + r*ldc;
            _mm512_storeu_ps(dst, acc[r]);
            if (check) {
                alignas(64) float ref[TILE_N];
                tinygemm_kernel_vnni<block_q8_0, block_q4_0, float, 1, TILE_N, QK4_0>::apply(
                        KB, A + r*KB, weights, ref, TILE_N);
                if (std::memcmp(ref, dst, sizeof(ref))) {
                    GGML_ABORT("VOLNA_CPU_VNNI mismatch m=%d row=%d first_col=%d k=%d",
                               M, r, tile*TILE_N, KB*QK4_0);
                }
            }
        }
    }
}

static bool volna_vnni_dispatch(const ggml_compute_params * params, int M, int N, int K,
                                const void * a, const void * b, void * c, int ldc) {
    static const int mode = [] {
        const char * v = std::getenv("VOLNA_CPU_VNNI");
        if (v && std::strcmp(v, "check") == 0) return 2;
        if (v && std::strcmp(v, "1") == 0) return 1;
        return 0;
    }();
    if (!mode) return false;
    parallel_for_ggml(params, N / TILE_N, [&](int begin, int end) {
        if (begin >= end) return;
        auto run = [&](auto count) {
            volna_vnni_rows<decltype(count)::value>(begin, end, K / QK4_0,
                    static_cast<const block_q8_0 *>(a), static_cast<const char *>(b),
                    static_cast<float *>(c), ldc, mode == 2);
        };
        switch (M) {
            case 2: run(std::integral_constant<int, 2>{}); break;
            case 3: run(std::integral_constant<int, 3>{}); break;
            case 4: run(std::integral_constant<int, 4>{}); break;
            case 5: run(std::integral_constant<int, 5>{}); break;
            case 6: run(std::integral_constant<int, 6>{}); break;
            case 7: run(std::integral_constant<int, 7>{}); break;
            case 8: run(std::integral_constant<int, 8>{}); break;
            default: GGML_ABORT("Unexpected VOLNA_CPU_VNNI width");
        }
        if (begin == 0) {
            static const int logged = std::fprintf(stderr,
                    "VOLNA_CPU_VNNI active mode=%s m=%d\n", mode == 2 ? "check" : "1", M);
            (void) logged;
        }
    });
    return true;
}
