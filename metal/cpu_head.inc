// Appended to b13368 arch/x86/quants.c. One row of the shared LM head
// against four Q8_K activations. Keep the eight integer lanes of ggml's
// ggml_vec_dot_q6_K_q8_K, its per-block FMA and its final hsum_float_8.
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
static inline __m512i volna_head_scales(__m128i scales, int group) {
    const __m128i lo = _mm_shuffle_epi8(scales, get_scale_shuffle(group));
    const __m128i hi = _mm_shuffle_epi8(scales, get_scale_shuffle(group + 1));
    return _mm512_cvtepi8_epi16(_mm256_set_m128i(hi, lo));
}
#endif

static inline void volna_head_dot4(const block_q6_K * x, const block_q8_K * const y[4], float out[4]) {
    __m256 acc[4] = {0};
    for (int b = 0; b < 2048/QK_K; ++b) {
        const __m128i scales = _mm_loadu_si128((const __m128i *) x[b].scales);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales);
        const float dx = GGML_CPU_FP16_TO_FP32(x[b].d);
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
        // Two groups of 32 bytes. Each half computes precisely the same
        // lane contributions as a separate AVX2 operation. Only integer
        // sums are combined before the original floating-point reduction.
        __m512i sums[4] = {0};
        for (int h = 0; h < 2; ++h) {
            const __m512i lo = _mm512_loadu_si512(x[b].ql + 64*h);
            const __m256i high = _mm256_loadu_si256((const __m256i *) (x[b].qh + 32*h));
            // Bits 0..1 and 4..5 belong to the first group and bits 2..3
            // and 6..7 to the second. The byte masks discard shifted bits.
            const __m512i hi = _mm512_srlv_epi32(_mm512_broadcast_i64x4(high),
                                                  _mm512_maskz_set1_epi32(0xff00, 2));
            const __m512i low4 = _mm512_set1_epi8(15);
            const __m512i high2 = _mm512_set1_epi8(48);
            const __m512i a = _mm512_or_si512(_mm512_and_si512(lo, low4),
                                              _mm512_and_si512(_mm512_slli_epi16(hi, 4), high2));
            const __m512i c = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo, 4), low4),
                                              _mm512_and_si512(hi, high2));
            const __m512i sa = volna_head_scales(scales, 4*h);
            const __m512i sc = volna_head_scales(scales, 4*h + 2);
            for (int r = 0; r < 4; ++r) {
                const int8_t * q = y[r][b].qs + 128*h;
                const __m512i pa = _mm512_maddubs_epi16(a, _mm512_loadu_si512(q));
                const __m512i pc = _mm512_maddubs_epi16(c, _mm512_loadu_si512(q + 64));
                sums[r] = _mm512_dpwssd_epi32(sums[r], sa, pa);
                sums[r] = _mm512_dpwssd_epi32(sums[r], sc, pc);
            }
        }
#else
        __m256i sums[4] = {0};
        for (int h = 0; h < 2; ++h) {
            const __m256i hi = _mm256_loadu_si256((const __m256i *) (x[b].qh + 32*h));
            const __m256i low4 = _mm256_set1_epi8(15);
            const __m256i high2 = _mm256_set1_epi8(48);
            for (int p = 0; p < 2; ++p) {
                const __m256i lo = _mm256_loadu_si256((const __m256i *) (x[b].ql + 64*h + 32*p));
                const __m256i bits = p ? _mm256_srli_epi16(hi, 2) : hi;
                const __m256i a = _mm256_or_si256(_mm256_and_si256(lo, low4),
                                                  _mm256_and_si256(_mm256_slli_epi16(bits, 4), high2));
                const __m256i c = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), low4),
                                                  _mm256_and_si256(bits, high2));
                const int g = h*4 + p;
                const __m256i sa = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(g)));
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(g + 2)));
                for (int r = 0; r < 4; ++r) {
                    const int8_t * q = y[r][b].qs + 128*h + 32*p;
                    const __m256i pa = _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i *) q));
                    const __m256i pc = _mm256_maddubs_epi16(c, _mm256_loadu_si256((const __m256i *) (q + 64)));
                    sums[r] = _mm256_add_epi32(sums[r], _mm256_madd_epi16(sa, pa));
                    sums[r] = _mm256_add_epi32(sums[r], _mm256_madd_epi16(sc, pc));
                }
            }
        }
#endif
        for (int r = 0; r < 4; ++r) {
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
            const __m256i sum = _mm256_add_epi32(_mm512_castsi512_si256(sums[r]),
                                                 _mm512_extracti64x4_epi64(sums[r], 1));
#else
            const __m256i sum = sums[r];
#endif
            const __m256i bsums = _mm256_loadu_si256((const __m256i *) y[r][b].bsums);
            const __m256i offset = _mm256_slli_epi32(_mm256_madd_epi16(bsums, scales16), 5);
            const __m256i centered = _mm256_sub_epi32(sum, offset);
            const float d = y[r][b].d * dx;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(centered), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void volna_cpu_head4(const char * weights, size_t weight_step, const char * inputs,
                      size_t input_step, char * output, size_t output_step,
                      int64_t begin, int64_t end, bool check) {
    const block_q8_K * y[4];
    for (int r = 0; r < 4; ++r) y[r] = (const block_q8_K *) (inputs + r*input_step);
    for (int64_t i = begin; i < end; ++i) {
        const block_q6_K * x = (const block_q6_K *) (weights + i*weight_step);
        float values[4];
        volna_head_dot4(x, y, values);
        for (int r = 0; r < 4; ++r) {
            if (check) {
                float reference;
                ggml_vec_dot_q6_K_q8_K(2048, &reference, 0, x, 0, y[r], 0, 1);
                if (memcmp(&values[r], &reference, sizeof(float))) {
                    GGML_ABORT("VOLNA_CPU_HEAD4 mismatch row=%lld lane=%d got=%a expected=%a",
                               (long long) i, r, (double) values[r], (double) reference);
                }
            }
            ((float *) (output + r*output_step))[i] = values[r];
        }
    }
}
