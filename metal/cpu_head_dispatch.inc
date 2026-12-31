    // Use the ordinary ggml quantizer, chunk boundaries and eventual output
    // scale. Each specialized chunk writes only its assigned vocabulary rows.
    if (!params->use_ref && type == GGML_TYPE_Q6_K && vec_dot_type == GGML_TYPE_Q8_K &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ne00 == 2048 && ne01 == 128000 && (ne11 == 4 || ne11 == 8) &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ir1_start == 0 && ir1_end == ne11 && num_rows_per_vec_dot == 1 &&
        nb0 == sizeof(float) && ggml_is_contiguous(src0)) {
        // One policy per worker process. All CPU threads see the same env.
        static atomic_int policy = -1;
        int mode = atomic_load_explicit(&policy, memory_order_relaxed);
        if (mode < 0) {
            const char * value = getenv("VOLNA_CPU_HEAD4");
            mode = value && strcmp(value, "check") == 0 ? 2 :
                   value && strcmp(value, "1") == 0 ? 1 : 0;
            atomic_store_explicit(&policy, mode, memory_order_relaxed);
        }
        if (mode) {
            for (int64_t first = 0; first < ne11; first += 4) {
                volna_cpu_head4((const char *) src0->data, nb01,
                        (const char *) wdata + first*src1_col_stride, src1_col_stride,
                        (char *) dst->data + first*nb1, nb1, ir0_start, ir0_end, mode == 2);
            }
            if (ir0_start == 0) {
                static atomic_flag logged = ATOMIC_FLAG_INIT;
                if (!atomic_flag_test_and_set(&logged)) {
                    fprintf(stderr, "VOLNA_CPU_HEAD4 active mode=%s isa=%s\n",
                            mode == 2 ? "check" : "1",
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
                            "avx512-vnni");
#else
                            "avx2");
#endif
                }
            }
            return;
        }
    }
