    // One 1024-thread group per row. The two largest radix keys in each
    // thread are usually enough. Keep the best discarded key as a bound.
    threadgroup uint best16[16*32];
    threadgroup uint omitted[32];
    const uint lane16 = tid & 31u;
    const uint group16 = tid >> 5u;
    uint first = 0u;
    uint second = 0u;
    uint third = 0u;
    for (uint col = tid; col < ncols; col += ntg_x) {
        const uint value = ggml_top_k_f2ui(src0_row[col]);
        const uint spill = min(value, first);
        first = max(value, first);
        third = max(third, min(spill, second));
        second = max(spill, second);
    }
    const uint dropped = simd_max(third);
    if (lane16 == 0) omitted[group16] = dropped;
    // Merge 32 two-element lists per SIMD group. Ties only affect which
    // equal key is consumed here. The original radix code chooses all IDs.
    for (uint rank16 = 0; rank16 < 16; ++rank16) {
        const uint key = simd_max(first);
        const simd_vote::vote_t match = simd_vote::vote_t(simd_ballot(first == key));
        if (lane16 == 0) best16[rank16*32 + group16] = key;
        if (lane16 == uint(ctz(match))) {
            first = second;
            second = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const uint bound = simd_max(omitted[tid]);
        uint head16 = 0;
        uint current = best16[tid];
        uint kth = 0;
        for (uint rank16 = 0; rank16 < 16; ++rank16) {
            kth = simd_max(current);
            const simd_vote::vote_t hit16 = simd_vote::vote_t(simd_ballot(current == kth));
            if (tid == uint(ctz(hit16)) && rank16 < 15) {
                ++head16;
                current = best16[head16*32 + tid];
            }
        }
        if (tid == 0) {
            *sh_bucket = kth;
            *sh_above = bound > kth ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // If any discarded key could raise the threshold, all threads take
    // the unchanged four-pass radix path. Equal keys need no fallback.
    const int first_shift = *sh_above != 0u ? 24 : -1;
    prefix = first_shift == 24 ? 0u : *sh_bucket;
    threadgroup_barrier(mem_flags::mem_threadgroup);
