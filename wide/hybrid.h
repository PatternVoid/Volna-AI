#pragma once

#include "tree.h"
#include <cstdio>

namespace wide {
namespace hybrid_detail {

inline int mode() {
    static const int value = [] {
        const char * opt = std::getenv("VOLNA_HYBRID");
        return opt && opt[0] >= '1' && opt[0] <= '3' && !opt[1] ? opt[0] - '0' : 0;
    }();
    return value;
}

inline void report() {
    static const int logged = std::fprintf(stderr, "VOLNA_HYBRID active\n");
    (void) logged;
}

} // namespace hybrid_detail

// Add only missing edges from a past continuation. The selector ranks nodes
// best-first, so dropping a suffix never removes a retained node's parent.
// Return the number of changed slots, not a count of accepted predictions.
template<class End>
inline int hybrid(Tree & tree, const std::vector<int32_t> & prompt,
                  const std::vector<int32_t> & out, End is_end) {
    const int mode = hybrid_detail::mode();
    if (!mode || tree.tokens.size() != 8 || tree.depth.size() != 8 || tree.parent.size() != 8 ||
        out.size() < (mode == 1 ? 3u : 2u) || tree.tokens[0] != out.back() ||
        tree.parent[0] != -1 || tree.depth[0] != 0) return 0;
    for (int i = 1; i < 8; ++i) {
        const int p = tree.parent[i];
        if (p < 0 || p >= i || tree.depth[i] != tree.depth[p] + 1) return 0;
    }

    // Search the two buffers independently. A prompt delimiter cannot lead
    // into a generated continuation, and an overlapping match stops at the
    // current anchor. Prefer longer suffixes, then more recent occurrences.
    const int limit = int(std::min<size_t>(out.size(), 16));
    const int minimum = mode == 1 ? 3 : 2;
    const int32_t * next = nullptr;
    int length = minimum - 1, available = 0;
    auto search = [&](const std::vector<int32_t> & text) {
        const int n = int(text.size());
        for (int end = n - 1; end >= std::max(minimum, n - 8192) && length < limit; --end) {
            if (text[end-1] != out.back()) continue;
            int match = 1;
            while (match < limit && match < end && text[end-match-1] == out[out.size()-match-1])
                ++match;
            if (match <= length || text[end] < 0 || is_end(text[end])) continue;
            length = match;
            next = text.data() + end;
            available = std::min(7, n - end);
        }
    };
    search(out);
    search(prompt);
    if (!next) return 0;

    // Reuse an existing path even when it follows a non-primary sibling.
    // Never displace that path just to append another proposal.
    int node = 0, shared = 0;
    for (; shared < available; ++shared) {
        const int token = next[shared];
        if (token < 0 || is_end(token)) return 0;
        int child = node + 1;
        while (child < 8 && (tree.parent[child] != node || tree.tokens[child] != token)) ++child;
        if (child == 8) break;
        node = child;
    }
    if (shared == available || node == 7 || (mode == 3 && shared == 0)) return 0;
    const int count = (node < 6 && length >= 3 && shared + 1 < available &&
                       next[shared+1] >= 0 && !is_end(next[shared+1])) ? 2 : 1;
    for (int j = 0; j < count; ++j) {
        const int i = 8 - count + j;
        tree.tokens[i] = next[shared+j];
        tree.parent[i] = node;
        tree.depth[i] = tree.depth[node] + 1;
        node = i;
    }
    hybrid_detail::report();
    return count;
}

} // namespace wide
