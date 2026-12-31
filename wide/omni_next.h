#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace wide {

// Request-local evidence only. Hits count tokens beyond each target's own
// correction. The gap counters are a subset of the fallback lookup counters.
struct OmniStats {
    int probes = 0, hits = 0, gap_probes = 0, gap_hits = 0, retired = 0;

    bool try_gap() const {
        // Stop paying for short re-sync attempts in unstructured prose when
        // they return less than half a token per verification.
        return gap_probes < 3 || 2*gap_hits >= gap_probes;
    }
};

namespace omni_detail {
using Sequence = std::vector<int32_t>;

// MIX temporarily pauses at uncovered tokens. If most of a whole window is
// missing from a weak draft, stop maintaining its cache for this request.
template<class Covered>
inline bool retire(const Sequence & out, int checked, int hits, Covered covered) {
    if (!checked || 2*hits > checked || out.size() < 8) return false;
    int count = 0;
    for (auto i = out.end()-8; i != out.end(); ++i) {
        if (covered(*i) && ++count > 2) return false;
    }
    return true;
}

// Called only after failing to match a contiguous suffix. Repeated phrases
// and list entries can change a number or a word, then continue verbatim.
// Match A B x C / A B y C, or A B C D x / A B C D y. The second form
// needs more left context because it has no confirmed token after the gap.
// Both sides of the substitution must be in the same observed buffer.
template<class End>
inline Sequence bridge(const Sequence & prompt, const Sequence & out, int capacity, End is_end) {
    const int n = int(out.size());
    if (capacity < 2 || n < 4) return {};
    const int32_t * next = nullptr;
    int count = 0, best = 0;
    const auto search = [&](const Sequence & text) {
        const int size = int(text.size());
        for (int end = size - 1; end >= std::max(4, size - 8192); --end) {
            const bool resumed = text[end-1] == out.back();
            const int gap = resumed ? 2 : 1;
            if (text[end-gap] == out[n-gap] || text[end-gap-1] != out[n-gap-1]) continue;
            int left = 1;
            while (left < 16 && left + gap < std::min(n,end) &&
                   text[end-gap-left-1] == out[n-gap-left-1]) ++left;
            const int score = left + (resumed ? 3 : 0);
            if (left < (resumed ? 2 : 4) || score <= best || is_end(text[end])) continue;
            best = score;
            next = text.data() + end;
            count = std::min({3, capacity-1, size-end});
        }
    };
    search(out);
    search(prompt);
    if (!next) return {};
    return Sequence(next, std::find_if(next, next + count, is_end));
}

} // namespace omni_detail
} // namespace wide
