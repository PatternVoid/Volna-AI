#pragma once

#include "branch_policy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace wide {

struct Tree {
    std::vector<int32_t> tokens, parent, depth;
};

constexpr int dspark_k = 16;
namespace shape_detail {

// A tree may query the current request only during a synchronous proposal.
// This binding never extends the lifetime of a prompt or crosses threads.
class Arbor {
    using Sequence = std::vector<int32_t>;
    const Sequence & prompt;
    const Sequence & out;
    inline static thread_local const Arbor * current = nullptr;
    const Arbor * previous;
    static bool enabled() {
        static const bool on = [] {
            const auto * flag = std::getenv("VOLNA_ARBOR");
            return flag && !std::strcmp(flag, "1");
        }();
        return on;
    }
public:
    Arbor(const Sequence & input, const Sequence & output, bool active = enabled())
        : prompt(input), out(output), previous(current) { current = active ? this : nullptr; }
    Arbor(const Arbor &) = delete;
    ~Arbor() { current = previous; }

    static const Arbor * begin(int budget, int anchor, bool dspark) {
        if (!current || dspark || (budget != 8 && budget != 15) ||
            current->out.empty() || current->out.back() != anchor) return nullptr;
        return current;
    }

    struct Hint { int token = -1; double weight = 0; };
    // The query suffix ends at this *particular* branch. Sources contain
    // only the prompt or committed tokens, never other speculative paths.
    Hint suggest(const Tree & tree, int parent, int vocab) const {
        constexpr int limit = 12;
        int suffix[limit], n = 0;
        for (int p = parent; p > 0 && n < limit; p = tree.parent[p])
            suffix[n++] = tree.tokens[p];
        for (int j = int(out.size())-1; j >= 0 && n < limit; --j)
            suffix[n++] = out[j];
        if (n < 2) return {};
        int longest = 1, token = -1, agreeing = 0, total = 0;
        auto search = [&](const Sequence & text) {
            const int size = int(text.size());
            for (int end = size-1; end >= std::max(2, size-4096); --end) {
                if (text[end-1] != suffix[0] || text[end-2] != suffix[1]) continue;
                int len = 2;
                while (len < n && len < end && text[end-len-1] == suffix[len]) ++len;
                if (len < longest) continue;
                if (len > longest) {
                    longest = len;
                    token = text[end];
                    agreeing = total = 0;
                }
                ++total;
                agreeing += token == text[end];
            }
        };
        search(out);
        search(prompt);
        if (token < 0 || token >= vocab) return {};
        // Grow the local mixture weight with matching context and temper it
        // when equal-length matches suggest competing continuations.
        static const int logged = std::fprintf(stderr, "VOLNA_ARBOR active\n");
        (void) logged;
        const double weight = std::min(.85, .13 + .18*(longest-2));
        return {token, weight * agreeing / total};
    }
};

// Experimental worker settings. They affect draft proposals only. Neither
// the target distribution nor the target's acceptance rule is adjusted.
struct Settings {
    bool fast = false;
    double temperature = 1.15;
    double decay = 1.0;
};

inline const Settings & settings() {
    static const Settings config = [] {
        Settings s;
        if (const auto * fast = std::getenv("VOLNA_SHAPE_FAST")) s.fast = std::strcmp(fast, "1") == 0;
        auto read = [](const char * key, double & value, double max_value) {
            const char * raw = std::getenv(key);
            if (!raw || !*raw) return;
            char * end = nullptr;
            value = std::strtod(raw, &end);
            if (*end || !(value >= 0.1 && value <= max_value)) throw std::invalid_argument(key);
        };
        read("VOLNA_SHAPE_TEMP", s.temperature, 4.0);
        read("VOLNA_SHAPE_DECAY", s.decay, 1.0);
        return s;
    }();
    return config;
}

// Skip 16 logits only if none can enter the top k. Ordered comparisons
// keep NaNs on the checked scalar path and preserve the first ID in a tie.
inline bool skip16(const float * x, float threshold) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const auto t = vdupq_n_f32(threshold);
    const auto a = vandq_u32(vcleq_f32(vld1q_f32(x), t), vcleq_f32(vld1q_f32(x + 4), t));
    const auto b = vandq_u32(vcleq_f32(vld1q_f32(x + 8), t), vcleq_f32(vld1q_f32(x + 12), t));
    return vminvq_u32(vandq_u32(a, b)) != 0;
#elif defined(__SSE2__)
    const auto t = _mm_set1_ps(threshold);
    const auto a = _mm_and_ps(_mm_cmple_ps(_mm_loadu_ps(x), t), _mm_cmple_ps(_mm_loadu_ps(x + 4), t));
    const auto b = _mm_and_ps(_mm_cmple_ps(_mm_loadu_ps(x + 8), t), _mm_cmple_ps(_mm_loadu_ps(x + 12), t));
    return _mm_movemask_ps(_mm_and_ps(a, b)) == 15;
#else
    for (int i = 0; i < 16; ++i) if (!(x[i] <= threshold)) return false;
    return true;
#endif
}

// DSpark emits one dense distribution per position, conditioned on the
// preceding greedy choice. Pack the most likely siblings, ties by token ID.
inline std::vector<float> pack(const float * logits, int n, int vocab, bool fast) {
    constexpr int k = dspark_k;
    if (!logits || n < 1 || n > 16 || vocab < k)
        throw std::invalid_argument("Неверный размер блока DSpark.");
    std::vector<float> out((n + 1) * (2*k));
    for (int i = 0; i < n; ++i) {
        const float * src = logits + size_t(i) * vocab;
        float * ids = out.data() + (i + 1) * (2*k);
        float * scores = ids + k;
        std::fill_n(scores, k, -std::numeric_limits<float>::infinity());
        auto insert = [&](int id) {
            const float value = src[id];
            if (value <= scores[k - 1]) return;
            if (!std::isfinite(value)) throw std::runtime_error("Некорректный логит DSpark.");
            int pos = k - 1;
            while (pos > 0 && value > scores[pos - 1]) {
                scores[pos] = scores[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            scores[pos] = value;
            ids[pos] = id;
        };
        int id = 0;
        if (fast) {
            for (; id <= vocab - 16; id += 16) {
                if (skip16(src + id, scores[k - 1])) continue;
                for (int j = 0; j < 16; ++j) insert(id + j);
            }
        }
        for (; id < vocab; ++id) insert(id);
    }
    return out;
}

// Best-first search in one packed DFlash2 selector lattice. The lattice
// contains top-k logits only, so normalize over the available successors.
inline Tree build(const float * lattice, int rows, int stride, int k, int vocab,
                  int anchor, int budget, double relative_cost, bool greedy_chain,
                  const Settings & config) {
    if (!lattice || rows < 2 || k < 1 || int64_t(k) * (greedy_chain ? 1 : k) + k > stride ||
        anchor < 0 || anchor >= vocab || budget < 2 || budget > 15 ||
        !std::isfinite(relative_cost) || relative_cost < 0) {
        throw std::invalid_argument("Неверные размеры дерева или матрицы DFlash2.");
    }

    struct Edge {
        double score;
        int parent, slot, token;
        bool operator<(const Edge & other) const {
            if (score != other.score) return score < other.score;
            if (parent != other.parent) return parent > other.parent;
            return slot > other.slot;
        }
    };

    Tree tree;
    tree.tokens.reserve(budget);
    tree.parent.reserve(budget);
    tree.depth.reserve(budget);
    tree.tokens.push_back(anchor);
    tree.parent.push_back(-1);
    tree.depth.push_back(0);

    // The selector has at most 16 slots on the supported drafts. Keep one
    // winning edge per parent in the heap and reveal its next sibling only
    // when the first has been consumed. Retain the original selector slots.
    const bool lazy = config.fast && k <= 16;
    double remaining[14][16];
    std::vector<Edge> pending;
    pending.reserve(lazy ? budget : std::size_t(k) * (budget - 1));
    auto push_best = [&](int parent) {
        double * scores = remaining[parent];
        const int slot = int(std::max_element(scores, scores + k) - scores);
        if (!std::isfinite(scores[slot])) return;
        const auto * row = lattice + std::size_t(tree.depth[parent] + 1) * stride;
        pending.push_back({scores[slot], parent, slot, int(row[slot])});
        std::push_heap(pending.begin(), pending.end());
        scores[slot] = -std::numeric_limits<double>::infinity();
    };
    const double log_decay = config.decay == 1.0 ? 0.0 : std::log(config.decay);
    auto * policy = BranchPolicy::begin(budget, k, greedy_chain);
    const auto * arbor = Arbor::begin(budget, anchor, greedy_chain);
    auto expand = [&](int parent, int predecessor, double prefix) {
        const int depth = tree.depth[parent] + 1;
        // A DSpark alternative can be verified as a leaf. There are no
        // conditional scores for its children in this forward pass.
        if (depth >= rows || (greedy_chain && predecessor != 0)) return;
        const auto hint = arbor ? arbor->suggest(tree, parent, vocab) : Arbor::Hint{};
        // Slot k is reserved for off-shortlist hints. Such parents have
        // no corresponding DFlash2 transition row. They can extend only
        // through further matches in the original request.
        auto add_local = [&] {
            pending.push_back({prefix + log_decay + std::log(hint.weight), parent, k, hint.token});
            std::push_heap(pending.begin(), pending.end());
        };
        if (predecessor == k) {
            if (hint.weight > 0) add_local();
            return;
        }
        const float * row = lattice + std::size_t(depth) * stride;
        // The preceding candidate's original slot indexes the transition
        // matrix, independently of the order in which tree nodes were added.
        const float * logits = row + k + predecessor * k;
        const double temperature = policy ? policy->temperature(depth, config.temperature) : config.temperature;
        const double peak = *std::max_element(logits, logits + k);
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += std::exp((logits[i] - peak) / temperature);
        }
        if (!std::isfinite(sum) || sum <= 0) {
            throw std::runtime_error("Некорректные оценки переходов DFlash2.");
        }
        // Decay discounts an additional speculative step. Keeping it <= 1
        // preserves the monotone bound used by best-first search.
        double base = prefix - std::log(sum) + log_decay;
        if (policy) base += policy->discount(depth);
        bool mixed = false;
        if (hint.weight > 0) base += std::log1p(-hint.weight);
        for (int slot = 0; slot < k; ++slot) {
            if (lazy) remaining[parent][slot] = -std::numeric_limits<double>::infinity();
            if (!std::isfinite(logits[slot])) continue;  // masked successor (-infinity)
            const double token = row[slot];
            if (!(token >= 0 && token < vocab) || std::trunc(token) != token) {
                throw std::runtime_error("Некорректный токен DFlash2.");
            }
            double score = base + (logits[slot] - peak) / temperature;
            if (int(token) == hint.token && !mixed) {
                const double prior = prefix + log_decay;
                score = prior + std::log(std::min(1.0, std::exp(score - prior) + hint.weight));
                mixed = true;
            }
            if (lazy) {
                remaining[parent][slot] = score;
            } else {
                pending.push_back({score, parent, slot, int(token)});
                std::push_heap(pending.begin(), pending.end());
            }
        }
        if (hint.weight > 0 && !mixed) add_local();
        if (lazy) push_best(parent);
        if (policy) policy->record(parent, depth, tree.tokens[parent], tree.parent[parent],
                                   row, logits, k, 1.0 / sum);
    };

    // Row zero is the pending target token. All predecessors in row one
    // refer to this same anchor. Every edge adds a nonpositive log probability,
    // so an unseen descendant cannot outrank the best pending prefix.
    // Each retained prefix contributes its probability to the expected
    // number of accepted tokens. The boundary token is always emitted.
    double expected = 1.0, expected8 = 0.0;
    expand(0, 0, 0.0);
    while (!pending.empty() && int(tree.tokens.size()) < budget) {
        std::pop_heap(pending.begin(), pending.end());
        const Edge edge = pending.back();
        pending.pop_back();
        const int index = int(tree.tokens.size());
        bool duplicate = false;
        for (int i = 1; i < index; ++i) {
            if (tree.parent[i] == edge.parent && tree.tokens[i] == edge.token) duplicate = true;
        }
        if (lazy && edge.slot != k && (duplicate || index + 1 < budget)) push_best(edge.parent);
        if (duplicate) continue;  // the highest-scoring sibling already won
        tree.tokens.push_back(edge.token);
        tree.parent.push_back(edge.parent);
        tree.depth.push_back(tree.depth[edge.parent] + 1);
        if (relative_cost > 0) {
            const double mass = std::exp(edge.score);
            expected += mass;
            if (index == 7) expected8 = expected;
            if (config.fast && budget == 15 && index >= 7 && index < 14) {
                // No remaining edge can have higher mass. Repeat the same
                // additions as the full search to bound floating rounding.
                double upper = expected;
                for (int i = index + 1; i < budget; ++i) upper += mass;
                if (upper <= expected8 * relative_cost) break;
            }
        }
        if (index + 1 < budget) expand(index, edge.slot, edge.score);
    }
    // Removing a suffix of this best-first ordering keeps the parents valid.
    if (relative_cost > 0 && budget == 15 && tree.tokens.size() >= 8 &&
        (tree.tokens.size() < 15 || expected <= expected8 * relative_cost)) {
        tree.tokens.resize(8);
        tree.parent.resize(8);
        tree.depth.resize(8);
    }
    return tree;
}

} // namespace shape_detail

inline std::vector<float> pack_dspark(const float * logits, int n, int vocab) {
    return shape_detail::pack(logits, n, vocab, shape_detail::settings().fast);
}

inline Tree build_tree(const float * lattice, int rows, int stride, int k,
                       int vocab, int anchor, int budget, double relative_cost = 0.0,
                       bool greedy_chain = false) {
    return shape_detail::build(lattice, rows, stride, k, vocab, anchor, budget, relative_cost,
                               greedy_chain, shape_detail::settings());
}

} // namespace wide
