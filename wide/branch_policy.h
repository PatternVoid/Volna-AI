#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace wide {

// One policy per generated answer. Only observations on the target's chosen
// path are evidence. A rejected sibling says nothing about its own children.
class BranchPolicy {
    struct Stats {
        double error = 0, variance = 0, trials = 0, missing = 0;
        void update(bool hit, bool covered, double prob, bool conditional) {
            constexpr double retain = .94;
            trials = retain * trials + 1;
            missing = retain * missing + !covered;
            if (conditional && !covered) return;
            error = retain * error + (double(hit) - prob);
            variance = retain * variance + prob * (1 - prob);
        }
        double adjustment() const { return error / (3.0 + variance); }
    };
    struct Forecast {
        int depth, token, parent, best, count;
        int ids[16];
        double prob;
    };
    Stats level[8], pooled;
    Forecast forecasts[8];
    unsigned recorded = 0;
    int mode;
    inline static thread_local BranchPolicy * current = nullptr;

    static int setting() {
        const char * value = std::getenv("VOLNA_BRANCH");
        return value && *value >= '1' && *value <= '3' && !value[1] ? *value - '0' : 0;
    }

public:
    explicit BranchPolicy(int variant = setting()) : mode(variant) {}

    // Preserve Guide's interface. Scope covers the synchronous proposal only,
    // and restores the previous binding even when the draft throws.
    struct Scope {
        BranchPolicy * previous;
        explicit Scope(BranchPolicy & policy) : previous(current) {
            policy.recorded = 0;
            current = policy.mode ? &policy : nullptr;
        }
        Scope(const Scope &) = delete;
        ~Scope() { current = previous; }
    };

    static BranchPolicy * begin(int budget, int k, bool greedy_chain) {
        if (!current || budget != 8 || k > 16 || greedy_chain) return nullptr;
        static const int logged = std::fprintf(stderr, "VOLNA_BRANCH active mode=%d\n", current->mode);
        (void) logged;
        return current;
    }

    // 1: sharpen or flatten siblings based on recent top-1 calibration.
    // Pool sparse deep observations with outcomes across the whole answer.
    double temperature(int depth, double original) const {
        if (mode == 2) return original;
        const double shift = .45 * pooled.adjustment() + .75 * level[depth].adjustment();
        return original * std::exp(-std::clamp(shift, -.5, .65));
    }

    // 2: account for probability outside the selector's truncated list.
    // 3: combine that discount with top-1 calibration conditional on coverage.
    // Both preserve nonpositive log increments and hence best-first ordering.
    double discount(int depth) const {
        if (mode == 1) return 0;
        const Stats & s = level[depth];
        return std::log1p(-s.missing / (5 + s.trials));
    }

    void record(int node, int depth, int token, int parent, const float * row,
                const float * logits, int k, double probability) {
        Forecast & f = forecasts[node];
        f.depth = depth;
        f.token = token;
        f.parent = parent;
        f.best = int(row[std::max_element(logits, logits + k) - logits]);
        f.prob = probability;
        f.count = 0;
        for (int i = 0; i < k; ++i) {
            if (std::isfinite(logits[i])) f.ids[f.count++] = int(row[i]);
        }
        recorded |= 1u << node;
    }

    template<class Tree, class Path, class Tokens>
    void observe(const Tree & tree, const Path & path, const Tokens & out) {
        if (!recorded || tree.tokens.size() != 8 || out.size() < path.size()) return;
        const auto mask = recorded;
        recorded = 0;
        for (std::size_t i = 0; i < path.size(); ++i) {
            const auto node = unsigned(path[i]);
            if (node >= 8 || !(mask & (1u << node))) break;
            const Forecast & f = forecasts[node];
            // A hybrid proposal may replace a branch after lattice selection.
            if (tree.tokens[node] != f.token || tree.parent[node] != f.parent) break;
            const int next = out[out.size() - path.size() + i];
            const bool covered = std::find(f.ids, f.ids + f.count, next) != f.ids + f.count;
            for (auto * stats : {&pooled, &level[f.depth]})
                stats->update(next == f.best, covered, f.prob, mode == 3);
        }
    }
};

} // namespace wide
