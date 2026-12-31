#pragma once

#include "tree.h"
#include "hybrid.h"
#include "omni_next.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace wide {
#ifdef VOLNA_PROFILE_HOST
struct HostTimes {
    double lookup = 0, selection = 0, argmax = 0;
};
inline thread_local HostTimes host_times;
struct HostTimer {
    double & ms;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~HostTimer() {
        ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
};
#endif
using Tokens = std::vector<int32_t>;
constexpr int max_width = 80;

enum class Mode { tools, text, code };

struct Guide {
    virtual ~Guide() = default;
    virtual Tokens propose(int base, int last, int width) = 0;
    virtual void commit(int base, int count) = 0;
    virtual Tree propose_tree(int, int, int, double) { throw std::logic_error("Нет генератора дерева."); }
    virtual void commit_path(int, const Tokens &) { throw std::logic_error("Нет кэша дерева."); }
    virtual int mix_mode() const { return 0; }
    virtual bool covered(int) const { return true; }
    virtual int feature_slots() const { return 1; }
    virtual void feature_slot(int) noexcept {}
};

struct TreeTarget {
    virtual ~TreeTarget() = default;
    virtual void decode_tree(const Tree & tree, int base) = 0;
    virtual bool trim_tree(int base, const Tokens & path) = 0;
};

// Rows contain k candidate IDs followed by k successor scores per predecessor.
// The anchor has no selector output. Its successor starts at predecessor 0.
inline Tokens select_path(const float * lattice, int rows, int stride, int k, int vocab) {
    if (!lattice || rows < 2 || k < 1 || int64_t(k) * k + k > stride) {
        throw std::runtime_error("DFlash2 не вернул корректные оценки.");
    }
    Tokens path;
    int prev = 0;
    for (int i = 1; i < rows; ++i) {
        const auto * row = lattice + size_t(i) * stride;
        const auto * scores = row + k + prev * k;
        prev = int(std::max_element(scores, scores + k) - scores);
        const float token = row[prev];
        if (!std::isfinite(scores[prev]) || !(token >= 0 && token < vocab) || std::trunc(token) != token) {
            throw std::runtime_error("Некорректный кандидат DFlash2.");
        }
        path.push_back(int(token));
    }
    return path;
}

// Search only this request. Prefer the longest matching suffix and then
// the most recent copy. Never invent a continuation past the observed text.
inline Tokens lookup(const Tokens & prompt, const Tokens & out, int capacity, Mode mode, bool neural,
                     int minimum = 0, int single_limit = 0) {
#ifdef VOLNA_PROFILE_HOST
    HostTimer timer{host_times.lookup};
#endif
    const int size = int(prompt.size() + out.size());
    const auto at = [&](int i) { return i < int(prompt.size()) ? prompt[i] : out[i - prompt.size()]; };
    const int min_match = minimum ? minimum : (mode == Mode::code ? (neural ? 5 : 2) : (neural ? 7 : 3));
    const int limit = std::min(32, int(out.size()));
    if (capacity <= 1 || limit < min_match) return {};
    int best = min_match - 1, next = -1;
    for (int end = size - 1; end >= std::max(min_match, size - 8192); --end) {
        if (at(end - 1) != out.back()) continue;
        int length = 1;
        while (length < limit && length < end && at(end - length - 1) == at(size - length - 1)) ++length;
        if (length > best) {
            best = length;
            next = end;
            if (length == limit) break;
        }
    }
    if (next < 0) return {};
    if (best == 1 && single_limit > 0) capacity = std::min(capacity, single_limit);
    Tokens result;
    // Stop at the boundary between the prompt and the generated answer.
    const int stop = next <= int(prompt.size()) ? int(prompt.size()) : size;
    for (int i = next; i < stop && int(result.size()) < capacity - 1; ++i) result.push_back(at(i));
    return result;
}

struct Pass {
    int width;     // Number of logits rows computed together.
    int accepted;  // Number of matches before the target's own boundary token.
    int emitted;
    double elapsed_ms;
    double draft_ms;
    const char * source;
    Tokens parents, path;
    double candidate_ms, cache_ms;
    bool omni_gap = false;
};

struct Result {
    Tokens tokens;
    std::vector<Pass> passes;
    int replays = 0;
    int hybrid_passes = 0, hybrid_nodes = 0, hybrid_hits = 0;
    OmniStats omni;
};

// One target call checks up to width-1 proposed tokens. The last row also
// predicts a token, so a perfect 80-row pass advances by exactly 80.
// The model cache always trails result.tokens by one (the pending token).
template<class Target>
Result generate(Target & model, const Tokens & prompt, const std::vector<Tokens> & proposals,
                int width, int limit, Mode mode = Mode::tools, Guide * guide = nullptr, int draft_width = 8,
                TreeTarget * graph = nullptr, double relative_cost = 1.12, int prefix_positions = 0,
                const std::function<bool(const Tokens &)> & cancel = {}, bool guard = false,
                double adaptive_cost = 0.0, int spark_copy = 0, bool omni_next = false) {
    if (prompt.empty() || prefix_positions < 0 || limit < 1 || width < 1 || width > max_width ||
        (graph ? (draft_width != 0 && draft_width != 8 && draft_width != 15)
               : (draft_width < 2 || draft_width > 16)) ||
        !(relative_cost > 0 && std::isfinite(relative_cost)) ||
        (adaptive_cost != 0.0 && (!graph || draft_width != 8 || !std::isfinite(adaptive_cost) || adaptive_cost <= 1))) {
        throw std::invalid_argument("Недопустимый запрос или размер блока.");
    }

    if (omni_next && spark_copy != 2)
        throw std::invalid_argument("OMNI_NEXT requires SPARK_COPY=2");
    if (mode == Mode::tools || width == 1) guide = nullptr;
    Result result;
    Tokens & out = result.tokens;
    out.push_back(model.prefill(prompt));
#ifdef VOLNA_PROFILE_HOST
    host_times = {};
#endif
    std::size_t start = 0;
    int checked = 0, hits = 0, copy_limit = 8;
    const int mix = guide && graph && guard && adaptive_cost > 0 ? guide->mix_mode() : 0;
    const int slots = mix ? guide->feature_slots() : 1;
    if (spark_copy && (mix != 2 || mode != Mode::text || prefix_positions || spark_copy < 1 || spark_copy > 5))
        throw std::invalid_argument("Suffix proposals require text-only DSpark with MIX=2");
    // The neural guide may retire. Its immutable vocabulary stays alive for this request.
    const auto * vocabulary = guide;
    int queued = 0;
    BranchPolicy branch;
    while (int(out.size()) < limit && !model.is_end(out.back())) {
        // LFM3 may prepend prose. Wait for the first actual <tool_call> ID.
        // Never skip mismatches once a call has started. Another field order
        // can still be used if its entire call prefix matches the target.
        // Only real text after the last media input participates in lookup.
        // The target and draft caches also include the multimodal prefix.
        const int base = prefix_positions + int(prompt.size() + out.size()) - 1;
        Tokens input = {out.back()};
        const int capacity = std::min(width, limit - int(out.size()));
        const auto started = std::chrono::steady_clock::now();
        const char * source = "greedy";
        Tree tree;
        int inserted = 0;
        Tokens path;
        if (omni_next && guide && capacity > 1 &&
            omni_detail::retire(out, checked, hits, [&](int id) { return guide->covered(id); })) {
            // No draft can resume after this point. The target already owns
            // every pending feature, so discard the queue without committing.
            result.omni.retired = int(out.size());
            queued = 0;
            guide = nullptr;
        }
        // After one probe, pause proposals where the vocabulary gives little
        // coverage. Keep the features on device until the draft needs them.
        const bool pause = mix && guide && checked && (!guide->covered(out.back()) ||
                (mix == 2 && out.size() > 1 && !guide->covered(out[out.size()-2])));
        // No future proposal on the final step. The penultimate step already
        // skipped the commit, so base-queued would not be the draft cursor.
        if (capacity == 1) queued = 0;
        const bool backup = spark_copy && (pause || !guide);
        bool omni_gap = false;
        Tokens local;
        if (backup && capacity > 1) {
            // Modes 1–3 require that many matching tokens. A single out-of-vocabulary
            // anchor may also propose a short continuation in modes 4 and 5.
            const int minimum = spark_copy <= 3 ? spark_copy : (vocabulary->covered(out.back()) ? 2 : 1);
            const int single_limit = spark_copy == 4 ? 3 : (spark_copy == 5 ? 5 : 0);
            local = lookup(prompt, out, std::min(capacity, copy_limit), mode, false, minimum, single_limit);
            local.erase(std::find_if(local.begin(), local.end(),
                        [&](int id) { return model.is_end(id); }), local.end());
            if (omni_next && local.empty() && result.omni.try_gap()) {
                local = omni_detail::bridge(prompt, out, capacity, [&](int id) { return model.is_end(id); });
                omni_gap = !local.empty();
            }
        }
        // Multi-row verification starts at row zero. First drain all queued
        // features so the draft cursor still points at the accepted prefix.
        if (queued && (!pause || !local.empty() || queued == slots)) {
            guide->commit(base - queued, queued);
            queued = 0;
        }
        if (backup || pause) {
            if (!local.empty()) {
                input.insert(input.end(), local.begin(), local.end());
                source = "lookup";
            }
        } else if (capacity > 1 && mode != Mode::tools) {
            // A long prompt match may diverge on the very first word.
            // Only grow the copy window after accepting its whole prefix.
            Tokens hint = lookup(prompt, out, adaptive_cost > 0 ? std::min(capacity,copy_limit) : capacity,
                                 mode, guide != nullptr);
            const auto is_end = [&](int t) { return model.is_end(t); };
            hint.erase(std::find_if(hint.begin(), hint.end(), is_end), hint.end());
            // Do not replace a neural proposal with a short, weak match.
            if (guide && int(hint.size()) < std::min(capacity - 1, 7)) {
                if (graph && capacity >= 8) {
                    // Pay for the larger tree only if the probability of its
                    // extra edges outweighs the extra verification time.
                    const bool dynamic = adaptive_cost > 0 && checked >= 3 && hits >= checked;
                    const int budget = capacity < 15 || (draft_width == 8 && !dynamic) ? 8 : 15;
                    const bool adaptive = (draft_width == 0 || dynamic) && budget == 15;
                    const double ratio = dynamic ? adaptive_cost : relative_cost;
                    {
                        BranchPolicy::Scope bind(branch);
                        shape_detail::Arbor arbor(prompt, out);
                        tree = guide->propose_tree(base, out.back(), budget, adaptive ? ratio : 0.0);
                    }
                    inserted = hybrid(tree, prompt, out, is_end);
                    result.hybrid_passes += inserted > 0;
                    result.hybrid_nodes += inserted;
                    const int nodes = int(tree.tokens.size());
                    if ((nodes != budget && !(adaptive && nodes == 8)) || tree.tokens[0] != out.back() ||
                        int(tree.parent.size()) != nodes || tree.parent[0] != -1) {
                        throw std::logic_error("Некорректный корень дерева.");
                    }
                    for (int i = 1; i < nodes; ++i) {
                        if (tree.parent[i] < 0 || tree.parent[i] >= i) throw std::logic_error("Ошибка ветвления.");
                    }
                    hint.clear();
                    source = "tree";
                } else {
                    hint = guide->propose(base, out.back(), std::min(capacity, graph ? 8 : draft_width));
                    source = "dflash";
                }
            } else if (!hint.empty()) {
                source = "lookup";
            }
            for (int id : hint) {
                if (int(input.size()) == capacity || model.is_end(id)) break;
                input.push_back(id);
            }
        } else if (capacity > 1 && !proposals.empty() && !proposals.front().empty()) {
            while (start < out.size() && out[start] != proposals.front().front()) ++start;
            const auto matched = out.size() - start;
            for (const Tokens & plan : proposals) {
                if (!matched || plan.size() <= matched ||
                    !std::equal(out.begin() + start, out.end(), plan.begin())) continue;
                for (std::size_t i = matched; i < plan.size() && int(input.size()) < capacity; ++i) {
                    if (model.is_end(plan[i])) break;
                    input.push_back(plan[i]);
                }
                if (input.size() > 1) source = "schema";
                break;
            }
        }
        // llama_process can submit work asynchronously. Time through the
        // final consumed logits row, when the device has actually finished.
        const auto t0 = std::chrono::steady_clock::now();
        const bool branched = !tree.parent.empty();
        const int rows = branched ? int(tree.tokens.size()) : int(input.size());
        int accepted = 0;
        if (branched) {
            graph->decode_tree(tree, base);
            // Only the target decides which edge to take. No scores from an
            // unvisited row become a prediction, including a sibling's scores.
            int node = 0;
            for (;;) {
                path.push_back(node);
                const auto next = model.argmax(node);
                out.push_back(next);
                if (model.is_end(next)) break;
                int child = node + 1;
                while (child < rows && (tree.parent[child] != node || tree.tokens[child] != next)) ++child;
                if (child == rows) break;
                node = child;
                ++accepted;
            }
        } else {
            if (queued) {
                // Only change the feature destination during this singleton
                // target decode. Always reset on exceptions and cancellation.
                struct Restore {
                    Guide * guide;
                    ~Restore() { guide->feature_slot(0); }
                } restore{guide};
                guide->feature_slot(queued);
                model.decode(input, base);
            } else {
                model.decode(input, base);
            }
            for (int i = 0; i < rows; ++i) {
                const auto next = model.argmax(i);
                out.push_back(next);
                if (model.is_end(next) || i + 1 == rows || next != input[i + 1]) break;
                ++accepted;
            }
        }
        const int emitted = accepted + 1;
        if (omni_next && backup && rows > 1) {
            ++result.omni.probes;
            result.omni.hits += accepted;
            if (omni_gap) {
                ++result.omni.gap_probes;
                result.omni.gap_hits += accepted;
            }
        }
        if (branched) {
            branch.observe(tree, path, out);
            if (inserted)
                for (int node : path) result.hybrid_hits += node >= rows - inserted;
        }
        if (adaptive_cost > 0)
            copy_limit = !branched && rows >= 8 && emitted == rows ? std::min(2*rows, 32) : 8;
        const auto update = std::chrono::steady_clock::now();
        // Once we stop drafting, only the target cache is live until the next
        // prefill. Still trim the last branch before consuming the next token.
        if ((guard || adaptive_cost > 0) && branched) {
            ++checked;
            hits += accepted;
            const bool weak = adaptive_cost > 0
                ? ((checked == 6 && hits <= 3) || ((checked == 12 || checked == 24) && hits*4 <= checked*3))
                : ((checked == 12 || checked == 24) && 3*hits <= 2*checked);
            if (weak) {
                if (!spark_copy) width = 1;
                guide = nullptr;
            }
        }
        if (!model.is_end(out.back()) && int(out.size()) < limit) {
            const bool retained = emitted == rows || (branched ? graph->trim_tree(base, path)
                                                               : model.trim(base + emitted));
            if (!retained) {
                // Covers backends that cannot undo a partial recurrent update.
                Tokens prefix(prompt);
                prefix.insert(prefix.end(), out.begin(), out.end() - 1);
                model.prefill(prefix);
                ++result.replays;
            } else if (guide && int(out.size()) + 1 < limit) {
                // Only the pending input and accepted candidates enter the
                // draft cache. The correction is the next pending token.
                if (pause && rows == 1 && slots > 1) ++queued;
                else if (branched) guide->commit_path(base, path);
                else guide->commit(base, emitted);
            }
        }
        using ms = std::chrono::duration<double, std::milli>;
        const double cache = ms(std::chrono::steady_clock::now() - update).count();
        const double candidate = ms(t0 - started).count();
        // Keep draft_ms compatible with old reports. All three intervals are disjoint.
        result.passes.push_back({rows, accepted, emitted, ms(update - t0).count(), candidate + cache,
                                 source, std::move(tree.parent), std::move(path), candidate, cache, omni_gap});
        // Only accepted tokens are observable. A cancelled attempt is
        // discarded, and the next prefill resets both contexts.
        if (cancel && int(out.size()) < limit && !model.is_end(out.back()) && cancel(out)) break;
    }
    return result;
}
} // namespace wide
