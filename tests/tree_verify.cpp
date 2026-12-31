// Each logits row sees its own ancestor chain. Reading a rejected sibling
// fails even when its token ID is identical to the accepted alternative.
#include "../wide/verify.h"
#include <cassert>
#include <iostream>
#include <string_view>

using wide::Tokens;
const Tokens prompt{80, 90, 100};
const Tokens parents{-1, 0, 0, 1, 2, 2, 5, 5};
const Tokens alternative{0, 2, 5, 7};
const Tokens parents15{-1, 0, 0, 1, 2, 2, 5, 3, 1, 4, 6, 6, 8, 9, 5};
const Tokens alternative15{0, 2, 5, 14};
const Tokens answer{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0};
constexpr double cost = 1.21;

struct Decoder : wide::Guide, wide::TreeTarget {
    Tokens truth = prompt, target, draft, input, visited;
    std::vector<Tokens> rows, trimmed, committed;
    int prefills = 0, trees = 0, policy = 8;
    bool rollback;

    explicit Decoder(const Tokens & output, bool rollback = true) : rollback(rollback) {
        truth.insert(truth.end(), output.begin(), output.end());
    }

    bool is_end(int token) const { return token == 0; }

    int prefill(const Tokens & prefix) {
        assert(prefix.size() < truth.size() && std::equal(prefix.begin(), prefix.end(), truth.begin()));
        ++prefills;
        target = draft = prefix;
        return truth.at(prefix.size());
    }

    wide::Tree propose_tree(int base, int last, int budget, double relative_cost) override {
        assert(budget == 8 || (policy != 8 && budget == 15));
        const bool adaptive = policy == 0 && budget == 15;
        assert(relative_cost == (adaptive ? cost : 0.0));
        assert(draft == target && int(draft.size()) == base && last == truth.at(base));
        // Alternate on consecutive adaptive proposals to exercise both cache
        // transitions within a single request. Row 7 is now a rejected sibling.
        if (budget == 15 && !(adaptive && trees % 2)) {
            return {{last, 501, last + 1, last + 2, 502, last + 2, 0, last + 3,
                     503, 504, 505, 506, 507, 508, last + 3},
                    parents15, {0, 1, 1, 2, 2, 2, 3, 3, 2, 3, 4, 4, 3, 4, 3}};
        }
        // Row 3 looks like a match at row 2, but its parent is row 1.
        return {{last, 501, last + 1, last + 2, 502, last + 2, 0, last + 3},
                parents, {0, 1, 1, 2, 2, 2, 3, 3}};
    }

    Tokens propose(int base, int last, int width) override {
        assert(draft == target && int(draft.size()) == base && last == truth.at(base));
        assert(width >= 2 && width < 8);
        const int stop = std::min(base + width, int(truth.size()));
        return Tokens(truth.begin() + base + 1, truth.begin() + stop);
    }

    void decode_tree(const wide::Tree & tree, int base) override {
        assert(base == int(target.size()));
        assert(tree.parent == (tree.tokens.size() == 8 ? parents : parents15));
        ++trees;
        visited.clear();
        input = tree.tokens;
        rows.clear();
        for (int i = 0; i < int(input.size()); ++i) {
            Tokens branch = i ? rows.at(tree.parent[i]) : target;
            branch.push_back(input.at(i));
            rows.push_back(branch);
        }
        target.insert(target.end(), input.begin(), input.end());
    }

    void decode(const Tokens & ids, int base) {
        assert(int(target.size()) == base && !ids.empty());
        assert(ids.size() < 8 || (mix_mode() == 2 && ids.size() <= 32));
        input = ids;
        rows.clear();
        visited.clear();
        for (int token : ids) {
            assert(!is_end(token));
            target.push_back(token);
            rows.push_back(target);
        }
    }

    int argmax(int row) {
        const Tokens & context = rows.at(row);
        assert(context.size() < truth.size() && std::equal(context.begin(), context.end(), truth.begin()));
        visited.push_back(row);
        return truth.at(context.size());
    }

    bool trim_tree(int base, const Tokens & path) override {
        assert(path == visited && int(target.size()) == base + int(input.size()));
        trimmed.push_back(path);
        if (!rollback) return false;
        target = rows.at(path.back());
        assert(int(target.size()) == base + int(path.size()));
        return true;
    }

    bool trim(int next) {
        assert(input.size() < 8);
        target.resize(next);
        return true;
    }

    void commit_path(int base, const Tokens & path) override {
        assert(rollback && path == visited && int(draft.size()) == base);
        committed.push_back(path);
        for (int index : path) draft.push_back(input.at(index));
        assert(draft == target);
    }

    void commit(int base, int count) override {
        assert(input.size() < 8 && int(draft.size()) == base);
        draft.insert(draft.end(), input.begin(), input.begin() + count);
        assert(draft == target);
    }

    wide::Result run(int width = 80, int cap = 80, int tree_width = 8) {
        policy = tree_width;
        return wide::generate(*this, prompt, {}, width, cap, wide::Mode::code, this, policy, this, cost);
    }
};

static void verify(int policy) {
    // A preview sees exactly the accepted prefix, even on rollback/replay.
    // The next request after cancellation must start with fresh caches.
    for (bool rollback : {true, false}) {
        Decoder model(answer, rollback);
        model.policy = policy;
        const Tokens expected(answer.begin(), answer.begin() + 5);
        int previews = 0;
        const auto first = wide::generate(model, prompt, {}, 80, 80, wide::Mode::text,
                                          &model, policy, &model, cost, 0, [&](const Tokens & prefix) {
            ++previews;
            assert(prefix == expected);
            return true;
        });
        assert(previews == 1 && first.tokens == expected && first.passes.size() == 1);
        assert(model.run(80, 80, policy).tokens == answer);
    }
    for (bool rollback : {true, false}) {
        Decoder model(answer, rollback);
        const auto r = model.run(80, 80, policy);
        assert(r.tokens == answer && model.trees == 3 && r.passes.size() == 3);
        std::vector<Tokens> expected;
        for (int i = 0; i < 3; ++i) {
            const auto & pass = r.passes[i];
            const bool large = policy == 15 || (policy == 0 && i != 1);
            assert(std::string_view(pass.source) == "tree" && pass.width == (large ? 15 : 8));
            assert(pass.parents == (large ? parents15 : parents));
            assert(pass.path == (large ? alternative15 : alternative));
            assert(pass.accepted == 3 && pass.emitted == 4);
            if (i < 2) expected.push_back(pass.path);
        }
        assert(model.trimmed == expected);
        assert(rollback ? model.committed == expected : model.committed.empty());
        assert(r.replays == (rollback ? 0 : 2) && model.prefills == 1 + r.replays);
    }

    for (int width = 1; width < 8; ++width) {
        Decoder model(answer);
        const auto r = model.run(width, 80, policy);
        assert(r.tokens == answer && model.trees == 0);
        for (const auto & pass : r.passes) {
            assert(pass.width <= width && pass.path.empty() && pass.parents.empty());
            assert(std::string_view(pass.source) == (width == 1 ? "greedy" : "dflash"));
        }
    }
    // The prefill supplies one token. With 8..14 positions remaining even
    // fixed 15 must use 8. Smaller tails are linear, with one greedy row at 1.
    Tokens long_answer;
    for (int i = 0; i < 32; ++i) long_answer.push_back(10 + i);
    for (int width : {8, 14, 15, 80}) for (int cap = 1; cap <= 32; ++cap) {
        Decoder model(long_answer);
        const auto r = model.run(width, cap, policy);
        assert(r.tokens == Tokens(long_answer.begin(), long_answer.begin() + cap));
        int remaining = cap - 1, trees = 0;
        for (const auto & pass : r.passes) {
            const int capacity = std::min(width, remaining);
            if (capacity >= 8) {
                const bool large = capacity >= 15 && (policy == 15 || (policy == 0 && trees % 2 == 0));
                assert(std::string_view(pass.source) == "tree" && pass.width == (large ? 15 : 8));
                assert(pass.path == (large ? alternative15 : alternative));
                ++trees;
            } else {
                assert(std::string_view(pass.source) == (capacity == 1 ? "greedy" : "dflash"));
                assert(pass.width == capacity && pass.emitted == capacity);
                assert(pass.path.empty() && pass.parents.empty());
            }
            remaining -= pass.emitted;
        }
        assert(!remaining && trees == model.trees);
    }

    // A mismatch at the root keeps only that pending token in both caches.
    Decoder miss({10, 77, 0});
    const auto rejected = miss.run(80, 80, policy);
    assert(rejected.tokens == Tokens({10, 77, 0}) && rejected.passes.at(0).accepted == 0);
    assert(miss.trimmed == std::vector<Tokens>({{0}}) && miss.committed == miss.trimmed);

    // EOS is available as a matching child of row 5. It must terminate the
    // pass immediately, without reading or committing the EOS row itself.
    Decoder stop({10, 11, 12, 0});
    const auto ended = stop.run(80, 80, policy);
    assert(ended.tokens == Tokens({10, 11, 12, 0}) && ended.passes.size() == 1);
    assert(ended.passes[0].path == Tokens({0, 2, 5}) && ended.passes[0].accepted == 2);
    assert(stop.trimmed.empty() && stop.committed.empty());
}

static void adaptive_selector() {
    // With one dominant chain, the second-best branch adds negligible mass.
    // Equiprobable first tokens make the second chain worth the extra cost.
    float lattice[8*6] = {};
    for (int i = 1; i < 8; ++i) {
        float * row = lattice + i*6;
        row[0] = 2*i;
        row[1] = 2*i+1;
        row[3] = row[5] = -100;
    }
    const auto build = [&](int budget, double ratio) {
        return wide::build_tree(lattice, 8, 6, 2, 100, 1, budget, ratio);
    };
    const auto narrow = build(15, cost);
    assert(narrow.tokens.size() == 8 && narrow.tokens == build(8, 0).tokens);
    assert(narrow.parent.size() == 8 && narrow.depth.size() == 8 && build(15, 0).tokens.size() == 15);
    lattice[6+3] = 0;
    const auto large = build(15, cost);
    assert(large.tokens.size() == 15 && large.tokens == build(15, 0).tokens);
    assert(build(15, 2).tokens.size() == 8);
}

int main() {
    // Twelve consecutive misses retire only the draft. Check rollback on
    // the final branch, the full greedy suffix and reset on the next request.
    Tokens hard;
    for (int i = 0; i < 45; ++i) hard.push_back(10+4*i);
    hard.push_back(0);
    // Online policy starts with three narrow probes, then permits the
    // selector to use the wider graph. A poor prefix retires it after six.
    Tokens easy;
    for (int i = 10; i <= 105; ++i) easy.push_back(i);
    // Prefill emits 10 and the first tree emits 11..14. 14 is outside the draft
    // vocabulary. The following one or two steps must commit one target
    // feature each so the next tree sees the complete accepted prefix.
    struct Mixed : Decoder {
        int mix;
        Mixed(const Tokens & out, int m) : Decoder(out), mix(m) { policy = 0; }
        int mix_mode() const override { return mix; }
        bool covered(int id) const override { return id != 14; }
    };
    for (int mode : {1, 2}) {
        Mixed mix(easy, mode);
        for (int pass = 0; pass < 2; ++pass) {
            const auto r = wide::generate(mix, prompt, {}, 80, 80, wide::Mode::text,
                                           &mix, 8, &mix, cost, 0, {}, true, cost);
            assert(r.tokens == Tokens(easy.begin(), easy.begin()+80));
            assert(r.passes[0].width == 8 && r.passes[0].emitted == 4 && r.replays == 0);
            for (int i=1; i<=mode; ++i) assert(r.passes[i].width == 1);
            assert(r.passes[mode+1].width == 8);
        }
    }
    // Exercise both a full feature queue and a partial one. The first
    // resumed proposal must see exactly the prefix consumed by the target.
    struct Queued : Mixed {
        int slot = 0;
        bool fail = false;
        Tokens pending, sizes;
        Queued(const Tokens & out) : Mixed(out, 2) {}
        bool covered(int id) const override { return id < 13 || id >= 47; }
        int feature_slots() const override { return 16; }
        void feature_slot(int idx) noexcept override { slot = idx; }
        int prefill(const Tokens & prefix) {
            assert(slot == 0);
            pending.clear();
            sizes.clear();
            return Decoder::prefill(prefix);
        }
        void decode(const Tokens & ids, int base) {
            if (fail && slot == 3) throw std::runtime_error("interrupted");
            if (ids.size() > 1) assert(slot == 0 && pending.empty());
            if (ids.size() == 1 && ids.front() >= 14 && ids.front() < 48) {
                if (!slot) pending.clear();
                assert(slot == int(pending.size()));
                pending.push_back(ids.front());
            }
            Decoder::decode(ids, base);
        }
        void commit(int base, int count) override {
            if (pending.empty()) return Decoder::commit(base, count);
            assert(slot == 0 && count == int(pending.size()) && int(draft.size()) == base);
            sizes.push_back(count);
            draft.insert(draft.end(), pending.begin(), pending.end());
            pending.clear();
            assert(draft == target);
        }
    } queued(easy);
    auto batch = [&](int limit) {
        auto r = wide::generate(queued, prompt, {}, 80, limit, wide::Mode::text,
                                &queued, 8, &queued, cost, 0, {}, true, cost);
        assert(r.tokens == Tokens(easy.begin(), easy.begin()+limit));
        assert(queued.slot == 0 && r.replays == 0);
    };
    queued.fail = true;
    try { batch(80); assert(false); } catch (const std::runtime_error &) { assert(queued.slot == 0); }
    queued.fail = false;
    for (int cap = 9; cap <= 40; ++cap) batch(cap);
    batch(80);
    assert(queued.sizes == Tokens({16, 16, 2}));

    auto copy = [](auto & model, int cap, int option = 2) {
        return wide::generate(model, prompt, {}, 80, cap, wide::Mode::text,
                              &model, 8, &model, cost, 0, {}, true, cost, option);
    };
    // While paused, one repeated token (15) is insufficient. After 15,16 the
    // queued singletons must be committed before decoding the copied prefix.
    // Only 17 matches. The correction 47 resumes the draft after one more step.
    const Tokens partial{10,11,12,13,14,15,16,17,18,19,20,15,16,17,47,48,49,50,51,0};
    Queued paused(partial);
    const auto copied = copy(paused, 80);
    assert(copied.tokens == partial && copied.replays == 0 && paused.trees == 2);
    assert(paused.sizes == Tokens({8, 1}) && paused.pending.empty() && paused.slot == 0);
    const auto & miss = copied.passes.at(9);
    assert(std::string_view(miss.source) == "lookup" && miss.width == 7);
    assert(miss.accepted == 1 && miss.emitted == 2 && copied.passes.at(10).width == 1);
    assert(std::string_view(copied.passes.at(11).source) == "tree");

    // Six misses retire only the neural draft. A repeated suffix can still
    // copy the second half, growing the window only after each complete hit.
    Tokens pattern;
    for (int i = 0; i < 58; ++i) pattern.push_back(101 + 4*i);
    Tokens twice = pattern;
    twice.insert(twice.end(), pattern.begin(), pattern.end());
    for (int option : {0, 2}) {
        Mixed weak(twice, 2);
        const auto result = copy(weak, int(twice.size()), option);
        assert(result.tokens == twice && weak.trees == 6 && result.replays == 0);
        Tokens widths;
        for (const auto & pass : result.passes)
            if (std::string_view(pass.source) == "lookup") widths.push_back(pass.width);
        assert(widths == (option ? Tokens{8, 16, 32} : Tokens{}));
    }
    for (int mode : {0, 1}) {
        Mixed invalid(easy, mode);
        try { copy(invalid, 80); assert(false); } catch (const std::invalid_argument &) {}
    }
    // A missed tree and six queued singletons leave a weak, uncovered
    // prefix. Retiring the draft discards the queue before any more writes.
    // The target rejects a contiguous copy and resumes after a changed ID.
    struct Uncovered : Mixed {
        int slot = 0;
        Tokens slots;
        Uncovered(const Tokens & out) : Mixed(out, 2) {}
        bool covered(int) const override { return false; }
        int feature_slots() const override { return 16; }
        void feature_slot(int id) noexcept override { slot = id; }
        void commit(int, int) override { assert(false); }
        void decode(const Tokens & ids, int base) {
            slots.push_back(slot);
            Decoder::decode(ids, base);
        }
    };
    const Tokens varied{101,105,109,113,117,121,125,129,113,117,303,125,129,205,0};
    Uncovered blocked(varied);
    const auto next = [](auto & model, int cap, int match = 2) {
        return wide::generate(model, prompt, {}, 80, cap, wide::Mode::text,
                              &model, 8, &model, cost, 0, {}, true, cost, match, true);
    };
    for (int match : {0, 1, 3, 4, 5}) {
        try { next(blocked, 80, match); assert(false); } catch (const std::invalid_argument &) {}
    }
    for (bool rollback : {true, false}) {
        blocked.rollback = rollback;
        blocked.slots.clear();
        const auto run = next(blocked, 80);
        assert(run.tokens == varied && run.omni.retired == 8 && blocked.slot == 0);
        assert(blocked.slots == Tokens({0,1,2,3,4,5,0,0,0,0,0,0}));
        assert(run.omni.probes == 2 && run.omni.hits == 1);
        assert(run.omni.gap_probes == 1 && run.omni.gap_hits == 1);
        assert(run.passes.at(11).omni_gap && run.passes.at(11).width == 4);
        assert(run.passes.at(11).accepted == 1 && run.passes.at(11).emitted == 2);
        assert(run.replays == (rollback ? 0 : 1));
    }
    for (int cap = 1; cap <= int(varied.size()); ++cap) {
        Uncovered tail(varied);
        const auto run = next(tail, cap);
        assert(run.tokens == Tokens(varied.begin(), varied.begin()+cap));
        assert(run.omni.retired == (cap >= 10 ? 8 : 0));
    }
    const auto bridge = [](const Tokens & source, const Tokens & context, int cap = 80) {
        return wide::omni_detail::bridge(source, context, cap, [](int id) { return id == 0; });
    };
    assert(bridge({1,2,3,4,5,6,7,8,9}, {1,2,3,4,99}) == Tokens({6,7,8}));
    assert(bridge({1,2,3,4,5,0,7}, {1,2,99,4}) == Tokens({5}));
    assert(bridge({1,2,3,4,5,6,7}, {1,2,99,4}, 2) == Tokens({5}));
    assert(bridge({1,2,3,4,0,6,7}, {1,2,99,4}).empty());
    assert(bridge({1,2,3,4}, {1,2,99,4}).empty());
    assert(bridge({1,2,3,4,5}, {1,2,3,99}).empty());
    assert(bridge({1,2,3,4,5}, {1,2,99,4}, 1).empty());
    wide::OmniStats gaps;
    gaps.gap_probes = 3;
    gaps.gap_hits = 1;
    assert(!gaps.try_gap());
    ++gaps.gap_hits;
    assert(gaps.try_gap());
    for (bool rollback : {true, false}) {
        Decoder good(easy, rollback), weak(hard, rollback);
        good.policy = weak.policy = 0;
        auto run = [](Decoder & d) {
            return wide::generate(d, prompt, {}, 80, 80, wide::Mode::text,
                                  &d, 8, &d, cost, 0, {}, false, cost);
        };
        const auto a = run(good);
        assert(a.tokens == Tokens(easy.begin(), easy.begin()+80));
        for (int i = 0; i < 4; ++i) assert(a.passes.at(i).width == 8);
        assert(a.passes.at(4).width == 15 && a.passes.at(5).width == 8);
        for (int i = 1; i <= 2; ++i) {
            const auto b = run(weak);
            assert(b.tokens == hard && weak.trees == 6*i);
            for (size_t j = 6; j < b.passes.size(); ++j)
                assert(b.passes[j].width == 1 && std::string_view(b.passes[j].source) == "greedy");
        }
    }
    Decoder decoder(hard);
    for (int i = 1; i <= 2; ++i) {
        const auto r = wide::generate(decoder, prompt, {}, 80, 80, wide::Mode::text,
                                      &decoder, 8, &decoder, cost, 0, {}, true);
        assert(r.tokens == hard && r.replays == 0 && decoder.trees == i*12);
        assert(decoder.committed.size() == size_t(i*11));
        for (size_t j = 12; j < r.passes.size(); ++j)
            assert(r.passes[j].width == 1 && std::string_view(r.passes[j].source) == "greedy");
    }
    adaptive_selector();
    for (int policy : {8, 15, 0}) verify(policy);
    std::cout << "OK tree8, tree15, adaptive selection, both caches, replay, tails and EOS\n";
}
