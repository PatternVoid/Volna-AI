// c++ -std=c++17 -O2 tests/arbor.cpp -o /tmp/volna-arbor && /tmp/volna-arbor
#include "../wide/tree.h"

#include <cassert>
#include <iostream>
#include <random>

using wide::Tree;
using wide::shape_detail::Arbor;
using Ids = std::vector<int32_t>;
constexpr int rows = 8, k = 8, stride = k * (1 + k);
static float lattice[rows * stride];

static bool same(const Tree & a, const Tree & b) {
    return a.tokens == b.tokens && a.parent == b.parent && a.depth == b.depth;
}

static Tree propose(int budget, double cost = 0, int anchor = 6, bool dspark = false) {
    auto build = [&](bool fast) {
        return wide::shape_detail::build(lattice, rows, stride, k, 1000, anchor, budget,
            cost, dspark, wide::shape_detail::Settings{fast});
    };
    const Tree t = build(false);
    assert(same(t, build(true)));
    assert(t.tokens[0] == anchor && t.parent[0] == -1 && t.depth[0] == 0);
    assert(int(t.tokens.size()) == budget || (cost > 0 && budget == 15 && t.tokens.size() == 8));
    for (int i = 1; i < int(t.tokens.size()); ++i) {
        const int p = t.parent[i];
        assert(p >= 0 && p < i && t.depth[i] == t.depth[p] + 1 && t.depth[i] < rows);
        for (int j = 1; j < i; ++j)
            assert(t.parent[j] != p || t.tokens[j] != t.tokens[i]);
    }
    return t;
}

int main() {
    for (int d = 1; d < rows; ++d)
        for (int j = 0; j < k; ++j) lattice[d*stride+j] = 100*d + j;
    const Tree base = propose(8);
    const Tree dspark = propose(8, 0, 6, true);
    const Ids prompt{2,3,4,5,6,7,8,9,10,11,12,13}, out{2,3,4,5,6};
    {
        Arbor scope(prompt, out, true);
        const Tree t = propose(8);
        // All seven edges are outside the lattice. No transition table may
        // be indexed by the sentinel slot, even in the lazy heap path.
        assert(t.tokens == Ids({6,7,8,9,10,11,12,13}));
        assert(t.parent == Ids({-1,0,1,2,3,4,5,6}));
        assert(same(dspark, propose(8, 0, 6, true)));
        assert(propose(15, 1).tokens.size() == 15);
        assert(same(t, propose(15, 2)));
        assert(propose(8, 0, 5).tokens[1] == 100); // stale anchor
        {
            Arbor masked(prompt, out, false);
            assert(same(base, propose(8)));
        }
        assert(same(t, propose(8)));
    }
    assert(same(base, propose(8)));

    // A matching token already present in the lattice retains its original
    // transition slot even when it is promoted to first place.
    const Ids matched{2,3,4,5,6,105};
    lattice[2*stride + k*(1+5) + 4] = 16;
    {
        Arbor scope(matched, out, true);
        const Tree t = propose(8);
        assert(t.tokens[1] == 105 && t.tokens[2] == 204 && t.parent[2] == 1);
    }
    // A sibling has its own suffix, and the source cannot cross into the
    // response at the end of a matching prompt.
    const Ids fork{2,3,4,5,6,105,42,6,104,39,2,3,4,5,6,103};
    const Tree branches{{6,105,104,103},{-1,0,0,0},{0,1,1,1}};
    {
        Arbor scope(fork, out, true);
        assert(scope.suggest(branches, 1, 1000).token == 42);
        assert(scope.suggest(branches, 2, 1000).token == 39);
        assert(scope.suggest(branches, 3, 1000).token == -1);
    }
    // Fuzz local and neural edges, depth caps, and both width choices.
    std::mt19937 rng(87);
    for (int trial = 0; trial < 320; ++trial) {
        Ids history(96);
        for (auto & id : history) id = 1 + rng()%15;
        history.push_back(6);
        Arbor scope(prompt, history, true);
        for (int d = 1; d < rows; ++d) {
            float * row = lattice + d*stride;
            const int offset = rng()%11;
            for (int j = 0; j < k; ++j) row[j] = offset + j;
            for (int j = k; j < stride; ++j)
                row[j] = j%k && rng()%6 == 0 ? -std::numeric_limits<float>::infinity()
                                             : (int(rng()%21)-10) * .5f;
        }
        const Tree small = propose(8), full = propose(15);
        const Tree adaptive = propose(15, 1.0 + .01*(rng()%30));
        assert(same(adaptive, small) || same(adaptive, full));
    }
    std::cout << "OK Arbor 8/15, sibling context, lazy/heap, off-shortlist, matched slots and isolation\n";
}
