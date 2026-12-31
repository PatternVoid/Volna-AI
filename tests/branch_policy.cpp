// c++ -O2 -std=c++17 tests/branch_policy.cpp -o /tmp/branch-policy && /tmp/branch-policy
#include "../wide/tree.h"

#include <cassert>
#include <iostream>

using wide::Tree;
using wide::BranchPolicy;
using Tokens = std::vector<int>;

static constexpr int k = 8, rows = 8, stride = k * (k + 1);
static float lattice[rows * stride];

static bool same(const Tree & a, const Tree & b) {
    return a.tokens == b.tokens && a.parent == b.parent && a.depth == b.depth;
}

static Tree propose(BranchPolicy & policy, int budget = 8, bool dspark = false) {
    BranchPolicy::Scope bind(policy);
    auto build = [&](bool fast) {
        return wide::shape_detail::build(lattice, rows, stride, k, 100, 0,
            budget, 0, dspark, wide::shape_detail::Settings{fast});
    };
    auto t = build(false);
    assert(same(t, build(true)));
    assert(t.tokens.size() == std::size_t(budget) && t.parent.front() == -1);
    for (int i = 1; i < budget; ++i) {
        const int p = t.parent[i];
        assert(p >= 0 && p < i && t.depth[i] == t.depth[p] + 1);
        for (int j = 1; j < i; ++j)
            assert(t.parent[j] != p || t.tokens[j] != t.tokens[i]);
    }
    return t;
}

int main() {
    for (int depth = 1; depth < rows; ++depth) {
        for (int j = 0; j < k; ++j) {
            lattice[depth*stride + j] = float(k * depth + j);
            lattice[depth*stride + k + j*k] = 2;
        }
    }
    BranchPolicy off(0);
    const Tree initial = propose(off);
    for (int variant : {0, 1, 2, 3}) {
        BranchPolicy policy(variant);
        assert(same(initial, propose(policy)));
        for (int pass = 0; pass < 48; ++pass) {
            auto t = propose(policy);
            assert(t.tokens[1] == k);
            // The first choice agrees. The next target token is not in
            // the selector's list. The preceding output must be ignored.
            policy.observe(t, Tokens{0, 1}, Tokens{93, 92, 0, k, 99});
        }
        const auto changed = propose(policy);
        assert(same(changed, initial) == (variant == 0));
        BranchPolicy fresh(variant);
        assert(same(initial, propose(fresh)));
        assert(same(propose(policy, 15), propose(off, 15)));
        assert(same(propose(policy, 8, true), propose(off, 8, true)));
        assert(same(initial, wide::build_tree(lattice, rows, stride, k, 100, 0, 8)));
    }
    std::cout << "OK branch policy, per-answer isolation, lazy/heap, 8/15, DSpark\n";
}
