// c++ -O3 -std=c++17 tests/tree_shape.cpp -o /tmp/tree_shape && /tmp/tree_shape
#include "../wide/tree.h"

#include <cassert>
#include <iostream>
#include <random>

using namespace wide::shape_detail;
using wide::Tree;
static constexpr float masked = -std::numeric_limits<float>::infinity();

static void equal(const Tree & a, const Tree & b) {
    assert(a.tokens == b.tokens && a.parent == b.parent && a.depth == b.depth);
}

static void dflash() {
    std::mt19937 rng(1024);
    for (int k : {1, 2, 4, 11, 16, 17}) {
        const int stride = k * (1 + k) + 7;
        for (int trial = 0; trial < 64; ++trial) {
            const int rows = 2 + rng() % 7;
            std::vector<float> data(rows * stride, std::numeric_limits<float>::quiet_NaN());
            for (int d = 1; d < rows; ++d) {
                float * row = data.data() + d*stride;
                for (int j = 0; j < k; ++j) {
                    row[j] = trial % 3 ? rng() % k : j;  // Include repeated siblings.
                    for (int p = 0; p < k; ++p) {
                        float score = trial % 2 ? (int(rng()%17) - 8) * 0.25f : int(rng()%200) - 100;
                        row[k*(p + 1) + j] = j && rng()%5 == 0 ? masked : score;
                    }
                }
            }
            for (auto config : {Settings{}, Settings{false, 0.9, 0.8}, Settings{false, 1.35, 1.0}}) {
                auto tree = [&](int n, double cost, bool fast) {
                    config.fast = fast;
                    return build(data.data(), rows, stride, k, 100, 55, n, cost, false, config);
                };
                for (int n : {2, 8, 15}) equal(tree(n, 0, false), tree(n, 0, true));
                for (double cost : {1.0, 1.01, 1.12, 1.33743, 1.5, 4.0}) {
                    equal(tree(15, cost, false), tree(15, cost, true));
                }
            }
        }
    }
}

static void dspark() {
    constexpr int k = wide::dspark_k;
    std::mt19937 rng(23);
    for (int vocab : {16, 17, 31, 32, 33, 129, 128000}) {
        for (int n : {5, 7}) {
            std::vector<float> logits(n*vocab, masked);
            for (int i = 0; i < n*vocab; ++i) {
                if (i % vocab < k || rng() % 4 == 0) logits[i] = int(rng()%15) - 7;
            }
            const auto slow = pack(logits.data(), n, vocab, false);
            assert(slow == pack(logits.data(), n, vocab, true));
            for (double cost : {0., 1., 1.1, 1.5}) {
                const auto tree = [&](bool fast) {
                    return build(slow.data(), n + 1, 2*k, k, vocab, 1, 15, cost, true, Settings{fast});
                };
                equal(tree(false), tree(true));
            }
        }
    }
    std::vector<float> logits(67, 0.f);
    for (int i = 16; i < 67; ++i) {
        for (float invalid : {-masked, std::numeric_limits<float>::quiet_NaN()}) {
            logits[i] = invalid;
            try { pack(logits.data(), 1, 67, true); assert(false); }
            catch (const std::runtime_error &) {}
            logits[i] = 0;
        }
    }
}

static void controls() {
    const float lattice[] = {0, 0, 0, 0, 0, 0, 1, 2, 0.77f, 0, 0, 0, 3, 4, 0, 0, 0, 0};
    auto third = [&](double temperature, double decay) {
        return build(lattice, 3, 6, 2, 5, 0, 3, 0, false, Settings{true, temperature, decay}).tokens[2];
    };
    assert(third(1.15, 1.0) == 2);
    assert(third(0.9, 1.0) == 3);
    assert(third(0.9, 0.7) == 2);
    equal(wide::build_tree(lattice, 3, 6, 2, 5, 0, 3),
          build(lattice, 3, 6, 2, 5, 0, 3, 0, false, settings()));
}

int main() {
    dflash();
    dspark();
    controls();
    std::cout << "OK 10368 DFlash2 tree comparisons, sparse DSpark, adaptive widths and shape controls\n";
}
