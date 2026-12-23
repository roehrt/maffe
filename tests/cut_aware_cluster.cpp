// Randomized check of the generalized (cut-aware) cluster search against a
// brute-force enumeration of all edge pairs on small two-forest instances.
#include "reductions/detail/cut_aware_cluster.hpp"
#include "util/union_find.hpp"
#include "random_forests.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <format>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using maffe::EdgeState;
using maffe::Tree;
using namespace test_instances;

// Leaves grouped by piece of the forest after additionally removing `removed`.
void join_pieces(const Tree &tree, const int removed, maffe::UnionFind &uf, std::vector<int> &top) {
    const int vertices = tree.vertices();
    // Leaves below each vertex join at their highest reachable vertex (children precede parents).
    top.assign(vertices, -1);
    for (int v = vertices - 1; v >= 0; --v) {
        const bool piece_root = tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT || v == removed;
        top[v] = piece_root ? v : top[tree.parent[v]];
    }
    std::vector<int> first_leaf(vertices, -1);
    for (int leaf = 0; leaf < tree.leaves(); ++leaf) {
        int &first = first_leaf[top[leaf]];
        if (first < 0)
            first = leaf;
        else
            uf.join(first, leaf);
    }
}

std::vector<int> removable_edges(const Tree &tree) {
    std::vector<int> edges = {-1};
    for (int v = 0; v < tree.vertices(); ++v) {
        if (tree.parent[v] >= 0 && tree.edge_state[v] != EdgeState::CUT)
            edges.push_back(v);
    }
    return edges;
}

bool separable(const Tree &tree, const std::vector<char> &in_x) {
    std::vector<int> top;
    for (const int e : removable_edges(tree)) {
        maffe::UnionFind uf(tree.leaves());
        join_pieces(tree, e, uf, top);
        bool ok = true;
        for (int leaf = 0; leaf < tree.leaves() && ok; ++leaf)
            ok = in_x[leaf] == in_x[uf.find(leaf)];
        if (ok)
            return true;
    }
    return false;
}

struct BruteForce {
    bool exists = false;
    std::string witness;
    int smallest_side = -1; // smallest min(|X|, n - |X|) over all clusters
};

BruteForce brute_force(const maffe::AnnotatedInstance &instance) {
    const int n = instance.trees[0].leaves();
    BruteForce result;
    std::vector<int> top;
    for (const int e0 : removable_edges(instance.trees[0])) {
        for (const int e1 : removable_edges(instance.trees[1])) {
            maffe::UnionFind uf(n);
            join_pieces(instance.trees[0], e0, uf, top);
            join_pieces(instance.trees[1], e1, uf, top);
            std::vector<int> sizes;
            std::vector<int> size_of(n, 0);
            for (int leaf = 0; leaf < n; ++leaf)
                ++size_of[uf.find(leaf)];
            for (int leaf = 0; leaf < n; ++leaf) {
                if (size_of[leaf] > 0)
                    sizes.push_back(size_of[leaf]);
            }
            // Achievable cluster sizes: subset sums of class sizes.
            std::vector<char> reachable(n + 1, 0);
            reachable[0] = 1;
            for (const int size : sizes) {
                for (int s = n; s >= size; --s)
                    reachable[s] = reachable[s] || reachable[s - size];
            }
            for (int s = 2; s <= n - 2; ++s) {
                if (!reachable[s])
                    continue;
                if (!result.exists)
                    result.witness = std::format("e0={} e1={} classes={}", e0, e1, sizes.size());
                result.exists = true;
                const int side = std::min(s, n - s);
                if (result.smallest_side < 0 || side < result.smallest_side)
                    result.smallest_side = side;
            }
        }
    }
    return result;
}

void require(const bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_cluster(const maffe::AnnotatedInstance &instance, const maffe::detail::CutAwareCluster &cluster) {
    const int n = instance.trees[0].leaves();
    const int size = static_cast<int>(cluster.leaves.size());
    require(size >= 2 && size <= n - 2, "cluster size out of range");
    std::vector<char> in_x(n, 0);
    for (const int leaf : cluster.leaves)
        in_x[leaf] = 1;
    require(separable(instance.trees[0], in_x), "cluster not separable in the first forest");
    require(separable(instance.trees[1], in_x), "cluster not separable in the second forest");
}

} // namespace

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937 random(20261223);
    int with_cluster = 0;
    int missed = 0;
    int not_smallest = 0;
    for (int round = 0; round < rounds; ++round) {
        const auto generated = random_instance(random, 4, 13);
        if (!generated.has_value())
            continue;
        const maffe::AnnotatedInstance &instance = *generated;
        const int n = instance.trees[0].leaves();

        const BruteForce truth = brute_force(instance);
        const auto found = maffe::detail::find_cut_aware_cluster(instance);
        if (found.has_value()) {
            check_cluster(instance, *found);
            require(2 * found->leaves.size() <= static_cast<std::size_t>(n), "cluster is not the smaller side");
        }
        const int max_leaves = std::uniform_int_distribution<int>(2, n)(random);
        const auto batch = maffe::detail::find_independent_small_clusters(instance, max_leaves);
        std::vector<char> claimed(n, 0);
        for (const auto &cluster : batch) {
            check_cluster(instance, cluster);
            require(static_cast<int>(cluster.leaves.size()) <= max_leaves, "batch cluster too large");
            for (const int leaf : cluster.leaves) {
                require(claimed[leaf] == 0, "batch clusters overlap");
                claimed[leaf] = 1;
            }
        }
        require(std::ranges::find(claimed, 0) != claimed.end(), "batch covers all leaves");
        require(batch.empty() || found.has_value(), "batch found a cluster the search missed");
        if (found.has_value() && static_cast<int>(found->leaves.size()) <= max_leaves)
            require(!batch.empty(), "batch is empty although a small cluster exists");
        require(!found.has_value() || truth.exists, "found a cluster where none exists");
        if (found.has_value() != truth.exists) {
            ++missed;
            if (std::getenv("SHOW_MISSES") != nullptr) {
                for (const Tree &tree : instance.trees) {
                    for (int v = 0; v < tree.vertices(); ++v)
                        std::cerr << std::format("{}:{}{} ", v, tree.parent[v], tree.edge_state[v] == EdgeState::CUT ? "x" : "");
                    std::cerr << "\n";
                }
                std::cerr << truth.witness << "\n";
            }
            continue;
        }
        if (!truth.exists)
            continue;
        ++with_cluster;
        const int found_side = std::min<int>(found->leaves.size(), n - static_cast<int>(found->leaves.size()));
        if (found_side != truth.smallest_side) {
            ++not_smallest;
            if (std::getenv("SHOW_MISSES") != nullptr)
                std::cerr << std::format("n={} found={} smallest={}\n", n, found_side, truth.smallest_side);
        }
    }
    std::cout << std::format(
        "instances with a cluster: {}; missed: {}; not smallest: {}\n",
        with_cluster + missed, missed, not_smallest);
    return missed == 0 && not_smallest == 0 ? 0 : 1;
}
