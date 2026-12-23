// Random two-forest instances (rooted binary trees related by SPR moves, with
// random cut edges) shared by the randomized reduction tests.
#pragma once

#include "maffe/common.hpp"

#include <array>
#include <optional>
#include <numeric>
#include <random>
#include <vector>

namespace test_instances {

using maffe::EdgeState;
using maffe::Tree;

struct RawTree {
    std::vector<int> parent;
    std::vector<std::array<int, 2>> children;
    int root = -1;
};

inline RawTree random_tree(const int n, std::mt19937 &random) {
    RawTree tree{
        .parent = std::vector<int>(2 * n - 1, -1),
        .children = std::vector<std::array<int, 2>>(2 * n - 1, {-1, -1}),
    };
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    int next = n;
    while (active.size() > 1) {
        std::uniform_int_distribution<int> pick(0, static_cast<int>(active.size()) - 1);
        const int a = pick(random);
        const int left = active[a];
        active.erase(active.begin() + a);
        std::uniform_int_distribution<int> pick2(0, static_cast<int>(active.size()) - 1);
        const int b = pick2(random);
        const int right = active[b];
        active[b] = next;
        tree.children[next] = {left, right};
        tree.parent[left] = next;
        tree.parent[right] = next;
        ++next;
    }
    tree.root = active.front();
    return tree;
}

inline bool in_subtree(const RawTree &tree, int v, const int ancestor) {
    for (; v >= 0; v = tree.parent[v]) {
        if (v == ancestor)
            return true;
    }
    return false;
}

// Rooted SPR: prune the subtree at x and regraft it onto a random edge (or above the root).
inline void random_spr(RawTree &tree, std::mt19937 &random) {
    const int vertices = static_cast<int>(tree.parent.size());
    std::uniform_int_distribution<int> pick(0, vertices - 1);
    int x = pick(random);
    if (x == tree.root)
        return;
    const int p = tree.parent[x];
    const int sibling = tree.children[p][0] == x ? tree.children[p][1] : tree.children[p][0];
    const int grand = tree.parent[p];
    // Remove p: sibling takes its place.
    tree.parent[sibling] = grand;
    if (grand >= 0) {
        auto &gc = tree.children[grand];
        (gc[0] == p ? gc[0] : gc[1]) = sibling;
    } else {
        tree.root = sibling;
    }
    std::vector<int> targets;
    for (int v = 0; v < vertices; ++v) {
        if (v != p && !in_subtree(tree, v, x) && (tree.parent[v] >= 0 || v == tree.root))
            targets.push_back(v);
    }
    std::uniform_int_distribution<int> pick_target(0, static_cast<int>(targets.size()) - 1);
    const int target = targets[pick_target(random)];
    const int above = tree.parent[target];
    tree.parent[p] = above;
    if (above >= 0) {
        auto &ac = tree.children[above];
        (ac[0] == target ? ac[0] : ac[1]) = p;
    } else {
        tree.root = p;
    }
    tree.children[p] = {target, x};
    tree.parent[target] = p;
    tree.parent[x] = p;
}

// Renumber internal vertices in post-order (root last), as maffe expects.
inline Tree to_tree(const RawTree &raw, const int n) {
    std::vector<int> id(raw.parent.size(), -1);
    int next = n;
    const auto visit = [&](this auto &&self, const int v) -> void {
        if (v < n) {
            id[v] = v;
            return;
        }
        self(raw.children[v][0]);
        self(raw.children[v][1]);
        id[v] = next++;
    };
    visit(raw.root);
    Tree tree{
        .parent = std::vector<int>(raw.parent.size(), -1),
        .edge_state = std::vector<EdgeState>(raw.parent.size(), EdgeState::UNKNOWN),
    };
    for (int v = 0; v < static_cast<int>(raw.parent.size()); ++v)
        tree.parent[id[v]] = raw.parent[v] >= 0 ? id[raw.parent[v]] : -1;
    return tree;
}

// Every component (piece reachable via uncut edges) must contain a leaf.
inline bool every_piece_has_a_leaf(const Tree &tree) {
    std::vector<int> leaves_below(tree.vertices(), 0);
    for (int v = 0; v < tree.vertices(); ++v) {
        if (v < tree.leaves())
            ++leaves_below[v];
        if (tree.parent[v] >= 0 && tree.edge_state[v] != EdgeState::CUT)
            leaves_below[tree.parent[v]] += leaves_below[v];
    }
    for (int v = 0; v < tree.vertices(); ++v) {
        const bool piece_root = tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT;
        if (piece_root && leaves_below[v] == 0)
            return false;
    }
    return true;
}

// Two forests on n leaves: a random tree, a copy changed by a few SPR moves,
// and random cut edges. Empty if a forest gets a piece without leaves.
inline std::optional<maffe::AnnotatedInstance> random_instance(std::mt19937 &random, const int min_leaves, const int max_leaves) {
    const int n = std::uniform_int_distribution<int>(min_leaves, max_leaves)(random);
    RawTree first = random_tree(n, random);
    RawTree second = first;
    const int moves = std::uniform_int_distribution<int>(0, 1 + n / 2)(random);
    for (int i = 0; i < moves; ++i)
        random_spr(second, random);
    maffe::AnnotatedInstance instance{.trees = {to_tree(first, n), to_tree(second, n)}};
    const double cut_probability = std::uniform_real_distribution<double>(0.0, 0.35)(random);
    for (Tree &tree : instance.trees) {
        for (int v = 0; v < tree.vertices(); ++v) {
            if (tree.parent[v] >= 0 && std::bernoulli_distribution(cut_probability)(random))
                tree.edge_state[v] = EdgeState::CUT;
        }
    }
    if (!every_piece_has_a_leaf(instance.trees[0]) || !every_piece_has_a_leaf(instance.trees[1]))
        return std::nullopt;
    return instance;
}

} // namespace test_instances
