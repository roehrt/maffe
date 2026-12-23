// Randomized check of cut propagation against a naive implementation of the
// rule: repeatedly cut every uncut edge whose two sides (within its component)
// share no leaf class, where a class is a set of leaves in the same component
// of every forest. The result must have the same components and, restricted to
// each component, the same topology as the original forest.
#include "maffe/common.hpp"
#include "reductions/reductions.hpp"
#include "random_forests.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using maffe::AnnotatedInstance;
using maffe::EdgeState;
using maffe::Tree;

// Top of the piece of every vertex.
std::vector<int> piece_of(const Tree &tree) {
    std::vector<int> piece(tree.vertices());
    for (int v = tree.vertices() - 1; v >= 0; --v)
        piece[v] = tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT ? v : piece[tree.parent[v]];
    return piece;
}

bool below(const Tree &tree, int v, const int ancestor) {
    while (true) {
        if (v == ancestor)
            return true;
        if (tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT)
            return false;
        v = tree.parent[v];
    }
}

AnnotatedInstance naive_propagation(AnnotatedInstance instance) {
    const int n = instance.trees[0].leaves();
    while (true) {
        std::vector<std::vector<int>> pieces;
        for (const Tree &tree : instance.trees)
            pieces.push_back(piece_of(tree));
        std::map<std::vector<int>, int> class_ids;
        std::vector<int> cls(n);
        for (int leaf = 0; leaf < n; ++leaf) {
            std::vector<int> key;
            for (const auto &piece : pieces)
                key.push_back(piece[leaf]);
            cls[leaf] = class_ids.try_emplace(key, static_cast<int>(class_ids.size())).first->second;
        }
        std::vector<std::pair<int, int>> cuts;
        for (int t = 0; t < static_cast<int>(instance.trees.size()); ++t) {
            const Tree &tree = instance.trees[t];
            for (int v = 0; v < tree.vertices(); ++v) {
                if (tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT)
                    continue;
                std::set<int> inside, outside;
                for (int leaf = 0; leaf < n; ++leaf) {
                    if (pieces[t][leaf] != pieces[t][v])
                        continue;
                    (below(tree, leaf, v) ? inside : outside).insert(cls[leaf]);
                }
                if (std::ranges::none_of(inside, [&](const int c) { return outside.contains(c); }))
                    cuts.emplace_back(t, v);
            }
        }
        if (cuts.empty())
            return instance;
        for (const auto [t, v] : cuts)
            instance.trees[t].edge_state[v] = EdgeState::CUT;
    }
}

// Leaf sets of the pieces that contain leaves.
std::set<std::vector<int>> piece_leaf_sets(const Tree &tree) {
    const std::vector<int> piece = piece_of(tree);
    std::map<int, std::vector<int>> sets;
    for (int leaf = 0; leaf < tree.leaves(); ++leaf)
        sets[piece[leaf]].push_back(leaf);
    std::set<std::vector<int>> result;
    for (auto &[top, leaves] : sets)
        result.insert(leaves);
    return result;
}

// Canonical topology of the tree restricted to `leaves` (ignoring cut states).
std::string shape(const Tree &tree, const std::vector<int> &leaves) {
    std::vector<std::vector<int>> children(tree.vertices());
    for (int v = 0; v < tree.vertices(); ++v) {
        if (tree.parent[v] >= 0)
            children[tree.parent[v]].push_back(v);
    }
    std::vector<char> keep(tree.leaves(), 0);
    for (const int leaf : leaves)
        keep[leaf] = 1;
    const auto rec = [&](this auto &&self, const int v) -> std::string {
        if (v < tree.leaves())
            return keep[v] ? std::to_string(v) : std::string();
        std::vector<std::string> parts;
        for (const int child : children[v]) {
            if (std::string part = self(child); !part.empty())
                parts.push_back(std::move(part));
        }
        if (parts.size() < 2)
            return parts.empty() ? std::string() : parts.front();
        std::ranges::sort(parts);
        return "(" + parts[0] + "," + parts[1] + ")";
    };
    return rec(tree.vertices() - 1);
}

void require(const bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

} // namespace

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937 random(20261224);
    int checked = 0;
    int changed = 0;
    for (int round = 0; round < rounds; ++round) {
        const auto generated = test_instances::random_instance(random, 4, 20);
        if (!generated.has_value())
            continue;
        const AnnotatedInstance &instance = *generated;
        ++checked;
        const AnnotatedInstance expected = naive_propagation(instance);
        const std::optional<maffe::Reduced> reduced = maffe::try_cut_propagation(instance);
        const AnnotatedInstance &actual = reduced.has_value() ? reduced->instance : instance;
        changed += reduced.has_value() ? 1 : 0;
        for (int t = 0; t < 2; ++t) {
            const Tree &tree = actual.trees[t];
            require(tree.vertices() == instance.trees[t].vertices(), "vertex count changed");
            require(test_instances::every_piece_has_a_leaf(tree), "propagation left a piece without leaves");
            const auto pieces = piece_leaf_sets(tree);
            require(pieces == piece_leaf_sets(expected.trees[t]), std::format("components differ from the naive rule (round {})", round));
            for (const auto &leaves : pieces)
                require(shape(tree, leaves) == shape(instance.trees[t], leaves), "propagation changed a topology");
        }
    }
    std::cout << std::format("instances: {}; changed by propagation: {}\n", checked, changed);
    return 0;
}
