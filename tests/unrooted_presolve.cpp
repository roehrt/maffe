// Compares the unrooted presolve, block packing, and split rule with brute force
// on small random instances, and checks that arbitrary agreement forests lift
// without gaining blocks.
#include "compact/unrooted_blocks.hpp"
#include "compact/unrooted_model.hpp"
#include "compact/unrooted_presolve.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>

using namespace maffe::experimental;
using Mask = std::uint32_t;

namespace {

std::mt19937 rng(1);
int random(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

// Hangs `leaf` off the middle of edge {u, v}; returns the new vertex.
int attach(Graph &tree, int leaf, int u, int v) {
    const int p = static_cast<int>(tree.size());
    tree.push_back({u, v, leaf});
    std::ranges::replace(tree[u], v, p);
    std::ranges::replace(tree[v], u, p);
    tree[leaf] = {p};
    return p;
}

// A random tree on the first `others` leaves, with the remaining leaves as a
// chain on a random edge.
Graph random_tree(int others, int leaves) {
    Graph tree(leaves);
    tree[0] = {1};
    tree[1] = {0};
    const auto random_edge = [&] {
        std::vector<std::pair<int, int>> edges;
        for (int v = 0; v < static_cast<int>(tree.size()); ++v)
            for (int w : tree[v])
                edges.emplace_back(v, w);
        return edges[random(static_cast<int>(edges.size()))];
    };
    for (int a = 2; a < others; ++a) {
        const auto [u, v] = random_edge();
        attach(tree, a, u, v);
    }
    auto [u, v] = random_edge();
    for (int a = others; a < leaves; ++a)
        u = attach(tree, a, u, v);
    return tree;
}

class Checker {
public:
    explicit Checker(const Instance &instance) : leaves_(static_cast<int>(instance.labels.size())) {
        for (const auto &tree : instance.trees) {
            auto &vertices = trees_.emplace_back();
            for (int v = 0; v < static_cast<int>(tree.size()); ++v) {
                auto &sides = vertices.emplace_back();
                if (v < leaves_)
                    sides.push_back(Mask{1} << v);
                for (int w : tree[v])
                    sides.push_back(side(tree, w, v));
            }
        }
    }
    bool agreement(Mask block) {
        const auto [it, inserted] = agreement_.try_emplace(block);
        if (inserted) {
            std::set<std::set<Mask>> topologies;
            for (const auto &tree : trees_) {
                std::set<Mask> splits;
                for (const auto &sides : tree)
                    for (Mask s : sides)
                        if ((s & block) != 0 && (~s & block) != 0)
                            splits.insert(s & block);
                topologies.insert(std::move(splits));
            }
            it->second = topologies.size() == 1;
        }
        return it->second;
    }
    bool disjoint(Mask a, Mask b) const {
        const auto uses = [](const std::vector<Mask> &sides, Mask block) {
            return std::ranges::count_if(sides, [&](Mask s) { return (s & block) != 0; }) >= 2;
        };
        for (const auto &tree : trees_)
            for (const auto &sides : tree)
                if (uses(sides, a) && uses(sides, b))
                    return false;
        return true;
    }
    bool forest(const std::vector<Mask> &blocks) {
        Mask all = 0;
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i] == 0 || (all & blocks[i]) != 0 || !agreement(blocks[i]))
                return false;
            all |= blocks[i];
            for (std::size_t j = 0; j < i; ++j)
                if (!disjoint(blocks[i], blocks[j]))
                    return false;
        }
        return all == (Mask{1} << leaves_) - 1;
    }
    int optimum() {
        best_ = leaves_;
        std::vector<Mask> blocks;
        search((Mask{1} << leaves_) - 1, blocks);
        return best_;
    }

private:
    int leaves_, best_ = 0;
    std::vector<std::vector<std::vector<Mask>>> trees_; // Leaves on each side of each vertex.
    std::map<Mask, bool> agreement_;

    Mask side(const Graph &tree, int v, int from) const {
        Mask result = v < leaves_ ? Mask{1} << v : 0;
        for (int w : tree[v])
            if (w != from)
                result |= side(tree, w, v);
        return result;
    }
    void search(Mask rest, std::vector<Mask> &blocks) {
        if (rest == 0) {
            best_ = std::min(best_, static_cast<int>(blocks.size()));
            return;
        }
        if (static_cast<int>(blocks.size()) + 1 >= best_)
            return;
        const Mask low = rest & -rest, others = rest ^ low;
        for (Mask sub = others;; sub = (sub - 1) & others) {
            const Mask block = low | sub;
            if (agreement(block) && std::ranges::all_of(blocks, [&](Mask b) { return disjoint(b, block); })) {
                blocks.push_back(block);
                search(rest ^ block, blocks);
                blocks.pop_back();
            }
            if (sub == 0)
                break;
        }
    }
};

std::vector<Mask> random_forest(Checker &checker, int leaves) {
    std::vector<Mask> blocks;
    for (int a = 0; a < leaves; ++a)
        blocks.push_back(Mask{1} << a);
    for (int step = random(4 * leaves); step > 0 && blocks.size() > 1; --step) {
        const int i = random(static_cast<int>(blocks.size())), j = random(static_cast<int>(blocks.size()));
        if (i == j)
            continue;
        auto merged = blocks;
        merged[i] |= merged[j];
        merged.erase(merged.begin() + j);
        if (checker.forest(merged))
            blocks = std::move(merged);
    }
    return blocks;
}

int packing_optimum(const Instance &instance, const Budget &budget) {
    const auto packing = pack_blocks(instance, build(instance, budget), budget);
    require(packing.has_value(), "too many blocks");
    const int size = static_cast<int>(packing->blocks.size());
    std::vector<std::set<int>> conflicts(size);
    for (const auto &capacity : packing->capacities)
        for (int b : capacity)
            conflicts[b].insert(capacity.begin(), capacity.end());
    int best = 0;
    const auto search = [&](this auto &&self, const std::vector<int> &rest, int saved) -> void {
        best = std::max(best, saved);
        for (std::size_t i = 0; i < rest.size(); ++i) {
            std::vector<int> next;
            for (std::size_t j = i + 1; j < rest.size(); ++j)
                if (!conflicts[rest[i]].contains(rest[j]))
                    next.push_back(rest[j]);
            self(next, saved + static_cast<int>(packing->blocks[rest[i]].size()) - 1);
        }
    };
    std::vector<int> all(size);
    std::ranges::iota(all, 0);
    search(all, 0);
    return static_cast<int>(instance.labels.size()) - best;
}

// The rule used by the solver to combine both sides of a common split.
int split_optimum(const Instance &instance, const std::vector<int> &small) {
    std::vector<int> large;
    for (int v = 0; v < static_cast<int>(instance.labels.size()); ++v)
        if (!std::ranges::contains(small, v))
            large.push_back(v);
    const auto optimum = [&](std::vector<int> leaves, std::optional<int> extra = std::nullopt) {
        if (extra)
            leaves.push_back(*extra);
        return Checker(induced_instance(instance, leaves)).optimum();
    };
    const int alone = optimum(small);
    if (optimum(small, large.front()) == alone)
        return alone + optimum(large, small.front()) - 1;
    return alone + optimum(large);
}

} // namespace

int main() {
    const Budget budget(Clock::now(), std::nullopt);
    int cherries = 0, chains = 0, splits = 0;
    for (int round = 0; round < 3000; ++round) {
        const int trees = 2 + random(3), others = 2 + random(4);
        const int leaves = others + random(trees == 2 ? 6 : trees + 3);
        Instance instance;
        for (int a = 0; a < leaves; ++a)
            instance.labels.push_back(std::to_string(a));
        for (int i = 0; i < trees; ++i)
            instance.trees.push_back(random_tree(others, leaves));
        const auto presolved = presolve(instance, budget);
        for (const auto &reduction : presolved.reductions)
            ++(reduction.left.empty() ? cherries : chains);
        Checker before(instance), after(presolved.instance);
        if (leaves <= 9) {
            const int optimum = before.optimum();
            require(after.optimum() == optimum, "presolve changed the optimum");
            if (leaves >= 3)
                require(packing_optimum(instance, budget) == optimum, "block packing changed the optimum");
            if (const auto small = balanced_common_split(instance); !small.empty()) {
                ++splits;
                require(2 * static_cast<int>(small.size()) <= leaves, "split side is not the smaller one");
                require(split_optimum(instance, small) == optimum, "split rule is wrong");
            }
        }
        for (int repeat = 0; repeat < 20; ++repeat) {
            const auto forest = random_forest(after, static_cast<int>(presolved.original.size()));
            Blocks blocks;
            for (Mask mask : forest) {
                auto &block = blocks.emplace_back();
                for (int a = 0; a < leaves; ++a)
                    if (mask >> a & 1)
                        block.push_back(a);
            }
            std::vector<Mask> lifted;
            for (const auto &block : presolved.lift(blocks)) {
                Mask mask = 0;
                for (int v : block)
                    mask |= Mask{1} << v;
                lifted.push_back(mask);
            }
            require(before.forest(lifted), "lifted forest is invalid");
            require(lifted.size() <= forest.size(), "lifting added blocks");
        }
    }
    require(cherries > 0 && chains > 0 && splits > 0, "reductions were not exercised");
    std::cout << "cherries=" << cherries << " chains=" << chains << " splits=" << splits << '\n';
}
