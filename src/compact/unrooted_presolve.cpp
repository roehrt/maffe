#include "compact/unrooted_presolve.hpp"

#include <array>
#include <map>
#include <ranges>
#include <set>
#include <utility>

namespace maffe::experimental {
namespace {

void remove_leaf(Graph &graph, int leaf) {
    const int p = graph[leaf].front();
    graph[leaf].clear();
    std::erase(graph[p], leaf);
    if (graph[p].size() != 2)
        return; // The last two leaves are adjacent to each other.
    const int a = graph[p][0], b = graph[p][1];
    graph[p].clear();
    std::ranges::replace(graph[a], p, b);
    std::ranges::replace(graph[b], p, a);
}

// Drops isolated vertices and renumbers the remaining leaves in the given order.
Instance renumber(const std::vector<Graph> &trees, const std::vector<std::string> &labels, const std::vector<int> &leaves) {
    Instance result;
    for (int a : leaves)
        result.labels.push_back(labels[a]);
    for (const auto &tree : trees) {
        std::vector<int> ids(tree.size(), -1), order = leaves;
        for (std::size_t v = labels.size(); v < tree.size(); ++v)
            if (!tree[v].empty())
                order.push_back(static_cast<int>(v));
        for (int i = 0; i < static_cast<int>(order.size()); ++i)
            ids[order[i]] = i;
        auto &graph = result.trees.emplace_back(order.size());
        for (std::size_t i = 0; i < order.size(); ++i)
            for (int w : tree[order[i]])
                graph[i].push_back(ids[w]);
    }
    return result;
}

class Presolver {
public:
    Presolver(const Instance &instance, const Budget &budget)
        : budget_(budget), leaves_(static_cast<int>(instance.labels.size())), trees_(instance.trees), alive_(leaves_, true) {}

    Presolved run(const std::vector<std::string> &labels) {
        do {
            budget_.check();
            remove_duplicate_trees();
        } while (merge_cherries() || shorten_chain());
        return finish(labels);
    }

private:
    int parent(const Graph &tree, int leaf) const { return tree[leaf].front(); }

    void remove_duplicate_trees() {
        const int root = static_cast<int>(std::ranges::find(alive_, true) - alive_.begin());
        // Root canonically at one leaf. Intern unordered pairs of child shapes,
        // with disjoint IDs for leaves and branches, to identify repeated
        // topologies independently of rooting and internal vertex numbers.
        std::map<std::pair<int, int>, int> branches;
        std::set<int> seen;
        const int leaves = leaves_; // GCC 14 rejects members in a lambda with explicit this.
        std::erase_if(trees_, [&](const Graph &tree) {
            const auto shape = [&](this auto &&self, int v, int from) -> int {
                if (v < leaves)
                    return v;
                std::array<int, 2> children;
                int j = 0;
                for (int w : tree[v])
                    if (w != from)
                        children[j++] = self(w, v);
                std::ranges::sort(children);
                return branches.emplace(std::pair{children[0], children[1]},
                                        leaves + static_cast<int>(branches.size())).first->second;
            };
            return !seen.insert(tree[root].empty() ? root : shape(parent(tree, root), root)).second;
        });
    }

    // Repeatedly merging common cherries collapses every common pendant subtree
    // S to one leaf. This preserves the optimum for any number of trees: at most
    // one block leaves S, and it can absorb S; if there is none, S is a block.
    bool merge_cherries() {
        bool any = false;
        for (bool changed = true; changed;) {
            changed = false;
            for (int a = 0; a < leaves_; ++a) {
                budget_.check();
                for (int b; alive_[a] && (b = cherry_partner(a)) >= 0; changed = any = true) {
                    remove(b);
                    reductions_.push_back({{a}, {b}, {}});
                }
            }
        }
        return any;
    }

    int cherry_partner(int a) const {
        if (trees_.front()[a].empty())
            return -1;
        const int p = parent(trees_.front(), a);
        if (p < leaves_)
            return p; // Only two leaves remain.
        for (int b : trees_.front()[p])
            if (b < leaves_ && b != a &&
                std::ranges::all_of(trees_, [&](const Graph &tree) { return parent(tree, a) == parent(tree, b); }))
                return b;
        return -1;
    }

    // Consecutive leaves of a chain hang off consecutive vertices of a path in
    // every tree. The first two and the last two may also form a cherry.
    bool is_chain(const std::vector<int> &chain) const {
        const int k = static_cast<int>(chain.size());
        return std::ranges::all_of(trees_, [&](const Graph &tree) {
            for (int j = 0; j + 1 < k; ++j) {
                const int p = parent(tree, chain[j]), q = parent(tree, chain[j + 1]);
                if (p == q ? j > 0 && j + 2 < k : !std::ranges::contains(tree[p], q))
                    return false;
                if (j + 2 < k && p == parent(tree, chain[j + 2]))
                    return false;
            }
            return true;
        });
    }

    bool extend(std::vector<int> &chain) const {
        const auto &tree = trees_.front();
        const int p = parent(tree, chain.back());
        const auto try_neighbours = [&](int v) {
            for (int leaf : tree[v]) {
                if (leaf >= leaves_ || std::ranges::contains(chain, leaf))
                    continue;
                chain.push_back(leaf);
                if (is_chain(chain))
                    return true;
                chain.pop_back();
            }
            return false;
        };
        for (int q : tree[p])
            if (q >= leaves_ && try_neighbours(q))
                return true;
        return try_neighbours(p);
    }

    // With t distinct trees, a common chain can be shortened to max(3, t+1)
    // leaves. Restriction never adds blocks; Presolved::lift gives the converse.
    bool shorten_chain() {
        const std::size_t length = std::max<std::size_t>(3, trees_.size() + 1);
        std::vector<bool> visited(leaves_);
        for (int a = 0; a < leaves_; ++a) {
            budget_.check();
            if (!alive_[a] || visited[a] || trees_.front()[a].empty())
                continue;
            std::vector<int> chain{a};
            while (extend(chain)) {
            }
            std::ranges::reverse(chain);
            while (extend(chain)) {
            }
            for (int v : chain)
                visited[v] = true;
            if (chain.size() <= length)
                continue;
            Reduction reduction;
            for (const auto &tree : trees_)
                reduction.left.push_back(leaves_before(tree, chain));
            // Remove leaves from the interior, just before the last one.
            const auto first = chain.begin() + static_cast<std::ptrdiff_t>(length) - 1;
            reduction.removed.assign(first, chain.end() - 1);
            chain.erase(first, chain.end() - 1);
            reduction.kept = std::move(chain);
            for (int v : reduction.removed)
                remove(v);
            reductions_.push_back(std::move(reduction));
            return true;
        }
        return false;
    }

    std::vector<bool> leaves_before(const Graph &tree, const std::vector<int> &chain) const {
        std::vector<bool> result(leaves_);
        const int p = parent(tree, chain[0]), q = parent(tree, chain[1]);
        if (p == q)
            return result;
        std::vector<std::pair<int, int>> todo;
        for (int v : tree[p])
            if (v != q && v != chain[0])
                todo.emplace_back(v, p);
        while (!todo.empty()) {
            const auto [v, from] = todo.back();
            todo.pop_back();
            if (v < leaves_)
                result[v] = true;
            else
                for (int w : tree[v])
                    if (w != from)
                        todo.emplace_back(w, v);
        }
        return result;
    }

    void remove(int leaf) {
        for (auto &tree : trees_)
            remove_leaf(tree, leaf);
        alive_[leaf] = false;
    }

    Presolved finish(const std::vector<std::string> &labels) {
        std::vector<int> original;
        for (int a = 0; a < leaves_; ++a)
            if (alive_[a])
                original.push_back(a);
        auto instance = renumber(trees_, labels, original);
        return {std::move(instance), std::move(original), std::move(reductions_)};
    }

    const Budget &budget_;
    int leaves_;
    std::vector<Graph> trees_;
    std::vector<bool> alive_;
    std::vector<Reduction> reductions_;
};

void lift_cherry(Blocks &blocks, const Reduction &reduction) {
    for (auto &block : blocks)
        if (std::ranges::contains(block, reduction.kept.front())) {
            block.push_back(reduction.removed.front());
            return;
        }
}

// Let m be the number of kept leaves and t the number of trees, so m >= 3 and
// m > t. A block crosses the chain in a tree if it has leaves on both sides.
void lift_chain(Blocks &blocks, const Reduction &reduction) {
    const auto on_chain = [&](int v) { return std::ranges::contains(reduction.kept, v); };
    const auto crosses = [&](const std::vector<int> &block) {
        return std::ranges::any_of(reduction.left, [&](const auto &left) {
            bool before = false, after = false;
            for (int v : block)
                if (!on_chain(v))
                    (left[v] ? before : after) = true;
            return before && after;
        });
    };
    // Find a block that can absorb the entire chain:
    // - It contains all kept leaves. As m >= 3, these fix the chain's direction.
    // - It crosses and contains two kept leaves. Those fix the direction, so it
    //   crosses in every tree and all other kept leaves are singletons.
    // - It extends beyond the chain, and so does every block meeting the chain.
    //   Then exactly two blocks meet it, one from either side in every tree, and
    //   either one can take the chain from the other.
    int absorbing = -1, extending = -1;
    bool inner = false;
    for (int b = 0; b < static_cast<int>(blocks.size()); ++b) {
        const auto count = static_cast<std::size_t>(std::ranges::count_if(blocks[b], on_chain));
        if (count == reduction.kept.size() || (count >= 2 && crosses(blocks[b])))
            absorbing = b;
        if (count > 0 && count == blocks[b].size())
            inner = true;
        else if (count > 0)
            extending = b;
    }
    if (absorbing < 0 && !inner)
        absorbing = extending;
    for (auto &block : blocks)
        std::erase_if(block, on_chain);
    if (absorbing < 0) {
        // Make the chain a block, and split the blocks crossing it. If a crossing
        // block has a kept leaf, all crossing blocks split the same way: m-1
        // singletons pay for two new blocks. If crossing blocks have none, m
        // singletons pay for the chain and one split per tree. If nothing
        // crosses, a block inside the chain pays for the chain.
        for (const auto &left : reduction.left)
            for (std::size_t b = 0, count = blocks.size(); b < count; ++b) {
                const auto after = std::ranges::stable_partition(blocks[b], [&](int v) { return left[v]; });
                if (after.empty() || after.size() == blocks[b].size())
                    continue;
                std::vector<int> split(after.begin(), after.end());
                blocks[b].erase(after.begin(), after.end());
                blocks.push_back(std::move(split));
            }
        absorbing = static_cast<int>(blocks.size());
        blocks.emplace_back();
    }
    for (const auto &part : {reduction.kept, reduction.removed})
        blocks[absorbing].insert(blocks[absorbing].end(), part.begin(), part.end());
    std::erase_if(blocks, [](const auto &block) { return block.empty(); });
}

} // namespace

Blocks Presolved::lift(Blocks blocks) const {
    for (auto &block : blocks)
        for (int &v : block)
            v = original[v];
    for (const auto &reduction : reductions | std::views::reverse) {
        if (reduction.left.empty())
            lift_cherry(blocks, reduction);
        else
            lift_chain(blocks, reduction);
    }
    for (auto &block : blocks)
        std::ranges::sort(block);
    std::ranges::sort(blocks);
    return blocks;
}

Instance induced_instance(const Instance &instance, const std::vector<int> &leaves) {
    auto trees = instance.trees;
    for (int a = 0; a < static_cast<int>(instance.labels.size()); ++a)
        if (!std::ranges::contains(leaves, a))
            for (auto &tree : trees)
                remove_leaf(tree, a);
    return renumber(trees, instance.labels, leaves);
}

std::vector<int> balanced_common_split(const Instance &instance) {
    const int n = static_cast<int>(instance.labels.size());
    // Represent every split by its side without leaf 0.
    std::set<std::vector<int>> common;
    for (std::size_t i = 0; i < instance.trees.size() && (i == 0 || !common.empty()); ++i) {
        const auto &tree = instance.trees[i];
        std::set<std::vector<int>> splits;
        const auto below = [&](this auto &&self, int v, int from) -> std::vector<int> {
            if (v < n)
                return {v};
            std::vector<int> side;
            for (int w : tree[v])
                if (w != from) {
                    const auto part = self(w, v);
                    side.insert(side.end(), part.begin(), part.end());
                }
            std::ranges::sort(side);
            if (static_cast<int>(side.size()) <= n - 2 && (i == 0 || common.contains(side)))
                splits.insert(side);
            return side;
        };
        if (!tree[0].empty())
            below(tree[0].front(), 0);
        common = std::move(splits);
    }
    std::vector<int> best;
    const auto smaller = [&](const std::vector<int> &side) { return std::min(side.size(), n - side.size()); };
    for (const auto &side : common)
        if (best.empty() || smaller(side) > smaller(best))
            best = side;
    if (2 * best.size() <= static_cast<std::size_t>(n))
        return best;
    std::vector<int> complement;
    for (int v = 0; v < n; ++v)
        if (!std::ranges::contains(best, v))
            complement.push_back(v);
    return complement;
}

Presolved presolve(const Instance &instance, const Budget &budget) {
    return Presolver(instance, budget).run(instance.labels);
}

} // namespace maffe::experimental
