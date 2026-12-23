#include "maffe/common.hpp"
#include "reductions/reductions.hpp"
#include "util/tree_ops.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace maffe {
namespace {

struct ThreeTwoCandidate {
    int cut_tree = -1;
    int a = -1;
    int b = -1;
    int cut_edge = -1;
    int subtree = 0;
};

[[nodiscard]] bool valid_tree_count(const AnnotatedInstance& instance) {
    return instance.trees.size() == 2 && instance.trees.front().leaves() >= 3;
}

// The uncut children, their leaf counts and the cherries of a forest, kept up
// to date while edges are cut.
class ForestState {
public:
    explicit ForestState(const Tree& tree)
        : tree_(tree), children_(detail::tree_children(tree)), leaf_count_(detail::subtree_leaf_counts(tree, children_)) {
        for (int node = tree.leaves(); node < tree.vertices(); ++node) {
            if (is_cherry(node))
                cherries_.push_back(node);
        }
    }

    // Parents of cherries. Cutting edges only ever removes some.
    [[nodiscard]] const std::vector<int>& cherries() const { return cherries_; }
    [[nodiscard]] const std::array<int, 2>& children(const int node) const { return children_[node]; }
    [[nodiscard]] int leaf_count(const int node) const { return leaf_count_[node]; }

    // The subtree hanging off the path between leaves a and b if there is
    // exactly one. Both ends walk up to their common ancestor; parents have
    // larger ids than their children, so the smaller end is always below it.
    [[nodiscard]] std::optional<int> unique_hanging_subtree(int a, int b) const {
        // The last step of each end into the common ancestor passes the other
        // end's branch, so exactly three siblings are passed in total.
        int passed = 0;
        int siblings = 0; // xor of the passed siblings
        while (a != b) {
            if (a > b)
                std::swap(a, b);
            const int parent = tree_.parent[a];
            if (parent < 0 || tree_.edge_state[a] == EdgeState::CUT)
                return std::nullopt;
            if (const int sibling = detail::other_child(children_, parent, a); sibling >= 0) {
                if (++passed > 3)
                    return std::nullopt;
                siblings ^= sibling;
            }
            a = parent;
        }
        if (passed != 3)
            return std::nullopt;
        const auto [left, right] = children_[a];
        return siblings ^ left ^ right;
    }

    void cut(const int edge) {
        const int removed = leaf_count_[edge];
        const int parent = tree_.parent[edge];
        children_[parent] = {detail::other_child(children_, parent, edge), -1};
        for (int node = parent;; node = tree_.parent[node]) {
            leaf_count_[node] -= removed;
            if (tree_.parent[node] < 0 || tree_.edge_state[node] == EdgeState::CUT)
                break;
        }
        tree_.edge_state[edge] = EdgeState::CUT;
        std::erase_if(cherries_, [&](const int node) { return !is_cherry(node); });
    }

    [[nodiscard]] Tree take_tree() { return std::move(tree_); }

private:
    [[nodiscard]] bool is_cherry(const int node) const {
        const auto [left, right] = children_[node];
        return left >= 0 && right >= 0 && left < tree_.leaves() && right < tree_.leaves();
    }

    Tree tree_;
    std::vector<std::array<int, 2>> children_;
    std::vector<int> leaf_count_;
    std::vector<int> cherries_;
};

[[nodiscard]] std::optional<ThreeTwoCandidate> find_best_three_two_candidate(const std::array<ForestState, 2>& forests) {
    std::optional<ThreeTwoCandidate> best;
    for (int cherry_tree = 0; cherry_tree < 2; ++cherry_tree) {
        const int other_tree = cherry_tree ^ 1;
        for (const int node : forests[cherry_tree].cherries()) {
            const auto [a, b] = std::minmax({forests[cherry_tree].children(node)[0], forests[cherry_tree].children(node)[1]});
            const auto hanging = forests[other_tree].unique_hanging_subtree(a, b);
            if (!hanging)
                continue;

            const ThreeTwoCandidate candidate{
                .cut_tree = other_tree,
                .a = a,
                .b = b,
                .cut_edge = *hanging,
                .subtree = forests[other_tree].leaf_count(*hanging),
            };
            if (!best || std::tie(best->subtree, best->cut_tree, best->cut_edge, best->a, best->b) <
                std::tie(candidate.subtree, candidate.cut_tree, candidate.cut_edge, candidate.a, candidate.b))
                best = candidate;
        }
    }
    return best;
}

} // namespace

std::optional<Reduced> try_three_two_reduction(const AnnotatedInstance& instance) {
    if (!valid_tree_count(instance))
        return std::nullopt;

    std::array forests{ForestState(instance.trees[0]), ForestState(instance.trees[1])};
    int reductions = 0;
    while (const auto candidate = find_best_three_two_candidate(forests)) {
        forests[candidate->cut_tree].cut(candidate->cut_edge);
        ++reductions;
    }
    if (reductions == 0)
        return std::nullopt;

    return Reduced{
        .instance = {.trees = {forests[0].take_tree(), forests[1].take_tree()}},
        .lift = [](Result result) { return result; },
        .reduction_count = reductions,
    };
}

} // namespace maffe
