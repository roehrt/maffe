// Cut propagation: every block of an agreement forest lies in a single
// component of every forest. A block can therefore only use the edge above a
// node v if some component class (leaves in the same component of every
// forest) has leaves both below v and elsewhere in v's component. Edges that
// no class crosses are cut; cutting splits components and can make further
// edges uncrossable, so this repeats until nothing changes.
#include "reductions/reductions.hpp"

#include "maffe/common.hpp"
#include "util/tree_ops.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maffe {
namespace {

using detail::CutHandling;
using detail::tree_children;

// Component (piece connected by uncut edges) of every vertex.
[[nodiscard]] std::vector<int> component_of_vertex(const Tree &tree) {
    std::vector<int> component(tree.vertices(), -1);
    int next = 0;
    // Parents have larger ids than their children, so walking down from the
    // root assigns every vertex after its parent.
    for (int v = tree.vertices() - 1; v >= 0; --v) {
        const bool piece_root = tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT;
        component[v] = piece_root ? next++ : component[tree.parent[v]];
    }
    return component;
}

// Leaves that share a component in every forest get the same class.
[[nodiscard]] std::vector<int> component_classes(const AnnotatedInstance &instance) {
    const int leaves = instance.trees.front().leaves();
    std::vector<int> cls(leaves, 0);
    for (const Tree &tree : instance.trees) {
        const std::vector<int> component = component_of_vertex(tree);
        std::unordered_map<std::uint64_t, int> ids;
        ids.reserve(2 * static_cast<std::size_t>(leaves));
        for (int leaf = 0; leaf < leaves; ++leaf) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(cls[leaf]) << 32) | static_cast<std::uint32_t>(component[leaf]);
            cls[leaf] = ids.try_emplace(key, static_cast<int>(ids.size())).first->second;
        }
    }
    return cls;
}

// Marks the edges above nodes that no class crosses: for every node v,
// (#classes with a leaf below v) - (#classes with all leaves below v) is the
// number of classes crossing the edge above v. The first count is the subtree
// sum of +1 per leaf and -1 per LCA of consecutive leaves of a class in DFS
// order, the second the subtree sum of +1 at the LCA of each class.
[[nodiscard]] std::vector<int> uncrossed_edges(const Tree &tree, const std::vector<int> &cls, const int classes) {
    const int vertices = tree.vertices();
    const int leaves = tree.leaves();
    const auto children = tree_children(tree, CutHandling::INCLUDE_CUT);

    // DFS order of the leaves, depths and binary lifting for LCAs (on the
    // whole tree: leaves of one class share a component, so their LCA lies in it).
    std::vector<int> depth(vertices, 0);
    for (int v = vertices - 2; v >= 0; --v)
        depth[v] = depth[tree.parent[v]] + 1;
    const int levels = std::max(1, std::bit_width(static_cast<unsigned>(vertices)));
    std::vector<std::vector<int>> up(levels, std::vector<int>(vertices));
    for (int v = 0; v < vertices; ++v)
        up[0][v] = tree.parent[v] < 0 ? v : tree.parent[v];
    for (int k = 1; k < levels; ++k) {
        for (int v = 0; v < vertices; ++v)
            up[k][v] = up[k - 1][up[k - 1][v]];
    }
    const auto lca = [&](int a, int b) {
        if (depth[a] < depth[b])
            std::swap(a, b);
        for (int k = levels - 1; k >= 0; --k) {
            if (depth[a] - (1 << k) >= depth[b])
                a = up[k][a];
        }
        if (a == b)
            return a;
        for (int k = levels - 1; k >= 0; --k) {
            if (up[k][a] != up[k][b]) {
                a = up[k][a];
                b = up[k][b];
            }
        }
        return tree.parent[a];
    };

    std::vector<int> leaf_order;
    leaf_order.reserve(leaves);
    std::vector<int> stack{tree.root()};
    while (!stack.empty()) {
        const int v = stack.back();
        stack.pop_back();
        if (v < leaves) {
            leaf_order.push_back(v);
            continue;
        }
        stack.push_back(children[v][1]);
        stack.push_back(children[v][0]);
    }

    std::vector<int> crossing(vertices, 0);
    std::vector<int> last(classes, -1);
    std::vector<int> first(classes, -1);
    for (const int leaf : leaf_order) {
        const int c = cls[leaf];
        ++crossing[leaf];
        if (last[c] >= 0)
            --crossing[lca(last[c], leaf)];
        else
            first[c] = leaf;
        last[c] = leaf;
    }
    for (int c = 0; c < classes; ++c)
        --crossing[lca(first[c], last[c])];

    // Subtree sums within components (children precede parents). Only edges
    // with leaves of the component on both sides count: the others (above a
    // component's top or above a leafless part) separate nothing.
    const std::vector<int> component = component_of_vertex(tree);
    std::vector<int> component_leaves(vertices, 0);
    for (int leaf = 0; leaf < leaves; ++leaf)
        ++component_leaves[component[leaf]];
    std::vector<int> leaves_below(vertices, 0);
    std::vector<int> uncrossed;
    for (int v = 0; v < vertices; ++v) {
        if (v < leaves)
            leaves_below[v] = 1;
        const int parent = tree.parent[v];
        if (parent < 0 || tree.edge_state[v] == EdgeState::CUT)
            continue;
        if (crossing[v] == 0 && leaves_below[v] > 0 && leaves_below[v] < component_leaves[component[v]])
            uncrossed.push_back(v);
        crossing[parent] += crossing[v];
        leaves_below[parent] += leaves_below[v];
    }
    return uncrossed;
}

[[nodiscard]] bool has_leafless_piece(const Tree &tree) {
    const std::vector<int> component = component_of_vertex(tree);
    std::vector<char> has_leaf(tree.vertices(), 0);
    for (int leaf = 0; leaf < tree.leaves(); ++leaf)
        has_leaf[component[leaf]] = 1;
    return std::ranges::any_of(component, [&](const int c) { return !has_leaf[c]; });
}

// The same forest with every leafless piece dropped: each component is
// restricted to its leaves and the component roots are joined by cut edges.
// Cutting the edges above a vertex and both its children isolates it, so a
// pass can leave such pieces behind. The joining vertices added here have
// leaves on at most one side, so propagation never cuts them again.
[[nodiscard]] Tree without_leafless_pieces(const Tree &tree) {
    const int leaves = tree.leaves();
    const auto children = tree_children(tree, CutHandling::EXCLUDE_CUT);
    Tree out{
        .parent = std::vector<int>(leaves, -1),
        .edge_state = std::vector<EdgeState>(leaves, EdgeState::UNKNOWN),
    };
    const auto join = [&](const int left, const int right, const EdgeState right_state) {
        const int node = static_cast<int>(out.parent.size());
        out.parent.push_back(-1);
        out.edge_state.push_back(EdgeState::UNKNOWN);
        out.parent[left] = node;
        out.parent[right] = node;
        out.edge_state[right] = right_state;
        return node;
    };
    std::vector<int> mapped(tree.vertices(), -1);
    int current = -1;
    for (int v = 0; v < tree.vertices(); ++v) {
        if (v < leaves) {
            mapped[v] = v;
        } else {
            const auto [left, right] = children[v];
            const int a = left >= 0 ? mapped[left] : -1;
            const int b = right >= 0 ? mapped[right] : -1;
            mapped[v] = a < 0 ? b : b < 0 ? a : join(a, b, EdgeState::UNKNOWN);
        }
        const bool piece_root = tree.parent[v] < 0 || tree.edge_state[v] == EdgeState::CUT;
        if (piece_root && mapped[v] >= 0)
            current = current < 0 ? mapped[v] : join(current, mapped[v], EdgeState::CUT);
    }
    return out;
}

} // namespace

std::optional<Reduced> try_cut_propagation(const AnnotatedInstance &instance) {
    if (instance.trees.size() < 2 || instance.trees.front().leaves() < 3)
        return std::nullopt;
    const bool has_cut = std::ranges::any_of(instance.trees, [](const Tree &tree) {
        return std::ranges::contains(tree.edge_state, EdgeState::CUT);
    });
    if (!has_cut)
        return std::nullopt;

    AnnotatedInstance reduced = instance;
    int cuts = 0;
    while (true) {
        const std::vector<int> cls = component_classes(reduced);
        const int classes = std::ranges::max(cls) + 1;
        int round_cuts = 0;
        std::vector<std::vector<int>> uncrossed;
        for (const Tree &tree : reduced.trees)
            uncrossed.push_back(uncrossed_edges(tree, cls, classes));
        for (std::size_t t = 0; t < reduced.trees.size(); ++t) {
            for (const int v : uncrossed[t])
                reduced.trees[t].edge_state[v] = EdgeState::CUT;
            round_cuts += static_cast<int>(uncrossed[t].size());
        }
        if (round_cuts == 0)
            break;
        cuts += round_cuts;
    }
    if (cuts == 0)
        return std::nullopt;
    for (Tree &tree : reduced.trees) {
        if (has_leafless_piece(tree))
            tree = without_leafless_pieces(tree);
    }
    return Reduced{
        .instance = std::move(reduced),
        .lift = [](Result result) { return result; },
        .reduction_count = cuts,
    };
}

} // namespace maffe
