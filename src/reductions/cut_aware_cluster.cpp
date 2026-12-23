#include "reductions/detail/cut_aware_cluster.hpp"

#include "maffe/common.hpp"
#include "reductions/detail/related_side.hpp"
#include "reductions/reductions.hpp"
#include "util/partition_ops.hpp"
#include "util/constants.hpp"
#include "util/tree_ops.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace maffe::detail {
namespace {

struct ComponentRange {
    int root = -1;
    int begin = 0;
    int end = 0;
};

struct ForestInfo {
    std::vector<std::array<int, 2>> children;
    std::vector<int> parent;
    std::vector<int> component_of_node;
    std::vector<int> component_of_leaf;
    std::vector<int> subtree_begin;
    std::vector<int> subtree_end;
    std::vector<int> leaf_position;
    std::vector<int> leaf_order;
    std::vector<ComponentRange> components;
};

// Components of the forest (ignoring leafless ones) with their leaves laid out
// contiguously in DFS order, so every subtree is an interval of leaf_order.
[[nodiscard]] ForestInfo build_forest_info(const Tree &tree) {
    ForestInfo info{
        .children = tree_children(tree, CutHandling::EXCLUDE_CUT),
        .parent = tree.parent,
        .component_of_node = std::vector<int>(tree.vertices(), -1),
        .component_of_leaf = std::vector<int>(tree.leaves(), -1),
        .subtree_begin = std::vector<int>(tree.vertices(), -1),
        .subtree_end = std::vector<int>(tree.vertices(), -1),
        .leaf_position = std::vector<int>(tree.leaves(), -1),
        .leaf_order = {},
        .components = {},
    };

    std::vector<int> visited;
    const auto add_component = [&](this auto &&self, const int node, const int component) -> void {
        visited.push_back(node);
        info.component_of_node[node] = component;
        info.subtree_begin[node] = static_cast<int>(info.leaf_order.size());
        if (node < tree.leaves()) {
            info.component_of_leaf[node] = component;
            info.leaf_position[node] = static_cast<int>(info.leaf_order.size());
            info.leaf_order.push_back(node);
        } else {
            for (const int child : info.children[node]) {
                if (child >= 0)
                    self(child, component);
            }
        }
        info.subtree_end[node] = static_cast<int>(info.leaf_order.size());
    };

    for (int node = 0; node < tree.vertices(); ++node) {
        if (tree.parent[node] >= 0 && tree.edge_state[node] != EdgeState::CUT)
            continue;
        const int component = static_cast<int>(info.components.size());
        const int begin = static_cast<int>(info.leaf_order.size());
        visited.clear();
        add_component(node, component);
        if (static_cast<int>(info.leaf_order.size()) == begin) {
            for (const int v : visited)
                info.component_of_node[v] = -1;
            continue;
        }
        info.components.push_back(ComponentRange{
            .root = node,
            .begin = begin,
            .end = static_cast<int>(info.leaf_order.size()),
        });
    }

    if (static_cast<int>(info.leaf_order.size()) != tree.leaves())
        throw std::runtime_error("cut-aware cluster reduction lost leaves while building forest info");
    return info;
}

[[nodiscard]] int node_with_leaf_interval(
    const ForestInfo &info,
    const int component,
    const int begin,
    const int end) {
    const auto &range = info.components[component];
    if (begin == range.begin && end == range.end)
        return range.root;
    int node = info.leaf_order[begin];
    while (node >= 0 && info.component_of_node[node] == component) {
        if (info.subtree_begin[node] == begin && info.subtree_end[node] == end)
            return node;
        if (info.subtree_begin[node] <= begin && info.subtree_end[node] >= end)
            return -1;
        node = info.parent[node];
    }
    return -1;
}

[[nodiscard]] std::optional<CutAwareRepresentation> representation_for_leaf_set(
    const ForestInfo &info,
    const std::vector<int> &leaves) {
    CutAwareRepresentation representation;
    CutAwareRepresentation partial;
    bool used_partial = false;

    std::vector<int> components;
    components.reserve(leaves.size());
    for (const int leaf : leaves) {
        const int component = info.component_of_leaf[leaf];
        if (component < 0)
            return std::nullopt;
        components.push_back(component);
    }
    std::ranges::sort(components);
    components.erase(std::unique(components.begin(), components.end()), components.end());

    std::vector<int> positions;
    positions.reserve(leaves.size());
    for (const int component : components) {
        positions.clear();
        for (const int leaf : leaves) {
            if (info.component_of_leaf[leaf] == component)
                positions.push_back(info.leaf_position[leaf]);
        }
        std::ranges::sort(positions);
        const int selected = static_cast<int>(positions.size());
        const auto &range = info.components[component];
        const int whole = range.end - range.begin;
        if (selected == whole) {
            representation.components.push_back(component);
            continue;
        }
        if (used_partial)
            return std::nullopt;

        if (positions.back() - positions.front() + 1 == selected) {
            const int node = node_with_leaf_interval(
                info,
                component,
                positions.front(),
                positions.back() + 1);
            if (node >= 0 && node != range.root) {
                partial = CutAwareRepresentation{
                    .partial_kind = CutAwarePartialKind::BOTTOM,
                    .partial_component = component,
                    .partial_node = node,
                    .components = {},
                };
                used_partial = true;
                continue;
            }
        }

        int prefix = 0;
        while (prefix < selected && positions[prefix] == range.begin + prefix)
            ++prefix;
        int suffix = 0;
        while (suffix < selected - prefix &&
               positions[selected - 1 - suffix] == range.end - 1 - suffix)
            ++suffix;
        if (prefix + suffix == selected) {
            const int omitted_begin = range.begin + prefix;
            const int omitted_end = range.end - suffix;
            const int node = node_with_leaf_interval(info, component, omitted_begin, omitted_end);
            if (node >= 0 && node != range.root) {
                partial = CutAwareRepresentation{
                    .partial_kind = CutAwarePartialKind::TOP,
                    .partial_component = component,
                    .partial_node = node,
                    .components = {},
                };
                used_partial = true;
                continue;
            }
        }
        return std::nullopt;
    }

    if (used_partial) {
        representation.partial_kind = partial.partial_kind;
        representation.partial_component = partial.partial_component;
        representation.partial_node = partial.partial_node;
    }
    return representation;
}

// Generalized clusters are small cuts of the union graph U of both forests:
// glue the forests at their common leaves and keep every uncut tree edge. A
// leaf set X is a generalized cluster iff it is the leaf set of a union of
// components of U - S, where S holds at most one edge of each forest. Every
// cluster is therefore a union of atoms:
//   * a connected component of U (S empty),
//   * one side of a bridge of U (|S| = 1),
//   * one side of a cut pair {e0, e1} with e0 in F0 and e1 in F1 (|S| = 2),
//   * the part between a bridge of F0 and a bridge of F1, or the rest.
// Bridges and cut pairs come from XOR labels on a DFS forest of U: every back
// edge gets a random label, every tree edge the XOR of the back edges covering
// it. Bridges are the edges with label 0, and two edges form a cut pair iff
// their labels agree. The edges of one label class are tree edges on a single
// root path plus at most one back edge covering all of them, so each side of a
// cut pair is a DFS subtree or the difference of two nested DFS subtrees.
// Labels can collide with negligible probability; every chosen candidate is
// verified against both forests before it is returned.
class UnionGraphClusters {
  public:
    UnionGraphClusters(const AnnotatedInstance &instance, const std::array<ForestInfo, 2> &info)
        : info_(info), leaves_(instance.trees.front().leaves()) {
        build_graph(instance);
        run_dfs();
        collect_candidates();
        // Each cut appears once per side; keep only its smaller side (both
        // sides when they tie), so a candidate is the side the reduction solves.
        std::erase_if(candidates_, [&](const Candidate &candidate) {
            return 2 * candidate.size > leaves_;
        });
        std::ranges::sort(candidates_, [](const Candidate &lhs, const Candidate &rhs) {
            return std::tie(lhs.size, lhs.outer, lhs.inner, lhs.complement) <
                   std::tie(rhs.size, rhs.outer, rhs.inner, rhs.complement);
        });
    }

    // The smallest cluster, as its smaller side.
    [[nodiscard]] std::optional<CutAwareCluster> smallest_cluster() const {
        std::optional<CutAwareCluster> found;
        for_each_cluster_leaf_set([&](std::vector<int> leaves) {
            found = verified_cluster(std::move(leaves));
            return found.has_value();
        });
        return found;
    }

    // Pairwise disjoint clusters with at most max_leaves leaves, smallest
    // first, that can all be reduced at once: reducing them one after another
    // never changes the subinstances of the later ones. A cluster's subinstance
    // (with and without placeholder) stays the same as long as its partial
    // component in each forest keeps a leaf outside it that no earlier cluster
    // claims, so the edge separating it survives.
    [[nodiscard]] std::vector<CutAwareCluster> independent_small_clusters(const int max_leaves) const {
        std::vector<CutAwareCluster> clusters;
        std::vector<char> claimed(leaves_, 0);
        int total_unclaimed = leaves_;
        std::array<std::vector<int>, 2> unclaimed;
        for (int forest = 0; forest < 2; ++forest) {
            for (const ComponentRange &range : info_[forest].components)
                unclaimed[forest].push_back(range.end - range.begin);
        }
        const auto try_add = [&](std::vector<int> leaves) {
            // Several detached clusters may cover all leaves; the residual needs one.
            if (static_cast<int>(leaves.size()) >= total_unclaimed)
                return;
            if (std::ranges::any_of(leaves, [&](const int leaf) { return claimed[leaf] != 0; }))
                return;
            std::optional<CutAwareCluster> cluster = verified_cluster(std::move(leaves));
            if (!cluster.has_value())
                return;
            for (int forest = 0; forest < 2; ++forest) {
                const int component = cluster->representation[forest].partial_component;
                if (component < 0)
                    continue;
                const auto inside = std::ranges::count_if(cluster->leaves, [&](const int leaf) {
                    return info_[forest].component_of_leaf[leaf] == component;
                });
                if (unclaimed[forest][component] - inside < 1)
                    return;
            }
            total_unclaimed -= static_cast<int>(cluster->leaves.size());
            for (const int leaf : cluster->leaves) {
                claimed[leaf] = 1;
                for (int forest = 0; forest < 2; ++forest)
                    --unclaimed[forest][info_[forest].component_of_leaf[leaf]];
            }
            clusters.push_back(std::move(*cluster));
        };
        for_each_cluster_leaf_set([&](std::vector<int> leaves) {
            if (static_cast<int>(leaves.size()) > max_leaves)
                return true;
            try_add(std::move(leaves));
            return false;
        });
        return clusters;
    }

  private:
    // Possible clusters by increasing size until visit returns true: the
    // candidates, with the two-leaf unions of single-leaf atoms among size 2.
    template <class Visit>
    void for_each_cluster_leaf_set(Visit &&visit) const {
        const auto larger = std::ranges::find_if(candidates_, [](const Candidate &candidate) {
            return candidate.size > 2;
        });
        const auto visit_candidate = [&](const Candidate &candidate) { return visit(materialize(candidate)); };
        if (std::any_of(candidates_.begin(), larger, visit_candidate))
            return;
        for (const auto &[a, b] : single_leaf_pairs()) {
            if (visit(std::vector{a, b}))
                return;
        }
        static_cast<void>(std::any_of(larger, candidates_.end(), visit_candidate));
    }

    // X = (subtree(outer) - subtree(inner)), or its complement within the DFS
    // tree of `root` when `complement` is set. inner = -1 means no hole.
    // Removed edges: none (a component of U), one of a single forest, or one of each.
    enum class Cut : std::uint8_t {
        NONE,
        FIRST,
        SECOND,
        BOTH,
    };

    struct Candidate {
        int root = -1;
        int outer = -1;
        int inner = -1;
        bool complement = false;
        int size = 0;
        Cut cut = Cut::NONE;
    };

    struct Edge {
        int u = -1;
        int v = -1;
        int forest = 0;
    };

    [[nodiscard]] int vertex_id(const int forest, const int node) const {
        return forest == 0 || node < leaves_ ? node : node + leaves_ - 1;
    }

    void build_graph(const AnnotatedInstance &instance) {
        const int vertices = 3 * leaves_ - 2;
        for (int forest = 0; forest < 2; ++forest) {
            const Tree &tree = instance.trees[forest];
            for (int child = 0; child < tree.vertices(); ++child) {
                if (tree.parent[child] < 0 || tree.edge_state[child] == EdgeState::CUT)
                    continue;
                edges_.push_back(Edge{
                    .u = vertex_id(forest, child),
                    .v = vertex_id(forest, tree.parent[child]),
                    .forest = forest,
                });
            }
        }
        adjacency_begin_.assign(vertices + 1, 0);
        for (const Edge &edge : edges_) {
            ++adjacency_begin_[edge.u + 1];
            ++adjacency_begin_[edge.v + 1];
        }
        std::partial_sum(adjacency_begin_.begin(), adjacency_begin_.end(), adjacency_begin_.begin());
        adjacency_.resize(2 * edges_.size());
        std::vector<int> fill(adjacency_begin_.begin(), adjacency_begin_.end() - 1);
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            adjacency_[fill[edges_[e].u]++] = e;
            adjacency_[fill[edges_[e].v]++] = e;
        }
    }

    void run_dfs() {
        const int vertices = static_cast<int>(adjacency_begin_.size()) - 1;
        pre_.assign(vertices, -1);
        subtree_size_.assign(vertices, 1);
        leaf_count_.assign(vertices, 0);
        depth_.assign(vertices, 0);
        root_.assign(vertices, -1);
        parent_edge_.assign(vertices, -1);
        label_.assign(edges_.size(), 0);
        tree_child_.assign(edges_.size(), -1);
        order_.reserve(vertices);

        std::vector<std::uint64_t> xor_sum(vertices, 0);
        std::uint64_t random_state = 0x9e3779b97f4a7c15ULL;
        const auto next_random = [&] {
            std::uint64_t z = (random_state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };

        std::vector<int> next_adjacency(adjacency_begin_.begin(), adjacency_begin_.end() - 1);
        std::vector<int> stack;
        for (int start = 0; start < vertices; ++start) {
            if (pre_[start] >= 0)
                continue;
            roots_.push_back(start);
            pre_[start] = static_cast<int>(order_.size());
            order_.push_back(start);
            root_[start] = start;
            stack.push_back(start);
            while (!stack.empty()) {
                const int u = stack.back();
                if (next_adjacency[u] == adjacency_begin_[u + 1]) {
                    stack.pop_back();
                    continue;
                }
                const int e = adjacency_[next_adjacency[u]++];
                if (e == parent_edge_[u])
                    continue;
                const int w = edges_[e].u == u ? edges_[e].v : edges_[e].u;
                if (pre_[w] < 0) {
                    parent_edge_[w] = e;
                    tree_child_[e] = w;
                    depth_[w] = depth_[u] + 1;
                    root_[w] = start;
                    pre_[w] = static_cast<int>(order_.size());
                    order_.push_back(w);
                    stack.push_back(w);
                } else if (pre_[w] < pre_[u]) {
                    label_[e] = next_random();
                    xor_sum[u] ^= label_[e];
                    xor_sum[w] ^= label_[e];
                }
            }
        }

        for (int i = static_cast<int>(order_.size()) - 1; i >= 0; --i) {
            const int v = order_[i];
            if (v < leaves_)
                ++leaf_count_[v];
            const int e = parent_edge_[v];
            if (e < 0)
                continue;
            label_[e] = xor_sum[v];
            const int parent = edges_[e].u == v ? edges_[e].v : edges_[e].u;
            xor_sum[parent] ^= xor_sum[v];
            subtree_size_[parent] += subtree_size_[v];
            leaf_count_[parent] += leaf_count_[v];
        }
    }

    [[nodiscard]] std::optional<CutAwareCluster> verified_cluster(std::vector<int> leaves) const {
        auto first = representation_for_leaf_set(info_[0], leaves);
        if (!first.has_value())
            return std::nullopt;
        auto second = representation_for_leaf_set(info_[1], leaves);
        if (!second.has_value())
            return std::nullopt;
        std::ranges::sort(leaves);
        return CutAwareCluster{
            .leaves = std::move(leaves),
            .representation = {std::move(*first), std::move(*second)},
        };
    }

    // Atoms with one leaf are too small on their own, but a union of atoms is
    // still a cluster if it removes at most one edge per forest: a component of
    // U with anything, a first-forest atom with a second-forest atom, or two
    // atoms of the same cut pair. Two such leaves give a cluster of size 2.
    // The pairs are disjoint, so that all of them can be reduced at once; cuts
    // often isolate hundreds of leaves in both forests.
    [[nodiscard]] std::vector<std::array<int, 2>> single_leaf_pairs() const {
        struct Single {
            int leaf = -1;
            Cut cut = Cut::NONE;
        };
        // Isolated leaves come first: one may also be a bridge atom, below a
        // vertex that has lost its other leaves.
        std::vector<int> isolated;
        std::vector<Single> singles;
        std::vector<char> used(leaves_, 0);
        for (const Candidate &candidate : single_leaf_atoms_) {
            if (candidate.cut != Cut::NONE)
                continue;
            isolated.push_back(materialize(candidate).front());
            used[isolated.back()] = 1;
        }
        for (const Candidate &candidate : single_leaf_atoms_) {
            if (candidate.cut == Cut::NONE)
                continue;
            if (singles.size() >= constants::cut_aware_single_leaf_atom_limit)
                break;
            const int leaf = materialize(candidate).front();
            if (!used[leaf])
                singles.push_back({.leaf = leaf, .cut = candidate.cut});
        }

        std::vector<std::array<int, 2>> pairs;
        const auto add_pair = [&](const int a, const int b) {
            used[a] = used[b] = 1;
            pairs.push_back({a, b});
        };
        for (std::size_t i = 0; i + 1 < isolated.size(); i += 2)
            add_pair(isolated[i], isolated[i + 1]);
        if (isolated.size() % 2 == 1 && !singles.empty())
            add_pair(isolated.back(), singles.front().leaf);

        const auto compatible = [](const Cut a, const Cut b) {
            // Two cut-pair atoms qualify when they share their pair.
            return (a == Cut::FIRST && b == Cut::SECOND) || (a == Cut::SECOND && b == Cut::FIRST) ||
                (a == Cut::BOTH && b == Cut::BOTH);
        };
        for (std::size_t i = 0; i < singles.size(); ++i) {
            for (std::size_t j = i + 1; j < singles.size() && !used[singles[i].leaf]; ++j) {
                const int a = singles[i].leaf;
                const int b = singles[j].leaf;
                if (a != b && !used[b] && compatible(singles[i].cut, singles[j].cut) && verified_cluster({a, b}))
                    add_pair(a, b);
            }
        }
        return pairs;
    }

    void add_candidate(const Candidate &candidate) {
        if (candidate.size >= 2 && candidate.size <= leaves_ - 2)
            candidates_.push_back(candidate);
        else if (leaves_ >= 4 && candidate.size == 1)
            single_leaf_atoms_.push_back(candidate);
    }

    // Both sides of removing the edges that cut off subtree(outer) - subtree(inner).
    void add_both_sides(const int root, const int outer, const int inner, const Cut cut) {
        const int size = leaf_count_[outer] - (inner >= 0 ? leaf_count_[inner] : 0);
        add_candidate({.root = root, .outer = outer, .inner = inner, .complement = false, .size = size, .cut = cut});
        add_candidate({.root = root, .outer = outer, .inner = inner, .complement = true, .size = leaf_count_[root] - size, .cut = cut});
    }

    [[nodiscard]] bool contains(const int ancestor, const int v) const {
        return pre_[ancestor] <= pre_[v] && pre_[v] < pre_[ancestor] + subtree_size_[ancestor];
    }

    void collect_candidates() {
        for (const int root : roots_)
            add_candidate({.root = root, .outer = root, .inner = -1, .complement = false, .size = leaf_count_[root]});

        // Bridges: each alone, and each with the nearest bridge of the other
        // forest above it, which cuts off the part between them.
        std::vector<std::array<int, 2>> bridge_above(order_.size(), {-1, -1});
        for (const int v : order_) {
            const int e = parent_edge_[v];
            if (e < 0)
                continue;
            const int parent = edges_[e].u == v ? edges_[e].v : edges_[e].u;
            bridge_above[v] = bridge_above[parent];
            if (label_[e] != 0)
                continue;
            const int forest = edges_[e].forest;
            add_both_sides(root_[v], v, -1, forest == 0 ? Cut::FIRST : Cut::SECOND);
            if (const int upper = bridge_above[v][1 - forest]; upper >= 0)
                add_both_sides(root_[v], upper, v, Cut::BOTH);
            bridge_above[v][forest] = v;
        }

        std::vector<int> labelled;
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            if (label_[e] != 0)
                labelled.push_back(e);
        }
        std::ranges::sort(labelled, [&](const int lhs, const int rhs) {
            return label_[lhs] < label_[rhs];
        });

        std::vector<int> tree_edges;
        for (std::size_t begin = 0; begin < labelled.size();) {
            std::size_t end = begin + 1;
            while (end < labelled.size() && label_[labelled[end]] == label_[labelled[begin]])
                ++end;
            if (end - begin >= 2)
                add_cut_pairs(std::span(labelled).subspan(begin, end - begin), tree_edges);
            begin = end;
        }
    }

    // Each label class: tree edges on one root path (sorted deepest first) and
    // at most one back edge covering all of them. Removing two tree edges cuts
    // off the part between them; removing a tree edge and the back edge cuts
    // off the subtree below the tree edge.
    void add_cut_pairs(const std::span<const int> group, std::vector<int> &tree_edges) {
        tree_edges.clear();
        int back_edge = -1;
        for (const int e : group) {
            if (tree_child_[e] >= 0)
                tree_edges.push_back(e);
            else
                back_edge = e;
        }
        std::ranges::sort(tree_edges, [&](const int lhs, const int rhs) {
            return depth_[tree_child_[lhs]] > depth_[tree_child_[rhs]];
        });
        for (std::size_t i = 0; i < tree_edges.size(); ++i) {
            const int lower = tree_child_[tree_edges[i]];
            const int forest = edges_[tree_edges[i]].forest;
            if (back_edge >= 0 && edges_[back_edge].forest != forest)
                add_both_sides(root_[lower], lower, -1, Cut::BOTH);
            for (std::size_t j = i + 1; j < tree_edges.size(); ++j) {
                if (edges_[tree_edges[j]].forest == forest)
                    continue;
                const int upper = tree_child_[tree_edges[j]];
                if (contains(upper, lower))
                    add_both_sides(root_[lower], upper, lower, Cut::BOTH);
            }
        }
    }

    [[nodiscard]] std::vector<int> materialize(const Candidate &candidate) const {
        std::vector<int> leaves;
        leaves.reserve(candidate.size);
        const auto range = [&](const int v) {
            return std::pair{pre_[v], pre_[v] + subtree_size_[v]};
        };
        const auto [outer_begin, outer_end] = range(candidate.outer);
        const auto [inner_begin, inner_end] = candidate.inner >= 0 ? range(candidate.inner) : std::pair{0, 0};
        const auto in_set = [&](const int position) {
            const bool in_outer = outer_begin <= position && position < outer_end;
            const bool in_inner = inner_begin <= position && position < inner_end;
            return in_outer && !in_inner;
        };
        const auto collect = [&](const int begin, const int end) {
            for (int position = begin; position < end; ++position) {
                if (order_[position] < leaves_ && in_set(position) != candidate.complement)
                    leaves.push_back(order_[position]);
            }
        };
        if (candidate.complement) {
            const auto [root_begin, root_end] = range(candidate.root);
            collect(root_begin, outer_begin);
            collect(inner_begin, inner_end);
            collect(outer_end, root_end);
        } else if (candidate.inner >= 0) {
            collect(outer_begin, inner_begin);
            collect(inner_end, outer_end);
        } else {
            collect(outer_begin, outer_end);
        }
        return leaves;
    }

    const std::array<ForestInfo, 2> &info_;
    int leaves_ = 0;
    std::vector<Edge> edges_;
    std::vector<int> adjacency_begin_;
    std::vector<int> adjacency_;
    std::vector<int> pre_;
    std::vector<int> order_;
    std::vector<int> subtree_size_;
    std::vector<int> leaf_count_;
    std::vector<int> depth_;
    std::vector<int> root_;
    std::vector<int> roots_;
    std::vector<int> parent_edge_;
    std::vector<int> tree_child_;
    std::vector<std::uint64_t> label_;
    std::vector<Candidate> candidates_;
    std::vector<Candidate> single_leaf_atoms_;
};

void validate_cut_aware_instance(const AnnotatedInstance &instance) {
    if (instance.trees.size() != 2)
        throw std::invalid_argument("cut-aware cluster reduction currently supports exactly two trees");
    if (instance.trees[0].leaves() != instance.trees[1].leaves())
        throw std::invalid_argument("cut-aware cluster reduction expects a common leaf set");
}

struct SideSummary {
    std::vector<std::vector<int>> closed_blocks;
    std::vector<int> bridge_block;
};

struct SideBuild {
    AnnotatedInstance instance;
    std::vector<int> original_leaf_by_local;
    int placeholder = -1;
};

struct CutAwareReduction {
    Reduced reduced;
    int reduction_side_leaves = 0;
};

class TreeBuilder {
  public:
    TreeBuilder(
        const Tree &tree,
        const ForestInfo &info,
        const std::vector<int> &local_leaf_of_original,
        const bool with_placeholder)
        : tree_(tree),
          info_(info),
          local_leaf_of_original_(local_leaf_of_original),
          placeholder_(with_placeholder ? static_cast<int>(std::ranges::count_if(local_leaf_of_original, [](const int leaf) {
              return leaf >= 0;
          }))
                                        : -1) {
        const int leaf_count = placeholder_ >= 0 ? placeholder_ + 1 : static_cast<int>(std::ranges::count_if(local_leaf_of_original_, [](const int leaf) { return leaf >= 0; }));
        tree_out_.parent.assign(leaf_count, -2);
        tree_out_.edge_state.assign(leaf_count, EdgeState::UNKNOWN);
        next_ = leaf_count;
    }

    [[nodiscard]] int placeholder() const {
        return placeholder_;
    }

    [[nodiscard]] Tree build(const CutAwareRepresentation &representation) {
        std::vector<int> roots;
        roots.reserve(representation.components.size() + 1);
        for (const int component : representation.components)
            roots.push_back(copy_subtree(info_.components[component].root));
        if (representation.partial_kind != CutAwarePartialKind::NONE) {
            const int partial_root = build_partial(representation);
            if (partial_root < 0) {
                throw std::runtime_error(std::format(
                    "cut-aware cluster reduction lost partial component kind={} component={} node={} root={} placeholder={}",
                    static_cast<int>(representation.partial_kind),
                    representation.partial_component,
                    representation.partial_node,
                    representation.partial_component >= 0 ? info_.components[representation.partial_component].root : -1,
                    placeholder_));
            }
            roots.push_back(partial_root);
        }
        if (roots.empty())
            throw std::runtime_error("cut-aware cluster reduction produced an empty side");
        int current = roots.front();
        for (int i = 1; i < static_cast<int>(roots.size()); ++i)
            current = join_roots(current, roots[i]);
        tree_out_.parent[current] = -1;
        tree_out_.edge_state[current] = EdgeState::UNKNOWN;
        return std::move(tree_out_);
    }

  private:
    [[nodiscard]] int alloc_internal(const int left, const int right, const EdgeState right_state = EdgeState::UNKNOWN) {
        const int current = next_++;
        tree_out_.parent.resize(next_, -2);
        tree_out_.edge_state.resize(next_, EdgeState::UNKNOWN);
        tree_out_.parent[left] = current;
        tree_out_.edge_state[left] = EdgeState::UNKNOWN;
        tree_out_.parent[right] = current;
        tree_out_.edge_state[right] = right_state;
        return current;
    }

    [[nodiscard]] int join_roots(const int current_root, const int cut_root) {
        return alloc_internal(current_root, cut_root, EdgeState::CUT);
    }

    [[nodiscard]] int copy_subtree(const int node) {
        if (node < tree_.leaves())
            return local_leaf_of_original_[node];
        const auto [left, right] = info_.children[node];
        const int a = left >= 0 ? copy_subtree(left) : -1;
        const int b = right >= 0 ? copy_subtree(right) : -1;
        if (a < 0 && b < 0)
            throw std::runtime_error(std::format("cut-aware cluster reduction lost a selected subtree at node={}", node));
        if (a < 0 || b < 0)
            return a < 0 ? b : a;
        return alloc_internal(a, b);
    }

    [[nodiscard]] int copy_without_subtree(
        const int node,
        const int omitted_node,
        const int replacement) {
        if (node == omitted_node)
            return replacement;
        if (node < tree_.leaves())
            return local_leaf_of_original_[node];
        const auto [left, right] = info_.children[node];
        const int a = left >= 0 ? copy_without_subtree(left, omitted_node, replacement) : -1;
        const int b = right >= 0 ? copy_without_subtree(right, omitted_node, replacement) : -1;
        if (a < 0 || b < 0)
            return a < 0 ? b : a;
        return alloc_internal(a, b);
    }

    [[nodiscard]] int build_partial(const CutAwareRepresentation &representation) {
        if (representation.partial_kind == CutAwarePartialKind::BOTTOM) {
            int root = copy_subtree(representation.partial_node);
            if (placeholder_ >= 0)
                root = alloc_internal(root, placeholder_);
            return root;
        }
        return copy_without_subtree(
            info_.components[representation.partial_component].root,
            representation.partial_node,
            placeholder_);
    }

    const Tree &tree_;
    const ForestInfo &info_;
    const std::vector<int> &local_leaf_of_original_;
    int placeholder_ = -1;
    int next_ = 0;
    Tree tree_out_;
};

[[nodiscard]] SideBuild build_side(
    const AnnotatedInstance &instance,
    const std::array<ForestInfo, 2> &info,
    const std::array<CutAwareRepresentation, 2> &representation,
    const std::vector<int> &leaves,
    const bool with_placeholder) {
    SideBuild build{
        .instance = {},
        .original_leaf_by_local = leaves,
        .placeholder = with_placeholder ? static_cast<int>(leaves.size()) : -1,
    };
    std::vector<int> local_leaf_of_original(instance.trees.front().leaves(), -1);
    for (int i = 0; i < static_cast<int>(leaves.size()); ++i)
        local_leaf_of_original[leaves[i]] = i;
    build.instance.trees.reserve(instance.trees.size());
    for (int tree = 0; tree < static_cast<int>(instance.trees.size()); ++tree) {
        TreeBuilder builder(instance.trees[tree], info[tree], local_leaf_of_original, with_placeholder);
        if (builder.placeholder() != build.placeholder)
            throw std::runtime_error("cut-aware cluster reduction placeholder mismatch");
        build.instance.trees.push_back(builder.build(representation[tree]));
    }
    return build;
}

[[nodiscard]] SideSummary summarize_side_result(const Result &result, const SideBuild &build) {
    SideSummary summary;
    for (const auto &block : result.partition) {
        const bool has_placeholder = build.placeholder >= 0 &&
                                     std::ranges::find(block, build.placeholder) != block.end();
        std::vector<int> expanded;
        expanded.reserve(block.size());
        for (const int leaf : block) {
            if (leaf == build.placeholder)
                continue;
            if (leaf < 0 || leaf >= static_cast<int>(build.original_leaf_by_local.size()))
                throw std::runtime_error("cut-aware cluster reduction saw invalid lifted leaf");
            expanded.push_back(build.original_leaf_by_local[leaf]);
        }
        std::ranges::sort(expanded);
        if (has_placeholder)
            summary.bridge_block = std::move(expanded);
        else
            summary.closed_blocks.push_back(std::move(expanded));
    }
    sort_partition_blocks(summary.closed_blocks);
    return summary;
}

// The forest restricted to the leaves with a local label, relabelled by it.
// Each component is restricted on its own (dropping it if no leaf survives)
// and the surviving component roots are joined by cut edges.
[[nodiscard]] Tree restrict_forest(
    const ForestInfo &info,
    const std::vector<int> &local_leaf,
    const int leaf_count) {
    Tree out{
        .parent = std::vector<int>(leaf_count, -1),
        .edge_state = std::vector<EdgeState>(leaf_count, EdgeState::UNKNOWN),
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
    const int leaves = static_cast<int>(info.leaf_order.size());
    std::vector<int> mapped(info.parent.size(), -1);
    std::vector<std::pair<int, bool>> stack;
    int current = -1;
    for (const ComponentRange &component : info.components) {
        stack.emplace_back(component.root, false);
        while (!stack.empty()) {
            const auto [node, expanded] = stack.back();
            stack.pop_back();
            if (node < leaves) {
                mapped[node] = local_leaf[node];
                continue;
            }
            const auto [left, right] = info.children[node];
            if (!expanded) {
                stack.emplace_back(node, true);
                for (const int child : {right, left}) {
                    if (child >= 0)
                        stack.emplace_back(child, false);
                }
                continue;
            }
            const int a = left >= 0 ? mapped[left] : -1;
            const int b = right >= 0 ? mapped[right] : -1;
            mapped[node] = a < 0 ? b : b < 0 ? a : join(a, b, EdgeState::UNKNOWN);
        }
        const int root = mapped[component.root];
        if (root >= 0)
            current = current < 0 ? root : join(current, root, EdgeState::CUT);
    }
    if (static_cast<int>(out.parent.size()) != 2 * leaf_count - 1)
        throw std::runtime_error("cut-aware cluster reduction lost leaves while restricting a forest");
    return out;
}

struct SolvedCluster {
    SideSummary summary;
    bool attach = false;
};

// Solve a cluster, deciding whether the outside joins its bridge block.
[[nodiscard]] SolvedCluster solve_cluster(
    const AnnotatedInstance &instance,
    const std::array<ForestInfo, 2> &info,
    const CutAwareCluster &cluster,
    SolveContext &context,
    const int objective_offset,
    SubinstanceStats &stats) {
    const SideBuild without = build_side(instance, info, cluster.representation, cluster.leaves, false);
    const bool attach_capable = std::ranges::all_of(cluster.representation, [](const CutAwareRepresentation &r) {
        return r.partial_kind != CutAwarePartialKind::NONE;
    });
    if (!attach_capable) {
        const Result result = solve_subinstance(stats, without.instance, [&] {
            return context.solve_residual(without.instance, nullptr, nullptr, nullptr, objective_offset);
        });
        return {.summary = summarize_side_result(result, without), .attach = false};
    }
    const SideBuild with = build_side(instance, info, cluster.representation, cluster.leaves, true);
    const auto related = solve_related_side(with.instance, without.instance, context, objective_offset, stats);
    bool attach = should_attach_placeholder(
        related.with_result,
        related.without_result,
        "cut-aware cluster reduction",
        "cut-aware dummy");
#if MAFFE_COMPETITION_HEURISTIC_BUILD
    if (attach && !has_nonempty_placeholder_block(related.with_result, with.placeholder))
        attach = false;
#endif
    if (attach)
        return {.summary = summarize_side_result(related.with_result, with), .attach = true};
    return {.summary = summarize_side_result(related.without_result, without), .attach = false};
}

// Reduce independent clusters at once (see independent_small_clusters). In
// the residual, a detached cluster disappears and an attached one becomes a
// placeholder leaf. Replacing it by one of its leaves in its partial component
// of each forest and restricting the forest puts the placeholder exactly
// there, so the residual is built in a single pass.
[[nodiscard]] CutAwareReduction reduce_clusters(
    const AnnotatedInstance &instance,
    const std::array<ForestInfo, 2> &info,
    const std::vector<CutAwareCluster> &clusters,
    SolveContext &context,
    const int objective_offset) {
    const int total_leaves = instance.trees.front().leaves();
    SubinstanceStats stats;
    std::vector<SideSummary> bridges;
    std::vector<std::vector<int>> closed_blocks;
    std::array<std::vector<int>, 2> anchors;
    std::vector<char> removed(total_leaves, 0);
    int reduction_side_leaves = 0;
    int reduced_count = 0;
    for (const CutAwareCluster &cluster : clusters) {
        // Every prefix of the batch is a valid reduction, so a timeout keeps
        // the clusters solved so far.
        std::optional<SolvedCluster> attempt;
        try {
            attempt = solve_cluster(
                instance,
                info,
                cluster,
                context,
                objective_offset + static_cast<int>(closed_blocks.size()),
                stats);
        } catch (const SubsolveTimeout &) {
            if (reduced_count == 0)
                throw;
            break;
        }
        SolvedCluster &solved = *attempt;
        ++reduced_count;
        std::ranges::move(solved.summary.closed_blocks, std::back_inserter(closed_blocks));
        for (const int leaf : cluster.leaves)
            removed[leaf] = 1;
        reduction_side_leaves = std::max(reduction_side_leaves, static_cast<int>(cluster.leaves.size()));
        if (!solved.attach)
            continue;
        for (int forest = 0; forest < 2; ++forest) {
            const int component = cluster.representation[forest].partial_component;
            anchors[forest].push_back(*std::ranges::find_if(cluster.leaves, [&](const int leaf) {
                return info[forest].component_of_leaf[leaf] == component;
            }));
        }
        bridges.push_back(std::move(solved.summary));
    }

    std::vector<int> kept_leaves;
    for (int leaf = 0; leaf < total_leaves; ++leaf) {
        if (!removed[leaf])
            kept_leaves.push_back(leaf);
    }
    const int kept = static_cast<int>(kept_leaves.size());
    const int residual_leaves = kept + static_cast<int>(bridges.size());
    AnnotatedInstance residual;
    for (int forest = 0; forest < 2; ++forest) {
        std::vector<int> local_leaf(total_leaves, -1);
        for (int i = 0; i < kept; ++i)
            local_leaf[kept_leaves[i]] = i;
        for (int i = 0; i < static_cast<int>(bridges.size()); ++i)
            local_leaf[anchors[forest][i]] = kept + i;
        residual.trees.push_back(restrict_forest(info[forest], local_leaf, residual_leaves));
    }

    const int closed_count = static_cast<int>(closed_blocks.size());
    return CutAwareReduction{
        .reduced = Reduced{
            .instance = std::move(residual),
            .lift = [closed_blocks = std::move(closed_blocks),
                     bridges = std::move(bridges),
                     kept_leaves = std::move(kept_leaves)](Result result) mutable {
                if (!result.feasible)
                    return result;
                const int kept = static_cast<int>(kept_leaves.size());
                Result combined{.partition = std::move(closed_blocks), .feasible = true};
                for (const auto &block : result.partition) {
                    std::vector<int> expanded;
                    for (const int leaf : block) {
                        if (leaf < kept) {
                            expanded.push_back(kept_leaves[leaf]);
                            continue;
                        }
                        const auto &bridge = bridges[leaf - kept].bridge_block;
                        expanded.insert(expanded.end(), bridge.begin(), bridge.end());
                    }
                    if (expanded.empty())
                        continue;
                    std::ranges::sort(expanded);
                    combined.partition.push_back(std::move(expanded));
                }
                sort_partition_blocks(combined.partition);
                return combined;
            },
            .objective_offset = closed_count,
            .reduction_count = reduced_count,
            .subinstance_count = stats.solved,
            .largest_subinstance = stats.largest,
            .subinstance_seconds = stats.seconds,
        },
        .reduction_side_leaves = reduction_side_leaves,
    };
}

} // namespace

std::optional<CutAwareCluster> find_cut_aware_cluster(const AnnotatedInstance &instance) {
    validate_cut_aware_instance(instance);
    if (instance.trees[0].leaves() < 4)
        return std::nullopt;
    const std::array<ForestInfo, 2> info{build_forest_info(instance.trees[0]), build_forest_info(instance.trees[1])};
    return UnionGraphClusters(instance, info).smallest_cluster();
}

std::vector<CutAwareCluster> find_independent_small_clusters(const AnnotatedInstance &instance, const int max_leaves) {
    validate_cut_aware_instance(instance);
    if (instance.trees[0].leaves() < 4)
        return {};
    const std::array<ForestInfo, 2> info{build_forest_info(instance.trees[0]), build_forest_info(instance.trees[1])};
    return UnionGraphClusters(instance, info).independent_small_clusters(max_leaves);
}

std::optional<CutAwareReduction> try_cut_aware_cluster_reduction_impl(
    const AnnotatedInstance &instance,
    SolveContext &context,
    const int objective_offset) {
    context.check_timeout();
    validate_cut_aware_instance(instance);
    if (instance.trees[0].leaves() < 4)
        return std::nullopt;

    const std::array<ForestInfo, 2> info{build_forest_info(instance.trees[0]), build_forest_info(instance.trees[1])};
    const UnionGraphClusters search(instance, info);
    std::vector<CutAwareCluster> clusters = search.independent_small_clusters(constants::small_cut_aware_cluster_leaves);
    if (clusters.empty()) {
        std::optional<CutAwareCluster> cluster = search.smallest_cluster();
        if (!cluster.has_value())
            return std::nullopt;
        clusters.push_back(std::move(*cluster));
    }
    return reduce_clusters(instance, info, clusters, context, objective_offset);
}

} // namespace maffe::detail

namespace maffe {

std::optional<Reduced> try_cut_aware_cluster_reduction(
    const AnnotatedInstance &instance,
    SolveContext &context,
    const int objective_offset) {
    AnnotatedInstance current = instance;
    std::vector<Lift> lifts;
    int total_objective_offset = 0;
    int total_reduction_count = 0;
    int total_subinstance_count = 0;
    int largest_subinstance = 0;
    double total_subinstance_seconds = 0.0;
    while (true) {
        std::optional<detail::CutAwareReduction> reduction;
        try {
            context.check_timeout();
            reduction = detail::try_cut_aware_cluster_reduction_impl(
                current,
                context,
                objective_offset + total_objective_offset
            );
        } catch (const SubsolveTimeout&) {
            break;
        }
        if (!reduction.has_value())
            break;
        Reduced reduced = std::move(reduction->reduced);
        total_objective_offset += reduced.objective_offset;
        total_reduction_count += reduced.reduction_count;
        total_subinstance_count += reduced.subinstance_count;
        largest_subinstance = std::max(largest_subinstance, reduced.largest_subinstance);
        total_subinstance_seconds += reduced.subinstance_seconds;
        lifts.push_back(std::move(reduced.lift));
        current = std::move(reduced.instance);
        if (reduction->reduction_side_leaves > constants::small_cut_aware_cluster_leaves)
            break;
    }
    if (lifts.empty())
        return std::nullopt;
    return Reduced{
        .instance = std::move(current),
        .lift = [lifts = std::move(lifts)](Result result) mutable {
            for (int i = static_cast<int>(lifts.size()) - 1; i >= 0; --i)
                result = lifts[i](std::move(result));
            return result;
        },
        .objective_offset = total_objective_offset,
        .reduction_count = total_reduction_count,
        .subinstance_count = total_subinstance_count,
        .largest_subinstance = largest_subinstance,
        .subinstance_seconds = total_subinstance_seconds,
    };
}

} // namespace maffe
