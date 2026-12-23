#include "reductions/detail/cut_aware_cluster.hpp"

#include "maffe/common.hpp"
#include "util/constants.hpp"
#include "util/tree_ops.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace maffe::detail {
namespace {

void validate_cut_aware_instance(const AnnotatedInstance &instance) {
    if (instance.trees.size() != 2)
        throw std::invalid_argument("cut-aware cluster reduction currently supports exactly two trees");
    if (instance.trees[0].leaves() != instance.trees[1].leaves())
        throw std::invalid_argument("cut-aware cluster reduction expects a common leaf set");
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

} // namespace

std::array<ForestInfo, 2> build_forest_infos(const AnnotatedInstance &instance) {
    validate_cut_aware_instance(instance);
    return {build_forest_info(instance.trees[0]), build_forest_info(instance.trees[1])};
}

std::vector<CutAwareCluster> find_clusters_to_reduce(
    const AnnotatedInstance &instance,
    const std::array<ForestInfo, 2> &info,
    const int max_batch_leaves) {
    if (instance.trees[0].leaves() < 4)
        return {};
    const UnionGraphClusters search(instance, info);
    std::vector<CutAwareCluster> clusters = search.independent_small_clusters(max_batch_leaves);
    if (clusters.empty()) {
        if (auto cluster = search.smallest_cluster())
            clusters.push_back(std::move(*cluster));
    }
    return clusters;
}

std::optional<CutAwareCluster> find_cut_aware_cluster(const AnnotatedInstance &instance) {
    const auto info = build_forest_infos(instance);
    if (instance.trees[0].leaves() < 4)
        return std::nullopt;
    return UnionGraphClusters(instance, info).smallest_cluster();
}

std::vector<CutAwareCluster> find_independent_small_clusters(const AnnotatedInstance &instance, const int max_leaves) {
    const auto info = build_forest_infos(instance);
    if (instance.trees[0].leaves() < 4)
        return {};
    return UnionGraphClusters(instance, info).independent_small_clusters(max_leaves);
}

} // namespace maffe::detail
