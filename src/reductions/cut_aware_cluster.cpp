#include "reductions/detail/cut_aware_cluster.hpp"

#include "maffe/common.hpp"
#include "reductions/detail/related_side.hpp"
#include "reductions/reductions.hpp"
#include "util/partition_ops.hpp"
#include "util/constants.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace maffe::detail {
namespace {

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

std::optional<CutAwareReduction> try_cut_aware_cluster_reduction_impl(
    const AnnotatedInstance &instance,
    SolveContext &context,
    const int objective_offset) {
    context.check_timeout();
    const std::array<ForestInfo, 2> info = build_forest_infos(instance);
    const std::vector<CutAwareCluster> clusters =
        find_clusters_to_reduce(instance, info, constants::small_cut_aware_cluster_leaves);
    if (clusters.empty())
        return std::nullopt;
    return reduce_clusters(instance, info, clusters, context, objective_offset);
}

} // namespace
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
