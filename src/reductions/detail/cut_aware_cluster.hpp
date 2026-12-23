#pragma once

#include "maffe/common.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace maffe::detail {

enum class CutAwarePartialKind : std::uint8_t {
    NONE,
    BOTTOM,
    TOP,
};

struct CutAwareRepresentation {
    CutAwarePartialKind partial_kind = CutAwarePartialKind::NONE;
    int partial_component = -1;
    int partial_node = -1;
    std::vector<int> components;
};

struct CutAwareCluster {
    std::vector<int> leaves;
    std::array<CutAwareRepresentation, 2> representation;
};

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

// Components of both forests. Requires two trees on a common leaf set.
[[nodiscard]] std::array<ForestInfo, 2> build_forest_infos(const AnnotatedInstance &instance);
// The clusters to reduce next: an independent batch of clusters with at most
// max_batch_leaves leaves, or else the smallest cluster, if there is any.
[[nodiscard]] std::vector<CutAwareCluster> find_clusters_to_reduce(
    const AnnotatedInstance &instance,
    const std::array<ForestInfo, 2> &info,
    int max_batch_leaves);

// Exposed for tests. Both require two forests on a common leaf set without
// forced edges, and return clusters as the side the reduction solves.
// The smallest generalized cluster.
[[nodiscard]] std::optional<CutAwareCluster> find_cut_aware_cluster(const AnnotatedInstance &instance);
// The clusters with at most max_leaves leaves that the reduction solves in one batch.
[[nodiscard]] std::vector<CutAwareCluster> find_independent_small_clusters(
    const AnnotatedInstance &instance,
    int max_leaves);

} // namespace maffe::detail
