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

// Exposed for tests. Both require two forests on a common leaf set without
// forced edges, and return clusters as the side the reduction solves.
// The smallest generalized cluster.
[[nodiscard]] std::optional<CutAwareCluster> find_cut_aware_cluster(const AnnotatedInstance &instance);
// The clusters with at most max_leaves leaves that the reduction solves in one batch.
[[nodiscard]] std::vector<CutAwareCluster> find_independent_small_clusters(
    const AnnotatedInstance &instance,
    int max_leaves);

} // namespace maffe::detail
