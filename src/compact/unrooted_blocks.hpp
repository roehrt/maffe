#pragma once

#include "compact/unrooted_model.hpp"
#include "util/constants.hpp"

#include <cstddef>
#include <optional>

namespace maffe::experimental {

// Agreement forests as a set packing: choose blocks of at least two leaves, at
// most one per capacity. All other leaves are singletons.
struct BlockPacking {
    Blocks blocks;
    std::vector<std::vector<int>> capacities; // Inclusion-maximal sets of conflicting blocks.
    std::size_t enumerated = 0;
};

// Enumerates all blocks on which the trees agree and removes dominated ones,
// preserving the optimum. Pays off for many or dissimilar trees; returns nothing
// if there are more than `limit` blocks.
std::optional<BlockPacking> pack_blocks(const Instance &instance, const Model &model, const Budget &budget,
                                        std::size_t limit = constants::unrooted_block_limit);

} // namespace maffe::experimental
