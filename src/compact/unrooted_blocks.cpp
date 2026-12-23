#include "compact/unrooted_blocks.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <set>

namespace maffe::experimental {
namespace {

using Bits = std::vector<std::uint64_t>;

Bits make_bits(std::size_t size) { return Bits((size + 63) / 64); }
void set(Bits &bits, std::size_t i) { bits[i / 64] |= std::uint64_t{1} << (i % 64); }
void reset(Bits &bits, std::size_t i) { bits[i / 64] &= ~(std::uint64_t{1} << (i % 64)); }
bool test(const Bits &bits, std::size_t i) { return bits[i / 64] >> (i % 64) & 1; }

bool intersects(const Bits &a, const Bits &b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        if ((a[i] & b[i]) != 0)
            return true;
    return false;
}

// Whether a & mask is a subset of b.
bool subset(const Bits &a, const Bits &mask, const Bits &b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        if ((a[i] & mask[i] & ~b[i]) != 0)
            return false;
    return true;
}

int count(const Bits &a, const Bits &mask) {
    int result = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        result += std::popcount(a[i] & mask[i]);
    return result;
}

// Trees agree on a block exactly if they agree on all of its quartets, so every
// subset of a block is a block. Returns false if there are more than `limit`.
bool enumerate_blocks(const Model &model, const Budget &budget, std::size_t limit, Blocks &blocks) {
    std::vector<int> block;
    // `candidates` holds the larger leaves that extend the block.
    const auto extend = [&](this auto &&self, const std::vector<int> &candidates) -> bool {
        budget.check();
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const int c = candidates[i];
            std::vector<int> next;
            for (std::size_t j = i + 1; j < candidates.size(); ++j) {
                const int d = candidates[j];
                bool agrees = true;
                for (std::size_t y = 1; agrees && y < block.size(); ++y)
                    for (std::size_t x = 0; agrees && x < y; ++x)
                        agrees = model.agrees(block[x], block[y], c, d);
                if (agrees)
                    next.push_back(d);
            }
            block.push_back(c);
            if (block.size() >= 2) {
                if (blocks.size() == limit)
                    return false;
                blocks.push_back(block);
            }
            if (!self(next))
                return false;
            block.pop_back();
        }
        return true;
    };
    std::vector<int> leaves(model.leaves);
    std::iota(leaves.begin(), leaves.end(), 0);
    return extend(leaves);
}

// The three leaf sets around every internal vertex. A block uses a vertex if it
// meets two of them, so vertices with the same sets impose the same capacity.
// Leaf capacities are implied by the adjacent internal vertices.
std::set<std::array<Bits, 3>> distinct_vertices(const Instance &instance) {
    const int n = static_cast<int>(instance.labels.size());
    std::set<std::array<Bits, 3>> result;
    Bits all = make_bits(n);
    for (int v = 0; v < n; ++v)
        set(all, v);
    for (const auto &tree : instance.trees) {
        const auto below = [&](this auto &&self, int v, int from) -> Bits {
            Bits leaves = make_bits(n);
            if (v < n) {
                set(leaves, v);
                return leaves;
            }
            std::array<Bits, 3> sides;
            int j = 0;
            for (int w : tree[v])
                if (w != from) {
                    sides[j] = self(w, v);
                    for (std::size_t i = 0; i < leaves.size(); ++i)
                        leaves[i] |= sides[j][i];
                    ++j;
                }
            sides[2] = all;
            for (std::size_t i = 0; i < leaves.size(); ++i)
                sides[2][i] &= ~leaves[i];
            std::ranges::sort(sides);
            result.insert(std::move(sides));
            return leaves;
        };
        below(tree[0].front(), 0);
    }
    return result;
}

// A block B saves |B|-1 blocks. If u saves at least as much as v and every block
// in conflict with u (including u) also conflicts with v, then u can replace v
// in any forest. Each removal is justified by the blocks remaining at that time.
Bits remove_dominated(const Blocks &blocks, const std::vector<Bits> &conflicts, const Budget &budget) {
    const std::size_t size = blocks.size();
    Bits alive = make_bits(size);
    std::vector<int> order(size), degree(size);
    std::iota(order.begin(), order.end(), 0);
    for (int v : order)
        set(alive, v);
    for (bool changed = true; changed;) {
        changed = false;
        for (int v : order)
            degree[v] = count(conflicts[v], alive);
        std::ranges::sort(order, {}, [&](int v) { return std::pair{degree[v], v}; });
        for (std::size_t i = order.size(); i-- > 0;) {
            budget.check();
            const int v = order[i];
            for (int u : order) {
                if (degree[u] > degree[v])
                    break;
                if (u != v && test(alive, u) && blocks[u].size() >= blocks[v].size() && test(conflicts[v], u) &&
                    subset(conflicts[u], alive, conflicts[v])) {
                    reset(alive, v);
                    changed = true;
                    break;
                }
            }
        }
        std::erase_if(order, [&](int v) { return !test(alive, v); });
    }
    return alive;
}

} // namespace

std::optional<BlockPacking> pack_blocks(const Instance &instance, const Model &model, const Budget &budget, std::size_t limit) {
    Blocks blocks;
    const std::size_t n = model.leaves;
    // All pairs and triples are blocks.
    if (n < 3 || n * (n - 1) / 2 + model.triples.size() > limit || !enumerate_blocks(model, budget, limit, blocks))
        return std::nullopt;
    std::vector<Bits> users; // Blocks using each distinct vertex.
    std::vector<Bits> conflicts(blocks.size(), make_bits(blocks.size()));
    std::vector<Bits> leaves(blocks.size(), make_bits(n));
    for (std::size_t b = 0; b < blocks.size(); ++b)
        for (int v : blocks[b])
            set(leaves[b], v);
    for (const auto &sides : distinct_vertices(instance)) {
        budget.check();
        auto &row = users.emplace_back(make_bits(blocks.size()));
        for (std::size_t b = 0; b < blocks.size(); ++b)
            if (std::ranges::count_if(sides, [&](const Bits &side) { return intersects(side, leaves[b]); }) >= 2)
                set(row, b);
        for (std::size_t b = 0; b < blocks.size(); ++b)
            if (test(row, b))
                for (std::size_t i = 0; i < row.size(); ++i)
                    conflicts[b][i] |= row[i];
    }
    const Bits alive = remove_dominated(blocks, conflicts, budget);
    BlockPacking packing;
    packing.enumerated = blocks.size();
    std::vector<int> ids(blocks.size(), -1);
    for (std::size_t b = 0; b < blocks.size(); ++b)
        if (test(alive, b)) {
            ids[b] = static_cast<int>(packing.blocks.size());
            packing.blocks.push_back(std::move(blocks[b]));
        }
    // Keep only inclusion-maximal capacities, visiting larger ones first.
    std::ranges::sort(users, std::greater{}, [&](const Bits &row) { return count(row, alive); });
    std::vector<const Bits *> maximal;
    for (const auto &row : users) {
        budget.check();
        if (count(row, alive) < 2)
            break;
        if (std::ranges::any_of(maximal, [&](const Bits *other) { return subset(row, alive, *other); }))
            continue;
        maximal.push_back(&row);
        auto &capacity = packing.capacities.emplace_back();
        for (std::size_t b = 0; b < ids.size(); ++b)
            if (ids[b] >= 0 && test(row, b))
                capacity.push_back(ids[b]);
    }
    return packing;
}

} // namespace maffe::experimental
