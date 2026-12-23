#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace maffe::experimental {

using Graph = std::vector<std::vector<int>>;
using Blocks = std::vector<std::vector<int>>;
using Clock = std::chrono::steady_clock;
struct TimedOut {};

inline double seconds(Clock::duration duration) { return std::chrono::duration<double>(duration).count(); }

struct Budget {
    std::optional<Clock::time_point> deadline;
    Budget(Clock::time_point start, std::optional<double> limit) {
        if (!limit)
            return;
        if (!std::isfinite(*limit) || *limit < 0)
            throw std::invalid_argument("time limit must be finite and nonnegative");
        // A limit beyond the clock's range is no limit at all.
        if (*limit < seconds(Clock::time_point::max() - start))
            deadline = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(*limit));
    }
    // A share of the remaining time.
    Budget fraction(double share) const {
        return Budget(Clock::now(), deadline ? std::optional(share * *remaining_seconds()) : std::nullopt);
    }
    void check() const {
        if (deadline && Clock::now() >= *deadline)
            throw TimedOut{};
    }
    std::optional<double> remaining_seconds() const {
        if (!deadline)
            return std::nullopt;
        return std::max(0.0, seconds(*deadline - Clock::now()));
    }
};

// Vertices 0..labels.size()-1 of every tree are the leaves, in label order.
struct Instance {
    std::vector<std::string> labels;
    std::vector<Graph> trees;
};

// Removal of leaves that can be reinserted without increasing the number of
// blocks. An empty `left` marks a common cherry, whose removed leaf follows the
// kept one. Otherwise this is a common chain, and left[i][v] tells whether leaf
// v lies before the chain in tree i.
struct Reduction {
    std::vector<int> kept, removed;
    std::vector<std::vector<bool>> left;
};

struct Presolved {
    Instance instance;         // Distinct trees on the remaining leaves.
    std::vector<int> original; // Original leaf of every remaining leaf.
    std::vector<Reduction> reductions;

    // Turns any agreement forest of the reduced instance into one of the
    // original instance with at most as many blocks.
    Blocks lift(Blocks blocks) const;
};

// The induced instance on the given leaves, renumbered in that order.
Instance induced_instance(const Instance &instance, const std::vector<int> &leaves);

// The smaller side of a most balanced split with at least two leaves on either
// side that is present in every tree; empty if there is none.
std::vector<int> balanced_common_split(const Instance &instance);

Presolved presolve(const Instance &instance, const Budget &budget);

} // namespace maffe::experimental
