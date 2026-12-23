#pragma once

#include "maffe.hpp"

namespace maffe::experimental {

struct UnrootedOptions {
    std::optional<double> timeout_seconds;
    LogLevel log_level = LogLevel::NORMAL;
};

struct UnrootedResult {
    std::vector<std::vector<std::string>> partition;
    std::vector<std::string> forest;
    double objective = 0.0;
    double lower_bound = 1.0;
    bool optimal = false;
};

// Requires at least two unrooted binary trees with identical, unique leaf labels.
// A degree-two Newick root is suppressed. Common subtrees and
// chains are reduced before solving.
UnrootedResult solve_unrooted(
    const std::vector<std::string> &trees,
    const UnrootedOptions &options = {});

// The subtrees of an unrooted binary tree induced by each set of leaves. With
// three or more leaves, the top of the Newick tree has three children.
std::vector<std::string> induced_forest_unrooted(
    const std::string &tree,
    const std::vector<std::vector<std::string>> &partition);

} // namespace maffe::experimental
