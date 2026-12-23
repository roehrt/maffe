#pragma once

#include <optional>
#include <string>
#include <vector>

namespace maffe {

enum class LogLevel : unsigned char {
    QUIET,
    NORMAL,
    VERBOSE,
};

struct SolveOptions {
    std::optional<double> timeout_seconds;
    double acceptable_factor = 1.0;
    int acceptable_offset = 0;
    LogLevel log_level = LogLevel::NORMAL;
    bool heuristic_mode = false;
};

std::vector<std::vector<std::string>> solve(const std::vector<std::string>& trees);
std::vector<std::vector<std::string>> solve(const std::vector<std::string>& trees, const SolveOptions& options);

// The subtrees of a rooted binary tree induced by one or by several sets of leaves.
std::string induced_subtree(const std::string& tree, const std::vector<std::string>& leaves);
std::vector<std::string> induced_forest(
    const std::string& tree,
    const std::vector<std::vector<std::string>>& partition
);

} // namespace maffe
