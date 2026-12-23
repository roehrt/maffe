#pragma once

#include "reductions/reductions.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <optional>
#include <vector>

namespace maffe::detail {

enum class Rule : std::size_t {
    CHERRY,
    CHAIN,
    CLUSTER,
    THREE_TWO,
    FIVE_THREE,
    CUT_PROPAGATION,
};
inline constexpr std::size_t rule_count = 6;

// Applies the reduction rules to an instance until none of them hits. The
// rules and their priorities are listed in presolve.cpp.
class Presolver {
public:
    Presolver(AnnotatedInstance instance, SolveContext& context, int objective_offset);

    // Applies the first rule that hits and returns it, or nothing if no rule does.
    std::optional<Rule> step();

    [[nodiscard]] const AnnotatedInstance& instance() const { return instance_; }
    [[nodiscard]] int leaves() const { return instance_.trees.front().leaves(); }
    [[nodiscard]] int objective_offset() const { return objective_offset_; }
    [[nodiscard]] bool changed() const { return !lifts_.empty(); }
    // Turns a solution of the reduced instance into one of the original instance.
    [[nodiscard]] Result lift(Result result);

    void log_header() const;
    // Logs what the rules did since the last call.
    void log_progress();
    void log_summary() const;

private:
    struct RuleState {
        int hits = 0; // removed leaves, or cut edges for the cutting rules
        int logged_hits = 0;
        double seconds = 0.0;
        int failed_version = -1; // the instance version the rule last failed on
    };

    void update_edge_states();
    void apply(Rule rule, Reduced reduced);

    AnnotatedInstance instance_;
    SolveContext& context_;
    int objective_offset_ = 0;
    std::vector<Lift> lifts_;

    int version_ = 0;
    bool has_cut_ = false;
    bool has_forced_ = false;

    std::array<RuleState, rule_count> rules_;
    int subinstances_ = 0;
    int largest_subinstance_ = 0;
    double subinstance_seconds_ = 0.0;
    int initial_leaves_ = 0;
    int logged_rows_ = 0;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

} // namespace maffe::detail
