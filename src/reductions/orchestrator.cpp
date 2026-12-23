#include "config.hpp"

#include "branchandprice/scip/branch_and_price.hpp"
#include "compact/compact_solver.hpp"
#include "heuristic/colgen_heuristic.hpp"
#include "maffe/common.hpp"
#include "reductions/reductions.hpp"
#include "reductions/detail/binary_tree_view.hpp"
#include "reductions/detail/presolve.hpp"
#include "util/partition_ops.hpp"
#include "util/log.hpp"
#include "util/constants.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace maffe {

namespace {

using Clock = std::chrono::steady_clock;

void enumerate_partitions(
    const std::vector<detail::BinaryTreeView>& trees,
    const int next_leaf,
    const int leaf_count,
    std::vector<std::vector<int>>& blocks,
    int& best,
    std::vector<std::vector<int>>& best_partition
) {
    if (static_cast<int>(blocks.size()) >= best)
        return;
    if (next_leaf == leaf_count) {
        if (!detail::partition_feasible(trees, blocks))
            return;
        best = static_cast<int>(blocks.size());
        best_partition = blocks;
        return;
    }

    const int block_count = static_cast<int>(blocks.size());
    for (int i = 0; i < block_count; ++i) {
        blocks[i].push_back(next_leaf);
        enumerate_partitions(trees, next_leaf + 1, leaf_count, blocks, best, best_partition);
        blocks[i].pop_back();
    }

    blocks.push_back({next_leaf});
    enumerate_partitions(trees, next_leaf + 1, leaf_count, blocks, best, best_partition);
    blocks.pop_back();
}

[[nodiscard]] Result solve_small_exact(const AnnotatedInstance& instance) {
    const auto trees = detail::build_binary_tree_views(instance);

    const int leaf_count = instance.trees.front().leaves();
    int best = leaf_count;
    std::vector<std::vector<int>> best_partition;
    best_partition.reserve(leaf_count);
    for (int leaf = 0; leaf < leaf_count; ++leaf)
        best_partition.push_back({leaf});

    std::vector<std::vector<int>> blocks;
    enumerate_partitions(trees, 0, leaf_count, blocks, best, best_partition);
    detail::sort_partition_blocks(best_partition);
    return Result{
        .partition = std::move(best_partition),
        .feasible = true,
    };
}

[[nodiscard]] bool has_edge_state(const AnnotatedInstance& instance, const EdgeState target) {
    for (const auto& tree : instance.trees) {
        for (const auto state : tree.edge_state) {
            if (state == target)
                return true;
        }
    }
    return false;
}

[[nodiscard]] bool has_non_unknown_edge_states(const AnnotatedInstance& instance) {
    return has_edge_state(instance, EdgeState::CUT) || has_edge_state(instance, EdgeState::FORCED);
}

[[nodiscard]] bool usable_result(const Result& result) {
    return result.feasible && !result.partition.empty();
}

[[nodiscard]] Result singleton_result(const AnnotatedInstance& instance) {
    return detail::singleton_result(instance.trees.empty() ? 0 : instance.trees.front().leaves());
}

[[nodiscard]] bool should_use_compact_lp(const AnnotatedInstance& instance) {
    return !has_non_unknown_edge_states(instance) &&
        instance.trees.size() >= constants::compact_subsolver_min_trees &&
        instance.trees.front().leaves() < constants::compact_subsolver_max_leaves;
}

[[nodiscard]] constexpr std::string_view compact_backend_name() {
#if MAFFE_HAVE_GUROBI
    return "gurobi";
#else
    return "scip";
#endif
}

[[nodiscard]] Result solve_compact_lp_or_throw(
    const AnnotatedInstance& instance,
    const LogLevel log_level,
    const std::optional<double> time_limit_seconds,
    const bool allow_abort_with_incumbent,
    const int objective_offset
) {
    Result result;
#if MAFFE_HAVE_GUROBI
    result = solve_with_compact_gurobi(
        instance,
        log_level,
        time_limit_seconds,
        allow_abort_with_incumbent,
        objective_offset
    );
#else
    result = solve_with_compact_root_lp_seeded(
        instance,
        log_level,
        time_limit_seconds,
        allow_abort_with_incumbent,
        objective_offset
    );
#endif
    if (usable_result(result))
        return result;
    throw std::runtime_error(std::format(
        "compact LP subsolver ({}) failed to produce a valid solution",
        compact_backend_name()
    ));
}

[[nodiscard]] std::optional<Clock::time_point> deadline_after(std::optional<double> timeout_seconds) {
    if (!timeout_seconds.has_value())
        return std::nullopt;
    if (*timeout_seconds < 0.0)
        throw std::invalid_argument("timeout must be nonnegative");
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(*timeout_seconds));
}

void validate_acceptance_rule(const double acceptable_factor) {
    if (!std::isfinite(acceptable_factor) || acceptable_factor < 0.0)
        throw std::invalid_argument("acceptable_factor must be finite and nonnegative");
}

[[nodiscard]] std::optional<double> remaining_seconds(const std::optional<Clock::time_point> deadline) {
    if (!deadline.has_value())
        return std::nullopt;
    return std::max(0.0, std::chrono::duration<double>(*deadline - Clock::now()).count());
}

[[nodiscard]] Result solve_exact(
    const AnnotatedInstance& instance,
    const std::vector<std::vector<int>>* const seed_columns = nullptr,
    std::vector<std::vector<int>>* const generated_columns = nullptr,
    const Result* const initial_solution = nullptr,
    const bool allow_abort_with_incumbent = false,
    const int objective_offset = 0,
    const std::optional<Clock::time_point> deadline = std::nullopt,
    const double acceptable_factor = 1.0,
    const int acceptable_offset = 0,
    const LogLevel log_level = LogLevel::NORMAL
) {
    if (generated_columns != nullptr)
        generated_columns->clear();
    const auto time_limit_seconds = remaining_seconds(deadline);
    if (time_limit_seconds.has_value() && *time_limit_seconds <= 0.0) {
        if (allow_abort_with_incumbent)
            return singleton_result(instance);
        throw std::runtime_error("exact solve timed out before start");
    }
    if (instance_has_at_most_leaves(instance, constants::small_exact_leaves) && !has_edge_state(instance, EdgeState::FORCED))
        return solve_small_exact(instance);
    if (should_use_compact_lp(instance))
        return solve_compact_lp_or_throw(
            instance,
            log_level,
            time_limit_seconds,
            allow_abort_with_incumbent,
            objective_offset
        );
    return solve_with_scip_branch_and_price(
        instance,
        log_level,
        seed_columns ? std::span(*seed_columns) : std::span<const std::vector<int>>{},
        generated_columns,
        initial_solution,
        allow_abort_with_incumbent,
        objective_offset,
        time_limit_seconds,
        acceptable_factor,
        acceptable_offset
    );
}

[[nodiscard]] std::optional<Result> solve_trivial(const AnnotatedInstance& instance) {
    if (instance.trees.empty())
        throw std::invalid_argument("solve requires at least one tree");

    const int leaves = instance.trees.front().leaves();
    if (leaves < 1)
        throw std::invalid_argument("solve requires at least one leaf");
    if (leaves > 1)
        return std::nullopt;

    return Result{
        .partition = {{0}},
        .feasible = true,
    };
}

} // namespace

SolveContext::SolveContext(const SolveOptions& options)
    : final_exact_deadline_(deadline_after(options.timeout_seconds)),
      acceptable_factor_(options.acceptable_factor),
      acceptable_offset_(options.acceptable_offset),
      log_level_(options.log_level),
      heuristic_mode_(options.heuristic_mode) {
    validate_acceptance_rule(acceptable_factor_);
}

void SolveContext::check_timeout() const {
    if (!final_exact_deadline_.has_value())
        return;
    if (timeout_check_skip_ > 0) {
        --timeout_check_skip_;
        return;
    }
    timeout_check_skip_ = constants::timeout_check_interval - 1;
    if (Clock::now() >= *final_exact_deadline_)
        throw SubsolveTimeout("solve timed out");
}

std::optional<Clock::time_point> SolveContext::residual_deadline(const AnnotatedInstance& instance) const {
    if (!final_exact_deadline_.has_value())
        return std::nullopt;

    check_timeout();
    const int subproblem_leaves = instance.trees.front().leaves();
    const int problem_leaves = std::max(active_problem_leaves_, subproblem_leaves);
    const int remaining_leaves = std::max(1, problem_leaves - subproblem_leaves);
    const double remaining_seconds = std::chrono::duration<double>(*final_exact_deadline_ - Clock::now()).count();
    const double subproblem_weight = static_cast<double>(std::max(1, subproblem_leaves));
    const double remaining_weight = static_cast<double>(remaining_leaves);
    const double budget_fraction = std::clamp(
        subproblem_weight /
            (subproblem_weight + constants::residual_deadline_remaining_weight_factor * remaining_weight),
        constants::residual_deadline_min_fraction,
        constants::residual_deadline_max_fraction
    );
    // Not std::clamp: the remaining time can drop below the minimum budget.
    const double budget_seconds = std::min(
        std::max(remaining_seconds * budget_fraction, constants::residual_deadline_min_seconds),
        std::max(0.0, remaining_seconds)
    );
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(budget_seconds));
}

bool SolveContext::deadline_expired(const std::optional<Clock::time_point> deadline) const {
    return deadline.has_value() && Clock::now() + std::chrono::milliseconds(50) >= *deadline;
}

bool SolveContext::subsolve_deadline_expired(const std::optional<Clock::time_point> deadline) const {
    return deadline_expired(deadline);
}

std::optional<Result> SolveContext::try_heuristic_colgen(
    const AnnotatedInstance& instance,
    const int objective_offset
) {
#if MAFFE_HAVE_CONICBUNDLE
    if (!heuristic_mode_ ||
        !final_exact_deadline_.has_value() ||
        instance.trees.size() != 2 ||
        instance.trees.front().leaves() < constants::heuristic_colgen_min_leaves) {
        return std::nullopt;
    }

    if (logging::enabled(log_level_)) {
        logging::line(
            "heuristic-colgen: enabled leaves=", instance.trees.front().leaves(),
            " threshold=", constants::heuristic_colgen_min_leaves,
            " objective-offset=", objective_offset,
            " time-left=", remaining_seconds(final_exact_deadline_).value_or(0.0),
            "s"
        );
    }

    Result heuristic_result = heuristic::solve_colgen(
        instance,
        *final_exact_deadline_,
        nullptr,
        objective_offset,
        log_level_
    );
    const int heuristic_components = static_cast<int>(heuristic_result.partition.size());
    const int heuristic_objective = heuristic_components + objective_offset;
    const double remaining_after_heuristic = remaining_seconds(final_exact_deadline_).value_or(0.0);
    if (logging::enabled(log_level_)) {
        logging::line(
            "heuristic-colgen: handoff incumbent-components=", heuristic_components,
            " incumbent-objective=", heuristic_objective,
            " feasible=", heuristic_result.feasible,
            " normal-solver-time=", remaining_after_heuristic,
            "s"
        );
    }

    if (heuristic_result.feasible &&
        remaining_after_heuristic > constants::heuristic_colgen_min_set_packing_seconds) {
        try {
            Result exact_result = solve_exact(
                instance,
                nullptr,
                nullptr,
                &heuristic_result,
                true,
                objective_offset,
                final_exact_deadline_,
                acceptable_factor_,
                acceptable_offset_,
                log_level_
            );
            if (usable_result(exact_result) &&
                static_cast<int>(exact_result.partition.size()) <= heuristic_components) {
                if (logging::enabled(log_level_)) {
                    logging::line(
                        "heuristic-colgen: normal solver accepted components=",
                        exact_result.partition.size(),
                        " objective=",
                        static_cast<int>(exact_result.partition.size()) + objective_offset
                    );
                }
                return exact_result;
            }
            if (logging::enabled(log_level_)) {
                logging::line(
                    "heuristic-colgen: keep incumbent source=column-generation components=",
                    heuristic_components,
                    " objective=",
                    heuristic_objective,
                    " reason=normal-solver-did-not-improve"
                );
            }
        } catch (const std::runtime_error&) {
            if (!deadline_expired(final_exact_deadline_))
                throw;
            if (logging::enabled(log_level_)) {
                logging::line(
                    "heuristic-colgen: keep incumbent source=column-generation components=",
                    heuristic_components,
                    " objective=",
                    heuristic_objective,
                    " reason=deadline"
                );
            }
        }
    } else if (logging::enabled(log_level_)) {
        logging::line(
            "heuristic-colgen: keep incumbent source=column-generation components=",
            heuristic_components,
            " objective=",
            heuristic_objective,
            " reason=no-time-for-normal-solver"
        );
    }
    return heuristic_result;
#else
    (void)instance;
    (void)objective_offset;
    return std::nullopt;
#endif
}

Result SolveContext::solve(AnnotatedInstance instance) {
    detail::Presolver presolver(std::move(instance), *this, 0);
    presolver.log_header();
    try {
        while (true) {
            check_timeout();
            if (const auto trivial = solve_trivial(presolver.instance()))
                return presolver.lift(*trivial);
            active_problem_leaves_ = presolver.leaves();
            const std::optional<detail::Rule> rule = presolver.step();
            if (!rule.has_value())
                break;
            if (*rule == detail::Rule::CLUSTER)
                presolver.log_progress();
        }
    } catch (const SubsolveTimeout&) {
        // Continue with the reductions found so far.
    }
    presolver.log_progress();
    presolver.log_summary();

    const AnnotatedInstance& reduced = presolver.instance();
    if (auto heuristic_result = try_heuristic_colgen(reduced, presolver.objective_offset()))
        return presolver.lift(std::move(*heuristic_result));

    try {
        return presolver.lift(solve_exact(
            reduced,
            nullptr,
            nullptr,
            nullptr,
            true,
            presolver.objective_offset(),
            final_exact_deadline_,
            acceptable_factor_,
            acceptable_offset_,
            log_level_
        ));
    } catch (const std::runtime_error&) {
        if (!deadline_expired(final_exact_deadline_))
            throw;
        return presolver.lift(singleton_result(reduced));
    }
}

Result SolveContext::solve_residual(
    AnnotatedInstance instance,
    const std::vector<std::vector<int>>* const seed_columns,
    std::vector<std::vector<int>>* const generated_columns,
    const Result* const initial_solution,
    const int objective_offset
) {
    if (generated_columns != nullptr)
        generated_columns->clear();

    // Reduce subinstances like the whole instance: cutting edges inside a
    // cluster can split it into much smaller ones.
    detail::Presolver presolver(std::move(instance), *this, objective_offset);
    do {
        if (const auto trivial = solve_trivial(presolver.instance()))
            return presolver.lift(*trivial);
    } while (presolver.step().has_value());

    const AnnotatedInstance& reduced = presolver.instance();
    // Columns and solutions refer to the original leaves.
    const auto* exact_seed_columns = presolver.changed() ? nullptr : seed_columns;
    const auto* exact_initial_solution = presolver.changed() ? nullptr : initial_solution;
    auto* exact_generated_columns = presolver.changed() ? nullptr : generated_columns;
    const LogLevel residual_log_level =
        logging::enabled(log_level_, LogLevel::VERBOSE) &&
            presolver.leaves() > constants::verbose_residual_solve_leaves
        ? LogLevel::VERBOSE
        : LogLevel::QUIET;
    const auto local_deadline = residual_deadline(reduced);
    try {
        return presolver.lift(solve_exact(
            reduced,
            exact_seed_columns,
            exact_generated_columns,
            exact_initial_solution,
            local_deadline.has_value(),
            presolver.objective_offset(),
            local_deadline,
            1.0,
            0,
            residual_log_level
        ));
    } catch (const std::runtime_error& ex) {
        if (subsolve_deadline_expired(local_deadline))
            return presolver.lift(singleton_result(reduced));
        throw;
    }
}

Result solve_annotated(
    AnnotatedInstance instance,
    const std::optional<double> timeout_seconds,
    const double acceptable_factor,
    const int acceptable_offset,
    const LogLevel log_level,
    const bool heuristic_mode
) {
    SolveContext context(SolveOptions{
        .timeout_seconds = timeout_seconds,
        .acceptable_factor = acceptable_factor,
        .acceptable_offset = acceptable_offset,
        .log_level = log_level,
        .heuristic_mode = heuristic_mode,
    });
    return context.solve(std::move(instance));
}

} // namespace maffe
