#include "reductions/detail/presolve.hpp"

#include "util/constants.hpp"
#include "util/log.hpp"

#include <algorithm>
#include <format>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace maffe::detail {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::string_view kHeader =
    "presolve:   time | round | leaves | dualbound | cherry | chain | 3-2 | 5-3 | cuts | cluster | #sub | maxsub";

[[nodiscard]] double seconds_since(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// What the rules need to know about the instance to decide whether they apply.
struct Shape {
    bool two_trees = false;
    bool has_cut = false;
    bool has_forced = false;

    [[nodiscard]] bool clean() const { return !has_cut && !has_forced; }
    [[nodiscard]] bool two_forests() const { return two_trees && !has_forced; }
};

struct RuleEntry {
    Rule rule;
    bool (*applies)(const Shape& shape);
};

// The rules by priority; after every hit the search starts again at the top.
// Clusters come before the cutting rules, since cuts can destroy clusters.
// Once there are cuts, the cutting rules finish first instead: searching for
// clusters after every cutting step was slower and left slightly more leaves.
constexpr std::array rules_by_priority{
    RuleEntry{Rule::CHERRY, [](const Shape& s) { return s.clean() || s.two_forests(); }},
    RuleEntry{Rule::CHAIN, [](const Shape& s) { return s.clean(); }},
    RuleEntry{Rule::CLUSTER, [](const Shape& s) { return s.clean(); }},
    RuleEntry{Rule::THREE_TWO, [](const Shape& s) { return s.two_forests(); }},
    RuleEntry{Rule::FIVE_THREE, [](const Shape& s) { return s.two_forests(); }},
    RuleEntry{Rule::CUT_PROPAGATION, [](const Shape& s) { return s.two_forests(); }},
    RuleEntry{Rule::CLUSTER, [](const Shape& s) { return s.two_forests(); }},
};

[[nodiscard]] std::optional<Reduced> try_rule(
    const Rule rule,
    const AnnotatedInstance& instance,
    SolveContext& context,
    const int objective_offset
) {
    switch (rule) {
    case Rule::CHERRY:
        return try_cherry_picking(instance);
    case Rule::CHAIN:
        return try_chain_rule(instance);
    case Rule::CLUSTER:
        context.check_timeout();
        // For two trees, the cut-aware reduction finds every normal cluster and more.
        return instance.trees.size() == 2
            ? try_cut_aware_cluster_reduction(instance, context, objective_offset)
            : try_cluster_reduction(instance, context, objective_offset);
    case Rule::THREE_TWO:
        return try_three_two_reduction(instance);
    case Rule::FIVE_THREE:
        return try_five_three_reduction(instance);
    case Rule::CUT_PROPAGATION:
        return try_cut_propagation(instance);
    }
    std::unreachable();
}

[[nodiscard]] bool has_edge_state(const AnnotatedInstance& instance, const EdgeState state) {
    return std::ranges::any_of(instance.trees, [&](const Tree& tree) {
        return std::ranges::contains(tree.edge_state, state);
    });
}

} // namespace

Presolver::Presolver(AnnotatedInstance instance, SolveContext& context, const int objective_offset)
    : instance_(std::move(instance)),
      context_(context),
      objective_offset_(objective_offset),
      initial_leaves_(leaves()) {
    update_edge_states();
}

std::optional<Rule> Presolver::step() {
    const Shape shape{.two_trees = instance_.trees.size() == 2, .has_cut = has_cut_, .has_forced = has_forced_};
    for (const auto& [rule, applies] : rules_by_priority) {
        RuleState& state = rules_[static_cast<std::size_t>(rule)];
        if (state.failed_version == version_ || !applies(shape))
            continue;
        const auto start = Clock::now();
        std::optional<Reduced> reduced = try_rule(rule, instance_, context_, objective_offset_);
        state.seconds += seconds_since(start);
        if (reduced.has_value()) {
            apply(rule, std::move(*reduced));
            return rule;
        }
        state.failed_version = version_;
    }
    return std::nullopt;
}

void Presolver::apply(const Rule rule, Reduced reduced) {
    const int old_leaves = leaves();
    instance_ = std::move(reduced.instance);
    if (std::ranges::any_of(instance_.trees, [&](const Tree& tree) { return tree.leaves() != leaves(); }))
        throw std::runtime_error("a reduction produced trees with different leaf counts");
    lifts_.push_back(std::move(reduced.lift));
    objective_offset_ += reduced.objective_offset;
    ++version_;
    update_edge_states();

    const bool cuts_edges = rule == Rule::THREE_TWO || rule == Rule::FIVE_THREE || rule == Rule::CUT_PROPAGATION;
    rules_[static_cast<std::size_t>(rule)].hits += cuts_edges ? reduced.reduction_count : old_leaves - leaves();
    subinstances_ += reduced.subinstance_count;
    largest_subinstance_ = std::max(largest_subinstance_, reduced.largest_subinstance);
    subinstance_seconds_ += reduced.subinstance_seconds;
}

void Presolver::update_edge_states() {
    has_cut_ = has_edge_state(instance_, EdgeState::CUT);
    has_forced_ = has_edge_state(instance_, EdgeState::FORCED);
}

Result Presolver::lift(Result result) {
    for (Lift& lift : lifts_ | std::views::reverse)
        result = lift(std::move(result));
    return result;
}

void Presolver::log_header() const {
    if (!logging::enabled(context_.log_level()))
        return;
    logging::line(kHeader);
    logging::line(std::format(
        "presolve: {:5.1f}s | {:>5} | {:>6} | {:>9} |    n/a |   n/a | n/a | n/a |  n/a |     n/a |  n/a |    n/a",
        0.0, 0, leaves(), objective_offset_));
}

void Presolver::log_progress() {
    if (!logging::enabled(context_.log_level()))
        return;
    std::array<int, rule_count> hits{};
    for (std::size_t i = 0; i < rule_count; ++i)
        hits[i] = rules_[i].hits - std::exchange(rules_[i].logged_hits, rules_[i].hits);
    const int subinstances = std::exchange(subinstances_, 0);
    const int largest_subinstance = std::exchange(largest_subinstance_, 0);
    if (std::ranges::all_of(hits, [](const int count) { return count == 0; }))
        return;

    ++logged_rows_;
    if (logged_rows_ % constants::presolve_header_repeat_rounds == 0)
        logging::line(kHeader);
    const auto count = [&](const Rule rule) { return hits[static_cast<std::size_t>(rule)]; };
    logging::line(std::format(
        "presolve: {:5.1f}s | {:>5} | {:>6} | {:>9} | {:>6} | {:>5} | {:>3} | {:>3} | {:>4} | {:>7} | {:>4} | {:>6}",
        seconds_since(start_),
        logged_rows_,
        leaves(),
        objective_offset_,
        count(Rule::CHERRY),
        count(Rule::CHAIN),
        count(Rule::THREE_TWO),
        count(Rule::FIVE_THREE),
        count(Rule::CUT_PROPAGATION),
        count(Rule::CLUSTER),
        subinstances,
        largest_subinstance));
}

void Presolver::log_summary() const {
    if (!logging::enabled(context_.log_level()))
        return;
    const int removed = initial_leaves_ - leaves();
    const double removed_percent = initial_leaves_ > 0 ? 100.0 * removed / initial_leaves_ : 0.0;
    const auto seconds = [&](const Rule rule) { return rules_[static_cast<std::size_t>(rule)].seconds; };
    logging::line("presolve: summary");
    logging::line(std::format("presolve:   total      {:.1f}s   rounds={}", seconds_since(start_), logged_rows_));
    logging::line(std::format("presolve:   dualbound  {}", objective_offset_));
    logging::line(std::format(
        "presolve:   leaves     {} -> {} removed={} ({:.1f}%)", initial_leaves_, leaves(), removed, removed_percent));
    logging::line(std::format(
        "presolve:   simple     cherry={:.3f}s chain={:.3f}s 3-2={:.3f}s 5-3={:.3f}s cuts={:.3f}s",
        seconds(Rule::CHERRY),
        seconds(Rule::CHAIN),
        seconds(Rule::THREE_TWO),
        seconds(Rule::FIVE_THREE),
        seconds(Rule::CUT_PROPAGATION)));
    logging::line(std::format("presolve:   cluster    {:.3f}s", seconds(Rule::CLUSTER)));
    logging::line(std::format("presolve:   subsolves  {:.3f}s   included in cluster time", subinstance_seconds_));
}

} // namespace maffe::detail
