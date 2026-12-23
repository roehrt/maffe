#include "config.hpp"
#include "maffe_unrooted.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compact/unrooted_blocks.hpp"
#include "compact/unrooted_model.hpp"
#include "compact/unrooted_presolve.hpp"
#include "newick/newick.hpp"
#include "scip/cons_linear.h"
#include "scip/scip.h"
#include "scip/scipdefplugins.h"
#include "util/constants.hpp"
#include "util/log.hpp"
#include "util/scip_error_log.hpp"
#include "util/scip_utils.hpp"
#include "util/union_find.hpp"

#if MAFFE_HAVE_GUROBI
#include "gurobi_c.h"
#endif

namespace maffe::experimental {
namespace {

Instance parse(const std::vector<std::string> &input) {
    Instance result;
    std::map<std::string, int> labels;
    for (const auto &text : input) {
        const auto tree = newick::parse(text);
        std::set<std::string> seen;
        for (int v = 0; v < static_cast<int>(tree.nodes.size()); ++v) {
            const auto &node = tree.nodes[v];
            if (node.children.empty()) {
                if (node.label.empty() || !seen.insert(node.label).second)
                    throw std::invalid_argument("empty or duplicate leaf label");
            } else if (node.children.size() != 2 && !(v == tree.root && node.children.size() == 3)) {
                throw std::invalid_argument("unrooted trees must be binary (root degree two or three)");
            }
        }
        if (result.trees.empty()) {
            result.labels.assign(seen.begin(), seen.end());
            for (int i = 0; i < static_cast<int>(result.labels.size()); ++i)
                labels.emplace(result.labels[i], i);
        } else if (std::vector<std::string>(seen.begin(), seen.end()) != result.labels) {
            throw std::invalid_argument("all trees must have the same leaf set");
        }
        const bool suppress = tree.nodes[tree.root].children.size() == 2;
        std::vector<int> ids(tree.nodes.size(), -1);
        int next = static_cast<int>(labels.size());
        for (int v = 0; v < static_cast<int>(tree.nodes.size()); ++v) {
            if (tree.nodes[v].children.empty())
                ids[v] = labels.at(tree.nodes[v].label);
            else if (!(suppress && v == tree.root))
                ids[v] = next++;
        }
        Graph graph(next);
        const auto connect = [&](int a, int b) {
            graph[a].push_back(b);
            graph[b].push_back(a);
        };
        for (int v = 0; v < static_cast<int>(tree.nodes.size()); ++v) {
            if (suppress && v == tree.root) {
                connect(ids[tree.nodes[v].children[0]], ids[tree.nodes[v].children[1]]);
            } else {
                for (int c : tree.nodes[v].children)
                    connect(ids[v], ids[c]);
            }
        }
        result.trees.push_back(std::move(graph));
    }
    return result;
}

using scip_utils::check;

// Both backends expose the same interface: binary or [0,1] continuous
// variables, linear rows, an all-singleton start, and the best solution.
struct Scip {
    using Var = SCIP_VAR *;
    using Row = SCIP_CONS *;
    scip_utils::Ptr owner = scip_utils::create();
    SCIP *ptr = owner.get();
    static SCIP_DECL_MESSAGEWARNING(warning) {
        scip_error_log::ignore_unused(messagehdlr, file);
        scip_error_log::log_prefixed_lines("unrooted-scip: ", msg);
    }
    Scip(int leaves, const UnrootedOptions &options) {
        scip_utils::install_message_handler(ptr, logging::enabled(options.log_level), warning);
        check(SCIPincludeDefaultPlugins(ptr));
        check(SCIPsetBoolParam(ptr, "misc/catchctrlc", FALSE));
        if (logging::enabled(options.log_level, LogLevel::VERBOSE))
            check(SCIPsetIntParam(ptr, "display/freq", constants::scip_verbose_display_frequency));
        check(SCIPcreateProbBasic(ptr, "experimental-unrooted-three-port"));
        check(SCIPaddOrigObjoffset(ptr, leaves));
    }
    double infinity() const { return SCIPinfinity(ptr); }
    Var variable(const std::string &name, double cost, bool binary = true) {
        SCIP_VAR *v = nullptr;
        check(SCIPcreateVarBasic(ptr, &v, name.c_str(), 0, 1, cost, binary ? SCIP_VARTYPE_BINARY : SCIP_VARTYPE_CONTINUOUS));
        const auto status = SCIPaddVar(ptr, v);
        SCIP_VAR *result = v;
        check(SCIPreleaseVar(ptr, &v));
        check(status);
        return result;
    }
    Row row(const std::string &name, double lower, double upper) {
        SCIP_CONS *row = nullptr;
        check(SCIPcreateConsBasicLinear(ptr, &row, name.c_str(), 0, nullptr, nullptr, lower, upper));
        const auto status = SCIPaddCons(ptr, row);
        SCIP_CONS *result = row;
        check(SCIPreleaseCons(ptr, &row));
        check(status);
        return result;
    }
    void coefficient(Row row, Var var, double value) { check(SCIPaddCoefLinear(ptr, row, var, value)); }
    void optimize(const Budget &budget) {
        SCIP_SOL *seed = nullptr;
        check(SCIPcreateSol(ptr, &seed, nullptr)); // All singletons: x=y=0.
        SCIP_Bool stored = FALSE;
        check(SCIPaddSolFree(ptr, &seed, &stored));
        budget.check();
        if (const auto remaining = budget.remaining_seconds())
            check(SCIPsetRealParam(ptr, "limits/time", *remaining));
        check(SCIPsolve(ptr));
    }
    bool optimal() const { return SCIPgetStatus(ptr) == SCIP_STATUS_OPTIMAL; }
    bool has_solution() const { return SCIPgetBestSol(ptr) != nullptr; }
    double bound() const { return SCIPgetDualbound(ptr); }
    double objective() const { return SCIPgetSolOrigObj(ptr, SCIPgetBestSol(ptr)); }
    double value(Var v) const { return SCIPgetSolVal(ptr, SCIPgetBestSol(ptr), v); }
};

#if MAFFE_HAVE_GUROBI
struct Gurobi {
    using Var = int;
    using Row = int;
    struct LinearRow {
        std::string name;
        double lower, upper;
        std::vector<int> indices;
        std::vector<double> values;
    };
    struct Deleter {
        void operator()(GRBenv *env) const noexcept { GRBfreeenv(env); }
        void operator()(GRBmodel *model) const noexcept { GRBfreemodel(model); }
    };
    std::unique_ptr<GRBenv, Deleter> env; // Must outlive the model.
    std::unique_ptr<GRBmodel, Deleter> model;
    std::vector<LinearRow> rows;
    std::vector<double> solution;
    int variables = 0, status = 0;
    double dual = 1, primal = 0;
    bool found_solution = false;
    LogLevel log_level;
    void check_grb(int code) const {
        if (code != 0)
            throw std::runtime_error("unrooted Gurobi error " + std::to_string(code) + ": " +
                                     (env ? GRBgeterrormsg(env.get()) : "environment creation failed"));
    }
    static int callback(GRBmodel *, void *data, int where, void *user) {
        const auto &solver = *static_cast<Gurobi *>(user);
        if (where == GRB_CB_MESSAGE && logging::enabled(solver.log_level)) {
            char *message = nullptr;
            if (GRBcbget(data, where, GRB_CB_MSG_STRING, &message) == 0)
                scip_error_log::log_prefixed_lines("unrooted-gurobi: ", message);
        }
        return 0;
    }
    Gurobi(int leaves, const UnrootedOptions &options) : log_level(options.log_level) {
        GRBenv *new_env = nullptr;
        const int env_status = GRBemptyenv(&new_env);
        env.reset(new_env);
        check_grb(env_status);
        check_grb(GRBsetintparam(env.get(), GRB_INT_PAR_OUTPUTFLAG, logging::enabled(log_level) ? 1 : 0));
        check_grb(GRBsetintparam(env.get(), GRB_INT_PAR_LOGTOCONSOLE, 0));
        check_grb(GRBstartenv(env.get()));
        GRBmodel *new_model = nullptr;
        const int model_status = GRBnewmodel(env.get(), &new_model, "experimental-unrooted-three-port", 0, nullptr, nullptr, nullptr, nullptr, nullptr);
        model.reset(new_model);
        check_grb(model_status);
        check_grb(GRBsetdblattr(model.get(), GRB_DBL_ATTR_OBJCON, leaves));
        check_grb(GRBsetcallbackfunc(model.get(), callback, this));
    }
    Gurobi(const Gurobi &) = delete; // The callback holds this address.
    Gurobi &operator=(const Gurobi &) = delete;
    double infinity() const { return GRB_INFINITY; }
    Var variable(const std::string &name, double cost, bool binary = true) {
        check_grb(GRBaddvar(model.get(), 0, nullptr, nullptr, cost, 0, 1, binary ? GRB_BINARY : GRB_CONTINUOUS, name.c_str()));
        return variables++;
    }
    Row row(const std::string &name, double lower, double upper) {
        rows.push_back({name, lower, upper, {}, {}});
        return static_cast<int>(rows.size()) - 1;
    }
    void coefficient(Row row, Var var, double value) {
        rows[row].indices.push_back(var);
        rows[row].values.push_back(value);
    }
    void optimize(const Budget &budget) {
        check_grb(GRBupdatemodel(model.get()));
        for (auto &row : rows) {
            budget.check();
            const bool equality = row.lower == row.upper;
            check_grb(GRBaddconstr(model.get(), static_cast<int>(row.indices.size()), row.indices.data(), row.values.data(),
                                   equality ? GRB_EQUAL : GRB_LESS_EQUAL, row.upper, row.name.c_str()));
        }
        rows.clear();
        if (variables > 0) {
            std::vector<double> start(variables, 0);
            check_grb(GRBsetdblattrarray(model.get(), GRB_DBL_ATTR_START, 0, variables, start.data()));
        }
        budget.check();
        if (const auto remaining = budget.remaining_seconds())
            check_grb(GRBsetdblparam(GRBgetenv(model.get()), GRB_DBL_PAR_TIMELIMIT, *remaining));
        check_grb(GRBoptimize(model.get()));
        check_grb(GRBgetintattr(model.get(), GRB_INT_ATTR_STATUS, &status));
        int count = 0;
        check_grb(GRBgetintattr(model.get(), GRB_INT_ATTR_SOLCOUNT, &count));
        check_grb(GRBgetdblattr(model.get(), GRB_DBL_ATTR_OBJBOUND, &dual));
        if (count > 0) {
            solution.resize(variables);
            check_grb(GRBgetdblattr(model.get(), GRB_DBL_ATTR_OBJVAL, &primal));
            if (variables > 0)
                check_grb(GRBgetdblattrarray(model.get(), GRB_DBL_ATTR_X, 0, variables, solution.data()));
            found_solution = true;
        }
    }
    bool optimal() const { return status == GRB_OPTIMAL; }
    bool has_solution() const { return found_solution; }
    double bound() const { return dual; }
    double objective() const { return primal; }
    double value(Var v) const { return solution.at(v); }
};
using Solver = Gurobi;
#else
using Solver = Scip;
#endif

using SparseRow = std::vector<std::pair<int, int>>; // Sorted (variable, coefficient) pairs.

template <class Emit>
void difference(const SparseRow &a, const SparseRow &b, Emit emit) {
    auto i = a.begin(), j = b.begin();
    while (i != a.end() || j != b.end()) {
        if (j == b.end() || (i != a.end() && i->first < j->first)) {
            emit(i->first, i->second);
            ++i;
        } else if (i == a.end() || j->first < i->first) {
            emit(j->first, -j->second);
            ++j;
        } else {
            if (i->second != j->second)
                emit(i->first, i->second - j->second);
            ++i;
            ++j;
        }
    }
}

SparseRow count_terms(const std::vector<int> &sorted_support) {
    SparseRow row;
    for (int j : sorted_support) {
        if (!row.empty() && row.back().first == j)
            ++row.back().second;
        else
            row.emplace_back(j, 1);
    }
    return row;
}

// A row with a parent is written as its difference to the parent's load. Rows
// that are parents themselves need a load variable.
struct LoadForest {
    std::vector<int> parent;
    std::vector<bool> has_load;
};

LoadForest plan_loads(const std::vector<SparseRow> &rows, std::size_t variables, const Budget &budget) {
    const int count = static_cast<int>(rows.size());
    LoadForest direct{std::vector<int>(count, -1), std::vector<bool>(count)};
    if (count == 0)
        return direct;
    std::size_t terms = 0;
    bool binary_coefficients = true;
    for (const auto &row : rows) {
        terms += row.size();
        binary_coefficients &= std::ranges::all_of(row, [](const auto &term) { return term.second == 1; });
    }
    // Dense binary rows admit cheap XOR/popcount distances. Keep this scratch
    // storage proportional to the sparse input; otherwise merge sparse rows.
    const std::size_t words = (variables + 63) / 64;
    std::vector<std::vector<std::uint64_t>> bits;
    if (binary_coefficients && words <= terms / rows.size()) {
        bits.assign(count, std::vector<std::uint64_t>(words));
        for (int r = 0; r < count; ++r)
            for (const auto &[j, _] : rows[r])
                bits[r][j / 64] |= std::uint64_t{1} << (j % 64);
    }
    // Prim's algorithm with an implicit empty root. Connecting to the root
    // emits the original row; other edges cost the difference plus two loads.
    LoadForest forest = direct;
    std::vector<int> cost;
    for (const auto &row : rows)
        cost.push_back(static_cast<int>(row.size()));
    std::vector<bool> done(count);
    for (int step = 0; step < count; ++step) {
        budget.check();
        int v = -1;
        for (int j = 0; j < count; ++j)
            if (!done[j] && (v < 0 || cost[j] < cost[v]))
                v = j;
        done[v] = true;
        for (int w = 0; w < count; ++w) {
            if (done[w] || cost[w] <= 2)
                continue;
            int distance = 2;
            if (bits.empty())
                difference(rows[v], rows[w], [&](int, int) { ++distance; });
            else
                for (std::size_t j = 0; j < words && distance < cost[w]; ++j)
                    distance += std::popcount(bits[v][j] ^ bits[w][j]);
            if (distance < cost[w]) {
                cost[w] = distance;
                forest.parent[w] = v;
            }
        }
    }
    for (int p : forest.parent)
        if (p >= 0)
            forest.has_load[p] = true;
    // Each cost counts the row's own load, which only parents have.
    std::size_t sparse_terms = 0;
    for (int r = 0; r < count; ++r)
        sparse_terms += cost[r] + static_cast<int>(forest.has_load[r]) - static_cast<int>(forest.parent[r] >= 0);
    // Extra loads can slow presolve on small gains. Use the extended form only
    // when it removes at least two thirds of the capacity coefficients.
    return sparse_terms > terms / 3 ? direct : forest;
}

// Each load equals an original capacity expression. Differences cancel shared
// coefficients; [0,1] load bounds retain the original capacities exactly.
template <class Backend>
void encode_capacities(const std::vector<SparseRow> &rows, Backend &solver,
                       const std::vector<typename Backend::Var> &variables, const Budget &budget) {
    const auto [parent, has_load] = plan_loads(rows, variables.size(), budget);
    const int count = static_cast<int>(rows.size());
    std::vector<typename Backend::Var> loads(count);
    for (int r = 0; r < count; ++r)
        if (has_load[r])
            loads[r] = solver.variable("load_" + std::to_string(r), 0, false);
    const SparseRow empty;
    for (int r = 0; r < count; ++r) {
        budget.check();
        // Leaves need no load variable: retain their capacity as an inequality.
        const auto row = solver.row("capacity_" + std::to_string(r), has_load[r] ? 0 : -solver.infinity(), has_load[r] ? 0 : 1);
        difference(rows[r], parent[r] < 0 ? empty : rows[parent[r]],
                   [&](int j, int value) { solver.coefficient(row, variables[j], value); });
        if (parent[r] >= 0)
            solver.coefficient(row, loads[parent[r]], 1);
        if (has_load[r])
            solver.coefficient(row, loads[r], -1);
    }
}

// Connections incident to each port of each state.
using Ports = std::vector<std::array<std::vector<int>, 3>>;

Ports incident_connections(const Model &model, const Budget &budget) {
    const int n = model.leaves;
    Ports ports(model.states.size());
    for (int e = 0; e < static_cast<int>(model.edges.size()); ++e) {
        budget.check();
        const auto [s, t] = model.edges[e];
        if (s >= n)
            ports[s - n][model.port(s, t)].push_back(e);
        if (t >= n)
            ports[t - n][model.port(t, s)].push_back(e);
    }
    return ports;
}

// Maps connections and state activations to merged solver columns. Columns
// that carry connections come first, followed by the remaining activations.
struct Columns {
    std::vector<int> connection, activation;
    std::vector<double> connection_costs;
    int count = 0;
};

// An activation whose port has just one connection is exactly that connection,
// including fractionally. Hence all singleton ports of a state carry the same
// flow: merge their connections transitively, and the activation with them.
Columns merge_columns(const Ports &ports, int connections) {
    UnionFind equivalent(connections);
    std::vector<int> single(ports.size(), -1); // Some connection equal to the activation.
    for (std::size_t s = 0; s < ports.size(); ++s)
        for (const auto &port : ports[s])
            if (port.size() == 1) {
                if (single[s] < 0)
                    single[s] = port.front();
                else
                    equivalent.join(single[s], port.front());
            }
    Columns columns;
    std::vector<int> ids(connections, -1);
    for (int e = 0; e < connections; ++e) {
        int &id = ids[equivalent.find(e)];
        if (id < 0) {
            id = columns.count++;
            columns.connection_costs.push_back(0);
        }
        columns.connection.push_back(id);
        --columns.connection_costs[id];
    }
    for (int e : single) {
        if (e < 0) {
            columns.activation.push_back(columns.count++);
        } else {
            columns.activation.push_back(columns.connection[e]);
            ++columns.connection_costs[columns.activation.back()];
        }
    }
    return columns;
}

// Impose that every port of a state carries its activation, omitting rows that
// vanish or repeat after merging.
template <class Backend>
void encode_balances(const Ports &ports, const Columns &columns, Backend &solver,
                     const std::vector<typename Backend::Var> &variables, const Budget &budget) {
    std::set<SparseRow> balances;
    for (std::size_t s = 0; s < ports.size(); ++s) {
        budget.check();
        for (int p = 0; p < 3; ++p) {
            std::map<int, int> terms{{columns.activation[s], -1}};
            for (int e : ports[s][p])
                ++terms[columns.connection[e]];
            SparseRow balance;
            for (const auto &[j, value] : terms)
                if (value != 0)
                    balance.emplace_back(j, value);
            if (balance.empty())
                continue;
            if (balance.front().second < 0)
                for (auto &[_, value] : balance)
                    value = -value;
            if (!balances.insert(balance).second)
                continue;
            const auto row = solver.row("port_" + std::to_string(s) + "_" + std::to_string(p), 0, 0);
            for (const auto &[j, value] : balance)
                solver.coefficient(row, variables[j], value);
        }
    }
}

// Leaf capacity is implied by its adjacent internal vertex and the port
// balances. For n <= 2 the single possible connection's bound suffices.
// Construct one tree at a time and retain only distinct internal rows.
std::vector<SparseRow> capacity_rows(const Model &model, const Columns &columns, const Budget &budget) {
    std::set<std::vector<int>> supports;
    for (int i = 0; i < static_cast<int>(model.trees.size()); ++i) {
        budget.check();
        const auto &next = model.trees[i].next;
        std::vector<std::vector<int>> usage(next.size());
        for (std::size_t s = 0; s < model.states.size(); ++s)
            usage[model.states[s].vertex[i]].push_back(columns.activation[s]);
        for (std::size_t e = 0; e < model.edges.size(); ++e) {
            budget.check();
            const auto [s, t] = model.edges[e];
            const int a = model.vertex(s, i), b = model.vertex(t, i);
            for (int v = next[a][b]; v != b; v = next[v][b])
                usage[v].push_back(columns.connection[e]);
        }
        for (std::size_t v = model.leaves; v < usage.size(); ++v) {
            budget.check();
            std::ranges::sort(usage[v]);
            if (!usage[v].empty())
                supports.insert(std::move(usage[v]));
        }
    }
    std::vector<SparseRow> rows;
    for (const auto &support : supports)
        rows.push_back(count_terms(support));
    return rows;
}

// Returns the solver variable of every connection, for reconstruction.
template <class Backend>
std::vector<typename Backend::Var> encode(const Model &model, Backend &solver, const Budget &budget) {
    const Ports ports = incident_connections(model, budget);
    const Columns columns = merge_columns(ports, static_cast<int>(model.edges.size()));
    std::vector<typename Backend::Var> variables;
    for (double cost : columns.connection_costs) {
        budget.check();
        variables.push_back(solver.variable("connection_" + std::to_string(variables.size()), cost));
    }
    for (std::size_t s = 0; s < ports.size(); ++s) {
        budget.check();
        if (columns.activation[s] == static_cast<int>(variables.size()))
            variables.push_back(solver.variable("state_" + std::to_string(s), 1));
    }
    encode_balances(ports, columns, solver, variables, budget);
    encode_capacities(capacity_rows(model, columns, budget), solver, variables, budget);
    std::vector<typename Backend::Var> connections;
    for (int j : columns.connection)
        connections.push_back(variables[j]);
    return connections;
}

std::string quote(const std::string &label) {
    if (label.find_first_of(" \t\r\n(),:;[]") == std::string::npos)
        return label;
    return "'" + label + "'";
}

enum class Top { TWO_CHILDREN, THREE_CHILDREN };

std::string induced_subtree(const Instance &instance, const std::vector<int> &block, const Top top = Top::TWO_CHILDREN) {
    if (block.size() == 1)
        return quote(instance.labels[block[0]]) + ";";
    Graph graph = instance.trees.front();
    std::vector<bool> keep(graph.size());
    for (int a : block)
        keep[a] = true;
    std::vector<int> degree;
    for (const auto &neighbours : graph)
        degree.push_back(static_cast<int>(neighbours.size()));
    std::vector<int> todo;
    for (int v = 0; v < static_cast<int>(graph.size()); ++v)
        if (degree[v] <= 1 && !keep[v])
            todo.push_back(v);
    while (!todo.empty()) {
        const int v = todo.back();
        todo.pop_back();
        degree[v] = 0;
        for (int w : graph[v])
            if (degree[w] > 0) {
                --degree[w];
                if (degree[w] == 1 && !keep[w])
                    todo.push_back(w);
            }
    }
    const auto branch = [&](this auto &&self, int v, int parent) -> std::string {
        if (keep[v])
            return quote(instance.labels[v]);
        std::vector<std::string> parts;
        for (int w : graph[v])
            if (w != parent && degree[w] > 0)
                parts.push_back(self(w, v));
        if (parts.size() == 1)
            return parts[0];
        if (parts.size() != 2)
            throw std::logic_error("invalid induced subtree");
        return "(" + parts[0] + "," + parts[1] + ")";
    };
    // Serialize from the first leaf's edge, or from the inner vertex next to it.
    const int a = block.front();
    std::string rest = branch(graph[a].front(), a);
    if (top == Top::THREE_CHILDREN && block.size() > 2)
        rest = rest.substr(1, rest.size() - 2);
    return "(" + quote(instance.labels[a]) + "," + rest + ");";
}

void set_partition(UnrootedResult &result, const Instance &instance, const Blocks &blocks) {
    for (const auto &block : blocks) {
        auto &labels = result.partition.emplace_back();
        for (int a : block)
            labels.push_back(instance.labels[a]);
        result.forest.push_back(induced_subtree(instance, block));
    }
    result.objective = static_cast<double>(blocks.size());
}

// Leaf sets of the components formed by the selected connections.
template <class Backend>
Blocks selected_blocks(const Model &model, const Backend &solver,
                       const std::vector<typename Backend::Var> &connections) {
    UnionFind components(model.leaves + static_cast<int>(model.states.size()));
    for (std::size_t e = 0; e < model.edges.size(); ++e)
        if (solver.value(connections[e]) > 0.5)
            components.join(model.edges[e].first, model.edges[e].second);
    std::map<int, std::vector<int>> groups;
    for (int a = 0; a < model.leaves; ++a)
        groups[components.find(a)].push_back(a);
    Blocks blocks;
    for (auto &[_, block] : groups)
        blocks.push_back(std::move(block));
    return blocks;
}

// Solve the block packing directly. Leaves outside selected blocks are alone.
template <class Backend>
std::vector<typename Backend::Var> encode_packing(const BlockPacking &packing, Backend &solver) {
    std::vector<typename Backend::Var> variables;
    for (const auto &block : packing.blocks)
        variables.push_back(solver.variable("block_" + std::to_string(variables.size()), 1.0 - static_cast<double>(block.size())));
    for (std::size_t r = 0; r < packing.capacities.size(); ++r) {
        const auto row = solver.row("capacity_" + std::to_string(r), -solver.infinity(), 1);
        for (int b : packing.capacities[r])
            solver.coefficient(row, variables[b], 1);
    }
    return variables;
}

Blocks singletons(int leaves) {
    Blocks blocks;
    for (int a = 0; a < leaves; ++a)
        blocks.push_back({a});
    return blocks;
}

struct Solution {
    Blocks blocks;
    double lower_bound = 1;
    bool optimal = false;
};

// Solve a presolved instance without common splits. Keeps the given blocks if
// time runs out before the solver starts.
void solve_model(Solution &solution, const Instance &instance, const UnrootedOptions &options, const Budget &budget) {
    const int n = static_cast<int>(instance.labels.size());
    const bool log = logging::enabled(options.log_level);
    const auto model = build(instance, budget);
    const auto packing = pack_blocks(instance, model, budget);
    budget.check();
    Solver solver(n, options);
    const auto variables = packing ? encode_packing(*packing, solver) : encode(model, solver, budget);
    if (log && packing)
        logging::line("unrooted packing: enumerated=", packing->enumerated, " blocks=", packing->blocks.size(),
                      " capacities=", packing->capacities.size());
    else if (log)
        logging::line("unrooted model: states=", model.states.size(), " connections=", variables.size());
    solver.optimize(budget);
    solution.optimal = solver.optimal();
    // Every forest has an integral number of blocks.
    solution.lower_bound = std::max(1.0, std::ceil(solver.bound() - 1e-5));
    if (!solver.has_solution())
        return;
    if (packing) {
        solution.blocks.clear();
        std::vector<bool> covered(n);
        for (std::size_t b = 0; b < variables.size(); ++b)
            if (solver.value(variables[b]) > 0.5) {
                solution.blocks.push_back(packing->blocks[b]);
                for (int v : packing->blocks[b])
                    covered[v] = true;
            }
        for (int v = 0; v < n; ++v)
            if (!covered[v])
                solution.blocks.push_back({v});
    } else {
        solution.blocks = selected_blocks(model, solver, variables);
    }
    if (std::abs(static_cast<double>(solution.blocks.size()) - solver.objective()) > 1e-5)
        throw std::logic_error("unrooted forest objective does not match model");
}

Solution solve_instance(const Instance &instance, const UnrootedOptions &options, const Budget &budget);

// Let S|L be a split of every tree. Write S+ for S plus a leaf p standing in for
// L, and vice versa. A forest either has no block across the split, or joins the
// blocks of p in forests of S+ and L+. Since opt(S) <= opt(S+) <= opt(S) + 1:
// - If opt(S+) = opt(S), then p can join a block for free, and the optimum is
//   opt(S) + opt(L+) - 1.
// - Otherwise joining across the split never helps: it is opt(S) + opt(L).
// So only the smaller side S needs two solves.
Solution solve_split(const Instance &instance, const std::vector<int> &small, const std::vector<int> &large,
                     const UnrootedOptions &options, const Budget &budget) {
    const auto solve = [&](std::vector<int> leaves, const Budget &limit) {
        Solution solution = solve_instance(induced_instance(instance, leaves), options, limit);
        for (auto &block : solution.blocks)
            for (int &v : block)
                v = leaves[v];
        return solution;
    };
    const auto with = [](std::vector<int> leaves, int leaf) {
        leaves.push_back(leaf);
        return leaves;
    };
    // Remove the stand-in leaf p and return the rest of its block.
    const auto detach = [](Blocks &blocks, int p) {
        const auto it = std::ranges::find_if(blocks, [&](const auto &block) { return std::ranges::contains(block, p); });
        auto rest = std::move(*it);
        blocks.erase(it);
        std::erase(rest, p);
        return rest;
    };
    const double share = static_cast<double>(small.size()) / static_cast<double>(2 * small.size() + large.size());
    Solution result = solve(small, budget.fraction(share));
    Solution extended = solve(with(small, large.front()), budget.fraction(share));
    const bool exact = result.optimal && extended.optimal;
    const bool join = exact && extended.blocks.size() == result.blocks.size();
    Solution rest = solve(join ? with(large, small.front()) : large, budget);
    if (join) {
        auto block = detach(rest.blocks, small.front());
        if (!block.empty()) {
            const auto other = detach(extended.blocks, large.front());
            block.insert(block.end(), other.begin(), other.end());
            rest.blocks.push_back(std::move(block));
            result.blocks = std::move(extended.blocks);
        }
    }
    // Without both optima of S, the split still saves at most one block.
    result.lower_bound = std::max(1.0, result.lower_bound + rest.lower_bound - (join || !exact ? 1 : 0));
    result.optimal = exact && rest.optimal;
    std::ranges::move(rest.blocks, std::back_inserter(result.blocks));
    return result;
}

Solution solve_instance(const Instance &instance, const UnrootedOptions &options, const Budget &budget) {
    Solution result{.blocks = singletons(static_cast<int>(instance.labels.size()))};
    try {
        const auto presolved = presolve(instance, budget);
        const auto &reduced = presolved.instance;
        const int n = static_cast<int>(reduced.labels.size());
        if (logging::enabled(options.log_level))
            logging::line("unrooted presolve: trees=", reduced.trees.size(), " leaves=", instance.labels.size(), "->", n);
        Solution solution{.blocks = singletons(n)};
        result.blocks = presolved.lift(solution.blocks);
        if (n == 1) {
            solution.optimal = true;
        } else if (const auto small = balanced_common_split(reduced); !small.empty()) {
            std::vector<int> large;
            for (int v = 0; v < n; ++v)
                if (!std::ranges::contains(small, v))
                    large.push_back(v);
            if (logging::enabled(options.log_level))
                logging::line("unrooted split: leaves=", small.size(), "+", large.size());
            solution = solve_split(reduced, small, large, options, budget);
        } else {
            solve_model(solution, reduced, options, budget);
        }
        result = {presolved.lift(std::move(solution.blocks)), solution.lower_bound, solution.optimal};
    } catch (const TimedOut &) {
        // The incumbent remains valid if time runs out before the solver starts.
    }
    return result;
}

} // namespace

UnrootedResult solve_unrooted(const std::vector<std::string> &input, const UnrootedOptions &options) {
    const auto start = Clock::now();
    const Budget budget(start, options.timeout_seconds);
    if (input.size() < 2)
        throw std::invalid_argument("unrooted mode requires at least two trees");
    const Instance instance = parse(input);
    if (logging::enabled(options.log_level))
        logging::line("experimental unrooted compact: trees=", input.size(), " leaves=", instance.labels.size());
    const Solution solution = solve_instance(instance, options, budget);
    UnrootedResult result;
    set_partition(result, instance, solution.blocks);
    result.optimal = solution.optimal;
    result.lower_bound = solution.lower_bound;
    if (logging::enabled(options.log_level))
        logging::line("unrooted result: objective=", result.objective, " lower-bound=", result.lower_bound,
                      " optimal=", result.optimal, " time-s=", seconds(Clock::now() - start));
    return result;
}

std::vector<std::string> induced_forest_unrooted(
    const std::string &tree,
    const std::vector<std::vector<std::string>> &partition) {
    const Instance instance = parse({tree});
    std::vector<std::string> forest;
    for (const auto &leaves : partition) {
        if (leaves.empty())
            throw std::invalid_argument("subtree needs at least one leaf");
        std::set<int> block;
        for (const auto &leaf : leaves) {
            const auto it = std::ranges::lower_bound(instance.labels, leaf);
            if (it == instance.labels.end() || *it != leaf)
                throw std::invalid_argument("unknown leaf name");
            block.insert(static_cast<int>(it - instance.labels.begin()));
        }
        forest.push_back(induced_subtree(instance, {block.begin(), block.end()}, Top::THREE_CHILDREN));
    }
    return forest;
}

} // namespace maffe::experimental
