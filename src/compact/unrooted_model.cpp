#include "compact/unrooted_model.hpp"

#include <algorithm>
#include <map>
#include <set>

namespace maffe::experimental {

Model build(const Instance &instance, const Budget &budget) {
    const int n = static_cast<int>(instance.labels.size());
    Model model{.leaves = n, .trees = {}, .states = {}, .edges = {}, .pairs = {}, .offsets = {}, .triples = {}};
    for (const auto &tree : instance.trees)
        model.trees.emplace_back(tree, budget);
    std::map<State, int> states;
    auto &pairs = model.pairs, &offsets = model.offsets;
    pairs.resize(n + 1);
    offsets.resize(n + 1);
    for (int c = 1; c <= n; ++c) {
        pairs[c] = pairs[c - 1] + c - 1;
        offsets[c] = offsets[c - 1] + pairs[c - 1];
    }
    model.triples.resize(offsets[n]);
    std::set<std::pair<int, int>> edges;
    const auto connect = [&](int s, int t) { edges.emplace(std::min(s, t), std::max(s, t)); };
    for (int a = 0; a < n; ++a) {
        budget.check();
        for (int b = a + 1; b < n; ++b) {
            connect(a, b);
            for (int c = b + 1; c < n; ++c) {
                State state;
                for (const auto &tree : model.trees) {
                    const int m = tree.median(a, b, c);
                    state.vertex.push_back(m);
                    state.ports[0].push_back(tree.next[m][a]);
                    state.ports[1].push_back(tree.next[m][b]);
                    state.ports[2].push_back(tree.next[m][c]);
                }
                std::ranges::sort(state.ports);
                auto [it, inserted] = states.emplace(state, n + static_cast<int>(model.states.size()));
                if (inserted)
                    model.states.push_back(std::move(state));
                const int s = it->second;
                model.triples[offsets[c] + pairs[b] + a] = s;
                for (int v : {a, b, c})
                    connect(s, v);
            }
        }
    }
    // Every suppressed internal edge has two witnessing leaves on each side.
    // For a shared split ab|cd, states abc and abd coincide, as do acd and
    // bcd. Conversely, equal states for two overlapping triples put their
    // differing leaves in the same port in every tree, proving that split.
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) {
            budget.check();
            for (int c = b + 1; c < n; ++c) {
                const int abc = model.triple(a, b, c);
                for (int d = c + 1; d < n; ++d) {
                    const int abd = model.triple(a, b, d);
                    const int acd = model.triple(a, c, d);
                    const int bcd = model.triple(b, c, d);
                    if (abc == abd)
                        connect(abc, acd);
                    else if (abc == acd || abc == bcd)
                        connect(abc, abd);
                }
            }
        }
    }
    model.edges.assign(edges.begin(), edges.end());
    return model;
}

} // namespace maffe::experimental
