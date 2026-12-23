#pragma once

#include "compact/unrooted_presolve.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace maffe::experimental {

// All-pairs first steps and LCAs under an arbitrary indexing root. Neither the
// median nor a connection's path depends on this indexing root.
struct TreeIndex {
    std::vector<std::vector<int>> next, lca;
    std::vector<int> depth;
    TreeIndex(const Graph &graph, const Budget &budget)
        : next(graph.size(), std::vector<int>(graph.size())), lca(next), depth(graph.size()) {
        std::vector<std::pair<int, int>> stack{{0, -1}};
        while (!stack.empty()) {
            const auto [v, p] = stack.back();
            stack.pop_back();
            for (int w : graph[v])
                if (w != p) {
                    depth[w] = depth[v] + 1;
                    stack.emplace_back(w, v);
                }
        }
        for (int s = 0; s < static_cast<int>(graph.size()); ++s) {
            budget.check();
            std::vector<std::array<int, 4>> todo{{s, -1, s, s}};
            while (!todo.empty()) {
                const auto [v, p, first, top] = todo.back();
                todo.pop_back();
                next[s][v] = first;
                lca[s][v] = top;
                for (int w : graph[v])
                    if (w != p)
                        todo.push_back({w, v, v == s ? w : first, depth[w] < depth[top] ? w : top});
            }
        }
    }
    int median(int a, int b, int c) const {
        int m = lca[a][b];
        for (int v : {lca[a][c], lca[b][c]})
            if (depth[v] > depth[m])
                m = v;
        return m;
    }
};

struct State {
    std::vector<int> vertex;
    std::array<std::vector<int>, 3> ports;
    auto operator<=>(const State &) const = default;
};

struct Model {
    int leaves;
    std::vector<TreeIndex> trees;
    std::vector<State> states;
    std::vector<std::pair<int, int>> edges; // Sorted and distinct; indexed by connection.
    int vertex(int s, int i) const { return s < leaves ? s : states[s - leaves].vertex[i]; }
    // State of the triple a < b < c.
    int triple(int a, int b, int c) const { return triples[offsets[c] + pairs[b] + a]; }
    // Whether all trees induce the same topology on a < b < c < d. Equal states
    // for two overlapping triples put their differing leaves in the same port in
    // every tree, proving a common split. The complementary pair then coincides.
    bool agrees(int a, int b, int c, int d) const {
        const int abc = triple(a, b, c);
        return abc == triple(a, b, d) || abc == triple(a, c, d) || abc == triple(b, c, d);
    }
    int port(int s, int t) const {
        const auto &state = states.at(s - leaves);
        for (int p = 0; p < 3; ++p) {
            bool matches = true;
            for (int i = 0; i < static_cast<int>(trees.size()); ++i)
                matches &= state.ports[p][i] == trees[i].next[vertex(s, i)][vertex(t, i)];
            if (matches)
                return p;
        }
        throw std::logic_error("unrooted connection has inconsistent ports");
    }
    // Colexicographic rank: C(c,3) + C(b,2) + a for a < b < c.
    // Store exactly one state ID per triple, without ordered-map nodes.
    std::vector<std::size_t> pairs, offsets;
    std::vector<int> triples;
};

Model build(const Instance &instance, const Budget &budget);

} // namespace maffe::experimental
