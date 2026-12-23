# maffe

`maffe` is an exact and heuristic solver for the maximum agreement forest problem on two or more rooted bifurcating phylogenetic trees.
It won first place in all three tracks (Exact, Heuristic, Lower Bound) of the [PACE Challenge 2026](https://pacechallenge.org/2026/).

> [!NOTE]
> The implementation was assisted by OpenAI’s Codex with GPT 5.4 and GPT
> 5.5. We extensively tested the solver with fuzzing and [STRIDE instances](https://pace2026.imada.sdu.dk/) and take responsibility for
> its correctness.
> Since version 0.2.0, Claude Opus 5.5 and later versions have been used for coding and also to find ideas for
> improving the presolve.

- **New in version 0.2.0:** New cut propagation reduction rule, faster presolve overall, and an updated Python interface.
- **New in version 0.1.1:** Unrooted trees are supported experimentally.

## Python Library

Install from PyPI via:

```sh
pip install maffe
```

Usage example:

```python
import maffe

trees = ["((a,b),(c,d));", "((a,c),(b,d));"]
partition = maffe.solve(trees)
print(partition) # [['a', 'b'], ['c'], ['d']]
forest = maffe.induced_forest(trees[0], partition)
print(forest) # ['(a,b);', 'c;', 'd;']

distance = maffe.rspr_dist(*trees)
print(distance) # 2
```

For unrooted trees, use `solve` with `rooted=False`.
Unrooted support is experimental and not as strong as the rooted one.

```python
trees = ["(a,b,(c,d));", "(a,c,(b,d));"]
partition = maffe.solve(trees, rooted=False)
forest = maffe.induced_forest(trees[0], partition, rooted=False)

distance = maffe.tbr_dist(*trees)
print(distance) # 1
```

## Build From Source

### Dependencies

- C++23 compiler
- Meson >= 1.3
- Ninja
- CMake
- Git
- pkg-config
- patch

The solver depends on SCIP Optimization Suite 10.0.2 and HiGHS 1.15.1.
The competition build also uses ConicBundle for the heuristic solver.
The Meson build script will automatically download and build all required solver dependencies.
Optionally, use Gurobi as the (I)LP backend with `-Dgurobi=enabled` and build the Python bindings with `-Dpython=true`.

### Build

On Debian/Ubuntu:

```sh
sudo apt-get update
sudo apt-get install -y build-essential meson ninja-build cmake git pkg-config patch
```

Configure and build:

```sh
meson setup build --buildtype=release
meson compile -C build
```

Run the solver with:

```sh
./build/maffe < instance.trees
```

where `instance.trees` contains a list of bifurcating phylogenetic trees.

The build also creates `maffe-unrooted`, our experimental solver for unrooted trees.

### Competition Build

To build static binaries in the competition configuration (optil.io and PACE Challenge 2026), use the Docker build script:

```sh
./scripts/build_competition.sh
```

This writes `maffe-exact`, `maffe-heuristic`, and `maffe-lowerbound` to `dist-competition/`.
However, we recommend the default build.

To build the version used at PACE 2026, check out commit [`eb55f1a`](https://github.com/roehrt/maffe/tree/eb55f1a3c5c1a7c47e7d5f97c1c2d8943171875c):

```sh
git checkout eb55f1a
```

## Citation

If you use `maffe`, please cite:

```bibtex
@inproceedings{HoofR26,
  author    = {Anton Hoof and
               Tobias R{\"{o}}hr},
  editor    = {Tuukka Korhonen and Michael Lampis},
  title     = {{PACE} Solver Description: {Maffe} - A Lagrangian Approach to
               Maximum Agreement Forests},
  booktitle = {21st International Symposium on Parameterized and Exact Computation,
               {IPEC} 2026, L'Aquila, Italy, September 2-4, 2026},
  series    = {LIPIcs},
  pages     = {33:1--33:4},
  publisher = {Schloss Dagstuhl - Leibniz-Zentrum f{\"u}r Informatik},
  year      = {2026},
  url       = {https://doi.org/10.4230/LIPIcs.IPEC.2026.33},
  doi       = {10.4230/LIPIcs.IPEC.2026.33}
}
```
