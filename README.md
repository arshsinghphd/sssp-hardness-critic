# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** `TODO` marks pending work. Numbers will come only from
> actual runs.

## Summary

I want to find which graphs are hardest for a shortest-path algorithm
that allows negative weights. A search changes graphs step by step to
make them harder. A small neural network, the **edge critic**,
predicts how much each change adds. My central question: does the
critic find hard graphs faster than a search without it?

## How this project started

It began with a study of Fineman's negative-weight SSSP algorithm
([arXiv:2311.02520](https://arxiv.org/abs/2311.02520)), implemented
as `fineman.py`, and the idea of measuring difficulty through
*betweenness*. Its speedup needs enormous graphs, so
the target moved to the practical hybrid Bellman–Ford–Dijkstra
algorithm (BFD) of Dinitz and Itzhak.

## Background

**BFD** (Dinitz and Itzhak, 2017) runs Dijkstra's algorithm in
**rounds**, keeping tentative distances between rounds instead of
resetting them. If a negative edge lowers a vertex's distance after
that vertex was taken, the correction waits for the next round. BFD
stops after a round that changes nothing, or reports a reachable
negative cycle if the last allowed round still changes something.

**neg(G)** counts the negative edges BFD has to pay for: for each
vertex, the fewest negative edges on a shortest path to it, *not
counting the path's first and last edges*; neg(G) is the maximum
over vertices. **Theorem 3.4:** without a reachable negative cycle,
BFD needs **at most** neg(G) + 2 rounds.

**The bound is not exact.** On this graph, neg(G) = 1, so the bound
allows 3 rounds, but BFD takes 2:

```
        2        -1        3        -2
   s ------> a ------> b ------> c ------> d
   |                                       ^
   +-------------------10------------------+
```

The edge a → b lowers b's distance *before* b is taken, so nothing
waits. Actual work depends on vertex order, which a critic may
capture better than the bound.

**A known worst case** (Section 6): a path
s → v₀ → … → v_k → v with edges of weight −2, plus edges s → v_i of
weight 2k − i, takes exactly k + 2 = |V| − 1 rounds, the maximum.

## Method

### BFD implementation (`bfd.py`)

Follows the paper's Section 2, plus: vertices whose distance has not
changed since their last scan are skipped (Section 4, which shows
this changes no round's distances); ties go to the smaller vertex
index; the round cap is max(n − 1, 2), since the paper's n − 1
assumes n ≥ 3. BFD is deterministic, so one run gives a graph's exact
score. It returns `(dist, work, has_negative_cycle)`; on a negative
cycle, `dist` is `None` but the work is still returned.

### Difficulty score

`bfd` reports raw operation counts. Rounds cannot be the score: a
reachable negative cycle forces the maximum number of rounds
(Fact 3.1(3)), so such graphs would tie. The score is the pessimistic
RAM-model cost (CLRS, Section 2.2), computed in `metrics.py`:
relaxations + (pops + pushes) × max(1, ⌈log₂ n⌉) + heapified + rounds.

### Graphs

**Negative cycles are included.** Solving SSSP means returning either
the distances or "a negative cycle is reachable" (CLRS, Section
22.1).
`random_graph(n, m, k, seed=...)` gives a simple graph with exactly
m edges, k negative, reproducible from its arguments. Weights are
integers, so comparisons are exact. Negative weights lie in
[−1000, −1] and uphill non-negative weights in [0, 1000]. A downhill
edge (u, v) gets a weight in [p(u) − p(v), max(1000, p(u) − p(v))],
so it pays back its drop in potential. Potentials are drawn from
0 to max(n, 1001) − 1, so the largest drop is that value. For n ≤ 1001
every weight lies in [−1000, 1000]. For n = 1024, downhill weights can
reach 1023.
Following Cherkassky and Goldberg:

1. **Skeleton without negative cycles.** Each vertex gets a distinct
   integer p(v), each edge a weight w′ ≥ 0, and
   w(u, v) = w′(u, v) + p(u) − p(v). Around a cycle the p terms
   cancel, so no cycle is negative. By Johnson's reweighting (CLRS,
   Section 23.3), every graph without a negative cycle has this form
   with some potentials. The generator draws distinct potentials,
   which may exclude some graphs (open).
   An edge can be negative only if p(v) > p(u), so negative edges
   form a DAG and k ≤ n(n − 1)/2.
2. **Reachability.** A random cycle through all vertices makes every
   vertex reachable from s, so m ≥ n. Uphill edges of the cycle are
   used first as negatives, since that adds no edges.
3. **Planted negative cycles,** where wanted: cycles of weight-0
   edges plus one −1 edge. `TODO`: count, length, and how they
   count toward k.

### Searches

All searches share one MAP-Elites loop (Mouret and Clune, 2015).
Graphs are binned by m/n, k/n, and whether they have a negative
cycle; each bin keeps its hardest graph. The searches differ only in
how they choose mutations: **random**, a **hand-written rule**
(`TODO`: e.g. lengthen chains of negative edges mid-path), or the
**critic**. Each step mutates a random elite. A child with a negative
cycle or unreachable vertex is discarded and retried; only valid
children count.

### Grid

The grid has 18 rows for m/n and 35 columns for k/n, so 630 cells. Rows
are bins of m/n from a fixed list, with the top bin open above 384. Columns are a
zero-k column plus 34 bins of k/n, with edges built from powers of 2 and
1.5 times powers of 2, from 1/512 up to 192. The last bin is open above.
A fixed list keeps each bin's meaning the same at every size.

Each cell gets one starting graph. Its m is drawn at random from its
row. Its k is drawn at random from the whole numbers in its column, so
the seed gives a reproducible grid. Cells that cannot be filled stay
empty: rows where m exceeds n(n − 1), columns with no whole k, and a few
sparse cells where the generator cannot place k negative edges.

### Edge critic

A small PyTorch network trained on single-edge experiments: add one
edge, score before and after, predict the change from the edge's
features. `TODO`: features and model shape.

### Evaluation

- The critic is tested on held-out graphs (split by graph).
- Sizes are n = 32, 48, 64, 96, 128, 192, 256, 384, 512 (powers of 2 and
  1.5 steps). Searches run over 5 to 10
  seeds, reporting spread and averages. `TODO`: mutations per run.
- **Known hard instances as ground truth.** The contribution is the
  search method, not new hard graphs. The Section 6 graph and the
  BAD instances (see Cassis
  et al.) allow sharper tests: does critic-guided search reach them
  in fewer BFD calls?

## Results

`TODO`: a figure, a results table, what the critic learned, and the
`fineman.py` check.

## Limitations

Work is counted operations in Python, not wall-clock time; counts
depend on the documented implementation choices; results hold only
for the sizes tested. The generator has its own biases: negatives
favour backbone edges, downhill edges are heavy, and requests with
k close to m on sparse graphs can fail.

## Repository

`bfd.py` (BFD), `metrics.py` (search score), `graphs.py` (helpers,
reference Bellman–Ford, generator), `search.py` (cell lookup, starting
grid, mutations, search loop), `storage.py` (JSON and CSV output),
`test_bfd.py`, `test_graphs.py`, `test_search.py`, `test_grid_sizes.py`,
`annotated-references.md`. Run tests with
`python -m unittest` for `test_bfd.py` and `test_graphs.py`, and
`pytest test_search.py` for the grid tests (Python 3.14).

## References

Full notes: `annotated-references.md`. Main sources:
Dinitz and Itzhak (2017,
[doi](https://doi.org/10.1016/j.jda.2017.01.001)); Cherkassky and
Goldberg (1999, [doi](https://doi.org/10.1007/s101070050058));
Cassis et al. ([arXiv:2502.11999](https://arxiv.org/abs/2502.11999));
Mouret and Clune ([arXiv:1504.04909](https://arxiv.org/abs/1504.04909));
CLRS, 4th ed. (2022).