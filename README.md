# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** `TODO` marks pending work. Numbers will come only from
> actual runs.

## Summary

Which graphs are hardest for a negative-weight shortest-path
algorithm, and can a small neural network learn to find them? A
search edits graphs to make them harder, guided by a learned **edge
critic** that predicts how much work one edge adds.

**Central question:** does critic-guided search find harder graphs
faster than unguided search? A negative answer is still a finding.

## How this project started

It began with a study of Fineman's negative-weight SSSP algorithm
([arXiv:2311.02520](https://arxiv.org/abs/2311.02520)), implemented
as `fineman.py`, and the idea of measuring difficulty through
*betweenness*. Fineman's speedup appears only on enormous graphs, so
the target moved to the practical hybrid Bellman–Ford–Dijkstra
algorithm (BFD) of Dinitz and Itzhak. A later check asks whether
BFD-hard graphs are also betweenness-hard.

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
waits. Actual work depends on the order Dijkstra takes vertices,
which a critic may capture better than the bound.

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

`bfd` counts rounds, scans, relaxations, and updates. Rounds cannot
be the score: a reachable negative cycle always forces the maximum
number of rounds (Fact 3.1(3)), so such graphs would tie.
`TODO`: choose among the other three, and justify it.

### Graphs

**Negative cycles are included.** Solving SSSP means returning either
the distances or "a negative cycle is reachable" (CLRS, Section
22.1). The literature has both conventions: Cherkassky and Goldberg
(1999) plant cycles; Cassis et al. (2025) avoid them.

`random_graph(n, m, k, seed=...)` gives a simple graph with exactly
m edges, k negative, reproducible from its arguments. Weights are
integers in [−1000, 1000], so comparisons are exact (floats could
make a zero-weight cycle look negative). Following Cherkassky and
Goldberg:

1. **Skeleton without negative cycles.** Each vertex gets a distinct
   integer p(v), each edge a weight w′ ≥ 0, and
   w(u, v) = w′(u, v) + p(u) − p(v). Around a cycle the p terms
   cancel, so no cycle is negative; by Johnson's reweighting (CLRS,
   Section 23.3), every graph without a negative cycle has this form.
   An edge can be negative only if p(v) > p(u), so negative edges
   form a DAG and k ≤ n(n − 1)/2. Downhill edges must cost at least
   their drop, w ≥ p(u) − p(v).
2. **Reachability.** A random tree grown from s makes every vertex
   reachable, so m ≥ n − 1. Its uphill edges are used first as
   negatives, since that adds no edges.
3. **Planted negative cycles,** where wanted: cycles of weight-0
   edges plus one −1 edge. `TODO`: count, length, and how they
   count toward k.

### Searches

All searches share one MAP-Elites loop (Mouret and Clune, 2015).
Graphs are binned by m/n, k/n, and whether they have a negative
cycle; each bin keeps its hardest graph. The searches differ only in
how they choose mutations: **random**, a **hand-written rule**
(`TODO`: e.g. lengthen chains of negative edges mid-path), or the
**critic**.

### Edge critic

A small PyTorch network trained on single-edge experiments: add one
edge, score before and after, predict the change from the edge's
features. `TODO`: features and model shape.

### Evaluation

- The critic is tested on held-out graphs (split by graph).
- Searches run over several seeds, reporting spread and averages.
  `TODO`: seeds, sizes, budgets.
- **Known hard instances as ground truth.** The contribution is the
  search method, not new hard graphs. The Section 6 graph and the
  BAD instances (pathological for Bellman–Ford variants; see Cassis
  et al.) allow sharper tests: does critic-guided search reach them
  in fewer BFD calls, and does it rediscover their structure?

## Results

`TODO`: a figure of difficulty over search rounds per method, a
results table, what the critic learned, and the `fineman.py` check.

## Limitations

Work is counted operations in Python, not wall-clock time; counts
depend on the documented implementation choices; results hold only
for the sizes tested. The generator has its own biases: negatives
favour backbone edges, downhill edges are heavy, and requests with
k close to m on sparse graphs can fail.

## Repository

`bfd.py` (BFD), `graphs.py` (helpers, reference Bellman–Ford,
generator), `test_bfd.py`, `test_graphs.py`, `ROADMAP.md`,
`REFERENCES.md`. Run tests with `python -m unittest` (Python 3.14).

## References

Full citations and notes are in `REFERENCES.md`. Main sources:
Dinitz and Itzhak (2017,
[doi](https://doi.org/10.1016/j.jda.2017.01.001)); Cherkassky and
Goldberg (1999, [doi](https://doi.org/10.1007/s101070050058));
Cassis et al. ([arXiv:2502.11999](https://arxiv.org/abs/2502.11999));
Mouret and Clune ([arXiv:1504.04909](https://arxiv.org/abs/1504.04909));
CLRS, 4th ed. (2022).