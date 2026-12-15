# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** `TODO` marks pending work. Numbers will come only from
> actual runs.

## Summary

I want to find which graphs are hardest for a shortest-path algorithm
that allows negative weights. A search changes one graph step by step,
keeping only the changes that raise its score. Each kept change is logged
with the graph before and after.

I compare three searches that share the same start, budget and validity
checks, and differ only in how each edit is chosen:

1. **Unguided:** the hill climb with random edits. This is the baseline
   and the source of the training data.
2. **Edge ranker:** a supervised GNN trained on the logged chains of the
   unguided search. It ranks candidate edits, and the search applies the
   best one.
3. **Edge critic:** a reinforcement-learning GNN that learns from the
   search's own results, retrained in rounds.

My central question: at a larger size than the training size, does a
guided search reach higher scores than the unguided search, using the
same budget? The comparison is empirical. There is no known maximum to
measure against.

## How this project started

It began with a study of Fineman's negative-weight SSSP algorithm
([arXiv:2311.02520](https://arxiv.org/abs/2311.02520)), implemented
as `fineman.py`, and the idea of measuring difficulty through
*betweenness*. Its speedup needs enormous graphs, so
the target moved to the practical hybrid Bellman–Ford–Dijkstra
algorithm (BFD) of Dinitz and Itzhak.

An earlier design used a MAP-Elites grid of 630 cells, each keeping its
hardest graph. I dropped it because a cell's elite is not a path of
edits, so the grid gave no single-edge training data.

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
waits. Actual work depends on vertex order, which a learned model may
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
   used first as negatives, since that adds no edges. Every cycle
   contains a downhill edge, so the backbone cannot be a negative cycle.
3. **Planted negative cycles,** where wanted: cycles of weight-0
   edges plus one −1 edge. `TODO`: count, length, and how they
   count toward k.

### The searches

All three searches start from the same graph, use the same validity
rules, and use the same budget. The unguided search is the hill climb
that runs in the pilot.

**Hill climb (unguided).** The search keeps one graph. Each attempt
copies it and makes one change, chosen at random from four kinds: remove
an edge, add an edge on a missing pair, change a weight, or flip a sign.
The starting graph is random, with m edges and k negative edges.

A child counts as valid when it has at least n edges, every vertex is
reachable from vertex 0, and it has no negative cycle. Invalid children
are discarded and do not count toward the budget. A valid child replaces
the current graph only if its score is higher. Each replacement is
logged, so the log is one chain: the parent of each row is the row
before it, with the edge removed and the edge added written out.

The search is greedy. It follows one lineage per seed, so two seeds give
two lineages. It does not keep a grid of different graph types.

**Edge ranker (supervised, to build).** A GNN trained offline on the
logged chains of the unguided search. Each row gives a graph, one edit,
and a score change. The input is the graph with a candidate edit, and
the target is the score gain. At each step, the ranker scores the
candidate edits, and the search applies the top-ranked one. `TODO`: model
shape and features.

**Edge critic (reinforcement learning, to build).** A GNN that learns
from the search's own results. The reward is the score gain of each
applied edit. The model is retrained in rounds on the edits its own
search produced. `TODO`: algorithm, model shape and features.

The labels from the logged chains are lower bounds, since the search may
miss harder edits.

### Logging

Each replacement is logged with the graph before and after, so the chain
can be rebuilt and checked. Attempts that were rejected or did not raise
the score are not logged yet, so the training data has positive examples
only. `TODO`: decide whether to log rejected and non-improving attempts,
which would supply negative examples and show how often validity fails.

## Evaluation

- **Training (pilot, unguided):** n = 32, six starts, two seeds, 1,000,000
  valid children per run. These chains train the edge ranker.
- **Test (pilot, unguided):** n = 128, the same six starts, two seeds,
  100,000 valid children per run. These runs give the unguided baseline
  at the test size.
- **Guided arms (to run):** the edge ranker and the edge critic at n =
  128, with the same starts, seeds and budget. The n = 128 chains are
  never used for training.
- **Comparison:** per start and seed, compare the best score each search
  reaches at the same budget, and the valid children and BFD calls each
  needs to reach it. Report both seeds for each start, not an average.
  `TODO`: the exact metric and the test for "higher".
- **Known hard instances:** the Section 6 graph is the known worst case for
  BFD, with n − 1 rounds. I can check each search against it, but it is not
  a certified maximum. The BAD families are built for other algorithms and
  are not used.

## Results

**Pilot (unguided), complete.** All 24 runs finished with status ok, and
`check_pilot.py` passes all four checks: folders and files, the timing
file, the budgets and starts recorded in `final.json`, and every logged
chain. The chain check rescores every 500th row and the last row, and
checks the links on every row.

| Size | Runs | Improvements logged (total) | Use |
|---|---|---|---|
| n = 32 | 12 | about 15,000 | edge ranker training |
| n = 128 | 12 | about 167,000 | unguided baseline and test set |

The n=128 chains have about ten times as many improvements per run as the
n=32 chains. The edge counts reached during each chain have not been checked
yet, so I don't claim the chains drift denser.

**Guided arms, to run.** The edge ranker and the edge critic at n = 128,
then the comparison. `TODO`: the comparison numbers.

## Search budget

Each search is one chain of mutations, so it uses one processor core and
cannot be split across cores. More cores let more searches run side by
side, but they do not make one search faster. Time is the limit.

Measured in the pilot (24 unguided runs, 12 workers, all on one Mac):

| Size | Budget | Time per run | Time per valid child |
|---|---|---|---|
| n = 32 | 1,000,000 | 2,039 to 3,900 s | 2.0 to 3.9 ms |
| n = 128 | 100,000 | 3,246 to 7,460 s | 32 to 75 ms |

The whole pilot took 11,189 s of wall time and about 108,000 core-seconds
(about 30 core-hours), so roughly 10 cores were busy on average. The trial
had measured 1.8 ms per child at n = 32, so the pilot ran slower, probably
because 12 processes shared the performance and efficiency cores.

The guided arms at n = 128 will cost about the same as the baseline before
any GNN overhead, roughly 19 core-hours per arm. Running both arms would
take about 4 hours or more of wall time, and the GNN calls add to that.

## Limitations

Work is counted operations in Python, not wall-clock time; counts
depend on the documented implementation choices; results hold only
for the sizes tested. The generator has its own biases: negatives
favour backbone edges, downhill edges are heavy, and requests with
k close to m on sparse graphs can fail. The hill climb is greedy and
follows one lineage per seed, so it can miss hard graphs that need a
temporary loss of score to reach. The results are the best found under
the budget, not true maxima.

## Repository

`bfd.py` (BFD), `metrics.py` (search score), `graphs.py` (helpers,
reference Bellman–Ford, generator), `search.py` (mutation moves and
scoring), `hill.py` (hill-climbing search with logging), `pilot.py`
(runs the unguided searches at the training and test sizes),
`check_pilot.py` (checks the logged chains), `annotated-references.md`.
Tests: `test_bfd.py` and `test_graphs.py`.

## References

Full notes: `annotated-references.md`. Main sources:
Dinitz and Itzhak (2017,
[doi](https://doi.org/10.1016/j.jda.2017.01.001)); Cherkassky and
Goldberg (1999, [doi](https://doi.org/10.1007/s101070050058));
Cassis et al. ([arXiv:2502.11999](https://arxiv.org/abs/2502.11999));
CLRS, 4th ed. (2022).
