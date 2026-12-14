# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** `TODO` marks pending work. Numbers will come only from
> actual runs.

## Summary

I want to find which graphs are hardest for a shortest-path algorithm
that allows negative weights. A search changes one graph step by step,
keeping only the changes that make it harder. Each kept change is logged
with the graph before and after. A graph neural network (GNN), the
**edge critic**, is trained on these logged changes to predict which
single edit will raise difficulty. My central question: does the critic
learn edits that still work on graphs larger than the ones it was trained
on, and does critic-guided search find harder graphs than unguided search
at that larger size?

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

### The search (`hill.py`)

The search is a hill climb on one graph. It starts from a random valid
graph with m edges, k of them negative. The pilot uses six starts per size:
m = 2n, 4n or 8n, and k = n/4 or n. Each attempt copies the current
graph and makes one change, chosen at random from four kinds: remove an
edge, add an edge on a missing pair, change a weight, or flip a sign.

A child counts as valid when it has at least n edges, every vertex is
reachable from vertex 0, and it has no negative cycle. Invalid children
are discarded and do not count toward the budget. A valid child replaces
the current graph only if its score is higher. Each replacement is
logged, so the log is one chain: the parent of each row is the row before
it, with the edge removed and the edge added written out.

Because only improvements are kept, the search is greedy. It follows one
lineage per seed, so five seeds give five lineages. The search does not
keep a grid of different graph types.

### Edge critic (GNN)

`TODO`: model shape and features. The GNN is trained on the logged
chains: each row gives a graph, one edit, and the score change. Proposed:
the target is the score gain of an edit, and the input is the graph
before the edit with the edit marked. The labels are lower bounds, since
the search may miss harder edits.

### Evaluation

- **Training:** n = 32, six starts (m and k as above), two seeds,
  1,000,000 valid children per run.
- **Test:** n = 128, the same six starts, two seeds, 100,000 valid
  children per run. These chains are never used for training.
- The critic is judged on the n = 128 chains: does it rank the
  score-raising edits above the others? Does critic-guided search reach
  higher scores than unguided search at n = 128? `TODO`: exact metric.
- The test chains are at a different size from the training chains, so
  no test chain enters training.
- **Known hard instances as ground truth.** The contribution is the
  search method, not new hard graphs. The Section 6 graph and the
  BAD instances (see Cassis
  et al.) allow sharper tests: does critic-guided search reach them
  in fewer BFD calls?

## Results

`TODO`: the n = 32 pilot, the n = 128 test, the critic's accuracy on the
test chains, and the `fineman.py` check.

## Search budget

Each search is one chain of mutations, so it uses one processor core and
cannot be split across cores. More cores let more searches run side by
side, but they do not make one search faster. Time is the limit.

Worked example: at n = 32 a valid child takes about 0.55 ms, so the
1,000,000 children of a training run take about 10 minutes on one core.
At n = 128 a child takes about 16 ms, so the 100,000 children of a test
run take about 27 minutes.

The pilot has 24 searches: 12 training runs and 12 test runs. It runs them
on 12 workers, so the total time is roughly the total core time divided by
12, plus any slowdown from the efficiency cores.

## Limitations

Work is counted operations in Python, not wall-clock time; counts
depend on the documented implementation choices; results hold only
for the sizes tested. The generator has its own biases: negatives
favour backbone edges, downhill edges are heavy, and requests with
k close to m on sparse graphs can fail. The hill climb is greedy and
follows one lineage per seed, so it can miss hard graphs that need a
temporary loss of score to reach.

## Repository

`bfd.py` (BFD), `metrics.py` (search score), `graphs.py` (helpers,
reference Bellman–Ford, generator), `search.py` (mutation moves and
scoring), `hill.py` (hill-climbing search with logging), `pilot.py`
(runs the training and test sizes), `check_pilot.py` (checks the
logged chains), `annotated-references.md`.

## References

Full notes: `annotated-references.md`. Main sources:
Dinitz and Itzhak (2017,
[doi](https://doi.org/10.1016/j.jda.2017.01.001)); Cherkassky and
Goldberg (1999, [doi](https://doi.org/10.1007/s101070050058));
Cassis et al. ([arXiv:2502.11999](https://arxiv.org/abs/2502.11999));
CLRS, 4th ed. (2022).
