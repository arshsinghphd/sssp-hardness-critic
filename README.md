# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** `TODO` marks pending work. Numbers will come only from
> actual runs.

## Summary

I want to find which graphs are hardest for a shortest-path algorithm
that allows negative weights, and to test whether machine-learning
models can guide a search toward such graphs. A search changes one graph
step by step, keeping only the changes that raise its score. Every
change it tries is logged, kept or not.

Each search holds the number of edges m **and** the number of negative
edges k fixed at their starting values. The only change allowed is a new
weight for one edge with the same sign as before. Earlier versions let m
or k drift, and the score then rewarded density or more negative edges
rather than structure (see Results).

I compare five searches that share the same starts, budget and validity
checks, and differ only in how each edit is chosen:

1. **Unguided:** the hill climb with random edits. This is the baseline
   and the source of the training data.
2. **S-GNN, S-CNN, S-RNN:** three supervised models, each trained on the
   logged candidate sets of the unguided search. They differ in how they
   read the graph: a graph neural network (GNN), a convolutional network
   (CNN) over the weight grid, or a recurrent network (RNN) over the edge
   list.
3. **RL:** the best of the three supervised models, fine-tuned by
   reinforcement learning on its own searches.

My central question: at sizes larger than the training size, does a
guided search reach higher scores than the unguided search with the same
budget, and does RL fine-tuning improve the best supervised model? The
comparison is empirical. There is no known maximum to measure against.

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
The search, training and tests all use this score.

The score grows with the number of edges and vertices whether or not a
graph is hard. Within one run n and m are fixed, so this does not affect
any decision. When scores from different starts or sizes are reported
side by side, they are divided by m + n⌈log₂ n⌉, roughly the cost of one
Dijkstra round, so the normalised score reads as "about this many rounds'
worth of work". Example: n = 32 and m = 64 give a divisor of 224, so a
score of 6,206 becomes about 27.7.

### Graphs

**Scope of this pass:** graphs without negative cycles. Solving SSSP
means returning either the distances or "a negative cycle is reachable"
(CLRS, Section 22.1), so negative-cycle graphs belong to the problem, but
the searches here reject any child with one. Planted negative cycles are
planned for a second pass.

`random_graph(n, m, k, seed=...)` gives a simple graph with exactly
m edges, k negative, reproducible from its arguments. Weights are
integers, so comparisons are exact. Negative weights lie in
[−1000, −1] and uphill non-negative weights in [0, 1000]. A downhill
edge (u, v) gets a weight in [p(u) − p(v), max(1000, p(u) − p(v))],
so it pays back its drop in potential. Potentials are drawn from
0 to max(n, 1001) − 1, so the largest drop is that value. For n ≤ 1001
every weight lies in [−1000, 1000].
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
2. **Reachability.** A random Hamiltonian cycle (one cycle through every
   vertex) makes every vertex reachable from s, so m ≥ n. Uphill edges of
   the cycle are used first as negatives, since that adds no edges. Every
   cycle contains a downhill edge, so the backbone cannot be a negative
   cycle.
3. **Planted negative cycles** (second pass): cycles of weight-0
   edges plus one −1 edge. `TODO`: count, length, and how they
   count toward k.

### The search loop

All five searches start from the same graph, use the same validity rule
and the same budget.

**Edit.** One move only: pick a random edge and give it a new weight of
the same sign, never equal to the old one: a value in [−1000, −1] if it
was negative, in [0, 1000] otherwise. No edge is added or removed and no
sign changes, so m and k stay fixed. At the sizes used here this is the
same range as the generator's.

**Validity.** With no edge removed, every vertex stays reachable, so
only a negative cycle can make a child invalid. Every child runs through
BFD, which is how a negative cycle is found. An invalid child is logged
but does not count toward the budget. A valid child replaces the current
graph only if its score is strictly higher.

**Budget.** Counted in valid children: 1,000,000 per run at the training
size (n = 32), 100,000 per run at the test sizes (n = 64 and 128).

**Guided searches.** At each step the search draws C = 64 random edits,
the model gives each a number, and only the top one is scored with BFD.
If a timing test of the untrained models at n = 128 shows the network
takes longer per step than BFD, C drops to 16 for every model. A model
never replaces BFD: every accepted edit is checked by a real scoring.

The search is greedy and follows one lineage per seed. It never changes
which vertex pairs are joined or which edges are negative, so each run
explores the weights of its start graph's edges.

### The models

Each model has a **reader** that turns the graph into numbers and a small
multilayer perceptron (MLP) that scores each candidate edit from the
reader's output plus the old and new weight. Inputs are scaled (weights
÷ 1000, fractions instead of counts) so values look alike at n = 32, 64
and 128.

- **GNN:** 4 message-passing layers. Each vertex starts with its in- and
  out-degree and its fraction of negative edges, and combines its vector
  with its neighbours' in each layer.
- **CNN:** reads the n × n grid of edge weights, with a second channel
  marking which cells hold an edge. It has no fixed-size layer, so it
  runs at any n. Vertices are randomly relabelled during training.
- **RNN:** a two-way gated recurrent unit (GRU) reads the edge list,
  sorted by source then target, with each edge given by its weight and
  its end vertices' degrees.

**Supervised training.** On candidate sets from the n = 32 unguided runs:
each example takes C children of one parent, always keeping the accepted
one, with a pairwise ranking loss that pushes better children above worse
ones and invalid children below all valid ones. The GNN's depth is fixed;
the other sizes are chosen on the validation seed.

**RL fine-tuning.** The supervised model whose top pick improves the
graph most often on the validation seed keeps training on its own
searches at n = 32. It picks one of C candidates (a random one with
probability ε during training only), the reward is the scored child's
relative gain (gain ÷ parent score), and the network learns to predict
that reward. Searches and retraining alternate in rounds, capped at 18
million valid children in total, the same as the supervised training
data. Both totals are reported with the results.

### Logging

Each search writes, in `runs/<prefix>_n<N>_m<M>_k<K>_seed<S>/`:

- `children.csv` (`TODO`: to add to `hill.py`): one row per child,
  accepted or not, with columns
  `child, parent, u, v, w_old, w_new, invalid, score, accepted`.
  `parent` counts accepted edits so far, so rows with the same `parent`
  form one candidate set. `invalid` is 1 for a negative-cycle child,
  whose `score` is left empty. RL searches write the same format, one row
  per scored child.
- `improvements.csv`: one row per accepted replacement, with the removed
  and added edges, the score before and after, m, k, and the seven BFD
  counts.
- `final.json`: the start, the final score and the counts.

The full graph is not stored. It is rebuilt by replaying the accepted
edits from the start graph, which is reproducible from its seed, m and k.
Other cost measures, for reporting, come from rescoring replayed graphs.

## Evaluation

- **Training data:** n = 32, six starts (m = 2n, 4n, 8n; k = n/4, n),
  four seeds: seeds 0 to 2 for training, seed 3 for validation.
  `TODO`: run.
- **Test sizes:** n = 64 (main test) and n = 128 (second test), the same
  six starts with m/n and k/n kept, two seeds each, run for the unguided
  search and all four guided searches. Test runs are never used for
  training or model choice. `TODO`: run.
- **Primary measure:** for each start and seed, d = (S_guided −
  S_unguided) ÷ S_unguided, where S is the best score reached within the
  budget.
- **Test:** a two-sided Wilcoxon signed-rank test on each guided search's
  12 values of d, with Holm's correction over the 4 guided searches,
  applied separately at n = 64 and n = 128.
- **Also reported:** score curves over the budget, valid children needed
  to match the unguided final score, acceptance rates, wall-clock time,
  and both seeds per start. For each guided search, the scaling drop
  (median d at n = 64 minus median d at n = 128) is reported as a
  description, not a test.
- **Validation check:** on the held-out seed, a model's top pick must be
  an improving edit more often than a random pick, or it is not run at
  either test size.
- **Fixed before any test run:** C, model sizes, ε, the RL budget, the
  measure and the test. Each guided search is one trained model.
- **Known hard instances:** the Section 6 graph is the known worst case
  for BFD, with n − 1 rounds. I can check each search against it, but it
  is not a certified maximum. The BAD families are built for other
  algorithms and are not used.

## Results

### Diagnostic 1: m free

The first pilot allowed edges to be added and removed. It finished 24
runs, and all passed `check_pilot.py`. These are diagnostic only.

| Size | Budget | Time per run | Time per valid child |
|---|---|---|---|
| n = 32 | 1,000,000 | 2,039 to 3,900 s | 2.0 to 3.9 ms |
| n = 128 | 100,000 | 3,246 to 7,460 s | 32 to 75 ms |

The chains grew denser. The largest edge count per run:

| Size | Maximum m | Share of possible edges |
|---|---|---|
| n = 32 (of 992) | 732 to 979 | 74% to 99% |
| n = 128 (of 16,256) | 9,875 to 15,857 | 61% to 98% |

So all six starts drifted toward dense graphs, and the starting m barely
mattered. This is why m is fixed. The logs were deleted after these
numbers were recorded, so they can no longer be rechecked.

### Diagnostic 2: m fixed, k free

The second pilot kept m fixed but allowed sign flips, so k could change.
It ran 24 searches (12 workers). Times per run:

| Size | Start | Time per run |
|---|---|---|
| n = 32 | m = 64 | 431 to 776 s |
| n = 32 | m = 128 | 1,103 to 1,355 s |
| n = 32 | m = 256 | 2,019 to 2,400 s |
| n = 128 | m = 256 | 766 to 979 s |
| n = 128 | m = 512 | 1,460 to 1,920 s |
| n = 128 | m = 1,024 | `TODO`: from `pilot_timing.csv` |

These runs let k drift, so they do not match the final search and are
not used as training data or baseline. `TODO`: run `check_pilot.py` on
them, and check how far k drifted.

### Main runs (m and k fixed)

`TODO`: training runs, test baselines, guided runs.

## Limitations

Work is counted operations in Python, not wall-clock time; counts
depend on the documented implementation choices; results hold only
for the sizes tested. The generator has its own biases: negatives
favour backbone edges, downhill edges are heavy, and requests with
k close to m on sparse graphs can fail. The hill climb is greedy and
follows one lineage per seed, so it can miss hard graphs that need a
temporary loss of score to reach. The results are the best found under
the budget, not true maxima.

Each run explores only the weights of its start graph's edges. The
supervised models learn from graphs the unguided search visited, while
guided searches visit others. Sizes 64 and 128 are 2 and 4 times the
training size; the CNN and RNN depend on vertex order, which has no
meaning in a graph; 4 GNN layers reach only part of the sparsest test
graphs (at most 31 vertices at average degree 2). Training uses 18
chains, each test comparison 12 pairs, and each guided search is one
trained model, so small differences may be noise or training luck.

## Repository

`bfd.py` (BFD), `metrics.py` (search score), `graphs.py` (helpers,
reference Bellman–Ford, generator), `search.py` (mutation moves and
scoring), `hill.py` (hill-climbing search with logging), `pilot.py`
(runs the unguided searches), `check_pilot.py` (checks the logged
chains), `ranker.py` (data loading for the models, to be extended),
`ranker_data.py` (empty), `MUTATION_BUDGET.md`, `annotated-references.md`.
Tests: `test_bfd.py`, `test_graphs.py` and `test_ranker.py`.

## References

Full notes: `annotated-references.md`. Main sources:
Dinitz and Itzhak (2017,
[doi](https://doi.org/10.1016/j.jda.2017.01.001)); Cherkassky and
Goldberg (1999, [doi](https://doi.org/10.1007/s101070050058));
Cassis et al. ([arXiv:2502.11999](https://arxiv.org/abs/2502.11999));
CLRS, 4th ed. (2022).
