# SSSP hardness critic: experiment design

Last updated: December 2026. Decisions are binding unless this document is
changed by a recorded decision.

## Purpose and question

The study asks whether a learned model can guide a search toward graphs that
are harder for a negative-weight shortest-path algorithm (BFD, Dinitz and
Itzhak 2017), at fixed n, m and k, using the same budget of BFD scorings as a
random search.

**Main question.** At n = 64, with the same starting graph, seed and budget
of 100,000 valid children, does a search guided by a trained model end at a
higher score than the unguided random search?

**Secondary question.** Does the answer hold at n = 128 (larger graphs than
the training size), and does it differ between model readers?

The contribution is a controlled comparison of methods, not a claim to have
found new hard instances. The search covers graphs without negative cycles
in this pass.

## Key terms

| Term | Meaning |
| --- | --- |
| n, m, k | Vertices, edges, and negative edges. All three are fixed within a run. |
| Edge weight | An integer in [−1000, 1000]. |
| Negative cycle | A cycle whose weights sum to less than zero. Excluded in this pass. |
| BFD | The hybrid Bellman–Ford–Dijkstra algorithm. Repeats Dijkstra rounds until no distance changes. |
| Score | The RAM-model cost of one BFD run: relaxations + (pops + pushes) × ⌈log₂ n⌉ + heapified + rounds. Higher is harder. |
| Scoring | One BFD run on a valid child. The budget counts scorings. |
| Valid child | A child with no negative cycle. Only valid children are scored and counted. |
| Invalid child | A child with a negative cycle. Logged, not counted. |
| Edit | A new weight for one random edge, with the same sign as the old weight. |
| Parent, child | The current graph, and the graph after one edit to it. |
| Candidate set | All children logged from one parent. |
| Accepted child | A child whose score is higher than its parent's. It becomes the next parent. |
| Gain | Child score minus parent score. |
| Normalised score | Score ÷ (m + n⌈log₂ n⌉), about one Dijkstra round's cost. Used only to report scores across starts or sizes. |
| Start | One (n, m, k) combination. Each start is a set of starting graphs. |
| Seed | A number that fixes the random choices, so a run can be repeated exactly. |
| Arm | One way of choosing edits: the unguided search, or a search guided by one trained model. |
| Reader | The part of a model that turns the graph into numbers: GNN, CNN or RNN. |
| C | The number of random edits drawn at each step of a guided search. Fixed at 64. |

## Graphs

- **Generator.** `random_graph(n, m, k, seed)` follows Cherkassky and Goldberg
  (1999). Each vertex gets a potential, and each edge's weight is built from
  the potentials, so no negative cycle can occur. A random Hamiltonian cycle
  (one cycle through every vertex) keeps every vertex reachable from vertex 0.
- **Weights.** Integers in [−1000, 1000]. Negative weights lie in [−1000, −1].
  Non-negative weights lie in [0, 1000].
- **Starts.** For each size, six starts: m = 2n, 4n or 8n, and k = n/4 or n.
  The ratios m/n and k/n are the same at every size, so test graphs have the
  same average degree and negative share as training graphs.

| Role | n | m | k | Seeds |
| --- | --- | --- | --- | --- |
| Training and validation | 32 | 64, 128, 256 | 8, 32 | 0–3 (3 train, 3 is validation) |
| Main test | 64 | 128, 256, 512 | 16, 64 | 0, 1 |
| Second test | 128 | 256, 512, 1024 | 32, 128 | 0, 1 |

## BFD and the score

BFD follows Section 2 of Dinitz and Itzhak (2017), with the rule from their
Section 4 that skips vertices whose distance has not changed since their last
scan. Ties are broken by smaller vertex index, so BFD is deterministic: one
run gives one exact score.

The score is the RAM-model cost (CLRS, Section 2.2), computed in `metrics.py`.
The search, the training and the tests all use this raw score. The normalised
score is used only when scores from different starts or sizes are shown side
by side.

## The search

All searches start from the same graph and use the same budget. They differ
only in how each edit is chosen.

```text
current graph G = start graph
repeat until the budget of valid children is spent:
    unguided:  e = one random edit
    guided:    draw C = 64 random edits; the model ranks them;
               e = the top-ranked edit
    child = G with e applied
    run BFD on child
    if BFD finds a negative cycle:
        log child with invalid = 1 (not counted)
    else:
        log child with its score (counts 1 toward the budget)
        if score(child) > score(G):
            G = child                    (accepted)
```

**The edit.** One edge is chosen uniformly at random. Its new weight is drawn
uniformly from the integers of the same sign as the old weight, and it is
never equal to the old one: [−1000, −1] for a negative edge, [0, 1000]
otherwise. No edge is added or removed, and no sign changes, so m and k stay
fixed and each run explores only the weights of its start graph's edges.

**Validity.** With no edge removed, every vertex stays reachable, so the only
invalid child is one with a negative cycle.

**Budget.** Counted in valid children scored: 1,000,000 per run at n = 32, and
100,000 per run at n = 64 and n = 128.

**Guided step.** The model ranks the 64 edits, and only the top-ranked one is
scored. The model never replaces BFD: every accepted child is checked by a
real scoring. The rejected draws are not scored and not logged.

## Logs

Each search writes, in `runs/<prefix>_n<N>_m<M>_k<K>_seed<S>/`:

- `children.csv`: one row per child tried, with columns
  `child, parent, u, v, w_old, w_new, invalid, score, accepted`.
  `child` counts attempts. `parent` is the number of accepted children before
  this one, so rows with the same parent form one candidate set. `invalid` is
  1 for a negative-cycle child, whose score is empty. Guided runs log only the
  child the model chose.
- `improvements.csv`: one row per accepted child, with the removed and added
  edges, the scores before and after, m, k, and the seven BFD counts.
- `final.json`: the start, the valid and invalid counts, the final score, and
  the seconds used.

`accepted` marks the child the search moved to: the first child in the
search's order whose score beat its parent's. It is not the child with the
highest gain among that parent's children. Each parent has at most one
accepted child, and the last parent in a chain has none, since the search
stopped improving there.

The training target is different from `accepted`. It is the best child: the
valid child with the highest score in its parent's logged set, with ties
broken by the first in log order. A parent whose children are all invalid,
or which has no valid child, is skipped. The best child is computed from the
logged scores, so it needs no further BFD runs.

The full graph is not stored. It is rebuilt by replaying the accepted edits
from the start graph, which is reproducible from its seed, m and k.

## Models

Each model has a reader and a shared scoring head.

**Inputs.** For each parent: its edges, its vertex degrees, and its global
features from `features.py`. The global features are the shortest distance
from vertex 0 and the fewest negative edges on a shortest path to each
vertex, and for each edge whether it lies on a shortest path. These are the
quantities the score depends on, and a local reader cannot compute them.
Each candidate is described by its old and new weight, the change, a negative
flag, and the global features of its edge and its end vertices.

**Readers.**

- **GNN.** Four message-passing layers, with 32-wide vertex vectors. A
  candidate is represented by the vectors of its two end vertices.
- **CNN.** Three convolutions over the n × n grid, with channels for weight,
  edge mask and shortest-path flag. Vertices are randomly relabelled during
  training. A candidate is represented by its cell, its row mean and its
  column mean.
- **RNN.** A two-way GRU over the edge list, sorted by source then target. A
  candidate is represented by its edge's output in the sorted list.

**Head.** One hidden layer of 64 units, then one output: the candidate's
score.

The depth and tree-negative features (`depth`, `tree_neg`) are computed by
`features.py` but not yet used by the models.

## Training

Training uses the n = 32 logs only, seeds 0 to 2. Seed 3 is held out for
validation. The n = 64 and n = 128 logs are never read in training or model
choice.

**Target.** Each training parent is one step. All of its logged children
(valid and invalid) are scored by the model. The loss is a softmax over those
children, with the child of highest gain as the target. Invalid children are
never the target. This asks the model to find the best child of the whole
parent, not one drawn at random.

**Why every child, not a sample.** A parent's children form a candidate set,
and most sets are small while a few hold almost all the children (about 17%
of sets hold 99% of children). Sampling 64 children per parent under-weights
the large families, and forcing the accepted child into each sample biases
the training toward it. Training on every child removes both problems and
gives the true fraction of improving children as the random baseline. The
discussion is in `sampling_discussion/discussion_sampling.md`.

**Optimiser.** Adam, learning rate 1e-3, one step per parent set.

**Epochs.** Three to five. Loss and validation rates flatten after the first
epoch for the GNN.

**Model choice.** The reader and its width are chosen on validation (seed 3),
then frozen before any test run. The GNN depth is fixed at 4.

## Evaluation

### Proxy (done)

For each validation or test parent, the model's top pick over all its
children is compared with a random pick. Two views are reported:

- **Full set:** the top pick over all children of each parent.
- **Search view:** the top pick over a random draw of 64 children, with no
  forced child, which matches what one guided step sees.

The random rate is the true fraction of children that improve their parent.
The proxy shows whether a model ranks well. It does not show whether the
guided search ends harder; that is the primary test.

### Primary test (not yet run)

For each start and seed, at n = 64 and at n = 128, run the unguided search and
each guided search with the same budget and starting graph. For each matched
pair:

d = (S_guided − S_unguided) ÷ S_unguided, where S is the best score reached
within the budget.

For each guided model, a two-sided Wilcoxon signed-rank test is run on its 12
values of d (six starts times two seeds), with Holm's correction across the
guided models. Holm is applied separately at n = 64 (the main test) and at
n = 128 (the second test). A model passes if its corrected p-value is below
0.05.

With 12 pairs, only a consistent difference will pass. A small real difference
may not be detectable, and that is reported, not hidden.

### Secondary measures

1. **Score curve.** Best score after every 1,000 scorings, divided by the
   unguided final score for the same pair, with median and spread.
2. **Scorings to match.** How many scorings a guided run needs to reach the
   unguided final score, or "not reached".
3. **Acceptance rate.** Accepted children ÷ valid children scored.
4. **Invalid rate.** Invalid children ÷ children tried, for each search.
5. **Scaling drop.** Median d at n = 64 minus median d at n = 128, for each
   model. Descriptive, not a test: the two sizes start from different graphs.
6. **Wall-clock time.** Reported, not equalised, since the budget is counted in
   scorings.
7. **Normalised scores.** Used wherever scores from different starts or sizes
   appear side by side.

### Validation check (done)

Before a model is used in a guided run, its top pick must beat a random pick
on the held-out validation seed. A reader that fails is not run at either test
size.

## Fixed before the primary test

- C = 64 for every model and every step.
- The reader, its width, the training epochs and the learning rate.
- The number of guided models and the Holm correction.
- The test: per-pair d, Wilcoxon signed-rank, Holm at each size.

No setting is changed after the first primary-test result is seen.

## Expected outcomes

The proxy already shows that the trained readers rank children better than
random at every size, with a ratio of about 1.4 to 1.7. The open question is
whether that ranking, used step by step in a search, produces a harder final
graph. The likely outcomes are:

1. **The guided search ends higher on some starts and lower on others.** The
   model's picks come from graphs the random search visited, so they may stop
   helping once the search moves away from them.
2. **The guided search stalls early.** Unguided chains already stall at sparse
   starts. A guided search may stall sooner, because its picks are not drawn
   from the graphs it reaches.
3. **Small gains at n = 128 or none.** The relative lift over random drifts
   down with size in the proxy, so any gain at n = 128 is expected to be
   smaller than at n = 64.

## Limits

These are stated with the results.

- **Distribution shift.** Models learn from the unguided search's graphs. A
  guided search visits other graphs, so a learned ranking may not carry over.
- **Stalls.** Most chains stop improving before the budget ends, most clearly at
  sparse starts. The effect is recorded in the logs and reported, not removed.
- **Fixed n, m and k.** Results hold for these starts. Hardness is relative to
  the start and the source vertex.
- **Score counts work.** The RAM score measures operations, not rounds, so two
  graphs with the same rounds can have different scores.
- **Few seeds.** The primary test has 12 pairs per size. Each guided model is
  one trained network. Small differences between models may be training luck.
- **Scope.** No negative cycles in this pass.

## Possible later stages

These are not part of the primary test. Each would need its own decision.

- **Reinforcement learning.** Fine-tuning the best supervised model on its own
  guided searches. Not built.
- **Larger C.** A separate, named variant, since C is fixed for the primary
  test.
- **Logging rejected draws.** Would allow training on guided runs, and needs a
  decision about what is then trained on.
- **Use of tree features.** Feeding `depth` and `tree_neg` to the models.

## Sources

- Y. Dinitz, R. Itzhak, *Hybrid Bellman–Ford–Dijkstra algorithm*, Journal of
  Discrete Algorithms 42 (2017). doi:10.1016/j.jda.2017.01.001
- B. V. Cherkassky, A. V. Goldberg, *Negative-cycle detection algorithms*,
  Mathematical Programming 85 (1999). doi:10.1007/s101070050058
- T. H. Cormen et al., *Introduction to Algorithms*, 4th ed. (2022).
- F. Scarselli et al., *The Graph Neural Network Model*, IEEE Transactions on
  Neural Networks 20 (2009). doi:10.1109/TNN.2008.2005605
- S. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*,
  Scandinavian Journal of Statistics 6 (1979).
