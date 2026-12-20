# SSSP hardness critic: experiment design

Last updated: December 2026. Decisions are binding unless this document is
changed by a recorded decision. This version replaces the First
Experiment's design (best-child ranking at n = 32, 64 and 128), which is
kept in the project's records.

## Purpose and question

The study asks whether a trained model can guide a search toward graphs
that are harder for a negative-weight shortest-path algorithm (BFD,
Dinitz and Itzhak 2017), using the same budget of BFD scorings as a random
search.

**Main question.** At n = 20, starting from the same graph with the same
budget of 200,000 scorings, does a search guided by a trained model end
with a higher score than the unguided random search?

**Secondary questions.** Do the five model types (GNN, CNN, RNN, linear,
MLP) differ? Does the answer hold for larger graphs (n = 35 and 40, a
later stage)?

The contribution is a controlled comparison of methods, not a claim to
have found new hard instances. This round excludes graphs with negative
cycles.

## Key terms

| Term | Meaning |
| --- | --- |
| n, m, k | Vertices, edges, and negative edges. n and m are fixed within a run; k may drift by at most 1 (see the k counter). |
| Edge weight | An integer in [−1000, −1] (negative) or [1, 1000] (positive). Weight 0 is not allowed. |
| Negative cycle | A cycle whose weights sum to less than zero. |
| BFD | The hybrid Bellman–Ford–Dijkstra algorithm: repeated Dijkstra rounds until no distance changes. |
| Score | The RAM-model cost of one BFD run: relaxations + (pops + pushes) × ⌈log₂ n⌉ + heapified + rounds. Higher is harder. |
| Scoring | One BFD run on a valid child. The budget counts scorings. |
| Valid child | A child with no negative cycle and k within 1 of the target. |
| Invalid child | Any other child. Never used as a result and not counted toward the budget. |
| Target k | The k of the start graph. |
| Skeleton | A graph with its weight numbers erased: which arrows exist and which are negative. |
| Bin | One (m, k) combination at a given n. |
| Seed | A number that fixes the random choices, so a run can be repeated exactly. |
| Arm | One way of searching: unguided, or guided by one trained model. |
| Reader | The part of a model that turns the graph into numbers. |
| Proposal | The graph the model outputs: a sign and a weight for every edge. |
| d | (guided result − unguided result) ÷ unguided result, for one matched pair. Positive means the guided search ended harder. |

## Graphs

- **Generator.** `random_graph(n, m, k, seed)` follows Cherkassky and
  Goldberg (1999). Each vertex gets a potential, and each edge's weight is
  built from the potentials, so no negative cycle can occur. A random
  Hamiltonian cycle (one cycle through every vertex) keeps every vertex
  reachable from vertex 0.
- **Weights.** Negative weights in [−1000, −1], positive weights in
  [1, 1000]. Weight 0 is ruled out everywhere (generator and moves), so
  every edge has a definite sign and a sign flip w → −w always stays in
  range. Cost: zero-weight edges no longer create distance ties; ties from
  equal path sums remain.
- **Size.** n = 20 for training, validation and testing. Chosen over
  n = 32 so the budget per run can be larger: on graphs of matched
  density, a child costs about 167 µs at n = 20 against 575 µs at n = 32
  (sandbox timing), and the n = 20 plan below needs about 1/7 of the
  compute of an n = 32 plan with 10 seeds per bin.

### Bins

m covers densities from sparse to complete (density = m ÷ n(n − 1), and
n(n − 1) = 380 at n = 20). k follows n, 2n, 4n, 8n and the largest possible
value, n(n − 1)/2 = 190 (the negative edges must contain no cycle, so they
form a DAG, which has at most n(n − 1)/2 edges).

| m (density) | k = 20 | 40 | 80 | 160 | 190 | `random_graph` limit on k |
| --- | --- | --- | --- | --- | --- | --- |
| 25 (6.6%) | no | no | no | no | no | 17 |
| 50 (13.2%) | yes | yes | no | no | no | 42 |
| 100 (26.3%) | yes | yes | yes | no | no | 92 |
| 195 (51.3%) | yes | yes | yes | yes | no | 187 |
| 380 (100%) | yes | yes | yes | yes | yes | 190 |

14 bins can be built. The m = 25 row is empty because the generator, which
needs a Hamiltonian cycle and places negatives with potentials, fits at
most 17 negatives there. At m = 380 (the complete directed graph) each
pair u → v, v → u is a 2-cycle whose total must stay ≥ 0, so many flips to
negative give invalid children.

### Seeds

Training seeds are balanced by edge labels: each m row supplies about
3,800 edge labels, set by 2 seeds per bin in the m = 380 row. With equal
seeds per bin, the dense rows would dominate (at n = 32 they would have
supplied 87% of the edge labels), and the model would learn mostly from
dense graphs.

| m | bins | training seeds per bin | graphs | edge labels |
| --- | --- | --- | --- | --- |
| 50 | 2 | 38 (seeds 0–37) | 76 | 3,800 |
| 100 | 3 | 13 (seeds 0–12) | 39 | 3,900 |
| 195 | 4 | 5 (seeds 0–4) | 20 | 3,900 |
| 380 | 5 | 2 (seeds 0–1) | 10 | 3,800 |
| total | 14 | | 145 | 15,400 |

**Two training sets.** After the training-data check, five bins turned
out to have targets that barely differ from their start graphs (median
share of changed edges below 10%): m = 100, k = 80 (13 runs, 3%
changed); m = 195, k = 160 (5 runs, 1%); m = 380, k = 80, 160 and 190
(2 runs each; 8%, 4%, 3%). Their targets teach mostly "copy the input".
Whether a model can learn to copy there and change graphs elsewhere is
not known in advance, so each model type is trained twice, as two
separate models:

| Training set | Bins | Runs | Edge labels |
| --- | --- | --- | --- |
| T9 | the 9 bins whose targets move | 121 | 10,845 (3,800 at m = 50, 2,600 at m = 100, 2,925 at m = 195, 1,520 at m = 380) |
| T14 | all 14 bins | 145 | 15,400 |

Both are validated twice: on the 9 bins (27 runs) and on all 14 (42
runs). The comparison shows whether training on the near-copy bins helps
or hurts the bins that move, and whether a model trained on them learns
to copy there. Which training set each model type takes into the test,
and on which bins the test is judged, is decided from validation and
recorded before any test run. Considered and not chosen: keeping the
near-copy bins at a reduced weight in the loss.

**Does a model learn to copy?** Validation also reports, for each
model, the share of edges its first proposal changes, separately for the
9 bins that move and the 5 near-copy bins. A model that learned two
policies changes few edges in the near-copy bins (the unguided targets
changed 1% to 8% there) and many elsewhere (16% to 44%). This costs
nothing extra: it is computed from the proposals validation already
makes. It is reported, not used to choose settings.


Validation uses seeds 100, 101 and 102, and testing uses seeds 103, 104
and 105, in every bin (42 runs each). These never overlap a training seed.
All 14 bins build for seeds 0–37 and 100–105.

## BFD and the score

BFD follows Section 2 of Dinitz and Itzhak (2017), with the rule from
their Section 4 that skips vertices whose distance has not changed since
their last scan. Ties are broken by smaller vertex index, so BFD is
deterministic: one run gives one exact score.

The score is the RAM-model cost (CLRS, Section 2.2), computed in
`metrics.py`. The search, the training and the tests all use this score.

## Why n, m and k are fixed in the comparison

**Plain version.** How much work BFD can possibly do depends on the size
of the graph and on how many edges are negative. Keeping n, m and k fixed
means a difference in final score measures how well each search arranged
the weights, not a difference in graph size.

**Formal version.** By Dinitz and Itzhak (2017), Theorem 3.4, BFD runs at
most neg(G) + 2 rounds, and each round is a Dijkstra scan costing
O(m + n log n) with a binary heap (CLRS, Section 22.3). Since neg(G) ≤ k
and the rounds are capped at n − 1, the cost is at most about
min(k + 2, n − 1) · (m + n log n). With n, m and k fixed, this ceiling is
the same for both searches.

**Worked example.** n = 20, m = 50, k = 20: at most min(22, 19) = 19
rounds, and at most 19 × 50 = 950 relaxations.

**Identical starts.** Both searches in a matched pair start from the
identical graph (same edges, signs and weights), built by
`start_graph(n, seed, m, k)`. The arrows stay fixed for the whole run;
with sign flips allowed, which edges are negative can change.

## The search

### Moves

Each step changes one edge. The edge is drawn first (each of the m edges
equally likely), then one mutation is chosen with equal probability among
those that apply to it:

- **weight increase:** the weight goes up, staying in its sign's range
  (for example 200 → 650, or −500 → −120);
- **weight decrease:** the weight goes down, staying in its sign's range;
- **sign flip:** w → −w (magnitude kept). A positive edge can only flip to
  negative, and a negative edge only to positive.

If the chosen mutation is impossible (an increase at the top of the range,
1000 or −1; a decrease at the bottom, 1 or −1000), another is drawn from
the remaining options for the same edge.

### The k counter (drift cap D = 1)

k may be at most 1 away from the target at any time:

| Current k | flip to negative | flip to positive |
| --- | --- | --- |
| target − 1 | allowed (back to target) | not allowed |
| target | allowed | allowed |
| target + 1 | not allowed | allowed (back to target) |

| Edge's flip allowed by the counter? | Options for the edge | Probability each |
| --- | --- | --- |
| yes | increase, decrease, its flip | 1/3 |
| no | increase, decrease | 1/2 |

The counter changes only when a flip's child is accepted.

**Why D = 1.** With D = 1, negatives can already end on any placement on
the fixed arrows (flip one up, then another down), so a larger cap adds
routes, not destinations, and the same rule holds at every size.

**Worked example.** m = 100, k = 40, current k = target: each edge is
flipped with probability 1/100 × 1/3 = 1/300, and a third of all moves
are flips.

### Unguided search (the baseline)

```text
best = current = start graph
repeat until 200,000 valid children are scored:
    child = current with one random move (rules above)
    if child is invalid: discard it (not counted)
    score child
    if score(child) > score(current): current = child
    track the best graph with k = target
```

**No forced last move.** The run simply ends when the budget is spent,
even if k ≠ target at that moment; its result is the best graph seen with
k = target. A forced repair flip was considered and dropped: the result
does not depend on it, and dropping it removes the case where repair
from target − 1 keeps failing.

### Guided search: random-size random subset

```text
best = start graph
P = model(best)                         # proposal: sign and weight per edge
repeat until 200,000 valid children are scored:
    D = edges where P differs from best
    if D is empty: D = one random move    # nothing left to suggest
    r = random size from 1 to |D|
    child = best with r randomly chosen changes from D applied
    if child is invalid: discard it (not counted), draw again
    score child
    if score(child) > score(best): best = child, P = model(best)
```

Why this policy: a trained network is deterministic, so without a random
subset a rejected proposal would repeat for the rest of the run. Small
subsets try the model's changes one or a few at a time, so good single
changes can be kept even if the whole proposal is bad; large subsets jump
quickly when it is good; a subset that moves k too far is just another
invalid child; the model is re-run only when the best graph changes.
Alternatives considered and not chosen: a fixed subset size, applying all
changes then trimming, one random edit before each model call, noise on
weights, a model that outputs a spread, dropout at test time.

### Control: random-size random subset of random changes

An unguided search run exactly like the guided one, except that its
changes come from random moves instead of the model:

```text
best = start graph
repeat until 200,000 valid children are scored:
    r = random size from 1 to R
    child = best with r random moves (rules above) on r distinct edges
    if child is invalid: discard it (not counted), draw again
    score child
    if score(child) > score(best): best = child
```

Purpose: the guided search changes several edges per child and the
unguided search changes one, so a guided win could come from changing
many edges at once rather than from learning. Comparing the model's
subsets with random subsets holds the subset size equal; comparing random
subsets with single random edits shows the effect of changing many edges
at once. Cost: 42 test runs of 200,000, the same as one guided model.

**R (fixed from validation).** One shared control for all five models.
After training, measure |D| (the number of edges where a model's
proposal differs from the start graph) for each model on the validation
graphs; R for each bin is the median |D| over all five models in that
bin. R is fixed before any test run. Reasons: tuning a baseline on
validation data, never test data, is standard practice (an under-tuned
baseline flatters the method; Melis et al. 2018; Lipton and Steinhardt
2018), and matching the control on everything except the factor being
tested is an ablation. One shared control (42 runs) rather than one per
model (210 runs) gives a slightly looser match for each model.

**Role (a check made out of an abundance of caution).** The control is
not part of the pass criterion and has no test of its own. It is
examined first, before the main results are interpreted: for each model,
median d against the control and wins out of 42. If a model does not
beat the control, that is treated as a warning that its gain may come
from changing many edges per child rather than from learning, and the
write-up says so. In the write-up it is presented as a caution check,
not as a result in its own right.

### Budget and validity, for all searches

- **Budget, validation and test:** 200,000 valid children per run, fixed,
  for both searches in every pair, so the comparison spends exactly the
  same. Wall-clock time is recorded, not equalised. Chosen after a
  calibration on the Mac (the 42 validation runs at 5,000, then at
  200,000: 910 s for all 42 with 4 workers).
- **Budget, training: patience that grows with the run.** Training runs
  only make targets, so they need not share a budget. A run is checked
  every 10,000 valid children; with v valid children so far and the last
  accepted child at a, it stops if v − a ≥ max(10,000, 0.5 v): nothing
  accepted for at least one block and for at least half the run so far.
  Hard maximum 2,000,000. A run that stalls early stops soon (no gain
  since 10,000 → stops at 20,000); one still improving late waits longer
  (last gain at 100,000 → may go on to 200,000). Why this rule: at a fixed
  200,000, m = 50 runs made their last improvement after a median of 5% of
  the budget, while m = 195 and 380 runs improved again as late as 83% to
  100% of it. A simpler rule, stopping after any 10,000 children with no
  gain, was compared and not chosen: late in a run the gaps between
  improvements grow longer than 10,000, so it cut dense runs short and
  gave them slightly worse targets (for example m = 380, k = 40: gain 5.26
  against 5.50 at a fixed 200,000). A patience run repeats the same
  children as a fixed-budget run with the same seed, up to where it stops.
- **Negative cycles:** a child with a negative cycle is invalid, its score
  is never used, and it is not counted toward the budget. By Dinitz and
  Itzhak (2017), Fact 3.1(3), BFD on a reachable negative cycle runs its
  full max(n − 1, 2) rounds (19 at n = 20), so its score is near the
  maximum. If allowed, such children would win, and the search would
  settle on trivially hard graphs.
- **Guard (redraw cap):** since invalid children are not counted, a run
  that draws 1,000 invalid children in a row ends there, keeps its best
  graph so far, and is recorded as hitting the cap. Cost: one check per
  draw (a count for k, one BFD run for a negative cycle, about 0.2 to 1
  second for 1,000 at n = 20), at most once per run. Invalid draws that
  are not in a row never trigger it; they are reported as the invalid
  rate.

### Negative cycles at each stage

A negative cycle is treated differently at each stage, and only one stage
can change what the model learns:

| Stage | Does the model learn here? | What a negative cycle costs |
| --- | --- | --- |
| Training (gradient steps) | yes: its weights change | nothing directly; the loss compares signs and sizes with the best graphs, which never have negative cycles, so the model learns from valid examples only, and no term in the loss looks for cycles |
| Validation (choosing λ and the epoch) | no weights change, but it chooses which version of the model is kept | penalised: an invalid proposal scores as the start graph (no gain), so a version that often proposes cycles is less likely to be kept |
| Test (guided search) | no: the model is frozen | free in budget, costs time; this keeps the budget equal between searches and is reported through the invalid rate and wall-clock time |

Example of the validation penalty (start 800, unguided result 1,600): at
epoch 10 the proposal is valid and scores 1,200 (ratio 0.75); at epoch
20 it has a negative cycle and scores as the start, 800 (ratio 0.50).
Epoch 10 wins on this graph; over the 42 validation graphs, the epoch
kept is the one whose proposals are both valid and good most often.

So the pressure against negative cycles is indirect: it works by choosing
among versions of the model, not by changing its weights. A direct
training penalty is not used in this experiment: whether a graph has a
negative cycle is a yes/no fact found by running Bellman–Ford, which
gives no gradient to learn from, so it would need a workaround. It is
listed as a possible later stage.

### Result of a run

The hill climb accepts only strictly higher children, so the current
graph is always the best seen so far. The **result of a run is the best
graph seen with k = target, and its score.** Each run stores the start
graph and this best graph.

## Logs

Each search writes, in `runs/<prefix>_n<N>_m<M>_k<K>_seed<S>/`:

- `children.csv.gz`: one row per child tried (`child, parent, kind,
  moves, k, invalid, score, accepted`), plus the seven BFD counts
  (rounds, scans, relaxations, updates, heapified, pops, pushes) for
  every valid child. `moves` lists each changed edge as
  [u, v, w_old, w_new], so the same columns serve one-move and subset
  children; a sign flip appears as w_new = −w_old. `invalid` gives the
  reason ("cycle" or "k"). The file is compressed with gzip as it is
  written and read directly by Python (about 5.5 times smaller: about
  4 GB for the 229 unguided runs uncompressed, under 1 GB compressed). The counts are logged so
  the score can be recomputed under another measure (for example rounds
  alone) if reviewers ask, with no new BFD runs.
- `improvements.csv`: one row per accepted child.
- `final.json`: the start, the valid and invalid counts, the result
  score, and the seconds used, with the start graph and the best graph
  with k = target.
- **Saved, not used for training:** for the start graph and the best
  graph of each run, the theory-based features from `features.py` and
  each edge's slack. They are kept for analysis and for a later project
  (a GAN-style generator of hard graphs), and can also be recomputed
  from any stored graph.

## Models

Five arms, chosen because this is a first ML experiment on graphs and
comparing model types is part of the learning. The GNN is the reference
model: it is the one built for graphs, so it is expected to suit this
task best, and the shared settings (model size, learning rate, λ) are
set by it. In the test, all five models are treated alike: each can
pass or not, under the same criterion:

- **GNN** (graph neural network): vertices exchange messages along edges
  in each layer. Suited here because its output does not depend on how
  vertices are numbered, one set of weights runs at every n, and its
  computation lines up with Bellman–Ford (Xu et al. 2020).
  **Aggregation: max.** In each layer, each vertex combines its
  neighbours' messages by taking the largest value of each number,
  instead of the average used in the First Experiment. Reason: a
  vertex's shortest distance is decided by one neighbour, and an average
  dilutes that one signal while a maximum can pick it out. Veličković et
  al. (2020) trained GNNs to imitate breadth-first search and
  Bellman–Ford and found that message passing with a maximisation
  aggregator performed clearly best. This is a design choice informed by
  theory; it gives the model no information about any graph, so the
  model still learns only from the data.
- **CNN** and **RNN**: as in the First Experiment (a grid of the
  adjacency matrix; a sequence of the sorted edge list), with a new
  output head.
- **Linear model** and **MLP** (baselines): per-edge models on the same
  features, with no message passing. They show whether the neural
  readers, and graph structure, add anything beyond the features.

**Caution on the choice of models.** The GNN is the standard choice for
learning on graphs. CNNs and RNNs are not usually used this way: a CNN
filter over the n × n grid looks at vertices with nearby numbers, and an
RNN reads the edges in an arbitrary sorted order, so neither structure
matches the graph's. A per-edge linear model or MLP with no message
passing is used in the graph-learning literature mainly as a baseline.
They are included because this is a first experiment on graphs, and
part of its aim is to learn how and why these models behave as they do
on this task, and what is practical.

**Model size: matched to the GNN.** The GNN is the standard model for
graphs and the most constrained (it reuses the same weights at every
vertex and ignores vertex numbering), so its size is the reference. The
CNN, RNN and MLP are given widths that bring them within about 2% of the
GNN's parameter count, so a difference between arms is less likely to
come from size alone (fixed parameter budgets are used for the same
reason in Dwivedi et al. 2023). Planning counts, with raw inputs and a
two-output head per edge (exact counts are confirmed when `models.py`
is adapted):

| Model | Shape | Parameters |
| --- | --- | --- |
| GNN | 4 layers, 32-wide vertex vectors, max aggregation; head 64 | 17,730 (reference) |
| CNN | 3 convolutions, 26 channels; head 64 | 18,028 (+1.7%) |
| RNN | two-way GRU, hidden size 42; head 64 | 17,794 (+0.4%) |
| MLP | per edge, 2 hidden layers of 128 | 17,666 (−0.4%) |
| Linear | per edge, no hidden layer | 14 (cannot be matched; the floor) |

Caveat: equal parameter counts do not make equally capable models,
because each architecture reuses its weights differently; matching size
is the standard practical control, not a perfect one.

**Inputs: the raw graph only.** Each edge's endpoints, weight and sign,
and vertex degrees (counts). The models learn only from the randomly
generated data, with no hints from how BFD works. So the features from
`features.py` (shortest distance from vertex 0, fewest negative edges on
a shortest path, whether an edge lies on a shortest path, tree depth,
negative tree edges) are not given to the models, and neither is any
new theory-based feature such as an edge's slack
(w(u, v) + dist(u) − dist(v)). This changes the First Experiment's
readers, which received `dist`, `neg` and `on_sp`. The question the
experiment asks is whether models can learn what makes a graph hard
from data alone.

**Graph-level columns.** Every edge's input row also carries two numbers
describing its whole graph, the same in every row of one graph: the
density m ÷ n(n − 1) (0.13 to 1.0) and the share of negative edges
k ÷ m (0.05 to 0.82). They are counts of the input, not theory about
BFD. Reason: without them, the linear model, the MLP and the GNN (whose
max aggregation cannot count) cannot tell a dense graph with mostly
negative edges, where the targets barely change, from a sparse one. n is
not a column: every training graph has n = 20, so the column would never
vary, and at the later n = 35 and 40 tests it would take values never
seen in training.

**Outputs.** Two per edge: a sign output (the probability that the edge is
negative) and a size output (the weight's magnitude, scaled by 1/1000).
Reason: which edges are negative shapes the shortest paths, so the sign is
learned as its own task.

**From outputs to a proposal.** Sign: negative if the probability is
above 0.5, positive otherwise. Weight: size × 1000, rounded to an integer
and clipped to [1, 1000], then given that sign. Example: probability 0.8,
size 0.347 → weight −347. A proposal with too many negatives needs no
special rule: a subset that moves k too far is an invalid child.

## Training

- **Target.** The best graph itself. One example per training run: input
  the start graph, target the best graph with k = target that the
  unguided run reached. 145 training graphs, 15,400 edge labels.
- **Loss.** Total = sign loss (cross-entropy) + λ × size loss (mean
  squared error).
- **Optimizer.** Adam with learning rate 1e-3 for all five models, the
  standard default (Kingma and Ba 2015; also PyTorch's default), so the
  models are compared under the same training conditions. Fallback, used
  only if training shows it is needed: if the training loss jumps around
  or grows (too high), or barely moves over many epochs (too low), try
  3e-4 or 3e-3 on validation, and record any change before the test.
  The learning rate is often the most important setting to tune
  (Goodfellow et al. 2016, Section 11.4.1); early stopping limits the
  cost of a rate that is somewhat off.
- **λ.** Chosen once, with the GNN: train it with a few values (for
  example 0.1, 1, 10), compare them on validation, and use the winner for
  all five models, before any test run. Reason: the GNN is the reference
  model, the one built for graphs, so the others are trained under its
  settings (as with model size and learning rate).
- **Epochs.** Early stopping (Goodfellow et al. 2016, Section 7.8): after
  each epoch, compute the validation measure and keep the model from the
  best epoch, up to 50 epochs.
- **Validation measure.** For each validation graph: the BFD score of the
  model's proposal (P = model(start), made valid as below, scored once) divided by
  the unguided result on the same seed. These ratios are compared across
  settings, so every bin counts equally (raw scores would let the dense
  bins decide). The 42 unguided validation runs give the baselines at no
  extra cost. Theory (Goodfellow et al. 2016, Sections 5.3 and 8.1.2):
  choose settings by the measure that matters on held-out data, not by the
  training loss.
  **Making the proposal valid.** The proposal is built by the same rule
  as in the guided search ("From outputs to a proposal": negative if the
  sign probability is above 0.5; size × 1000, rounded, clipped to
  [1, 1000]), so validation and test see the same proposals. If the
  proposal is invalid (k more than 1 from the target, or a negative
  cycle), its score is taken to be the start graph's score (no gain).
  Example: start 800, unguided result 1,600, invalid proposal: ratio
  800 ÷ 1,600 = 0.5, the same as a proposal that changed nothing. This
  penalises invalid proposals and adds no randomness. (Forcing exactly k
  negatives by the top-k sign probabilities was considered and dropped,
  because it would differ from the rule used in the guided search.)
- **Watch separately.** Sign accuracy on the negative edges: the share of
  negatives ranges from 5% (m = 380, k = 20) to 82% (m = 195, k = 160).

## Evaluation

### Primary test

For each bin and test seed (103–105), run the unguided search and each
guided search from the same start with the same budget. For each matched
pair, compute d. That gives 42 pairs per guided model.

For scale: if a model made no difference, it would need about 27 wins
of 42 to reach p < 0.05 on a simple one-sided sign test. The Wilcoxon
signed-rank test also uses the sizes of the differences, so it is
somewhat more sensitive. A result that does not pass is reported as
"not shown", not as "no effect".

**Pass criterion (fixed).** For each guided model, a one-sided Wilcoxon
signed-rank test on its 42 values of d, testing whether guided beats
unguided (the alternative is d > 0). The five p-values are corrected
with Holm's method (Holm 1979): sort them from smallest to largest,
compare the smallest with 0.05/5, the next with 0.05/4, and so on,
stopping at the first that fails. A model **passes** if its corrected
p < 0.05: it beats the unguided random search. Every model reports both
its p-value and its Holm-corrected p-value. Otherwise the result is
**not shown**: the test asks only whether guided is better, so it cannot
declare that a model is worse; median d and the per-bin results are
reported either way. Reasons: Wilcoxon uses the sizes of the
differences as well as their signs, without assuming a bell shape;
one-sided because only "better" matters; Holm because five models are
tested, so the chance of any false pass stays at 5% overall;
significance only, with no minimum size of effect.

### Secondary measures

1. **Score curve.** Best score after every 20,000 scorings, divided by the
   unguided result for the same pair.
2. **Acceptance rate.** Accepted children ÷ valid children scored.
3. **Invalid rate and redraws.** For each search, including guided
   subsets discarded as invalid.
4. **Per-bin results.** d for each bin (3 pairs each), descriptive only.
5. **Wall-clock time.** Reported, not equalised.
6. **Control comparison (reported only).** For each model, median d
   against the random-subset control and wins out of 42; also the
   control against the single-edit unguided search.
7. **Training data check.** For each training run: accepted mutations,
   edges that differ between start and best graph, and sign changes.

## Fixed before the primary test

- The moves, the k counter and D = 1; the 200,000 budget.
- The bins and seeds above.
- The guided policy, the redraw cap, and the control's R for each bin.
- λ (one value, chosen with the GNN); for each model, the epoch kept; the
  learning rate (1e-3 unless the fallback was used).
- The pass criterion.

No setting is changed after the first test result is seen.

## Expected outcomes

1. **The model learns signs easily but sizes poorly.** Within one run few
   signs may change, so the sign target is close to the start's signs.
2. **Gains in some bins, not others.** Dense bins have more improvements
   and more room; sparse bins stall early.
3. **Small or no gains.** The targets are where random search ended, so
   the model's proposals may add little beyond a head start.

## Limits

These are stated with the results.

- **Teacher ceiling.** The model imitates where random search ended.
- **Loss versus score.** Close weights do not guarantee hard graphs: one
  misplaced weight can remove a round.
- **Seed graphs versus later graphs.** The model trains on start graphs
  but is run on later best graphs during the search.
- **λ and epochs chosen by first guesses.** The validation measure scores
  the model's first proposal, not a whole guided run; and choosing the
  best of many settings on 42 graphs makes validation scores optimistic.
  Only the test gives an honest estimate.
- **Few dense examples.** Each complete-graph bin has 2 training graphs;
  one bin pair (m = 50) supplies 76 of 145.
- **D = 1.** Routes that need several extra negatives at once are closed;
  a single flip must raise the score on its own to be accepted.
- **Fixed arrows.** Each run explores weights and signs on its start
  graph's arrows. The test covers 42 start graphs drawn by `random_graph`;
  graphs built another way (for example hand-made BAD graphs) are not
  covered.
- **Raw inputs only.** The models receive no theory-based features, so
  anything they learn about shortest-path structure comes from the 145
  training graphs alone. A success is therefore strong evidence that
  hardness can be learned from data; a failure cannot by itself separate
  "not learnable from raw graphs" from "not enough data for this model".
- **Model choice.** CNN and RNN readers are not standard for graphs, and
  the linear model and MLP are baselines; differences between arms may
  reflect these mismatches rather than what can be learned.
- **Indirect pressure against negative cycles.** Training never sees a
  negative cycle; only validation penalises them, by choosing among
  versions of the model. A model may therefore still propose cycles in
  the test, where they cost time but not budget.
- **Scope.** n = 20 only; no negative cycles.

## Open decisions

None at present. Any new decision is recorded here before the stage it
affects.

## Why the worst graph for BFD is a separate question

It is tempting to build the hardest graph by hand: put all k negative
edges on one path. That does not work, for three reasons.

1. **Many negative edges on a path is only a ceiling.** In the chain
   0 → 1 → 2 → 3 with weights −1, Dijkstra takes the vertices in path
   order, every distance is right after round 1, and BFD stops after 2
   rounds (checked with `bfd.py`).
2. **Extra rounds need decoy edges.** The tightness graph (Dinitz and
   Itzhak 2017, Section 6) adds edges from the source that make Dijkstra
   take the path in the wrong order, so each round fixes only one more
   vertex. The hardness comes from how the chain and the decoys
   interact.
3. **The score is RAM cost, not rounds.** With the skip rule, a round
   rescans only vertices whose distance changed, so the graph with the
   most rounds is not automatically the one with the highest score.

This experiment asks the narrower question in its purpose. Hand-built
hard graphs can serve as reference points later.

## Possible later stages

Each would need its own decision.

- **Scaling tests** at n = 35 and n = 40 (every model must accept a
  different n). A child costs roughly 4 times as much at n = 35 and 6
  times at n = 40.
- **A smaller k** (for example 10) so the m = 25 row has a bin.
- **Other approaches** if the guided search ends worse: training on
  outcomes (a value), beam or lookahead search, reinforcement learning.
- **A direct training penalty for negative cycles** (needs a workaround,
  since a yes/no cycle check gives no gradient).
- **Larger D, paired flips, rewiring.**
- **Negative-cycle graphs**, with a score that does not reward them.

## Sources

- Y. Dinitz, R. Itzhak, *Hybrid Bellman–Ford–Dijkstra algorithm*, Journal
  of Discrete Algorithms 42 (2017). doi:10.1016/j.jda.2017.01.001
- B. V. Cherkassky, A. V. Goldberg, *Negative-cycle detection
  algorithms*, Mathematical Programming 85 (1999).
  doi:10.1007/s101070050058
- T. H. Cormen et al., *Introduction to Algorithms*, 4th ed. (2022).
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*,
  ICLR 2015. arXiv:1412.6980
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press
  (2016). https://www.deeplearningbook.org/
- P. Veličković, R. Ying, M. Padovano, R. Hadsell, C. Blundell, *Neural
  Execution of Graph Algorithms*, ICLR 2020. arXiv:1910.10593
- K. Xu et al., *What Can Neural Networks Reason About?*, ICLR 2020.
  arXiv:1905.13211
- F. Scarselli et al., *The Graph Neural Network Model*, IEEE
  Transactions on Neural Networks 20 (2009). doi:10.1109/TNN.2008.2005605
- G. Melis, C. Dyer, P. Blunsom, *On the State of the Art of Evaluation
  in Neural Language Models*, ICLR 2018. arXiv:1707.05589
- Z. C. Lipton, J. Steinhardt, *Troubling Trends in Machine Learning
  Scholarship* (2018). arXiv:1807.03341
- V. P. Dwivedi et al., *Benchmarking Graph Neural Networks*, JMLR 24
  (2023). arXiv:2003.00982
- S. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*,
  Scandinavian Journal of Statistics 6 (1979).
