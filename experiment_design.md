# SSSP hardness critic: experiment design

Dec 15, 2026 · @Arsh Singh

## Purpose and research question

The study compares machine-learning methods for making graphs that are hard for a negative-weight shortest-path algorithm (BFD), trained on small graphs and tested on larger ones.

**Research question.** At n = 64 vertices, with the same budget of 100,000 BFD scorings, which learned guide, if any, makes a hill-climbing search reach higher scores than random edits do, starting from the same graphs?

The methods differ along two separate axes:

1. **How the model reads the graph:** a graph neural network (GNN), a convolutional network (CNN) or a recurrent network (RNN).
2. **How the model learns:** supervised, from logs of a random search, or by reinforcement learning (RL), from its own searches.

All models are trained on n = 32 graphs only. The main test is at n = 64. A second test at n = 128, run for every arm, checks whether some models scale better than others. Test graphs are never used for training or model choice.

The contribution is a controlled comparison of methods (machine learning applied to a graph problem), not a claim to have found new hard instances. The literature suggests GNNs suit graph inputs best; the CNN and RNN arms test whether that holds here. This first pass covers graphs without negative cycles; graphs with negative cycles are planned for a second pass.

## Key terms

| Term | Meaning |
| --- | --- |
| Graph, n, m | Vertices joined by directed edges. n is the number of vertices, m the number of edges. |
| Edge weight | A number on each edge, in [-1000, 1000]. It can be negative. |
| k | The number of edges with a negative weight. Fixed within a run. |
| Negative cycle | A loop of edges whose weights add up to less than zero. Excluded in this pass. |
| BFD | The hybrid Bellman–Ford–Dijkstra algorithm of Dinitz and Itzhak (2017). It repeats Dijkstra rounds until no distance changes. |
| Score | The RAM-model cost of one BFD run: relaxations + (pops + pushes) × ⌈log₂ n⌉ + heapified + rounds. Higher means harder. |
| Normalised score | Score divided by m + n × ⌈log₂ n⌉, about one Dijkstra round's cost. Used only to report scores from different starts or sizes side by side. |
| Scoring | One BFD run on a valid child. Children with a negative cycle also run through BFD, which is how the cycle is found, but they do not count. The budget counts scorings of valid children: 1,000,000 per run at n = 32, 100,000 per test run. |
| Edit | A new weight for one edge, with the same sign as before, so m and k stay fixed. |
| Parent, child | The current graph, and the graph after one edit to it. |
| Candidate set | All children tried on the same parent. |
| Gain, relative gain | Child score minus parent score; and that gain divided by the parent's score, which has no units and so compares across sizes. |
| Hill climb | Try an edit; keep it only if the score rises; repeat. |
| Start, seed | One (n, m, k) combination used to build the first graph; a number that fixes the random choices so a run can be repeated exactly. |
| Neural network | A function with many adjustable numbers (parameters), tuned on examples so its outputs become useful. |
| GNN | Graph neural network. Each vertex repeatedly combines information from its neighbours (message passing). Relabelling the vertices does not change what it computes. |
| CNN | Convolutional neural network. Slides small filters over a grid, here the n × n table of edge weights, as over an image. Relabelling vertices reshuffles the grid. |
| RNN | Recurrent neural network. Reads a sequence one item at a time, here the list of edges, carrying a memory forward. The order of the list matters. |
| Supervised learning | Learning from examples with known answers, here scored candidate sets from logs. |
| Ranking loss | A training target that rewards putting better candidates above worse ones in the same set, ignoring the scale of the gains. |
| Reinforcement learning (RL) | Learning by acting: the model makes choices, sees the rewards, and adjusts itself. |
| Arm | One way of choosing edits that is compared with the others: the unguided search, or a search guided by one trained model. |
| Reader | The part of a model that turns the graph into numbers: a GNN, a CNN or an RNN. |

## Design

The study runs in two stages: all three model readers trained with supervision, then RL fine-tuning of the one that does best in stage 1 validation. That gives four guided arms plus the unguided baseline.

### At a glance

One random search produces the training data, three readers learn from it, the best one also learns by RL, and every model then guides searches on bigger graphs, compared with the random search from the same starts.

```text
                    TRAIN (n = 32)                         TEST (n = 64; 128)
  ==================================================   ==========================

  random hill climb
  (6 starts x 4 seeds)
          |
          v
     D1: every child,
     scored by BFD
          |
          +--> GNN, supervised ---+
          +--> RNN, supervised ---+--> validate on   --> GNN-S  --+
          +--> CNN, supervised ---+    held-out seed     RNN-S  --+
                                      |                  CNN-S  --+
                                      | best reader             |
                                      v                         |
                              RL with best reader               |
                              (learns from its own              |
                               searches, D3)  -------> RL ------+
                                                                |
                                                                v
                                        unguided baseline ---> compare best
                                        (D2)             score after
                                                               100,000 BFD
                                                               scorings,
                                                               12 matched pairs
```

### The two axes

```text
                         how the model learns
                   supervised (D1 logs)   RL (own searches)
how it   GNN            arm S-GNN         \
reads    CNN            arm S-CNN          >-- arm RL: one reader,
the      RNN            arm S-RNN         /    the best S arm at n = 32
graph
  baseline:  unguided (random edits), no model
```

1. **Stage 1, supervised (3 arms).** The three readers share the same training data (D1), so adding readers costs only training time, not new searches.
2. **Stage 2, RL fine-tuning (1 arm).** The supervised model with the best stage 1 validation score at n = 32 keeps training by RL on its own searches (fine-tuning). The choice is made before any test run. The question: does an RL step improve the best supervised network?

Every arm uses the same search loop, starts, seeds, budget and validity checks, so a difference between arms comes only from the model.

## Search loop and model readers

All arms share one loop and differ only in how the next edit is chosen. A model never replaces BFD: every accepted edit is checked by a real scoring.

```text
current graph G = start graph
repeat until the budget of valid children is spent:
    unguided:  e = one random edit
    guided:    draw C random edits; the model gives each a number;
               e = the edit with the highest number
    child = G with e applied
    run BFD on child
    if BFD finds a negative cycle:
        log child with invalid = 1 (not counted toward the budget)
    else:
        log child with its score   (counts 1 toward the budget)
        if score(child) > score(G):
            G = child                  (accepted)
```

C, the number of candidates per step, is 64 for every reader. If a one-off timing test of the untrained readers at n = 128 shows the network takes longer per step than BFD, C drops to 16 for all readers.

### Graphs, edits and scoring

- **Start graphs** come from `random_graph`, following the generator of Cherkassky and Goldberg (1999): weights are built from vertex potentials so that no negative cycle can occur, a random Hamiltonian cycle (one cycle through every vertex) keeps every vertex reachable from the source, and weights lie in [−1000, 1000].
- **Edits:** one move only. It picks a random edge and gives it a new weight of the same sign, never equal to the old one: a value in [−1000, −1] if the weight was negative, in [0, 1000] otherwise. No edge is added or removed and no sign changes, so m and k stay fixed.
- **BFD** follows Section 2 of Dinitz and Itzhak (2017), with the rule from their Section 4 that skips vertices whose distance has not changed since the previous round.

### What each reader sees

Each reader turns the current graph into numbers, then a small multilayer perceptron (MLP, a few fully connected layers) scores each candidate edit from the reader's output plus the edit itself: old weight and new weight. Inputs are scaled (weights ÷ 1000, fractions instead of counts) so values look alike at n = 32, 64 and 128.

```text
  the same small graph, n = 4, seen three ways

  graph:            GNN view:              CNN view (weight grid):     RNN view (edge list):

   0 ---5--> 1      vertex 1 hears from    to:   0    1    2    3       (0,1,  5)
   |         |      0 and sends to 3          0  .    5   -2    .       (0,2, -2)
  -2         7                              1  .    .    .    7       (1,3,  7)
   v         v      vertex 3 hears from     2  .    .    .    4       (2,3,  4)
   2 ---4--> 3      1 and 2                 3  .    .    .    .        read in order -->

                    (". " = no edge)
```

1. **GNN.** Each vertex starts with its in-degree, out-degree and fraction of negative edges. In each of 4 message-passing layers, every vertex combines its own vector with its neighbours'. A candidate edit on edge (u, v) is scored from the vectors of u and v.
2. **CNN.** The input is the n × n grid of edge weights, with a second channel marking which cells hold an edge. Convolution layers build a feature grid of the same size; a candidate on (u, v) is scored from cell (u, v) plus summaries of row u and column v. The network has no fixed-size layer, so the same model runs on 32 × 32, 64 × 64 and 128 × 128 grids. Vertices are randomly relabelled during training, since the labels carry no meaning.
3. **RNN.** The input is the edge list sorted by source then target, each edge given as its weight and its end vertices' degrees (not their labels, which have no meaning at another size). A two-way gated recurrent unit (GRU) reads the list forward and backward; a candidate is scored from the GRU's output at that edge's position. The list is 2 times longer than in training at n = 64 and 4 times longer at n = 128.

The GNN has 4 layers, so it reaches far at every size; its width, and the depth and width of the CNN and RNN, are chosen on the validation seed from a small grid, then frozen before any test run.

## Training methods

Supervised training learns which edits the random search found good; RL learns which edits are good on the graphs its own choices lead to.

### Supervised ranking (stage 1, all three readers)

1. **Data:** candidate sets from the n = 32 unguided runs (D1). Each set holds every child tried on one parent, with its real BFD score.
2. **Loss:** pairwise ranking. For every pair of candidates in the same set with different gains, the loss pushes the better one above the worse one. Invalid children (negative cycle) rank below every valid one.
3. **Sampling:** each training example draws C children from one candidate set, always keeping the accepted one when there is one, so the model practises the same choice it faces in the search.
4. **Model choice:** the GNN's depth is fixed at 4 layers; the other sizes are chosen on the validation seed, then frozen.

### RL fine-tuning (stage 2, one reader)

1. **Starting point:** the trained supervised model of the best reader, so RL changes an already working network rather than learning from nothing.
2. **Action:** pick one of the C candidates.
3. **Reward:** the relative gain of the scored child, negative if the child is worse.
4. **Learning:** the network is trained to predict the reward of each candidate it tried (value regression).
5. **Exploration:** during training only, with probability ε it picks a random candidate, so it keeps seeing edits it would not choose. ε = 0 in the test.
6. **Rounds:** run searches at n = 32 with the current model, add the scored children to its data (D3), retrain, repeat.
7. **Training budget:** RL fine-tuning uses at most 18 million scorings, the same number as the supervised training data. The fine-tuned model has therefore seen D1 plus its own D3, chosen by itself. Both totals are reported with the results, as is standard for RL (count every interaction with the environment, here every BFD scoring).

## Datasets

Four datasets are needed. D1 logs every child tried, not only the accepted ones, because supervised training needs whole candidate sets.

| Dataset | n | Runs | Scorings per run | Files per run | Used for |
| --- | --- | --- | --- | --- | --- |
| D1: unguided children | 32 | 6 starts × 4 seeds = 24 | 1,000,000 | `children.csv`, `improvements.csv`, `final.json` | Supervised training (all readers), validation |
| D2: unguided baseline | 64 and 128 | 6 starts × 2 seeds = 12 per size | 100,000 | `improvements.csv`, `final.json` | Test baseline |
| D3: RL experience | 32 | Rounds of RL searches | Capped at D1's training scorings | `children.csv` | RL training |
| D4: guided test runs | 64 and 128 | 12 per arm × 4 arms = 48 per size | 100,000 | `improvements.csv`, `final.json` | Test |

D1 uses 4 seeds per start: 3 for training and 1 for validation.

### The starts

The start grid keeps m/n and k/n the same at all three sizes, so test graphs have the same average degree and negative share as training graphs.

```text
             n = 32 (train)     n = 64 (main test)    n = 128 (second test)
  m        64   128   256      128   256   512       256   512   1024
  m/n       2     4     8        2     4     8         2     4      8
  k          8     32              16     64             32     128
  k/n      0.25   1.0             0.25    1.0           0.25    1.0

  starts = 3 values of m x 2 values of k = 6 per size
```

### What one run produces

A run is a chain of accepted graphs. Each parent has a candidate set: every child tried on it. Most children are rejected; one is accepted and becomes the next parent.

```text
  G0 --+-- child 1:  gain  -12          rejected
       +-- child 2:  negative cycle     rejected (invalid, not counted)
       +-- child 3:  gain    0          rejected (no rise)
       +-- child 4:  gain +206          ACCEPTED --> G1

  G1 --+-- child 5:  gain  -40          rejected
       +-- child 6:  gain  +10          ACCEPTED --> G2
  ...

  candidate set of G0 = {1, 2, 3, 4}
  candidate set of G1 = {5, 6}
```

`improvements.csv` keeps only accepted children, and `children.csv` keeps every child. Example rows (invented for illustration, except the edit and gain of child 6, which come from a real n = 32 run):

```csv
child,parent,u,v,w_old,w_new,invalid,score,accepted
1,0,4,9,310,55,0,5988,0
2,0,12,3,87,2,1,,0
3,0,7,20,-14,-402,0,6000,0
4,0,31,16,-171,-914,0,6206,1
5,1,2,8,61,640,0,6166,0
6,1,30,15,-726,-267,0,6216,1
```

Here the start score is taken as 6,000 for illustration. All rows with the same `parent` form one candidate set; `score` is empty for invalid children. The same format is used for D3, so one loader serves both training methods; D3 holds one row per scored child, and candidates the RL model passed over are not logged. The score is the RAM-model score, the same as in the test. Other cost measures, for reporting, come from rescoring replayed accepted graphs.

### Training and validation split

```text
  D1, n = 32, per start:   seed 0   seed 1   seed 2   seed 3
                           train    train    train    valid

  D2 and D4, n = 64, 128: never read during training or model choice
```

Splitting by seed keeps every row of a chain on one side, since rows within a chain are closely related. All three readers use the same split.

### Size and time (estimates)

1. **D1 rows:** 24 runs × 1,000,000 children = 24 million rows; at roughly 50 bytes per row, about 1.2 GB.
2. **D1 time:** the fixed-m n = 32 runs took 430 to 2,400 seconds each, so two waves on 12 workers take roughly 80 minutes, plus the cost of writing every row.
3. **D4 time per arm:** at n = 128, from the baseline runs, about 15 minutes per run at m = 256, 28 at m = 512 and an estimated 58 at m = 1024, so about 6.7 CPU-hours per arm. At n = 64 the time per scoring is measured with its baseline runs and should fall between the n = 32 and n = 128 timings.
4. **D4 total:** at n = 128, 4 arms ≈ 27 CPU-hours, about 2.5 to 3 hours on 12 workers. n = 64 adds 12 baseline runs and 48 guided runs, expected to take less. Network time per step comes on top.

### How the data flows

```text
  D1: n=32 unguided --> children.csv --+--> train S-GNN --+
                                       +--> train S-CNN --+--> validate on seed 3
                                       +--> train S-RNN --+        |
                                                                   v
  D3: n=32 RL searches with the best reader --> children.csv --> retrain (rounds)

  test, n=64 (main) and n=128 (second), 12 starts and seeds each:
      D2 unguided -----------+
      D4 S-GNN, S-CNN,       +--> compare best scores
         S-RNN, RL -----------+
```

## Evaluation

Each guided arm is compared with the unguided arm in 12 matched pairs at n = 64 (same start, same seed, 100,000 scorings each), with a correction because four arms are tested. The same comparison is repeated at n = 128 as a second test, for every arm, with its own correction.

### Primary measure

For each of the 12 (start, seed) pairs and each guided arm:

```latex
d = \frac{S_{\text{guided}} - S_{\text{unguided}}}{S_{\text{unguided}}}
```

where S is the best score reached within the budget. d = 0.05 means the guided arm ended 5% higher.

**Test:** a two-sided Wilcoxon signed-rank test on each arm's 12 values of d, with Holm's correction for the 4 arms, applied separately at n = 64 and at n = 128. Holm's method compares the smallest p-value with 0.05 ÷ 4 = 0.0125, the next with 0.05 ÷ 3, and so on, stopping at the first that fails.

Worked example with the simpler sign test: if 11 of 12 pairs favour an arm, p ≈ 0.006, which passes 0.0125; if 10 of 12 do, p ≈ 0.039, which passes on its own but fails the corrected threshold. So with 12 pairs only a fairly consistent difference will count, and that limit is reported.

### Scaling

For each arm, the scaling drop compares its two test sizes:

```text
  scaling drop = median d at n = 64  -  median d at n = 128
```

Example: an arm at +3% at n = 64 and +1% at n = 128 has a drop of 2 points; an arm at +1% at both sizes has a drop of 0 and so scales better, though it was weaker at n = 64. The drop is descriptive, not a test: the two sizes start from different graphs, so runs cannot be paired across sizes, and with 12 pairs per size and one trained model per arm, differences between drops may be noise or training luck.

### Normalised score (for reporting)

The raw score grows with graph size whether or not a graph is hard, so raw scores from different starts or sizes are not compared directly. Wherever they appear side by side, such as a table of the hardest graph found per start or a plot across m/n, the analysis reports the normalised score:

```latex
\text{normalised score} = \frac{\text{score}}{m + n \lceil \log_2 n \rceil}
```

The divisor is roughly the cost of one Dijkstra round in the same RAM model (each edge relaxed once, each vertex through the heap once), so the result reads as "about this many rounds' worth of work"; BFD runs at most n − 1 rounds. Example: n = 32 and m = 64 give a divisor of 64 + 32 × 5 = 224, so a score of 6,206 becomes about 27.7. The divisor is a convention, not an exact cost, since heap pushes depend on how many distances change.

The search, training and tests use the raw score: within a run n and m are fixed, so dividing would change no decision, and d and relative gain are already ratios.

### Secondary measures

1. **Score curve:** best score after every 1,000 scorings, divided by the unguided final score for the same pair; median and spread over the 12 pairs.
2. **Scorings to match:** how many scorings each guided arm needs to reach the unguided final score, or "not reached".
3. **Acceptance rate:** accepted children ÷ scorings, showing directly whether a model picks improving edits more often than random.
4. **Reader comparison:** the three supervised arms compared with each other (descriptive, no extra test), to answer whether the graph-aware GNN beats the CNN and RNN.
5. **Wall-clock time:** seconds per run, including network time. The budget is scorings, so time is reported, not equalised.
6. **Model variation:** each arm is trained once, with a fixed model seed, so its result rests on a single trained model. Small gaps between arms are read with that in mind.

### Validation check at n = 32 (before any test run)

On the held-out seed's candidate sets, each reader's top pick should be an improving edit more often than a random pick from the same set. A reader that fails this is reported as failed and not run at either test size. The best of the three, the one whose top pick is an improving edit most often, passes on to the RL stage.

### Rules fixed before the test

- [ ] Confirm that logging every child does not change the search: with the same seed, the accepted edits must match, row for row, those of a run logging only accepted edits, so D2 remains a valid baseline.
- [ ] Check every D2 run with `check_pilot.py`: complete runs, valid chains.
- [ ] Record C, each reader's size, ε, the RL training budget and the number of model seeds in the ROADMAP.
- [ ] Record the primary measure, the test and the correction in the ROADMAP.
- [ ] No setting is changed after the first test result is seen, at either size.

## Expected outcomes

The most likely result is that the supervised GNN climbs fastest early, the CNN and RNN help less, and all arms end within the seed-to-seed spread of the unguided arm, so few final-score tests pass after correction. These are expectations from the literature and earlier runs, not measurements.

1. **Validation at n = 32: likely to pass for the GNN.** Random edits rarely improve the graph: in earlier n = 32 runs, 925 to 1,410 of 1,000,000 children were accepted, about 0.1%. A model needs only modest skill to beat that rate.
2. **GNN ahead of CNN and RNN.** The CNN and RNN see vertex order, which carries no meaning, and must learn around it. Graph-aware models replaced them for graph inputs in the literature for this reason.
3. **Size transfer hurts the CNN and RNN most.** Their inputs are 4 times (CNN grid) and 2 times (RNN list) larger than in training at n = 64, and 16 and 4 times at n = 128, while a GNN applies the same per-vertex step regardless of size.
4. **RL fine-tuning: a small gain or none.** This is a guess. It may help, because it trains on the graphs its own choices lead to, or hurt, because RL updates are noisy and can undo some of what supervised training learned.
5. **Small final gains.** Near the end of a run, few edits improve the graph at all; if none of the C candidates improves it, no model can help, so the arms tend to converge.
6. **Possible negative result:** a reader may give d < 0 at either size. A drop from n = 64 to n = 128 would show where size transfer weakens; it is reported as a finding either way.

### Mock result graphs

**MOCK: invented shapes to show the planned figures, not data.**

Figure 1, score curves for the unguided arm, the best supervised arm and the RL arm:

```text
  best score / unguided final score (median of 12 pairs)

  1.00 |                 S   S   *   *   *   *   *
  0.95 |         S   *   L   *   U   U
  0.90 |     S   L   U   U
  0.85 |     L   U
  0.80 |     U
  0.75 |
  0.70 | *
       +--------------------------------------------
         0       20k     40k     60k     80k     100k
                      BFD scorings spent

  U = unguided   S = best supervised arm   L = RL arm   * = lines overlap
```

Figure 2, the primary measure for every guided arm:

```text
                      d = (guided - unguided) / unguided, per pair
                      -10%      -5%       0         +5%       +10%
                      |         |         |         |         |
  GNN, supervised                     [---|---o-------]
  RNN, supervised                 [-------|-o-----]
  CNN, supervised             [---------o-|-----]
  RL (chosen reader)            [---------o---------]

  o = median of 12 pairs   [ ] = lowest to highest pair   | = zero
```

The real figures will also show the spread over the 12 pairs as a band around each curve, and mark the arms that pass the corrected test.

### How to read the possible results

| What is seen | What it means |
| --- | --- |
| A guided curve higher early, same final score | The model makes the search more efficient, not stronger. Report scorings to match. |
| A guided arm higher in most pairs, passing after correction | The model finds harder graphs with the same budget. Check before trusting it: rerun a few pairs. |
| GNN clearly ahead of CNN and RNN | Reading the graph as a graph matters for this task. |
| All three readers alike | The edit features, not the reader, carry the signal. |
| A reader passes validation, fails the test | The size jump, not the training, is the problem. |
| RL ahead of its supervised counterpart | Training on its own graphs outweighs the noisier signal. |

## Known limits

These limits are part of the design and are reported with the results.

- **Distribution shift:** supervised models learn from graphs the unguided search visited; guided searches visit different ones. The RL arm exists partly to address this.
- **Size transfer:** inputs are scaled to look alike at all three sizes, but nothing guarantees a learned ranking carries over, least of all for the CNN and RNN.
- **Vertex order:** the CNN and RNN depend on vertex labels and edge order, which mean nothing in a graph. Random relabelling during training reduces, but does not remove, this.
- **Reach of message passing:** the GNN has 4 layers. At average degree 4 they can reach up to 1 + 4 + 16 + 64 + 256 = 341 vertices, the whole graph at both test sizes, and more at degree 8. At average degree 2 (the m = 2n starts) they reach at most 1 + 2 + 4 + 8 + 16 = 31 vertices: about half of a 64-vertex graph and a quarter of a 128-vertex one.
- **Few training chains:** with 3 training seeds there are 18 chains; rows within a chain are closely related.
- **Few test pairs:** 12 pairs and a correction for 4 arms mean only consistent differences will pass. Each arm is one trained model, so a small gap between arms may come from training luck rather than from the reader or the training method.
- **Scope:** no negative cycles in this pass. Each run explores only the weights of its start graph's edges: which vertex pairs are joined and which edges are negative never change.

## Sources

- Y. Dinitz, R. Itzhak, *Hybrid Bellman–Ford–Dijkstra algorithm*, Journal of Discrete Algorithms 42 (2017): [doi:10.1016/j.jda.2017.01.001](https://doi.org/10.1016/j.jda.2017.01.001)
- F. Scarselli et al., *The Graph Neural Network Model*, IEEE Transactions on Neural Networks 20 (2009): [doi:10.1109/TNN.2008.2005605](https://doi.org/10.1109/TNN.2008.2005605)
- J. Gilmer et al., *Neural Message Passing for Quantum Chemistry*: [arXiv:1704.01212](https://arxiv.org/abs/1704.01212)
- K. Xu et al., *How Powerful are Graph Neural Networks?*: [arXiv:1810.00826](https://arxiv.org/abs/1810.00826)
- T. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*: [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- M. Niepert et al., *Learning Convolutional Neural Networks for Graphs*: [arXiv:1605.05273](https://arxiv.org/abs/1605.05273)
- J. You et al., *GraphRNN*: [arXiv:1802.08773](https://arxiv.org/abs/1802.08773)
- K. Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder* (the GRU): [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
- O. Vinyals et al., *Pointer Networks*: [arXiv:1506.03134](https://arxiv.org/abs/1506.03134)
- I. Bello et al., *Neural Combinatorial Optimization with Reinforcement Learning*: [arXiv:1611.09940](https://arxiv.org/abs/1611.09940)
- E. Khalil et al., *Learning Combinatorial Optimization Algorithms over Graphs*: [arXiv:1704.01665](https://arxiv.org/abs/1704.01665)
- R. Sutton, A. Barto, *Reinforcement Learning: An Introduction*, 2nd ed.: [online book](http://incompleteideas.net/book/the-book-2nd.html)
- S. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics 6 (1979): [JSTOR](https://www.jstor.org/stable/4615733)

These links are from memory and were not opened while writing this document.
