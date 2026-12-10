# Learning What Makes Graphs Hard for Negative-Weight Shortest Paths

> **Draft.** Sections marked `TODO` wait on decisions or results.
> Numbers, figures, and conclusions will be filled in only from
> actual runs.

## In one paragraph

Shortest-path algorithms slow down when a graph has negative edge
weights. This project asks which graphs are *hardest*, and whether a
small neural network can learn to find them. An adversarial search
edits a graph over many rounds to make it harder, guided by a learned
**edge critic** that predicts how much extra work a single edge will
cause. The central question is whether critic-guided search finds
harder graphs faster than unguided search.

## How this project started

This project began with a close, line-by-line reading of Fineman's
negative-weight single-source shortest path (SSSP) paper
([arXiv:2311.02520](https://arxiv.org/abs/2311.02520)), which I
implemented as `fineman.py`. Fineman's algorithm works by reducing
*betweenness*: roughly, how many shortest paths pass through the
vertices that touch negative edges. That suggested a different way to
think about SSSP difficulty. Instead of asking how fast an algorithm
can be in the worst case, ask what structure in a graph makes it
expensive.

That question led to an adversarial search for the hardest graphs.
The search started random, improved its graphs over many rounds, and
first scored difficulty by the work `fineman.py` performed.

Fineman's speedup over Bellman–Ford only appears for enormous graphs,
so nobody would run his algorithm in practice. Hardness for
`fineman.py` is therefore a stand-in for the betweenness question, not
a practical target. I moved the main target to the hybrid
Bellman–Ford–Dijkstra algorithm (BFD) of Dinitz and Itzhak, which is
close to what people actually run and whose number of rounds is
bounded by a measurable quantity, neg(G) (defined below). `fineman.py`
is kept to test whether graphs that are hard for BFD are also hard
under the betweenness view.

## Background

### The problem

Given a directed graph with weighted edges and a source vertex `s`,
SSSP asks for the shortest distance from `s` to every other vertex.
With only non-negative weights, Dijkstra's algorithm solves this
quickly. Negative weights break Dijkstra's key assumption: once a
vertex is taken, a later negative edge can still lower its distance.

### BFD: Dijkstra, repeated without starting over

BFD (Dinitz and Itzhak, 2017, Section 2) works in **rounds**. Each
round is one pass of Dijkstra's algorithm, but it starts from the
tentative distances left by the previous round instead of resetting
them. Each vertex is taken at most once per round. If a negative edge
lowers a vertex's distance after that vertex was taken, the
correction waits for the next round. BFD stops after the first round
that changes no distance. If the last allowed round still changes a
distance, a negative cycle is reachable from `s`.

### neg(G): the negative edges BFD has to pay for

Not every negative edge costs BFD an extra round. The paper's measure
counts only negative edges in the *middle* of shortest paths
(Section 3):

- **neg(P)** for a path P: the number of negative edges in P, not
  counting its first and last edges, if they are negative.
- **neg(v)** for a vertex v: the smallest neg(P) over all shortest
  paths from `s` to v (infinity if v is unreachable).
- **neg(G)** for the graph: the largest finite neg(v).

A shortest path can be taken to be simple, so it has at most
|V| − 1 edges, and dropping the two end edges gives
neg(G) ≤ |V| − 3.

**Theorem 3.4.** With no reachable negative cycle, BFD finishes in
**at most** neg(G) + 2 rounds.

Intuition for the ends (the proof is Lemma 3.2): every edge out of
`s` is relaxed in the very first step of round 1, and a vertex's
distance only needs the edge *into* it relaxed after its tail is
correct. The trouble is a negative edge in the middle, which can
lower a distance after that vertex was already taken.

Later work, such as Bernstein, Nanongkai, and Wulff-Nilsen
([arXiv:2203.03456](https://arxiv.org/abs/2203.03456)), uses a
related measure η that counts every negative edge on a shortest
path, including the ends. So η ≥ neg(G). This project follows the
BFD paper and uses neg.

### Worked example: the bound is an upper bound

```
        2        -1        3        -2
   s ------> a ------> b ------> c ------> d
   |                                       ^
   +-------------------10------------------+
```

| vertex | distance | shortest path | neg(v) |
|---|---|---|---|
| a | 2 | s→a | 0 |
| b | 1 | s→a→b | 0 (a→b is the last edge) |
| c | 4 | s→a→b→c | 1 (a→b is in the middle) |
| d | 2 | s→a→b→c→d | 1 (a→b counts; c→d is last) |

So neg(G) = 1, and Theorem 3.4 allows up to 3 rounds. BFD actually
takes **2**. Trace of round 1, taking vertices in order of distance:

| take | its d | effect |
|---|---|---|
| s | 0 | d(a) = 2, d(d) = 10 |
| a | 2 | d(b) = 1 |
| b | 1 | d(c) = 4 |
| c | 4 | d(d) = 2 (d not yet taken) |
| d | 2 | nothing |

The negative edge a → b lowered b's distance *before* b was taken, so
no correction had to wait. Round 1 finds every distance, and round 2
only confirms that nothing changes. The actual number of rounds
depends on the order in which Dijkstra takes the vertices, not only
on neg(G). This gap between the bound and the actual work is what
makes it worth asking what a learned critic picks up.

### A known worst case

Section 6 of the paper gives a graph that reaches the bound exactly.
It has a path s → v₀ → v₁ → … → v_k → v, where every edge
v_(i−1) → v_i has weight −2 and v_k → v has weight 1, plus edges
s → v_i of weight 2k − i. Here neg(G) = k = |V| − 3, and BFD takes
k + 2 = |V| − 1 rounds, the most possible. The paper reports about
½|V| distance updates per edge on average.

This gives the adversarial search a reference: does it rediscover
this structure, or find graphs that are just as hard in other ways?

## Central question

**Does critic-guided search find harder graphs faster than unguided
search?**

If the critic does not beat the baselines, that is reported as a
finding, not hidden.

## Method

### BFD implementation (`bfd.py`)

Follows Dinitz and Itzhak (2017), Section 2, with these choices:

- **Skip unchanged vertices** (Section 4, part 2): a taken vertex
  whose distance has not changed since its last scan is not scanned
  again. The paper shows this changes no round's distances, so the
  round count and Theorem 3.4 are unaffected.
- **Ties** between equal distances go to the smaller vertex index, so
  repeated runs give identical counts.
- **Round cap** of max(n − 1, 2). The paper's cap of n − 1 assumes
  n ≥ 3; with fewer vertices it would stop before the confirming
  round and report a false negative cycle.
- **Priority queue:** Python's `heapq`, with outdated entries skipped
  when popped.

### Difficulty score

BFD records four counts:

| count | meaning |
|---|---|
| rounds | number of Dijkstra rounds run |
| scans | number of times a vertex's outgoing edges were processed |
| relaxations | number of edges checked for whether they lower a distance |
| updates | number of relaxations that lowered a distance |

- `TODO`: choose which count is the official difficulty score, and
  why.

### Graphs

- Number of vertices `n` is fixed per experiment; number of edges `m`
  and number of negative edges `k` vary.
- `TODO`: negative-cycle policy. BFD gives no score for a graph with
  a reachable negative cycle, so the generator and the search must
  decide what to do with such graphs.
- `TODO`: weight ranges, reachability from `s`, self-loops and
  parallel edges.

### Three searches

1. **Random:** random edge changes.
2. **Hand-written rule:** `TODO` describe the rule (for example,
   add negative edges that lengthen chains of negative edges in the
   middle of shortest paths).
3. **Critic-guided:** edge changes proposed by the learned critic.

### The edge critic

A small neural network (PyTorch) trained on single-edge experiments:
add one edge to a graph, score the graph before and after, and learn
to predict the change in work from the edge's features (for example,
whether it lies on a cycle or a shortest path, and whether it changes
neg(v) for some vertex).

- `TODO`: list the final edge features and the model shape.

### Evaluation

- The critic is tested on graphs it never trained on (split by graph,
  not by edge).
- Every search runs over several random seeds; results report the
  spread as well as the average.
- `TODO`: number of seeds, graph sizes, rounds per search.

## Results

`TODO` after the runs.

- **Figure:** difficulty reached over search rounds, one line per
  method, with spread bands.
- **Table:** final difficulty per method, mean and spread.

## What the critic learned

`TODO` after the runs.

- Which edge features best predict added work.
- Whether the critic rediscovers neg(G), the Section 6 structure, or
  something beyond them.

## Secondary check: Fineman and betweenness

`TODO` after the runs.

- Score the hardest BFD graphs with `fineman.py`.
- Are BFD-hard graphs also hard under the betweenness view?

## Limitations

`TODO`, including at least:

- Work is measured as operation counts in a Python implementation,
  not wall-clock speed of optimized code.
- The counts depend on implementation choices (the skip, tie-breaking),
  which are fixed and documented above.
- Results hold for the graph sizes tested; larger graphs may behave
  differently.

## Repository layout

```
bfd.py         BFD with work counters
test_bfd.py    tests for bfd.py
README.md      this file
ROADMAP.md     build plan up to the edge critic
```

`TODO`: add `graphs.py` (graph representation and generator) and the
search modules as they are written.

## Running it

Requirements: Python 3.14. PyTorch will be needed for the critic.

Run the tests from the repository folder:

```
python -m unittest
```

The tests check `bfd` against textbook Bellman–Ford on 1,000 random
graphs, check negative-cycle detection, and check that the Section 6
graph takes exactly k + 2 rounds.

`TODO`: commands to reproduce the figure and table.

## References

- Y. Dinitz, R. Itzhak. *Hybrid Bellman–Ford–Dijkstra algorithm.*
  Journal of Discrete Algorithms 42 (2017), 35–44.
  [doi:10.1016/j.jda.2017.01.001](https://doi.org/10.1016/j.jda.2017.01.001)
- J. T. Fineman. *Single-Source Shortest Paths with Negative Real
  Weights in Õ(mn^(8/9)) Time.*
  [arXiv:2311.02520](https://arxiv.org/abs/2311.02520)
- A. Bernstein, D. Nanongkai, C. Wulff-Nilsen. *Negative-Weight
  Single-Source Shortest Paths in Near-linear Time.*
  [arXiv:2203.03456](https://arxiv.org/abs/2203.03456)
- T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein.
  *Introduction to Algorithms*, 4th ed., MIT Press, 2022
  (Bellman–Ford and Dijkstra).