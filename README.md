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
a practical target. I moved the main target to the Bellman–Ford/Dijkstra
hybrid (BFD), which is close to what people actually run and whose
difficulty is known to depend on a measurable quantity, η (defined
below). `fineman.py` is kept to test whether graphs that are hard for
BFD are also hard under the betweenness view.

## Background

### The problem

Given a directed graph with weighted edges and a source vertex `s`,
SSSP asks for the shortest distance from `s` to every other vertex.
With only non-negative weights, Dijkstra's algorithm solves this
quickly. Negative weights break Dijkstra's key assumption: once a
vertex is settled, a later negative edge can still lower its distance.

### BFD: Dijkstra that allows corrections

BFD runs Dijkstra but lets a vertex re-enter the priority queue
whenever a negative edge lowers its distance. It is easiest to think
of BFD as running in phases. After phase `i`, every vertex whose
shortest path uses at most `i` negative edges has its correct
distance.

### η: how many negative edges a shortest path needs

For a vertex `v`, **η(v)** is the number of negative edges on a
shortest path from `s` to `v`. If there are several shortest paths,
take the one with the fewest negative edges. For the whole graph,
**η = max over v of η(v)**.

Worked example:

```
        2        -1        3        -2
   s ------> a ------> b ------> c ------> d
   |                                       ^
   +-------------------10------------------+
```

| vertex | distance | shortest path | negative edges on it | η(v) |
|---|---|---|---|---|
| a | 2 | s→a | none | 0 |
| b | 1 | s→a→b | a→b | 1 |
| c | 4 | s→a→b→c | a→b | 1 |
| d | 2 | s→a→b→c→d | a→b, c→d | 2 |

Here η = 2, so BFD needs about three phases.

**Formal statement (paraphrased).** BFD's running time is bounded by
roughly the sum over vertices `v` of `deg(v) · (η(v) + 1)`, times a
`log n` factor for the priority queue. See Section 3 of Bernstein,
Nanongkai, and Wulff-Nilsen
([arXiv:2203.03456](https://arxiv.org/abs/2203.03456)) for the exact
statement.

**Caveat.** This is an upper bound. Actual work on a given graph also
depends on processing order and on which vertices really get
re-inserted. A graph with large η is not always expensive in practice.
This gap is what makes it worth asking what a learned critic picks up.

## Central question

**Does critic-guided search find harder graphs faster than unguided
search?**

If the critic does not beat the baselines, that is reported as a
finding, not hidden.

## Method

### Graphs

- Number of vertices `n` is fixed per experiment; number of edges `m`
  and number of negative edges `k` vary.
- `TODO`: decide whether negative cycles are allowed under BFD, and
  state how they are handled.

### Difficulty score

Difficulty is the actual work BFD performs on a graph.

- `TODO`: state exactly what is counted (edge relaxations, queue
  pops, re-insertions) and why.

### Three searches

1. **Random:** random edge changes.
2. **Hand-written rule:** `TODO` describe the rule (for example,
   add negative edges that lengthen chains of negative edges on
   shortest paths).
3. **Critic-guided:** edge changes proposed by the learned critic.

### The edge critic

A small neural network (PyTorch) trained on single-edge experiments:
add one edge to a graph, score the graph before and after on the same
random seeds, and learn to predict the change in work from the edge's
features (for example, whether it lies on a cycle, a negative cycle,
or a shortest path).

- `TODO`: list the final edge features and the model shape.

### Evaluation

- The critic is tested on graphs it never trained on.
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
- Whether the critic rediscovers η, or finds structure beyond it.

## Secondary check: Fineman and betweenness

`TODO` after the runs.

- Score the hardest BFD graphs with `fineman.py`.
- Are BFD-hard graphs also hard under the betweenness view?

## Limitations

`TODO`, including at least:

- Work is measured on a Python implementation, so it reflects this
  code's operation counts, not wall-clock speed of optimized code.
- Results hold for the graph sizes tested; larger graphs may behave
  differently.

## Repository layout

`TODO`

## Running it

Requirements: Python 3.14, PyTorch.

`TODO`: setup and commands to reproduce the figure and table.

## References

- J. T. Fineman. *Single-Source Shortest Paths with Negative Real
  Weights in Õ(mn^(8/9)) Time.*
  [arXiv:2311.02520](https://arxiv.org/abs/2311.02520)
- A. Bernstein, D. Nanongkai, C. Wulff-Nilsen. *Negative-Weight
  Single-Source Shortest Paths in Near-linear Time.*
  [arXiv:2203.03456](https://arxiv.org/abs/2203.03456)
- T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein.
  *Introduction to Algorithms*, 4th ed., MIT Press, 2022
  (Bellman–Ford and Dijkstra).
