# References

An annotated list of the sources this project relies on, with notes on
how each one is used. **Status** says how closely the source has been
checked: *read* means the relevant sections were read directly; *partly
read* means only the parts cited; *to read* means found but not yet
studied.

---

## Core sources

### Dinitz and Itzhak (2017): the BFD algorithm

Y. Dinitz, R. Itzhak. *Hybrid Bellman–Ford–Dijkstra algorithm.*
Journal of Discrete Algorithms 42 (2017), 35–44.
[doi:10.1016/j.jda.2017.01.001](https://doi.org/10.1016/j.jda.2017.01.001)

**Status:** read (Sections 2, 3, 4, 6, and Fig. 2).

**How we use it:** the definition of the algorithm under study, and
the source of every claim about its behaviour.

- **Section 2:** BFD itself: repeated Dijkstra rounds without
  resetting distances, the stopping rule, the n − 1 round cap.
  Implemented in `bfd.py`.
- **Fact 3.1(3):** on any negative cycle, some edge can always lower a
  distance. This is why a reachable negative cycle forces the maximum
  number of rounds, and why rounds cannot be the difficulty score once
  negative-cycle graphs are included.
- **Section 3:** the definitions of neg(P), neg(v), and neg(G), which
  exclude the first and last edges of a path. The project's measure of
  "negative edges BFD has to pay for." Step 7 computes it.
- **Theorem 3.4:** BFD finishes in at most neg(G) + 2 rounds. Used in
  the README to explain why the bound is an upper bound (worked
  example: neg(G) = 1, bound 3, actual 2).
- **Section 4, part 2:** skipping vertices whose distance has not
  changed. Adopted in `bfd.py`; the paper shows it changes no round's
  distances.
- **Section 6 and Fig. 2:** the tightness graph, which takes exactly
  k + 2 = |V| − 1 rounds. Weights confirmed against the figure. Used in
  `test_bfd.py` (`tightness_edges`) and as a known worst case for the
  search to compare against.

### Fineman (2023): where the project started

J. T. Fineman. *Single-Source Shortest Paths with Negative Real
Weights in Õ(mn^(8/9)) Time.*
[arXiv:2311.02520](https://arxiv.org/abs/2311.02520)

**Status:** read (earlier line-by-line study; implemented as
`fineman.py`).

**How we use it:**

- The project's origin story in the README: betweenness as a way to
  think about SSSP difficulty.
- Reason for moving the main target to BFD: Fineman's speedup is
  galactic, so hardness for `fineman.py` is a stand-in, not a
  practical target.
- Secondary check (later): score the hardest BFD graphs with
  `fineman.py` and ask whether they are also hard under the
  betweenness view.

### Cherkassky and Goldberg (1999): standard generators

B. V. Cherkassky, A. V. Goldberg. *Negative-cycle detection
algorithms.* Mathematical Programming 85 (1999), 277–311.
[doi:10.1007/s101070050058](https://doi.org/10.1007/s101070050058)
([PDF](https://www.imada.sdu.dk/u/jbj/DM817/Negativicyclefinding.pdf))

**Status:** partly read (generator description only).

**How we use it:** the standard recipe that `random_graph` follows, so
the generator can be cited rather than presented as homemade.

- **Skeleton without negative cycles:** SPRAND builds a Hamiltonian
  cycle through all vertices, then adds m − n random arcs. The cycle
  guarantees reachability from the source.
- **Planted negative cycles:** vertex-disjoint cycles where every arc
  has length 0 except one of length −1, so each cycle totals −1.
  Families vary the count and size (none, one 3-arc cycle, many 3-arc
  cycles, a few medium cycles, one Hamiltonian cycle). Model for
  planting negative cycles in the study's graphs.
- **Potential transformation:** add each vertex's potential to its
  incoming arcs and subtract it from its outgoing arcs. The same form
  as option B, w = w′ + p(u) − p(v), with the sign convention
  reversed. Potentials telescope around cycles, so cycle totals are
  preserved.

### CLRS (2022): textbook background

T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein.
*Introduction to Algorithms*, 4th ed. MIT Press, 2022.

**Status:** standard reference.

**How we use it:**

- **Section 20.1:** adjacency-list representation (`to_adj`).
- **Section 22.1:** Bellman–Ford, the reference implementation
  `bellman_ford` in `graphs.py`. Its return value (distances, or FALSE
  for a reachable negative cycle) supports treating "negative cycle
  found" as a valid SSSP answer.
- **Section 22.3:** Dijkstra's algorithm.
- **Lemma 22.10 (triangle inequality):** the step showing that any
  graph without a negative cycle can be written in option B's form.
- **Section 23.3:** Johnson's reweighting, the reverse of option B:
  with a new vertex q joined to every vertex by weight-0 edges,
  h(v) = dist(q, v) makes all reweighted edges non-negative. Shows
  that option B leaves out no graph.

---

## Supporting sources

### Bernstein, Nanongkai, and Wulff-Nilsen (2022): the η measure

A. Bernstein, D. Nanongkai, C. Wulff-Nilsen. *Negative-Weight
Single-Source Shortest Paths in Near-linear Time.*
[arXiv:2203.03456](https://arxiv.org/abs/2203.03456)

**Status:** partly read (Section 3).

**How we use it:** context only. Later work restructures BFD and uses
η, which counts every negative edge on a shortest path, including the
first and last. So η ≥ neg(G). The README notes the difference and
explains why this project follows the BFD paper's neg.

### Cherkassky, Georgiadis, Goldberg, Tarjan, and Werneck: feasibility

B. V. Cherkassky, L. Georgiadis, A. V. Goldberg, R. E. Tarjan,
R. F. Werneck. *Shortest-path feasibility algorithms: An experimental
evaluation.* ACM Journal of Experimental Algorithmics 14 (2009).
[doi:10.1145/1498698.1537602](https://doi.org/10.1145/1498698.1537602)

**Status:** abstract only.

**How we use it:**

- Framing: the problem is stated as "find a negative cycle or present
  a short proof that none exists," which supports including
  negative-cycle graphs in the study.
- Source of the BAD instances (reference [10] in Cassis et al.),
  hand-built DAGs that are pathological for specific algorithms.
  Read Appendix B of Cassis et al. or this paper for the exact
  constructions before building them.
- Reportedly measures the number of scans for some algorithms, a
  precedent for operation counts as a work measure. Check in the
  paper.

### Chatterjee et al. (2013): SSSP includes detection

K. Chatterjee et al. *Approximating the minimum cycle mean.*
[arXiv:1307.4473](https://arxiv.org/abs/1307.4473)

**Status:** one passage only.

**How we use it:** a theory-side statement that SSSP in full
generality also demands detecting a negative cycle reachable from the
source. Supports the same scoping decision as the entry above.

---

## To read

### Cherkassky, Goldberg, and Radzik (1996): earlier experiments

B. V. Cherkassky, A. V. Goldberg, T. Radzik. *Shortest Paths
Algorithms: Theory and Experimental Evaluation.* Mathematical
Programming 73 (1996).

**Why:** the earlier experimental study behind the SPRAND and SPGRID
generators; likely the original description of the families used in
the 1999 paper.

---

## Prior work on hard instances

### Cassis, Karrenbauer, Nusser, et al. (2025): algorithm engineering

A. Cassis, A. Karrenbauer, A. Nusser, et al. *Algorithm Engineering
of SSSP With Negative Edge Weights.*
[arXiv:2502.11999](https://arxiv.org/abs/2502.11999)

**Status:** instance section read (HTML v1). Fourth author and venue
not shown on that page; appears to be under review.

**What it says about generators:** several instance families, and
**none contain negative cycles**:

- **BAD:** hand-built DAGs, each pathological for one specific
  algorithm (BFCT, GOR, RD, RDB, DFS), taken from the authors'
  reference [10], Cherkassky, Georgiadis, Goldberg, Tarjan, and
  Werneck (2009). Constructions are in their Appendix B.
- **AUG:** BAD graphs with relabelled vertices plus 5 times as many
  random edges, given large positive weights so the minimum cycle
  mean stays at least 1.
- **RANDOM RESTRICTED:** random edges, then potential shifts from
  Dijkstra distances, giving weights ≥ −1 and minimum cycle mean ≥ 1.
- **USA:** the DIMACS road network, with distances plus random
  integers used as potentials.
- **SHIFT-GOR:** a hard instance for GOR found by accident, by
  reweighting with the potentials their own algorithm computed.

**Work measure:** wall-clock time only, in seconds, from C++20 code
run 5 times (mean and standard error). No operation counts are
reported.

**Negative cycles:** avoided by construction in every family; no
experiments on graphs that contain them. Their algorithm detects a
cycle by counting distance improvements per vertex and reporting one
when a count exceeds the number of vertices.

**How we use it:**

- **Prior art for hard instances.** The BAD graphs are known
  adversarial inputs for Bellman–Ford variants. Compare the search's
  hardest graphs against them before claiming anything new.
- **Potentials again.** Several families use the same potential trick
  as option B, which supports the generator design.
- **Scoping contrast.** This paper excludes negative cycles, while
  Cherkassky and Goldberg (1999) plant them. Both conventions exist;
  the README should say which this project follows and why.

---

## Model background: graph neural networks

### Xu et al. (2020): why a GNN suits shortest-path structure

K. Xu, J. Li, M. Zhang, S. S. Du, K. Kawarabayashi, S. Jegelka.
*What Can Neural Networks Reason About?* ICLR 2020.
[arXiv:1905.13211](https://arxiv.org/abs/1905.13211)

**Status:** partly read (abstract and Fig. 2).

**How we use it:** the reason for using a GNN (graph neural network)
as a reader. In a GNN, each vertex holds a short list of numbers and,
in each layer, updates it from messages sent along its edges. The paper
shows that this computation lines up with Bellman–Ford, so a GNN only
has to learn the relaxation step. BFD's work depends on shortest-path
structure, so this alignment is the case for a GNN here.

Other reasons and limits, recorded so they are not lost:

- **For:** the output does not depend on how vertices are numbered (a
  CNN needs random relabelling for this, as in `train_full.py`), and
  one set of weights runs at every n, which train-at-32,
  test-at-64-and-128 requires.
- **Limit:** a vertex sees only as many edges away as there are layers.
  BFD's rounds depend on long chains of negative edges, which can be
  longer than the layer count; the global features in `features.py`
  (dist, neg, depth) partly cover this.
- **Limit:** the paper is about learning to compute shortest paths,
  not about predicting how hard a graph is for BFD or how far a search
  can push it.
- **Limit:** the GNN lost the First Experiment's final-score test
  (1 of 12 pairs). The handover blames the training target, not the
  architecture, but that is a diagnosis, not a proven cause.

### Learning resources

**Status:** to read.

- Distill, *A Gentle Introduction to Graph Neural Networks* (2021), a
  peer-reviewed explainer: https://distill.pub/2021/gnn-intro/
- W. L. Hamilton, *Graph Representation Learning* (2020), free book,
  chapters 5 and 6: https://www.cs.mcgill.ca/~wlh/grl_book/
- PyTorch Geometric documentation, "Creating Message Passing Networks":
  https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html

---

## Python references

- PEP 8, style guide: https://peps.python.org/pep-0008/
- PEP 257, docstrings: https://peps.python.org/pep-0257/
- `heapq`, including outdated priority-queue entries:
  https://docs.python.org/3/library/heapq.html
- `random`, including seeded generators:
  https://docs.python.org/3/library/random.html
- `unittest`: https://docs.python.org/3/library/unittest.html
