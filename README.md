# Roadmap: From an Empty Repo to the Edge Critic

> **Local only.** `ROADMAP.md` is listed in `.gitignore`, so it is not
> committed and will not be in the repository.

This roadmap covers everything before the neural-network critic. Each
step produces something concrete, and most have a decision to make
before writing code. Steps are ordered so that every one builds on
code that has already been checked.

**Status:** Steps 1, 2, 4, 5, 6, and 8 done; Step 3 done except
planted negative cycles, which are deferred until the search runs on
graphs without negative cycles. Step 7 still to do. In code: the cell
lookup, grid fill, and storage (`search.py`, `storage.py`, tests in
`test_search.py` and `test_grid_sizes.py`), and the mutation moves in
`search.py` (Step 9, tested in `test_search.py`), and the random-mutation
search loop with checkpoints (Step 10, tested in `test_search.py`).
Next: the first pilot run.

---

## Part A: Foundations

### Step 1. Project setup

- [x] Done

- [x] Create a virtual environment inside the repo.
- [x] Add it to `.gitignore`.
- [x] Flat layout: modules sit next to `README.md`.

### Step 2. Graph representation

- [x] Done

- [x] A graph is `(n, edges)`: vertices are the integers 0 to n − 1,
      and `edges` is a list of `(u, v, w)` triples, so each weight
      travels with its edge.
- [x] BFD reads an adjacency list built from the triples: `adj[u]`
      holds `(v, w)` pairs.

### Step 3. Random graph generator

- [ ] Done

**Scope decision:** solving SSSP includes reporting "negative cycle
found" (CLRS Section 22.1 returns FALSE in that case), so graphs with
negative cycles are part of the study, not discarded.

**Design:** follow Cherkassky and Goldberg (1999): build a skeleton
with no negative cycles, then plant negative cycles deliberately.

#### Part 1. Skeleton without negative cycles — done

`random_graph(n, m, k, *, seed=None)` in `graphs.py`, with tests in
`test_graphs.py`.

- [x] Distinct integer potentials p(v); every edge has
      w ≥ p(u) − p(v), so potentials telescope around cycles and no
      cycle is negative. Only uphill edges (p(v) > p(u)) can be
      negative, so negative edges form a DAG.
      **Open:** distinct potentials may exclude some graphs without
      negative cycles; not yet shown otherwise.
- [x] Weights: integers, so comparisons are exact. Constants
      W_MIN = −1000 and W_MAX = 1000 instead of arguments. The gap
      g = p(v) − p(u) for an edge (u, v) is at most max(n, 1001) − 1,
      because the potentials are distinct values drawn from 0 to
      max(n, 1001) − 1. Each edge's weight range is:
      - negative (uphill, g > 0): [max(W_MIN, −g), −1]. Since
        max(W_MIN, −g) is never below −1000, this stays within
        [−1000, −1] for any n.
      - uphill, not negative (g > 0): [0, W_MAX]
      - downhill (g ≤ 0): [−g, max(W_MAX, −g)]. Here −g = p(u) − p(v)
        is the drop in potential, so the edge pays back its drop. The
        upper end is max(1000, max(n, 1001) − 1): 1000 for n ≤ 1001,
        and n − 1 above that, so 1023 at n = 1024.
      So the range in [−1000, 1000] holds for every n up to 1001, and
      above that only downhill weights can exceed 1000.
- [x] Reachability: a random cycle through all vertices, so m ≥ n
      (for n ≥ 2). Every vertex is reachable from 0.
- [x] Negatives: uphill backbone edges first (no new edges), the rest
      from uphill pairs outside; at most m − n can be new. If no
      valid set exists, new potentials and a new backbone are tried,
      up to 100 times.
- [x] Simple graphs: no self-loops or parallel edges.
- [x] Argument checks (`ValueError`): n ≤ m ≤ n(n − 1) for n ≥ 2
      (m = 0 when n = 1), and
      0 ≤ k ≤ min(m, n(n − 1)/2).
- [x] Reproducible from `(n, m, k, seed)`; output sorted by (u, v).

**Known limits** (also in the README): negatives favour backbone
edges; downhill edges are heavy; sparse requests with k close to m
can fail after 100 attempts.

#### Part 2. Planted negative cycles — next

In Cherkassky and Goldberg's families, each planted cycle has edges
of weight 0 except one of weight −1, so it totals −1; the families
vary the number and length of the cycles.

**Decisions:**

- [ ] How many cycles, and how long.
- [ ] Does each −1 edge count toward k? The n(n − 1)/2 limit applies
      only to graphs without a negative cycle, so the k check changes
      for these graphs.
- [ ] How the cycles fit within exactly m edges.
- [ ] Cycle total: −1, or more negative? Does it change BFD's work?

---

## Part B: The Algorithm and Its Counter

### Step 4. Plain Bellman–Ford as a reference

- [x] Done

- [x] `bellman_ford` in `graphs.py` (CLRS Section 22.1).

### Step 5. BFD

- [x] Done

- [x] `bfd.py` follows Dinitz and Itzhak (2017), Section 2.
- [x] Skips unchanged vertices (Section 4, part 2).
- [x] Ties go to the smaller vertex index.
- [x] Round cap of max(n − 1, 2).
- [x] Returns `(dist, work, has_negative_cycle)`. On a negative
      cycle, `dist` is `None` but the work is still returned, so
      these graphs can be scored.
- [x] Tests in `test_bfd.py`: README example, unreachable vertices,
      negative cycles (reachable and not), tiny graphs, 1,000 random
      graphs against Bellman–Ford, negative cycles forcing every
      round, and the Section 6 tightness graph (k + 2 rounds).

### Step 6. The work counter

- [x] Done

- [x] Seven counts: rounds, scans, relaxations, updates, heapified,
      pops (including outdated entries), pushes.
- [x] `bfd` reports raw counts only; metrics are computed in
      `metrics.py`, so results can be reported under different
      metrics to compare with different papers.
- [x] Search score: the pessimistic RAM-model cost (CLRS Section 2.2),
      `ram_cost` in `metrics.py`:
      relaxations + (pops + pushes) × max(1, ⌈log₂ n⌉) + heapified
      + rounds. **Not rounds alone:** a reachable negative cycle
      always forces the maximum number of rounds (Dinitz and Itzhak,
      Fact 3.1(3)), so every such graph would tie for hardest.
- [x] Record the choice in the README.

**Note:** BFD is deterministic. Unlike `fineman.py`, which was
randomized, one run gives a graph's exact score. No repeated seeds
are needed for scoring, which makes every later step cheaper.

### Step 7. Computing neg(v)

- [ ] Done

A function that returns neg(v) for every vertex, using the paper's
definition (Section 3): the fewest negative edges in the middle of
any shortest path, not counting the first and last edges. This is
what the critic will be compared against later.

*Hint:* track two numbers per vertex during a shortest-path
computation instead of one. Think carefully about how the excluded
first and last edges change what you track.

*Check:* on the Section 6 graph, neg(G) should be k.

### Step 8. Time it

- [x] Done

Sizes are 32, 48, 64, 96, 128, 192, 256, 384, 512 (powers of 2 and 1.5
steps), with m = 4n and k = n/4; 100
graphs per size on the Mac. A repeat run on the same Mac gave matching numbers.

| n | generate (per graph) | score (per graph) | scored per second |
|---|---|---|---|
| 32 | 0.16 ms | 0.03 ms | about 33,000 |
| 48 | 0.32 ms | 0.05 ms | about 20,000 |
| 64 | 0.55 ms | 0.07 ms | about 14,000 |
| 96 | 1.2 ms | 0.11 ms | about 9,000 |
| 128 | 2.0 ms | 0.17 ms | about 5,900 |
| 192 | 4.6 ms | 0.26 ms | about 3,800 |
| 256 | 8.3 ms | 0.36 ms | about 2,800 |
| 384 | 20 ms | 0.59 ms | about 1,700 |
| 512 | 41 ms | 0.83 ms | about 1,200 |
| 1024 | 255 ms | 2.5 ms | about 400 (measured earlier, not used) |

- Scoring roughly doubles per doubling of n. These numbers use
  m = 4n only. Scoring time also grows with m: in a test run at
  n = 512 (not on the Mac), m = 16n took about three times as long
  as m = 2n.
- Generation grows about 4 to 5 times per doubling, because
  `random_graph` lists all n(n − 1) pairs. It runs only to fill the
  starting grid, so this is acceptable.
- No C port is needed at these sizes; the time budget, not BFD,
  limits n.
- From 512 to 1024, generation grew about 7 times and scoring about
  3 times. Weights at n = 1024 follow the Step 3 formula, so downhill
  weights reach 1023; the documentation now states this.
---

## Part C: Search Without a Critic (MAP-Elites)

The search is MAP-Elites (Mouret and Clune, 2015). Each cell of the
grid keeps its hardest graph, its **elite**. All three searches share
this loop and differ only in how they choose a mutation, so any
difference in results comes from the mutation choice.

### The core loop, in plain words

**Start.** Build a grid of cells, one per combination of m/n and k/n.
Fill each cell with a random graph from `random_graph`. The graph in a
cell is that cell's **elite**, the hardest graph found so far there.

**One mutation attempt.**
1. Pick a random elite.
2. Copy it, so the original stays unchanged.
3. Change the copy once: add an arrow, remove one, change a weight, or
   flip a sign. Choose the kind at random.
4. Run BFD on the copy. It returns the work count and reports a
   negative cycle or an unreachable dot.
5. If either problem appears, discard the copy and try again from
   step 1. Nothing is recorded.
6. If the copy is valid, it is a **child**. Its work count is its
   score. Find its cell from its m and k. If its score beats that
   cell's elite, the child replaces the elite.

**The whole loop.** Repeat the attempt until the run has a fixed number
of valid children. Then save the elites.

**Example of a discard.** Take the loop A → B → C → A with weights 2,
−1, and 4, which sum to 5. Lower A → B to −4. The loop now sums to −1,
a negative cycle, so the child is discarded.

The mutation code does step 3 only. Steps 4 to 6 belong to the loop.

### Step 9. Mutations

- [x] Done

Define the moves on a copy of a graph: add an edge, remove one, change
a weight, flip a sign. n stays fixed. Some moves keep m and k and
refine a graph within its cell; others change them and spread
structure into neighbouring cells. Both kinds are needed.

**Produces:** a function that takes a graph and a seed and returns a
mutated copy.

**Decided:** the first pass discards broken children, as the core loop
describes. The mutation step does not check the rules itself; the BFD
run catches them. Check the broken rate in the pilot. The later
negative-cycle pass will keep children with negative cycles in a "has
a negative cycle: yes" cell.

**Written (`mutate` in `search.py`):** four kinds, in a random order
(remove an edge; add an edge on a missing pair; change a weight to a
different value, which covers both lowering and raising; flip the sign
of a non-zero weight). The first kind that applies is used. Weights
written by a mutation are drawn from −1000 to 1000, the same range as
the generator. The input list is never changed.

**Still to decide:** whether a mutation's weight range should follow
the generator's downhill rule instead of the fixed range.

### Step 10. MAP-Elites loop with random mutations

- [ ] Done

This is the core loop above, with random mutations. Random mutations
are the first baseline, and they produce the "random" line in the
figure.

**Budget:** total graphs scored = sizes × searches × seeds ×
mutations per run. At n = 512 (about 1,200 per second), 15 runs
(3 searches × 5 seeds) take about 2 minutes at 10,000 mutations per
run, 21 minutes at 100,000, and 3.5 hours at 1,000,000. These
timings cover scoring only, at m = 4n; denser graphs take longer, and
mutation and copying add time.

**Budget and time (estimates, December 2026):** one search is a single
chain of mutations, so it runs on one core and cannot be split across
cores. Cores only help by running more searches side by side. Growing
the budget by a fixed factor per size step is too expensive in time:
with 240,000 at n = 32 and doubling per step, n = 512 would take about
1.6 years per seed and n = 1024 about 23 years. The money is small
(about $10,000 on-demand for the whole ladder, n = 1024 included, at
about $0.045 per vCPU-hour, with spot about a third of that), so time is
the binding limit. Worked example: at n = 32 a child takes about 0.55 ms,
so 240,000 children take about 2 minutes. At n = 512 a child takes about
0.8 s, so the doubling plan's 61 million children would take about 1.6
years on one core, however many cores the machine has. The single search
is serial, because each child starts from an elite that earlier children
may have changed. Options, not yet decided: a fixed budget per size
(for example 100,000, about 22 hours per seed at n = 512), or faster
children at large n, which matters more than the budget. Check the
n = 32 and n = 64 curves at 300,000 before choosing. The n = 1024 cost
rests on an extrapolated 6 s per child and is the least certain figure.

**Guidance from MAP-Elites (Mouret and Clune, 2015):** grid
granularity is set by available computation, and can start coarse
and be refined as time allows; runs can stop on elapsed time, a fixed
budget, or how full the archive is. Their experiments used 10 to 20
independent runs per treatment, on grids of 128 × 128 and 512 × 512.
These numbers are not yet checked against the paper; read it before
citing them, and check its evaluation budgets too. Cassis et al.
(2025) repeat each experiment 5 times.

**Decisions:**

- [x] Sizes: n = 32, 48, 64, 96, 128, 192, 256, 384, 512 (powers of 2 and 1.5 steps). The largest
      size is 512 for now; 1024 is measured but not used.
- [x] Grid, first pass (graphs with no negative cycle only, so two
      axes). Decided:
      - m/n: bins with lower edges from a fixed list, built from powers of 2
        and 1.5 times powers of 2: 1, 3/2, 2, 3, 4, 6, 8, 12, 16, 24, 32,
        48, 64, 96, 128, 192, 256, 384 (18 edges). The last bin is open above.
        The list is in m/n units, so each row means the same thing at every n.
      - k = 0: its own column, for any n.
      - k/n: bins with lower edges from a fixed list, built from powers
        of 2 and 1.5 times powers of 2: 1/512, 3/1024, 1/256, ..., 96,
        128, 192 (34 edges). The last bin is open above. The list is in
        k/n units, so each bin means the same thing at every n.
      - Starting graph per cell: m is the smallest value in its m/n bin.
        k is drawn at random from the whole numbers in its k/n bin, capped
        by m − 1 (a graph with a cycle through all vertices needs one
        non-negative edge) and by n(n − 1)/2. The random generator is
        seeded, so the same seed gives the same grid.
      - A cell is empty when no whole k fits its bin, when m > n(n − 1)
        (the whole m row), or when random_graph cannot place k negatives
        (see Step 3, known limits).
      - The grid has 18 m rows × 35 columns = 630 cells. Filled cells at
        seed 0: n = 32: 147; 48: 178; 64: 215; 96: 251; 128: 291; 192: 335;
        256: 380; 384: 432; 512: 485.
      - Open: the top m/n bin holds most integer m values at large n (at
        n = 512, 94%). The top k/n bin (edge 192) holds 25% of k values
        at n = 512 and none below n = 385. Revisit if the search spends
        most of its budget in those bins.
      - Found in the n = 32 pilot (random search, seed 0, 100,000 valid
        children): no child filled an empty cell, so the filled set stayed
        at 147 cells. Some empty cells can never be filled at n = 32: bins
        with no whole k (for example k/n from 3/64 to 1/16, which holds no
        integer at n = 32), and k/n of 16 or more (k would exceed
        n(n − 1)/2 = 496). Others are only not reached, because one
        mutation moves a child to a neighbouring cell. Read pilot results
        per size, and count only cells that can be filled.
- [ ] Seeds: 5 to 10 runs per search.
- [x] Budget per run: a fixed number of valid (scored) children, the
      same for every search, so each search scores the same number of
      graphs. Failed mutations are not counted.
- [x] Storage: one folder per run, named by search, size, and seed.
      Elites in JSON (each entry: cell, n, m, k, score, seed, edges
      as [u, v, w]); a CSV summary per run (one row per cell);
      checkpoint every 10,000 valid children (about 10 seconds of
      work at n = 512). Write each checkpoint to a temporary file,
      then rename it, so a crash cannot corrupt the last checkpoint.
- [ ] Public dataset: every saved graph records its n, m, k, seed, and
      generator version, so anyone can regenerate it. Choose a plain
      text file format and a license before release.

**Logs (for the final experiment, and written by the pilot too):**

Each random search folder (`runs/random_n{N}_seed{S}/`) holds:

- `grid.json` and `grid_summary.csv`: the elites at the last
  checkpoint (every 10,000 valid children). Overwritten each time.
- `progress.csv`: one row every 1,000 valid children, with: valid
  children so far, attempts (valid or not), children rejected for
  being too short, for an unreachable vertex, and for a negative cycle,
  cells replaced, filled cells, best score, valid children by move
  kind (remove, add, change, flip), and seconds elapsed. The rejection
  counts give the broken rate for the pilot.
- `replacements.csv`: one row each time a cell gets a new elite, with
  the valid-children count and attempts at that moment, the move kind,
  the parent's cell, the new cell, the old and new scores, and the
  graph's m and k, and its seven raw BFD counts (rounds, scans,
  relaxations, updates, heapified, pops, pushes), so any measure can be
  computed later. The final elites in `grid.json` can be rescored at
  any time from their saved edges, because BFD is deterministic.
  Replacements are far fewer than valid children, so
  this file gives each cell's score history without storing every
  child. It is the data for the score-against-mutations plot.

A search is skipped if its folder already holds a finished run with the
same budget. A run counts as finished when `progress.csv` ends with a row
whose `valid` count equals the budget. A run that stopped early has
checkpoint files but no such row, so it runs again. Skips are logged with
the file count in the folder, and the timing file marks them "skipped".

The pilot also writes `runs/pilot.log`, which records when each grid
build and search finishes (with the seconds taken) and any error with
its full traceback. A failed search does not stop the others, and the
timing file marks it with status "error".

**Command line (`search.py`):**

- `python search.py start SEED` builds and saves the starting grids
  for all nine sizes (this replaces `python search.py SEED`).
- `python pilot.py BUDGET` (in `pilot.py`, which imports `search.py`)
  builds the starting grids for seeds 0 to 4, then runs the random
  search for all nine sizes and those seeds, in parallel on 12 worker
  processes. It times each grid build and each search, and the whole
  pilot, and writes the times to `runs/pilot_timing.csv`. A seed's
  starting grids are built only if they are missing (all nine sizes
  must exist to skip); the searches always run.
- `python check_pilot.py` checks a finished pilot: every output file
  exists, the timing file has all rows, no cell's score fell, and every
  saved elite is valid and correctly scored. It is a checking script,
  not a unit test file.
- `python search.py random N SEED BUDGET` loads the starting grid for
  size N and seed SEED, runs random mutations until BUDGET valid
  children are scored, and checkpoints every 10,000 valid children.

A child is discarded before scoring if it has fewer than n edges (no
row of the grid holds it), a vertex is unreachable from 0, or it has a
negative cycle. Only valid children count toward the budget.

**Pilot result (n = 32, random search, seed 0):** 100,000 valid children
in 67 seconds on one core (about 0.67 ms per child; scoring alone is
about 0.03 ms, so mutation and checks take most of the time). The
hardest elite is in cell (9, 17): m = 870, k = 27, score 8867. The
filled set did not change (see the open point under Decided).

**Plan for the runs:**

1. Pilot: 100,000 mutations × 5 seeds × 3 searches across all nine
   sizes (about 62 minutes of scoring time, serial). Plot each cell's
   best cost against mutations; if the curves flatten early, a smaller
   budget is enough.
2. Then run the independent searches in parallel across CPU cores with
   `multiprocessing`. Measured on the Mac (average of 5 runs): 12
   workers gave a 5.14 times speed-up, and 6 workers gave 3.25. On 12
   workers, the pilot takes about 12 minutes and the full run about 4.2
   hours. Including n = 1024 (measured at 2.5 ms per graph to score)
   raises the scoring time by about 2.65 times: about 21 minutes for
   the pilot and about 6.6 hours for the full run on 12 workers.

**Later: negative-cycle cells.** After the no-negative-cycle runs,
return here and start the negative-cycle pass. It needs Step 3 Part 2
(planted cycles) first, and adds the third grid axis.

- [ ] After the no-negative-cycle runs: start the negative-cycle pass.

### Step 11. Hand-written rule baseline

- [ ] Done

The same loop, but a rule picks the mutation. Since BFD's rounds are
bounded by neg(G), an obvious rule is to add negative edges that
lengthen chains of negative edges in the middle of shortest paths,
the structure of the Section 6 graph.

**Produces:** the "rule" line in the figure, and a strong comparison.
If the critic only matches this rule, that is a finding too.

### Step 12. Logging

- [ ] Done

For every mutation, record:

- the parent's n, m, k, and cell,
- the edge changed and how,
- its features (on a cycle? on the shortest-path tree? does it
  change neg(v) for some vertex?),
- the work before and after,
- whether the child became an elite.

**Decision:**

- [ ] File format (CSV is simplest to inspect).

---

## Part D: Data for the Critic

### Step 13. Single-edge experiments

- [ ] Done

Take training elites from the random-search runs, add one edge, and
score before and after. Each row is one (features, change in work)
example. Because BFD is deterministic, each graph needs only one run.

### Step 14. Held-out split

- [ ] Done

Split by **graph**, not by row, so the critic is never tested on
edges from a graph it trained on. Fix the seed of the split and
record it. The comparison runs use seeds that produced no training
elites.

---

After Step 14 the critic has everything it needs: features, labels,
a fair split, and two baselines to beat. The critic-guided search is
then the same MAP-Elites loop with the critic choosing the mutation.

## Guides

- Virtual environments (`venv`):
  https://docs.python.org/3/library/venv.html
- `heapq` for BFD's priority queue:
  https://docs.python.org/3/library/heapq.html
- `random`, including seeding for repeatable runs:
  https://docs.python.org/3/library/random.html
- `csv` for logging: https://docs.python.org/3/library/csv.html
- Bellman–Ford and Dijkstra: CLRS (*Introduction to Algorithms*,
  4th ed.), Sections 22.1 and 22.3; Johnson's reweighting, Section
  23.3
- Generator design (skeleton, planted cycles, potentials): Cherkassky
  and Goldberg, *Negative-cycle detection algorithms* (1999):
  https://doi.org/10.1007/s101070050058
- BFD, neg(G), and the tightness graph: Dinitz and Itzhak (2017),
  Sections 2, 3, and 6:
  https://doi.org/10.1016/j.jda.2017.01.001
- MAP-Elites: Mouret and Clune, *Illuminating search spaces by
  mapping elites*: https://arxiv.org/abs/1504.04909