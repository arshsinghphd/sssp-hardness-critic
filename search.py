"""Mutation moves for the MAP-Elites search.

A mutation changes one edge of a copy of a directed, weighted graph.
The mutation function performs the change only. The caller decides
validity. A child is valid when:

Rule 1: every vertex is reachable from vertex 0.
Rule 2: in the no-negative-cycle half of the grid, the child contains
        no directed cycle of negative total weight. The other half
        permits negative cycles, so Rule 2 does not apply there.

The caller runs BFD on the child. A child that violates a rule is
discarded, and the search draws another mutation.

Each move changes reachability and cycle totals in a restricted way:

    Move                        Rule 1      Rule 2
    --------------------------  ----------  ----------
    Remove an edge              may fail    cannot fail
    Add an edge                 cannot fail may fail
    Lower a weight              cannot fail may fail
    Raise a weight              cannot fail cannot fail
    Flip positive to negative   cannot fail may fail
    Flip negative to positive   cannot fail cannot fail

"May fail" marks the checks that the caller must run.

Justification:

1. Reachability depends only on the edge set, not on weights. Removing
   an edge can destroy the only path to some vertex, so it is the only
   move that can break Rule 1. Adding an edge never removes a path.
2. A cycle's total is the sum of its edge weights. Removing an edge
   deletes every cycle through it and creates none, so it cannot create
   a negative cycle. Raising a weight increases the total of every
   cycle through that edge and leaves the others unchanged, so it
   cannot create one. Adding an edge or lowering a weight can decrease
   some cycle total below zero, so it may create a negative cycle.
3. A flip changes one weight, lower or raise, so the two cases above
   apply.
"""

import bisect
import csv
import math
import random
import sys
import time

from bfd import bfd
from graphs import random_graph, to_adj
from metrics import ram_cost
from storage import load_elites, run_folder, save_elites, write_summary

# Lower edges of the m/n bins, in increasing order. The last bin is open
# above. Built from powers of 2 and 1.5 times powers of 2.
M_EDGES = [1, 3/2, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128,
           192, 256, 384]
M_BINS = len(M_EDGES)

# Lower edges of the k/n bins, in increasing order. The last bin is open
# above. Built from powers of 2 and 1.5 times powers of 2.
K_EDGES = [1/512, 3/1024, 1/256, 3/512, 1/128, 3/256, 1/64, 3/128,
           1/32, 3/64, 1/16, 3/32, 1/8, 3/16, 1/4, 3/8, 1/2, 3/4,
           1, 3/2, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]

SIZES = [32, 48, 64, 96, 128, 192, 256, 384, 512]

# Range for the weights a mutation writes. It matches the -1000 to 1000
# range that random_graph uses for n up to 1001.
W_LOW = -1000
W_HIGH = 1000


def m_bin(n, m):
    """Return the index of the m/n bin holding m, from M_EDGES."""
    return bisect.bisect_right(M_EDGES, m / n) - 1


def m_range(n, i):
    """Return (low, high) whole-number m values in m bin i.

    The range is capped by n(n - 1), the most edges a simple graph can have.
    If the range is empty, low is greater than high.
    """
    low = math.ceil(M_EDGES[i] * n)
    if i + 1 < len(M_EDGES):
        high = math.ceil(M_EDGES[i + 1] * n) - 1  # stop before the next edge
    else:
        high = n * (n - 1)  # the top bin is open above
    high = min(high, n * (n - 1))
    return low, high


def k_bin(n, k):
    """Return None for k = 0; otherwise the index of the k/n bin holding k.

    Bins are given by K_EDGES. The last bin is open above.
    """
    if k == 0:
        return None  # the zero bin: distinct from every k bin
    return bisect.bisect_right(K_EDGES, k / n) - 1


def k_range(n, m, j):
    """Return (low, high) whole-number k values that fall in k bin j.

    The range is capped by m - 1, because a graph with a cycle through
    all vertices needs at least one non-negative edge, and by the largest
    possible k, n(n - 1) / 2. If the range is empty, low is greater than
    high.
    """
    low = math.ceil(K_EDGES[j] * n)
    if j + 1 < len(K_EDGES):
        high = math.ceil(K_EDGES[j + 1] * n) - 1  # stop before the next edge
    else:
        high = n * (n - 1) // 2  # the top bin is open above
    high = min(high, m - 1, n * (n - 1) // 2)
    return low, high


def grid_fill(n, seed):
    """Fill the grid with one starting graph per cell.

    For each cell, choose m at random from its m/n bin, then choose k at
    random from the whole numbers in its k/n bin, given that m. The zero-k
    cells use k = 0. The choices use a random generator seeded with seed,
    so the same seed gives the same grid. A cell that cannot be filled is
    stored as None, so it stays empty.

    Args:
        n: The number of vertices. Every cell in this grid uses it.
        seed: The seed for the random generator, so the same seed gives
            the same grid.

    Returns:
        A dict. Each key is a cell label (m bin, k bin), with k bin None
        for the zero-k cells. Each value is the graph for that cell, or
        None if the cell is empty.
    """
    rng = random.Random(seed)
    grid = {}
    for m_index in range(M_BINS):
        low_m, high_m = m_range(n, m_index)
        for j in [None, *range(len(K_EDGES))]:
            cell = (m_index, j)
            if low_m > high_m:
                grid[cell] = None  # no graph has this many edges
                continue
            m = rng.randint(low_m, high_m)
            if j is None:
                k = 0
            else:
                low_k, high_k = k_range(n, m, j)
                if low_k > high_k:
                    grid[cell] = None  # no whole k fits this bin for this m
                    continue
                k = rng.randint(low_k, high_k)
            try:
                grid[cell] = random_graph(n, m, k, seed=seed)
            except ValueError:
                grid[cell] = None  # safety net for any other impossible request
    return grid


def measure_graph(n, edges):
    """Run BFD on a graph and return (score, has_negative_cycle, work).

    The score is the RAM-model cost of the run. The work is the dict of
    seven raw counts from bfd, so other measures can be computed later.
    """
    _, work, has_negative_cycle = bfd(n, to_adj(n, edges), 0)
    return ram_cost(n, work), has_negative_cycle, work


def score_graph(n, edges):
    """Run BFD on a graph and return (score, has_negative_cycle).

    The score is the RAM-model cost of the run. The caller decides what
    to do with a graph that has a negative cycle.
    """
    score, has_negative_cycle, _ = measure_graph(n, edges)
    return score, has_negative_cycle


def build_elites(n, seed):
    """Return the starting grid as elite dicts, scored by BFD.

    Empty cells stay None. A graph with a negative cycle is an error,
    because grid_fill makes none.
    """
    grid = grid_fill(n, seed)
    elites = {}
    for cell, edges in grid.items():
        if edges is None:
            elites[cell] = None
            continue
        score, has_negative_cycle = score_graph(n, edges)
        if has_negative_cycle:
            raise RuntimeError(f"unexpected negative cycle in {cell}")
        elites[cell] = {
            "n": n,
            "m": len(edges),
            "k": sum(1 for _, _, w in edges if w < 0),
            "score": score,
            "seed": seed,
            "edges": edges,
        }
    return elites


def mutate(n, edges, rng):
    """Return a copy of a graph with one random change.

    The change is one of four kinds, chosen at random: remove an edge,
    add an edge, change a weight, or flip a sign. The original edge list
    is not changed. The function does not check the rules in the module
    docstring. The caller runs BFD on the copy and discards a child that
    breaks a rule.

    If the chosen kind cannot apply, for example removing an edge from a
    graph with no edges, the function chooses another kind.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.
        rng: A random.Random instance. The same seed gives the same change.

    Returns:
        A new edge list with one change applied.
    """
    _, child = mutate_with_move(n, edges, rng)
    return child


def mutate_with_move(n, edges, rng):
    """Return (move name, child): the kind of change and the changed copy.

    This is mutate with the name of the kind of change also returned, so
    the search can log which kind produced each child.
    """
    moves = [
        ("remove", _remove_edge),
        ("add", _add_edge),
        ("change", _change_weight),
        ("flip", _flip_sign),
    ]
    rng.shuffle(moves)  # a random order; the first move that applies wins
    for name, move in moves:
        child = move(n, edges, rng)
        if child is not None:
            return name, child
    raise RuntimeError("no mutation applies to this graph")


def _remove_edge(n, edges, rng):
    """Return a copy without one random edge, or None if there are none."""
    if not edges:
        return None
    i = rng.randrange(len(edges))
    return [*edges[:i], *edges[i + 1:]]


def _add_edge(n, edges, rng):
    """Return a copy with one edge on a random missing pair.

    Returns None if every ordered pair of distinct vertices already has
    an edge.
    """
    if len(edges) >= n * (n - 1):
        return None
    taken = {(u, v) for u, v, _ in edges}
    while True:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v and (u, v) not in taken:
            break
    w = rng.randint(W_LOW, W_HIGH)
    return [*edges, (u, v, w)]


def _change_weight(n, edges, rng):
    """Return a copy with one random edge given a different weight.

    Returns None if there are no edges.
    """
    if not edges:
        return None
    i = rng.randrange(len(edges))
    u, v, old = edges[i]
    new = old
    while new == old:
        new = rng.randint(W_LOW, W_HIGH)
    return [*edges[:i], (u, v, new), *edges[i + 1:]]


def _flip_sign(n, edges, rng):
    """Return a copy with one random non-zero weight negated.

    Returns None if every weight is zero, because zero has no sign to flip.
    """
    candidates = [i for i, (_, _, w) in enumerate(edges) if w != 0]
    if not candidates:
        return None
    i = rng.choice(candidates)
    u, v, w = edges[i]
    return [*edges[:i], (u, v, -w), *edges[i + 1:]]


CHECKPOINT_EVERY = 10_000
LOG_EVERY = 1_000
PROGRESS_COLUMNS = [
    "valid", "attempts", "too_short", "unreachable", "negative_cycle",
    "replacements", "filled_cells", "best_score",
    "remove", "add", "change", "flip", "seconds",
]
WORK_KEYS = [
    "rounds", "scans", "relaxations", "updates",
    "heapified", "pops", "pushes",
]
REPLACEMENT_COLUMNS = [
    "valid", "attempts", "move", "parent_m_index", "parent_k_index",
    "m_index", "k_index", "old_score", "new_score", "m", "k",
    *WORK_KEYS,
]
USAGE = (
    "usage:\n"
    "  python search.py start SEED\n"
    "  python search.py random N SEED BUDGET"
)


def all_cells():
    """Return every cell label in the grid, filled or empty."""
    return [(m_index, j)
            for m_index in range(M_BINS)
            for j in [None, *range(len(K_EDGES))]]


def reachable_from_source(n, edges):
    """Return True if every vertex can be reached from vertex 0."""
    adj = to_adj(n, edges)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v, _ in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == n


def cell_of(n, edges):
    """Return the (m bin, k bin) cell label for a graph."""
    m = len(edges)
    k = sum(1 for _, _, w in edges if w < 0)
    return m_bin(n, m), k_bin(n, k)


def make_elite(n, edges, score, seed):
    """Return the elite record for a graph and its score."""
    return {
        "n": n,
        "m": len(edges),
        "k": sum(1 for _, _, w in edges if w < 0),
        "score": score,
        "seed": seed,
        "edges": edges,
    }


def checkpoint(elites, folder):
    """Save the grid and its summary, replacing the last checkpoint."""
    full = {cell: elites.get(cell) for cell in all_cells()}
    save_elites(f"{folder}/grid.json", full)
    write_summary(f"{folder}/grid_summary.csv", full)


def progress_row(counts, moves_used, elites, began):
    """Return one row of progress.csv: the counts so far and the best score."""
    best = max(elite["score"] for elite in elites.values())
    return [
        counts["valid"], counts["attempts"], counts["short"],
        counts["unreachable"], counts["negative"], counts["replacements"],
        len(elites), best,
        moves_used["remove"], moves_used["add"],
        moves_used["change"], moves_used["flip"],
        round(time.perf_counter() - began, 3),
    ]


def search_random(n, seed, budget, start, folder):
    """Mutate random elites until budget valid children have been scored.

    A child is valid when it has at least n edges, every vertex is
    reachable from vertex 0, and it has no negative cycle. Invalid
    children are discarded and do not count toward the budget. A valid
    child replaces the elite in its cell when its score is higher.

    The folder receives three files: grid.json and grid_summary.csv (the
    elites, replaced at each checkpoint), progress.csv (one row every
    LOG_EVERY valid children, with rejection counts, moves used and the
    best score), and replacements.csv (one row each time a cell gets a
    new elite).

    Args:
        n: The number of vertices.
        seed: The seed for the random generator used by the search.
        budget: The number of valid children to score.
        start: The starting elites, as a dict from cell to elite record.
            Empty cells are absent.
        folder: The run folder for the checkpoints and logs.

    Returns:
        The final elites, as a dict from cell to elite record.
    """
    if not start:
        raise ValueError("the starting grid has no elites")
    rng = random.Random(seed)
    elites = dict(start)
    filled = list(elites)
    counts = {
        "valid": 0, "attempts": 0, "short": 0,
        "unreachable": 0, "negative": 0, "replacements": 0,
    }
    moves_used = {"remove": 0, "add": 0, "change": 0, "flip": 0}
    began = time.perf_counter()
    with open(f"{folder}/progress.csv", "w", newline="") as progress_file:
        with open(f"{folder}/replacements.csv", "w",
                  newline="") as replacements_file:
            progress = csv.writer(progress_file)
            replacements = csv.writer(replacements_file)
            progress.writerow(PROGRESS_COLUMNS)
            replacements.writerow(REPLACEMENT_COLUMNS)
            while counts["valid"] < budget:
                counts["attempts"] += 1
                parent_cell = rng.choice(filled)
                move, child = mutate_with_move(
                    n, elites[parent_cell]["edges"], rng
                )
                if len(child) < n:
                    counts["short"] += 1  # below the grid's first row
                    continue
                if not reachable_from_source(n, child):
                    counts["unreachable"] += 1
                    continue
                score, has_negative_cycle, work = measure_graph(n, child)
                if has_negative_cycle:
                    counts["negative"] += 1
                    continue
                counts["valid"] += 1
                moves_used[move] += 1
                cell = cell_of(n, child)
                current = elites.get(cell)
                if current is None:
                    filled.append(cell)
                if current is None or score > current["score"]:
                    elites[cell] = make_elite(n, child, score, seed)
                    counts["replacements"] += 1
                    replacements.writerow([
                        counts["valid"], counts["attempts"], move,
                        parent_cell[0], parent_cell[1],
                        cell[0], cell[1],
                        "" if current is None else current["score"],
                        score, len(child), elites[cell]["k"],
                        *[work[key] for key in WORK_KEYS],
                    ])
                if counts["valid"] % LOG_EVERY == 0:
                    progress.writerow(
                        progress_row(counts, moves_used, elites, began)
                    )
                if counts["valid"] % CHECKPOINT_EVERY == 0:
                    checkpoint(elites, folder)
            if counts["valid"] % LOG_EVERY != 0:
                progress.writerow(
                    progress_row(counts, moves_used, elites, began)
                )
    checkpoint(elites, folder)
    return elites


def run_random(n, seed, budget):
    """Run the random-mutation search from the saved starting grid."""
    start = load_elites(f"runs/start_n{n}_seed{seed}/grid.json")
    folder = run_folder("runs", "random", n, seed)
    search_random(n, seed, budget, start, folder)
    print(f"Saved {folder}")


def build_start_grids(seed):
    """Build and save the starting grid for every size."""
    for n in SIZES:
        elites = build_elites(n, seed)
        folder = run_folder("runs", "start", n, seed)
        save_elites(f"{folder}/grid.json", elites)
        write_summary(f"{folder}/grid_summary.csv", elites)
        print(f"Saved {folder}")


def main(argv):
    """Run the command line: build the starting grids, or run a search."""
    if len(argv) == 2 and argv[0] == "start":
        build_start_grids(int(argv[1]))
    elif len(argv) == 4 and argv[0] == "random":
        run_random(int(argv[1]), int(argv[2]), int(argv[3]))
    else:
        raise SystemExit(USAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
