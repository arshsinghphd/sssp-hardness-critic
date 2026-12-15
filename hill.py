"""Hill-climbing search that logs every improving mutation.

The search keeps one graph and mutates it once per attempt. A child is
valid when it has at least n edges, every vertex is reachable from vertex
0, and it has no negative cycle. A valid child replaces the current graph
only when its score is higher, and each such replacement is logged. The
logged rows form one chain, so the parent of each row is the row before it.
Every logged graph is valid by construction.

Usage:
    python hill.py N M K SEED BUDGET

M and K are the edges and negative edges of the starting graph. BUDGET
counts valid children scored, not attempts.

Files written to runs/hill_n<N>_m<M>_k<K>_seed<SEED>/:

- improvements.csv: one row per accepted replacement.
- final.json: the final graph, its score and the counts.
"""

import csv
import json
import os
import random
import sys
import time

from graphs import random_graph
from search import (
    ALL_MOVES,
    measure_graph,
    mutate_with_move,
    reachable_from_source,
)

# Moves that keep m fixed: weight changes and sign flips only.
FIXED_M_MOVES = ("change", "flip")

WORK_KEYS = [
    "rounds", "scans", "relaxations", "updates",
    "heapified", "pops", "pushes",
]

IMPROVEMENT_COLUMNS = [
    "valid", "attempts", "move", "removed", "added",
    "score_before", "score_after", "gain", "n", "m", "k",
    "seconds", *WORK_KEYS,
]


def start_graph(n, seed, m, k):
    """Return a valid starting graph with its score and raw BFD counts.

    Args:
        n: The number of vertices.
        seed: The seed for random_graph.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.

    Returns:
        A tuple (edges, score, work).

    Raises:
        RuntimeError: If the generated graph is not valid.
    """
    edges = [tuple(e) for e in random_graph(n, m, k, seed=seed)]
    score, has_negative_cycle, work = measure_graph(n, edges)
    if has_negative_cycle or not reachable_from_source(n, edges):
        raise RuntimeError("the starting graph is not valid")
    return edges, score, work


def changed_edges(parent, child):
    """Return the edges removed from and added to a graph by one mutation.

    Args:
        parent: The edge list before the mutation.
        child: The edge list after the mutation.

    Returns:
        A tuple (removed, added) of sorted lists of (u, v, w) triples.
    """
    before = {tuple(e) for e in parent}
    after = {tuple(e) for e in child}
    return sorted(before - after), sorted(after - before)


def negative_count(edges):
    """Return the number of negative edges in a graph.

    Args:
        edges: The edge list, as (u, v, w) triples.

    Returns:
        The count of edges with a weight below zero.
    """
    return sum(1 for _, _, w in edges if w < 0)


def hill_climb(n, m, k, seed, budget, kinds=ALL_MOVES, prefix="hill"):
    """Mutate one graph until budget valid children have been scored.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the random generator and the starting graph.
        budget: The number of valid children to score.
        kinds: The move kinds to use. ALL_MOVES lets m change; FIXED_M_MOVES
            keeps it fixed.
        prefix: The folder prefix, so that different kinds of run do not
            share a folder.

    Returns:
        The folder that holds the output files.
    """
    rng = random.Random(seed)
    folder = search_folder(n, m, k, seed, prefix)
    os.makedirs(folder, exist_ok=True)
    edges, score, _ = start_graph(n, seed, m, k)
    valid = attempts = improvements = 0
    began = time.perf_counter()
    with open(f"{folder}/improvements.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(IMPROVEMENT_COLUMNS)
        while valid < budget:
            attempts += 1
            move, child = mutate_with_move(n, edges, rng, kinds)
            if len(child) < n or not reachable_from_source(n, child):
                continue
            child_score, has_negative_cycle, work = measure_graph(n, child)
            if has_negative_cycle:
                continue
            valid += 1
            if child_score <= score:
                continue
            removed, added = changed_edges(edges, child)
            improvements += 1
            writer.writerow([
                valid, attempts, move,
                json.dumps([list(e) for e in removed]),
                json.dumps([list(e) for e in added]),
                score, child_score, child_score - score,
                n, len(child), negative_count(child),
                round(time.perf_counter() - began, 3),
                *[work[key] for key in WORK_KEYS],
            ])
            edges, score = child, child_score
    summary = {
        "n": n,
        "start_m": m,
        "start_k": k,
        "seed": seed,
        "valid": valid,
        "attempts": attempts,
        "improvements": improvements,
        "final_score": score,
        "seconds": round(time.perf_counter() - began, 3),
    }
    with open(f"{folder}/final.json", "w") as f:
        json.dump(summary, f, indent=2)
    return folder


def search_folder(n, m, k, seed, prefix="hill"):
    """Return the output folder for one start and seed.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        prefix: The folder prefix: "hill" for all moves, "fixm" for fixed m.

    Returns:
        The folder path, such as runs/fixm_n32_m64_k8_seed0.
    """
    return f"runs/{prefix}_n{n}_m{m}_k{k}_seed{seed}"


def main(argv):
    """Run the search from the command line.

    Args:
        argv: The arguments N, M, K, SEED and BUDGET as strings.

    Raises:
        SystemExit: If the arguments are not five integers.
    """
    if len(argv) != 5:
        raise SystemExit("usage: python hill.py N M K SEED BUDGET")
    n, m, k, seed, budget = (int(a) for a in argv)
    folder = hill_climb(n, m, k, seed, budget)
    print(f"Saved {folder}")


if __name__ == "__main__":
    main(sys.argv[1:])
