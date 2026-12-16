"""Hill-climbing search that logs every child it tries.

The search keeps one graph and tries one weight change per attempt (see
search.change_weight). m and k stay fixed, and no edge is removed, so the
only way a child can be invalid is a negative cycle, which BFD detects.

A child is valid when BFD finds no negative cycle. A valid child replaces the
current graph only if its score is strictly higher. The budget counts valid
children scored. Invalid children are logged but do not count toward it.

Usage:
    python hill.py N M K SEED BUDGET

M and K are the edges and negative edges of the starting graph.

Files written to runs/<prefix>_n<N>_m<M>_k<K>_seed<SEED>/:

- children.csv: one row for every child tried, accepted or not. Rows with
  the same parent form one candidate set. Invalid children have an empty
  score.
- improvements.csv: one row per accepted child, with the removed and added
  edges, the scores before and after, and the seven BFD counts.
- final.json: the start, the final score and the counts.
"""

import csv
import json
import os
import random
import sys
import time

from graphs import random_graph
from search import change_weight, measure_graph, reachable_from_source

WORK_KEYS = [
    "rounds", "scans", "relaxations", "updates",
    "heapified", "pops", "pushes",
]

CHILDREN_COLUMNS = [
    "child", "parent", "u", "v", "w_old", "w_new",
    "invalid", "score", "accepted",
]

IMPROVEMENT_COLUMNS = [
    "valid", "attempts", "removed", "added",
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
    """Return the edges removed from and added to a graph by one change.

    Args:
        parent: The edge list before the change.
        child: The edge list after the change.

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


def search_folder(n, m, k, seed, prefix="run"):
    """Return the output folder for one start and seed.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        prefix: The folder prefix, so that different runs do not share a
            folder.

    Returns:
        The folder path, such as runs/run_n32_m64_k8_seed0.
    """
    return f"runs/{prefix}_n{n}_m{m}_k{k}_seed{seed}"


def hill_climb(n, m, k, seed, budget, prefix="run"):
    """Change one weight at a time until budget valid children are scored.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the random generator and the starting graph.
        budget: The number of valid children to score.
        prefix: The folder prefix for the output files.

    Returns:
        The folder that holds the output files.
    """
    rng = random.Random(seed)
    folder = search_folder(n, m, k, seed, prefix)
    os.makedirs(folder, exist_ok=True)
    edges, score, _ = start_graph(n, seed, m, k)
    attempts = valid = invalid = accepted = 0
    began = time.perf_counter()
    with open(f"{folder}/children.csv", "w", newline="") as cf, \
            open(f"{folder}/improvements.csv", "w", newline="") as imf:
        children = csv.writer(cf)
        improvements = csv.writer(imf)
        children.writerow(CHILDREN_COLUMNS)
        improvements.writerow(IMPROVEMENT_COLUMNS)
        while valid < budget:
            attempts += 1
            child = change_weight(n, edges, rng)
            changed = changed_edges(edges, child)
            (u, v, w_old), = changed[0]
            (_, _, w_new), = changed[1]
            child_score, has_negative_cycle, work = measure_graph(n, child)
            if has_negative_cycle:
                invalid += 1
                children.writerow([
                    attempts, accepted, u, v, w_old, w_new, 1, "", 0,
                ])
                continue
            valid += 1
            is_better = child_score > score
            children.writerow([
                attempts, accepted, u, v, w_old, w_new, 0,
                child_score, int(is_better),
            ])
            if not is_better:
                continue
            removed, added = changed
            accepted += 1
            improvements.writerow([
                valid, attempts,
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
        "invalid": invalid,
        "attempts": attempts,
        "improvements": accepted,
        "final_score": score,
        "seconds": round(time.perf_counter() - began, 3),
    }
    with open(f"{folder}/final.json", "w") as f:
        json.dump(summary, f, indent=2)
    return folder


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
