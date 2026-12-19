"""The unguided hill-climbing search, which makes all the unguided data.

The search keeps one current graph. Each attempt draws one random move
(search.random_move: an edge first, then increase, decrease or flip,
with the k counter keeping k within 1 of its start), scores the child
with BFD, and keeps it only if its score is strictly higher.

A child is valid when BFD finds no negative cycle. The budget counts
valid children scored. Invalid children are logged but do not count. If
REDRAW_CAP invalid children come in a row, the run ends early and is
recorded as hitting the cap.

Patience (training runs only), growing with the run. The run is checked
after every P valid children (P is the block). At a check, with v valid
children so far and the last accepted child at valid count a (0 if none
yet), the run stops if

    v - a >= max(P, F * v)

that is, if nothing has been accepted for at least one block and for at
least the fraction F of the run so far. With P = 10,000 and F = 0.5, a
run that stalls early stops soon (no improvement since 10,000 -> stops at
20,000), while a run still improving late waits longer (last improvement
at 100,000 -> it may go on to 200,000), matching gaps between
improvements that grow as a run goes on. The budget is a hard maximum.
Validation and test runs use no patience: both searches in a test pair
spend exactly the same fixed budget. A run with patience repeats the
same children as a fixed-budget run with the same seed, up to the point
where it stops.

The result of a run is the best graph seen whose k equals the start's k
(the target), with its score. Because only strictly higher children are
kept, the current graph is always the best seen; but it may have k one
away from the target, so the best graph with k = target is tracked
separately. There is no forced last move: the run simply ends when the
budget is spent.

The guided search and the random-subset control will be added here
later; they need trained models.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/hill.py N M K SEED BUDGET \
        [--patience P --fraction F]

Files written to runs/<prefix>_n<N>_m<M>_k<K>_seed<SEED>/:

- children.csv.gz: one row per child tried, valid or not (see
  log_format), compressed with gzip as it is written (about 5 times
  smaller). Python reads it directly with gzip.open; no separate unzip
  step is needed.
- improvements.csv: one row per accepted child.
- final.json: the start, the counts, the result, why the run stopped
  ("budget", "patience" or "cap"), the start graph and
  the best graph with k = target, and, for both graphs, the features
  from features.py plus each edge's slack. The features are saved for
  analysis and later work; the models are never given them.
"""

import argparse
import csv
import gzip
import json
import os
import random
import sys
import time

from features import parent_features
from graphs import random_graph
from log_format import CHILDREN_COLUMNS, WORK_KEYS, Child
from search import (
    apply_moves, count_negative, measure_graph, random_move,
    reachable_from_source,
)

REDRAW_CAP = 1000   # invalid children in a row before a run ends

IMPROVEMENT_COLUMNS = [
    "valid", "attempts", "kind", "moves", "k",
    "score_before", "score_after", "gain", "seconds", *WORK_KEYS,
]


def start_graph(n, seed, m, k):
    """Return a valid starting graph with its score and raw BFD counts.

    Args:
        n: The number of vertices.
        seed: The seed for random_graph.
        m: The number of edges.
        k: The number of negative edges.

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


def search_folder(n, m, k, seed, prefix="run"):
    """Return the output folder for one start and seed.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        prefix: The folder prefix, so different searches never share a
            folder.

    Returns:
        The folder path, such as runs/run_n20_m50_k20_seed0.
    """
    return f"runs/{prefix}_n{n}_m{m}_k{k}_seed{seed}"


def saved_features(n, edges):
    """Return the theory-based features of a graph, for saving only.

    These are the features from features.py plus each edge's slack,
    w(u, v) + dist(u) - dist(v): 0 for an edge on a shortest path,
    otherwise how far its weight is from mattering. They are written to
    final.json for analysis and later work. The models never see them.

    Args:
        n: The number of vertices.
        edges: The edge list of a graph with no negative cycle.

    Returns:
        A dict with the features.parent_features keys and "slack".
    """
    feats = parent_features(n, edges)
    dist = feats["dist"]
    feats["slack"] = [w + dist[u] - dist[v] for u, v, w in edges]
    return feats


def _open_outputs(folder):
    """Create the folder and open the two per-child files for writing.

    children.csv.gz is written through gzip in text mode, so rows go in
    as plain CSV and come out compressed on disk. improvements.csv is
    small and stays plain.

    Args:
        folder: The output folder.

    Returns:
        A tuple (children_file, improvements_file, children_writer,
        improvements_writer), with the header rows already written.
    """
    os.makedirs(folder, exist_ok=True)
    # "wt" = write text; gzip compresses as the rows are written.
    children_file = gzip.open(f"{folder}/children.csv.gz", "wt",
                              newline="")
    improvements_file = open(f"{folder}/improvements.csv", "w", newline="")
    children = csv.writer(children_file)
    improvements = csv.writer(improvements_file)
    children.writerow(CHILDREN_COLUMNS)
    improvements.writerow(IMPROVEMENT_COLUMNS)
    return children_file, improvements_file, children, improvements


def should_stop(valid, last_accept, patience, fraction):
    """Return True if a run with patience should stop at this check.

    Args:
        valid: Valid children scored so far (a multiple of patience).
        last_accept: The valid count when the last child was accepted,
            or 0 if none has been.
        patience: The block size P.
        fraction: The fraction F.

    Returns:
        True if valid - last_accept >= max(patience, fraction * valid).
    """
    return valid - last_accept >= max(patience, fraction * valid)


def hill_climb(n, m, k, seed, budget, prefix="run", patience=None,
               fraction=0.5):
    """Run the unguided search until it stops by budget, patience or cap.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph; this is
            the target k.
        seed: The seed for the starting graph and for the moves.
        budget: The number of valid children to score; with patience,
            the most the run may score.
        prefix: The folder prefix for the output files.
        patience: None for a fixed budget; otherwise the block size P:
            the run is checked every P valid children (see should_stop).
        fraction: F, the share of the run so far that must pass with no
            accepted child before a patience run stops.

    Returns:
        The folder that holds the output files.
    """
    rng = random.Random(seed)
    folder = search_folder(n, m, k, seed, prefix)
    start, score, _ = start_graph(n, seed, m, k)
    target = count_negative(start)            # equals k
    current, k_now = start, target
    best, best_score = start, score           # best graph with k = target
    attempts = valid = invalid = accepted = in_a_row = 0
    hit_cap = False
    stopped_by = "budget"
    checked_at = 0        # the valid count of the last patience check
    last_accept = 0       # the valid count when a child was last accepted
    began = time.perf_counter()
    cf, imf, children, improvements = _open_outputs(folder)
    try:
        while valid < budget:
            # Patience: at the end of each block of P valid children,
            # stop if nothing was accepted for long enough (should_stop).
            # checked_at makes sure each block is checked once, even if
            # invalid tries follow.
            if (patience and valid and valid % patience == 0
                    and valid != checked_at):
                checked_at = valid
                if should_stop(valid, last_accept, patience, fraction):
                    stopped_by = "patience"
                    break
            attempts += 1
            move = random_move(current, rng, k_now, target)
            child = apply_moves(current, [move])
            child_k = k_now + move.dk
            moves = ((move.u, move.v, move.w_old, move.w_new),)
            child_score, has_cycle, work = measure_graph(n, child)
            if has_cycle:
                invalid += 1
                in_a_row += 1
                children.writerow(Child(
                    attempts, accepted, move.kind, moves, child_k,
                    "cycle", None, False, None,
                ).to_row())
                if in_a_row >= REDRAW_CAP:   # stuck: end the run here
                    hit_cap = True
                    stopped_by = "cap"
                    break
                continue
            in_a_row = 0
            valid += 1
            is_better = child_score > score
            children.writerow(Child(
                attempts, accepted, move.kind, moves, child_k,
                "", child_score, is_better, work,
            ).to_row())
            if not is_better:
                continue
            accepted += 1
            last_accept = valid
            improvements.writerow([
                valid, attempts, move.kind,
                json.dumps([list(mv) for mv in moves]), child_k,
                score, child_score, child_score - score,
                round(time.perf_counter() - began, 3),
                *[work[key] for key in WORK_KEYS],
            ])
            current, score, k_now = child, child_score, child_k
            if k_now == target and score > best_score:
                best, best_score = current, score
    finally:
        cf.close()
        imf.close()
    summary = {
        "n": n, "start_m": m, "start_k": k, "seed": seed,
        "budget": budget, "patience": patience,
        "fraction": fraction if patience else None,
        "stopped_by": stopped_by,
        "valid": valid, "invalid": invalid,
        "attempts": attempts, "improvements": accepted,
        "hit_cap": hit_cap,
        "final_score": score, "final_k": k_now,
        "best_score": best_score,
        "seconds": round(time.perf_counter() - began, 3),
        "start_edges": [list(e) for e in start],
        "best_edges": [list(e) for e in best],
        "start_features": saved_features(n, start),
        "best_features": saved_features(n, best),
    }
    with open(f"{folder}/final.json", "w") as f:
        json.dump(summary, f)
    return folder


def main(argv):
    """Run one unguided search from the command line.

    Args:
        argv: The command-line arguments, without the program name.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("budget", type=int)
    parser.add_argument("--prefix", default="run")
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=0.5)
    args = parser.parse_args(argv)
    folder = hill_climb(args.n, args.m, args.k, args.seed, args.budget,
                        prefix=args.prefix, patience=args.patience,
                        fraction=args.fraction)
    print(f"Saved {folder}")


if __name__ == "__main__":
    main(sys.argv[1:])
