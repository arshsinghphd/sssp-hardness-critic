"""The unguided hill-climbing search, which makes all the unguided data.

The search keeps one current graph. Each attempt draws one random move
(search.random_move: an edge first, then increase, decrease or flip,
with the k counter keeping k within 1 of its start), scores the child
with BFD, and keeps it only if its score is strictly higher.

A child is valid when BFD finds no negative cycle. The budget counts
valid children scored. Invalid children are logged but do not count. If
REDRAW_CAP invalid children come in a row, the run ends early and is
recorded as hitting the cap.

The result of a run is the best graph seen whose k equals the start's k
(the target), with its score. Because only strictly higher children are
kept, the current graph is always the best seen; but it may have k one
away from the target, so the best graph with k = target is tracked
separately. There is no forced last move: the run simply ends when the
budget is spent.

The guided search and the random-subset control will be added here
later; they need trained models.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/hill.py N M K SEED BUDGET

Files written to runs/<prefix>_n<N>_m<M>_k<K>_seed<SEED>/:

- children.csv: one row per child tried, valid or not (see log_format).
- improvements.csv: one row per accepted child.
- final.json: the start, the counts, the result, the start graph and
  the best graph with k = target, and, for both graphs, the features
  from features.py plus each edge's slack. The features are saved for
  analysis and later work; the models are never given them.
"""

import argparse
import csv
import json
import os
import random
import sys
import time

from features import parent_features      # for the saved features only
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
    feats = parent_features(n, edges)    # dist, neg, on_sp, parent, ...
    dist = feats["dist"]
    feats["slack"] = [w + dist[u] - dist[v] for u, v, w in edges]
    return feats


