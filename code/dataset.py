"""Training and validation examples, read from the unguided runs.

One example per run: the run's start graph is the input, and its best
graph with k = target (from final.json) is the target. Training does not
read children.csv.gz.

Input, one row per edge (the raw graph only, no theory-based features):

    weight        the edge's weight / 1000, in [-1, -0.001] or [0.001, 1]
    sign          +1 for a positive edge, -1 for a negative edge
    out_u, in_u   out- and in-degree of the edge's start vertex / (n - 1)
    out_v, in_v   out- and in-degree of the edge's end vertex / (n - 1)
    density       m / (n(n - 1)), the same in every row of one graph
    neg_share     k / m, the same in every row of one graph

The endpoints (u, v) of each edge are kept beside the rows, so the GNN,
CNN and RNN can use the graph's structure; they are not inputs to the
linear model or the MLP.

Targets, one pair per edge:

    negative      1.0 if the edge is negative in the best graph, else 0.0
    size          |weight| / 1000 in the best graph, in [0.001, 1]

Sets (see experiment_design.md, "Two training sets"):

    T9    training runs in the 9 bins whose targets move (121 runs)
    T14   training runs in all 14 bins (145 runs)
    V9    validation runs in the 9 bins (27 runs)
    V14   validation runs in all 14 bins (42 runs)

This module uses plain Python, not PyTorch, so it can be read and checked
on its own; train.py turns examples into tensors.

Usage (prints the size of each set):
    caffeinate -is python code/dataset.py
"""

import json
import os
import sys
from dataclasses import dataclass

from hill import search_folder
from pilot import BINS, N, PREFIX, jobs

# Bins whose training targets barely move (median share of changed edges
# below 10% in the training-data check). Left out of T9 and V9.
NEAR_COPY_BINS = {(100, 80), (195, 160), (380, 80), (380, 160), (380, 190)}
MOVING_BINS = [b for b in BINS if b not in NEAR_COPY_BINS]

FEATURES = [
    "weight", "sign", "out_u", "in_u", "out_v", "in_v",
    "density", "neg_share",
]
W_SCALE = 1000.0

SETS = {
    "T9": ("train", MOVING_BINS),
    "T14": ("train", BINS),
    "V9": ("valid", MOVING_BINS),
    "V14": ("valid", BINS),
}


@dataclass
class Example:
    """One run as a training or validation example.

    Attributes:
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges (the target k).
        seed: The run's seed.
        uv: The endpoints of each edge, as (u, v) pairs, in edge order.
        rows: One list of len(FEATURES) numbers per edge, in edge order.
        negative: The target per edge: 1.0 if negative in the best graph.
        size: The target per edge: |weight| / W_SCALE in the best graph.
        start_edges: The start graph, as (u, v, w) triples.
        best_edges: The best graph with k = target, as (u, v, w) triples.
        near_copy: True if the run's bin is one of NEAR_COPY_BINS.
    """

    n: int
    m: int
    k: int
    seed: int
    uv: list
    rows: list
    negative: list
    size: list
    start_edges: list
    best_edges: list
    near_copy: bool


def edge_rows(n, edges):
    """Return the input rows of a graph: one list of FEATURES per edge.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.

    Returns:
        A list of rows, one per edge, in edge order.
    """
    m = len(edges)
    out_deg = [0] * n
    in_deg = [0] * n
    for u, v, _ in edges:
        out_deg[u] += 1
        in_deg[v] += 1
    k = sum(1 for _, _, w in edges if w < 0)
    density = m / (n * (n - 1))
    neg_share = k / m
    scale = n - 1                     # the largest possible degree
    return [
        [w / W_SCALE, -1.0 if w < 0 else 1.0,
         out_deg[u] / scale, in_deg[u] / scale,
         out_deg[v] / scale, in_deg[v] / scale,
         density, neg_share]
        for u, v, w in edges
    ]


def load_example(n, m, k, seed, prefix=PREFIX):
    """Read one run's final.json and return it as an Example.

    Args:
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges.
        seed: The seed.
        prefix: The folder prefix.

    Returns:
        The Example.

    Raises:
        FileNotFoundError: If the run has no final.json.
        ValueError: If the start and best graphs do not have the same
            edges in the same order, or the best graph's k is wrong.
    """
    path = os.path.join(search_folder(n, m, k, seed, prefix), "final.json")
    with open(path) as f:
        final = json.load(f)
    start = [tuple(e) for e in final["start_edges"]]
    best = [tuple(e) for e in final["best_edges"]]
    if [(u, v) for u, v, _ in start] != [(u, v) for u, v, _ in best]:
        raise ValueError(f"{path}: start and best graphs differ in edges")
    if sum(1 for _, _, w in best if w < 0) != k:
        raise ValueError(f"{path}: the best graph's k is not {k}")
    return Example(
        n=n, m=m, k=k, seed=seed,
        uv=[(u, v) for u, v, _ in start],
        rows=edge_rows(n, start),
        negative=[1.0 if w < 0 else 0.0 for _, _, w in best],
        size=[abs(w) / W_SCALE for _, _, w in best],
        start_edges=start,
        best_edges=best,
        near_copy=(m, k) in NEAR_COPY_BINS,
    )


def load_set(name, prefix=PREFIX):
    """Return every example of one set, in bin and seed order.

    Args:
        name: "T9", "T14", "V9" or "V14".
        prefix: The folder prefix.

    Returns:
        A list of Example objects.

    Raises:
        KeyError: If the name is not one of SETS.
    """
    run_set, bins = SETS[name]
    wanted = set(bins)
    return [load_example(n, m, k, seed, prefix)
            for _, n, m, k, seed, _ in jobs((run_set,))
            if (m, k) in wanted]


def main(argv):
    """Print the number of examples and edge rows in each set.

    Args:
        argv: Optional folder prefix, such as ["ptest"].
    """
    prefix = argv[0] if argv else PREFIX
    for name in SETS:
        try:
            examples = load_set(name, prefix)
        except FileNotFoundError as error:
            print(f"{name}: not all runs found ({error.filename})")
            continue
        rows = sum(ex.m for ex in examples)
        copy = sum(1 for ex in examples if ex.near_copy)
        print(f"{name}: {len(examples)} examples, {rows} edge rows, "
              f"{copy} in near-copy bins")


if __name__ == "__main__":
    main(sys.argv[1:])
