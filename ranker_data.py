"""Candidate sets for the learned models, read from children.csv.

Every child tried by a search is logged in children.csv, with its parent
(the number of accepted children before it). The children with the same
parent form one candidate set: the graph they were all made from, and the
edits tried on it. One set is what the models learn to rank.

This module rebuilds each parent graph by replaying the accepted children,
in the same edge order hill.py uses, so that the model sees the full graph
at every step. It never reads improvements.csv.

Training uses n = 32 runs with seeds 0 to 2. Validation uses n = 32 with
seed 3. Test runs (n = 64 and n = 128) are never read here.

Usage (prints the size of each split):
    python ranker_data.py
"""

import csv
import glob
import os
import random
import re
import sys
from dataclasses import dataclass

from hill import start_graph

csv.field_size_limit(sys.maxsize)

FOLDER_RE = re.compile(r"run_n(\d+)_m(\d+)_k(\d+)_seed(\d+)$")
TRAIN_N = 32
TRAIN_SEEDS = (0, 1, 2)
VALID_SEEDS = (3,)


@dataclass(frozen=True)
class Child:
    """One child in a candidate set.

    Attributes:
        edge: Position of the changed edge in the parent's edge list.
        u: Start vertex of the changed edge.
        v: End vertex of the changed edge.
        w_old: Weight before the change.
        w_new: Weight after the change.
        invalid: True if the child has a negative cycle (not scored).
        score: The child's RAM-model score, or None if invalid.
        accepted: True if the child became the next parent.
    """

    edge: int
    u: int
    v: int
    w_old: int
    w_new: int
    invalid: bool
    score: int | None
    accepted: bool


@dataclass
class CandidateSet:
    """The children tried on one parent graph.

    Attributes:
        parent_edges: The parent's edges as (u, v, w) triples, in the same
            order hill.py uses.
        parent_score: The parent's RAM-model score.
        children: The children tried on this parent, in log order.
    """

    parent_edges: list
    parent_score: int
    children: list


def gain(cset, child):
    """Return a child's score gain over its parent, or None if invalid.

    Args:
        cset: The candidate set the child belongs to.
        child: A Child from that set.

    Returns:
        The child's score minus the parent's score, or None if the child
        is invalid.
    """
    if child.invalid:
        return None
    return child.score - cset.parent_score


def _accepted_child(group):
    """Return the accepted child of one candidate set, or None.

    Args:
        group: The children of one parent, in log order.

    Returns:
        The single accepted Child, or None if there is none.

    Raises:
        ValueError: If more than one child is marked accepted.
    """
    accepted = [child for child in group if child.accepted]
    if len(accepted) > 1:
        raise ValueError("a parent has more than one accepted child")
    return accepted[0] if accepted else None


def iter_candidate_sets(folder, n, m, k, seed):
    """Yield the candidate sets of one search, in chain order.

    The parent graph is replayed from the start graph. After each set is
    yielded, its accepted child (if any) is applied to the graph, so the
    next set starts from the next parent.

    Args:
        folder: The search folder, which holds children.csv.
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.

    Yields:
        CandidateSet objects, one per parent.

    Raises:
        ValueError: If a logged edit does not match the replayed graph.
    """
    edges, score, _ = start_graph(n, seed, m, k)
    edges = [tuple(e) for e in edges]
    position = {(u, v): i for i, (u, v, _) in enumerate(edges)}
    group = []
    group_parent = None
    with open(os.path.join(folder, "children.csv"), newline="") as f:
        for row in csv.DictReader(f):
            parent = int(row["parent"])
            if group and parent != group_parent:
                yield CandidateSet(list(edges), score, group)
                score = _advance(edges, position, group, score)
                group = []
            group_parent = parent
            group.append(_child_from_row(row, position))
    if group:
        yield CandidateSet(list(edges), score, group)


def _child_from_row(row, position):
    """Turn one children.csv row into a Child.

    Args:
        row: A row of children.csv, as a dict of strings.
        position: Maps each (u, v) pair to its index in the parent's edges.

    Returns:
        The Child for this row.

    Raises:
        ValueError: If the edge is not in the parent graph.
    """
    u, v = int(row["u"]), int(row["v"])
    if (u, v) not in position:
        raise ValueError(f"edge ({u}, {v}) is not in the parent graph")
    score = int(row["score"]) if row["score"] != "" else None
    return Child(
        edge=position[(u, v)],
        u=u,
        v=v,
        w_old=int(row["w_old"]),
        w_new=int(row["w_new"]),
        invalid=bool(int(row["invalid"])),
        score=score,
        accepted=bool(int(row["accepted"])),
    )


def _advance(edges, position, group, score):
    """Apply a candidate set's accepted child to the graph.

    Args:
        edges: The current edge list. Updated in place.
        position: Maps each (u, v) pair to its index in edges.
        group: The children of the current parent.
        score: The current parent's score.

    Returns:
        The score of the new parent: the accepted child's score, or the
        unchanged score if no child was accepted.

    Raises:
        ValueError: If a child's old weight does not match the graph.
    """
    for child in group:
        if edges[child.edge][2] != child.w_old:
            raise ValueError(
                f"child on edge ({child.u}, {child.v}) has w_old "
                f"{child.w_old}, but the graph has {edges[child.edge][2]}"
            )
    accepted = _accepted_child(group)
    if accepted is None:
        return score
    edges[accepted.edge] = (accepted.u, accepted.v, accepted.w_new)
    return accepted.score


def run_folders(seeds, n=TRAIN_N):
    """Return the search folders of size n whose seed is in seeds.

    Args:
        seeds: The seeds to include, such as TRAIN_SEEDS.
        n: The number of vertices.

    Returns:
        A sorted list of (folder, m, k, seed) tuples.
    """
    found = []
    for path in sorted(glob.glob(f"runs/run_n{n}_*")):
        match = FOLDER_RE.search(os.path.basename(path))
        if match is None:
            continue
        size, m, k, seed = (int(x) for x in match.groups())
        if size == n and seed in seeds:
            found.append((path, m, k, seed))
    return found


def iter_split(seeds, n=TRAIN_N):
    """Yield every candidate set from the searches with the given seeds.

    Args:
        seeds: The seeds to include, such as TRAIN_SEEDS or VALID_SEEDS.
        n: The number of vertices.

    Yields:
        CandidateSet objects, one search after another.
    """
    for folder, m, k, seed in run_folders(seeds, n):
        yield from iter_candidate_sets(folder, n, m, k, seed)


def sample_children(cset, size, rng):
    """Return up to size children from a candidate set, keeping any accepted one.

    The accepted child, if there is one, is always included. The rest are
    drawn at random from the other children without replacement.

    Args:
        cset: The candidate set to sample from.
        size: The number of children to return.
        rng: A random.Random instance.

    Returns:
        A list of Child objects, with the accepted child first.
    """
    accepted = [child for child in cset.children if child.accepted]
    others = [child for child in cset.children if not child.accepted]
    room = max(size - len(accepted), 0)
    return accepted + rng.sample(others, min(room, len(others)))


def main():
    """Print the number of candidate sets and children in each split."""
    for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALID_SEEDS)):
        sets = children = 0
        for cset in iter_split(seeds):
            sets += 1
            children += len(cset.children)
        print(f"{name}: {sets} candidate sets, {children} children")


if __name__ == "__main__":
    main()
