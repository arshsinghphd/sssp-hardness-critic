"""Candidate sets for the learned models, read from children.csv.

Every child tried by a search is logged in children.csv (see log_format).
The children with the same parent form one candidate set: the graph they
were all made from, and the edits tried on it. One set is what the models
learn to rank.

This module reads the log with Child.from_row. It rebuilds each parent graph
by replaying the accepted children, in the same edge order hill.py uses, so
that the model sees the full graph at every step. Each child is placed in
the parent's edge list by its position there. It never reads
improvements.csv and it never writes any file.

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
from log_format import Child

csv.field_size_limit(sys.maxsize)

FOLDER_RE = re.compile(r"run_n(\d+)_m(\d+)_k(\d+)_seed(\d+)$")
TRAIN_N = 32
TRAIN_SEEDS = (0, 1, 2)
VALID_SEEDS = (3,)


@dataclass(frozen=True)
class PlacedChild:
    """A logged child together with the position of its edge.

    Attributes:
        edge: Position of the changed edge in the parent's edge list.
        child: The Child read from children.csv.
    """

    edge: int
    child: Child


@dataclass
class CandidateSet:
    """The children tried on one parent graph.

    Attributes:
        parent_edges: The parent's edges as (u, v, w) triples, in the same
            order hill.py uses.
        parent_score: The parent's RAM-model score.
        children: The PlacedChild objects tried on this parent, in log
            order.
    """

    parent_edges: list
    parent_score: int
    children: list


def gain(cset, placed):
    """Return a child's score gain over its parent, or None if invalid.

    Args:
        cset: The candidate set the child belongs to.
        placed: A PlacedChild from that set.

    Returns:
        The child's score minus the parent's score, or None if the child
        is invalid.
    """
    if placed.child.invalid:
        return None
    return placed.child.score - cset.parent_score


def _accepted_child(group):
    """Return the accepted child of one candidate set, or None.

    Args:
        group: The PlacedChild objects of one parent, in log order.

    Returns:
        The single accepted PlacedChild, or None if there is none.

    Raises:
        ValueError: If more than one child is marked accepted.
    """
    accepted = [placed for placed in group if placed.child.accepted]
    if len(accepted) > 1:
        raise ValueError("a parent has more than one accepted child")
    return accepted[0] if accepted else None


def _place(child, position):
    """Attach the edge position to a Child.

    Args:
        child: A Child read from children.csv.
        position: Maps each (u, v) pair to its index in the parent's edges.

    Returns:
        The PlacedChild for this child.

    Raises:
        ValueError: If the edge is not in the parent graph.
    """
    key = (child.u, child.v)
    if key not in position:
        raise ValueError(f"edge {key} is not in the parent graph")
    return PlacedChild(edge=position[key], child=child)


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
        ValueError: If a logged row does not match the replayed graph.
    """
    edges, score, _ = start_graph(n, seed, m, k)
    edges = [tuple(e) for e in edges]
    position = {(u, v): i for i, (u, v, _) in enumerate(edges)}
    group = []
    group_parent = None
    with open(os.path.join(folder, "children.csv"), newline="") as f:
        for row in csv.DictReader(f):
            child = Child.from_row(row)
            if group and child.parent != group_parent:
                yield CandidateSet(list(edges), score, group)
                score = _advance(edges, group, score)
                group = []
            group_parent = child.parent
            group.append(_place(child, position))
    if group:
        yield CandidateSet(list(edges), score, group)


def _advance(edges, group, score):
    """Apply a candidate set's accepted child to the graph.

    Args:
        edges: The current edge list. Updated in place.
        group: The PlacedChild objects of the current parent.
        score: The current parent's score.

    Returns:
        The score of the new parent: the accepted child's score, or the
        unchanged score if no child was accepted.

    Raises:
        ValueError: If a child's old weight does not match the graph.
    """
    for placed in group:
        current = edges[placed.edge][2]
        if current != placed.child.w_old:
            raise ValueError(
                f"child on edge ({placed.child.u}, {placed.child.v}) has "
                f"w_old {placed.child.w_old}, but the graph has {current}"
            )
    accepted = _accepted_child(group)
    if accepted is None:
        return score
    child = accepted.child
    edges[accepted.edge] = (child.u, child.v, child.w_new)
    return child.score


def best_child_index(cset):
    """Return the position of the best child in a candidate set, or None.

    The best child is the valid child with the highest gain over its parent.
    Ties go to the first child in log order. The accepted child is not used.

    Args:
        cset: The candidate set.

    Returns:
        The index into cset.children of the best valid child, or None if no
        child is valid.
    """
    best, best_gain = None, None
    for i, placed in enumerate(cset.children):
        g = gain(cset, placed)
        if g is None:
            continue
        if best is None or g > best_gain:
            best, best_gain = i, g
    return best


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
    """Return up to size children from a candidate set, keeping the accepted.

    The accepted child, if there is one, is always included. The rest are
    drawn at random from the other children without replacement.

    Args:
        cset: The candidate set to sample from.
        size: The number of children to return.
        rng: A random.Random instance.

    Returns:
        A list of PlacedChild objects, with the accepted child first.
    """
    accepted = [p for p in cset.children if p.child.accepted]
    others = [p for p in cset.children if not p.child.accepted]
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
