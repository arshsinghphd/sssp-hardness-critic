"""Weight-change move and scoring for negative-weight graphs.

The search changes one edge's weight at a time. The new weight keeps the
sign of the old one: a negative edge gets a new weight in [W_LOW, -1], and a
non-negative edge (zero included) gets a new weight in [0, W_HIGH]. The
weight is never equal to the old one. No edge is added or removed and no
sign changes, so the number of edges m and the number of negative edges k
stay fixed, and the vertex pairs (u, v) never change.

Because no edge is removed, every vertex stays reachable from vertex 0. The
only way a child can be invalid is a negative cycle, which BFD detects.

Functions:
    change_weight    return a copy of a graph with one weight changed
    reachable_from_source  check that every vertex is reachable from 0
    measure_graph    run BFD and return the RAM-model score and raw counts
    score_graph      run BFD and return the score and the cycle flag

The search itself is in hill.py.
"""

from bfd import bfd
from graphs import to_adj
from metrics import ram_cost

# Range for new weights. Negative weights lie in [W_LOW, -1] and
# non-negative weights in [0, W_HIGH]. This matches random_graph for n up
# to 1001.
W_LOW = -1000
W_HIGH = 1000


def change_weight(n, edges, rng):
    """Return a copy of a graph with one random edge given a new weight.

    The edge is chosen uniformly from the m edges. Its new weight has the
    same sign as the old one and differs from it.

    Args:
        n: The number of vertices. Not used, kept so the signature matches
            the other search functions.
        edges: The edge list, as (u, v, w) triples. It is not changed.
        rng: A random.Random instance.

    Returns:
        A new edge list of the same length, with one weight changed.

    Raises:
        ValueError: If the graph has no edges.
    """
    if not edges:
        raise ValueError("cannot change a weight in a graph with no edges")
    i = rng.randrange(len(edges))
    u, v, old = edges[i]
    if old < 0:
        low, high = W_LOW, -1
    else:
        low, high = 0, W_HIGH
    new = old
    while new == old:
        new = rng.randint(low, high)
    return [*edges[:i], (u, v, new), *edges[i + 1:]]


def reachable_from_source(n, edges):
    """Check whether every vertex can be reached from vertex 0.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.

    Returns:
        True if all n vertices are reachable, otherwise False.
    """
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


def measure_graph(n, edges):
    """Run BFD on a graph and return its score, cycle flag and raw counts.

    The score is the RAM-model cost of the run, from ram_cost. The raw
    counts are kept so that other measures can be computed later.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.

    Returns:
        A tuple (score, has_negative_cycle, work), where work is the dict
        of seven counts returned by bfd.
    """
    _, work, has_negative_cycle = bfd(n, to_adj(n, edges), 0)
    return ram_cost(n, work), has_negative_cycle, work


def score_graph(n, edges):
    """Run BFD on a graph and return its score and cycle flag.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.

    Returns:
        A tuple (score, has_negative_cycle).
    """
    score, has_negative_cycle, _ = measure_graph(n, edges)
    return score, has_negative_cycle
