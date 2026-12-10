"""Graph representation and random graph generation.

A graph on n vertices is stored as a pair (n, edges):

    n      number of vertices, labeled 0 to n - 1; vertex 0 is the
           source s
    edges  list of (u, v, w) triples, one per directed edge from u
           to v with integer weight w

Each weight is stored with its edge, so adding or removing an edge
changes one item and nothing can fall out of step. Algorithms that
walk a vertex's outgoing edges, such as BFD in bfd.py, use the
adjacency list built by to_adj instead.

Functions:
    to_adj        builds an adjacency list from (u, v, w) triples
    bellman_ford  returns textbook Bellman-Ford distances,
                    or None on a cycle.
    random_graph  returns a random graph with exactly m edges, k of
                  them negative. The random graphs fill the starting
                  grid of the MAP-Elites search,which is why m and k
                  are exact rather than expected values.
"""

W_MIN = -1000  # lowest weight of a negative edge
W_MAX = 1000   # highest weight of a non-negative edge

import random

from itertools import permutations


def to_adj(n, edges):
    """Build an adjacency list from (u, v, w) triples."""
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    return adj


def bellman_ford(n, edges, s):
    """Return textbook Bellman-Ford distances, or None on a cycle.

    Reference implementation (CLRS, 4th ed., Section 22.1), used only
    to check bfd. Returns None if a negative cycle is reachable from
    s.
    """
    d = [float('inf')] * n
    d[s] = 0
    for _ in range(n - 1):
        for u, v, w in edges:
            if d[u] + w < d[v]:
                d[v] = d[u] + w
    for u, v, w in edges:
        if d[u] + w < d[v]:
            return None
    return d


def random_graph(n, m, k, *, seed=None):
    """Return a random graph with no negative cycle.

    Builds the skeleton of the generator described in the README,
    following Cherkassky and Goldberg (1999). Each vertex v gets a
    distinct integer potential p(v). An edge (u, v) can be negative
    only if it is uphill, p(v) > p(u), and its weight is never below
    -(p(v) - p(u)). Every weight can therefore be written as
    w(u, v) = w'(u, v) + p(u) - p(v) with w' >= 0, so the potentials
    cancel around any cycle and no cycle is negative. The negative
    edges form a DAG.

    Weights are integers in [W_MIN, W_MAX], so comparisons in bfd are
    exact. They can be read as 3-digit decimals: -1000 to 1000 means
    -1.000 to 1.000.

    Args:
        n: Number of vertices, labeled 0 to n - 1. Vertex 0 is the
            source, and every vertex is reachable from it.
        m: Exact number of edges. No self-loops or parallel edges.
        k: Exact number of negative edges.
        seed: Seed for the random number generator. The same
            arguments and seed always give the same graph.

    Returns:
        A list of m (u, v, w) triples.

    Raises:
        ValueError: if the request is impossible, that is, if either
            of these fails:
                0 <= k <= min(m, n(n - 1)/2)
                n - 1 <= m <= n(n - 1)
    """
    if m < n - 1:
        raise ValueError(
            f"need m >= n - 1 = {n - 1} so every vertex is reachable "
            f"from 0, got m = {m}"
        )
    if m > n * (n - 1):
        raise ValueError(f"need m <= n(n - 1) = {n * (n - 1)} "
                         f"to make simple graphs; got m = {m}")
    k_max = min(m, n * (n - 1) // 2)
    if not 0 <= k <= k_max:
        raise ValueError(
            f"need 0 <= k <= min(m, n(n - 1)/2) = {k_max}, got k = {k}; "
            f"negative edges must form a DAG"
        )

    rng = random.Random(seed)  # random object, same object used
                               # everywhere for reproducibility

    # distinct integer potentials, spread wide enough that
    #   gaps between the potential of some two vertices can reach
    #   max(|w_min|, n)

    p = rng.sample(range(max(n, abs(W_MIN) + 1)), n)

    # backbone: a tree emerging from s = 0 so that every vertex
    #   is reachable from s = 0
    order = list(range(1, n))
    rng.shuffle(order)
    reached = [0]
    edges_set = set()
    for v in order:
        u = rng.choice(reached)
        edges_set.add((u, v))
        reached.append(v)

    # Choose k negative edges from among the possible negative edges.
    # only uphill pairs (p(v) > p(u)) can be negative.
    # pick exactly k of them.
    uphill_pairs = set()
    for u, v in permutations(range(n), 2):
        if p[v] > p[u]:
            uphill_pairs.add((u, v))
    negative = set(rng.sample(list(uphill_pairs), k))
    # extend edges with any new negative edges
    for pair in negative:
        edges_set.add(pair)
    
    # Add random pairs to edges until it's size is m.
    candidates = list(permutations(range(n), 2))
    rng.shuffle(candidates)
    for pair in candidates:
        if len(edges_set) == m:
            break
        edges_set.add(pair)

    # adding weights
    #   negative edge (gap g):  w from [max(W_MIN, -g), -1]
    #   every other edge:       w from [0, W_MAX]
    edges = []
    for u, v in sorted(edges_set):   # sorting to make sure a graphs with same
                                     # edge weights is reproduced using a
                                     # random seed
        g = p[v] - p[u]
        if (u, v) in negative:
            w = rng.randint(max(W_MIN, -g), -1)
        elif g > 0:                  # uphill, not negative
            w = rng.randint(0, W_MAX)
        else:                        # downhill
            w = rng.randint(-g, max(W_MAX, -g))

    return edges
