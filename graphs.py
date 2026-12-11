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
    to_adj        build an adjacency list from (u, v, w) triples
    bellman_ford  return textbook Bellman-Ford distances, or None if
                  a negative cycle is reachable
    random_graph  return a random graph with exactly m edges, k of
                  them negative, and no negative cycle

The random graphs fill the starting grid of the MAP-Elites search,
which is why m and k are exact rather than expected values.
"""

import random
from itertools import permutations
from math import comb

W_MIN = -1000       # lowest weight of a negative edge
W_MAX = 1000        # highest weight of an uphill non-negative edge
MAX_ATTEMPTS = 100  # fresh potentials and backbones to try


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
    distinct integer potential p(v), and every edge (u, v) gets a
    weight w >= p(u) - p(v). Writing w = w' + p(u) - p(v) gives
    w' >= 0, so the potentials cancel around any cycle and no cycle
    is negative. An edge can be negative only if it is uphill,
    p(v) > p(u), so the negative edges form a DAG.

    Weights are integers, so comparisons in bfd are exact. They can
    be read as 3-digit decimals: -1000 to 1000 means -1.000 to 1.000.
    Negative weights lie in [W_MIN, -1], uphill non-negative weights
    in [0, W_MAX], and downhill weights in [p(u) - p(v), W_MAX]; for
    n > 1001 a downhill weight can exceed W_MAX, because the
    potentials are then spread more widely.

    Args:
        n: Number of vertices, labeled 0 to n - 1. Vertex 0 is the
            source, and every vertex is reachable from it.
        m: Exact number of edges. No self-loops or parallel edges.
        k: Exact number of negative edges.
        seed: Seed for the random number generator. The same
            arguments and seed always give the same graph.

    Returns:
        A list of m (u, v, w) triples, sorted by (u, v).

    Raises:
        ValueError: if the request is impossible, that is, if either
            of these fails:
                0 <= k <= min(m, n(n - 1)/2)
                n - 1 <= m <= n(n - 1)
            Also if MAX_ATTEMPTS potentials and backbones all leave
            too few uphill pairs to place k negative edges within m
            edges; this can happen when k is close to m.
    """
    if m < n - 1:
        raise ValueError(
            f"need m >= n - 1 = {n - 1} so every vertex is reachable "
            f"from 0, got m = {m}"
        )
    if m > n * (n - 1):
        raise ValueError(
            f"need m <= n(n - 1) = {n * (n - 1)} so the graph is "
            f"simple, got m = {m}"
        )
    k_max = min(m, n * (n - 1) // 2)
    if not 0 <= k <= k_max:
        raise ValueError(
            f"need 0 <= k <= min(m, n(n - 1)/2) = {k_max}, got k = {k}; "
            f"negative edges must form a DAG"
        )

    # One generator for every random choice, so the seed fixes the
    # whole graph.
    rng = random.Random(seed)

    for _ in range(MAX_ATTEMPTS):
        # Distinct potentials; the range lets gaps reach |W_MIN|.
        p = rng.sample(range(max(n, abs(W_MIN) + 1)), n)
        backbone = _random_tree(n, rng)
        negative = _choose_negative(n, m, k, p, backbone, rng)
        if negative is not None:
            break
    else:
        raise ValueError(
            f"could not place k = {k} negative edges among m = {m} "
            f"edges on n = {n} vertices in {MAX_ATTEMPTS} attempts; "
            f"try a smaller k or a larger m"
        )

    pairs = backbone | negative
    _fill_pairs(n, m, pairs, rng)
    return _assign_weights(pairs, negative, p, rng)


def _random_tree(n, rng):
    """Return the n - 1 pairs of a random tree rooted at vertex 0.

    Vertices 1 to n - 1 join in random order, each with an edge from
    a vertex chosen uniformly among those already joined, so every
    vertex is reachable from 0.
    """
    order = list(range(1, n))
    rng.shuffle(order)
    reached = [0]
    tree = set()
    for v in order:
        tree.add((rng.choice(reached), v))
        reached.append(v)
    return tree


def _choose_negative(n, m, k, p, backbone, rng):
    """Choose k uphill pairs to be negative, or return None.

    A negative pair may be a backbone edge or a new pair. Each new
    pair adds an edge, so at most m - (n - 1) negative pairs can lie
    outside the backbone. Among all sets that respect this limit,
    one is chosen uniformly at random. Returns None if no such set
    exists for these potentials and this backbone.
    """
    # Only uphill pairs (p goes up from u to v) are allowed to be
    # negative. Split them into two pools: backbone edges that happen
    # to be uphill, and uphill pairs that aren't edges yet.
    inside = sorted(pair for pair in backbone if p[pair[1]] > p[pair[0]])
    outside = [(u, v) for u, v in permutations(range(n), 2)
               if p[v] > p[u] and (u, v) not in backbone]

    # Let x be how many negatives come from the backbone pool; the
    # other k - x come from outside, and each of those adds a new
    # edge. The backbone already uses n - 1 of our m edges, so at most
    # m - (n - 1) negatives can come from outside.
    room = m - (n - 1)
    low = max(0, k - room, k - len(outside))  # outside can't take more
    high = min(k, len(inside))                # backbone pool runs out
    if low > high:
        return None  # no valid split for these p and this backbone

    # Count the valid negative sets for each possible x: choose x
    # from the backbone pool and k - x from the outside pool.
    splits = range(low, high + 1)
    sizes = [comb(len(inside), x) * comb(len(outside), k - x)
             for x in splits]

    # Number all valid sets 0, 1, 2, ... and pick one number at
    # random; x is the group that number falls in. Every set is then
    # equally likely. Python integers have no size limit, so the
    # counts stay exact however large they get.
    r = rng.randrange(sum(sizes))
    for x, size in zip(splits, sizes):
        if r < size:
            break
        r -= size

    # The pools are disjoint, so joining the lists gives exactly k
    # pairs.
    chosen = rng.sample(inside, x) + rng.sample(outside, k - x)
    return set(chosen)


def _fill_pairs(n, m, pairs, rng):
    """Add random pairs until there are exactly m. Updates pairs."""
    candidates = list(permutations(range(n), 2))
    rng.shuffle(candidates)
    for pair in candidates:
        if len(pairs) == m:
            break
        pairs.add(pair)


def _assign_weights(pairs, negative, p, rng):
    """Return sorted (u, v, w) triples with weights w >= p(u) - p(v).

    Negative pairs (uphill, gap g = p(v) - p(u) >= 1) get w in
    [max(W_MIN, -g), -1]. Other uphill pairs get w in [0, W_MAX].
    Downhill pairs (g <= 0) get w in [-g, max(W_MAX, -g)], since
    w >= 0 alone would let them close a negative cycle.
    """
    edges = []
    for u, v in sorted(pairs):
        g = p[v] - p[u]
        if (u, v) in negative:
            w = rng.randint(max(W_MIN, -g), -1)
        elif g > 0:
            w = rng.randint(0, W_MAX)
        else:
            w = rng.randint(-g, max(W_MAX, -g))
        edges.append((u, v, w))
    return edges
