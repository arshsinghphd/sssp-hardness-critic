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

The random graphs are the starting graphs of the hill-climbing searches
(see hill.py). m and k are exact, so every start has the (n, m, k) that
the experiment design specifies. The weight ranges are also the ranges
the searches use when they change a weight, so the two stay in step: for
n up to 1001 every negative weight lies in [W_MIN, -1] and every positive
weight in [W_POS_MIN, W_MAX]. Weight 0 is never used, so every edge has a
definite sign and a sign flip w -> -w always stays in range.
"""

import random
from itertools import permutations

W_MIN = -1000       # lowest weight of a negative edge
W_POS_MIN = 1       # lowest positive weight; weight 0 is not allowed
W_MAX = 1000        # highest weight of an uphill positive edge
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
    Negative weights lie in [W_MIN, -1], uphill positive weights in
    [W_POS_MIN, W_MAX], and downhill weights in [p(u) - p(v), W_MAX]; for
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
                n <= m <= n(n - 1)   (for n >= 2; n = 1 needs m = 0)
            Also if MAX_ATTEMPTS potentials and backbones all leave
            too few uphill pairs to place k negative edges within m
            edges; this can happen when k is close to m.
    """
    min_m = n if n > 1 else 0   # a cycle on n >= 2 vertices has n edges
    if m < min_m:
        raise ValueError(
            f"need m >= {min_m} so the cycle reaches every vertex, "
            f"got m = {m}"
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

    # randomized method for finding a negative cycle free graph
    for _ in range(MAX_ATTEMPTS):
        # Distinct potentials; the range lets gaps reach |W_MIN|.
        p = rng.sample(range(max(n, abs(W_MIN) + 1)), n)
        backbone = _random_cycle(n, rng)
        negative = _choose_negative(n, m, k, p, backbone, rng)
        if negative is None:    # reassign p
            continue
        else:
            break               # found graph

    else:
        raise ValueError(
            f"could not place k = {k} negative edges among m = {m} "
            f"edges on n = {n} vertices in {MAX_ATTEMPTS} attempts; "
            f"try a smaller k or a larger m"
        )

    pairs = backbone.union(negative)
    _fill_pairs(n, m, pairs, rng)
    return _assign_weights(pairs, negative, p, rng)


def _random_cycle(n, rng):
    """Return the n pairs of a random Hamiltonian cycle.

    A Hamiltonian cycle is one cycle through every vertex.

    Vertex 0 comes first, the others follow in random order, and the
    last one links back to 0. Every vertex is reachable from 0.
    With n = 1 there are no edges, so the cycle is empty.
    """
    if n == 1:
        return set()
    rest = list(range(1, n))
    rng.shuffle(rest)
    order = [0] + rest
    return {(order[i], order[(i + 1) % n]) for i in range(n)}


def _choose_negative(n, m, k, p, backbone, rng):
    """Choose k uphill pairs to be negative, or return None.

    Uphill backbone edges are used first, since making one negative
    adds no edge. If there are at least k of them, k are chosen at
    random. Otherwise all of them are used, and the rest are chosen at
    random from uphill pairs outside the backbone; each of those adds
    an edge, so at most m - n can be new. Returns None if there is not
    enough room or not enough uphill pairs.

    Note that negatives therefore land on backbone edges whenever the
    backbone has enough uphill edges.
    """
    inside = sorted(pair for pair in backbone if p[pair[1]] > p[pair[0]])
    outside = [(u, v) for u, v in permutations(range(n), 2)
               if p[v] > p[u] and (u, v) not in backbone]

    # Enough uphill backbone edges: take k of them, no new edges needed.
    if len(inside) >= k:
        return set(rng.sample(inside, k))

    # Otherwise use every uphill backbone edge, and add the rest as new
    # edges. Each new edge must fit within m, and outside must have
    # enough pairs.
    need = k - len(inside)
    room = m - n
    if need > min(room, len(outside)):
        return None  # there are not enough uphill vertices to find
                     # k negative edges. Redo the assignment of p
    return set(inside).union(rng.sample(outside, need))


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
    [max(W_MIN, -g), -1]. Other uphill pairs get w in
    [W_POS_MIN, W_MAX], so no weight is 0.
    Downhill pairs (g <= 0) get w in [-g, max(W_MAX, -g)], since
    w >= 0 alone would let them close a negative cycle.
    """
    edges = []
    for u, v in sorted(pairs):
        g = p[v] - p[u]
        if (u, v) in negative:
            w = rng.randint(max(W_MIN, -g), -1)
        elif g > 0:     # uphill, positive weight required
            w = rng.randint(W_POS_MIN, W_MAX)   # 0 is not allowed
        else:   # downhill, positive weight required,
                # large enough that negative cycle is not formed with
                # the reverse edge. Potentials are distinct, so g < 0
                # and -g >= 1: this weight is never 0 either.
            w = rng.randint(-g, max(W_MAX, -g))
        edges.append((u, v, w))
    return edges
