"""Mutation moves and scoring for negative-weight graphs.

A mutation copies a graph and changes one edge. The caller then checks the
child against two rules:

Rule 1: every vertex is reachable from vertex 0.
Rule 2: the child has no directed cycle with negative total weight.

Which rule a move can break:

- Removing an edge can break Rule 1, because it can remove the only path to
  a vertex. It cannot create a negative cycle, because it only deletes
  cycles.
- Adding an edge cannot break Rule 1. It can create a negative cycle.
- Lowering a weight cannot break Rule 1. It can create a negative cycle.
- Raising a weight cannot break either rule. It only increases the total of
  every cycle through that edge.

A change sets a weight to a new value, so it can lower or raise a weight.
A flip negates a weight, which is a lower or a raise depending on the sign.
For those two moves the caller must check both rules.

The search itself is in hill.py.
"""

from bfd import bfd
from graphs import to_adj
from metrics import ram_cost

# Range for the weights a mutation writes. This is fixed at -1000 to 1000.
# It matches random_graph for n up to 1001, but for larger n the generator
# lets downhill edges reach n - 1, which a mutation does not do.
W_LOW = -1000
W_HIGH = 1000

# The four move kinds. Removing or adding an edge changes m.
ALL_MOVES = ("remove", "add", "change", "flip")


def mutate(n, edges, rng):
    """Return a copy of a graph with one random change.

    The function does not check Rule 1 or Rule 2. The caller must do that.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples. It is not changed.
        rng: A random.Random instance.

    Returns:
        A new edge list with one change applied.
    """
    _, child = mutate_with_move(n, edges, rng)
    return child


def mutate_with_move(n, edges, rng, kinds=ALL_MOVES):
    """Return the kind of change and the changed copy of a graph.

    The four kinds are tried in a random order, and the first one that
    applies is used. A kind does not apply when, for example, the graph
    has no edges to remove.

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples. It is not changed.
        rng: A random.Random instance.

    Returns:
        A tuple (move, child). move is one of "remove", "add", "change"
        or "flip". child is the new edge list.

    Raises:
        RuntimeError: If no kind applies to the graph.
    """
    moves = [(name, MOVE_FUNCTIONS[name]) for name in kinds]
    rng.shuffle(moves)
    for name, move in moves:
        child = move(n, edges, rng)
        if child is not None:
            return name, child
    raise RuntimeError("no mutation applies to this graph")


def _remove_edge(n, edges, rng):
    """Return a copy without one random edge, or None if there are none.

    Args:
        n: The number of vertices. Not used.
        edges: The edge list.
        rng: A random.Random instance.

    Returns:
        The new edge list, or None.
    """
    if not edges:
        return None
    i = rng.randrange(len(edges))
    return [*edges[:i], *edges[i + 1:]]


def _add_edge(n, edges, rng):
    """Return a copy with one edge added on a random missing pair.

    The new edge's weight is drawn from [W_LOW, W_HIGH].

    Args:
        n: The number of vertices.
        edges: The edge list.
        rng: A random.Random instance.

    Returns:
        The new edge list, or None if every ordered pair already has an
        edge.
    """
    if len(edges) >= n * (n - 1):
        return None
    taken = {(u, v) for u, v, _ in edges}
    while True:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v and (u, v) not in taken:
            break
    w = rng.randint(W_LOW, W_HIGH)
    return [*edges, (u, v, w)]


def _change_weight(n, edges, rng):
    """Return a copy with one random edge given a different weight.

    The new weight is drawn from [W_LOW, W_HIGH] and is never equal to the
    old one.

    Args:
        n: The number of vertices. Not used.
        edges: The edge list.
        rng: A random.Random instance.

    Returns:
        The new edge list, or None if there are no edges.
    """
    if not edges:
        return None
    i = rng.randrange(len(edges))
    u, v, old = edges[i]
    new = old
    while new == old:
        new = rng.randint(W_LOW, W_HIGH)
    return [*edges[:i], (u, v, new), *edges[i + 1:]]


def _flip_sign(n, edges, rng):
    """Return a copy with one random non-zero weight negated.

    Args:
        n: The number of vertices. Not used.
        edges: The edge list.
        rng: A random.Random instance.

    Returns:
        The new edge list, or None if every weight is zero.
    """
    candidates = [i for i, (_, _, w) in enumerate(edges) if w != 0]
    if not candidates:
        return None
    i = rng.choice(candidates)
    u, v, w = edges[i]
    return [*edges[:i], (u, v, -w), *edges[i + 1:]]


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


MOVE_FUNCTIONS = {
    "remove": _remove_edge,
    "add": _add_edge,
    "change": _change_weight,
    "flip": _flip_sign,
}
