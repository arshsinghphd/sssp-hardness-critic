"""Moves and scoring for the hill-climbing searches.

A move changes one edge of the current graph. The edge is drawn first,
uniformly from the m edges, and then one mutation is chosen, with equal
probability, among those that apply to it:

    increase   the weight goes up, keeping its sign
    decrease   the weight goes down, keeping its sign
    flip       w becomes -w: a positive edge turns negative, or a
               negative edge turns positive (the size is kept)

Weights are never 0. Negative weights lie in [W_LOW, -1] and positive
weights in [W_POS_LOW, W_HIGH], so a flip always stays in range.

The k counter (drift cap D = 1). k, the number of negative edges, may be
at most 1 away from its starting value, the target:

    current k        flip to negative    flip to positive
    target - 1       allowed             not allowed
    target           allowed             allowed
    target + 1       not allowed         allowed

If the chosen mutation is impossible (an increase at the top of the
range, or a decrease at the bottom), another is chosen from the options
left for the same edge. At least one of increase and decrease is always
possible, since each range holds 1,000 values.

No edge is added or removed, so m and the arrows never change, and every
vertex stays reachable from vertex 0. A child can be invalid only through
a negative cycle, which BFD detects.

Functions:
    count_negative          the number of negative edges
    move_options            the mutations allowed for one edge
    random_move             draw one move, following the rules above
    apply_moves             apply a list of moves to a graph
    reachable_from_source   check that every vertex is reachable from 0
    measure_graph           run BFD; return score, cycle flag, raw counts
    score_graph             run BFD; return score and cycle flag

The searches themselves are in hill.py.
"""

from dataclasses import dataclass

from bfd import bfd
from graphs import to_adj
from metrics import ram_cost

W_LOW = -1000      # lowest negative weight
W_HIGH = 1000      # highest positive weight
W_POS_LOW = 1      # lowest positive weight; weight 0 is not allowed
DRIFT_CAP = 1      # D: k may be at most this far from the target

INCREASE = "increase"
DECREASE = "decrease"
FLIP = "flip"


@dataclass(frozen=True)
class Move:
    """One change to one edge.

    Attributes:
        index: Position of the edge in the edge list.
        u: Start vertex of the edge.
        v: End vertex of the edge.
        w_old: The weight before the move.
        w_new: The weight after the move.
        kind: INCREASE, DECREASE or FLIP.
    """

    index: int
    u: int
    v: int
    w_old: int
    w_new: int
    kind: str

    @property
    def dk(self):
        """Return the change in k caused by this move: -1, 0 or +1."""
        if self.kind != FLIP:
            return 0
        return 1 if self.w_new < 0 else -1


def count_negative(edges):
    """Return the number of negative edges in a graph.

    Args:
        edges: The edge list, as (u, v, w) triples.

    Returns:
        The count of edges whose weight is below zero.
    """
    return sum(1 for _, _, w in edges if w < 0)


def _range_for(w):
    """Return the (low, high) range of weights with the same sign as w.

    Args:
        w: A weight, never 0.

    Returns:
        (W_LOW, -1) for a negative weight, (W_POS_LOW, W_HIGH) otherwise.
    """
    return (W_LOW, -1) if w < 0 else (W_POS_LOW, W_HIGH)


def move_options(w, k_current, k_target):
    """Return the mutations allowed for an edge of weight w.

    Increase and decrease are listed only if the weight has room to move
    in that direction. The flip is listed only if the k counter allows
    it: the flip must not take k more than DRIFT_CAP away from the target.

    Args:
        w: The edge's current weight, never 0.
        k_current: The number of negative edges in the current graph.
        k_target: The number of negative edges in the start graph.

    Returns:
        A list of mutation names, never empty.
    """
    low, high = _range_for(w)
    options = []
    if w < high:                       # room to go up
        options.append(INCREASE)
    if w > low:                        # room to go down
        options.append(DECREASE)
    # A flip of a positive edge adds a negative (+1); of a negative edge,
    # removes one (-1). Allowed only if the new k stays within the cap.
    k_after = k_current + (1 if w > 0 else -1)
    if abs(k_after - k_target) <= DRIFT_CAP:
        options.append(FLIP)
    return options


def random_move(edges, rng, k_current, k_target):
    """Draw one random move: an edge first, then one of its mutations.

    The edge is chosen uniformly from the m edges. The mutation is chosen
    with equal probability among the options allowed for that edge (see
    move_options). Choosing only among possible options is the same as
    redrawing an impossible one from the options left.

    Args:
        edges: The current edge list, as (u, v, w) triples.
        rng: A random.Random instance.
        k_current: The number of negative edges in the current graph.
        k_target: The number of negative edges in the start graph.

    Returns:
        The Move.

    Raises:
        ValueError: If the graph has no edges.
    """
    if not edges:
        raise ValueError("cannot move an edge in a graph with no edges")
    i = rng.randrange(len(edges))
    u, v, w = edges[i]
    kind = rng.choice(move_options(w, k_current, k_target))
    low, high = _range_for(w)
    if kind == INCREASE:
        w_new = rng.randint(w + 1, high)   # strictly higher, same sign
    elif kind == DECREASE:
        w_new = rng.randint(low, w - 1)    # strictly lower, same sign
    else:
        w_new = -w                         # flip: same size, other sign
    return Move(i, u, v, w, w_new, kind)


def apply_moves(edges, moves):
    """Return a copy of a graph with a list of moves applied.

    The moves must be on distinct edges, and each move's w_old must match
    the graph, so a stale move is never applied by mistake.

    Args:
        edges: The edge list, as (u, v, w) triples. It is not changed.
        moves: A list of Move objects on distinct edges.

    Returns:
        A new edge list of the same length.

    Raises:
        ValueError: If two moves share an edge, or a w_old does not match.
    """
    child = list(edges)
    seen = set()
    for move in moves:
        if move.index in seen:
            raise ValueError(f"two moves on edge {move.index}")
        seen.add(move.index)
        u, v, w = child[move.index]
        if (u, v, w) != (move.u, move.v, move.w_old):
            raise ValueError(f"move on edge {move.index} does not match")
        child[move.index] = (u, v, move.w_new)
    return child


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

    Args:
        n: The number of vertices.
        edges: The edge list, as (u, v, w) triples.

    Returns:
        A tuple (score, has_negative_cycle, work), where score is the
        RAM-model cost (metrics.ram_cost) and work is the dict of seven
        counts returned by bfd.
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
