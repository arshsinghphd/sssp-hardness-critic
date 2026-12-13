"""Mutation moves for the MAP-Elites search.

A mutation changes one edge of a copy of a directed, weighted graph.
The mutation function performs the change only. The caller decides
validity. A child is valid when:

Rule 1: every vertex is reachable from vertex 0.
Rule 2: in the no-negative-cycle half of the grid, the child contains
        no directed cycle of negative total weight. The other half
        permits negative cycles, so Rule 2 does not apply there.

The caller runs BFD on the child. A child that violates a rule is
discarded, and the search draws another mutation.

Each move changes reachability and cycle totals in a restricted way:

    Move                        Rule 1      Rule 2
    --------------------------  ----------  ----------
    Remove an edge              may fail    cannot fail
    Add an edge                 cannot fail may fail
    Lower a weight              cannot fail may fail
    Raise a weight              cannot fail cannot fail
    Flip positive to negative   cannot fail may fail
    Flip negative to positive   cannot fail cannot fail

"May fail" marks the checks that the caller must run.

Justification:

1. Reachability depends only on the edge set, not on weights. Removing
   an edge can destroy the only path to some vertex, so it is the only
   move that can break Rule 1. Adding an edge never removes a path.
2. A cycle's total is the sum of its edge weights. Removing an edge
   deletes every cycle through it and creates none, so it cannot create
   a negative cycle. Raising a weight increases the total of every
   cycle through that edge and leaves the others unchanged, so it
   cannot create one. Adding an edge or lowering a weight can decrease
   some cycle total below zero, so it may create a negative cycle.
3. A flip changes one weight, lower or raise, so the two cases above
   apply.
"""

import math

from graphs import random_graph

K_MIN = 1    # smallest k >= 1 that falls in a doubling bin;
             # k = 0 has its own bin.
N_MAX = 512  # largest size; sets the lowest k/n bin edge, K_MIN / N_MAX
M_TOP = 5    # index of the top m/n bin, [32, inf); fixed, not derived from n
M_BINS = M_TOP + 1
K_TOP = 4    # index of the top k/n bin; placeholder until decided


def m_bin(n, m):
    """Return the doubling bin of m/n: 0 for [1, 2), 1 for [2, 4), ..."""
    index = int(math.floor(math.log2(m / n)))  # m >= n, so m/n >= 1
    return min(index, M_TOP)  # M_TOP is the top bin, [32, inf)


def k_bin(n, k):
    """Return None for k = 0; otherwise the doubling bin of k/n."""
    if k == 0:
        return None  # the zero bin: distinct from every doubling bin
    # starts at K_MIN / N_MAX
    return int(math.floor(math.log2(k * N_MAX / (n * K_MIN))))


def grid_fill(n, seed):
    """Fill the grid with one starting graph per cell.

    For each cell, call random_graph with that cell's m and k, using the
    same n for every cell. Store the result under the cell label. A cell
    whose request is impossible is stored as None, so it stays empty.

    Args:
        n: The number of vertices. Every cell in this grid uses it.
        seed: The seed for the random generator, so the same seed gives
            the same grid.

    Returns:
        A dict. Each key is a cell label (m bin, k bin), with k bin None
        for the zero-k cells. Each value is the graph for that cell, or
        None if the cell is empty.
    """
    grid = {}
    for m_index in range(M_BINS):
        m = n * 2 ** m_index  # the smallest m in this m/n bin
        for k_index in [None, *range(0, K_TOP + 1)]:
            cell = (m_index, k_index)
            if k_index is None:
                k = 0
            else:
                # the smallest whole k whose k/n falls in this bin
                k = math.ceil(2 ** k_index * n * K_MIN / N_MAX)
                if k_bin(n, k) != k_index:
                    grid[cell] = None  # no whole k fits this bin for this n
                    continue
            if k > m:
                grid[cell] = None  # impossible: more negative edges than edges
                continue
            try:
                grid[cell] = random_graph(n, m, k, seed=seed)
            except ValueError:
                grid[cell] = None  # safety net for any other impossible request
    return grid
