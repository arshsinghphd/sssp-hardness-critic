"""Work metrics computed from bfd's operation counts.

bfd in bfd.py returns raw counts (rounds, scans, relaxations,
updates, heapified, pops, pushes). The functions here turn those
counts into single numbers for comparing graphs. The search
optimizes ram_cost; the others allow comparison with metrics used
in other papers.

Functions:
    ram_cost  RAM-model cost of one bfd run
"""

import math


def ram_cost(n, work):
    """Return the RAM-model cost of one bfd run.

    Each basic step costs 1 (the RAM model, CLRS Section 2.2):

        cost = relaxations + (pops + pushes) * ceil(log2 n)
               + heapified + rounds

    A heap pop or push is charged ceil(log2 n), the cost for a heap
    holding all n vertices. The real heap is usually smaller, so this
    is an upper bound, which is what makes the model pessimistic.
    Building the heap costs about one step per entry (CLRS Section
    6.3), so heapified entries are charged 1 each. The charge per
    heap operation is at least 1, so heap work is never free, even
    for n = 1.
    """
    log_n = max(1, math.ceil(math.log2(n)))
    return (work["relaxations"]
            + (work["pops"] + work["pushes"]) * log_n
            + work["heapified"]
            + work["rounds"])
