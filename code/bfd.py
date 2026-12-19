"""Hybrid Bellman-Ford-Dijkstra (BFD) shortest-path algorithm.

Implements BFD as defined by Dinitz and Itzhak, "Hybrid
Bellman-Ford-Dijkstra algorithm," Journal of Discrete Algorithms 42
(2017), 35-44, Section 2. BFD solves single-source shortest paths in
a directed graph whose edge weights may be negative.

The module also counts the work BFD performs, which serves as the
difficulty score for the adversarial graph search in this project.

Rounds: BFD works in rounds. Each round is one Dijkstra scan that
starts from the tentative distances left by the previous round
instead of resetting them.

Early exit: BFD stops after the first round that changes no
distance.

Negative cycle: if the last allowed round, max(n - 1, 2), still
changes a distance, a negative cycle is reachable from the source.
The paper's cap is n - 1; the minimum of 2 covers graphs with fewer
than 3 vertices. Reporting the cycle is a valid answer to SSSP, so
bfd returns it as a flag, together with the work done, rather than
raising an error.
"""

import heapq


def bfd(n, adj, s):
    """Compute shortest distances from s with BFD, counting its work.

    Follows Bellman-Ford-Dijkstra in Dinitz and Itzhak (2017),
    Section 2, with the skip of Section 4, part 2.

    Args:
        n: Number of vertices, labeled 0 to n - 1.
        adj: Adjacency list; adj[u] holds u's outgoing edges as
            (v, w) pairs, where w is the weight of edge (u, v).
        s: Source vertex.

    Returns:
        A triple (dist, work, has_negative_cycle).
        dist: list where dist[v] is the shortest distance from s to
            v, or float('inf') if v is unreachable; None if a
            negative cycle is reachable from s, since distances are
            then undefined.
        work: dict of operation counts, returned in both cases:
            "rounds": number of rounds (Dijkstra_scan calls) run.
            "scans": number of times a vertex's outgoing edges were
                processed.
            "relaxations": number of edges (u, v) checked for whether
                they lower the tentative distance d(v).
            "updates": number of relaxations that lowered d(v).
            "heapified": number of entries placed in the heap by
                heapify at the start of each round.
            "pops": number of heap pops, including outdated entries
                that are popped and skipped.
            "pushes": number of heap pushes during rounds.
        has_negative_cycle: True if a negative cycle is reachable
            from s, detected when the last allowed round still
            changes a distance; False otherwise.

    Runs at most max(n - 1, 2) rounds. The paper's cap of n - 1
    assumes n >= 3; with fewer vertices it would stop before the
    confirming round and report a false negative cycle.

    Within a round, a vertex is scanned at most once, even if its
    distance drops after it was scanned. A vertex is skipped if its
    distance has not changed since its last scan; a vertex never
    scanned before counts as changed. Skipping does not change any
    round's distances, so "rounds" and the bound of Theorem 3.4 are
    unaffected. Ties between equal distances are broken by smaller
    vertex index, so repeated runs on the same graph give identical
    counts.
    """
    # initialization
    d = [float('inf')] * n
    last = [None] * n
    d[s] = 0
    work = {"rounds": 0, "scans": 0, "relaxations": 0, "updates": 0,
            "heapified": 0, "pops": 0, "pushes": 0}

    # rounds
    i = 0
    changed = True
    max_rounds = max(n - 1, 2)  # paper's cap assumes n >= 3
    while changed and i < max_rounds:
        i = i + 1
        changed = _dijkstra_scan(n, adj, d, last, work)

    # A negative cycle is reachable from s: distances are undefined,
    # but the work done is still a valid score.
    if changed:
        return None, work, True
    return d, work, False


def _dijkstra_scan(n, adj, d, last, work):
    """Run one BFD round: a Dijkstra scan from the current distances.

    Follows Dijkstra_scan in Dinitz and Itzhak (2017), Section 2,
    with the skip of Section 4, part 2. The scan starts from the
    tentative distances in d without resetting them, so it can lower
    distances that earlier rounds left too high.

    Args:
        n: Number of vertices, labeled 0 to n - 1.
        adj: Adjacency list; adj[u] holds u's outgoing edges as
            (v, w) pairs, where w is the weight of edge (u, v).
        d: Tentative distances, indexed by vertex. Updated in place.
        last: For each vertex, d[v] at its last scan, or None if
            never scanned. Updated in place.
        work: Operation counts, as described in bfd. Updated in
            place.

    Returns:
        True if this round lowered any distance, False otherwise.

    Each vertex is taken at most once in the round, in order of
    increasing d, with ties broken by smaller vertex index. A taken
    vertex whose distance has not changed since its last scan is not
    scanned. If a relaxation lowers d[v] after v was taken, v waits
    for the next round.
    """

    # initialize
    work["rounds"] += 1
    changed = False
    S = set()

    # create a min-heap H
    H = []
    for v in range(n):
        if d[v] < float('inf'):
            H.append((d[v], v))
    heapq.heapify(H)
    work["heapified"] += len(H)

    # scanning
    while H:
        dv, u = heapq.heappop(H)
        work["pops"] += 1  # counted before the skip: every pop costs
        if u in S or dv != d[u]:  # outdated entry, skip
            continue
        S.add(u)
        if last[u] == d[u]:  # d[u] unchanged, skip
            continue
        last[u] = d[u]
        work["scans"] += 1

        for v, w in adj[u]:  # relax each edge out of u
            work["relaxations"] += 1
            if d[u] + w < d[v]:
                d[v] = d[u] + w
                work["updates"] += 1
                changed = True
                if v not in S:
                    heapq.heappush(H, (d[v], v))
                    work["pushes"] += 1

    return changed
