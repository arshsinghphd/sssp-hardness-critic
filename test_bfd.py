"""Tests for bfd.py.

Run from the repository folder with:

    python -m unittest
"""

import random
import unittest

from bfd import NegativeCycleError, bfd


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


def to_adj(n, edges):
    """Build an adjacency list from (u, v, w) triples."""
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    return adj


def tightness_edges(k):
    """Return the edges of the Section 6 tightness graph.

    Dinitz and Itzhak (2017), Section 6, Fig. 2. Vertices: s = 0,
    v_0, ..., v_k = 1, ..., k + 1, and the target v = k + 2.

    The weights are reconstructed from the paper's text, not read off
    the figure: after scanning s, d(v_i) = 2k - i, so c(s, v_i) =
    2k - i; each scan of v_(i-1) lowers d(v_i), giving negative path
    edges of weight -2; and the path to v costs 1, so c(v_k, v) = 1.
    Compare with Fig. 2 before relying on it.
    """
    v = k + 2
    edges = [(0, 1 + i, 2 * k - i) for i in range(k + 1)]
    edges += [(i, i + 1, -2) for i in range(1, k + 1)]
    edges.append((k + 1, v, 1))
    return edges


class TestBFD(unittest.TestCase):
    """Correctness and round-count checks for bfd."""

    def test_readme_example(self):
        """Distances and rounds on the README's worked example."""
        edges = [(0, 1, 2), (1, 2, -1), (2, 3, 3), (3, 4, -2),
                 (0, 4, 10)]
        dist, work = bfd(5, to_adj(5, edges), 0)
        self.assertEqual(dist, [0, 2, 1, 4, 2])
        self.assertEqual(work["rounds"], 2)

    def test_unreachable_vertex(self):
        """A vertex with no path from s keeps distance infinity."""
        edges = [(0, 1, 3)]
        dist, _ = bfd(3, to_adj(3, edges), 0)
        self.assertEqual(dist, [0, 3, float('inf')])

    def test_negative_cycle_raises(self):
        """A negative cycle reachable from s raises the error."""
        edges = [(0, 1, 1), (1, 2, -3), (2, 1, 1)]
        with self.assertRaises(NegativeCycleError):
            bfd(3, to_adj(3, edges), 0)

    def test_unreachable_negative_cycle_ignored(self):
        """A negative cycle not reachable from s raises nothing."""
        edges = [(0, 1, 4), (2, 3, -3), (3, 2, 1)]
        dist, _ = bfd(4, to_adj(4, edges), 0)
        self.assertEqual(dist, [0, 4, float('inf'), float('inf')])

    def test_tiny_graphs(self):
        """n = 1 and n = 2 give no false negative cycle."""
        dist, _ = bfd(1, [[]], 0)
        self.assertEqual(dist, [0])
        dist, _ = bfd(2, to_adj(2, [(0, 1, 5)]), 0)
        self.assertEqual(dist, [0, 5])
        dist, _ = bfd(2, to_adj(2, [(0, 1, -5)]), 0)
        self.assertEqual(dist, [0, -5])

    def test_matches_bellman_ford(self):
        """Same answer as Bellman-Ford on many random graphs."""
        for seed in range(1000):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                n = rng.randint(1, 8)
                m = rng.randint(0, 20)
                edges = [(rng.randrange(n), rng.randrange(n),
                          rng.randint(-5, 10)) for _ in range(m)]
                expected = bellman_ford(n, edges, 0)
                if expected is None:
                    with self.assertRaises(NegativeCycleError):
                        bfd(n, to_adj(n, edges), 0)
                else:
                    dist, _ = bfd(n, to_adj(n, edges), 0)
                    self.assertEqual(dist, expected)

    def test_paper_tightness_example(self):
        """Section 6 graph needs exactly k + 2 = n - 1 rounds."""
        for k in range(1, 8):
            with self.subTest(k=k):
                n = k + 3
                edges = tightness_edges(k)
                dist, work = bfd(n, to_adj(n, edges), 0)
                self.assertEqual(dist, bellman_ford(n, edges, 0))
                self.assertEqual(dist[k + 2], 1)
                self.assertEqual(work["rounds"], k + 2)


if __name__ == "__main__":
    unittest.main()
