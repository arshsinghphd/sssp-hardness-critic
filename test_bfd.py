"""Tests for bfd.py.

Run from the repository folder with:

    python -m unittest
"""

import random
import unittest

from bfd import NegativeCycleError, bfd
from graphs import to_adj, bellman_ford


def tightness_edges(k):
    """Returns the edges of the Section 6 tightness graph.

    Dinitz and Itzhak (2017), Section 6, Fig. 2. Vertices: s = 0,
    path vertices v_i = i + 1 for i = 0, ..., k, and target
    v = k + 2. Weights as in Fig. 2: c(s, v_i) = 2k - i,
    c(v_(i-1), v_i) = -2, and c(v_k, v) = 1.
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
