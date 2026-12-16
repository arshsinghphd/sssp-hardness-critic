"""Tests for bfd.py.

Run from the repository folder with:

    python -m unittest
"""

import random
import unittest

from bfd import bfd
from graphs import bellman_ford, to_adj


def tightness_edges(k):
    """Return the edges of the Section 6 tightness graph.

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
        dist, work, cycle = bfd(5, to_adj(5, edges), 0)
        self.assertFalse(cycle)
        self.assertEqual(dist, [0, 2, 1, 4, 2])
        self.assertEqual(work["rounds"], 2)

    def test_unreachable_vertex(self):
        """A vertex with no path from s keeps distance infinity."""
        edges = [(0, 1, 3)]
        dist, _, _ = bfd(3, to_adj(3, edges), 0)
        self.assertEqual(dist, [0, 3, float('inf')])

    def test_negative_cycle_reported(self):
        """A reachable negative cycle is flagged, with work returned."""
        edges = [(0, 1, 1), (1, 2, -3), (2, 1, 1)]
        dist, work, cycle = bfd(3, to_adj(3, edges), 0)
        self.assertTrue(cycle)
        self.assertIsNone(dist)
        # Fact 3.1(3): every round still changes a distance, so BFD
        # runs all max(n - 1, 2) rounds.
        self.assertEqual(work["rounds"], 2)
        self.assertGreater(work["updates"], 0)

    def test_unreachable_negative_cycle_ignored(self):
        """A negative cycle not reachable from s is not flagged."""
        edges = [(0, 1, 4), (2, 3, -3), (3, 2, 1)]
        dist, _, cycle = bfd(4, to_adj(4, edges), 0)
        self.assertFalse(cycle)
        self.assertEqual(dist, [0, 4, float('inf'), float('inf')])

    def test_tiny_graphs(self):
        """n = 1 and n = 2 give no false negative cycle."""
        self.assertEqual(bfd(1, [[]], 0)[0], [0])
        self.assertEqual(bfd(2, to_adj(2, [(0, 1, 5)]), 0)[0], [0, 5])
        self.assertEqual(bfd(2, to_adj(2, [(0, 1, -5)]), 0)[0], [0, -5])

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
                dist, _, cycle = bfd(n, to_adj(n, edges), 0)
                self.assertEqual(cycle, expected is None)
                self.assertEqual(dist, expected)

    def test_cycle_uses_every_round(self):
        """A reachable negative cycle forces max(n - 1, 2) rounds."""
        for seed in range(1000):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                n = rng.randint(1, 8)
                m = rng.randint(0, 20)
                edges = [(rng.randrange(n), rng.randrange(n),
                          rng.randint(-5, 10)) for _ in range(m)]
                _, work, cycle = bfd(n, to_adj(n, edges), 0)
                if cycle:
                    self.assertEqual(work["rounds"], max(n - 1, 2))

    def test_paper_tightness_example(self):
        """Section 6 graph needs exactly k + 2 = n - 1 rounds."""
        for k in range(1, 8):
            with self.subTest(k=k):
                n = k + 3
                edges = tightness_edges(k)
                dist, work, cycle = bfd(n, to_adj(n, edges), 0)
                self.assertFalse(cycle)
                self.assertEqual(dist, bellman_ford(n, edges, 0))
                self.assertEqual(dist[k + 2], 1)
                self.assertEqual(work["rounds"], k + 2)


if __name__ == "__main__":
    unittest.main()
