"""Tests for graphs.py.

Run from the repository folder with:

    python -m unittest
"""

import random
import unittest

from graphs import (
    W_MAX, W_MIN, W_POS_MIN, bellman_ford, random_graph, to_adj,
)


def random_request(seed):
    """Return a valid random (n, m, k) for testing.

    A cycle needs n edges when n >= 2. With n = 1 there are no edges.
    """
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    min_m = n if n > 1 else 0
    m = rng.randint(min_m, n * (n - 1))
    k = rng.randint(0, min(m, n * (n - 1) // 2))
    return n, m, k


def generated_graphs(count):
    """Yield (seed, n, m, k, edges) for count random requests.

    Skips the rare requests that raise ValueError because k is close
    to m; that failure is documented in random_graph.
    """
    for seed in range(count):
        n, m, k = random_request(seed)
        try:
            edges = random_graph(n, m, k, seed=seed)
        except ValueError:
            continue
        yield seed, n, m, k, edges


class TestToAdj(unittest.TestCase):
    """Checks for to_adj."""

    def test_isolated_vertex_has_empty_list(self):
        """Every vertex gets an entry, even one with no edges."""
        adj = to_adj(5, [(0, 1, 3), (1, 2, -1)])
        self.assertEqual(adj, [[(1, 3)], [(2, -1)], [], [], []])


class TestRandomGraph(unittest.TestCase):
    """Checks the promises in random_graph's docstring."""

    def test_exact_counts_and_simple(self):
        """Exactly m edges, k negative, no self-loops or repeats."""
        for seed, n, m, k, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                self.assertEqual(len(edges), m)
                self.assertEqual(sum(1 for *_, w in edges if w < 0), k)
                pairs = [(u, v) for u, v, _ in edges]
                self.assertEqual(len(set(pairs)), len(pairs))
                self.assertTrue(all(u != v for u, v in pairs))
                self.assertTrue(all(0 <= u < n and 0 <= v < n
                                    for u, v in pairs))

    def test_no_negative_cycle(self):
        """Bellman-Ford finds no negative cycle reachable from 0."""
        for seed, n, _, _, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                self.assertIsNotNone(bellman_ford(n, edges, 0))

    def test_every_vertex_reachable(self):
        """Every vertex has a finite distance from 0."""
        for seed, n, _, _, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                dist = bellman_ford(n, edges, 0)
                self.assertIsNotNone(dist, "negative cycle found")
                self.assertNotIn(float('inf'), dist)

    def test_negative_weights_in_range(self):
        """Every negative weight lies in [W_MIN, -1]."""
        for seed, _, _, _, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                for *_, w in edges:
                    if w < 0:
                        self.assertGreaterEqual(w, W_MIN)

    def test_no_zero_weights(self):
        """No weight is 0, so every edge has a definite sign."""
        for seed, _, _, _, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                self.assertNotIn(0, [w for *_, w in edges])

    def test_positive_weights_in_range(self):
        """Every positive weight is at least W_POS_MIN.

        Uphill positive weights also stay at most W_MAX. Downhill weights
        may exceed W_MAX only for n > 1001, which these tests never use.
        """
        for seed, _, _, _, edges in generated_graphs(500):
            with self.subTest(seed=seed):
                for *_, w in edges:
                    if w > 0:
                        self.assertGreaterEqual(w, W_POS_MIN)
                        self.assertLessEqual(w, W_MAX)

    def test_minimum_edges_form_a_cycle(self):
        """With m = n and k = 0, every vertex has one in- and one out-edge."""
        for n in range(2, 9):
            with self.subTest(n=n):
                edges = random_graph(n, n, 0, seed=n)
                out_deg = [0] * n
                in_deg = [0] * n
                for u, v, _ in edges:
                    out_deg[u] += 1
                    in_deg[v] += 1
                self.assertEqual(out_deg, [1] * n)
                self.assertEqual(in_deg, [1] * n)

    def test_same_seed_same_graph(self):
        """The same arguments and seed give the same graph."""
        for seed in range(20):
            with self.subTest(seed=seed):
                n, m, k = 15, 40, 10
                self.assertEqual(random_graph(n, m, k, seed=seed),
                                 random_graph(n, m, k, seed=seed))

    def test_tiny_graphs(self):
        """n = 1 and n = 2 work at the edges of the allowed ranges."""
        self.assertEqual(random_graph(1, 0, 0, seed=0), [])
        edges = random_graph(2, 2, 0, seed=0)
        self.assertEqual(sorted((u, v) for u, v, _ in edges),
                         [(0, 1), (1, 0)])
        edges = random_graph(2, 2, 1, seed=0)
        self.assertEqual(sum(1 for *_, w in edges if w < 0), 1)

    def test_impossible_requests_raise(self):
        """Arguments outside the documented bounds raise ValueError."""
        n = 5
        for m, k in [(3, 0),     # m < n, so the cycle cannot close
                     (21, 0),    # m > n(n - 1) = 20
                     (6, 7),     # k > m
                     (15, 11),   # k > n(n - 1)/2 = 10
                     (10, -1)]:  # k < 0
            with self.subTest(m=m, k=k):
                with self.assertRaises(ValueError):
                    random_graph(n, m, k, seed=0)

    def test_two_vertices_need_two_edges(self):
        """With n = 2, a single edge cannot form the required cycle."""
        with self.assertRaises(ValueError):
            random_graph(2, 1, 0, seed=0)


if __name__ == "__main__":
    unittest.main()
