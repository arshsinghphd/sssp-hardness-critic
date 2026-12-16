"""Tests for change_weight in search.py.

Run from the repository folder with:

    python -m unittest test_search
"""

import random
import unittest

from search import W_HIGH, W_LOW, change_weight


def random_graph_edges(rng):
    """Return a small random edge list with some negative weights.

    The pairs are distinct, and each weight is drawn from the full range, so
    both signs and zero occur.
    """
    n = rng.randint(3, 8)
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
    chosen = rng.sample(pairs, rng.randint(n, min(len(pairs), 3 * n)))
    return n, [(u, v, rng.randint(W_LOW, W_HIGH)) for u, v in chosen]


class TestChangeWeight(unittest.TestCase):
    """Checks on the single move used by the search."""

    def test_structure_is_kept(self):
        """Edge count, vertex pairs and negative count do not change."""
        for seed in range(300):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                n, edges = random_graph_edges(rng)
                child = change_weight(n, edges, rng)
                self.assertEqual(len(child), len(edges))
                self.assertEqual([(u, v) for u, v, _ in child],
                                 [(u, v) for u, v, _ in edges])
                self.assertEqual(sum(w < 0 for *_, w in child),
                                 sum(w < 0 for *_, w in edges))

    def test_exactly_one_weight_changes_and_it_differs(self):
        """One edge changes, its new weight differs, and the rest are equal."""
        for seed in range(300):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                n, edges = random_graph_edges(rng)
                child = change_weight(n, edges, rng)
                changed = [i for i, (a, b) in enumerate(zip(edges, child))
                           if a != b]
                self.assertEqual(len(changed), 1)
                i = changed[0]
                self.assertNotEqual(edges[i][2], child[i][2])

    def test_sign_kept_and_range_respected(self):
        """A negative weight stays negative in [W_LOW, -1]; a non-negative
        weight stays non-negative in [0, W_HIGH]."""
        for seed in range(300):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                n, edges = random_graph_edges(rng)
                child = change_weight(n, edges, rng)
                for old, new in zip(edges, child):
                    if old == new:
                        continue
                    w_old, w_new = old[2], new[2]
                    if w_old < 0:
                        self.assertTrue(W_LOW <= w_new <= -1)
                    else:
                        self.assertTrue(0 <= w_new <= W_HIGH)

    def test_input_is_not_changed(self):
        """The edge list passed in is left as it was."""
        rng = random.Random(0)
        n, edges = random_graph_edges(rng)
        before = list(edges)
        change_weight(n, edges, rng)
        self.assertEqual(edges, before)

    def test_empty_graph_raises(self):
        """A graph with no edges has nothing to change."""
        with self.assertRaises(ValueError):
            change_weight(3, [], random.Random(0))


if __name__ == "__main__":
    unittest.main()
