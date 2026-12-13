"""Tests for grid_fill, the cell helpers and mutate in search.py.

Run with: python -m unittest test_search
"""

import random
import unittest

from graphs import random_graph
from search import (
    K_EDGES,
    M_BINS,
    W_HIGH,
    W_LOW,
    _add_edge,
    _change_weight,
    _flip_sign,
    _remove_edge,
    grid_fill,
    k_bin,
    m_bin,
    mutate,
)


class TestGridFill(unittest.TestCase):
    """Tests for grid_fill and the cell helpers."""

    def test_grid_has_every_cell(self):
        """Every m row has the zero-k column plus one column per k edge."""
        grid = grid_fill(32, seed=7)
        self.assertEqual(len(grid), M_BINS * (len(K_EDGES) + 1))

    def test_same_seed_gives_same_grid(self):
        """The same seed gives the same grid."""
        self.assertEqual(grid_fill(32, seed=7), grid_fill(32, seed=7))

    def test_stored_graphs_match_their_labels(self):
        """Each stored graph's m and k fall in the bins of its cell label."""
        n = 64
        grid = grid_fill(n, seed=1)
        for (m_index, k_index), edges in grid.items():
            if edges is None:
                continue
            m = len(edges)
            k = sum(1 for _, _, w in edges if w < 0)
            self.assertEqual(m_bin(n, m), m_index)
            self.assertEqual(k_bin(n, k), k_index)

    def test_bin_zero_is_empty_for_n_32(self):
        """For n = 32, the first k column needs k/n in [1/512, 3/1024)."""
        grid = grid_fill(32, seed=1)
        for m_index in range(M_BINS):
            self.assertIsNone(grid[(m_index, 0)])

    def test_top_m_bin_is_capped(self):
        """Ratios far above the last m edge still land in the top m bin."""
        self.assertEqual(m_bin(32, 32 * 1000), M_BINS - 1)

    def test_k_bin_known_values(self):
        """k_bin matches the values worked out by hand."""
        self.assertEqual(k_bin(512, 1), 0)
        self.assertEqual(k_bin(32, 1), 8)
        self.assertIsNone(k_bin(512, 0))


class TestMutate(unittest.TestCase):
    """Tests for mutate and its four helper moves."""

    def test_mutate_leaves_input_unchanged(self):
        """mutate returns a new list and does not change the input."""
        edges = random_graph(8, 16, 4, seed=1)
        before = list(edges)
        mutate(8, edges, random.Random(0))
        self.assertEqual(edges, before)

    def test_child_differs_by_one_change(self):
        """A child is its parent with one edge removed, added or changed."""
        edges = random_graph(8, 16, 4, seed=1)
        for seed in range(200):
            child = mutate(8, edges, random.Random(seed))
            if len(child) == len(edges) - 1:
                self.assertTrue(set(child) <= set(edges))
            elif len(child) == len(edges) + 1:
                self.assertTrue(set(edges) <= set(child))
            else:
                self.assertEqual(len(child), len(edges))
                changed = [
                    i for i, (a, b) in enumerate(zip(edges, child)) if a != b
                ]
                self.assertEqual(len(changed), 1)
                i = changed[0]
                self.assertEqual(edges[i][:2], child[i][:2])

    def test_child_is_still_a_simple_graph(self):
        """No child has a self-loop or a repeated vertex pair."""
        edges = random_graph(8, 16, 4, seed=1)
        for seed in range(200):
            child = mutate(8, edges, random.Random(seed))
            pairs = [(u, v) for u, v, _ in child]
            self.assertTrue(all(u != v for u, v in pairs))
            self.assertEqual(len(pairs), len(set(pairs)))

    def test_same_seed_gives_same_child(self):
        """The same random generator state gives the same child."""
        edges = random_graph(8, 16, 4, seed=1)
        self.assertEqual(
            mutate(8, edges, random.Random(5)),
            mutate(8, edges, random.Random(5)),
        )

    def test_new_weights_are_in_range(self):
        """Weights written by a mutation stay between W_LOW and W_HIGH."""
        rng = random.Random(0)
        for _ in range(200):
            changed = _change_weight(4, [(0, 1, 0)], rng)
            self.assertTrue(W_LOW <= changed[0][2] <= W_HIGH)
            self.assertNotEqual(changed[0][2], 0)
            added = _add_edge(4, [(0, 1, 0)], rng)
            self.assertTrue(W_LOW <= added[-1][2] <= W_HIGH)

    def test_flip_sign_negates_one_nonzero_weight(self):
        """The non-zero weight is negated and the zero weight is kept."""
        child = _flip_sign(4, [(0, 1, 5), (1, 2, 0)], random.Random(0))
        self.assertEqual(child, [(0, 1, -5), (1, 2, 0)])

    def test_flip_sign_returns_none_when_all_weights_are_zero(self):
        """A graph with only zero weights has no sign to flip."""
        self.assertIsNone(_flip_sign(4, [(0, 1, 0)], random.Random(0)))

    def test_remove_edge_returns_none_for_empty_graph(self):
        """There is no edge to remove from an empty graph."""
        self.assertIsNone(_remove_edge(4, [], random.Random(0)))

    def test_add_edge_returns_none_for_full_graph(self):
        """A graph with every ordered pair already has no room for an edge."""
        full = [(u, v, 1) for u in range(3) for v in range(3) if u != v]
        self.assertIsNone(_add_edge(3, full, random.Random(0)))

    def test_mutate_on_empty_graph_adds_an_edge(self):
        """Adding is the only kind that applies to an empty graph."""
        child = mutate(4, [], random.Random(0))
        self.assertEqual(len(child), 1)

    def test_mutate_on_full_zero_graph_removes_or_changes(self):
        """Only removing or changing a weight applies to a full zero graph."""
        full = [(u, v, 0) for u in range(3) for v in range(3) if u != v]
        for seed in range(50):
            child = mutate(3, full, random.Random(seed))
            self.assertIn(len(child), (5, 6))


if __name__ == "__main__":
    unittest.main()
