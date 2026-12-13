"""Tests for grid_fill, the cell helpers and mutate in search.py.

Run with: python -m unittest test_search
"""

import os
import random
import tempfile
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
    all_cells,
    build_elites,
    cell_of,
    checkpoint,
    grid_fill,
    k_bin,
    m_bin,
    make_elite,
    mutate,
    reachable_from_source,
    score_graph,
    search_random,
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


class TestSearch(unittest.TestCase):
    """Tests for the search loop and its helper functions."""

    def setUp(self):
        """Build a small starting grid from the same seed the search uses."""
        self.n = 16
        grid = build_elites(self.n, seed=1)
        self.start = {
            cell: elite for cell, elite in grid.items() if elite is not None
        }

    def test_all_cells_lists_every_cell(self):
        """all_cells has one label for each cell of the grid."""
        self.assertEqual(len(all_cells()), M_BINS * (len(K_EDGES) + 1))

    def test_reachable_when_every_vertex_is_on_a_path(self):
        """A directed cycle through all vertices reaches every vertex."""
        self.assertTrue(
            reachable_from_source(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        )

    def test_unreachable_vertex_is_detected(self):
        """Vertex 2 has no path from vertex 0, so the check fails."""
        self.assertFalse(reachable_from_source(3, [(0, 1, 1)]))

    def test_cell_of_with_a_negative_edge(self):
        """One negative edge in a 4-vertex graph gives cell (0, 14)."""
        edges = [(0, 1, 1), (1, 2, -1), (2, 3, 1), (3, 0, 1)]
        self.assertEqual(cell_of(4, edges), (0, 14))

    def test_cell_of_with_no_negative_edges(self):
        """A graph with no negative edge lands in the zero-k column."""
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]
        self.assertEqual(cell_of(4, edges), (0, None))

    def test_make_elite_records_its_fields(self):
        """The elite record holds the graph's counts and its score."""
        edges = [(0, 1, 1), (1, 2, -1), (2, 0, 1)]
        self.assertEqual(
            make_elite(3, edges, 42, seed=9),
            {"n": 3, "m": 3, "k": 1, "score": 42, "seed": 9, "edges": edges},
        )

    def test_checkpoint_writes_both_files(self):
        """A checkpoint writes the grid JSON and the CSV summary."""
        with tempfile.TemporaryDirectory() as folder:
            checkpoint({}, folder)
            self.assertTrue(os.path.exists(os.path.join(folder, "grid.json")))
            self.assertTrue(
                os.path.exists(os.path.join(folder, "grid_summary.csv"))
            )

    def test_search_needs_a_starting_grid(self):
        """An empty starting grid is an error, not an endless loop."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                search_random(self.n, 1, 10, {}, folder)

    def test_search_keeps_only_valid_elites(self):
        """Each elite sits in its own cell, reaches all vertices, and is valid."""
        with tempfile.TemporaryDirectory() as folder:
            elites = search_random(self.n, 1, 50, self.start, folder)
        for cell, elite in elites.items():
            edges = elite["edges"]
            self.assertEqual(cell_of(self.n, edges), cell)
            self.assertTrue(reachable_from_source(self.n, edges))
            score, has_negative_cycle = score_graph(self.n, edges)
            self.assertFalse(has_negative_cycle)
            self.assertEqual(score, elite["score"])

    def test_search_never_lowers_a_start_score(self):
        """A cell's elite keeps a score at least as high as its start."""
        with tempfile.TemporaryDirectory() as folder:
            elites = search_random(self.n, 1, 50, self.start, folder)
        for cell, start_elite in self.start.items():
            self.assertGreaterEqual(
                elites[cell]["score"], start_elite["score"]
            )

    def test_same_seed_gives_same_search(self):
        """The same seed and budget give the same final elites."""
        with tempfile.TemporaryDirectory() as folder:
            first = search_random(self.n, 1, 30, self.start, folder)
            second = search_random(self.n, 1, 30, self.start, folder)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
