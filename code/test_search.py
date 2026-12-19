"""Tests for the moves in search.py.

Run from the repository folder with:

    python -m unittest test_search

The moves follow the rules in search.py's module docstring: an edge is
drawn first, then increase, decrease or flip; weights are never 0; and
the k counter keeps k within DRIFT_CAP of its target.
"""

import random
import unittest

from graphs import random_graph
from search import (
    DECREASE, DRIFT_CAP, FLIP, INCREASE, W_HIGH, W_LOW, W_POS_LOW, Move,
    apply_moves, count_negative, move_options, random_move,
)

WALK_STEPS = 20000


def walk(seed, n=12, m=40, k=10, steps=WALK_STEPS):
    """Yield (before, move, after, k_target) along a random walk of moves.

    Every move is applied, with no scoring, so the walk checks only the
    rules of the moves, not the search.

    Args:
        seed: Seed for the start graph and the moves.
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges in the start graph.
        steps: The number of moves.

    Yields:
        Tuples (before, move, after, k_target).
    """
    rng = random.Random(seed)
    edges = random_graph(n, m, k, seed=seed)
    target = count_negative(edges)
    for _ in range(steps):
        move = random_move(edges, rng, count_negative(edges), target)
        after = apply_moves(edges, [move])
        yield edges, move, after, target
        edges = after


class TestMoveOptions(unittest.TestCase):
    """Checks on which mutations an edge may have."""

    def test_counter_table(self):
        """The flip follows the k counter's table, with target 40."""
        cases = [
            (200, 40, True),    # positive edge, k at target: 41 allowed
            (200, 41, False),   # positive edge, k at target + 1: 42 too far
            (200, 39, True),    # positive edge, k at target - 1: back to 40
            (-75, 40, True),    # negative edge, k at target: 39 allowed
            (-75, 39, False),   # negative edge, k at target - 1: 38 too far
            (-75, 41, True),    # negative edge, k at target + 1: back to 40
        ]
        for w, k_now, flip_allowed in cases:
            with self.subTest(w=w, k=k_now):
                options = move_options(w, k_now, 40)
                self.assertEqual(FLIP in options, flip_allowed)

    def test_range_ends(self):
        """No increase at the top of a range, no decrease at the bottom."""
        self.assertNotIn(INCREASE, move_options(W_HIGH, 40, 40))
        self.assertNotIn(DECREASE, move_options(W_POS_LOW, 40, 40))
        self.assertNotIn(INCREASE, move_options(-1, 40, 40))
        self.assertNotIn(DECREASE, move_options(W_LOW, 40, 40))

    def test_never_empty(self):
        """Every weight has at least one option, whatever k is."""
        for w in list(range(W_LOW, 0)) + list(range(W_POS_LOW, W_HIGH + 1)):
            for k_now in (39, 40, 41):
                self.assertTrue(move_options(w, k_now, 40))


class TestRandomMove(unittest.TestCase):
    """Checks on random_move, along long random walks."""

    def test_weights_never_zero_and_in_range(self):
        """Every weight stays in [W_LOW, -1] or [W_POS_LOW, W_HIGH]."""
        for seed in range(3):
            for _, _, after, _ in walk(seed):
                for *_, w in after:
                    self.assertNotEqual(w, 0)
                    self.assertTrue(W_LOW <= w <= W_HIGH)

    def test_k_stays_within_cap(self):
        """k never moves more than DRIFT_CAP from its target."""
        for seed in range(3):
            for _, _, after, target in walk(seed):
                self.assertLessEqual(abs(count_negative(after) - target),
                                     DRIFT_CAP)

    def test_each_kind_follows_its_rule(self):
        """Increase goes up, decrease goes down, both keep the sign; a
        flip is exactly w -> -w."""
        for seed in range(3):
            for _, move, _, _ in walk(seed):
                if move.kind == INCREASE:
                    self.assertGreater(move.w_new, move.w_old)
                    self.assertEqual(move.w_new < 0, move.w_old < 0)
                elif move.kind == DECREASE:
                    self.assertLess(move.w_new, move.w_old)
                    self.assertEqual(move.w_new < 0, move.w_old < 0)
                else:
                    self.assertEqual(move.kind, FLIP)
                    self.assertEqual(move.w_new, -move.w_old)

    def test_arrows_and_size_kept(self):
        """m and the (u, v) pairs never change; one edge changes."""
        for before, move, after, _ in walk(0, steps=2000):
            self.assertEqual([(u, v) for u, v, _ in before],
                             [(u, v) for u, v, _ in after])
            changed = [i for i, (a, b) in enumerate(zip(before, after))
                       if a != b]
            self.assertEqual(changed, [move.index])

    def test_all_kinds_occur(self):
        """Increase, decrease and flip all happen in a long walk."""
        kinds = {move.kind for _, move, _, _ in walk(0, steps=2000)}
        self.assertEqual(kinds, {INCREASE, DECREASE, FLIP})

    def test_input_is_not_changed(self):
        """random_move leaves the edge list as it was."""
        edges = random_graph(12, 40, 10, seed=0)
        before = list(edges)
        random_move(edges, random.Random(0), 10, 10)
        self.assertEqual(edges, before)

    def test_empty_graph_raises(self):
        """A graph with no edges has nothing to move."""
        with self.assertRaises(ValueError):
            random_move([], random.Random(0), 0, 0)


class TestMove(unittest.TestCase):
    """Checks on Move.dk."""

    def test_dk(self):
        """Only flips change k: +1 to negative, -1 to positive."""
        self.assertEqual(Move(0, 0, 1, 200, -200, FLIP).dk, 1)
        self.assertEqual(Move(0, 0, 1, -75, 75, FLIP).dk, -1)
        self.assertEqual(Move(0, 0, 1, 200, 300, INCREASE).dk, 0)
        self.assertEqual(Move(0, 0, 1, -75, -500, DECREASE).dk, 0)


class TestApplyMoves(unittest.TestCase):
    """Checks on apply_moves."""

    def setUp(self):
        """Make a small graph used by every test."""
        self.edges = [(0, 1, 200), (1, 2, -75), (2, 0, 400)]

    def test_several_moves(self):
        """Several moves on distinct edges are all applied."""
        moves = [Move(0, 0, 1, 200, -200, FLIP),
                 Move(2, 2, 0, 400, 900, INCREASE)]
        self.assertEqual(apply_moves(self.edges, moves),
                         [(0, 1, -200), (1, 2, -75), (2, 0, 900)])

    def test_input_is_not_changed(self):
        """apply_moves returns a copy."""
        before = list(self.edges)
        apply_moves(self.edges, [Move(0, 0, 1, 200, 300, INCREASE)])
        self.assertEqual(self.edges, before)

    def test_two_moves_on_one_edge_raise(self):
        """Two moves on the same edge are refused."""
        moves = [Move(0, 0, 1, 200, 300, INCREASE),
                 Move(0, 0, 1, 200, 100, DECREASE)]
        with self.assertRaises(ValueError):
            apply_moves(self.edges, moves)

    def test_stale_move_raises(self):
        """A move whose w_old does not match the graph is refused."""
        with self.assertRaises(ValueError):
            apply_moves(self.edges, [Move(0, 0, 1, 999, 300, INCREASE)])


if __name__ == "__main__":
    unittest.main()
