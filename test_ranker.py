import csv
import itertools
import os
import unittest

from ranker import chain_examples

FOLDER = "runs/fixm_n32_m64_k8_seed0"
N, M, K, SEED = 32, 64, 8, 0
SAMPLE = 50


class TestChainExamples(unittest.TestCase):
    """Tests for chain_examples in ranker.py."""


    def setUp(self):
        """Skip the tests if the run's log is missing."""
        self.path = os.path.join(FOLDER, "improvements.csv")
        if not os.path.exists(self.path):
            self.skipTest(f"missing {self.path}")
        self.sample = list(
            itertools.islice(
                chain_examples(FOLDER, N, M, K, SEED), SAMPLE
            )
        )

    def test_graph_has_m_edges(self):
        """Every yielded graph keeps the fixed number of edges m."""
        for graph, _, _, _ in self.sample:
            self.assertEqual(len(graph), M)

    def test_gain_is_positive(self):
        """Only improvements are logged, so every gain is above zero."""
        for _, _, _, gain in self.sample:
            self.assertGreater(gain, 0)

    def test_removed_edges_are_in_graph(self):
        """Each removed edge exists in the graph before the edit."""
        for graph, removed, _, _ in self.sample:
            self.assertTrue(set(removed) <= graph)

    def test_added_edges_are_not_in_graph(self):
        """Each added edge is new to the graph before the edit."""
        for graph, _, added, _ in self.sample:
            self.assertFalse(set(added) & graph)

    def test_example_count_matches_log_rows(self):
        """One example is yielded for each row in improvements.csv."""
        with open(self.path, newline="") as f:
            rows = sum(1 for _ in csv.DictReader(f))
        examples = sum(
            1 for _ in chain_examples(FOLDER, N, M, K, SEED)
        )
        self.assertEqual(examples, rows)


if __name__ == "__main__":
    unittest.main()
