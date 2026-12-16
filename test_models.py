"""Diagnostic tests for models.py on the real n = 32 data.

Run from the project folder with:

    python -m unittest test_models

Oracle test: scoring each child by its true gain must always pick an
improving child when one exists. If it fails, the evaluation code is wrong.

Overfit test: a small training set must be learned. If the loss cannot fall
on 20 sets, the training step or the loss is broken.
"""

import itertools
import os
import random
import unittest

import torch

from models import EdgeRanker, make_example, pairwise_loss, top_is_improving
from ranker_data import TRAIN_N, TRAIN_SEEDS, VALID_SEEDS, iter_split
from ranker_data import sample_children

CANDIDATES = 64
ORACLE_SETS = 200
OVERFIT_SETS = 20
OVERFIT_STEPS = 200
DATA_DIR = "runs"


def have_data():
    """Return True if the n = 32 training folders exist."""
    return os.path.isdir(DATA_DIR) and any(
        name.startswith("run_n32_") for name in os.listdir(DATA_DIR))


@unittest.skipUnless(have_data(), "no n = 32 runs found")
class TestOracle(unittest.TestCase):
    """Evaluation code must pick an improving child when one exists."""

    def test_true_gain_always_picks_an_improver(self):
        """Scoring children by their true gain agrees with the rule."""
        rng = random.Random(0)
        sets = itertools.islice(iter_split(VALID_SEEDS, TRAIN_N),
                                ORACLE_SETS)
        for index, cset in enumerate(sets):
            with self.subTest(set=index):
                sampled = sample_children(cset, CANDIDATES, rng)
                _, _, gains = make_example(cset, sampled, TRAIN_N)
                has_improver = bool((gains > 0).any())
                picked = top_is_improving(gains, gains)
                self.assertEqual(picked, has_improver)


@unittest.skipUnless(have_data(), "no n = 32 runs found")
class TestOverfit(unittest.TestCase):
    """The model must be able to fit a few training sets."""

    def test_loss_falls_on_a_small_training_set(self):
        """Loss drops below 30% of its starting value on 20 sets."""
        torch.manual_seed(0)
        rng = random.Random(0)
        examples = []
        for cset in itertools.islice(iter_split(TRAIN_SEEDS, TRAIN_N),
                                     OVERFIT_SETS):
            sampled = sample_children(cset, CANDIDATES, rng)
            graph, cand, gains = make_example(cset, sampled, TRAIN_N)
            if bool((gains > float("-inf")).sum() >= 2):
                examples.append((graph, cand, gains))
        model = EdgeRanker("gnn")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(OVERFIT_STEPS):
            epoch = 0.0
            for graph, cand, gains in examples:
                loss = pairwise_loss(model(graph, cand), gains)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch += loss.item()
            losses.append(epoch / len(examples))
        self.assertLess(losses[-1], 0.3 * losses[0])


if __name__ == "__main__":
    unittest.main()
