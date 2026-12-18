"""Edit-only control: a model that sees the edit's numbers, not the graph.

Run from the project folder with:

    python edit_only.py --epochs 5                 (all training sets)
    python edit_only.py --epochs 20 --min-size 640 (only large families)

--min-size trains only on candidate sets with more children than the
given number, so the model learns from the families the search faces.

The model scores each candidate from its four edit features alone
(old and new weight, the change, and a negative flag), with no graph reader.
It is trained and evaluated exactly like the graph models, using the same
loss, sampling and bands. If it matches the toward_zero rule, the signal is
in the edit alone, and a graph reader is adding noise rather than information.
If it stays near random, the rule's signal is not being learned from the
edit either.
"""

import argparse
import random

import torch
from torch import nn

from band_report import band_report, print_report
from models import (
    CAND_DIM,
    HEAD_HIDDEN,
    _candidate_features,
    make_example,
    pairwise_loss,
)
from ranker_data import TRAIN_N, TRAIN_SEEDS, iter_split, sample_children
from train import CANDIDATES, LEARNING_RATE, evaluate


class EditOnlyRanker(nn.Module):
    """A scoring head over the four edit features, with no graph reader."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(CAND_DIM, HEAD_HIDDEN), nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(self, graph, cand):
        """Return one score per candidate, from the edit features only.

        Args:
            graph: The GraphInput, used only for its global features.
            cand: The CandInput.

        Returns:
            A tensor of shape (C,).
        """
        return self.head(_candidate_features(graph, cand)).squeeze(1)


def train_epoch(model, optimizer, rng, min_size):
    """Train once over the training sets larger than min_size.

    Args:
        model: The EditOnlyRanker to train.
        optimizer: The torch optimiser holding the model's parameters.
        rng: A random.Random instance for sampling.
        min_size: Skip candidate sets with this many children or fewer.

    Returns:
        The mean loss over the sets used, or 0.0 if none were used.
    """
    model.train()
    total, count = 0.0, 0
    for cset in iter_split(TRAIN_SEEDS, TRAIN_N):
        if len(cset.children) <= min_size:
            continue
        sampled = sample_children(cset, CANDIDATES, rng)
        graph, cand, gains = make_example(cset, sampled, TRAIN_N)
        loss = pairwise_loss(model(graph, cand), gains)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        count += 1
    return total / max(count, 1)


def main():
    """Train the edit-only model, print each epoch, then the band report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-size", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = EditOnlyRanker()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, rng, args.min_size)
        top, baseline = evaluate(model)
        print(f"epoch {epoch}: loss {loss:.4f}  "
              f"top pick improves {top:.3f}  "
              f"random pick improves {baseline:.3f}")

    model.eval()
    print_report(band_report(model, random.Random(0)))


if __name__ == "__main__":
    main()
