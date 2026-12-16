"""Linear baseline: a single linear score over the candidate features.

Run from the project folder with:

    python baseline.py --epochs 5

The simplest learned model: one weight per candidate feature, no hidden
layer and no graph reader. It is trained with the same loss, sampling and
bands as the other models. If it does no better than random, the learned
models are not finding a usable signal, and the one-line rule is the
only thing in the data that beats random.
"""

import argparse
import random

import torch
from torch import nn

from band_report import band_report, print_report
from edit_only import train_epoch
from models import CAND_DIM, _candidate_features
from train import LEARNING_RATE, evaluate


class LinearBaseline(nn.Module):
    """One linear score over the candidate features."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(CAND_DIM, 1)

    def forward(self, graph, cand):
        """Return one score per candidate.

        Args:
            graph: The GraphInput, used only for its global features.
            cand: The CandInput.

        Returns:
            A tensor of shape (C,).
        """
        return self.linear(_candidate_features(graph, cand)).squeeze(1)


def main():
    """Train the linear baseline, print each epoch, then the band report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = LinearBaseline()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, rng, 0)
        top, baseline = evaluate(model)
        print(f"epoch {epoch}: loss {loss:.4f}  "
              f"top pick improves {top:.3f}  "
              f"random pick improves {baseline:.3f}")

    model.eval()
    print_report(band_report(model, random.Random(0)))


if __name__ == "__main__":
    main()
