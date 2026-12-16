"""Train one supervised reader on the n = 32 candidate sets.

Usage:
    python train.py gnn --epochs 5 --seed 0 --candidates 64

Each epoch streams the training candidate sets (seeds 0 to 2), samples
--candidates children from each, and takes one optimiser step per set. After
each epoch the model is scored on the validation seed (3): the fraction of
sets where the top pick improves the graph, next to the fraction a random
pick would improve. The trained weights are saved to runs/models/.
"""

import argparse
import os
import random

import torch

from models import (
    EdgeRanker,
    make_example,
    pairwise_loss,
    random_relabelling,
    top_is_improving,
)
from ranker_data import (
    TRAIN_N,
    TRAIN_SEEDS,
    VALID_SEEDS,
    iter_split,
    sample_children,
)

CANDIDATES = 64
LEARNING_RATE = 1e-3
MODEL_DIR = "runs/models"


def train_epoch(model, optimizer, rng, reader, candidates=CANDIDATES):
    """Train the model for one pass over the training candidate sets.

    Args:
        model: The EdgeRanker to train.
        optimizer: The torch optimiser holding the model's parameters.
        rng: A random.Random instance for sampling and relabelling.
        reader: The reader name, "gnn", "cnn" or "rnn". The CNN gets a
            random relabelling of the vertices for each set.
        candidates: The number of children sampled from each set.

    Returns:
        The mean loss over the sets.
    """
    model.train()
    total, count = 0.0, 0
    for cset in iter_split(TRAIN_SEEDS, TRAIN_N):
        sampled = sample_children(cset, candidates, rng)
        perm = random_relabelling(TRAIN_N, rng) if reader == "cnn" else None
        graph, cand, gains = make_example(cset, sampled, TRAIN_N, perm)
        scores = model(graph, cand)
        loss = pairwise_loss(scores, gains)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        count += 1
    return total / max(count, 1)


def evaluate(model, candidates=CANDIDATES):
    """Score the model on the validation seed.

    Args:
        model: The EdgeRanker to score.
        candidates: The number of children sampled from each set.

    Returns:
        A tuple (top_rate, random_rate). top_rate is the fraction of sets
        where the top pick improves the graph. random_rate is the expected
        fraction for a random pick, the baseline the model must beat.
    """
    model.eval()
    rng = random.Random(0)
    top_hits = 0.0
    random_hits = 0.0
    sets = 0
    with torch.no_grad():
        for cset in iter_split(VALID_SEEDS, TRAIN_N):
            sampled = sample_children(cset, candidates, rng)
            graph, cand, gains = make_example(cset, sampled, TRAIN_N)
            scores = model(graph, cand)
            top_hits += float(top_is_improving(scores, gains))
            random_hits += float((gains > 0).float().mean())
            sets += 1
    return top_hits / max(sets, 1), random_hits / max(sets, 1)


def main():
    """Parse the arguments, train, report each epoch, and save the model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=["gnn", "cnn", "rnn"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = EdgeRanker(args.reader)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, rng, args.reader,
                           args.candidates)
        top, baseline = evaluate(model, args.candidates)
        print(f"epoch {epoch}: loss {loss:.4f}  "
              f"top pick improves {top:.3f}  "
              f"random pick improves {baseline:.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    suffix = "" if args.candidates == CANDIDATES else f"_c{args.candidates}"
    path = os.path.join(MODEL_DIR,
                        f"{args.reader}_seed{args.seed}{suffix}.pt")
    torch.save(model.state_dict(), path)
    print("saved", path)


if __name__ == "__main__":
    main()
