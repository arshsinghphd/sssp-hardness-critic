"""Train on every child of every training set, with a listwise loss.

Usage:
    python train_full.py gnn --epochs 1 --seed 0

Each training set is scored in full: all of its children go through the
model, with no sampling. The loss is a softmax over the whole set, with the
best child (highest valid gain) as the target. Parents with no valid
child are skipped. Each set is one training step.

Evaluation reports two things on the validation seed:
    full     the top pick over all children of each set, and the true
             fraction of children that improve it (the random pick rate)
    search   the top pick over a random draw of SEARCH_C children, with no
             forced child, which matches what the guided search sees

The saved model is runs/models/<reader>_seed<seed>_full.pt.
"""

import argparse
import os
import random

import torch

from models import EdgeRanker, make_example, random_relabelling
from ranker_data import (
    TRAIN_N,
    TRAIN_SEEDS,
    VALID_SEEDS,
    best_child_index,
    iter_split,
)

LEARNING_RATE = 1e-3
SEARCH_C = 64
MODEL_DIR = "runs/models"


def listwise_loss(scores, target):
    """Return the softmax loss over one whole candidate set.

    The target is the position of the best child (see
    ranker_data.best_child_index). The loss is small when the model gives
    that child the highest score relative to all others in the set.

    Args:
        scores: Float tensor of shape (C,), the model's scores.
        target: Integer index of the best child in the set.

    Returns:
        A scalar tensor: logsumexp(scores) minus the target's score.
    """
    return torch.logsumexp(scores, dim=0) - scores[target]


def train_epoch(model, optimizer, rng, reader):
    """Train once over every training set, one step per set.

    Args:
        model: The EdgeRanker to train.
        optimizer: The torch optimiser holding the model's parameters.
        rng: A random.Random instance, for the CNN's relabelling.
        reader: "gnn", "cnn" or "rnn". The CNN gets a random relabelling.

    Returns:
        The mean loss over the sets.
    """
    model.train()
    total, count = 0.0, 0
    for cset in iter_split(TRAIN_SEEDS, TRAIN_N):
        target = best_child_index(cset)
        if target is None:
            continue
        perm = random_relabelling(TRAIN_N, rng) if reader == "cnn" else None
        graph, cand, _ = make_example(cset, cset.children, TRAIN_N, perm)
        scores = model(graph, cand)
        loss = listwise_loss(scores, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        count += 1
    return total / max(count, 1)


def evaluate(model):
    """Score the model on the validation seed, in full and as a search sees it.

    Args:
        model: The EdgeRanker to score.

    Returns:
        A tuple (full_top, full_random, search_top, search_random), each a
        fraction of validation sets.
    """
    model.eval()
    rng = random.Random(0)
    full_top = full_random = search_top = search_random = 0.0
    sets = 0
    with torch.no_grad():
        for cset in iter_split(VALID_SEEDS, TRAIN_N):
            graph, cand, gains = make_example(cset, cset.children, TRAIN_N)
            scores = model(graph, cand)
            full_top += float(gains[torch.argmax(scores)] > 0)
            full_random += float((gains > 0).float().mean())

            size = min(SEARCH_C, len(cset.children))
            idx = torch.tensor(rng.sample(range(len(cset.children)), size))
            sub_scores, sub_gains = scores[idx], gains[idx]
            search_top += float(sub_gains[torch.argmax(sub_scores)] > 0)
            search_random += float((sub_gains > 0).float().mean())
            sets += 1
    sets = max(sets, 1)
    return (full_top / sets, full_random / sets,
            search_top / sets, search_random / sets)


def main():
    """Parse the arguments, train, report each epoch, and save the model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=["gnn", "cnn", "rnn"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = EdgeRanker(args.reader)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, rng, args.reader)
        full_top, full_rand, search_top, search_rand = evaluate(model)
        print(f"epoch {epoch}: loss {loss:.4f}")
        print(f"  full sets    top {full_top:.3f}  random {full_rand:.4f}")
        print(f"  search C={SEARCH_C}  top {search_top:.3f}  "
              f"random {search_rand:.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR,
                        f"{args.reader}_seed{args.seed}_full.pt")
    torch.save(model.state_dict(), path)
    print("saved", path)


if __name__ == "__main__":
    main()
