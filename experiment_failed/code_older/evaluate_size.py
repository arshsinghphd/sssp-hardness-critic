"""Evaluate a trained model on the test baselines at another size.

Usage:
    python evaluate_size.py gnn runs/models/gnn_seed0_full.pt --n 64

The model is trained on n = 32 only. This applies it, unchanged, to the
unguided baseline logs at n = 64 (or 128). Those logs are test data: they
are never used for training or model choice, so this is a size-transfer
check, not a training step.

Reports the same two views as train_full.py, on the baseline seeds (0 and 1):
    full     the top pick over all children of each parent
    search   the top pick over a random draw of 64 children, no forced child
"""

import argparse
import random

import torch

from models import EdgeRanker, make_example
from ranker_data import TRAIN_N, VALID_SEEDS, iter_split

BASELINE_SEEDS = (0, 1)
SEARCH_C = 64


def seeds_for(n):
    """Return the seeds to evaluate at size n.

    At the training size the held-out validation seed is used, since seeds
    0 to 2 were trained on. At larger sizes the test baseline seeds are used.

    Args:
        n: The number of vertices.

    Returns:
        A tuple of seeds.
    """
    return VALID_SEEDS if n == TRAIN_N else BASELINE_SEEDS


def evaluate_size(model, n):
    """Score the model on every baseline parent at size n.

    Args:
        model: The trained EdgeRanker, in evaluation mode.
        n: The number of vertices of the baseline runs.

    Returns:
        A tuple (full_top, full_random, search_top, search_random), each a
        fraction of parents, or None if no baseline runs were found.
    """
    rng = random.Random(0)
    full_top = full_random = search_top = search_random = 0.0
    parents = 0
    with torch.no_grad():
        for cset in iter_split(seeds_for(n), n):
            graph, cand, gains = make_example(cset, cset.children, n)
            scores = model(graph, cand)
            full_top += float(gains[torch.argmax(scores)] > 0)
            full_random += float((gains > 0).float().mean())

            size = min(SEARCH_C, len(cset.children))
            idx = torch.tensor(rng.sample(range(len(cset.children)), size))
            sub_scores, sub_gains = scores[idx], gains[idx]
            search_top += float(sub_gains[torch.argmax(sub_scores)] > 0)
            search_random += float((sub_gains > 0).float().mean())
            parents += 1
    if parents == 0:
        return None
    return (full_top / parents, full_random / parents,
            search_top / parents, search_random / parents)


def main():
    """Load the model, evaluate it at size n, and print the two views."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=["gnn", "cnn", "rnn"])
    parser.add_argument("path", help="saved model, such as the .pt file")
    parser.add_argument("--n", type=int, default=64)
    args = parser.parse_args()

    model = EdgeRanker(args.reader)
    model.load_state_dict(torch.load(args.path))
    model.eval()
    result = evaluate_size(model, args.n)
    if result is None:
        raise SystemExit(f"no baseline runs found at n = {args.n}")
    full_top, full_rand, search_top, search_rand = result
    print(f"n = {args.n}, seeds {seeds_for(args.n)}")
    print(f"  full sets    top {full_top:.3f}  random {full_rand:.4f}")
    print(f"  search C={SEARCH_C}  top {search_top:.3f}  "
          f"random {search_rand:.3f}")


if __name__ == "__main__":
    main()
