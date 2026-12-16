"""Report the top-pick rate by family size on the validation seed.

Run from the project folder with:

    python band_report.py gnn --seed 0

Each validation candidate set is placed in one size band by how many
children it holds: 64 or fewer, 65 to 640, or over 640. The model's
top pick is compared with a random pick in each band. The random rate is
the fraction of sampled children that improve the graph, averaged over the
band's sets.

The model is loaded from runs/models/ and must have been trained with
train.py. Sampling uses the same CANDIDATES and seed as evaluate().
"""

import argparse
import os
import random

import torch

from models import EdgeRanker, make_example, top_is_improving
from ranker_data import TRAIN_N, VALID_SEEDS, iter_split, sample_children

CANDIDATES = 64
BANDS = [("64 or fewer", 0, 64), ("65 to 640", 65, 640),
         ("over 640", 641, float("inf"))]
MODEL_DIR = "runs/models"


def band_of(size):
    """Return the name of the band a family of this size belongs to.

    Args:
        size: The number of children in the candidate set.

    Returns:
        The band name, from BANDS.
    """
    for name, low, high in BANDS:
        if low <= size <= high:
            return name
    raise ValueError(f"no band for size {size}")


def band_report(model, seed_rng, candidates=CANDIDATES):
    """Return per-band counts of sets, top-pick hits and random rates.

    Args:
        model: The trained EdgeRanker, in evaluation mode.
        seed_rng: A random.Random used to sample children.

    Returns:
        A dict mapping each band name to a dict with keys "sets",
        "top_hits" and "random_sum".
    """
    report = {name: {"sets": 0, "top_hits": 0, "random_sum": 0.0}
              for name, _, _ in BANDS}
    with torch.no_grad():
        for cset in iter_split(VALID_SEEDS, TRAIN_N):
            band = report[band_of(len(cset.children))]
            sampled = sample_children(cset, candidates, seed_rng)
            graph, cand, gains = make_example(cset, sampled, TRAIN_N)
            scores = model(graph, cand)
            band["sets"] += 1
            band["top_hits"] += int(top_is_improving(scores, gains))
            band["random_sum"] += float((gains > 0).float().mean())
    return report


def print_report(report):
    """Print one line per band: sets, top-pick rate and random rate.

    Args:
        report: The dict returned by band_report.
    """
    print(f"{'band':<14}{'sets':>8}{'top pick':>12}{'random':>10}")
    for name, _, _ in BANDS:
        band = report[name]
        sets = band["sets"]
        if sets == 0:
            print(f"{name:<14}{0:>8}{'-':>12}{'-':>10}")
            continue
        top = band["top_hits"] / sets
        rand = band["random_sum"] / sets
        print(f"{name:<14}{sets:>8}{top:>12.3f}{rand:>10.3f}")


def main():
    """Load the saved model and print the per-band report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=["gnn", "cnn", "rnn"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args()
    suffix = "" if args.candidates == CANDIDATES else f"_c{args.candidates}"
    path = os.path.join(MODEL_DIR,
                        f"{args.reader}_seed{args.seed}{suffix}.pt")
    model = EdgeRanker(args.reader)
    model.load_state_dict(torch.load(path))
    model.eval()
    print_report(band_report(model, random.Random(0), args.candidates))


if __name__ == "__main__":
    main()
