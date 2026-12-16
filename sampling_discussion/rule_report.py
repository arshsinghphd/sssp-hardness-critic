"""Compare simple rules for picking a child with a random pick.

Run from the project folder with:

    python rule_report.py                 (validation seed)
    python rule_report.py --split train   (training seeds)

No model is involved. Each rule scores a candidate set's children by one
simple property of the edit. If a rule beats the random pick in a size band,
the edit's features carry signal and the model is failing to use it. If no
rule beats random, single weight changes carry little information about
improvement.

Rules:
    increase    prefer the largest weight increase (w_new - w_old)
    decrease    prefer the largest weight decrease (w_old - w_new)
    toward_zero prefer the edit that moves the weight closest to zero
    magnitude   prefer the largest absolute change, either direction
    random      a random pick, the baseline every rule must beat

The bands and sampling match band_report.py.
"""

import argparse
import random

from band_report import BANDS, band_of
from models import make_example
from ranker_data import (
    TRAIN_N,
    TRAIN_SEEDS,
    VALID_SEEDS,
    iter_split,
    sample_children,
)

CANDIDATES = 64

RULES = {
    "increase": lambda c: c.w_new - c.w_old,
    "decrease": lambda c: c.w_old - c.w_new,
    "toward_zero": lambda c: -abs(c.w_new),
    "magnitude": lambda c: abs(c.w_new - c.w_old),
}


def run_report(seeds):
    """Print the top-pick rate of each rule and the random rate by band.

    Args:
        seeds: The seeds to read, such as VALID_SEEDS or TRAIN_SEEDS.

    Returns:
        None. Prints one table.
    """
    rng = random.Random(0)
    names = list(RULES) + ["random"]
    totals = {band: {name: 0.0 for name in names} for band, _, _ in BANDS}
    counts = {band: 0 for band, _, _ in BANDS}
    for cset in iter_split(seeds, TRAIN_N):
        band = band_of(len(cset.children))
        sampled = sample_children(cset, CANDIDATES, rng)
        _, _, gains = make_example(cset, sampled, TRAIN_N)
        counts[band] += 1
        for name, rule in RULES.items():
            best = max(range(len(sampled)),
                       key=lambda i: rule(sampled[i].child))
            totals[band][name] += float(gains[best] > 0)
        pick = rng.randrange(len(sampled))
        totals[band]["random"] += float(gains[pick] > 0)

    header = f"{'band':<14}{'sets':>7}" + "".join(
        f"{name:>13}" for name in names)
    print(header)
    for band, _, _ in BANDS:
        sets = counts[band]
        if sets == 0:
            continue
        row = f"{band:<14}{sets:>7}" + "".join(
            f"{totals[band][name] / sets:>13.3f}" for name in names)
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["valid", "train"],
                        default="valid")
    args = parser.parse_args()
    seeds = VALID_SEEDS if args.split == "valid" else TRAIN_SEEDS
    print(f"split: {args.split}")
    run_report(seeds)
