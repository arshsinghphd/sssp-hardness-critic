"""The training-data check (milestone M4): how far did each run move?

Usage (from the project root, under caffeinate):
    caffeinate -is python code/data_check.py                  (training set)
    caffeinate -is python code/data_check.py valid            (another set)

For each run of the chosen set, this compares the start graph with the
best graph with k = target (the training target) and reports:

    used        valid children the run scored (training runs stop by
                patience, so this varies)
    accepted    mutations the search accepted
    changed     edges whose weight differs between start and best, as a
                count and as a share of m
    flipped     edges whose sign differs between start and best
    gain        best score divided by start score
    last        when the last improvement came, as a share of the valid
                children used (0 if the run never improved)

It prints one line per bin (median, with the smallest and largest value
in brackets) and writes one row per run to runs/data_check_<set>.csv.
It only reads the runs; it changes nothing.

The gate (see the roadmap): if the best graphs are too close to their
start graphs to learn from, revisit the design before writing models.
"""

import argparse
import csv
import json
import os
import statistics
import sys

from hill import search_folder
from pilot import BINS, PREFIX, SETS, jobs
from search import measure_graph

COLUMNS = [
    "set", "m", "k", "seed", "used", "accepted", "changed", "changed_share",
    "flipped", "start_score", "best_score", "gain", "last",
]


def run_measures(set_name, n, m, k, seed, prefix):
    """Return the measures of one run, or None if it has not been run.

    Args:
        set_name: "train", "valid" or "test".
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges.
        seed: The seed.
        prefix: The folder prefix.

    Returns:
        A dict keyed by COLUMNS, or None.
    """
    folder = search_folder(n, m, k, seed, prefix)
    path = os.path.join(folder, "final.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        final = json.load(f)
    start = [tuple(e) for e in final["start_edges"]]
    best = [tuple(e) for e in final["best_edges"]]
    # The start score is not stored, so score the start graph once.
    start_score, _, _ = measure_graph(n, start)
    changed = sum(1 for a, b in zip(start, best) if a[2] != b[2])
    flipped = sum(1 for a, b in zip(start, best)
                  if (a[2] < 0) != (b[2] < 0))
    with open(os.path.join(folder, "improvements.csv"), newline="") as f:
        valid_at = [int(row["valid"]) for row in csv.DictReader(f)]
    last = max(valid_at) / final["valid"] if valid_at else 0.0
    return {
        "set": set_name, "m": m, "k": k, "seed": seed,
        "used": final["valid"],
        "accepted": final["improvements"],
        "changed": changed,
        "changed_share": changed / m,
        "flipped": flipped,
        "start_score": start_score,
        "best_score": final["best_score"],
        "gain": final["best_score"] / start_score,
        "last": last,
    }


def summary(values, fmt):
    """Return 'median (min-max)' for a list of numbers.

    Args:
        values: A non-empty list of numbers.
        fmt: A format spec for each number, such as ".2f" or ".0f".

    Returns:
        The summary as a string.
    """
    med = statistics.median(values)
    return (f"{med:{fmt}} ({min(values):{fmt}}-{max(values):{fmt}})")


def main(argv):
    """Compute the measures for one set, print them per bin, save per run.

    Args:
        argv: The command-line arguments, without the program name.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set", nargs="?", choices=SETS, default="train")
    parser.add_argument("--prefix", default=PREFIX)
    args = parser.parse_args(argv)

    rows = []
    for set_name, n, m, k, seed, _ in jobs((args.set,)):
        measures = run_measures(set_name, n, m, k, seed, args.prefix)
        if measures is not None:
            rows.append(measures)
    if not rows:
        raise SystemExit(f"no finished runs found for set {args.set}")

    out_path = f"runs/data_check_{args.set}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: (round(value, 4) if isinstance(value, float)
                       else value) for key, value in row.items()})

    print(f"set: {args.set}, runs: {len(rows)}; median (min-max) per bin")
    header = (f"{'m':>4} {'k':>4} {'runs':>4}  {'used':<26}"
              f"{'accepted':<16}"
              f"{'changed share':<20}{'flipped':<14}{'gain':<20}{'last'}")
    print(header)
    for m, k in BINS:
        group = [r for r in rows if r["m"] == m and r["k"] == k]
        if not group:
            continue
        print(f"{m:>4} {k:>4} {len(group):>4}  "
              f"{summary([r['used'] for r in group], '.0f'):<26}"
              f"{summary([r['accepted'] for r in group], '.0f'):<16}"
              f"{summary([r['changed_share'] for r in group], '.2f'):<20}"
              f"{summary([r['flipped'] for r in group], '.0f'):<14}"
              f"{summary([r['gain'] for r in group], '.2f'):<20}"
              f"{summary([r['last'] for r in group], '.2f')}")
    print(f"saved one row per run to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
