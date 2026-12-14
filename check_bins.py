"""Check every bin of a finished search run to see whether its elite settled.

Run with: python check_bins.py N SEED
Or, to check every pilot run: python check_bins.py

A bin is filled if grid_summary.csv marks it "yes". The budget is the valid
count in the last row of progress.csv. replacements.csv gives the last child
that replaced each bin's elite, so each filled bin falls into one group:

    unchanged:      its starting elite was never replaced
    settled:        its last replacement came before the last SETTLE_SHARE
                    of the budget
    still changing: its last replacement came in the last SETTLE_SHARE
"""

import csv
import os
import sys

SIZES = [32, 48, 64, 96, 128, 192, 256, 384, 512]
PILOT_SEEDS = [0, 1, 2, 3, 4]
SETTLE_SHARE = 0.10
LIST_LIMIT = 20


def read_rows(path):
    """Return the rows of a CSV file as dicts keyed by column name."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_k(value):
    """Return the k index, or None for the zero-k column."""
    return None if value in ("", "None") else int(value)


def check_run(n, seed):
    """Print the group counts for one run and return its changing bins."""
    folder = f"runs/random_n{n}_seed{seed}"
    summary = read_rows(os.path.join(folder, "grid_summary.csv"))
    progress = read_rows(os.path.join(folder, "progress.csv"))
    replacements = read_rows(os.path.join(folder, "replacements.csv"))
    budget = int(progress[-1]["valid"])
    filled = {(int(r["m_index"]), parse_k(r["k_index"]))
              for r in summary if r["filled"] == "yes"}
    last = {}
    for r in replacements:
        key = (int(r["m_index"]), parse_k(r["k_index"]))
        last[key] = max(last.get(key, 0), int(r["valid"]))
    cutoff = budget * (1 - SETTLE_SHARE)
    unchanged = [c for c in filled if c not in last]
    changing = [c for c in filled if c in last and last[c] > cutoff]
    changing.sort(key=lambda c: (c[0], -1 if c[1] is None else c[1]))
    settled = len(filled) - len(unchanged) - len(changing)
    print(f"n={n} seed={seed} budget={budget}: {len(filled)} filled, "
          f"unchanged {len(unchanged)}, settled {settled}, "
          f"still changing {len(changing)}")
    return changing


def main(argv):
    """Check one run, or every pilot run, and list the changing bins."""
    if len(argv) == 2:
        n, seed = int(argv[0]), int(argv[1])
        changing = check_run(n, seed)
        for cell in changing[:LIST_LIMIT]:
            print(f"    still changing: m_index={cell[0]} k_index={cell[1]}")
        if len(changing) > LIST_LIMIT:
            print(f"    ... and {len(changing) - LIST_LIMIT} more")
    elif not argv:
        for n in SIZES:
            for seed in PILOT_SEEDS:
                folder = f"runs/random_n{n}_seed{seed}"
                if os.path.isdir(folder):
                    check_run(n, seed)
                else:
                    print(f"n={n} seed={seed}: no run folder")
    else:
        raise SystemExit("usage: python check_bins.py [N SEED]")


if __name__ == "__main__":
    main(sys.argv[1:])
