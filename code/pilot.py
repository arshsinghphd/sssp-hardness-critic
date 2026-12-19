"""Run the unguided searches: training, validation and test data.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/pilot.py                  (all three sets)
    caffeinate -is python code/pilot.py train            (one set)
    caffeinate -is python code/pilot.py valid --budget 2000 --prefix calib
                                                         (a short trial;
                                                         --budget replaces
                                                         every set's budget)

All runs are at n = 20, in the 14 bins of the experiment design:

    train   training seeds per bin, balanced by edge labels:
            38 seeds (0-37) for m = 50, 13 (0-12) for m = 100,
            5 (0-4) for m = 195, 2 (0-1) for m = 380; 145 runs.
            Patience that grows with the run (hill.should_stop): checked
            every 10,000 valid children, a run stops once nothing has
            been accepted for at least 10,000 children and at least half
            the run so far; at most 2,000,000. Training runs only make
            targets, so they need not share a budget.
    valid   seeds 100, 101, 102 in every bin; 42 runs; a fixed budget
            of 200,000 valid children, no patience
    test    seeds 103, 104, 105 in every bin; 42 runs; a fixed budget
            of 200,000, no patience, so both searches in a test pair
            spend exactly the same

Each search is one serial chain, so each runs in its own process, at
most WORKERS at a time (more than four processes writing at once
stalled the OneDrive-synced folder). A search is skipped if its folder
already holds a finished run with the same budget.

Logs:
    runs/pilot.log: when each search starts and finishes, each skip, and
        any error with its full traceback.
    runs/pilot_timing.csv: the seconds for each search, with a status
        ("ok", "skipped" or "error"). A skipped search keeps the timing
        of the run that made it; a new run replaces its old row.
"""

import argparse
import csv
import json
import logging
import multiprocessing
import os
import time
import traceback

from hill import hill_climb, search_folder

N = 20
BUDGET = 200_000            # validation and test: fixed, no patience
TRAIN_MAX_BUDGET = 2_000_000  # training: the hard maximum with patience
TRAIN_PATIENCE = 10_000     # training: block size for patience
TRAIN_FRACTION = 0.5        # training: share of the run with no gain
WORKERS = 4
PREFIX = "run"
LOG_PATH = "runs/pilot.log"
TIMING_PATH = "runs/pilot_timing.csv"
TIMING_COLUMNS = [
    "set", "n", "m", "k", "seed", "budget", "workers", "seconds", "status",
]

# The 14 bins that random_graph can build at n = 20 (m, k).
BINS = [
    (50, 20), (50, 40),
    (100, 20), (100, 40), (100, 80),
    (195, 20), (195, 40), (195, 80), (195, 160),
    (380, 20), (380, 40), (380, 80), (380, 160), (380, 190),
]

# Training seeds per bin, by m: about 3,800 edge labels per m row.
TRAIN_SEEDS_PER_BIN = {50: 38, 100: 13, 195: 5, 380: 2}
VALID_SEEDS = (100, 101, 102)
TEST_SEEDS = (103, 104, 105)
SETS = ("train", "valid", "test")


def seeds_for(set_name, m):
    """Return the seeds of one set for one bin.

    Args:
        set_name: "train", "valid" or "test".
        m: The number of edges of the bin.

    Returns:
        A tuple of seeds.
    """
    if set_name == "train":
        return tuple(range(TRAIN_SEEDS_PER_BIN[m]))
    if set_name == "valid":
        return VALID_SEEDS
    return TEST_SEEDS


def budget_for(set_name):
    """Return the budget of a set: the fixed budget, or the maximum.

    Args:
        set_name: "train", "valid" or "test".

    Returns:
        TRAIN_MAX_BUDGET for training, BUDGET otherwise.
    """
    return TRAIN_MAX_BUDGET if set_name == "train" else BUDGET


def patience_for(set_name):
    """Return the patience of a set, or None for a fixed budget.

    Args:
        set_name: "train", "valid" or "test".

    Returns:
        TRAIN_PATIENCE for training, None otherwise.
    """
    return TRAIN_PATIENCE if set_name == "train" else None


def jobs(sets=SETS, budget=None):
    """Return every search of the chosen sets as a job tuple.

    Args:
        sets: The set names to include.
        budget: None to use each set's own budget (budget_for), or a
            number to use for every set (for trial runs).

    Returns:
        A list of tuples (set_name, n, m, k, seed, budget).
    """
    return [(set_name, N, m, k, seed,
             budget_for(set_name) if budget is None else budget)
            for set_name in sets
            for m, k in BINS
            for seed in seeds_for(set_name, m)]


def search_complete(n, m, k, seed, budget, patience, prefix):
    """Check whether a finished search with these settings is saved.

    A search is finished when final.json exists and records the same
    budget and patience. A run that stopped early with an error has no
    final.json; a run that stopped by patience or hit the redraw cap
    does have one, and counts as finished.

    Args:
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges.
        seed: The seed.
        budget: The budget (or maximum) the run should have.
        patience: The patience the run should have, or None.
        prefix: The folder prefix.

    Returns:
        True if the search is finished with these settings.
    """
    path = os.path.join(search_folder(n, m, k, seed, prefix), "final.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        final = json.load(f)
    fraction = TRAIN_FRACTION if patience else None
    return (final.get("budget") == budget
            and final.get("patience") == patience
            and final.get("fraction") == fraction)


def timed_search(job):
    """Run one search from a job tuple, timing it.

    A failure is returned, not raised, so the other searches still run.

    Args:
        job: A tuple (set_name, n, m, k, seed, budget, prefix).

    Returns:
        A tuple (set_name, n, m, k, seed, budget, seconds, error, status),
        where status is "skipped", "error" or "ok".
    """
    set_name, n, m, k, seed, budget, prefix = job
    patience = patience_for(set_name)
    if search_complete(n, m, k, seed, budget, patience, prefix):
        return set_name, n, m, k, seed, budget, 0.0, "", "skipped"
    began = time.perf_counter()
    try:
        hill_climb(n, m, k, seed, budget, prefix=prefix, patience=patience,
                   fraction=TRAIN_FRACTION)
    except Exception:
        return (set_name, n, m, k, seed, budget,
                time.perf_counter() - began, traceback.format_exc(), "error")
    return (set_name, n, m, k, seed, budget,
            time.perf_counter() - began, "", "ok")


def write_timing(rows, path):
    """Merge this run's results into the timing file.

    Rows are keyed by (n, m, k, seed). A search that ran (ok or error)
    replaces its old row. A skipped search keeps its old row if there is
    one, so its real timing is never overwritten by 0.

    Args:
        rows: The results from timed_search.
        path: The timing file.
    """
    table = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                table[(row["n"], row["m"], row["k"], row["seed"])] = row
    for set_name, n, m, k, seed, budget, seconds, _, status in rows:
        key = (str(n), str(m), str(k), str(seed))
        if status == "skipped" and key in table:
            continue
        table[key] = {
            "set": set_name, "n": n, "m": m, "k": k, "seed": seed,
            "budget": budget, "workers": WORKERS,
            "seconds": round(seconds, 3), "status": status,
        }
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_COLUMNS)
        writer.writeheader()
        for key in sorted(table, key=lambda t: tuple(int(x) for x in t)):
            writer.writerow(table[key])


def run_pilot(sets=SETS, budget=None, prefix=PREFIX):
    """Run every search of the chosen sets, then write the log and timing.

    Args:
        sets: The set names to run.
        budget: None for each set's own budget, or a number for all.
        prefix: The folder prefix (use another, such as "calib", for
            trial runs so they never mix with real data).
    """
    os.makedirs("runs", exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH, level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    all_jobs = [(*job, prefix) for job in jobs(sets, budget)]
    logging.info("pilot start: sets=%s budget=%s prefix=%s workers=%d "
                 "searches=%d", ",".join(sets),
                 "per set" if budget is None else budget, prefix, WORKERS,
                 len(all_jobs))
    began = time.perf_counter()
    rows = []
    with multiprocessing.Pool(WORKERS) as pool:
        for row in pool.imap_unordered(timed_search, all_jobs):
            rows.append(row)
            set_name, n, m, k, seed, _, seconds, error, status = row
            label = f"{set_name} n={n} m={m} k={k} seed={seed}"
            if status == "skipped":
                logging.info("search %s skipped: already finished", label)
            elif status == "error":
                logging.error("search %s failed:\n%s", label, error)
            else:
                logging.info("search %s finished in %.1f s", label, seconds)
    timing_path = (TIMING_PATH if prefix == PREFIX
                   else f"runs/{prefix}_timing.csv")
    write_timing(rows, timing_path)
    total = time.perf_counter() - began
    failed = sum(1 for row in rows if row[-1] == "error")
    logging.info("pilot finished in %.1f s, %d failed", total, failed)
    print(f"Pilot finished in {total:.1f} s, {failed} failed. "
          f"Log: {LOG_PATH}  Timing: {timing_path}")


def main():
    """Parse the arguments and run the pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    # No default here: argparse would check a list default against the
    # choices and reject it. An empty list means every set.
    parser.add_argument("sets", nargs="*", choices=SETS)
    parser.add_argument("--budget", type=int, default=None,
                        help="one budget for every set (trial runs)")
    parser.add_argument("--prefix", default=PREFIX)
    args = parser.parse_args()
    run_pilot(tuple(args.sets) or SETS, args.budget, args.prefix)


if __name__ == "__main__":
    main()
