"""Run the pilot experiment: the random-mutation search on every size.

Run with: python pilot.py BUDGET

The starting grids and the searches run in parallel across WORKERS
processes. A seed's starting grids are built only if they are missing.
Each step is timed, and the times are written to TIMING_PATH.
"""

import csv
import multiprocessing
import os
import sys
import time

from search import SIZES, build_start_grids, run_random

PILOT_SEEDS = [0, 1, 2, 3, 4]
WORKERS = 18  # the number that gave the best speed-up on the Mac
TIMING_PATH = "runs/pilot_timing.csv"


def start_path(n, seed):
    """Return the path of the saved starting grid for one size and seed."""
    return f"runs/start_n{n}_seed{seed}/grid.json"


def grids_exist(seed):
    """Return True if the starting grids for every size exist for a seed."""
    return all(os.path.exists(start_path(n, seed)) for n in SIZES)


def timed_build(seed):
    """Build the starting grids for one seed, unless they already exist.

    Returns the seed, the seconds taken (0.0 if skipped), and whether the
    grids were built.
    """
    if grids_exist(seed):
        print(f"Starting grids for seed {seed} exist; skipping.")
        return seed, 0.0, False
    start = time.perf_counter()
    build_start_grids(seed)
    return seed, time.perf_counter() - start, True


def timed_search(n, seed, budget):
    """Run one random search and return its size, seed and seconds taken."""
    start = time.perf_counter()
    run_random(n, seed, budget)
    return n, seed, time.perf_counter() - start


def write_timing(budget, build_rows, rows, total_seconds):
    """Write one row per grid build and per search, then the total."""
    os.makedirs(os.path.dirname(TIMING_PATH), exist_ok=True)
    with open(TIMING_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["kind", "n", "seed", "budget", "workers", "seconds"]
        )
        for seed, seconds, built in build_rows:
            kind = "start" if built else "start (skipped)"
            writer.writerow(
                [kind, "", seed, "", WORKERS, round(seconds, 3)]
            )
        for n, seed, seconds in rows:
            writer.writerow(
                ["search", n, seed, budget, WORKERS, round(seconds, 3)]
            )
        writer.writerow(
            ["total", "", "", budget, WORKERS, round(total_seconds, 3)]
        )


def run_pilot(budget):
    """Build any missing starting grids, then run every random search."""
    total_start = time.perf_counter()
    with multiprocessing.Pool(WORKERS) as pool:
        build_rows = pool.map(timed_build, PILOT_SEEDS)
        jobs = [(n, seed, budget) for n in SIZES for seed in PILOT_SEEDS]
        rows = pool.starmap(timed_search, jobs)
    total_seconds = time.perf_counter() - total_start
    write_timing(budget, build_rows, rows, total_seconds)
    print(f"Pilot finished in {total_seconds:.1f} s. Timings: {TIMING_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python pilot.py BUDGET")
    run_pilot(int(sys.argv[1]))
