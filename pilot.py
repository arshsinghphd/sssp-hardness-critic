"""Run the pilot experiment: the random-mutation search on every size.

Run with: python pilot.py BUDGET

The starting grids and the searches run in parallel across WORKERS
processes. A seed's starting grids are built only if they are missing.
A search is skipped if its folder already holds a finished run with the
same budget; the skip logs how many files that folder holds.

Logs:
    runs/pilot.log: when each step starts and finishes, each skip, and
        any error with its full traceback.
    runs/pilot_timing.csv: the seconds for each grid build and search,
        and the total, with a status column ("ok", "skipped" or "error").
    Each search folder also holds progress.csv and replacements.csv
        (see search.search_random).
"""

import csv
import logging
import multiprocessing
import os
import sys
import time
import traceback

from search import SIZES, build_start_grids, run_random

PILOT_SEEDS = [0, 1, 2, 3, 4]
WORKERS = 6 # the number that gave the best speed-up on the Mac
LOG_PATH = "runs/pilot.log"
TIMING_PATH = "runs/pilot_timing.csv"
TIMING_COLUMNS = [
    "kind", "n", "seed", "budget", "workers", "seconds", "status",
]


def start_path(n, seed):
    """Return the path of the saved starting grid for one size and seed."""
    return f"runs/start_n{n}_seed{seed}/grid.json"


def search_folder(n, seed):
    """Return the folder of the random search for one size and seed."""
    return f"runs/random_n{n}_seed{seed}"


def grids_exist(seed):
    """Return True if the starting grids for every size exist for a seed."""
    return all(os.path.exists(start_path(n, seed)) for n in SIZES)


def search_complete(n, seed, budget):
    """Return True if a finished search with this budget is already saved.

    A search is finished when its progress.csv ends with a row whose valid
    count equals the budget, and its grid files exist. A run that stopped
    early can have checkpoint files but no such row, so it runs again.
    """
    folder = search_folder(n, seed)
    if not all(os.path.exists(os.path.join(folder, name))
               for name in ("grid.json", "grid_summary.csv",
                            "progress.csv")):
        return False
    with open(os.path.join(folder, "progress.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return bool(rows) and int(rows[-1]["valid"]) == budget


def count_files(n, seed):
    """Return how many files a search folder holds."""
    return len(os.listdir(search_folder(n, seed)))


def timed_build(seed):
    """Build the starting grids for one seed, unless they already exist.

    Returns (seed, seconds, built, error). Seconds is 0.0 if skipped, and
    error is the traceback text if the build failed, otherwise "".
    """
    if grids_exist(seed):
        return seed, 0.0, False, ""
    start = time.perf_counter()
    try:
        build_start_grids(seed)
    except Exception:
        return seed, time.perf_counter() - start, True, traceback.format_exc()
    return seed, time.perf_counter() - start, True, ""


def timed_search(job):
    """Run one random search from a (n, seed, budget) job.

    Returns (n, seed, seconds, error, status). Status is "skipped" if a
    finished search was already saved, "error" if the search failed (with
    the traceback in error), and "ok" otherwise. A failure is returned,
    not raised, so the other searches still run.
    """
    n, seed, budget = job
    if search_complete(n, seed, budget):
        return n, seed, 0.0, "", "skipped"
    start = time.perf_counter()
    try:
        run_random(n, seed, budget)
    except Exception:
        return (n, seed, time.perf_counter() - start,
                traceback.format_exc(), "error")
    return n, seed, time.perf_counter() - start, "", "ok"


def write_timing(budget, build_rows, rows, total_seconds):
    """Write one row per grid build and per search, then the total."""
    os.makedirs(os.path.dirname(TIMING_PATH), exist_ok=True)
    with open(TIMING_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TIMING_COLUMNS)
        for seed, seconds, built, error in build_rows:
            kind = "start" if built else "start (skipped)"
            status = "error" if error else "ok"
            writer.writerow(
                [kind, "", seed, "", WORKERS, round(seconds, 3), status]
            )
        for n, seed, seconds, error, status in rows:
            writer.writerow(
                ["search", n, seed, budget, WORKERS, round(seconds, 3),
                 status]
            )
        writer.writerow(
            ["total", "", "", budget, WORKERS, round(total_seconds, 3), "ok"]
        )


def run_pilot(budget):
    """Build any missing starting grids, then run every random search.

    Each finished step is logged as it completes, so runs/pilot.log shows
    progress while the pilot is still going.
    """
    os.makedirs("runs", exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("pilot start: budget=%d workers=%d seeds=%s",
                 budget, WORKERS, PILOT_SEEDS)
    total_start = time.perf_counter()
    build_rows = []
    rows = []
    with multiprocessing.Pool(WORKERS) as pool:
        for row in pool.imap_unordered(timed_build, PILOT_SEEDS):
            build_rows.append(row)
            seed, seconds, built, error = row
            if error:
                logging.error("grid build seed=%d failed:\n%s", seed, error)
            elif built:
                logging.info("grid build seed=%d finished in %.1f s",
                             seed, seconds)
            else:
                logging.info("grid build seed=%d skipped: grids exist", seed)
        jobs = [(n, seed, budget) for n in SIZES for seed in PILOT_SEEDS]
        for row in pool.imap_unordered(timed_search, jobs):
            rows.append(row)
            n, seed, seconds, error, status = row
            if status == "skipped":
                logging.info(
                    "search n=%d seed=%d skipped: finished run with %d "
                    "files in its folder", n, seed, count_files(n, seed))
            elif error:
                logging.error("search n=%d seed=%d failed:\n%s",
                              n, seed, error)
            else:
                logging.info("search n=%d seed=%d finished in %.1f s",
                             n, seed, seconds)
    total_seconds = time.perf_counter() - total_start
    write_timing(budget, build_rows, rows, total_seconds)
    logging.info("pilot finished in %.1f s", total_seconds)
    print(f"Pilot finished in {total_seconds:.1f} s. Log: {LOG_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python pilot.py BUDGET")
    run_pilot(int(sys.argv[1]))
