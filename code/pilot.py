"""Run the unguided searches: training data (D1) and test baselines (D2).

Run with: python pilot.py            (all sizes)
          python pilot.py 32         (only the sizes listed)

Sizes and budgets follow the experiment design:

- n = 32: training and validation data (D1). Seeds 0 to 2 train, seed 3
  validates. 1,000,000 valid children per run.
- n = 64: main test baseline (D2). 100,000 valid children per run.
- n = 128: second test baseline (D2). 100,000 valid children per run.

Each size has six starting graphs, chosen by m and k (see starts). Each
search is one serial chain, so every search runs in its own process. A
search is skipped if its folder already holds a finished run with the same
budget, which means final.json records that budget.

Logs:
    runs/pilot.log: when each search starts and finishes, each skip, and
        any error with its full traceback.
    runs/pilot_timing.csv: the seconds for each search and the total, with
        a status column ("ok", "skipped" or "error").
    Each search folder also holds children.csv, improvements.csv and
    final.json (see hill.hill_climb).
"""

import csv
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import traceback

from hill import hill_climb, search_folder

PREFIX = "run"
SIZES = {
    32: {"budget": 1_000_000, "seeds": [0, 1, 2, 3]},
    64: {"budget": 100_000, "seeds": [0, 1]},
    128: {"budget": 100_000, "seeds": [0, 1]},
}
# One worker per CPU core that the run should use. Each search is one core.
WORKERS = 12
LOG_PATH = "runs/pilot.log"
TIMING_PATH = "runs/pilot_timing.csv"
TIMING_COLUMNS = [
    "n", "m", "k", "seed", "budget", "workers", "seconds", "status",
]


def starts(n):
    """Return the (m, k) pairs of the starting graphs for one size.

    For n = 32 m is 2n, 4n or 8n. For n = 64 and n = 128 the same ratios
    give m = 2n, 4n or 8n as well. k is n // 4 or n negative edges. Every
    pair has k less than m.

    Args:
        n: The number of vertices.

    Returns:
        A list of (m, k) tuples.
    """
    return [(m, k)
            for m in (2 * n, 4 * n, 8 * n)
            for k in (n // 4, n)]


def jobs(sizes=None):
    """Return every search as an (n, m, k, seed, budget) tuple.

    Args:
        sizes: The sizes to include, as an iterable of n values. None means
            every size in SIZES.

    Returns:
        A list of job tuples, one per size, start and seed.
    """
    chosen = SIZES if sizes is None else {n: SIZES[n] for n in sizes}
    return [(n, m, k, seed, spec["budget"])
            for n, spec in chosen.items()
            for m, k in starts(n)
            for seed in spec["seeds"]]


def search_complete(n, m, k, seed, budget):
    """Check whether a finished search with this budget is already saved.

    A search is finished when final.json exists and records the budget.
    A run that stopped early has no final.json, so it runs again.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        budget: The number of valid children the run should make.

    Returns:
        True if the search is finished with this budget, otherwise False.
    """
    path = os.path.join(search_folder(n, m, k, seed, PREFIX), "final.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return json.load(f)["valid"] == budget


def count_files(n, m, k, seed):
    """Return how many files a search folder holds.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.

    Returns:
        The number of entries in the folder.
    """
    return len(os.listdir(search_folder(n, m, k, seed, PREFIX)))


def timed_search(job):
    """Run one unguided search from a job tuple.

    A failure is returned, not raised, so the other searches still run.

    Args:
        job: A tuple (n, m, k, seed, budget).

    Returns:
        A tuple (n, m, k, seed, budget, seconds, error, status). status is
        "skipped" if a finished search was already saved, "error" if the
        search failed (with the traceback in error), and "ok" otherwise.
    """
    n, m, k, seed, budget = job
    if search_complete(n, m, k, seed, budget):
        return n, m, k, seed, budget, 0.0, "", "skipped"
    start = time.perf_counter()
    try:
        hill_climb(n, m, k, seed, budget, prefix=PREFIX)
    except Exception:
        return (n, m, k, seed, budget, time.perf_counter() - start,
                traceback.format_exc(), "error")
    return (n, m, k, seed, budget, time.perf_counter() - start, "", "ok")


def read_timing():
    """Return the rows already in the timing file, as dicts.

    Returns:
        A list of dicts keyed by TIMING_COLUMNS, or an empty list if the
        file does not exist yet.
    """
    if not os.path.exists(TIMING_PATH):
        return []
    with open(TIMING_PATH, newline="") as f:
        return list(csv.DictReader(f))


def write_timing(rows, total_seconds, sizes):
    """Update the timing file with this run's searches and total.

    A search from this run replaces its earlier row. Rows for other
    searches are kept, so pilots run one size at a time build up one
    complete file. A search skipped in this run keeps its earlier timing.

    Args:
        rows: The results from timed_search, one per job.
        total_seconds: The seconds for this pilot run.
        sizes: The sizes this run covered, or None for all.
    """
    os.makedirs(os.path.dirname(TIMING_PATH), exist_ok=True)
    existing = read_timing()
    ran = {(str(n), str(m), str(k), str(seed))
           for n, m, k, seed, _, _, _, status in rows
           if status != "skipped"}
    kept = [r for r in existing
            if r["n"] == "total"
            or (r["n"], r["m"], r["k"], r["seed"]) not in ran]
    kept_keys = {(r["n"], r["m"], r["k"], r["seed"])
                 for r in kept if r["n"] != "total"}
    new = []
    for n, m, k, seed, budget, seconds, _, status in rows:
        key = (str(n), str(m), str(k), str(seed))
        if status == "skipped" and key in kept_keys:
            continue
        new.append([n, m, k, seed, budget, WORKERS,
                    round(seconds, 3), status])
    label = "sizes " + ",".join(str(s) for s in sorted(sizes or SIZES))
    total = ["total", label, "", "", "", WORKERS,
             round(total_seconds, 3), "ok"]
    with open(TIMING_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TIMING_COLUMNS)
        for row in kept:
            writer.writerow([row[column] for column in TIMING_COLUMNS])
        writer.writerows(new)
        writer.writerow(total)


def keep_awake():
    """Stop the Mac from sleeping for as long as this process runs.

    On macOS this starts caffeinate with -w set to this process's ID, so
    caffeinate exits when the pilot exits, including after an error. On
    other systems, or if caffeinate is missing, nothing is started.

    Returns:
        The caffeinate process, or None if it was not started.
    """
    if shutil.which("caffeinate") is None:
        return None
    return subprocess.Popen(
        ["caffeinate", "-is", "-w", str(os.getpid())]
    )


def run_pilot(sizes=None):
    """Run every search for the chosen sizes and write the log and timing.

    The Mac is kept awake for the whole run. Each finished search is logged
    as it completes, so runs/pilot.log shows progress while the pilot is
    still going.

    Args:
        sizes: The sizes to run, as an iterable of n values, or None for all.
    """
    os.makedirs("runs", exist_ok=True)
    awake = keep_awake()
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    all_jobs = jobs(sizes)
    logging.info("pilot start: workers=%d searches=%d", WORKERS,
                 len(all_jobs))
    total_start = time.perf_counter()
    rows = []
    with multiprocessing.Pool(WORKERS) as pool:
        for row in pool.imap_unordered(timed_search, all_jobs):
            rows.append(row)
            n, m, k, seed, budget, seconds, error, status = row
            label = f"n={n} m={m} k={k} seed={seed}"
            if status == "skipped":
                logging.info(
                    "search %s skipped: finished run with %d files in its "
                    "folder", label, count_files(n, m, k, seed))
            elif error:
                logging.error("search %s failed:\n%s", label, error)
            else:
                logging.info("search %s finished in %.1f s", label, seconds)
    total_seconds = time.perf_counter() - total_start
    write_timing(rows, total_seconds, sizes)
    if awake is not None:
        awake.terminate()
    logging.info("pilot finished in %.1f s", total_seconds)
    print(f"Pilot finished in {total_seconds:.1f} s. Log: {LOG_PATH}")


if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or None
    if chosen is not None and any(n not in SIZES for n in chosen):
        raise SystemExit(f"sizes must be among {sorted(SIZES)}")
    run_pilot(chosen)
