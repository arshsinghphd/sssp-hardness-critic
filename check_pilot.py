"""Check the results of a pilot run.

Run with: python check_pilot.py

Run it from the project folder, the one that holds runs/. The checks
print PASS or FAIL for each group, and exit with status 1 if any fail.
"""

import csv
import os
import sys

from search import (
    SIZES,
    cell_of,
    reachable_from_source,
    score_graph,
)
from storage import load_elites

PILOT_SEEDS = [0, 1, 2, 3, 4]
TIMING_PATH = "runs/pilot_timing.csv"
SEARCH_RUNS = len(SIZES) * len(PILOT_SEEDS)
MAX_PROBLEMS_SHOWN = 10


def search_folder(n, seed):
    """Return the run folder of the random search for one size and seed."""
    return f"runs/random_n{n}_seed{seed}"


def start_path(n, seed):
    """Return the path of the saved starting grid for one size and seed."""
    return f"runs/start_n{n}_seed{seed}/grid.json"


def check_folders():
    """Check that every search folder has both output files."""
    problems = []
    for n in SIZES:
        for seed in PILOT_SEEDS:
            for name in ("grid.json", "grid_summary.csv"):
                path = os.path.join(search_folder(n, seed), name)
                if not os.path.exists(path):
                    problems.append(f"missing {path}")
    return problems


def check_timing():
    """Check the timing file has a row for each build, search and total."""
    if not os.path.exists(TIMING_PATH):
        return [f"missing {TIMING_PATH}"]
    with open(TIMING_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    kinds = [row["kind"] for row in rows]
    starts = kinds.count("start") + kinds.count("start (skipped)")
    searches = [row for row in rows if row["kind"] == "search"]
    problems = []
    if starts != len(PILOT_SEEDS):
        problems.append(f"expected {len(PILOT_SEEDS)} start rows, "
                        f"found {starts}")
    if len(searches) != SEARCH_RUNS:
        problems.append(f"expected {SEARCH_RUNS} search rows, "
                        f"found {len(searches)}")
    if kinds.count("total") != 1:
        problems.append("expected exactly one total row")
    for row in searches:
        if row["status"] == "error":
            problems.append(f"search failed: n={row['n']} seed={row['seed']} "
                            f"(see runs/pilot.log)")
        elif row["status"] == "ok" and float(row["seconds"]) <= 0:
            problems.append(f"search row has no time: n={row['n']} "
                            f"seed={row['seed']}")
    return problems


def check_scores():
    """Check no cell's best score fell below its starting score."""
    problems = []
    for n in SIZES:
        for seed in PILOT_SEEDS:
            start = load_elites(start_path(n, seed))
            final = load_elites(os.path.join(search_folder(n, seed),
                                             "grid.json"))
            for cell, start_elite in start.items():
                where = f"n={n} seed={seed} cell={cell}"
                final_elite = final.get(cell)
                if final_elite is None:
                    problems.append(f"{where}: cell is now empty")
                elif final_elite["score"] < start_elite["score"]:
                    problems.append(f"{where}: score fell")
    return problems


def check_elites():
    """Check each saved elite is valid, in its cell, and scored correctly."""
    problems = []
    for n in SIZES:
        for seed in PILOT_SEEDS:
            path = os.path.join(search_folder(n, seed), "grid.json")
            for cell, elite in load_elites(path).items():
                where = f"n={n} seed={seed} cell={cell}"
                edges = elite["edges"]
                if cell_of(n, edges) != cell:
                    problems.append(f"{where}: graph is in the wrong cell")
                if len(edges) != elite["m"]:
                    problems.append(f"{where}: stored m differs")
                if not reachable_from_source(n, edges):
                    problems.append(f"{where}: a vertex is unreachable")
                score, has_negative_cycle = score_graph(n, edges)
                if has_negative_cycle:
                    problems.append(f"{where}: has a negative cycle")
                elif score != elite["score"]:
                    problems.append(f"{where}: stored score differs")
    return problems


def main():
    """Run every check, print the results, and return the exit status."""
    checks = [
        ("folders and output files", check_folders),
        ("timing file", check_timing),
        ("scores not lower than start", check_scores),
        ("elites valid and correctly scored", check_elites),
    ]
    failed = False
    for title, check in checks:
        problems = check()
        if problems:
            failed = True
            print(f"FAIL {title}: {len(problems)} problem(s)")
            for problem in problems[:MAX_PROBLEMS_SHOWN]:
                print(f"    {problem}")
        else:
            print(f"PASS {title}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
