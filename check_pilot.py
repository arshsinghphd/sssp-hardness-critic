"""Check the results of a pilot run.

Run with: python check_pilot.py

Run it from the project folder, the one that holds runs/. Each check prints
PASS or FAIL, and the script exits with status 1 if any check fails. The
searches checked are the ones listed by jobs() in pilot.py.

Every row of each chain is checked cheaply: the removed and added edges
must update the current graph, and the stored m, k and score must agree.
The full edge list and a BFD rescoring run only on every RESCORE_EVERY-th
row and on the last row, because BFD on dense graphs is slow.

It is a checking script, not a unit test file.
"""

import csv
import json
import os
import sys

from hill import search_folder, start_graph
from pilot import TIMING_PATH, jobs
from search import reachable_from_source, score_graph

MAX_PROBLEMS_SHOWN = 10
# A dense graph's edge list can be longer than csv's default field limit.
csv.field_size_limit(sys.maxsize)
# Rescoring is the slow part, so rescore a sample of rows.
RESCORE_EVERY = 500


def output_path(n, m, k, seed, name):
    """Return the path of one output file of a search.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        name: The file name, such as improvements.csv.

    Returns:
        The path as a string.
    """
    return os.path.join(search_folder(n, m, k, seed), name)


def check_folders():
    """Check that every search folder has its two output files.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    for n, m, k, seed, _ in jobs():
        for name in ("improvements.csv", "final.json"):
            path = output_path(n, m, k, seed, name)
            if not os.path.exists(path):
                problems.append(f"missing {path}")
    return problems


def check_timing():
    """Check the timing file has a row for each search and a total.

    Returns:
        A list of problem messages, empty if none.
    """
    if not os.path.exists(TIMING_PATH):
        return [f"missing {TIMING_PATH}"]
    with open(TIMING_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    searches = [row for row in rows if row["n"] != "total"]
    problems = []
    if len(searches) != len(jobs()):
        problems.append(f"expected {len(jobs())} search rows, "
                        f"found {len(searches)}")
    if len(rows) - len(searches) != 1:
        problems.append("expected exactly one total row")
    for row in searches:
        if row["status"] == "error":
            problems.append(f"search failed: n={row['n']} m={row['m']} "
                            f"k={row['k']} seed={row['seed']} "
                            f"(see runs/pilot.log)")
    return problems


def check_final(n, m, k, seed, budget):
    """Check final.json records the budget and the start.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        budget: The budget the run should have made.

    Returns:
        A list of problem messages, empty if none.
    """
    where = f"n={n} m={m} k={k} seed={seed}"
    with open(output_path(n, m, k, seed, "final.json")) as f:
        final = json.load(f)
    problems = []
    if final["valid"] != budget:
        problems.append(f"{where}: valid {final['valid']} != budget {budget}")
    if (final["start_m"], final["start_k"]) != (m, k):
        problems.append(f"{where}: recorded start differs")
    return problems


def check_chain(n, m, k, seed, budget):
    """Check every logged improvement against the one before it.

    The current graph is kept as a set and updated from each row's removed
    and added edges. On every row, this checks that the removed edges were
    present, that the added edges were not, that the stored m, k and score
    agree with the chain, and that each row improves the score. On sampled
    rows and the last row, it also checks the full edge list, reachability,
    the negative-cycle flag, and the BFD score.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        budget: The budget the run should have made.

    Returns:
        A list of problem messages, empty if none.
    """
    where = f"n={n} m={m} k={k} seed={seed}"
    path = output_path(n, m, k, seed, "improvements.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    start_edges, start_score, _ = start_graph(n, seed, m, k)
    graph = {tuple(e) for e in start_edges}
    negatives = sum(1 for e in graph if e[2] < 0)
    problems = []
    prev_score = start_score
    prev_valid = 0
    for index, row in enumerate(rows):
        at = f"{where} valid={row['valid']}"
        valid = int(row["valid"])
        if valid <= prev_valid or valid > budget:
            problems.append(f"{at}: valid count out of order or over budget")
        prev_valid = valid
        if int(row["score_before"]) != prev_score:
            problems.append(f"{at}: score_before does not continue the chain")
        if int(row["score_after"]) <= int(row["score_before"]):
            problems.append(f"{at}: row does not improve the score")
        for e in json.loads(row["removed"]):
            e = tuple(e)
            if e not in graph:
                problems.append(f"{at}: removed edge {e} was not present")
            else:
                graph.discard(e)
                negatives -= e[2] < 0
        for e in json.loads(row["added"]):
            e = tuple(e)
            if e in graph:
                problems.append(f"{at}: added edge {e} was already present")
            else:
                graph.add(e)
                negatives += e[2] < 0
        if len(graph) != int(row["m"]):
            problems.append(f"{at}: stored m differs")
        if negatives != int(row["k"]):
            problems.append(f"{at}: stored k differs")
        if index % RESCORE_EVERY == 0 or index == len(rows) - 1:
            edges = [tuple(e) for e in json.loads(row["edges"])]
            if set(edges) != graph:
                problems.append(f"{at}: edges column differs from the chain")
            if not reachable_from_source(n, edges):
                problems.append(f"{at}: a vertex is unreachable")
            score, has_negative_cycle = score_graph(n, edges)
            if has_negative_cycle:
                problems.append(f"{at}: has a negative cycle")
            elif score != int(row["score_after"]):
                problems.append(f"{at}: stored score differs")
        prev_score = int(row["score_after"])
    with open(output_path(n, m, k, seed, "final.json")) as f:
        final_score = json.load(f)["final_score"]
    if final_score != prev_score:
        problems.append(f"{where}: final_score differs from the last row")
    return problems


def run_each(check):
    """Run one check for every search.

    Args:
        check: A function taking (n, m, k, seed, budget) and returning
            problems.

    Returns:
        A list of all the problem messages.
    """
    problems = []
    for job in jobs():
        problems.extend(check(*job))
    return problems


def main():
    """Run every check, print the results, and return the exit status.

    Returns:
        0 if every check passes, otherwise 1.
    """
    checks = [
        ("folders and output files", check_folders),
        ("timing file", check_timing),
        ("final.json records the budget and start",
         lambda: run_each(check_final)),
        ("logged chains valid and consistent",
         lambda: run_each(check_chain)),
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
