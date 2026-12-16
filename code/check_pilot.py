"""Check the results of a pilot run.

Run with: python check_pilot.py          (all sizes)
          python check_pilot.py 32       (only the sizes listed)

Run it from the project folder, the one that holds runs/. Searches whose
folder does not exist yet are reported as not run and skipped. Each check
prints PASS or FAIL, and the script exits with status 1 if any check fails.

Checks:
- folders and output files: each run search has its three files;
- timing file: each run search has a row, with no error status;
- children and improvements replay: for each search, children.csv is
  replayed in order, keeping the current graph in hill.py's edge order.
  Child numbers and parent counts are consistent, every edit keeps its
  sign and changes the weight, each accepted child matches its row in
  improvements.csv and raises the score, and the valid and invalid counts
  match final.json and the budget. On a sample of children (every
  RESCORE_EVERY-th row, and the last) the child graph is rescored with BFD.
- baseline starts match training: every size has the same m/n and k/n
  ratios as the training size;
- training reads only training data: the training size is 32, and the
  training and validation seeds do not overlap;
- baseline still improving at the end: each search improved at least once
  in its last tenth of valid children.

It is a checking script, not a unit test file.
"""

import csv
import json
import os
import sys

from hill import search_folder, start_graph
from log_format import Child
from pilot import PREFIX, SIZES, TIMING_PATH, jobs, starts
from ranker_data import TRAIN_N, TRAIN_SEEDS, VALID_SEEDS
from search import reachable_from_source, score_graph

MAX_PROBLEMS_SHOWN = 10
# A graph's edge list can be longer than csv's default field limit.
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
        name: The file name, such as children.csv.

    Returns:
        The path as a string.
    """
    return os.path.join(search_folder(n, m, k, seed, PREFIX), name)


def check_folders(sizes=None):
    """Check that every run search folder has its output files.

    A search with no folder at all is reported as not run, not as missing.

    Args:
        sizes: The sizes to check, or None for all.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    for n, m, k, seed, _ in jobs(sizes):
        if not os.path.isdir(search_folder(n, m, k, seed, PREFIX)):
            continue
        for name in ("children.csv", "improvements.csv", "final.json"):
            path = output_path(n, m, k, seed, name)
            if not os.path.exists(path):
                problems.append(f"missing {path}")
    return problems


def check_timing(sizes=None):
    """Check the timing file has a row for each run search, with no error.

    A search with no folder yet is not expected in the file. Rows from
    other sizes are ignored, and the total rows are not counted.

    Args:
        sizes: The sizes to check, or None for all.

    Returns:
        A list of problem messages, empty if none.
    """
    if not os.path.exists(TIMING_PATH):
        return [f"missing {TIMING_PATH}"]
    with open(TIMING_PATH, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["n"] != "total"]
    by_key = {(r["n"], r["m"], r["k"], r["seed"]): r for r in rows}
    problems = []
    for n, m, k, seed, _ in jobs(sizes):
        if not os.path.isdir(search_folder(n, m, k, seed, PREFIX)):
            continue
        key = (str(n), str(m), str(k), str(seed))
        row = by_key.get(key)
        if row is None:
            problems.append(f"no timing row for n={n} m={m} k={k} "
                            f"seed={seed}")
        elif row["status"] == "error":
            problems.append(f"search failed: n={n} m={m} k={k} "
                            f"seed={seed} (see runs/pilot.log)")
    return problems


def check_run(n, m, k, seed, budget):
    """Replay one search's children and check them against its logs.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        budget: The number of valid children the run should make.

    Returns:
        A list of problem messages, empty if none.
    """
    where = f"n={n} m={m} k={k} seed={seed}"
    with open(output_path(n, m, k, seed, "children.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(output_path(n, m, k, seed, "improvements.csv"),
              newline="") as f:
        improvements = list(csv.DictReader(f))
    with open(output_path(n, m, k, seed, "final.json")) as f:
        final = json.load(f)

    edges, start_score, _ = start_graph(n, seed, m, k)
    edges = [tuple(e) for e in edges]
    position = {(u, v): i for i, (u, v, _) in enumerate(edges)}
    current_score = start_score
    accepted_so_far = 0
    valid_so_far = invalid_so_far = 0
    next_improvement = 0
    problems = []

    for index, row in enumerate(rows):
        try:
            child = Child.from_row(row)
        except ValueError as error:
            problems.append(f"{where} row {index + 1}: {error}")
            continue
        at = f"{where} child={child.child}"
        if child.child != index + 1:
            problems.append(f"{at}: child numbers out of order")
        if child.parent != accepted_so_far:
            problems.append(f"{at}: parent {child.parent} != "
                            f"{accepted_so_far} accepted so far")
        key = (child.u, child.v)
        if key not in position:
            problems.append(f"{at}: edge {key} is not in the graph")
            continue
        j = position[key]
        if edges[j][2] != child.w_old:
            problems.append(f"{at}: w_old {child.w_old} is not the "
                            f"current weight")
        if child.w_new == child.w_old:
            problems.append(f"{at}: weight did not change")
        if (child.w_old < 0) != (child.w_new < 0):
            problems.append(f"{at}: sign changed, so k is not fixed")
        if child.w_new < -1000 or child.w_new > 1000:
            problems.append(f"{at}: new weight {child.w_new} is out of range")

        if child.invalid:
            invalid_so_far += 1
            if child.accepted:
                problems.append(f"{at}: invalid child was accepted")
        else:
            valid_so_far += 1

        sampled = index % RESCORE_EVERY == 0 or index == len(rows) - 1
        child_edges = None
        if sampled or (child.accepted and not child.invalid):
            child_edges = list(edges)
            child_edges[j] = (child.u, child.v, child.w_new)
        if sampled:
            rescored, has_cycle = score_graph(n, child_edges)
            if has_cycle != child.invalid:
                problems.append(f"{at}: negative-cycle flag differs")
            if not child.invalid and rescored != child.score:
                problems.append(f"{at}: stored score differs from rescore")
            if not child.invalid and not reachable_from_source(n, child_edges):
                problems.append(f"{at}: a vertex is unreachable")

        if child.accepted and not child.invalid:
            if next_improvement >= len(improvements):
                problems.append(f"{at}: accepted but no improvements row left")
                continue
            imp = improvements[next_improvement]
            next_improvement += 1
            if child.score <= current_score:
                problems.append(f"{at}: accepted child does not raise score")
            if int(imp["attempts"]) != child.child:
                problems.append(f"{at}: improvements row points elsewhere")
            if int(imp["valid"]) != valid_so_far:
                problems.append(f"{at}: valid count differs from improvements")
            if int(imp["score_before"]) != current_score:
                problems.append(f"{at}: score_before does not continue chain")
            if int(imp["score_after"]) != child.score:
                problems.append(f"{at}: score_after differs from child")
            if json.loads(imp["removed"]) != [[child.u, child.v, child.w_old]]:
                problems.append(f"{at}: removed edge differs")
            if json.loads(imp["added"]) != [[child.u, child.v, child.w_new]]:
                problems.append(f"{at}: added edge differs")
            if int(imp["k"]) != k or int(imp["m"]) != m:
                problems.append(f"{at}: stored m or k differs")
            edges[j] = (child.u, child.v, child.w_new)
            current_score = child.score
            accepted_so_far += 1

    if next_improvement != len(improvements):
        problems.append(f"{where}: improvements rows not all matched")
    if len(rows) != int(final["attempts"]):
        problems.append(f"{where}: children rows differ from attempts")
    if valid_so_far != budget or int(final["valid"]) != budget:
        problems.append(
            f"{where}: valid children do not reach budget {budget}"
        )
    if invalid_so_far != int(final["invalid"]):
        problems.append(f"{where}: invalid count differs from final.json")
    if accepted_so_far != int(final["improvements"]):
        problems.append(f"{where}: improvements count differs from final.json")
    if current_score != int(final["final_score"]):
        problems.append(f"{where}: final_score differs from the chain")
    if (final["start_m"], final["start_k"]) != (m, k):
        problems.append(f"{where}: recorded start differs")
    return problems


def check_starts(sizes=None):
    """Check that every size has the same m/n and k/n ratios as training.

    Because the ratios are shared, a test graph has the same average degree
    and negative share as a training graph, just larger.

    Args:
        sizes: The sizes to check, or None for all.

    Returns:
        A list of problem messages, empty if none.
    """
    reference = {(m / TRAIN_N, k / TRAIN_N) for m, k in starts(TRAIN_N)}
    problems = []
    for n in sorted(sizes or SIZES):
        ratios = {(m / n, k / n) for m, k in starts(n)}
        if ratios != reference:
            problems.append(f"n={n}: m/n and k/n differ from training")
    return problems


def check_isolation():
    """Check that the training reader never reads a test size or seed.

    Two graphs of different sizes cannot be the same graph, so the risk is
    in the data flow: the training split must read n = 32 only, and its
    seeds must not overlap the validation seed.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    if TRAIN_N != 32:
        problems.append("training size is not n = 32")
    if set(TRAIN_SEEDS) & set(VALID_SEEDS):
        problems.append("a seed is both training and validation")
    if any(n == TRAIN_N for n in SIZES if n != TRAIN_N):
        problems.append("a test size equals the training size")
    return problems


def check_still_improving(n, m, k, seed, budget):
    """Check the search still improved in its last tenth of the budget.

    A baseline that stopped improving early says little about the budget,
    and every guided arm would look better by comparison.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        budget: The number of valid children the run made.

    Returns:
        A list of problem messages, empty if none.
    """
    with open(output_path(n, m, k, seed, "improvements.csv"),
              newline="") as f:
        rows = list(csv.DictReader(f))
    late = [row for row in rows if int(row["valid"]) > 0.9 * budget]
    if not late:
        return [f"n={n} m={m} k={k} seed={seed}: no improvement in the "
                f"last tenth of the budget"]
    return []


def run_each(check, sizes=None):
    """Run one check for every search of the chosen sizes.

    Searches whose folder does not exist yet are skipped, and counted in
    the output as not run.

    Args:
        check: A function taking (n, m, k, seed, budget) and returning
            problems.
        sizes: The sizes to check, or None for all.

    Returns:
        A list of all the problem messages.
    """
    problems = []
    for job in jobs(sizes):
        if not os.path.isdir(search_folder(job[0], job[1], job[2], job[3],
                                           PREFIX)):
            continue
        problems.extend(check(*job))
    return problems


def main(argv):
    """Run every check, print the results, and return the exit status.

    Args:
        argv: Optional sizes to check, such as ["32"]. None or empty means
            all sizes.

    Returns:
        0 if every check passes, otherwise 1.
    """
    sizes = [int(a) for a in argv] or None
    if sizes is not None and any(n not in SIZES for n in sizes):
        raise SystemExit(f"sizes must be among {sorted(SIZES)}")
    not_run = [job for job in jobs(sizes)
               if not os.path.isdir(search_folder(job[0], job[1], job[2],
                                                  job[3], PREFIX))]
    print(f"not run yet: {len(not_run)} of {len(jobs(sizes))} searches")
    checks = [
        ("folders and output files", lambda: check_folders(sizes)),
        ("timing file", lambda: check_timing(sizes)),
        ("children and improvements replay",
         lambda: run_each(check_run, sizes)),
        ("baseline starts match training",
         lambda: check_starts(sizes)),
        ("training reads only training data", check_isolation),
        ("baseline still improving at the end",
         lambda: run_each(check_still_improving, sizes)),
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
    sys.exit(main(sys.argv[1:]))
