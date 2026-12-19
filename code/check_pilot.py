"""Check the results of the unguided runs made by pilot.py.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/check_pilot.py                 (all sets)
    caffeinate -is python code/check_pilot.py train           (one set)
    caffeinate -is python code/check_pilot.py valid --prefix calib

Searches whose folder does not exist yet are reported as not run and
skipped. Each check prints PASS or FAIL, and the script exits with status
1 if any check fails. It is a checking script, not a unit test file.

Checks:
- folders and output files: each run search has its three files.
- timing file: each run search has a row, with no error status.
- replay: children.csv.gz is replayed in order from the start graph. Every
  row must follow the rules: one move per child; the move matches the
  current graph; increase goes up and decrease goes down within the
  sign's range; a flip is exactly w -> -w and allowed by the k counter;
  no weight is 0; k stays within 1 of the target; the logged k is right;
  only "cycle" is an invalid reason; each child is accepted exactly when
  it is valid and scores higher; improvements.csv matches the accepted
  children. A sample of children (every RESCORE_EVERY-th row, and the
  last) is rescored with BFD, comparing the cycle flag, the score and
  all seven counts. The counts, the final graph's score and k, the
  redraw cap, the start graph and the best graph with k = target must
  all match final.json.
- stopping rule: a fixed-budget run must spend its whole budget (unless
  it hit the redraw cap); a run with patience must stop at the first
  check where hill.should_stop is true, or at its maximum budget, and
  final.json must record why it stopped.
- saved features: the slack of every edge in the start and best graphs
  is never negative.
- seeds: the training, validation and test seeds never overlap.

Reported, not checked: for fixed-budget runs, those that made no
improvement in their last tenth of the budget (stalled); for runs with
patience, how many stopped by patience and how many reached their
maximum; and runs that hit the redraw cap.
"""

import argparse
import csv
import gzip
import json
import os
import sys

from hill import REDRAW_CAP, search_folder, should_stop, start_graph
from log_format import WORK_KEYS, Child
from pilot import BINS, PREFIX, SETS, TIMING_PATH, jobs, seeds_for
from search import (
    DECREASE, FLIP, INCREASE, W_HIGH, W_LOW, W_POS_LOW, count_negative,
    measure_graph, move_options,
)

MAX_PROBLEMS_SHOWN = 10
RESCORE_EVERY = 500      # rescoring is the slow part, so sample rows
# A graph's edge list can be longer than csv's default field limit.
csv.field_size_limit(sys.maxsize)


def output_path(n, m, k, seed, prefix, name):
    """Return the path of one output file of a search.

    Args:
        n: The number of vertices.
        m: The number of edges.
        k: The number of negative edges.
        seed: The seed.
        prefix: The folder prefix.
        name: The file name, such as children.csv.gz.

    Returns:
        The path as a string.
    """
    return os.path.join(search_folder(n, m, k, seed, prefix), name)


def ran(job, prefix):
    """Return True if the search of a job has a folder.

    Args:
        job: A tuple (set_name, n, m, k, seed, budget) from pilot.jobs.
        prefix: The folder prefix.

    Returns:
        True if the folder exists.
    """
    _, n, m, k, seed, _ = job
    return os.path.isdir(search_folder(n, m, k, seed, prefix))


def check_folders(run_jobs, prefix):
    """Check that every run search folder has its three output files.

    Args:
        run_jobs: The jobs whose folders exist.
        prefix: The folder prefix.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    for _, n, m, k, seed, _ in run_jobs:
        for name in ("children.csv.gz", "improvements.csv", "final.json"):
            path = output_path(n, m, k, seed, prefix, name)
            if not os.path.exists(path):
                problems.append(f"missing {path}")
    return problems


def check_timing(run_jobs, prefix):
    """Check the timing file has a row for each run search, with no error.

    Args:
        run_jobs: The jobs whose folders exist.
        prefix: The folder prefix.

    Returns:
        A list of problem messages, empty if none.
    """
    path = TIMING_PATH if prefix == PREFIX else f"runs/{prefix}_timing.csv"
    if not os.path.exists(path):
        return [f"missing {path}"]
    with open(path, newline="") as f:
        by_key = {(r["n"], r["m"], r["k"], r["seed"]): r
                  for r in csv.DictReader(f)}
    problems = []
    for _, n, m, k, seed, _ in run_jobs:
        row = by_key.get((str(n), str(m), str(k), str(seed)))
        if row is None:
            problems.append(f"no timing row for n={n} m={m} k={k} "
                            f"seed={seed}")
        elif row["status"] == "error":
            problems.append(f"search failed: n={n} m={m} k={k} "
                            f"seed={seed} (see runs/pilot.log)")
    return problems


def _check_move(at, edges, position, child, k_now, target):
    """Check one logged move against the current graph and the rules.

    Args:
        at: A label for messages.
        edges: The current edge list.
        position: Maps (u, v) to its index in edges.
        child: The Child read from children.csv.gz.
        k_now: The current graph's k.
        target: The start graph's k.

    Returns:
        A tuple (problems, index, w_new): the problem messages, and the
        edge index and new weight (index is None if the move is unusable).
    """
    problems = []
    if child.kind == "subset" or len(child.moves) != 1:
        return [f"{at}: unguided child must have one move"], None, None
    (u, v, w_old, w_new), = child.moves
    if (u, v) not in position:
        return [f"{at}: edge ({u}, {v}) is not in the graph"], None, None
    j = position[(u, v)]
    if edges[j][2] != w_old:
        problems.append(f"{at}: w_old {w_old} is not the current weight")
    if w_new == 0 or not W_LOW <= w_new <= W_HIGH:
        problems.append(f"{at}: new weight {w_new} is 0 or out of range")
    if child.kind not in move_options(w_old, k_now, target):
        problems.append(f"{at}: {child.kind} not allowed for weight "
                        f"{w_old} at k = {k_now}")
    if child.kind == INCREASE and not (w_new > w_old
                                       and (w_new < 0) == (w_old < 0)):
        problems.append(f"{at}: increase did not go up within its sign")
    if child.kind == DECREASE and not (w_new < w_old
                                       and (w_new < 0) == (w_old < 0)):
        problems.append(f"{at}: decrease did not go down within its sign")
    if child.kind == FLIP and w_new != -w_old:
        problems.append(f"{at}: flip is not w -> -w")
    if child.kind != FLIP and w_new > 0 and w_new < W_POS_LOW:
        problems.append(f"{at}: positive weight below {W_POS_LOW}")
    return problems, j, w_new


def check_run(job, prefix):
    """Replay one search's logs and check them against the rules.

    Args:
        job: A tuple (set_name, n, m, k, seed, budget) from pilot.jobs.
        prefix: The folder prefix.

    Returns:
        A list of problem messages, empty if none.
    """
    _, n, m, k, seed, budget = job
    where = f"n={n} m={m} k={k} seed={seed}"
    # "rt" = read text; gzip decompresses as the rows are read.
    with gzip.open(output_path(n, m, k, seed, prefix, "children.csv.gz"),
                   "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(output_path(n, m, k, seed, prefix, "improvements.csv"),
              newline="") as f:
        improvements = list(csv.DictReader(f))
    with open(output_path(n, m, k, seed, prefix, "final.json")) as f:
        final = json.load(f)

    start, score, _ = start_graph(n, seed, m, k)
    edges = list(start)
    position = {(u, v): i for i, (u, v, _) in enumerate(edges)}
    target = count_negative(start)
    k_now = target
    best_edges, best_score = list(start), score
    accepted = valid = invalid = in_a_row = next_improvement = 0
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
        if child.parent != accepted:
            problems.append(f"{at}: parent {child.parent} != {accepted} "
                            f"accepted so far")
        move_problems, j, w_new = _check_move(at, edges, position, child,
                                              k_now, target)
        problems.extend(move_problems)
        if j is None:
            continue
        dk = (1 if w_new < 0 else -1) if child.kind == FLIP else 0
        if child.k != k_now + dk:
            problems.append(f"{at}: logged k {child.k} != {k_now + dk}")
        if abs(child.k - target) > 1:
            problems.append(f"{at}: k {child.k} more than 1 from target")
        if child.invalid not in ("", "cycle"):
            problems.append(f"{at}: unguided invalid reason must be cycle")

        if child.invalid:
            invalid += 1
            in_a_row += 1
            if child.accepted:
                problems.append(f"{at}: invalid child was accepted")
        else:
            valid += 1
            in_a_row = 0
            if child.accepted != (child.score > score):
                problems.append(f"{at}: accepted flag does not match "
                                f"score {child.score} vs {score}")

        sampled = index % RESCORE_EVERY == 0 or index == len(rows) - 1
        child_edges = list(edges)
        child_edges[j] = (edges[j][0], edges[j][1], w_new)
        if sampled:
            rescored, has_cycle, work = measure_graph(n, child_edges)
            if has_cycle != bool(child.invalid):
                problems.append(f"{at}: negative-cycle flag differs")
            elif not child.invalid:
                if rescored != child.score:
                    problems.append(f"{at}: stored score differs")
                if any(work[key] != child.work[key] for key in WORK_KEYS):
                    problems.append(f"{at}: stored BFD counts differ")

        if child.accepted and not child.invalid:
            if next_improvement >= len(improvements):
                problems.append(f"{at}: accepted but no improvements row")
            else:
                imp = improvements[next_improvement]
                next_improvement += 1
                if int(imp["attempts"]) != child.child:
                    problems.append(f"{at}: improvements row points "
                                    f"elsewhere")
                if int(imp["valid"]) != valid:
                    problems.append(f"{at}: valid count differs from "
                                    f"improvements")
                if (int(imp["score_before"]) != score
                        or int(imp["score_after"]) != child.score):
                    problems.append(f"{at}: improvements scores differ")
            accepted += 1
            edges, score, k_now = child_edges, child.score, child.k
            if k_now == target and score > best_score:
                best_edges, best_score = list(edges), score

    if next_improvement != len(improvements):
        problems.append(f"{where}: improvements rows not all matched")
    hit_cap = in_a_row >= REDRAW_CAP
    problems.extend(_check_stopping(where, final, valid, hit_cap,
                                    [int(r["valid"]) for r in improvements]))
    expected = {
        "attempts": len(rows), "valid": valid, "invalid": invalid,
        "improvements": accepted_count(rows), "final_score": score,
        "final_k": k_now, "best_score": best_score, "hit_cap": hit_cap,
        "budget": budget,
    }
    for key, value in expected.items():
        if final.get(key) != value:
            problems.append(f"{where}: final.json {key} = {final.get(key)}, "
                            f"replay gives {value}")
    if [tuple(e) for e in final["start_edges"]] != start:
        problems.append(f"{where}: stored start graph differs")
    if [tuple(e) for e in final["best_edges"]] != best_edges:
        problems.append(f"{where}: stored best graph differs from replay")
    if count_negative(best_edges) != target:
        problems.append(f"{where}: best graph's k is not the target")
    return problems


def _check_stopping(where, final, valid, hit_cap, accepted_at):
    """Check that a run stopped exactly when its rule says it should.

    Args:
        where: A label for messages.
        final: The run's final.json, as a dict.
        valid: The number of valid children found by the replay.
        hit_cap: True if the replay ended with REDRAW_CAP invalid in a row.
        accepted_at: For each accepted child, the valid count when it
            was accepted (the "valid" column of improvements.csv).

    Returns:
        A list of problem messages, empty if none.
    """
    budget, patience = final["budget"], final.get("patience")
    if hit_cap:
        expected = "cap"
    elif valid == budget:
        expected = "budget"
    else:
        expected = "patience"
    problems = []
    if final.get("stopped_by") != expected:
        problems.append(f"{where}: stopped_by is {final.get('stopped_by')},"
                        f" replay says {expected}")
    if expected == "cap":
        return problems
    if patience is None:
        if valid != budget:
            problems.append(f"{where}: {valid} valid children, budget "
                            f"{budget}")
        return problems
    # With patience: replay every check. Before the stop, should_stop
    # must be false at every check; at a patience stop, true.
    fraction = final.get("fraction")
    if expected == "patience" and valid % patience != 0:
        problems.append(f"{where}: stopped by patience at {valid}, not at "
                        f"the end of a block")
        return problems
    last_check = valid if expected == "patience" else valid - 1
    for check in range(patience, last_check + 1, patience):
        last_accept = max((v for v in accepted_at if v <= check), default=0)
        stop = should_stop(check, last_accept, patience, fraction)
        if check < valid and stop:
            problems.append(f"{where}: should have stopped at {check}")
            break
        if check == valid and expected == "patience" and not stop:
            problems.append(f"{where}: stopped at {valid} too early")
    return problems


def accepted_count(rows):
    """Return the number of rows marked accepted.

    Args:
        rows: The rows of children.csv.gz, as dicts.

    Returns:
        The count of rows with accepted = 1.
    """
    return sum(1 for row in rows if row["accepted"] == "1")


def check_features(run_jobs, prefix):
    """Check that no saved slack is negative, in start and best graphs.

    A negative slack would mean the saved distances are wrong.

    Args:
        run_jobs: The jobs whose folders exist.
        prefix: The folder prefix.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    for _, n, m, k, seed, _ in run_jobs:
        with open(output_path(n, m, k, seed, prefix, "final.json")) as f:
            final = json.load(f)
        for name in ("start_features", "best_features"):
            if min(final[name]["slack"]) < 0:
                problems.append(f"n={n} m={m} k={k} seed={seed}: negative "
                                f"slack in {name}")
    return problems


def check_seeds():
    """Check that the training, validation and test seeds never overlap.

    Returns:
        A list of problem messages, empty if none.
    """
    problems = []
    for m, _ in BINS:
        train = set(seeds_for("train", m))
        valid = set(seeds_for("valid", m))
        test = set(seeds_for("test", m))
        if train & valid or train & test or valid & test:
            problems.append(f"m={m}: seed sets overlap")
    return problems


def report(run_jobs, prefix):
    """Print the stalled runs and the runs that hit the redraw cap.

    A run is stalled if it made no improvement in its last tenth of the
    budget. Stalls are expected, so they are reported, not failed.

    Args:
        run_jobs: The jobs whose folders exist.
        prefix: The folder prefix.
    """
    stalled, capped = [], []
    fixed = by_patience = at_maximum = 0
    for _, n, m, k, seed, budget in run_jobs:
        label = f"m={m} k={k} seed={seed}"
        with open(output_path(n, m, k, seed, prefix, "final.json")) as f:
            final = json.load(f)
        if final["hit_cap"]:
            capped.append(label)
        if final.get("patience"):
            # Patience runs stop when they stall, so count how they ended.
            if final["stopped_by"] == "patience":
                by_patience += 1
            elif final["stopped_by"] == "budget":
                at_maximum += 1
            continue
        fixed += 1
        with open(output_path(n, m, k, seed, prefix, "improvements.csv"),
                  newline="") as f:
            late = [r for r in csv.DictReader(f)
                    if int(r["valid"]) > 0.9 * budget]
        if not late:
            stalled.append(label)
    if fixed:
        print(f"fixed budget, stalled (no gain in last tenth): "
              f"{len(stalled)} of {fixed}")
    if by_patience or at_maximum:
        print(f"with patience: {by_patience} stopped by patience, "
              f"{at_maximum} reached the maximum budget")
    print(f"hit the redraw cap: {len(capped)}"
          + (f" ({', '.join(capped[:MAX_PROBLEMS_SHOWN])})" if capped
             else ""))


def main(argv):
    """Run every check, print the results, and return the exit status.

    Args:
        argv: The command-line arguments, without the program name.

    Returns:
        0 if every check passes, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", choices=SETS)
    parser.add_argument("--prefix", default=PREFIX)
    args = parser.parse_args(argv)
    sets = tuple(args.sets) or SETS
    # The budget in a job only names the expected value; read the real
    # budget from each run's final.json instead, so trial runs check too.
    all_jobs = jobs(sets)
    run_jobs = []
    for job in all_jobs:
        if ran(job, args.prefix):
            _, n, m, k, seed, _ = job
            path = output_path(n, m, k, seed, args.prefix, "final.json")
            budget = job[5]
            if os.path.exists(path):
                with open(path) as f:
                    budget = json.load(f).get("budget", budget)
            run_jobs.append((*job[:5], budget))
    print(f"not run yet: {len(all_jobs) - len(run_jobs)} of "
          f"{len(all_jobs)} searches")
    checks = [
        ("folders and output files",
         lambda: check_folders(run_jobs, args.prefix)),
        ("timing file", lambda: check_timing(run_jobs, args.prefix)),
        ("replay of every run",
         lambda: [p for job in run_jobs for p in check_run(job,
                                                           args.prefix)]),
        ("saved features", lambda: check_features(run_jobs, args.prefix)),
        ("seeds do not overlap", check_seeds),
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
    report(run_jobs, args.prefix)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
