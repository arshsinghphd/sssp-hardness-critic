"""Hill-climbing searches: unguided, and guided by a trained model.

The search keeps one graph and tries one weight change per attempt (see
search.change_weight). m and k stay fixed, and no edge is removed, so the
only way a child can be invalid is a negative cycle, which BFD detects.

A child is valid when BFD finds no negative cycle. A valid child replaces the
current graph only if its score is strictly higher. The budget counts valid
children scored. Invalid children are logged but do not count toward it.

Unguided (the baseline): each attempt is one random edit.

Guided: each step draws GUIDED_CANDIDATES random edits, a trained model
ranks them, and only the top-ranked one is scored with BFD. The model is
loaded from a saved file, and it is never trained here.

Usage:
    python hill.py N M K SEED BUDGET
    python hill.py N M K SEED BUDGET --reader gnn --model runs/models/x.pt

M and K are the edges and negative edges of the starting graph.

Files written to runs/<prefix>_n<N>_m<M>_k<K>_seed<SEED>/:

- children.csv: one row for every child tried that was scored or found
  invalid (see log_format). Rows with the same parent form one candidate
  set. Guided runs log only the child the model chose.
- improvements.csv: one row per accepted child, with the removed and added
  edges, the scores before and after, and the seven BFD counts.
- final.json: the start, the final score and the counts.
"""

import argparse
import csv
import json
import os
import random
import sys
import time

from features import parent_features
from graphs import random_graph
from log_format import CHILDREN_COLUMNS, Child
from search import change_weight, measure_graph, reachable_from_source

WORK_KEYS = [
    "rounds", "scans", "relaxations", "updates",
    "heapified", "pops", "pushes",
]

IMPROVEMENT_COLUMNS = [
    "valid", "attempts", "removed", "added",
    "score_before", "score_after", "gain", "n", "m", "k",
    "seconds", *WORK_KEYS,
]

GUIDED_CANDIDATES = 64
W_SCALE = 1000.0  # must match models.W_SCALE


def start_graph(n, seed, m, k):
    """Return a valid starting graph with its score and raw BFD counts.

    Args:
        n: The number of vertices.
        seed: The seed for random_graph.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.

    Returns:
        A tuple (edges, score, work).

    Raises:
        RuntimeError: If the generated graph is not valid.
    """
    edges = [tuple(e) for e in random_graph(n, m, k, seed=seed)]
    score, has_negative_cycle, work = measure_graph(n, edges)
    if has_negative_cycle or not reachable_from_source(n, edges):
        raise RuntimeError("the starting graph is not valid")
    return edges, score, work


def changed_edges(parent, child):
    """Return the edges removed from and added to a graph by one change.

    Args:
        parent: The edge list before the change.
        child: The edge list after the change.

    Returns:
        A tuple (removed, added) of sorted lists of (u, v, w) triples.
    """
    before = {tuple(e) for e in parent}
    after = {tuple(e) for e in child}
    return sorted(before - after), sorted(after - before)


def negative_count(edges):
    """Return the number of negative edges in a graph.

    Args:
        edges: The edge list, as (u, v, w) triples.

    Returns:
        The count of edges with a weight below zero.
    """
    return sum(1 for _, _, w in edges if w < 0)


def search_folder(n, m, k, seed, prefix="run"):
    """Return the output folder for one start and seed.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        prefix: The folder prefix, so that different runs do not share a
            folder.

    Returns:
        The folder path, such as runs/run_n32_m64_k8_seed0.
    """
    return f"runs/{prefix}_n{n}_m{m}_k{k}_seed{seed}"


def _open_outputs(folder):
    """Create the folder and open the two per-child files for writing.

    Args:
        folder: The output folder.

    Returns:
        A tuple (children_file, improvements_file, children_writer,
        improvements_writer), with the header rows already written.
    """
    os.makedirs(folder, exist_ok=True)
    children_file = open(f"{folder}/children.csv", "w", newline="")
    improvements_file = open(f"{folder}/improvements.csv", "w", newline="")
    children = csv.writer(children_file)
    improvements = csv.writer(improvements_file)
    children.writerow(CHILDREN_COLUMNS)
    improvements.writerow(IMPROVEMENT_COLUMNS)
    return children_file, improvements_file, children, improvements


def _write_summary(folder, n, m, k, seed, counts, extra=None):
    """Write final.json for one search.

    Args:
        folder: The output folder.
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the search.
        counts: A dict with valid, invalid, attempts, improvements,
            final_score and seconds.
        extra: Optional dict of extra keys, such as the reader used.
    """
    summary = {"n": n, "start_m": m, "start_k": k, "seed": seed, **counts}
    if extra:
        summary.update(extra)
    with open(f"{folder}/final.json", "w") as f:
        json.dump(summary, f, indent=2)


def hill_climb(n, m, k, seed, budget, prefix="run"):
    """Change one weight at a time, at random, until budget children are valid.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the random generator and the starting graph.
        budget: The number of valid children to score.
        prefix: The folder prefix for the output files.

    Returns:
        The folder that holds the output files.
    """
    rng = random.Random(seed)
    folder = search_folder(n, m, k, seed, prefix)
    edges, score, _ = start_graph(n, seed, m, k)
    attempts = valid = invalid = accepted = 0
    began = time.perf_counter()
    cf, imf, children, improvements = _open_outputs(folder)
    try:
        while valid < budget:
            attempts += 1
            child = change_weight(n, edges, rng)
            removed, added = changed_edges(edges, child)
            (u, v, w_old), = removed
            (_, _, w_new), = added
            child_score, has_negative_cycle, work = measure_graph(n, child)
            if has_negative_cycle:
                invalid += 1
                children.writerow(Child(
                    attempts, accepted, u, v, w_old, w_new,
                    True, None, False,
                ).to_row())
                continue
            valid += 1
            is_better = child_score > score
            children.writerow(Child(
                attempts, accepted, u, v, w_old, w_new,
                False, child_score, is_better,
            ).to_row())
            if not is_better:
                continue
            accepted += 1
            improvements.writerow([
                valid, attempts,
                json.dumps([list(e) for e in removed]),
                json.dumps([list(e) for e in added]),
                score, child_score, child_score - score,
                n, len(child), negative_count(child),
                round(time.perf_counter() - began, 3),
                *[work[key] for key in WORK_KEYS],
            ])
            edges, score = child, child_score
    finally:
        cf.close()
        imf.close()
    _write_summary(folder, n, m, k, seed, {
        "valid": valid, "invalid": invalid, "attempts": attempts,
        "improvements": accepted, "final_score": score,
        "seconds": round(time.perf_counter() - began, 3),
    })
    return folder


def _graph_input(n, edges):
    """Return the parent graph and its global features as tensors.

    Mirrors the parent-side part of models.make_example, so the guided
    search sees the same inputs the model was trained on.

    Args:
        n: The number of vertices.
        edges: The current graph's edge list, as (u, v, w) triples.

    Returns:
        A models.GraphInput.
    """
    import torch
    from models import GraphInput

    feats = parent_features(n, edges)
    uv = torch.tensor([[u, v] for u, v, _ in edges], dtype=torch.long)
    w = torch.tensor([float(w) for _, _, w in edges])
    dist = torch.tensor(feats["dist"], dtype=torch.float) / (n * W_SCALE)
    neg = torch.tensor(feats["neg"], dtype=torch.float) / n
    on_sp = torch.tensor(feats["on_sp"], dtype=torch.float)
    return GraphInput(n=n, uv=uv, w=w, dist=dist, neg=neg, on_sp=on_sp)


def _draw_edits(n, edges, rng, count):
    """Draw count random edits from the current graph.

    Each edit is one call of change_weight, so each has the same rule as the
    unguided search: a random edge, a new weight of the same sign.

    Args:
        n: The number of vertices.
        edges: The current edge list.
        rng: A random.Random instance.
        count: The number of edits to draw.

    Returns:
        A list of tuples (position, u, v, w_old, w_new).
    """
    draws = []
    for _ in range(count):
        child = change_weight(n, edges, rng)
        i = next(j for j, (a, b) in enumerate(zip(edges, child)) if a != b)
        u, v, w_old = edges[i]
        draws.append((i, u, v, w_old, child[i][2]))
    return draws


def _choose(model, graph, draws):
    """Return the edit the model ranks first.

    Args:
        model: The trained EdgeRanker, in evaluation mode.
        graph: The GraphInput for the current graph.
        draws: The edits from _draw_edits.

    Returns:
        The chosen tuple (position, u, v, w_old, w_new).
    """
    import torch
    from models import CandInput

    cand = CandInput(
        edge=torch.tensor([d[0] for d in draws], dtype=torch.long),
        u=torch.tensor([d[1] for d in draws], dtype=torch.long),
        v=torch.tensor([d[2] for d in draws], dtype=torch.long),
        w_old=torch.tensor([float(d[3]) for d in draws]),
        w_new=torch.tensor([float(d[4]) for d in draws]),
    )
    with torch.no_grad():
        scores = model(graph, cand)
    return draws[int(torch.argmax(scores))]


def guided_climb(n, m, k, seed, budget, model, prefix="guided",
                 candidates=GUIDED_CANDIDATES):
    """Search with a trained model choosing each edit, until budget is valid.

    Each step draws candidates random edits, the model picks one, and only
    that edit is scored with BFD. The chosen child is accepted only if its
    score is higher. The model is never trained here.

    Args:
        n: The number of vertices.
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed for the random generator and the starting graph.
        budget: The number of valid children to score.
        model: A trained EdgeRanker. It is switched to evaluation mode.
        prefix: The folder prefix for the output files.
        candidates: The number of random edits the model chooses among.

    Returns:
        The folder that holds the output files.
    """
    import torch

    model.eval()
    rng = random.Random(seed)
    folder = search_folder(n, m, k, seed, prefix)
    edges, score, _ = start_graph(n, seed, m, k)
    graph = _graph_input(n, edges)
    attempts = valid = invalid = accepted = 0
    began = time.perf_counter()
    cf, imf, children, improvements = _open_outputs(folder)
    try:
        while valid < budget:
            attempts += 1
            draws = _draw_edits(n, edges, rng, candidates)
            i, u, v, w_old, w_new = _choose(model, graph, draws)
            child = list(edges)
            child[i] = (u, v, w_new)
            child_score, has_negative_cycle, work = measure_graph(n, child)
            if has_negative_cycle:
                invalid += 1
                children.writerow(Child(
                    attempts, accepted, u, v, w_old, w_new,
                    True, None, False,
                ).to_row())
                continue
            valid += 1
            is_better = child_score > score
            children.writerow(Child(
                attempts, accepted, u, v, w_old, w_new,
                False, child_score, is_better,
            ).to_row())
            if not is_better:
                continue
            removed, added = changed_edges(edges, child)
            accepted += 1
            improvements.writerow([
                valid, attempts,
                json.dumps([list(e) for e in removed]),
                json.dumps([list(e) for e in added]),
                score, child_score, child_score - score,
                n, len(child), negative_count(child),
                round(time.perf_counter() - began, 3),
                *[work[key] for key in WORK_KEYS],
            ])
            edges, score = child, child_score
            graph = _graph_input(n, edges)
    finally:
        cf.close()
        imf.close()
    _write_summary(folder, n, m, k, seed, {
        "valid": valid, "invalid": invalid, "attempts": attempts,
        "improvements": accepted, "final_score": score,
        "seconds": round(time.perf_counter() - began, 3),
    }, extra={"candidates": candidates})
    return folder


def main(argv):
    """Run one search from the command line.

    Args:
        argv: The command-line arguments, without the program name.

    Raises:
        SystemExit: If the arguments are wrong.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("budget", type=int)
    parser.add_argument("--reader", choices=["gnn", "cnn", "rnn"])
    parser.add_argument("--model", help="saved model file (.pt)")
    parser.add_argument("--candidates", type=int,
                        default=GUIDED_CANDIDATES)
    args = parser.parse_args(argv)
    if args.reader is None:
        folder = hill_climb(args.n, args.m, args.k, args.seed, args.budget)
    else:
        if args.model is None:
            raise SystemExit("--reader needs --model")
        import torch
        from models import EdgeRanker

        model = EdgeRanker(args.reader)
        model.load_state_dict(torch.load(args.model))
        folder = guided_climb(args.n, args.m, args.k, args.seed,
                              args.budget, model,
                              prefix=f"guided_{args.reader}",
                              candidates=args.candidates)
    print(f"Saved {folder}")


if __name__ == "__main__":
    main(sys.argv[1:])
