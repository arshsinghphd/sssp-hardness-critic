"""Compare guided and unguided searches, one matched pair at a time.

Usage (from the project root, after the guided runs):
    python code/compare_pairs.py --prefix guided_gnn

For each n = 64 start and seed, reads the unguided run (runs/run_...) and the
guided run (runs/guided_...), both from final.json, and computes

    d = (guided best - unguided best) / unguided best

A positive d means the guided search ended harder. Prints one row per pair,
the median d, how many pairs the guided search won, and a Wilcoxon signed-rank
p-value if scipy is installed.
"""

import argparse
import json
import os
import statistics

N = 64
STARTS = [(m, k) for m in (2 * N, 4 * N, 8 * N) for k in (N // 4, N)]
SEEDS = (0, 1)


def final_score(prefix, m, k, seed):
    """Return the final score of one run, or None if it has not finished.

    Args:
        prefix: The folder prefix, "run" or "guided".
        m: The number of edges in the starting graph.
        k: The number of negative edges in the starting graph.
        seed: The seed of the search.

    Returns:
        The final score, or None if final.json is missing.
    """
    path = f"runs/{prefix}_n{N}_m{m}_k{k}_seed{seed}/final.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["final_score"]


def main():
    """Print the per-pair table and the summary statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--prefix", default="guided",
                        help="guided folder prefix, such as guided_gnn")
    args = parser.parse_args()
    rows = []
    for m, k in STARTS:
        for seed in args.seeds:
            unguided = final_score("run", m, k, seed)
            guided = final_score(args.prefix, m, k, seed)
            if unguided is None or guided is None:
                print(f"m={m} k={k} seed={seed}: missing run")
                continue
            d = (guided - unguided) / unguided
            rows.append((m, k, seed, unguided, guided, d))

    print(f"{'m':>5}{'k':>5}{'seed':>6}{'unguided':>11}{'guided':>9}{'d':>9}")
    for m, k, seed, u, g, d in rows:
        print(f"{m:>5}{k:>5}{seed:>6}{u:>11}{g:>9}{d:>9.3f}")
    if not rows:
        return

    ds = [r[5] for r in rows]
    print(f"\npairs: {len(ds)}   guided won: {sum(d > 0 for d in ds)}"
          f"   median d: {statistics.median(ds):.3f}")
    try:
        from scipy.stats import wilcoxon
        if any(d != 0 for d in ds):
            print(f"Wilcoxon signed-rank p = {wilcoxon(ds).pvalue:.4f}")
    except ImportError:
        print("scipy not installed: run `pip install scipy` for the p-value")


if __name__ == "__main__":
    main()
