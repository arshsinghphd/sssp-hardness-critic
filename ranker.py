"""Supervised edge ranker: a GNN that ranks candidate edits.

The ranker is trained on the logged improvement chains of the unguided
hill climb at n = 32 (the fixed-m runs in runs/fixm_n32_*). Each row of a
chain gives one example: the graph before the edit, the edit (removed and
added edges), and the score gain it produced. The graph is rebuilt by
replaying the chain from its start graph (see hill.start_graph).

Only improving edits are logged, so every target is a positive gain. The
model therefore learns which improving edit is largest within a graph,
not which edits fail. Rejected and non-improving attempts are not in the
data.

Inputs to the model are graphs with fixed m, so the edge count is not a
feature. Training uses n = 32 only. The n = 128 runs are the test set and
are never read here. Validation holds out one seed per start at n = 32.

When used in the search, the ranker scores the candidate edits to the
current graph, and the search applies the top-ranked edit. The architecture
and training settings are chosen on the validation split and frozen before
any n = 128 result is seen.

Usage (planned):
    python ranker.py train   # train on n = 32 chains, save the model
    python ranker.py eval    # report validation top-k accuracy

The model and its settings are saved under runs/ranker/.
"""
import csv
import json
import sys

from hill import start_graph

csv.field_size_limit(sys.maxsize)


def chain_examples(folder, n, m, k, seed):
    """Yield (graph_before, removed, added, gain) for each logged row."""
    assert n == 32, "the ranker trains on n = 32 only"
    graph = {tuple(e) for e in start_graph(n, seed, m, k)[0]}
    with open(f"{folder}/improvements.csv", newline="") as f:
        for row in csv.DictReader(f):
            removed = [tuple(e) for e in json.loads(row["removed"])]
            added = [tuple(e) for e in json.loads(row["added"])]
            # Yield before the edit is applied, so graph_before is correct.
            yield set(graph), removed, added, int(row["gain"])
            graph -= set(removed)
            graph |= set(added)


