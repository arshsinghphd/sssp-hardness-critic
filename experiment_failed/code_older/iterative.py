"""Second experiment: iterated imitation (DAgger-style) for the guided search.

The first experiment trained the model once, on the random search's graphs.
A guided search then visits other graphs, and the model's picks stop helping.
Here the model is retrained on the graphs its own guided searches visit.

Each round:
    1. Roll out the guided search with the current model on the n = 32
       training starts (training seeds only, never the test graph).
    2. At each distinct parent state visited, draw C = 64 random edits and
       score all of them with BFD. The target is the best valid child.
    3. Add the labelled states to the dataset and fine-tune the model on
       the whole dataset with the listwise loss.

After the last round, the model is tested with the guided search on the
First Experiment's test pair (n = 64, m = 128, k = 16, seed 0), with the
same budget as the unguided run.

Scorings used for labels are extra budget and are reported separately.

Usage (from the project root):
    python code/iterative.py --rounds 3
"""

import argparse
import json
import os
import random

import torch

import hill
from models import EdgeRanker
from train_full import listwise_loss
from ranker_data import TRAIN_N

CANDIDATES = 64
TEST_N = 64
LEARNING_RATE = 1e-3
ROLLOUT_BUDGET = 20_000
TRAIN_STARTS = [(m, k) for m in (64, 128, 256) for k in (8, 32)]
TEST_START = (128, 16, 0)
TEST_BUDGET = 100_000
MODEL_DIR = "runs/models"


def cand_input(draws):
    """Return the CandInput for a list of drawn edits.

    Args:
        draws: The tuples (position, u, v, w_old, w_new) from _draw_edits.

    Returns:
        A models.CandInput with one entry per draw.
    """
    from models import CandInput

    return CandInput(
        edge=torch.tensor([d[0] for d in draws], dtype=torch.long),
        u=torch.tensor([d[1] for d in draws], dtype=torch.long),
        v=torch.tensor([d[2] for d in draws], dtype=torch.long),
        w_old=torch.tensor([float(d[3]) for d in draws]),
        w_new=torch.tensor([float(d[4]) for d in draws]),
    )


def rollout_states(model, n, m, k, seed, budget, rng):
    """Run the guided search and return the distinct parent states it visits.

    Args:
        model: The EdgeRanker, in evaluation mode.
        n: The number of vertices.
        m: Edges in the start graph.
        k: Negative edges in the start graph.
        seed: Seed for the start graph and the draws.
        budget: Valid children to score in this rollout.
        rng: A random.Random for the draws.

    Returns:
        A list of (edges, score) pairs, one per distinct parent state, and
        the final score of the rollout.
    """
    edges, score, _ = hill.start_graph(n, seed, m, k)
    edges = list(edges)
    graph = hill._graph_input(n, edges)
    states = [(list(edges), score)]
    valid = 0
    while valid < budget:
        draws = hill._draw_edits(n, edges, rng, CANDIDATES)
        i, u, v, w_old, w_new = hill._choose(model, graph, draws)
        child = list(edges)
        child[i] = (u, v, w_new)
        child_score, has_cycle, _ = hill.measure_graph(n, child)
        if has_cycle:
            continue
        valid += 1
        if child_score > score:
            edges, score = child, child_score
            graph = hill._graph_input(n, edges)
            states.append((list(edges), score))
    return states, score


def label_state(n, edges, score, rng):
    """Score C random edits from one state and return its training example.

    Args:
        n: The number of vertices.
        edges: The parent's edge list.
        score: The parent's score.
        rng: A random.Random for the draws.

    Returns:
        A tuple (graph, cand, target), or None if no drawn edit is valid.
        Scorings used: CANDIDATES.
    """
    draws = hill._draw_edits(n, edges, rng, CANDIDATES)
    gains = []
    for i, u, v, w_old, w_new in draws:
        child = list(edges)
        child[i] = (u, v, w_new)
        child_score, has_cycle, _ = hill.measure_graph(n, child)
        gains.append(float("-inf") if has_cycle else child_score - score)
    best = max(range(len(gains)), key=lambda j: gains[j])
    if gains[best] == float("-inf"):
        return None
    graph = hill._graph_input(n, edges)
    cand = cand_input(draws)
    return graph, cand, best


def train(model, dataset, epochs, rng):
    """Fine-tune the model on the dataset, one step per example.

    Args:
        model: The EdgeRanker, switched to training mode here.
        dataset: A list of (graph, cand, target) examples.
        epochs: Passes over the dataset.
        rng: A random.Random for the shuffling.

    Returns:
        The mean loss of the last epoch.
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mean = 0.0
    for _ in range(epochs):
        order = list(range(len(dataset)))
        rng.shuffle(order)
        total = 0.0
        for j in order:
            graph, cand, target = dataset[j]
            loss = listwise_loss(model(graph, cand), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        mean = total / max(len(order), 1)
    return mean


def run_rounds(model, rounds, seed):
    """Run the iterated training and return the trained model and a log.

    Args:
        model: The starting EdgeRanker (the first experiment's GNN).
        rounds: Number of rollout-label-train rounds.
        seed: Seed for the rollouts, the draws and the shuffling.

    Returns:
        A tuple (model, log), where log is a list of dicts, one per round.
    """
    rng = random.Random(seed)
    dataset = []
    log = []
    for r in range(1, rounds + 1):
        model.eval()
        states, finals = [], []
        for m, k in TRAIN_STARTS:
            visited, final = rollout_states(model, TRAIN_N, m, k, 0,
                                            ROLLOUT_BUDGET, rng)
            states.extend(visited)
            finals.append(final)
        labelled = 0
        for edges, score in states:
            example = label_state(TRAIN_N, edges, score, rng)
            if example is not None:
                dataset.append(example)
                labelled += 1
        loss = train(model, dataset, epochs=1, rng=rng)
        log.append({
            "round": r,
            "states": len(states),
            "labelled": labelled,
            "label_scorings": labelled * CANDIDATES,
            "dataset": len(dataset),
            "mean_rollout_final": sum(finals) / len(finals),
            "loss": round(loss, 4),
        })
        print(json.dumps(log[-1]))
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(),
                   os.path.join(MODEL_DIR, f"gnn_iter_round{r}.pt"))
    return model, log


def main():
    """Run the rounds, save the final model, and run the test pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", default="runs/models/gnn_seed0_full.pt",
                        help="the First Experiment's GNN, the starting point")
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = EdgeRanker("gnn")
    model.load_state_dict(torch.load(args.start))
    model, log = run_rounds(model, args.rounds, args.seed)

    if args.no_test:
        return
    model.eval()
    m, k, seed = TEST_START
    folder = hill.guided_climb(TEST_N, m, k, seed, TEST_BUDGET, model,
                               prefix="iter_gnn")
    with open(os.path.join(folder, "final.json")) as f:
        guided = json.load(f)["final_score"]
    with open(f"runs/run_n{TEST_N}_m{m}_k{k}_seed{seed}/final.json") as f:
        unguided = json.load(f)["final_score"]
    print(f"test pair n=64 m={m} k={k} seed={seed}: "
          f"unguided {unguided}, iterated guided {guided}, "
          f"d = {(guided - unguided) / unguided:.3f}")
    print("First Experiment, same pair: guided 3052, d = -0.764")


if __name__ == "__main__":
    main()
