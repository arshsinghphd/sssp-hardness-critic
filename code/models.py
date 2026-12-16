"""The three readers (GNN, CNN, RNN) and the shared scoring head.

Each model scores candidate edits on one parent graph. A reader turns the
graph into a vector for each candidate, and a shared head maps that vector,
with the edit's own features, to one number. The highest number is the edit
the search tries first. Training is in train.py.

Global features of the parent (see features.py) are given to every reader:
the shortest distance and negative-edge count of each vertex, and for each
edge whether it lies on a shortest path. These are the quantities the score
depends on, and a local reader cannot compute them.

Readers:
    gnn  four message-passing layers. Each vertex starts from its degrees,
         its fraction of negative edges, its distance and its negative count.
         A candidate on edge (u, v) is represented by the vectors of u and v.
    cnn  convolutions over the n x n grid, with channels for weight, edge
         mask and shortest-path flag. A candidate is represented by its
         cell, the mean of its row and the mean of its column. Vertices are
         randomly relabelled during training.
    rnn  a two-way GRU over the edge list, sorted by source then target. Each
         edge is given by its weight, its end vertices' degrees and its
         shortest-path flag. A candidate is represented by its edge's output.

Inputs:
    GraphInput holds the parent graph and its global features. CandInput
    holds the candidate edits. make_example builds both from a candidate
    set (see ranker_data.py).

Loss and checks:
    pairwise_loss pushes a better child above a worse one within one set.
    Invalid children have gain -inf, so every valid child ranks above them.
    top_is_improving says whether the model's top pick improves the graph.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from features import parent_features
from ranker_data import gain

W_SCALE = 1000.0
DELTA_SCALE = 2000.0
HEAD_HIDDEN = 64
EDGE_DIM = 3       # weight, negative flag, on a shortest path
CAND_DIM = 9       # edit numbers plus the global features of its ends
VERTEX_DIM = 5     # in-degree, out-degree, negative fraction, dist, neg


@dataclass
class GraphInput:
    """A parent graph and its global features, as tensors.

    Attributes:
        n: The number of vertices.
        uv: Long tensor of shape (m, 2), the (u, v) pair of each edge.
        w: Float tensor of shape (m,), the weight of each edge.
        dist: Float tensor of shape (n,), shortest distance from vertex 0,
            divided by n * W_SCALE.
        neg: Float tensor of shape (n,), the fewest negative edges on a
            shortest path, divided by n.
        on_sp: Float tensor of shape (m,), 1 if the edge lies on a shortest
            path to its end vertex, otherwise 0.
    """

    n: int
    uv: torch.Tensor
    w: torch.Tensor
    dist: torch.Tensor
    neg: torch.Tensor
    on_sp: torch.Tensor


@dataclass
class CandInput:
    """The candidate edits on one parent, as tensors.

    Attributes:
        edge: Long tensor of shape (C,), each candidate's edge position in
            the parent's edge list.
        u: Long tensor of shape (C,), start vertex of each edited edge.
        v: Long tensor of shape (C,), end vertex of each edited edge.
        w_old: Float tensor of shape (C,), weight before the edit.
        w_new: Float tensor of shape (C,), weight after the edit.
    """

    edge: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    w_old: torch.Tensor
    w_new: torch.Tensor


def make_example(cset, sampled, n, perm=None):
    """Build the tensors for one training example.

    The parent's global features are computed once here. When perm is given,
    vertex-level features are relabelled along with the edges.

    Args:
        cset: The CandidateSet the children belong to.
        sampled: The PlacedChild objects chosen from it (see
            ranker_data.sample_children).
        n: The number of vertices.
        perm: Optional list of length n giving a new label for each vertex.
            None keeps the labels.

    Returns:
        A tuple (graph, cand, gains). gains is a float tensor of shape (C,)
        with the score gain of each candidate, or -inf if it is invalid.

    Raises:
        ValueError: If a vertex is unreachable from vertex 0.
    """
    mapping = torch.tensor(perm) if perm is not None else None
    uv = torch.tensor([[u, v] for u, v, _ in cset.parent_edges],
                      dtype=torch.long)
    w = torch.tensor([float(w) for _, _, w in cset.parent_edges])
    u = torch.tensor([p.child.u for p in sampled], dtype=torch.long)
    v = torch.tensor([p.child.v for p in sampled], dtype=torch.long)

    feats = parent_features(n, cset.parent_edges)
    dist, neg, on_sp = feats["dist"], feats["neg"], feats["on_sp"]
    if any(d == float("inf") for d in dist):
        raise ValueError("a vertex is unreachable from vertex 0")
    dist_t = torch.tensor(dist, dtype=torch.float) / (n * W_SCALE)
    neg_t = torch.tensor(neg, dtype=torch.float) / n
    on_sp_t = torch.tensor(on_sp, dtype=torch.float)

    if mapping is not None:
        uv = mapping[uv]
        u = mapping[u]
        v = mapping[v]
        new_dist = torch.empty_like(dist_t)
        new_neg = torch.empty_like(neg_t)
        new_dist[mapping] = dist_t
        new_neg[mapping] = neg_t
        dist_t, neg_t = new_dist, new_neg

    graph = GraphInput(n=n, uv=uv, w=w, dist=dist_t, neg=neg_t,
                       on_sp=on_sp_t)
    cand = CandInput(
        edge=torch.tensor([p.edge for p in sampled], dtype=torch.long),
        u=u,
        v=v,
        w_old=torch.tensor([float(p.child.w_old) for p in sampled]),
        w_new=torch.tensor([float(p.child.w_new) for p in sampled]),
    )
    gains = torch.tensor([
        float("-inf") if (g := gain(cset, p)) is None else float(g)
        for p in sampled
    ])
    return graph, cand, gains


def _candidate_features(graph, cand):
    """Return the features of each edit, one row per candidate.

    Args:
        graph: The GraphInput, for the parent's global features.
        cand: The CandInput.

    Returns:
        A float tensor of shape (C, CAND_DIM): old and new weight, the change
        and a negative flag; whether the edited edge lies on a shortest path;
        the distance and negative count of its two end vertices.
    """
    old = cand.w_old / W_SCALE
    new = cand.w_new / W_SCALE
    return torch.stack([
        old,
        new,
        (cand.w_new - cand.w_old) / DELTA_SCALE,
        (cand.w_old < 0).float(),
        graph.on_sp[cand.edge],
        graph.dist[cand.u],
        graph.dist[cand.v],
        graph.neg[cand.u],
        graph.neg[cand.v],
    ], dim=1)


def _edge_features(graph):
    """Return the features of each edge of the parent graph.

    Args:
        graph: The GraphInput.

    Returns:
        A float tensor of shape (m, EDGE_DIM).
    """
    neg = (graph.w < 0).float()
    return torch.stack([graph.w / W_SCALE, neg, graph.on_sp], dim=1)


class CNNReader(nn.Module):
    """Three convolutions over the grid, with row and column means.

    Args:
        channels: The number of feature channels in each layer.
    """

    def __init__(self, channels=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.out_dim = 3 * channels

    def forward(self, graph, cand):
        """Return one representation per candidate.

        Args:
            graph: The GraphInput. Its labels are already permuted if the
                caller relabelled the example.
            cand: The CandInput.

        Returns:
            A tensor of shape (C, 3 * channels): the feature cell at (u, v),
            the mean over row u, and the mean over column v.
        """
        n = graph.n
        grid = torch.zeros(3, n, n)
        src, dst = graph.uv[:, 0], graph.uv[:, 1]
        grid[0, src, dst] = graph.w / W_SCALE
        grid[1, src, dst] = 1.0
        grid[2, src, dst] = graph.on_sp
        feat = self.conv(grid.unsqueeze(0))[0]
        cell = feat[:, cand.u, cand.v].T
        row_mean = feat.mean(dim=2)[:, cand.u].T
        col_mean = feat.mean(dim=1)[:, cand.v].T
        return torch.cat([cell, row_mean, col_mean], dim=1)


class RNNReader(nn.Module):
    """A two-way GRU over the edge list, sorted by source then target.

    Args:
        hidden: The GRU's hidden size in each direction.
    """

    def __init__(self, hidden=32):
        super().__init__()
        self.gru = nn.GRU(input_size=5, hidden_size=hidden,
                          bidirectional=True, batch_first=True)
        self.out_dim = 2 * hidden

    def forward(self, graph, cand):
        """Return one representation per candidate.

        Args:
            graph: The GraphInput.
            cand: The CandInput.

        Returns:
            A tensor of shape (C, 2 * hidden): the GRU output at each
            candidate's edge position in the sorted list.
        """
        n = graph.n
        src, dst = graph.uv[:, 0], graph.uv[:, 1]
        m = graph.w.shape[0]
        ones = torch.ones(m)
        deg = (torch.zeros(n).index_add(0, src, ones)
               + torch.zeros(n).index_add(0, dst, ones)) / n
        feat = torch.stack([
            graph.w / W_SCALE,
            (graph.w < 0).float(),
            deg[src],
            deg[dst],
            graph.on_sp,
        ], dim=1)
        key = src * n + dst
        order = torch.argsort(key)
        seq = feat[order].unsqueeze(0)
        out, _ = self.gru(seq)
        out = out[0]
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(m)
        return out[inverse[cand.edge]]


class MessageLayer(nn.Module):
    """One GNN layer: combine each vertex with its neighbours' messages.

    Args:
        hidden: The vector length at each vertex.
    """

    def __init__(self, hidden):
        super().__init__()
        self.self_lin = nn.Linear(hidden, hidden)
        self.in_lin = nn.Linear(hidden + EDGE_DIM, hidden)
        self.out_lin = nn.Linear(hidden + EDGE_DIM, hidden)

    def forward(self, h, src, dst, edge_feat, indeg, outdeg):
        """Return the updated vertex vectors.

        Args:
            h: Vertex vectors, shape (n, hidden).
            src: Start vertex of each edge, shape (m,).
            dst: End vertex of each edge, shape (m,).
            edge_feat: Edge features, shape (m, EDGE_DIM).
            indeg: In-degree of each vertex, shape (n,).
            outdeg: Out-degree of each vertex, shape (n,).

        Returns:
            New vertex vectors, shape (n, hidden).
        """
        to_dst = self.in_lin(torch.cat([h[src], edge_feat], dim=1))
        to_src = self.out_lin(torch.cat([h[dst], edge_feat], dim=1))
        agg_in = torch.zeros_like(h).index_add(0, dst, to_dst)
        agg_out = torch.zeros_like(h).index_add(0, src, to_src)
        agg_in = agg_in / indeg.clamp(min=1).unsqueeze(1)
        agg_out = agg_out / outdeg.clamp(min=1).unsqueeze(1)
        return F.relu(self.self_lin(h) + agg_in + agg_out)


class GNNReader(nn.Module):
    """Four message-passing layers over the parent graph.

    Args:
        hidden: The vector length at each vertex.
        layers: The number of message-passing layers (fixed at 4 by the
            design).
    """

    def __init__(self, hidden=32, layers=4):
        super().__init__()
        self.embed = nn.Linear(VERTEX_DIM, hidden)
        self.layers = nn.ModuleList(
            MessageLayer(hidden) for _ in range(layers)
        )
        self.out_dim = 2 * hidden

    def forward(self, graph, cand):
        """Return one representation per candidate.

        Args:
            graph: The GraphInput.
            cand: The CandInput.

        Returns:
            A tensor of shape (C, 2 * hidden): the vectors of u and v.
        """
        n = graph.n
        src, dst = graph.uv[:, 0], graph.uv[:, 1]
        neg = (graph.w < 0).float()
        ones = torch.ones_like(neg)
        indeg = torch.zeros(n).index_add(0, dst, ones)
        outdeg = torch.zeros(n).index_add(0, src, ones)
        neg_incident = (torch.zeros(n).index_add(0, dst, neg)
                        + torch.zeros(n).index_add(0, src, neg))
        frac_neg = neg_incident / (indeg + outdeg).clamp(min=1)
        vertex_feat = torch.stack([
            indeg / n,
            outdeg / n,
            frac_neg,
            graph.dist,
            graph.neg,
        ], dim=1)
        h = self.embed(vertex_feat)
        edge_feat = _edge_features(graph)
        for layer in self.layers:
            h = layer(h, src, dst, edge_feat, indeg, outdeg)
        return torch.cat([h[cand.u], h[cand.v]], dim=1)


class EdgeRanker(nn.Module):
    """A reader followed by the shared scoring head.

    Args:
        reader: One of "gnn", "cnn" or "rnn".
    """

    READERS = {"gnn": GNNReader, "cnn": CNNReader, "rnn": RNNReader}

    def __init__(self, reader):
        super().__init__()
        if reader not in self.READERS:
            raise ValueError(f"reader must be one of {sorted(self.READERS)}")
        self.reader = self.READERS[reader]()
        in_dim = self.reader.out_dim + CAND_DIM
        self.head = nn.Sequential(
            nn.Linear(in_dim, HEAD_HIDDEN), nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(self, graph, cand):
        """Return one score per candidate. Higher means try first.

        Args:
            graph: The GraphInput.
            cand: The CandInput.

        Returns:
            A tensor of shape (C,).
        """
        rep = self.reader(graph, cand)
        features = torch.cat([rep, _candidate_features(graph, cand)], dim=1)
        return self.head(features).squeeze(1)


def pairwise_loss(scores, gains):
    """Return the ranking loss for one candidate set.

    For every pair of candidates where one has a higher gain, the loss is
    small when the scores put the better one above the worse one. The scale
    of the gains does not matter, only their order. Invalid children have
    gain -inf, so they are ranked below every valid child.

    Args:
        scores: Float tensor of shape (C,), the model's scores.
        gains: Float tensor of shape (C,), the gains (-inf if invalid).

    Returns:
        A scalar tensor. It is zero, with a gradient, if no pair differs in
        gain.
    """
    better = gains[:, None] > gains[None, :]
    if not better.any():
        return scores.sum() * 0.0
    diff = scores[:, None] - scores[None, :]
    return F.softplus(-diff[better]).mean()


def top_is_improving(scores, gains):
    """Return True if the candidate the model ranks first improves the graph.

    Args:
        scores: Float tensor of shape (C,), the model's scores.
        gains: Float tensor of shape (C,), the gains (-inf if invalid).

    Returns:
        True if the top-scored candidate has a gain above zero.
    """
    return bool(gains[torch.argmax(scores)] > 0)


def random_relabelling(n, rng):
    """Return a random permutation of the vertex labels.

    Args:
        n: The number of vertices.
        rng: A random.Random instance.

    Returns:
        A list of length n that maps each vertex to its new label.
    """
    perm = list(range(n))
    rng.shuffle(perm)
    return perm
