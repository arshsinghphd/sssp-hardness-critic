"""The three readers (GNN, CNN, RNN) and the shared scoring head.

Each model scores candidate edits on one parent graph. A reader turns the
graph into a vector for each candidate edit, and a shared head maps that
vector, together with the edit's weights, to one number. The highest number
is the edit the search tries first. Training is in train.py.

Readers:
    gnn  four message-passing layers. Each vertex starts from its in- and
         out-degree and its fraction of negative edges. A candidate on
         edge (u, v) is represented by the vectors of u and v.
    cnn  convolutions over the n x n weight grid, plus an edge-mask channel.
         A candidate on (u, v) is represented by its cell, the mean of its
         row and the mean of its column. Vertices are randomly relabelled
         during training, since labels carry no meaning.
    rnn  a two-way GRU over the edge list, sorted by source then target. Each
         edge is given by its weight and its end vertices' degrees. A
         candidate is represented by the GRU output at its edge's position.

Inputs:
    GraphInput holds the parent graph. CandInput holds the candidate edits.
    make_example builds both from a candidate set (see ranker_data.py).

Loss and checks:
    pairwise_loss pushes a better child above a worse one within one set.
    Invalid children have gain -inf, so every valid child ranks above them.
    top_is_improving says whether the model's top pick improves the graph.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ranker_data import gain

W_SCALE = 1000.0
DELTA_SCALE = 2000.0
HEAD_HIDDEN = 64


@dataclass
class GraphInput:
    """A parent graph as tensors.

    Attributes:
        n: The number of vertices.
        uv: Long tensor of shape (m, 2), the (u, v) pair of each edge.
        w: Float tensor of shape (m,), the weight of each edge.
    """

    n: int
    uv: torch.Tensor
    w: torch.Tensor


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

    Args:
        cset: The CandidateSet the children belong to.
        sampled: The PlacedChild objects chosen from it (see
            ranker_data.sample_children).
        n: The number of vertices.
        perm: Optional list of length n giving a new label for each vertex.
            Used for random relabelling in training. None keeps the labels.

    Returns:
        A tuple (graph, cand, gains). gains is a float tensor of shape (C,)
        with the score gain of each candidate, or -inf if it is invalid.
    """
    mapping = torch.tensor(perm) if perm is not None else None
    uv = torch.tensor([[u, v] for u, v, _ in cset.parent_edges],
                      dtype=torch.long)
    w = torch.tensor([float(w) for _, _, w in cset.parent_edges])
    u = torch.tensor([p.child.u for p in sampled], dtype=torch.long)
    v = torch.tensor([p.child.v for p in sampled], dtype=torch.long)
    if mapping is not None:
        uv = mapping[uv]
        u = mapping[u]
        v = mapping[v]
    graph = GraphInput(n=n, uv=uv, w=w)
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


def _candidate_features(cand):
    """Return the features of the edit itself, one row per candidate.

    Args:
        cand: The CandInput.

    Returns:
        A float tensor of shape (C, 4): old and new weight scaled to about
        [-1, 1], the change scaled the same way, and a flag for a negative
        edge.
    """
    old = cand.w_old / W_SCALE
    new = cand.w_new / W_SCALE
    return torch.stack(
        [old, new, (cand.w_new - cand.w_old) / DELTA_SCALE,
         (cand.w_old < 0).float()],
        dim=1,
    )


class CNNReader(nn.Module):
    """Three convolutions over the weight grid, with row and column means.

    Args:
        channels: The number of feature channels in each layer.
    """

    def __init__(self, channels=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1), nn.ReLU(),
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
        grid = torch.zeros(2, n, n)
        src, dst = graph.uv[:, 0], graph.uv[:, 1]
        grid[0, src, dst] = graph.w / W_SCALE
        grid[1, src, dst] = 1.0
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
        self.gru = nn.GRU(input_size=4, hidden_size=hidden,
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
        neg = (graph.w < 0).float()
        feat = torch.stack(
            [graph.w / W_SCALE, neg, deg[src], deg[dst]], dim=1
        )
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
        self.in_lin = nn.Linear(hidden + 2, hidden)
        self.out_lin = nn.Linear(hidden + 2, hidden)

    def forward(self, h, src, dst, edge_feat, indeg, outdeg):
        """Return the updated vertex vectors.

        Args:
            h: Vertex vectors, shape (n, hidden).
            src: Start vertex of each edge, shape (m,).
            dst: End vertex of each edge, shape (m,).
            edge_feat: Edge features, shape (m, 2).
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
        self.embed = nn.Linear(3, hidden)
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
        incident = indeg + outdeg
        frac_neg = neg_incident / incident.clamp(min=1)
        vertex_feat = torch.stack([indeg / n, outdeg / n, frac_neg], dim=1)
        h = self.embed(vertex_feat)
        edge_feat = torch.stack([graph.w / W_SCALE, neg], dim=1)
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
        in_dim = self.reader.out_dim + 4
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
        features = torch.cat([rep, _candidate_features(cand)], dim=1)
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
    """Return a random permutation of the vertex labels."""
    perm = list(range(n))
    rng.shuffle(perm)
    return perm

