"""The five models: GNN, CNN, RNN, MLP and a linear model.

Every model reads one graph and returns two numbers per edge:

    sign_logit   a score for "this edge is negative in the best graph";
                 the probability is sigmoid(sign_logit)
    size         the predicted |weight| / 1000 in the best graph, in (0, 1)

Inputs (see dataset.py): rows, a float tensor of shape (m, 8), one row of
FEATURES per edge (weight, sign, four degrees, density, negative share);
uv, a long tensor of shape (m, 2), the endpoints of each edge; and n, the
number of vertices. The linear model and the MLP use rows only; the GNN,
CNN and RNN also use the graph's structure.

The models (see experiment_design.md, "Models"):

    gnn     GNN_LAYERS message-passing layers with max aggregation over
            incoming and outgoing edges; an edge is read from its two end
            vertices and its own row
    cnn     three 3 x 3 convolutions over the n x n grid of the graph
            (weight, edge mask, density, negative share); an edge is read
            from its cell, its start vertex's row mean and its end
            vertex's column mean, and its own row
    rnn     a two-way GRU over the edge list in (u, v) order; an edge is
            read from its step's output and its own row
    mlp     per edge, two hidden layers on the edge's own row
    linear  per edge, a weighted sum of the edge's own row

The GNN, CNN, RNN and MLP end in the same kind of head: one hidden layer
of HEAD_WIDTH units, then the two outputs. Their widths (DEFAULT_WIDTHS)
are chosen so their parameter counts come within about 2% of the GNN's,
the reference model; see param_count and the __main__ block.
"""

import sys

import torch
from torch import nn

from dataset import FEATURES

N_FEATURES = len(FEATURES)       # 8
VERTEX_FEATURES = 4              # out- and in-degree, density, neg share
EDGE_FEATURES = 2                # weight, sign: what a message carries
GRID_CHANNELS = 4                # weight, edge mask, density, neg share
HEAD_WIDTH = 64
GNN_LAYERS = 4

# Width of each model: GNN vertex vectors, CNN channels, GRU hidden size,
# MLP hidden layers. Chosen to match the GNN's parameter count.
DEFAULT_WIDTHS = {"gnn": 32, "cnn": 25, "rnn": 40, "mlp": 129}


class Head(nn.Module):
    """One hidden layer, then the two outputs per edge."""

    def __init__(self, in_dim):
        """Build the head.

        Args:
            in_dim: The width of each edge's representation.
        """
        super().__init__()
        self.hidden = nn.Linear(in_dim, HEAD_WIDTH)
        self.out = nn.Linear(HEAD_WIDTH, 2)

    def forward(self, x):
        """Return (sign_logit, size), each of shape (m,).

        Args:
            x: Edge representations, shape (m, in_dim).
        """
        y = self.out(torch.relu(self.hidden(x)))
        return y[:, 0], torch.sigmoid(y[:, 1])


def vertex_inputs(rows, uv, n):
    """Return each vertex's inputs: out-degree, in-degree, density, share.

    The degrees are read back from the edge rows, so the vertex inputs
    hold nothing the rows do not.

    Args:
        rows: Float tensor (m, 8).
        uv: Long tensor (m, 2).
        n: The number of vertices.

    Returns:
        Float tensor (n, VERTEX_FEATURES).
    """
    x = torch.zeros(n, VERTEX_FEATURES)
    x[uv[:, 0], 0] = rows[:, 2]          # out_u
    x[uv[:, 0], 1] = rows[:, 3]          # in_u
    x[uv[:, 1], 0] = rows[:, 4]          # out_v
    x[uv[:, 1], 1] = rows[:, 5]          # in_v
    x[:, 2] = rows[0, 6]                 # density, the same for all
    x[:, 3] = rows[0, 7]                 # negative share, the same for all
    return x


def scatter_max(values, index, n):
    """Return, for each of n vertices, the maximum of the values sent to it.

    A vertex that receives nothing gets 0.

    Args:
        values: Float tensor (m, d), one vector per edge.
        index: Long tensor (m,), the vertex each vector goes to.
        n: The number of vertices.

    Returns:
        Float tensor (n, d).
    """
    out = torch.zeros(n, values.shape[1])
    idx = index.unsqueeze(1).expand_as(values)
    return out.scatter_reduce(0, idx, values, reduce="amax",
                              include_self=False)


class MessageLayer(nn.Module):
    """One GNN layer: each vertex takes the maximum of its neighbours'
    messages, along incoming and along outgoing edges."""

    def __init__(self, width):
        """Build the layer.

        Args:
            width: The width of the vertex vectors.
        """
        super().__init__()
        self.self_lin = nn.Linear(width, width)
        self.in_lin = nn.Linear(width + EDGE_FEATURES, width)
        self.out_lin = nn.Linear(width + EDGE_FEATURES, width)

    def forward(self, h, uv, edge_x):
        """Return the new vertex vectors.

        Args:
            h: Vertex vectors, shape (n, width).
            uv: Long tensor (m, 2).
            edge_x: Each edge's weight and sign, shape (m, 2).
        """
        u, v = uv[:, 0], uv[:, 1]
        n = h.shape[0]
        # Along u -> v: v hears from u. Against it: u hears from v.
        from_in = torch.relu(self.in_lin(torch.cat([h[u], edge_x], 1)))
        from_out = torch.relu(self.out_lin(torch.cat([h[v], edge_x], 1)))
        return torch.relu(self.self_lin(h)
                          + scatter_max(from_in, v, n)
                          + scatter_max(from_out, u, n))


class GNN(nn.Module):
    """Message passing with max aggregation (Velickovic et al. 2020)."""

    def __init__(self, width):
        """Build the GNN.

        Args:
            width: The width of the vertex vectors.
        """
        super().__init__()
        self.embed = nn.Linear(VERTEX_FEATURES, width)
        self.layers = nn.ModuleList(
            [MessageLayer(width) for _ in range(GNN_LAYERS)])
        self.head = Head(2 * width + N_FEATURES)

    def forward(self, rows, uv, n):
        """Return (sign_logit, size) per edge.

        Args:
            rows: Float tensor (m, 8).
            uv: Long tensor (m, 2).
            n: The number of vertices.
        """
        h = torch.relu(self.embed(vertex_inputs(rows, uv, n)))
        edge_x = rows[:, :EDGE_FEATURES]
        for layer in self.layers:
            h = layer(h, uv, edge_x)
        x = torch.cat([h[uv[:, 0]], h[uv[:, 1]], rows], 1)
        return self.head(x)


class CNN(nn.Module):
    """Three convolutions over the n x n grid of the graph."""

    def __init__(self, width):
        """Build the CNN.

        Args:
            width: The number of channels.
        """
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(GRID_CHANNELS, width, 3, padding=1),
            nn.Conv2d(width, width, 3, padding=1),
            nn.Conv2d(width, width, 3, padding=1),
        ])
        self.head = Head(3 * width + N_FEATURES)

    def forward(self, rows, uv, n):
        """Return (sign_logit, size) per edge.

        Args:
            rows: Float tensor (m, 8).
            uv: Long tensor (m, 2).
            n: The number of vertices.
        """
        u, v = uv[:, 0], uv[:, 1]
        grid = torch.zeros(GRID_CHANNELS, n, n)
        grid[0, u, v] = rows[:, 0]       # weight
        grid[1, u, v] = 1.0              # an edge is here
        grid[2] = rows[0, 6]             # density
        grid[3] = rows[0, 7]             # negative share
        x = grid.unsqueeze(0)            # a batch of one graph
        for conv in self.convs:
            x = torch.relu(conv(x))
        x = x[0]                         # (width, n, n)
        cell = x[:, u, v].T              # (m, width)
        row_mean = x.mean(2)[:, u].T     # start vertex's row
        col_mean = x.mean(1)[:, v].T     # end vertex's column
        return self.head(torch.cat([cell, row_mean, col_mean, rows], 1))


class RNN(nn.Module):
    """A two-way GRU over the edge list, in (u, v) order."""

    def __init__(self, width):
        """Build the RNN.

        Args:
            width: The GRU's hidden size in each direction.
        """
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, width, batch_first=True,
                          bidirectional=True)
        self.head = Head(2 * width + N_FEATURES)

    def forward(self, rows, uv, n):
        """Return (sign_logit, size) per edge.

        The edges arrive in (u, v) order, as random_graph sorts them, and
        the search never reorders them.

        Args:
            rows: Float tensor (m, 8).
            uv: Long tensor (m, 2). Not used: the order carries it.
            n: The number of vertices. Not used.
        """
        out, _ = self.gru(rows.unsqueeze(0))     # (1, m, 2 * width)
        return self.head(torch.cat([out[0], rows], 1))


class MLP(nn.Module):
    """Per edge: two hidden layers on the edge's own row."""

    def __init__(self, width):
        """Build the MLP.

        Args:
            width: The width of both hidden layers.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 2),
        )

    def forward(self, rows, uv, n):
        """Return (sign_logit, size) per edge.

        Args:
            rows: Float tensor (m, 8).
            uv: Not used.
            n: Not used.
        """
        y = self.net(rows)
        return y[:, 0], torch.sigmoid(y[:, 1])


class Linear(nn.Module):
    """Per edge: a weighted sum of the edge's own row, the simplest model."""

    def __init__(self, width=None):
        """Build the linear model.

        Args:
            width: Not used; kept so every model is built the same way.
        """
        super().__init__()
        self.lin = nn.Linear(N_FEATURES, 2)

    def forward(self, rows, uv, n):
        """Return (sign_logit, size) per edge.

        Args:
            rows: Float tensor (m, 8).
            uv: Not used.
            n: Not used.
        """
        y = self.lin(rows)
        return y[:, 0], torch.sigmoid(y[:, 1])


MODELS = {"gnn": GNN, "cnn": CNN, "rnn": RNN, "mlp": MLP,
          "linear": Linear}


def make_model(name, width=None):
    """Return a new, untrained model.

    Args:
        name: "gnn", "cnn", "rnn", "mlp" or "linear".
        width: The model's width; None for DEFAULT_WIDTHS.

    Returns:
        The model.
    """
    if width is None:
        width = DEFAULT_WIDTHS.get(name)
    return MODELS[name](width)


def param_count(model):
    """Return the number of learned parameters of a model.

    Args:
        model: A torch module.

    Returns:
        The count, as an int.
    """
    return sum(p.numel() for p in model.parameters())


def main():
    """Print each model's parameter count against the GNN's."""
    reference = param_count(make_model("gnn"))
    for name in MODELS:
        count = param_count(make_model(name))
        print(f"{name:>6}: {count:>6} parameters "
              f"({100 * (count - reference) / reference:+.1f}% vs gnn)")


if __name__ == "__main__":
    main()
    sys.exit(0)
