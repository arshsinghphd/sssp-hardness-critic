"""The three readers (GNN, CNN, RNN) and the shared scoring head.

Each model scores candidate edits on one parent graph. A reader turns the
graph into a vector for each candidate, and a shared head maps that vector,
with the edit's weights, to one number. The highest number is the edit the
search tries first. Training is in train.py.

Readers:
    gnn  four message-passing layers, starting from each vertex's degrees and
         fraction of negative edges. A candidate is represented by its two
         end vertices.
    cnn  convolutions over the n x n weight grid. A candidate is represented
         by its cell, its row mean and its column mean. Labels are shuffled
         during training.
    rnn  a two-way GRU over the edge list, sorted by source then target. A
         candidate is represented by its edge's position in the output.

Inputs are built by make_example from a candidate set (see ranker_data.py).
pairwise_loss ranks children within one set, with invalid children last.
top_is_improving is the validation check.
"""


import torch


from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F
from ranker_data import gain


class CNNReader(nn.Module):
    """Three convolutions over the weight grid.

    The input has two channels: edge weight ÷ 1000, and an edge mask.
    Padding keeps the n × n size, so each vertex keeps its own cell.

    Args:
        channels: Feature channels in each layer.
    """
    def __init__(self, channels=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.out_dim = 3 * channels


