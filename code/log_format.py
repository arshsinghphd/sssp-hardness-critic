"""The format of children.csv: one log row per child tried.

hill.py writes rows with Child.to_row, and readers such as check_pilot.py
read them with Child.from_row. Keeping the column list and the
conversions in this one module means a change to the format is made once,
and both sides follow it.

A child is the graph made from the current graph by one or more moves.
The unguided search makes one move per child; the guided search and the
random-subset control make several. All searches use the same columns:

    child       the attempt number, counting every child tried (1, 2, ...)
    parent      the number of accepted children before this one, so rows
                with the same parent were all made from the same graph
    kind        "increase", "decrease" or "flip" for a one-move child,
                "subset" for a child made of several moves
    moves       the changes, as a JSON list of [u, v, w_old, w_new], one
                per changed edge; a flip appears as w_new = -w_old
    k           the number of negative edges in the child
    invalid     "" if the child is valid; "cycle" if it has a negative
                cycle; "k" if its k is more than 1 from the target
    score       the child's RAM-model score, empty if invalid
    accepted    1 if the child became the next current graph, otherwise 0
    rounds, scans, relaxations, updates, heapified, pops, pushes
                the seven BFD counts (see bfd.py), empty if invalid

The seven counts are logged for every valid child, so the score can be
recomputed under another measure (for example rounds alone) with no new
BFD runs.

Training does not read this file: a training example is the start graph
and the best graph, stored in final.json. This file is for checking
(check_pilot.py replays every row), analysis, and later work.
"""

import json                       # new: the moves column is JSON
from dataclasses import dataclass

# The seven BFD counts, in the order bfd.py names them. Moved here from
# hill.py, since both the log and the search use them.
WORK_KEYS = [
    "rounds", "scans", "relaxations", "updates",
    "heapified", "pops", "pushes",
]

CHILDREN_COLUMNS = [
    "child", "parent", "kind", "moves", "k",
    "invalid", "score", "accepted", *WORK_KEYS,
]

KINDS = ("increase", "decrease", "flip", "subset")   # allowed in "kind"
INVALID_REASONS = ("", "cycle", "k")                 # allowed in "invalid"
