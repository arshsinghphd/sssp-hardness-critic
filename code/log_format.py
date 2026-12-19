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


@dataclass(frozen=True)
class Child:
    """One row of children.csv.

    Attributes:
        child: The attempt number of this child.
        parent: The number of accepted children before this one.
        kind: "increase", "decrease", "flip" or "subset".
        moves: The changes, as a tuple of (u, v, w_old, w_new) tuples.
        k: The number of negative edges in the child.
        invalid: "" if valid, "cycle" or "k" if invalid.
        score: The child's RAM-model score, or None if invalid.
        accepted: True if the child became the next current graph.
        work: The seven BFD counts as a dict keyed by WORK_KEYS, or None
            if invalid.
    """

    child: int
    parent: int
    kind: str
    moves: tuple        # a tuple (not a list) so the record stays frozen
    k: int
    invalid: str
    score: int | None
    accepted: bool
    work: dict | None

    def __post_init__(self):
        """Check that the fields agree with each other.

        Raises:
            ValueError: If the kind or reason is unknown, a valid child
                lacks its score or counts, an invalid child has them, an
                invalid child is accepted, or a one-move kind has more
                than one move.
        """
        if self.kind not in KINDS:
            raise ValueError(f"child {self.child}: unknown kind {self.kind}")
        if self.invalid not in INVALID_REASONS:
            raise ValueError(
                f"child {self.child}: unknown invalid reason {self.invalid}"
            )
        if not self.moves:                       # a child changes something
            raise ValueError(f"child {self.child}: no moves")
        if self.kind != "subset" and len(self.moves) != 1:
            raise ValueError(
                f"child {self.child}: kind {self.kind} needs one move"
            )
        if self.invalid:
            # An invalid child is never scored and never accepted.
            if self.score is not None or self.work is not None:
                raise ValueError(
                    f"child {self.child} is invalid but has a score"
                )
            if self.accepted:
                raise ValueError(f"child {self.child} is invalid but accepted")
        elif self.score is None or self.work is None:
            # A valid child always has its score and all seven counts.
            raise ValueError(f"child {self.child} is valid but has no score")

        def to_row(self):
        """Return this child as a list of values in column order.

        Returns:
            A list ready for csv.writer.writerow.
        """
            # Invalid children have no counts: seven empty cells.
            counts = (["" for _ in WORK_KEYS] if self.work is None
                      else [self.work[key] for key in WORK_KEYS])
            return [
                self.child,
                self.parent,
                self.kind,
                json.dumps([list(move) for move in self.moves]),   # tuples -> JSON
                self.k,
                self.invalid,
                "" if self.score is None else self.score,
                int(self.accepted),                                # True -> 1
                *counts,
            ]

        @classmethod
        def from_row(cls, row):
            """Build a Child from one row read by csv.DictReader.

            Args:
                row: A dict with the keys in CHILDREN_COLUMNS, as strings.

            Returns:
                The Child for this row.

            Raises:
                ValueError: If a value cannot be read, or the fields disagree
                    (see __post_init__).
            """
            # JSON gives lists of numbers; turn them into tuples of ints.
            moves = tuple(tuple(int(x) for x in move)
                          for move in json.loads(row["moves"]))
            work = None
            if row["rounds"] != "":                  # empty means invalid child
                work = {key: int(row[key]) for key in WORK_KEYS}
            return cls(
                child=int(row["child"]),
                parent=int(row["parent"]),
                kind=row["kind"],
                moves=moves,
                k=int(row["k"]),
                invalid=row["invalid"],
                score=None if row["score"] == "" else int(row["score"]),
                accepted=bool(int(row["accepted"])),
                work=work,
            )

