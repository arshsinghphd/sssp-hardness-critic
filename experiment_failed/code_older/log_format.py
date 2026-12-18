"""The format of children.csv, the one log row per child tried.

hill.py writes rows with Child.to_row, and readers such as ranker_data.py
and check_pilot.py read them with Child.from_row. Keeping the column list
and the conversions in this one module means a change to the format is made
once, and both sides follow it.

Columns:
    child    the attempt number, counting every child tried (1, 2, 3, ...)
    parent   the number of accepted children before this one, so rows with
             the same parent form one candidate set
    u, v     the edge that was changed
    w_old    its weight before the change
    w_new    its weight after the change
    invalid  1 if the child has a negative cycle (not scored), otherwise 0
    score    the child's RAM-model score, empty if invalid
    accepted 1 if the child became the next parent, otherwise 0
"""

from dataclasses import dataclass

CHILDREN_COLUMNS = [
    "child", "parent", "u", "v", "w_old", "w_new",
    "invalid", "score", "accepted",
]


@dataclass(frozen=True)
class Child:
    """One row of children.csv.

    Attributes:
        child: The attempt number of this child.
        parent: The number of accepted children before this one.
        u: Start vertex of the changed edge.
        v: End vertex of the changed edge.
        w_old: The edge's weight before the change.
        w_new: The edge's weight after the change.
        invalid: True if the child has a negative cycle.
        score: The child's RAM-model score, or None if invalid.
        accepted: True if the child became the next parent.
    """

    child: int
    parent: int
    u: int
    v: int
    w_old: int
    w_new: int
    invalid: bool
    score: int | None
    accepted: bool

    def to_row(self):
        """Return this child as a list of strings in column order.

        Returns:
            A list of nine values, ready for csv.writer.writerow.
        """
        return [
            self.child,
            self.parent,
            self.u,
            self.v,
            self.w_old,
            self.w_new,
            int(self.invalid),
            "" if self.score is None else self.score,
            int(self.accepted),
        ]

    @classmethod
    def from_row(cls, row):
        """Build a Child from one row read by csv.DictReader.

        Args:
            row: A dict with the keys in CHILDREN_COLUMNS, as strings.

        Returns:
            The Child for this row.

        Raises:
            ValueError: If a value is not an integer, or if a child is
                marked invalid but has a score, or valid but has none.
        """
        invalid = bool(int(row["invalid"]))
        score = None if row["score"] == "" else int(row["score"])
        if invalid and score is not None:
            raise ValueError(f"child {row['child']} is invalid but has a score")
        if not invalid and score is None:
            raise ValueError(f"child {row['child']} is valid but has no score")
        return cls(
            child=int(row["child"]),
            parent=int(row["parent"]),
            u=int(row["u"]),
            v=int(row["v"]),
            w_old=int(row["w_old"]),
            w_new=int(row["w_new"]),
            invalid=invalid,
            score=score,
            accepted=bool(int(row["accepted"])),
        )
