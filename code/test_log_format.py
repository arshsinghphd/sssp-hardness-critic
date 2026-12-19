"""Tests for log_format.py.

Run from the repository folder with:

    python -m unittest test_log_format

A Child must survive a round trip through children.csv unchanged, and an
inconsistent Child must be refused, whether it is being written or read.
"""

import csv
import io
import unittest

from log_format import CHILDREN_COLUMNS, WORK_KEYS, Child

WORK = {key: i for i, key in enumerate(WORK_KEYS)}


def make(**changes):
    """Return a valid one-move Child, with some fields changed.

    Args:
        **changes: Fields to replace in the default child.

    Returns:
        The Child. Raises ValueError if the changes make it inconsistent.
    """
    fields = dict(child=1, parent=0, kind="increase",
                  moves=((0, 1, 200, 300),), k=40, invalid="",
                  score=950, accepted=True, work=WORK)
    fields.update(changes)
    return Child(**fields)


def round_trip(children):
    """Write children to an in-memory CSV file and read them back.

    Args:
        children: A list of Child objects.

    Returns:
        The list of Child objects read back.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CHILDREN_COLUMNS)
    for child in children:
        writer.writerow(child.to_row())
    buffer.seek(0)
    return [Child.from_row(row) for row in csv.DictReader(buffer)]


class TestRoundTrip(unittest.TestCase):
    """Writing then reading a child gives the same child."""

    def test_valid_one_move(self):
        """A valid one-move child survives the round trip."""
        children = [make()]
        self.assertEqual(round_trip(children), children)

    def test_flip(self):
        """A flip survives, with w_new = -w_old."""
        children = [make(kind="flip", moves=((3, 12, 200, -200),), k=41)]
        self.assertEqual(round_trip(children), children)

    def test_invalid_subset(self):
        """An invalid subset child, with no score or counts, survives."""
        children = [make(kind="subset",
                         moves=((3, 12, -200, 200), (1, 2, -75, -500)),
                         invalid="cycle", score=None, accepted=False,
                         work=None)]
        self.assertEqual(round_trip(children), children)

    def test_k_out_of_range(self):
        """A child refused for its k survives, with reason "k"."""
        children = [make(kind="subset",
                         moves=((0, 1, 200, -200), (2, 3, 50, -50)),
                         k=42, invalid="k", score=None, accepted=False,
                         work=None)]
        self.assertEqual(round_trip(children), children)


class TestRefused(unittest.TestCase):
    """An inconsistent child cannot be created."""

    def test_unknown_kind(self):
        """Only the four kinds are allowed."""
        with self.assertRaises(ValueError):
            make(kind="swap")

    def test_unknown_reason(self):
        """Only "", "cycle" and "k" are allowed as reasons."""
        with self.assertRaises(ValueError):
            make(invalid="bad", score=None, accepted=False, work=None)

    def test_no_moves(self):
        """A child must change something."""
        with self.assertRaises(ValueError):
            make(moves=())

    def test_one_move_kind_with_two_moves(self):
        """Increase, decrease and flip are one-move kinds."""
        with self.assertRaises(ValueError):
            make(moves=((0, 1, 200, 300), (1, 2, -75, -80)))

    def test_invalid_with_score(self):
        """An invalid child has no score."""
        with self.assertRaises(ValueError):
            make(invalid="cycle", accepted=False, work=None)

    def test_invalid_accepted(self):
        """An invalid child is never accepted."""
        with self.assertRaises(ValueError):
            make(invalid="cycle", score=None, work=None)

    def test_valid_without_counts(self):
        """A valid child has all seven BFD counts."""
        with self.assertRaises(ValueError):
            make(work=None)

    def test_unreadable_value(self):
        """A non-number where a number belongs is refused on reading."""
        row = dict(zip(CHILDREN_COLUMNS, make().to_row()))
        row = {key: str(value) for key, value in row.items()}
        row["k"] = "forty"
        with self.assertRaises(ValueError):
            Child.from_row(row)


if __name__ == "__main__":
    unittest.main()
