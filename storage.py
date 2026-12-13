"""Save and load the MAP-Elites grid.

The elites are saved as JSON, one record per filled cell. Each record
holds the cell label, n, m, k, score, seed, and the edge list. Empty
cells are left out of the JSON and appear in the CSV summary instead.

The summary is a CSV file with one row per cell, so every cell is
listed, filled or not.

Every write goes to a temporary file first and is then renamed over the
target. A crash during a write therefore leaves the previous file
intact.

This module does file input and output only. It imports nothing from
the search or scoring code.
"""

import csv
import io
import json
import os

SUMMARY_COLUMNS = ["m_index", "k_index", "filled", "n", "m", "k", "score", "seed"]
ELITE_KEYS = ("n", "m", "k", "score", "seed")


def run_folder(base, search, n, seed):
    """Create the folder for one run and return its path.

    The folder is named by search, size, and seed, for example
    base/random_n512_seed3.
    """
    path = os.path.join(base, f"{search}_n{n}_seed{seed}")
    os.makedirs(path, exist_ok=True)
    return path


def write_atomic(path, text):
    """Write text to path through a temporary file, then rename it."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())  # ask the disk to store the bytes now
    os.replace(tmp, path)     # the old file stays until this line runs


def to_records(elites):
    """Turn the elites dict into a list of JSON-ready records.

    Each filled cell becomes one record. The cell label is stored as a
    list, because JSON has no tuples, and None becomes null. Empty cells
    (value None) are skipped.

    Args:
        elites: A dict. Each key is a cell label (m_index, k_index). Each
            value is a dict with keys n, m, k, score, seed, and edges, or
            None for an empty cell.

    Returns:
        A list of dicts, one per filled cell. Each dict has a "cell" key,
        followed by the elite's keys.
    """
    records = []
    for cell, elite in elites.items():
        if elite is None:
            continue
        records.append({"cell": list(cell), **elite})
    return records


def save_elites(path, elites):
    """Save the filled cells to path as JSON."""
    write_atomic(path, json.dumps(to_records(elites)))


def load_elites(path):
    """Read a file written by save_elites and return the elites dict.

    Empty cells are not in the file, so they are not in the result.
    """
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    elites = {}
    for record in records:
        cell = tuple(record.pop("cell"))  # JSON gave us a list
        elites[cell] = record
    return elites


def write_summary(path, elites):
    """Write one CSV row per cell, including empty cells, to path."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SUMMARY_COLUMNS)
    writer.writeheader()
    for (m_index, k_index), elite in elites.items():
        row = {"m_index": m_index, "k_index": k_index, "filled": "no"}
        if elite is not None:
            row["filled"] = "yes"
            for key in ELITE_KEYS:
                row[key] = elite[key]
        writer.writerow(row)
    write_atomic(path, buffer.getvalue())

