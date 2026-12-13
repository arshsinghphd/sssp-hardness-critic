"""Print how many cells are filled in each grid, for every size.

Run with: pytest -s test_grid_counts.py
The counts are read from the saved grid.json files, so no graphs are generated.
"""
from search import K_EDGES, M_BINS, SIZES
from storage import load_elites

CELLS_PER_GRID = M_BINS * (len(K_EDGES) + 1)


def count_saved(n, seed=0):
    """Return the saved elites for one size and seed, keyed by cell."""
    path = f"runs/start_n{n}_seed{seed}/grid.json"
    return load_elites(path)


def filled_by_row(elites):
    """Return how many cells are filled in each m row."""
    counts = [0] * M_BINS
    for m_index, _ in elites:
        counts[m_index] += 1
    return counts


def test_count_graphs_in_each_grid():
    """Print the filled cell count and the per-row counts for every size."""
    print("test_grid_counts.py")
    for n in SIZES:
        elites = count_saved(n)
        print(f"n={n}: {len(elites)} of {CELLS_PER_GRID} cells filled")
        print(f"   per m row: {filled_by_row(elites)}")


if __name__ == "__main__":
    test_count_graphs_in_each_grid()
