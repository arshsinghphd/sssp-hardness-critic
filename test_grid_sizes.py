"""Tests for the grid's sizes, bin edges, and cell ranges in search.py."""

from search import (
    K_EDGES,
    M_BINS,
    M_EDGES,
    SIZES,
    grid_fill,
    k_bin,
    k_range,
    m_bin,
    m_range,
)


def test_sizes_are_as_decided():
    """The search runs on the nine sizes chosen for the experiment."""
    assert SIZES == [32, 48, 64, 96, 128, 192, 256, 384, 512]


def test_edge_lists_are_increasing():
    """Both edge lists are strictly increasing, so each bin is well defined."""
    assert M_EDGES == sorted(set(M_EDGES))
    assert K_EDGES == sorted(set(K_EDGES))


def test_bin_counts_match_the_decided_lists():
    """There are 18 m rows and 34 k/n edges, so 35 k columns with zero."""
    assert M_BINS == 18
    assert len(K_EDGES) == 34


def test_m_rows_have_no_gaps():
    """For each size, the non-empty m rows start at n and touch end to end."""
    for n in SIZES:
        rows = [m_range(n, i) for i in range(M_BINS)]
        filled = [row for row in rows if row[0] <= row[1]]
        assert filled[0][0] == n
        assert filled[-1][1] == n * (n - 1)
        for (_, high), (low, _) in zip(filled, filled[1:]):
            assert low == high + 1


def test_k_columns_have_no_gaps():
    """For a fixed m, the non-empty k columns touch end to end."""
    for n in SIZES:
        m = 4 * n
        ranges = [k_range(n, m, j) for j in range(len(K_EDGES))]
        filled = sorted(row for row in ranges if row[0] <= row[1])
        for (_, high), (low, _) in zip(filled, filled[1:]):
            assert low == high + 1


def test_empty_m_rows_are_none_in_the_grid():
    """At n = 32, the top m row needs more edges than n(n - 1) allows."""
    grid = grid_fill(32, seed=1)
    top = M_BINS - 1
    assert m_range(32, top)[0] > 32 * 31
    for j in [None, *range(len(K_EDGES))]:
        assert grid[(top, j)] is None


def test_zero_column_is_filled_when_its_row_is_not_empty():
    """Every non-empty m row has a filled zero-k cell."""
    n = 32
    grid = grid_fill(n, seed=1)
    for i in range(M_BINS):
        low, high = m_range(n, i)
        if low <= high:
            assert grid[(i, None)] is not None


def test_filled_cells_sit_in_their_row_and_column():
    """Each filled cell's graph has m in its row and k in its column."""
    n = 32
    grid = grid_fill(n, seed=1)
    for (i, j), edges in grid.items():
        if edges is None:
            continue
        m = len(edges)
        k = sum(1 for _, _, w in edges if w < 0)
        assert m_bin(n, m) == i
        assert k_bin(n, k) == j


def test_grid_has_every_cell():
    """Each size has M_BINS rows of len(K_EDGES) + 1 columns."""
    for n in (32, 48):
        grid = grid_fill(n, seed=1)
        assert len(grid) == M_BINS * (len(K_EDGES) + 1)
