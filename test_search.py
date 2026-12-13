"""Tests for grid_fill and the cell helpers in search.py."""

from search import K_EDGES, M_BINS, grid_fill, k_bin, m_bin


def test_grid_has_every_cell():
    """Every m row has the zero-k column plus one column per k edge."""
    grid = grid_fill(32, seed=7)
    assert len(grid) == M_BINS * (len(K_EDGES) + 1)


def test_same_seed_gives_same_grid():
    """The same seed gives the same grid."""
    assert grid_fill(32, seed=7) == grid_fill(32, seed=7)


def test_stored_graphs_match_their_labels():
    """Each stored graph's m and k fall in the bins of its cell label."""
    n = 64
    grid = grid_fill(n, seed=1)
    for (m_index, k_index), edges in grid.items():
        if edges is None:
            continue
        m = len(edges)
        k = sum(1 for _, _, w in edges if w < 0)
        assert m_bin(n, m) == m_index
        assert k_bin(n, k) == k_index


def test_bin_zero_is_empty_for_n_32():
    """For n = 32, the first k column needs k/n in [1/512, 3/1024)."""
    grid = grid_fill(32, seed=1)
    for m_index in range(M_BINS):
        assert grid[(m_index, 0)] is None


def test_top_m_bin_is_capped():
    """Ratios far above the last m edge still land in the top m bin."""
    assert m_bin(32, 32 * 1000) == M_BINS - 1


def test_k_bin_known_values():
    """k_bin matches the values worked out by hand."""
    assert k_bin(512, 1) == 0
    assert k_bin(32, 1) == 8
    assert k_bin(512, 0) is None
