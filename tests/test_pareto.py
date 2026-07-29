"""
Tests for src/pareto.py: Pareto optimality filter and set-comparison utilities.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.pareto import (
    compute_risk_vectors,
    pareto_filter,
    compute_pareto_set,
    compute_pareto_set_fast,
    pareto_filter_indexed,
    is_member,
    set_subset,
    set_equal,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def risk_fn_pair(w1: float, w2: float):
    """rho_1(d) = w1*d[0], rho_2(d) = w2*d[0]."""
    return [
        lambda d, w=w1: w * float(d[0]),
        lambda d, w=w2: w * float(d[0]),
    ]


# ---------------------------------------------------------------------------
# compute_risk_vectors
# ---------------------------------------------------------------------------

class TestComputeRiskVectors:
    def test_shape(self):
        grid = np.linspace(0, 1, 5).reshape(-1, 1)
        rf = [lambda d: float(d[0]), lambda d: float(d[0]) ** 2]
        R = compute_risk_vectors(grid, rf)
        assert R.shape == (5, 2)

    def test_values(self):
        grid = np.array([[0.0], [1.0]])
        rf = [lambda d: float(d[0]), lambda d: 1.0 - float(d[0])]
        R = compute_risk_vectors(grid, rf)
        np.testing.assert_allclose(R[0], [0.0, 1.0])
        np.testing.assert_allclose(R[1], [1.0, 0.0])


# ---------------------------------------------------------------------------
# pareto_filter
# ---------------------------------------------------------------------------

class TestParetoFilter:
    def test_all_dominated_except_one(self):
        """
        Risks: (1,1) dominates (2,2) and (2,1) and (1,2)?
        Actually (1,1) dominates (2,2). (2,1) does not dominate (1,1).
        (1,1) and (1,2) and (2,1): (1,1) dominates (1,2) and (2,1)?
        (1,1) vs (1,2): equal in dim 0, 1 < 2 in dim 1 → (1,1) dominates.
        (1,1) vs (2,1): 1 < 2 in dim 0, equal in dim 1 → (1,1) dominates.
        So only (1,1) is PO.
        """
        grid = np.array([[0.0], [1.0], [2.0], [3.0]])
        # risks: decreasing in both → dominated except first
        risks = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        po_grid, po_risks = pareto_filter(grid, risks)
        assert len(po_grid) == 1
        np.testing.assert_allclose(po_grid[0], [0.0])

    def test_trade_off_all_pareto(self):
        """
        rho_1 decreasing and rho_2 increasing → all points are PO.
        """
        grid = np.array([[0.0], [1.0], [2.0]])
        risks = np.array([[3.0, 0.0], [2.0, 1.0], [1.0, 2.0]])
        po_grid, po_risks = pareto_filter(grid, risks)
        assert len(po_grid) == 3

    def test_single_agent(self):
        """With one agent, PO = unique minimum."""
        grid = np.array([[0.0], [1.0], [2.0]])
        risks = np.array([[3.0], [1.0], [2.0]])
        po_grid, po_risks = pareto_filter(grid, risks)
        assert len(po_grid) == 1
        np.testing.assert_allclose(po_grid[0], [1.0])

    def test_empty_grid(self):
        grid = np.zeros((0, 2))
        risks = np.zeros((0, 2))
        po_grid, po_risks = pareto_filter(grid, risks)
        assert len(po_grid) == 0

    def test_ties_not_dominated(self):
        """Two identical risk vectors: neither dominates the other."""
        grid = np.array([[0.0], [1.0]])
        risks = np.array([[2.0, 2.0], [2.0, 2.0]])
        po_grid, po_risks = pareto_filter(grid, risks)
        assert len(po_grid) == 2

    def test_three_agents_dominance(self):
        """Point (1,1,1) dominates (2,2,2) but not (0,2,2)."""
        grid = np.array([[0.0], [1.0], [2.0]])
        risks = np.array([[0.0, 2.0, 2.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        po_grid, _ = pareto_filter(grid, risks)
        # (2,2,2) is dominated by (1,1,1). (0,2,2) and (1,1,1) don't dominate each other.
        assert len(po_grid) == 2


# ---------------------------------------------------------------------------
# compute_pareto_set
# ---------------------------------------------------------------------------

class TestComputeParetoSet:
    def test_linear_trade_off(self):
        """rho1 = 1-d, rho2 = d. All points are PO."""
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        rf = [lambda d: 1.0 - float(d[0]), lambda d: float(d[0])]
        po_grid, po_risks = compute_pareto_set(grid, rf)
        assert len(po_grid) == len(grid)

    def test_min_is_po(self):
        """If one decision minimizes all risk functions, only it is PO."""
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        rf = [lambda d: float(d[0]), lambda d: float(d[0])]
        po_grid, po_risks = compute_pareto_set(grid, rf)
        assert len(po_grid) == 1
        assert abs(po_grid[0, 0]) < 1e-10


# ---------------------------------------------------------------------------
# is_member / set_subset / set_equal
# ---------------------------------------------------------------------------

class TestSetMembership:
    def test_is_member_true(self):
        point_set = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert is_member(np.array([0.0, 0.0]), point_set, tol=1e-6)

    def test_is_member_false(self):
        point_set = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert not is_member(np.array([0.5, 0.5]), point_set, tol=1e-6)

    def test_is_member_near(self):
        point_set = np.array([[0.0, 0.0]])
        assert is_member(np.array([1e-7, 1e-7]), point_set, tol=1e-6)

    def test_is_member_empty_set(self):
        assert not is_member(np.array([0.0]), np.zeros((0, 1)), tol=1e-6)

    def test_set_subset_empty(self):
        """Empty set is always a subset."""
        B = np.array([[0.0, 0.0]])
        assert set_subset(np.zeros((0, 2)), B, tol=1e-6)

    def test_set_subset_true(self):
        A = np.array([[0.0, 0.0]])
        B = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert set_subset(A, B, tol=1e-6)

    def test_set_subset_false(self):
        A = np.array([[0.5, 0.5]])
        B = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert not set_subset(A, B, tol=1e-6)

    def test_set_equal_same(self):
        A = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert set_equal(A, A, tol=1e-6)

    def test_set_equal_different(self):
        A = np.array([[0.0, 0.0]])
        B = np.array([[1.0, 1.0]])
        assert not set_equal(A, B, tol=1e-6)

    def test_set_equal_different_order(self):
        """Sets are equal regardless of row order."""
        A = np.array([[0.0], [1.0]])
        B = np.array([[1.0], [0.0]])
        assert set_equal(A, B, tol=1e-6)


# ---------------------------------------------------------------------------
# compute_pareto_set_fast (fast-path: takes precomputed risk matrix)
# ---------------------------------------------------------------------------

class TestComputeParetoSetFast:
    """Fast-path Pareto filter should match the standard callable version."""

    def _build_grid_and_risk(self, n_pts=50):
        """Simple two-agent scenario: trade-off on a circle arc."""
        t = np.linspace(0, np.pi / 2, n_pts)
        grid = t.reshape(-1, 1)
        risk_matrix = np.column_stack([np.cos(t), np.sin(t)])  # decreasing/increasing
        return grid, risk_matrix

    def test_output_shapes(self):
        grid, rm = self._build_grid_and_risk(100)
        po_grid, po_risks = compute_pareto_set_fast(grid, rm)
        assert po_grid.ndim == 2 and po_grid.shape[1] == 1
        assert po_risks.ndim == 2 and po_risks.shape[1] == 2
        assert len(po_grid) == len(po_risks)

    def test_matches_callable_version(self):
        """Fast-path must produce the same set as the callable-based version."""
        grid, rm = self._build_grid_and_risk(80)
        risk_fns = [lambda d, k=k: float(rm[np.argmin(np.abs(grid[:, 0] - d[0])), k])
                    for k in range(2)]
        po_fast, _ = compute_pareto_set_fast(grid, rm)
        po_std,  _ = compute_pareto_set(grid, risk_fns)
        assert set_equal(po_fast, po_std, tol=1e-6), (
            "Fast-path and callable versions produced different Pareto sets."
        )

    def test_single_point_grid(self):
        """A single feasible point is always Pareto optimal."""
        grid = np.array([[0.5]])
        rm   = np.array([[1.0, 2.0]])
        po_grid, po_risks = compute_pareto_set_fast(grid, rm)
        assert len(po_grid) == 1

    def test_all_dominated_except_extremes(self):
        """Interior points dominated by corners should be filtered out."""
        grid = np.array([[0.0], [0.5], [1.0]])
        # risk for grid point 0.5 is strictly worse in both dimensions
        rm = np.array([[1.0, 3.0],
                       [2.0, 4.0],
                       [3.0, 1.0]])
        po_grid, _ = compute_pareto_set_fast(grid, rm, tol=1e-8)
        # Point at index 1 is dominated by index 0 (1<2 in dim1, 3<4 in dim2)
        assert len(po_grid) == 2

    def test_nonempty_always(self):
        """Pareto set is always nonempty."""
        rng   = np.random.default_rng(99)
        grid  = rng.random((30, 2))
        rm    = rng.random((30, 3))
        po, _ = compute_pareto_set_fast(grid, rm)
        assert len(po) >= 1


# ---------------------------------------------------------------------------
# pareto_filter_indexed (index-based dominance filter)
# ---------------------------------------------------------------------------

class TestParetoFilterIndexed:
    """pareto_filter_indexed must agree with pareto_filter on the same sub-set."""

    def _setup(self):
        rng  = np.random.default_rng(7)
        rm   = rng.random((40, 2))
        idx  = np.arange(40, dtype=int)
        return rm, idx

    def test_output_is_subset_of_input_indices(self):
        rm, idx = self._setup()
        out = pareto_filter_indexed(rm, idx)
        assert set(out.tolist()).issubset(set(idx.tolist()))

    def test_nonempty_output(self):
        rm, idx = self._setup()
        out = pareto_filter_indexed(rm, idx)
        assert len(out) >= 1

    def test_agrees_with_pareto_filter(self):
        """Indexed filter must return the same rows as pareto_filter on the submatrix."""
        rm, idx = self._setup()
        sub_rm   = rm[idx]
        dummy_grid = np.arange(len(idx)).reshape(-1, 1).astype(float)
        po_coords, _ = pareto_filter(dummy_grid, sub_rm)
        fast_idx     = pareto_filter_indexed(rm, idx)
        # Map fast_idx back to sub-positions
        pos_fast = np.searchsorted(idx, fast_idx)
        pos_std  = po_coords[:, 0].astype(int)
        assert set(sorted(pos_fast.tolist())) == set(sorted(pos_std.tolist()))

    def test_partial_index_subset(self):
        """Filter correctly operates on a strict subset of the full risk matrix."""
        rm  = np.array([[1.0, 4.0],
                        [2.0, 3.0],
                        [0.5, 5.0],
                        [3.0, 0.5]])
        idx = np.array([0, 1])   # only first two rows
        out = pareto_filter_indexed(rm, idx)
        # row 0: (1,4), row 1: (2,3) → neither strictly dominates the other
        assert set(out.tolist()) == {0, 1}

    def test_all_identical_all_kept(self):
        """Identical-risk rows: none dominates another, all kept."""
        rm  = np.array([[2.0, 2.0]] * 5)
        idx = np.arange(5, dtype=int)
        out = pareto_filter_indexed(rm, idx)
        assert len(out) == 5
