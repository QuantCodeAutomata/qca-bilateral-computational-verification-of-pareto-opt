"""
Tests for src/optimizer.py: weighted objective, grid argmin, and K*(Lambda).
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.optimizer import (
    weighted_objective,
    grid_argmin,
    compute_argmin_on_grid,
    compute_K_star,
    union_K_star,
    _deduplicate,
    compute_argmin_indexed,
    compute_K_star_fast,
    union_K_star_fast,
)
from src.combinatorics import (
    enumerate_An,
    support_pattern_to_matrix,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_quadratic_risks(centers):
    """Risk functions: rho_i(d) = (d[0] - c_i)^2."""
    return [lambda d, c=c: (d[0] - c) ** 2 for c in centers]


def make_linear_risks(slopes):
    """Risk functions: rho_i(d) = slope_i * d[0]."""
    return [lambda d, s=s: s * float(d[0]) for s in slopes]


# ---------------------------------------------------------------------------
# weighted_objective
# ---------------------------------------------------------------------------

class TestWeightedObjective:
    def test_equal_weights(self):
        risk_fns = make_quadratic_risks([0.0, 1.0])
        d = np.array([0.5])
        w = np.array([0.5, 0.5])
        val = weighted_objective(d, w, risk_fns)
        # (0.5-0)^2 * 0.5 + (0.5-1)^2 * 0.5 = 0.125 + 0.125 = 0.25
        assert abs(val - 0.25) < 1e-10

    def test_zero_weights_skipped(self):
        risk_fns = make_linear_risks([1.0, 100.0])
        d = np.array([2.0])
        w = np.array([1.0, 0.0])
        val = weighted_objective(d, w, risk_fns)
        assert abs(val - 2.0) < 1e-10

    def test_all_zero_weights(self):
        risk_fns = make_linear_risks([5.0, 10.0])
        d = np.array([1.0])
        w = np.array([0.0, 0.0])
        val = weighted_objective(d, w, risk_fns)
        assert val == 0.0


# ---------------------------------------------------------------------------
# grid_argmin
# ---------------------------------------------------------------------------

class TestGridArgmin:
    def test_unique_minimum(self):
        grid = np.array([[0.0], [1.0], [2.0]])
        obj = np.array([5.0, 1.0, 3.0])
        minimizers = grid_argmin(grid, obj, tol=1e-8)
        assert len(minimizers) == 1
        np.testing.assert_allclose(minimizers[0], [1.0])

    def test_tied_minimum(self):
        grid = np.array([[0.0], [1.0], [2.0]])
        obj = np.array([1.0, 1.0, 3.0])
        minimizers = grid_argmin(grid, obj, tol=1e-8)
        assert len(minimizers) == 2

    def test_all_equal(self):
        grid = np.array([[0.0], [1.0], [2.0]])
        obj = np.array([2.0, 2.0, 2.0])
        minimizers = grid_argmin(grid, obj, tol=1e-8)
        assert len(minimizers) == 3

    def test_tol_widens_minimizer_set(self):
        grid = np.array([[0.0], [1.0]])
        obj = np.array([1.0, 1.0001])
        narrow = grid_argmin(grid, obj, tol=1e-6)
        wide = grid_argmin(grid, obj, tol=1e-3)
        assert len(narrow) == 1
        assert len(wide) == 2


# ---------------------------------------------------------------------------
# compute_argmin_on_grid
# ---------------------------------------------------------------------------

class TestComputeArgminOnGrid:
    def test_linear_risk_unique_min(self):
        """Minimize 1*rho_1 where rho_1(d) = d[0] → minimizer at d=0."""
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        risk_fns = make_linear_risks([1.0])
        w = np.array([1.0])
        mins, min_val = compute_argmin_on_grid(grid, w, risk_fns)
        assert abs(min_val) < 1e-10
        assert abs(mins[0, 0]) < 1e-10

    def test_combined_objective_min_at_interior(self):
        """Minimize 0.5*(d-0)^2 + 0.5*(d-1)^2 → minimum at d=0.5."""
        grid = np.linspace(0, 1, 101).reshape(-1, 1)
        risk_fns = make_quadratic_risks([0.0, 1.0])
        w = np.array([0.5, 0.5])
        mins, min_val = compute_argmin_on_grid(grid, w, risk_fns)
        assert abs(mins[0, 0] - 0.5) < 0.02

    def test_returns_array(self):
        grid = np.linspace(0, 1, 5).reshape(-1, 1)
        risk_fns = make_linear_risks([1.0])
        w = np.array([1.0])
        mins, _ = compute_argmin_on_grid(grid, w, risk_fns)
        assert isinstance(mins, np.ndarray)
        assert mins.ndim == 2


# ---------------------------------------------------------------------------
# compute_K_star
# ---------------------------------------------------------------------------

class TestComputeKStar:
    def test_single_stage_recovers_argmin(self):
        """With one stage (all agents), K* = first-stage argmin."""
        grid = np.linspace(0, 1, 101).reshape(-1, 1)
        risk_fns = make_linear_risks([1.0, 1.0])
        agents = frozenset({1, 2})
        # Partition ({1,2}): one stage with equal weights 0.5 each
        from src.combinatorics import ordered_set_partitions
        partitions = ordered_set_partitions(agents)
        joint_partition = [p for p in partitions if len(p) == 1][0]
        Lambda = support_pattern_to_matrix(list(joint_partition), agents)
        K = compute_K_star(Lambda, grid, risk_fns, tol=1e-8)
        assert len(K) >= 1
        np.testing.assert_allclose(K[0, 0], 0.0, atol=1e-10)

    def test_two_stage_narrows_set(self):
        """
        Two agents with conflicting optima in a 2-D decision space.
        rho1(d) = d[0], rho2(d) = -d[0]+d[1].
        Stage 1 (agent 1 alone): minimize d[0] → minimizer set d[0]=0.
        Stage 2 (agent 2 alone): minimize -d[0]+d[1] on {d[0]=0} → minimize d[1].
        Result: (0, 0).
        """
        ia = np.linspace(0, 1, 11)
        ib = np.linspace(0, 1, 11)
        IA, IB = np.meshgrid(ia, ib)
        grid = np.column_stack([IA.ravel(), IB.ravel()])

        rf1 = lambda d: float(d[0])
        rf2 = lambda d: float(-d[0] + d[1])
        risk_fns = [rf1, rf2]

        # Stage 1: agent 1, Stage 2: agent 2
        agents = frozenset({1, 2})
        Lambda = support_pattern_to_matrix(
            [frozenset({1}), frozenset({2})], agents
        )
        K = compute_K_star(Lambda, grid, risk_fns, tol=1e-5)
        assert any(abs(pt[0]) < 0.01 and abs(pt[1]) < 0.01 for pt in K)

    def test_all_n1_classes_subset_of_grid(self):
        """Every K*(Lambda) for n=1 classes is a subset of the feasible grid."""
        grid = np.linspace(0, 1, 21).reshape(-1, 1)
        risk_fns = make_linear_risks([1.0, -1.0])
        agents = frozenset({1, 2})
        partitions = enumerate_An(1)
        for p in partitions:
            Lambda = support_pattern_to_matrix(list(p), agents)
            K = compute_K_star(Lambda, grid, risk_fns, tol=1e-6)
            assert len(K) >= 0  # non-negative number of results
            for pt in K:
                # Each point must be a near-member of the grid
                assert any(abs(pt[0] - g[0]) < 1e-6 for g in grid)


# ---------------------------------------------------------------------------
# union_K_star
# ---------------------------------------------------------------------------

class TestUnionKStar:
    def test_empty_union_for_empty_list(self):
        grid = np.linspace(0, 1, 5).reshape(-1, 1)
        result = union_K_star([], grid, make_linear_risks([1.0]))
        assert len(result) == 0

    def test_union_deduplicated(self):
        """Same Lambda twice → union has same size as once."""
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        risk_fns = make_linear_risks([1.0, 1.0])
        agents = frozenset({1, 2})
        Lambda = support_pattern_to_matrix([frozenset({1, 2})], agents)
        result_once = union_K_star([Lambda], grid, risk_fns)
        result_twice = union_K_star([Lambda, Lambda], grid, risk_fns)
        assert len(result_once) == len(result_twice)


# ---------------------------------------------------------------------------
# _deduplicate
# ---------------------------------------------------------------------------

class TestDeduplicate:
    def test_no_duplicates(self):
        pts = np.array([[0.0, 0.0], [1.0, 1.0]])
        result = _deduplicate(pts, tol=1e-6)
        assert len(result) == 2

    def test_all_duplicates(self):
        pts = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
        result = _deduplicate(pts, tol=1e-6)
        assert len(result) == 1

    def test_near_duplicates_removed(self):
        pts = np.array([[0.0], [1e-8], [1.0]])
        result = _deduplicate(pts, tol=1e-6)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# compute_argmin_indexed
# ---------------------------------------------------------------------------

class TestComputeArgminIndexed:
    """Index-based argmin over a pre-computed risk matrix."""

    def test_returns_global_minimiser(self):
        """On the full index range, must return the index with minimum weighted risk."""
        rm  = np.array([[3.0, 1.0],
                        [1.0, 3.0],
                        [2.0, 2.0]])
        w   = np.array([1.0, 0.0])        # weight only agent 1 → min at index 1
        idx = np.arange(3, dtype=int)
        out = compute_argmin_indexed(rm, w, idx)
        assert 1 in out.tolist()

    def test_ties_all_returned(self):
        """All tied minimisers must be included."""
        rm  = np.array([[1.0, 1.0],
                        [1.0, 1.0],
                        [2.0, 2.0]])
        w   = np.array([0.5, 0.5])        # objective: row 0 & 1 tied at 1, row 2 at 2
        idx = np.arange(3, dtype=int)
        out = compute_argmin_indexed(rm, w, idx)
        assert set(out.tolist()) == {0, 1}

    def test_subset_only_considers_current_idx(self):
        """Only the provided index subset should be searched."""
        rm  = np.array([[0.0, 0.0],       # global min — excluded from idx
                        [5.0, 5.0],
                        [3.0, 3.0]])
        w   = np.array([1.0, 1.0])
        idx = np.array([1, 2], dtype=int)  # exclude row 0
        out = compute_argmin_indexed(rm, w, idx)
        assert set(out.tolist()) == {2}    # row 2 has lower objective within idx

    def test_single_element_idx(self):
        """Single-element index set must be returned unchanged."""
        rm  = np.array([[4.0, 4.0]])
        w   = np.array([0.5, 0.5])
        idx = np.array([0], dtype=int)
        out = compute_argmin_indexed(rm, w, idx)
        assert list(out) == [0]

    def test_output_is_subset_of_input(self):
        rng = np.random.default_rng(11)
        rm  = rng.random((20, 3))
        w   = np.array([0.3, 0.4, 0.3])
        idx = np.arange(20, dtype=int)
        out = compute_argmin_indexed(rm, w, idx)
        assert set(out.tolist()).issubset(set(idx.tolist()))
        assert len(out) >= 1


# ---------------------------------------------------------------------------
# compute_K_star_fast
# ---------------------------------------------------------------------------

class TestComputeKStarFast:
    """Fast-path K*(Lambda) must agree with the callable-based compute_K_star."""

    def _build_scenario(self, n_grid=31, n_agents=2):
        """Minimal grid and risk matrix with known structure."""
        rng = np.random.default_rng(3)
        grid = np.linspace(0, 1, n_grid).reshape(-1, 1)
        rm   = rng.random((n_grid, n_agents))
        return grid, rm

    def test_output_type_and_bounds(self):
        """Returned indices must be valid integer indices into the grid."""
        grid, rm = self._build_scenario()
        partitions = enumerate_An(n=1)
        agent_set  = frozenset({1, 2})
        Lambda = support_pattern_to_matrix(list(partitions[0]), agent_set)
        out = compute_K_star_fast(Lambda, rm)
        assert out.dtype.kind == 'i' or out.dtype.kind == 'u'
        assert np.all(out >= 0) and np.all(out < len(grid))

    def test_nonempty_output(self):
        """K*(Lambda) must always be nonempty."""
        grid, rm = self._build_scenario(n_grid=20, n_agents=2)
        for part in enumerate_An(n=1):
            Lambda = support_pattern_to_matrix(list(part), frozenset({1, 2}))
            out = compute_K_star_fast(Lambda, rm)
            assert len(out) >= 1

    def test_agrees_with_callable_K_star(self):
        """Fast-path must return the same grid points as the callable version."""
        grid, rm = self._build_scenario(n_grid=25, n_agents=2)
        partitions = enumerate_An(n=1)
        agent_set  = frozenset({1, 2})
        risk_fns   = [
            lambda d, k=k: float(rm[int(round(d[0] * (len(grid) - 1))), k])
            for k in range(2)
        ]
        for part in partitions:
            Lambda = support_pattern_to_matrix(list(part), agent_set)
            fast_idx = compute_K_star_fast(Lambda, rm)
            slow_pts = compute_K_star(Lambda, grid, risk_fns)
            fast_pts = grid[fast_idx]
            # Each fast point should be (very near) a slow point
            for fp in fast_pts:
                dists = np.linalg.norm(slow_pts - fp, axis=1)
                assert dists.min() < 1e-8, f"Fast point {fp} not in slow K*."

    def test_joint_stage_selects_overall_min(self):
        """A single-column Lambda selects the global weighted minimiser."""
        # Two agents, five grid points; row 3 has minimum weighted risk.
        rm = np.array([[5.0, 1.0],
                       [4.0, 2.0],
                       [3.0, 3.0],
                       [1.0, 4.0],   # min for w=[0.8, 0.2]: 0.8+0.8=1.6
                       [2.0, 5.0]])
        w_col = np.array([0.8, 0.2])
        Lambda = np.column_stack([w_col, np.zeros(2)])
        out = compute_K_star_fast(Lambda, rm)
        assert 3 in out.tolist(), f"Expected index 3 in output, got {out}."


# ---------------------------------------------------------------------------
# union_K_star_fast
# ---------------------------------------------------------------------------

class TestUnionKStarFast:
    """union_K_star_fast must contain every per-Lambda K*(Lambda)."""

    def _lambdas_and_rm(self, n_grid=40, n=1):
        rng        = np.random.default_rng(55)
        rm         = rng.random((n_grid, n + 1))
        agent_set  = frozenset(range(1, n + 2))
        partitions = enumerate_An(n=n)
        lambdas    = [support_pattern_to_matrix(list(p), agent_set) for p in partitions]
        return lambdas, rm

    def test_union_contains_each_K_star(self):
        """Union must be a superset of each individual K*(Lambda)."""
        lambdas, rm = self._lambdas_and_rm(n_grid=40, n=1)
        union_idx   = union_K_star_fast(lambdas, rm)
        for L in lambdas:
            k_idx = compute_K_star_fast(L, rm)
            assert set(k_idx.tolist()).issubset(set(union_idx.tolist()))

    def test_sorted_unique_output(self):
        """Returned indices must be sorted and unique."""
        lambdas, rm = self._lambdas_and_rm()
        out = union_K_star_fast(lambdas, rm)
        assert list(out) == sorted(set(out.tolist()))

    def test_nonempty(self):
        lambdas, rm = self._lambdas_and_rm()
        out = union_K_star_fast(lambdas, rm)
        assert len(out) >= 1

    def test_bilateral_three_lambdas(self):
        """For n=1 there are exactly 3 partitions; union must be computed correctly."""
        lambdas, rm = self._lambdas_and_rm(n_grid=30, n=1)
        assert len(lambdas) == 3, f"Expected 3 A_1 matrices, got {len(lambdas)}."
        union_idx = union_K_star_fast(lambdas, rm)
        assert len(union_idx) >= 1 and np.all(union_idx < len(rm))
