"""
Tests for src/ifpo.py: iFPO set computation and group risk functions.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.ifpo import group_risk, compute_iFPO, compute_iFPO_fast
from src.pareto import set_subset
from src.combinatorics import enumerate_An, support_pattern_to_matrix
from src.optimizer import union_K_star_fast


# ---------------------------------------------------------------------------
# group_risk
# ---------------------------------------------------------------------------

class TestGroupRisk:
    def _make_linear_risks(self, slopes):
        return [lambda d, s=s: s * float(d[0]) for s in slopes]

    def test_single_agent_group(self):
        rf = self._make_linear_risks([2.0, 3.0])
        d = np.array([1.0])
        val = group_risk(d, frozenset({1}), rf)
        assert abs(val - 2.0) < 1e-10

    def test_two_agent_group_equal_weights(self):
        """Group risk = (1/2)(rho_1 + rho_2)."""
        rf = self._make_linear_risks([2.0, 4.0])
        d = np.array([1.0])
        val = group_risk(d, frozenset({1, 2}), rf)
        assert abs(val - 3.0) < 1e-10  # (2+4)/2

    def test_full_group(self):
        """Group = all agents: equal-weight average."""
        rf = self._make_linear_risks([1.0, 2.0, 3.0])
        d = np.array([1.0])
        val = group_risk(d, frozenset({1, 2, 3}), rf)
        assert abs(val - 2.0) < 1e-10  # (1+2+3)/3


# ---------------------------------------------------------------------------
# compute_iFPO
# ---------------------------------------------------------------------------

class TestComputeIFPO:
    def _setup_2agent_linear(self, slope1=1.0, slope2=-1.0):
        """rho_1 = slope1 * d, rho_2 = slope2 * d."""
        rf = [
            lambda d, s=slope1: s * float(d[0]),
            lambda d, s=slope2: s * float(d[0]),
        ]
        grid = np.linspace(0.0, 1.0, 51).reshape(-1, 1)
        agent_set = frozenset({1, 2})
        return rf, grid, agent_set

    def test_iFPO_is_subset_of_feasible(self):
        """iFPO points must be feasible (within grid)."""
        rf, grid, agent_set = self._setup_2agent_linear()
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)
        for pt in ifpo:
            assert any(abs(pt[0] - g[0]) < 1e-5 for g in grid)

    def test_iFPO_nonempty(self):
        rf, grid, agent_set = self._setup_2agent_linear()
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)
        assert len(ifpo) > 0

    def test_iFPO_subset_of_pareto(self):
        """
        iFPO ⊆ PO: every iFPO point should be Pareto optimal.
        This is a key theoretical property to verify computationally.
        """
        from src.pareto import compute_pareto_set

        rf, grid, agent_set = self._setup_2agent_linear()
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)
        po, _ = compute_pareto_set(grid, rf, tol=1e-6)
        assert set_subset(ifpo, po, tol=1e-5), (
            "iFPO contains points not in PO, which violates theory."
        )

    def test_iFPO_bilateral_equals_pareto_under_assumption_dagger(self):
        """
        Bilateral (n=1) case: under convex risk measures and semi-linear premiums,
        iFPO = PO = union_A K*(Lambda).
        Here we test with a trade-off setup where iFPO should equal PO.

        rho1 = d (increasing), rho2 = 1-d (decreasing) → all points PO.
        iFPO should include all PO points (verified computationally).
        """
        from src.pareto import compute_pareto_set, set_equal

        rf = [
            lambda d: float(d[0]),
            lambda d: 1.0 - float(d[0]),
        ]
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        agent_set = frozenset({1, 2})

        po, _ = compute_pareto_set(grid, rf, tol=1e-6)
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)

        # Under linear risks with full trade-off, PO = all points, and iFPO should = PO
        assert set_equal(po, ifpo, tol=1e-5), (
            f"iFPO={len(ifpo)} != PO={len(po)} in bilateral trade-off case."
        )

    def test_iFPO_single_agent_group(self):
        """With one agent, iFPO = argmin of rho_1."""
        rf = [lambda d: float(d[0])]
        grid = np.linspace(0, 1, 11).reshape(-1, 1)
        agent_set = frozenset({1})
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)
        assert len(ifpo) >= 1
        assert all(abs(pt[0]) < 0.1 for pt in ifpo)  # minimized near 0

    def test_iFPO_both_minimized_same_direction(self):
        """
        rho_1 = d, rho_2 = 2*d: both minimized at d=0.
        PO = {0}, iFPO should also be {0}.
        """
        from src.pareto import compute_pareto_set

        rf = [lambda d: float(d[0]), lambda d: 2.0 * float(d[0])]
        grid = np.linspace(0, 1, 21).reshape(-1, 1)
        agent_set = frozenset({1, 2})

        po, _ = compute_pareto_set(grid, rf, tol=1e-6)
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-6)

        assert len(po) == 1
        assert abs(po[0, 0]) < 0.05
        assert len(ifpo) >= 1
        assert all(abs(pt[0]) < 0.05 for pt in ifpo)

    def test_iFPO_three_agents_nonempty(self):
        """Three-agent iFPO should be nonempty for a well-defined model."""
        rf = [
            lambda d: float(d[0]),
            lambda d: float(d[1]),
            lambda d: -float(d[0]) - float(d[1]),
        ]
        ia = np.linspace(0, 1, 11)
        ib = np.linspace(0, 1, 11)
        IA, IB = np.meshgrid(ia, ib)
        grid = np.column_stack([IA.ravel(), IB.ravel()])
        agent_set = frozenset({1, 2, 3})
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-5)
        assert len(ifpo) > 0


# ---------------------------------------------------------------------------
# compute_iFPO_fast
# ---------------------------------------------------------------------------

class TestComputeIFPOFast:
    """compute_iFPO_fast must agree with the callable-based compute_iFPO."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bilateral_rm_and_grid(n_grid: int = 30, seed: int = 7):
        """Return a random risk matrix and a 1-D decision grid for n=1."""
        rng  = np.random.default_rng(seed)
        grid = np.linspace(0, 1, n_grid).reshape(-1, 1)
        rm   = rng.random((n_grid, 2))   # 2 agents
        return grid, rm

    @staticmethod
    def _three_agent_rm_and_grid(n_grid: int = 11, seed: int = 13):
        """Return a random risk matrix and 2-D decision grid for n=2."""
        rng  = np.random.default_rng(seed)
        ia   = np.linspace(0, 1, n_grid)
        ib   = np.linspace(0, 1, n_grid)
        IA, IB = np.meshgrid(ia, ib)
        grid = np.column_stack([IA.ravel(), IB.ravel()])
        rm   = rng.random((len(grid), 3))   # 3 agents
        return grid, rm

    # ------------------------------------------------------------------
    # Basic contract tests
    # ------------------------------------------------------------------

    def test_returns_indices_bilateral(self):
        """Output must be integer indices inside the grid."""
        _, rm = self._bilateral_rm_and_grid()
        out   = compute_iFPO_fast(rm, agent_set=frozenset({1, 2}))
        assert out.dtype.kind in ('i', 'u'), "Expected integer dtype"
        assert np.all(out >= 0) and np.all(out < len(rm))

    def test_nonempty_bilateral(self):
        """iFPO must always be nonempty for any non-degenerate model."""
        _, rm = self._bilateral_rm_and_grid()
        out   = compute_iFPO_fast(rm, agent_set=frozenset({1, 2}))
        assert len(out) >= 1

    def test_sorted_unique_bilateral(self):
        """Returned indices must be sorted and duplicate-free."""
        _, rm = self._bilateral_rm_and_grid()
        out   = compute_iFPO_fast(rm, agent_set=frozenset({1, 2}))
        assert list(out) == sorted(set(out.tolist()))

    def test_nonempty_three_agents(self):
        _, rm = self._three_agent_rm_and_grid()
        out   = compute_iFPO_fast(rm, agent_set=frozenset({1, 2, 3}))
        assert len(out) >= 1

    # ------------------------------------------------------------------
    # Subset-of-grid check
    # ------------------------------------------------------------------

    def test_output_subset_of_full_index_range(self):
        _, rm = self._bilateral_rm_and_grid(n_grid=40)
        out   = compute_iFPO_fast(rm, agent_set=frozenset({1, 2}))
        assert set(out.tolist()).issubset(set(range(len(rm))))

    # ------------------------------------------------------------------
    # Agreement with callable-based compute_iFPO
    # ------------------------------------------------------------------

    def test_agrees_with_callable_iFPO_bilateral(self):
        """Fast-path must select the same grid points as compute_iFPO."""
        grid, rm = self._bilateral_rm_and_grid(n_grid=25, seed=42)
        agent_set = frozenset({1, 2})

        # Build callable risk functions that look up values in rm
        risk_fns = [
            (lambda k: lambda d: float(rm[int(round(d[0] * (len(grid) - 1))), k]))(k)
            for k in range(2)
        ]

        slow_pts  = compute_iFPO(grid, risk_fns, agent_set, tol=1e-8)
        fast_idx  = compute_iFPO_fast(rm, agent_set, tol=1e-8)
        fast_pts  = grid[fast_idx]

        # Every fast point must be in slow result and vice versa
        for fp in fast_pts:
            dists = np.linalg.norm(slow_pts - fp, axis=1)
            assert dists.min() < 1e-6, f"Fast point {fp} not found in slow iFPO."

        for sp in slow_pts:
            dists = np.linalg.norm(fast_pts - sp, axis=1)
            assert dists.min() < 1e-6, f"Slow point {sp} not found in fast iFPO."

    # ------------------------------------------------------------------
    # iFPO ⊆ PO structural check (bilateral; monotone risk functions)
    # ------------------------------------------------------------------

    def test_iFPO_subset_of_PO_bilateral(self):
        """
        For monotone risk functions (rho_1 increasing, rho_2 decreasing),
        PO = {0} and iFPO ⊆ {0}.
        """
        from src.pareto import pareto_filter_indexed

        n_grid = 31
        grid   = np.linspace(0, 1, n_grid).reshape(-1, 1)
        # rho_1(d) = d, rho_2(d) = 1 - d → joint min at d=0
        rm     = np.column_stack([grid[:, 0], 1.0 - grid[:, 0]])

        # pareto_filter_indexed returns indices of PO points in rm
        po_idx   = pareto_filter_indexed(rm, np.arange(len(rm), dtype=int))
        ifpo_idx = compute_iFPO_fast(rm, agent_set=frozenset({1, 2}))

        assert set(ifpo_idx.tolist()).issubset(set(po_idx.tolist())), (
            f"iFPO {ifpo_idx} is not a subset of PO {po_idx}."
        )

    # ------------------------------------------------------------------
    # iFPO = union K*(Lambda)   (bilateral theorem check via fast paths)
    # ------------------------------------------------------------------

    def test_iFPO_equals_union_K_star_bilateral(self):
        """
        For the bilateral case under convex risk functions,
        iFPO indices must equal union_{Lambda in A_1} K*(Lambda) indices.
        """
        rng       = np.random.default_rng(99)
        n_grid    = 50
        rm        = rng.random((n_grid, 2))
        agent_set = frozenset({1, 2})

        # Build all A_1 matrices
        partitions = enumerate_An(n=1)
        lambdas    = [support_pattern_to_matrix(list(p), agent_set) for p in partitions]
        assert len(lambdas) == 3, "Expected exactly 3 bilateral matrix classes."

        ifpo_idx  = compute_iFPO_fast(rm, agent_set, tol=1e-9)
        union_idx = union_K_star_fast(lambdas, rm, tol=1e-9)

        assert set(ifpo_idx.tolist()) == set(union_idx.tolist()), (
            f"iFPO ({len(ifpo_idx)} pts) ≠ union K* ({len(union_idx)} pts).\n"
            f"iFPO  = {sorted(ifpo_idx.tolist())}\n"
            f"union = {sorted(union_idx.tolist())}"
        )
