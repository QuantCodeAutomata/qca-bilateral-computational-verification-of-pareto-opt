"""
Integration tests verifying the paper's stated methodology and results.

These tests check:
- Theorem-level claims (PO = U_A = iFPO in the bilateral case)
- Combinatorial counts (d(A_1)=3, d(A_2)=13, d(A_3)=75)
- Three-agent ES model validity
- Set-relation properties
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.combinatorics import (
    enumerate_An,
    d_A_recursion,
    count_ordered_partitions,
    support_pattern_to_matrix,
    partition_to_str,
)
from src.model import expected_shortfall, expected_value_premium
from src.feasible import bilateral_feasible_grid, three_agent_feasible_grid
from src.optimizer import compute_K_star, union_K_star
from src.pareto import compute_pareto_set, set_subset, set_equal
from src.ifpo import compute_iFPO


# ---------------------------------------------------------------------------
# Exp2: combinatorial count verification
# ---------------------------------------------------------------------------

class TestCombinatorics:
    def test_d_A1_equals_3(self):
        """Paper claim: d(A_1) = 3."""
        assert d_A_recursion(1) == 3

    def test_d_A2_equals_13(self):
        """Paper claim: d(A_2) = 13."""
        assert d_A_recursion(2) == 13

    def test_d_A3_equals_75(self):
        """Paper claim: d(A_3) = 75."""
        assert d_A_recursion(3) == 75

    def test_explicit_n1_count(self):
        """Explicit enumeration for n=1 gives 3 classes."""
        assert len(enumerate_An(1)) == 3

    def test_explicit_n2_count(self):
        """Explicit enumeration for n=2 gives 13 classes."""
        assert len(enumerate_An(2)) == 13

    def test_explicit_n3_count(self):
        """Explicit enumeration for n=3 gives 75 classes."""
        assert len(enumerate_An(3)) == 75

    def test_bijection_n1(self):
        """d(A_1) = |P(N_1)| = ordered Bell(2) = 3."""
        assert d_A_recursion(1) == count_ordered_partitions(2)

    def test_bijection_n2(self):
        """d(A_2) = |P(N_2)| = ordered Bell(3) = 13."""
        assert d_A_recursion(2) == count_ordered_partitions(3)

    def test_bijection_n3(self):
        """d(A_3) = |P(N_3)| = ordered Bell(4) = 75."""
        assert d_A_recursion(3) == count_ordered_partitions(4)

    def test_three_structures_n1(self):
        """
        For n=1, the 3 balanced sequential structures are:
        ({1,2}), ({1},{2}), ({2},{1}).
        """
        partitions = enumerate_An(1)
        partition_strs = {partition_to_str(p) for p in partitions}
        assert len(partition_strs) == 3

        # Check ({1,2}) is present
        found_joint = any(
            len(p) == 1 and frozenset({1, 2}) == list(p)[0]
            for p in partitions
        )
        assert found_joint, "Joint partition ({1,2}) missing from A_1."

        # Check ({1},{2}) and ({2},{1}) are both present
        found_12 = any(
            len(p) == 2 and p[0] == frozenset({1}) and p[1] == frozenset({2})
            for p in partitions
        )
        found_21 = any(
            len(p) == 2 and p[0] == frozenset({2}) and p[1] == frozenset({1})
            for p in partitions
        )
        assert found_12, "Sequential partition ({1},{2}) missing."
        assert found_21, "Sequential partition ({2},{1}) missing."


# ---------------------------------------------------------------------------
# Exp1: bilateral theorem verification
# ---------------------------------------------------------------------------

class TestBilateralTheorem:
    """
    Verify PO = U_A = iFPO for a concrete bilateral instance under Assumption (†).
    Uses mean-variance risk (convex) and expected-value premium (semi-linear).
    """

    def _build_bilateral_model(self):
        """Bilateral model: rho_1(ia) = (1-ia)^2, rho_2(ia) = ia^2."""
        # This is purely synthetic trade-off for quick testing.
        from src.model import variance_risk
        probs = np.array([0.5, 0.5])

        def risk1(d):
            ia = float(d[0])
            # Policyholder risk decreases with more ceding (but incurs premium)
            # Y_1 = 1-ia + 0.4*ia = 1 - 0.6*ia in the loss state
            Y1 = np.array([0.4 * ia, 1.0 - 0.6 * ia])
            return variance_risk(Y1, probs, lam=1.0)

        def risk2(d):
            ia = float(d[0])
            # Insurer risk: ceded - premium = ia - 0.4*ia = 0.6*ia in loss state
            Y2 = np.array([-0.4 * ia, 0.6 * ia])
            return variance_risk(Y2, probs, lam=1.0)

        return [risk1, risk2]

    def test_UA_subset_of_PO(self):
        """Theorem 3.X: U_A ⊆ PO always."""
        risk_fns = self._build_bilateral_model()
        grid = bilateral_feasible_grid(1.0, n_points=201)
        agents = frozenset({1, 2})
        partitions = enumerate_An(1)
        Lambdas = [support_pattern_to_matrix(list(p), agents) for p in partitions]
        U_A = union_K_star(Lambdas, grid, risk_fns, tol=1e-6)
        po, _ = compute_pareto_set(grid, risk_fns, tol=1e-6)
        assert set_subset(U_A, po, tol=1e-5), "U_A is not a subset of PO."

    def test_iFPO_subset_of_PO(self):
        """iFPO ⊆ PO by definition."""
        risk_fns = self._build_bilateral_model()
        grid = bilateral_feasible_grid(1.0, n_points=201)
        agents = frozenset({1, 2})
        ifpo = compute_iFPO(grid, risk_fns, agents, tol=1e-6)
        po, _ = compute_pareto_set(grid, risk_fns, tol=1e-6)
        assert set_subset(ifpo, po, tol=1e-5), "iFPO is not a subset of PO."

    def test_UA_equals_iFPO_bilateral(self):
        """Main theorem: iFPO = U_A in the bilateral case."""
        risk_fns = self._build_bilateral_model()
        grid = bilateral_feasible_grid(1.0, n_points=201)
        agents = frozenset({1, 2})
        partitions = enumerate_An(1)
        Lambdas = [support_pattern_to_matrix(list(p), agents) for p in partitions]
        U_A = union_K_star(Lambdas, grid, risk_fns, tol=1e-6)
        ifpo = compute_iFPO(grid, risk_fns, agents, tol=1e-6)
        assert set_equal(U_A, ifpo, tol=1e-5), (
            f"|U_A|={len(U_A)}, |iFPO|={len(ifpo)}: sets differ."
        )


# ---------------------------------------------------------------------------
# Exp3: ES model parameter validation
# ---------------------------------------------------------------------------

class TestExp3Parameters:
    """Verify the published numerical parameter instance for exp_3."""

    P_00 = 0.10
    P_A0 = 0.35
    P_0B = 0.40
    P_AB = 0.15
    ALPHA_1 = 0.95
    ALPHA_2 = 0.95
    ALPHA   = 0.75
    THETA_1 = 0.50
    THETA_2 = 0.20

    @property
    def probs(self):
        return np.array([self.P_00, self.P_A0, self.P_0B, self.P_AB])

    @property
    def p_a(self):
        return self.P_A0 + self.P_AB   # 0.50

    @property
    def p_b(self):
        return self.P_0B + self.P_AB   # 0.55

    def test_probabilities_sum_to_one(self):
        assert abs(self.probs.sum() - 1.0) < 1e-10

    def test_probabilities_nonnegative(self):
        assert np.all(self.probs >= 0)

    def test_alpha1_range(self):
        """alpha_1 in [1-p_a, 1]."""
        assert 1 - self.p_a <= self.ALPHA_1 <= 1

    def test_alpha2_range(self):
        """alpha_2 in [1-p_b, 1]."""
        assert 1 - self.p_b <= self.ALPHA_2 <= 1

    def test_alpha_range(self):
        """alpha in [max(1-p_a, 1-p_b), 1-p_ab]."""
        lo = max(1 - self.p_a, 1 - self.p_b)
        hi = 1 - self.P_AB
        assert lo <= self.ALPHA <= hi

    def test_premium_condition_1(self):
        """(1+theta_1)*p_a < 1."""
        assert (1 + self.THETA_1) * self.p_a < 1

    def test_premium_condition_2(self):
        """p_ab/(1-alpha) < (1+theta_2)*p_b < 1."""
        lhs = self.P_AB / (1 - self.ALPHA)
        mid = (1 + self.THETA_2) * self.p_b
        assert lhs < mid < 1.0

    def test_fairness_inequality(self):
        """Fairness condition holds."""
        lhs = 1 - self.P_AB / (1 - self.ALPHA)
        rhs = (1 - (1 + self.THETA_1) * self.p_a) + (1 - (1 + self.THETA_2) * self.p_b)
        assert lhs < rhs

    def test_es_at_zero_ceding(self):
        """
        At ia=0, ib=0 (no ceding):
        Y_1 = X_1, Y_2 = X_2.
        rho1 = ES_{0.95}(X_1), with X_1 in {0, 1, 0, 1} and probs.
        """
        a, b = 1.0, 2.0
        X1 = np.array([0.0, a, 0.0, a])
        probs = self.probs
        # Y_1 = X_1 when ia=ib=0, Pi_1=0
        r1 = expected_shortfall(X1, probs, self.ALPHA_1)
        # p(X1=a) = 0.5, p(X1=0) = 0.5
        # ES_{0.95}: top 5% → within the mass at a
        assert abs(r1 - a) < 1e-10, f"ES(X1)={r1} should be {a}."

    def test_es_at_full_ceding(self):
        """
        At ia=a (full ceding for ph1):
        Y_1 = Pi_1 when X_1=0, Y_1 = 0 - ia + Pi_1 = ia(1.5*0.5-1)=ia*(-0.25) ≥ 0 ... 
        Actually rho1(ia=a) = a - 0.25a = 0.75a (from analytic formula).
        """
        a = 1.0
        probs = self.probs
        p_a = self.p_a
        Pi_1 = (1 + self.THETA_1) * p_a * a   # 0.75
        X1 = np.array([0.0, a, 0.0, a])
        ia = a
        # Y_1 per state
        Y1 = X1 - np.where(X1 > 0, ia, 0.0) + Pi_1
        # = [Pi_1, 0+Pi_1, Pi_1, 0+Pi_1] = [0.75, 0.75, 0.75, 0.75]
        r1 = expected_shortfall(Y1, probs, self.ALPHA_1)
        assert abs(r1 - 0.75 * a) < 1e-10


# ---------------------------------------------------------------------------
# Exp4: multilateral set inclusions
# ---------------------------------------------------------------------------

class TestMultilateralInclusions:
    """
    Verify key multilateral set inclusion properties on a small 2-D model.
    Uses simple linear/quadratic risks for fast test execution.
    """

    def _setup(self):
        ia = np.linspace(0, 1, 21)
        ib = np.linspace(0, 1, 21)
        IA, IB = np.meshgrid(ia, ib)
        grid = np.column_stack([IA.ravel(), IB.ravel()])
        rf = [
            lambda d: float(d[0]) + 0.5 * float(d[1]),
            lambda d: -float(d[0]) + 0.5 * float(d[1]),
            lambda d: float(d[0]) - float(d[1]),
        ]
        agent_set = frozenset({1, 2, 3})
        return grid, rf, agent_set

    def test_UA_subset_PO_multilateral(self):
        grid, rf, agent_set = self._setup()
        partitions = enumerate_An(2)
        Lambdas = [support_pattern_to_matrix(list(p), agent_set) for p in partitions]
        U_A = union_K_star(Lambdas, grid, rf, tol=1e-5)
        po, _ = compute_pareto_set(grid, rf, tol=1e-5)
        assert set_subset(U_A, po, tol=1e-4), (
            f"U_A contains points outside PO: |U_A|={len(U_A)}, |PO|={len(po)}."
        )

    def test_iFPO_subset_PO_multilateral(self):
        grid, rf, agent_set = self._setup()
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-5)
        po, _ = compute_pareto_set(grid, rf, tol=1e-5)
        assert set_subset(ifpo, po, tol=1e-4), (
            "iFPO contains points outside PO in multilateral case."
        )

    def test_iFPO_equals_UA_multilateral(self):
        """iFPO = U_A is the main theorem claim under Assumption (†)."""
        grid, rf, agent_set = self._setup()
        partitions = enumerate_An(2)
        Lambdas = [support_pattern_to_matrix(list(p), agent_set) for p in partitions]
        U_A = union_K_star(Lambdas, grid, rf, tol=1e-5)
        ifpo = compute_iFPO(grid, rf, agent_set, tol=1e-5)
        assert set_equal(U_A, ifpo, tol=1e-4), (
            f"iFPO != U_A: |iFPO|={len(ifpo)}, |U_A|={len(U_A)}."
        )
