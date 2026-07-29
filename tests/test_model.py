"""
Tests for src/model.py: Expected Shortfall, premiums, post-transfer positions.
"""

from __future__ import annotations

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import (
    FiniteStateSpace,
    expected_shortfall,
    variance_risk,
    expected_value_premium,
    policyholder_position,
    insurer_position,
    RiskMeasure,
    batch_expected_shortfall,
)


# ---------------------------------------------------------------------------
# FiniteStateSpace
# ---------------------------------------------------------------------------

class TestFiniteStateSpace:
    def test_valid_construction(self):
        probs = np.array([0.3, 0.5, 0.2])
        space = FiniteStateSpace(probs)
        assert space.K == 3
        np.testing.assert_allclose(space.probabilities.sum(), 1.0)

    def test_default_labels(self):
        space = FiniteStateSpace(np.array([0.5, 0.5]))
        assert space.state_labels == ["omega_1", "omega_2"]

    def test_invalid_negative_prob(self):
        with pytest.raises(AssertionError):
            FiniteStateSpace(np.array([-0.1, 1.1]))

    def test_invalid_sum(self):
        with pytest.raises(AssertionError):
            FiniteStateSpace(np.array([0.3, 0.3]))

    def test_single_state(self):
        space = FiniteStateSpace(np.array([1.0]))
        assert space.K == 1


# ---------------------------------------------------------------------------
# Expected Shortfall
# ---------------------------------------------------------------------------

class TestExpectedShortfall:
    def test_es_alpha_zero_is_mean(self):
        """ES_0 = E[Z]."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        values = np.array([1.0, 2.0, 3.0, 4.0])
        es = expected_shortfall(values, probs, alpha=0.0)
        assert abs(es - 2.5) < 1e-10

    def test_es_with_uniform_distribution(self):
        """ES at alpha=0.5 on uniform {1,2,3,4} = average of top 50% = 3.5."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        values = np.array([1.0, 2.0, 3.0, 4.0])
        es = expected_shortfall(values, probs, alpha=0.5)
        assert abs(es - 3.5) < 1e-10

    def test_es_deterministic(self):
        """If Z is constant c, then ES_alpha(Z) = c."""
        probs = np.array([0.4, 0.6])
        values = np.array([5.0, 5.0])
        for alpha in [0.0, 0.5, 0.9]:
            es = expected_shortfall(values, probs, alpha=alpha)
            assert abs(es - 5.0) < 1e-10

    def test_es_monotone_in_alpha(self):
        """ES_alpha should be non-decreasing in alpha (higher alpha = worse tail)."""
        probs = np.array([0.2, 0.3, 0.3, 0.2])
        values = np.array([1.0, 2.0, 4.0, 8.0])
        alphas = [0.0, 0.2, 0.5, 0.7, 0.9]
        es_vals = [expected_shortfall(values, probs, a) for a in alphas]
        for i in range(len(es_vals) - 1):
            assert es_vals[i] <= es_vals[i + 1] + 1e-10

    def test_es_two_state_known_value(self):
        """Two states: Z=0 (p=0.8) and Z=10 (p=0.2). ES_0.8 = 10."""
        probs = np.array([0.8, 0.2])
        values = np.array([0.0, 10.0])
        es = expected_shortfall(values, probs, alpha=0.8)
        assert abs(es - 10.0) < 1e-10

    def test_es_subadditivity_combined(self):
        """ES is subadditive: ES(X+Y) <= ES(X) + ES(Y)."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        X = np.array([1.0, 2.0, 3.0, 4.0])
        Y = np.array([4.0, 3.0, 2.0, 1.0])
        alpha = 0.75
        es_sum = expected_shortfall(X + Y, probs, alpha)
        es_x = expected_shortfall(X, probs, alpha)
        es_y = expected_shortfall(Y, probs, alpha)
        assert es_sum <= es_x + es_y + 1e-10

    def test_es_invalid_alpha(self):
        with pytest.raises(AssertionError):
            expected_shortfall(np.array([1.0, 2.0]), np.array([0.5, 0.5]), alpha=1.5)

    def test_es_handles_atom_at_var(self):
        """
        Z = 5 with prob 0.6 and Z = 10 with prob 0.4.
        VaR_{0.5} = 5 (cumulative 0.6 >= 0.5, reached at z=5).
        ES_{0.5}: tail mass 0.5.
        Overlap of [0, 0.6] with (0.5, 1] = 0.1 at z=5.
        Overlap of [0.6, 1.0] with (0.5, 1] = 0.4 at z=10.
        ES = (5*0.1 + 10*0.4) / 0.5 = 4.5/0.5 = 9.0.
        """
        probs = np.array([0.6, 0.4])
        values = np.array([5.0, 10.0])
        es = expected_shortfall(values, probs, alpha=0.5)
        assert abs(es - 9.0) < 1e-10


# ---------------------------------------------------------------------------
# Variance risk
# ---------------------------------------------------------------------------

class TestVarianceRisk:
    def test_zero_lam_is_mean(self):
        probs = np.array([0.5, 0.5])
        values = np.array([1.0, 3.0])
        vr = variance_risk(values, probs, lam=0.0)
        assert abs(vr - 2.0) < 1e-10

    def test_lam_positive_adds_variance(self):
        probs = np.array([0.5, 0.5])
        values = np.array([0.0, 4.0])
        vr = variance_risk(values, probs, lam=1.0)
        # mean = 2, var = 4
        assert abs(vr - (2.0 + 4.0)) < 1e-10


# ---------------------------------------------------------------------------
# Premium principle
# ---------------------------------------------------------------------------

class TestExpectedValuePremium:
    def test_loading_zero(self):
        """With theta=0, premium = E[I(X)]."""
        ceded = np.array([0.0, 1.0, 0.5])
        probs = np.array([1/3, 1/3, 1/3])
        pi = expected_value_premium(ceded, probs, theta=0.0)
        assert abs(pi - 0.5) < 1e-10

    def test_loading_positive(self):
        ceded = np.array([0.0, 2.0])
        probs = np.array([0.5, 0.5])
        pi = expected_value_premium(ceded, probs, theta=0.5)
        assert abs(pi - 1.5) < 1e-10  # (1+0.5)*E[I] = 1.5 * 1.0

    def test_zero_ceded(self):
        ceded = np.array([0.0, 0.0, 0.0])
        probs = np.array([1/3, 1/3, 1/3])
        pi = expected_value_premium(ceded, probs, theta=0.5)
        assert pi == 0.0

    def test_negative_loading_raises(self):
        with pytest.raises(AssertionError):
            expected_value_premium(np.array([1.0]), np.array([1.0]), theta=-0.1)


# ---------------------------------------------------------------------------
# Post-transfer positions
# ---------------------------------------------------------------------------

class TestPositions:
    def test_policyholder_position(self):
        loss = np.array([0.0, 1.0, 2.0])
        ceded = np.array([0.0, 0.5, 1.0])
        premium = 0.3
        Y = policyholder_position(loss, ceded, premium)
        expected = np.array([0.3, 0.8, 1.3])
        np.testing.assert_allclose(Y, expected, atol=1e-10)

    def test_insurer_position_single(self):
        ceded = [np.array([0.0, 1.0, 0.5])]
        premium = [0.4]
        Y = insurer_position(ceded, premium)
        expected = np.array([-0.4, 0.6, 0.1])
        np.testing.assert_allclose(Y, expected, atol=1e-10)

    def test_insurer_position_two_policyholders(self):
        c1 = np.array([0.0, 1.0])
        c2 = np.array([0.5, 0.5])
        pi1, pi2 = 0.3, 0.2
        Y = insurer_position([c1, c2], [pi1, pi2])
        expected = c1 + c2 - pi1 - pi2
        np.testing.assert_allclose(Y, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# RiskMeasure wrapper
# ---------------------------------------------------------------------------

class TestRiskMeasure:
    def test_es_wrapper(self):
        rho = RiskMeasure.es(alpha=0.5)
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        values = np.array([1.0, 2.0, 3.0, 4.0])
        es_direct = expected_shortfall(values, probs, 0.5)
        assert abs(rho(values, probs) - es_direct) < 1e-10

    def test_mv_wrapper(self):
        rho = RiskMeasure.mv(lam=1.0)
        probs = np.array([0.5, 0.5])
        values = np.array([0.0, 4.0])
        mv_direct = variance_risk(values, probs, lam=1.0)
        assert abs(rho(values, probs) - mv_direct) < 1e-10


# ---------------------------------------------------------------------------
# batch_expected_shortfall (fast-path vectorised variant)
# ---------------------------------------------------------------------------

class TestBatchExpectedShortfall:
    """Tests for the vectorised batch_expected_shortfall function."""

    def _single_es(self, values, probs, alpha):
        return expected_shortfall(np.asarray(values, float),
                                  np.asarray(probs, float), alpha)

    def test_matches_scalar_es_single_row(self):
        """batch result on one row must equal scalar expected_shortfall."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        vals  = np.array([[1.0, 2.0, 3.0, 4.0]])
        batch = batch_expected_shortfall(vals, probs, alpha=0.75)
        scalar = self._single_es([1.0, 2.0, 3.0, 4.0], probs, 0.75)
        assert abs(batch[0] - scalar) < 1e-10

    def test_matches_scalar_es_multiple_rows(self):
        """Every batch row must match its scalar equivalent."""
        probs = np.array([0.5, 0.5])
        vals  = np.array([[0.0, 4.0],
                          [2.0, 2.0],
                          [-1.0, 1.0]])
        batch = batch_expected_shortfall(vals, probs, alpha=0.5)
        for i in range(len(vals)):
            expected = self._single_es(vals[i], probs, 0.5)
            assert abs(batch[i] - expected) < 1e-10, (
                f"Row {i}: batch={batch[i]:.6f}, scalar={expected:.6f}"
            )

    def test_output_shape(self):
        """Output shape must be (G,) for input (G, K)."""
        G, K = 17, 5
        rng  = np.random.default_rng(0)
        raw_probs = rng.random(K)
        probs = raw_probs / raw_probs.sum()
        vals  = rng.standard_normal((G, K))
        out   = batch_expected_shortfall(vals, probs, alpha=0.6)
        assert out.shape == (G,), f"Expected shape ({G},), got {out.shape}."

    def test_deterministic_row_all_same(self):
        """Deterministic payoff (all states equal) → ES = that constant."""
        probs = np.array([0.2, 0.3, 0.5])
        val   = 7.3
        vals  = np.full((1, 3), val)
        out   = batch_expected_shortfall(vals, probs, alpha=0.9)
        assert abs(out[0] - val) < 1e-10

    def test_alpha_zero_is_mean(self):
        """ES_0 = E[Z] for every row."""
        probs = np.array([0.4, 0.6])
        vals  = np.array([[1.0, 3.0], [2.0, 4.0]])
        out   = batch_expected_shortfall(vals, probs, alpha=0.0)
        means = vals @ probs
        np.testing.assert_allclose(out, means, atol=1e-12)

    def test_invalid_alpha_raises(self):
        """alpha < 0 or alpha >= 1 must raise an error."""
        probs = np.array([0.5, 0.5])
        vals  = np.array([[1.0, 2.0]])
        with pytest.raises((AssertionError, ValueError)):
            batch_expected_shortfall(vals, probs, alpha=-0.1)
        with pytest.raises((AssertionError, ValueError)):
            batch_expected_shortfall(vals, probs, alpha=1.0)

    def test_monotone_rows_higher_alpha(self):
        """ES is non-decreasing in alpha for every row."""
        rng   = np.random.default_rng(42)
        probs = np.array([0.2, 0.3, 0.5])
        vals  = rng.standard_normal((5, 3))
        es_lo = batch_expected_shortfall(vals, probs, alpha=0.5)
        es_hi = batch_expected_shortfall(vals, probs, alpha=0.8)
        assert np.all(es_hi >= es_lo - 1e-10), (
            "ES must be non-decreasing in alpha row-wise."
        )

    def test_known_two_state_value(self):
        """Verified by hand: p=[0.6,0.4], vals=[1,5], alpha=0.6 → ES=5."""
        probs = np.array([0.6, 0.4])
        vals  = np.array([[1.0, 5.0]])
        out   = batch_expected_shortfall(vals, probs, alpha=0.6)
        assert abs(out[0] - 5.0) < 1e-10
