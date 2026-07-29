"""
Model primitives for the one-period centralized risk-sharing model.

Defines finite-state probability spaces, loss random variables, post-transfer
positions, expected-value premium principles, and Expected Shortfall / convex
risk measures.  All quantities are represented as numpy arrays indexed by state.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Finite-state probability space
# ---------------------------------------------------------------------------

@dataclass
class FiniteStateSpace:
    """
    A finite probability space Omega = {omega_1, ..., omega_K}.

    Parameters
    ----------
    probabilities : np.ndarray
        State probabilities, shape (K,), must be non-negative and sum to 1.
    state_labels : list[str], optional
        Human-readable labels for each state.
    """
    probabilities: np.ndarray
    state_labels: Optional[list] = field(default=None)

    def __post_init__(self) -> None:
        self.probabilities = np.asarray(self.probabilities, dtype=float)
        assert self.probabilities.ndim == 1, "probabilities must be 1-D."
        assert np.all(self.probabilities >= 0), "All probabilities must be non-negative."
        assert abs(self.probabilities.sum() - 1.0) < 1e-10, (
            f"Probabilities must sum to 1, got {self.probabilities.sum()}."
        )
        if self.state_labels is None:
            self.state_labels = [f"omega_{i+1}" for i in range(len(self.probabilities))]

    @property
    def K(self) -> int:
        """Number of states."""
        return len(self.probabilities)


# ---------------------------------------------------------------------------
# Expected Shortfall (CVaR) on a finite probability space
# ---------------------------------------------------------------------------

def expected_shortfall(values: np.ndarray, probs: np.ndarray, alpha: float) -> float:
    """
    Compute Expected Shortfall (CVaR) at confidence level alpha for a finite
    discrete random variable.

    Convention: ES_alpha focuses on the worst (1-alpha) fraction of outcomes
    (standard actuarial / risk-management convention).  Higher values of Z
    represent worse outcomes (loss convention).

    ES_alpha(Z) = (1/(1-alpha)) * integral_alpha^1 VaR_u(Z) du

    For a finite distribution this equals the probability-weighted average of
    values in the upper (1-alpha) tail, with the VaR atom split proportionally
    when P(Z <= VaR) > alpha.

    Parameters
    ----------
    values : np.ndarray
        Realizations of Z, shape (K,).
    probs : np.ndarray
        State probabilities, shape (K,), must sum to 1.
    alpha : float
        Confidence level in [0, 1).

    Returns
    -------
    float
        ES_alpha(Z).
    """
    values = np.asarray(values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    assert 0.0 <= alpha < 1.0, f"alpha must be in [0, 1), got {alpha}."

    # Sort ascending
    idx = np.argsort(values)
    sv = values[idx]
    sp = probs[idx]

    cum = np.cumsum(sp)           # F(z_i) = P(Z <= z_i)
    cum_prev = np.concatenate([[0.0], cum[:-1]])   # F(z_{i-1})

    tail_mass = 1.0 - alpha
    # Weight in tail for each atom: overlap of [cum_prev_i, cum_i] with (alpha, 1]
    w = np.maximum(0.0, np.minimum(cum, 1.0) - np.maximum(cum_prev, alpha))
    es = float(np.dot(sv, w) / tail_mass)
    return es


def batch_expected_shortfall(
    payoff_matrix: np.ndarray,
    probs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Vectorised Expected Shortfall for all rows of *payoff_matrix* simultaneously.

    This is the batch equivalent of :func:`expected_shortfall` and avoids a
    Python loop over grid points.  For a grid of G decisions on a K-state space
    the complexity is O(G·K·log K) in numpy, versus O(G·K) Python function calls.

    Parameters
    ----------
    payoff_matrix : np.ndarray, shape (G, K)
        Each row is one grid point's payoff vector across K states.
    probs : np.ndarray, shape (K,)
        State probabilities summing to 1.
    alpha : float
        ES confidence level in [0, 1).

    Returns
    -------
    np.ndarray, shape (G,)
        ES_alpha for each row.
    """
    payoff_matrix = np.asarray(payoff_matrix, dtype=float)
    probs = np.asarray(probs, dtype=float)
    assert 0.0 <= alpha < 1.0, f"alpha must be in [0, 1), got {alpha}."
    G, K = payoff_matrix.shape
    tail_mass = 1.0 - alpha

    idx_sort = np.argsort(payoff_matrix, axis=1)           # (G, K)
    sv = np.take_along_axis(payoff_matrix, idx_sort, axis=1)   # sorted values
    sp = probs[idx_sort]                                    # sorted probs

    cum = np.cumsum(sp, axis=1)                            # (G, K)
    cum_prev = np.empty_like(cum)
    cum_prev[:, 0] = 0.0
    cum_prev[:, 1:] = cum[:, :-1]

    w = np.maximum(0.0, np.minimum(cum, 1.0) - np.maximum(cum_prev, alpha))
    return (sv * w).sum(axis=1) / tail_mass                # (G,)


def variance_risk(values: np.ndarray, probs: np.ndarray, lam: float = 1.0) -> float:
    """
    Mean-variance risk: rho(Z) = E[Z] + lam * Var(Z).  Convex in Z.

    Parameters
    ----------
    values : np.ndarray
        Realizations, shape (K,).
    probs : np.ndarray
        State probabilities, shape (K,).
    lam : float
        Variance loading, >= 0.
    """
    values = np.asarray(values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    mean = float(np.dot(probs, values))
    var = float(np.dot(probs, (values - mean) ** 2))
    return mean + lam * var


# ---------------------------------------------------------------------------
# Premium principles
# ---------------------------------------------------------------------------

def expected_value_premium(
    ceded_loss: np.ndarray,
    probs: np.ndarray,
    theta: float,
) -> float:
    """
    Expected-value (proportional) premium principle.

    Pi(I(X)) = (1 + theta) * E[I(X)]

    Parameters
    ----------
    ceded_loss : np.ndarray
        Ceded loss in each state, shape (K,).
    probs : np.ndarray
        State probabilities, shape (K,).
    theta : float
        Loading factor, >= 0.

    Returns
    -------
    float
        Scalar premium.
    """
    assert theta >= 0, f"Loading theta must be >= 0, got {theta}."
    return float((1.0 + theta) * np.dot(probs, np.asarray(ceded_loss, dtype=float)))


# ---------------------------------------------------------------------------
# Post-transfer positions
# ---------------------------------------------------------------------------

def policyholder_position(
    loss: np.ndarray,
    ceded: np.ndarray,
    premium: float,
) -> np.ndarray:
    """
    Compute the post-transfer net position for a policyholder.

    Y_i = X_i - I_i(X_i) + Pi_i

    Parameters
    ----------
    loss : np.ndarray
        Original loss X_i, shape (K,).
    ceded : np.ndarray
        Ceded loss I_i(X_i), shape (K,).
    premium : float
        Premium Pi_i paid by policyholder.

    Returns
    -------
    np.ndarray
        Post-transfer position Y_i, shape (K,).
    """
    return np.asarray(loss, dtype=float) - np.asarray(ceded, dtype=float) + premium


def insurer_position(
    ceded_list: list[np.ndarray],
    premium_list: list[float],
) -> np.ndarray:
    """
    Compute the post-transfer position for the insurer (agent n+1).

    Y_{n+1} = sum_i I_i(X_i) - sum_i Pi_i

    Parameters
    ----------
    ceded_list : list of np.ndarray
        Ceded losses [I_1(X_1), ..., I_n(X_n)], each shape (K,).
    premium_list : list of float
        Premiums [Pi_1, ..., Pi_n].

    Returns
    -------
    np.ndarray
        Insurer post-transfer position, shape (K,).
    """
    total_ceded = sum(np.asarray(c, dtype=float) for c in ceded_list)
    total_premium = sum(premium_list)
    return total_ceded - total_premium


# ---------------------------------------------------------------------------
# Generic risk measure wrapper
# ---------------------------------------------------------------------------

class RiskMeasure:
    """
    Wrapper for a risk measure rho: R^K -> R on a finite state space.

    Parameters
    ----------
    name : str
        Identifier (e.g. 'ES', 'MV').
    func : Callable
        rho(values, probs, **kwargs) -> float.
    kwargs : dict
        Additional keyword arguments forwarded to func (e.g. alpha, lam).
    """
    def __init__(self, name: str, func: Callable, **kwargs):
        self.name = name
        self._func = func
        self._kwargs = kwargs

    def __call__(self, values: np.ndarray, probs: np.ndarray) -> float:
        """Evaluate rho(values)."""
        return self._func(values, probs, **self._kwargs)

    @classmethod
    def es(cls, alpha: float) -> "RiskMeasure":
        """Create an Expected Shortfall risk measure at level alpha."""
        return cls(f"ES_{alpha}", expected_shortfall, alpha=alpha)

    @classmethod
    def mv(cls, lam: float = 1.0) -> "RiskMeasure":
        """Create a mean-variance risk measure with loading lam."""
        return cls(f"MV_{lam}", variance_risk, lam=lam)
