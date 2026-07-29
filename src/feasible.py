"""
Feasible set module for insurance ceding decisions.

A ceding function I: R_+ -> R_+ must satisfy I(0) = 0 and 0 <= I(x) <= x.
On a finite state space where losses take finitely many values, a ceding
decision reduces to a finite-dimensional vector (I(x_1), ..., I(x_m)) with
0 <= I(x_j) <= x_j for each j.

For the bilateral case (n=1, one policyholder), the decision is a scalar i_a.
For the three-agent case (n=2), the decision is a pair (i_a, i_b).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1-D feasible grid (bilateral case)
# ---------------------------------------------------------------------------

def bilateral_feasible_grid(a: float, n_points: int = 1001) -> np.ndarray:
    """
    Create a uniform grid for the bilateral ceding decision i_a in [0, a].

    Parameters
    ----------
    a : float
        Maximum loss (= maximum ceding amount).
    n_points : int
        Number of grid points (including endpoints).

    Returns
    -------
    np.ndarray
        Grid of shape (n_points, 1), each row is a 1-D decision [i_a].
    """
    assert a > 0, f"a must be positive, got {a}."
    grid_1d = np.linspace(0.0, a, n_points)
    return grid_1d.reshape(-1, 1)


# ---------------------------------------------------------------------------
# 2-D feasible grid (three-agent case)
# ---------------------------------------------------------------------------

def three_agent_feasible_grid(
    a: float,
    b: float,
    n_a: int = 101,
    n_b: int = 101,
) -> np.ndarray:
    """
    Create a uniform 2-D grid for (i_a, i_b) in [0, a] x [0, b].

    Parameters
    ----------
    a, b : float
        Maximum ceding amounts for policyholders 1 and 2.
    n_a, n_b : int
        Grid resolution along each axis.

    Returns
    -------
    np.ndarray
        Grid of shape (n_a * n_b, 2), each row is [i_a, i_b].
    """
    assert a > 0 and b > 0, "a and b must be positive."
    ia = np.linspace(0.0, a, n_a)
    ib = np.linspace(0.0, b, n_b)
    IA, IB = np.meshgrid(ia, ib)
    return np.column_stack([IA.ravel(), IB.ravel()])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_decision(
    decision: np.ndarray,
    bounds: List[Tuple[float, float]],
    tol: float = 1e-8,
) -> bool:
    """
    Check that *decision* lies within *bounds* (element-wise).

    Parameters
    ----------
    decision : np.ndarray
        Decision vector, shape (D,).
    bounds : list of (lo, hi)
        Box constraints per dimension.
    tol : float
        Feasibility tolerance.

    Returns
    -------
    bool
    """
    for val, (lo, hi) in zip(decision, bounds):
        if val < lo - tol or val > hi + tol:
            return False
    return True
