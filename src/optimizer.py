"""
Optimizer module: weighted objective argmin sets and recursive K*(Lambda).

For each balanced sequential matrix Lambda, the recursive argmin set is:
  K^{*(1)}  = argmin_{d in C}     sum_i Lambda[i,0] * rho_i(Y_i(d))
  K^{*(2)}  = argmin_{d in K^{*(1)}} sum_i Lambda[i,1] * rho_i(Y_i(d))
  ...
  K*(Lambda) = K^{*(final nonzero column)}

All argmin sets are preserved as lists of feasible decisions (points on a grid
or exact vertices).  For piecewise-linear objectives the argmin set is a convex
polytope; we represent it by its extreme points after grid-based evaluation.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Weighted objective
# ---------------------------------------------------------------------------

def weighted_objective(
    decision: np.ndarray,
    weights: np.ndarray,
    risk_fns: List[Callable[[np.ndarray], float]],
) -> float:
    """
    Evaluate sum_i weights[i] * rho_i( Y_i(decision) ).

    Parameters
    ----------
    decision : np.ndarray
        Feasible ceding decision (parameter vector), shape (D,).
    weights : np.ndarray
        Weight vector lambda, shape (N,).  May have zeros.
    risk_fns : list of callable
        risk_fns[i](decision) -> float, the risk of agent i given *decision*.

    Returns
    -------
    float
        Weighted sum of agent risks.
    """
    return float(sum(w * f(decision) for w, f in zip(weights, risk_fns) if w > 0))


# ---------------------------------------------------------------------------
# Grid-based argmin over a feasible grid
# ---------------------------------------------------------------------------

def grid_argmin(
    grid: np.ndarray,
    objective_vals: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Return all grid points achieving the minimum objective value within *tol*.

    Parameters
    ----------
    grid : np.ndarray
        Grid of feasible decisions, shape (G, D).
    objective_vals : np.ndarray
        Objective value at each grid point, shape (G,).
    tol : float
        Absolute tolerance for identifying near-minimizers.

    Returns
    -------
    np.ndarray
        Subset of grid, shape (M, D), where M is the number of minimizers.
    """
    min_val = np.min(objective_vals)
    mask = objective_vals <= min_val + tol
    return grid[mask]


def compute_argmin_on_grid(
    grid: np.ndarray,
    weights: np.ndarray,
    risk_fns: List[Callable],
    tol: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """
    Evaluate the weighted objective on *grid* and return all minimizers.

    Parameters
    ----------
    grid : np.ndarray
        Feasible decision grid, shape (G, D).
    weights : np.ndarray
        Column of Lambda (weight vector), non-negative, sums to 1 on support.
    risk_fns : list of callable
        risk_fns[i](decision) -> float.
    tol : float
        Tolerance for near-minimizers.

    Returns
    -------
    minimizers : np.ndarray, shape (M, D)
    min_val : float
    """
    obj_vals = np.array([weighted_objective(d, weights, risk_fns) for d in grid])
    minimizers = grid_argmin(grid, obj_vals, tol=tol)
    min_val = float(np.min(obj_vals))
    return minimizers, min_val


# ---------------------------------------------------------------------------
# Recursive K*(Lambda)
# ---------------------------------------------------------------------------

def compute_K_star(
    Lambda: np.ndarray,
    feasible_grid: np.ndarray,
    risk_fns: List[Callable],
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Compute the recursive balanced sequential argmin set K*(Lambda).

    For each nonzero column of Lambda (in left-to-right order):
      - Stage 1: minimize weighted objective over the full feasible grid.
      - Stage k > 1: minimize over the previous stage's argmin set.

    Parameters
    ----------
    Lambda : np.ndarray
        Balanced sequential matrix, shape (N, N).
    feasible_grid : np.ndarray
        Feasible decision grid, shape (G, D).
    risk_fns : list of callable
        risk_fns[i](decision) -> float, for i = 0, ..., N-1.
    tol : float
        Tolerance for identifying argmin sets.

    Returns
    -------
    np.ndarray
        Final argmin set K*(Lambda), shape (M, D).
    """
    n_agents, n_cols = Lambda.shape
    current_set = feasible_grid.copy()

    for col in range(n_cols):
        weights = Lambda[:, col]
        if np.all(weights == 0):
            break  # zero columns only on the right; done
        minimizers, _ = compute_argmin_on_grid(current_set, weights, risk_fns, tol)
        current_set = minimizers

    return current_set


# ---------------------------------------------------------------------------
# Union of K*(Lambda) over all balanced sequential classes
# ---------------------------------------------------------------------------

def union_K_star(
    all_Lambdas: List[np.ndarray],
    feasible_grid: np.ndarray,
    risk_fns: List[Callable],
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Compute the union of K*(Lambda) over all matrices in a class.

    Parameters
    ----------
    all_Lambdas : list of np.ndarray
        Balanced sequential matrices in the class.
    feasible_grid : np.ndarray
        Feasible decision grid, shape (G, D).
    risk_fns : list of callable
        Agent risk functions.
    tol : float
        Tolerance.

    Returns
    -------
    np.ndarray
        Union of all K*(Lambda), deduplicated within *tol*, shape (M, D).
    """
    all_points: List[np.ndarray] = []
    for Lambda in all_Lambdas:
        pts = compute_K_star(Lambda, feasible_grid, risk_fns, tol)
        all_points.extend(pts)

    if not all_points:
        return np.empty((0, feasible_grid.shape[1]))

    combined = np.vstack(all_points)
    return _deduplicate(combined, tol)


def _deduplicate(points: np.ndarray, tol: float) -> np.ndarray:
    """Remove near-duplicate rows from *points*."""
    if len(points) == 0:
        return points
    unique = [points[0]]
    for p in points[1:]:
        if not any(np.max(np.abs(p - u)) < tol for u in unique):
            unique.append(p)
    return np.vstack(unique)


# ---------------------------------------------------------------------------
# Fast index-based variants (use precomputed risk matrix; no per-point calls)
# ---------------------------------------------------------------------------

def compute_argmin_indexed(
    risk_matrix: np.ndarray,
    weights: np.ndarray,
    current_idx: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Return the subset of *current_idx* that minimises the weighted objective.

    Parameters
    ----------
    risk_matrix : np.ndarray, shape (G, N)
        Precomputed agent risk values for the full grid.
    weights : np.ndarray, shape (N,)
        Column of a balanced sequential matrix.
    current_idx : np.ndarray, shape (M,)
        Integer indices into *risk_matrix* for the current candidate set.
    tol : float
        Absolute tolerance for identifying near-minimisers.

    Returns
    -------
    np.ndarray
        Subset of *current_idx* whose points achieve the minimum.
    """
    obj_vals = risk_matrix[current_idx] @ weights   # (M,) — pure numpy
    min_val = obj_vals.min()
    return current_idx[obj_vals <= min_val + tol]


def compute_K_star_fast(
    Lambda: np.ndarray,
    risk_matrix: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Compute K*(Lambda) using precomputed *risk_matrix*; returns grid indices.

    Equivalent to :func:`compute_K_star` but avoids per-point Python calls by
    using index-based numpy operations throughout.

    Parameters
    ----------
    Lambda : np.ndarray, shape (N, N)
        Balanced sequential matrix.
    risk_matrix : np.ndarray, shape (G, N)
        Precomputed risk matrix for the full feasible grid.
    tol : float
        Tolerance for identifying argmin sets.

    Returns
    -------
    np.ndarray
        Integer indices of the final K*(Lambda) set into the original grid.
    """
    G = len(risk_matrix)
    current_idx = np.arange(G)

    for col in range(Lambda.shape[1]):
        weights = Lambda[:, col]
        if np.all(weights == 0):
            break   # zero columns only on the right — done
        current_idx = compute_argmin_indexed(risk_matrix, weights, current_idx, tol)
        if len(current_idx) == 0:
            break

    return current_idx


def union_K_star_fast(
    all_Lambdas: List[np.ndarray],
    risk_matrix: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Union of K*(Lambda) for all balanced sequential matrices; returns indices.

    Parameters
    ----------
    all_Lambdas : list of np.ndarray
        Balanced sequential matrices.
    risk_matrix : np.ndarray, shape (G, N)
        Precomputed risk matrix.
    tol : float

    Returns
    -------
    np.ndarray
        Sorted integer indices of the union into the original grid.
    """
    all_idx: set = set()
    for Lambda in all_Lambdas:
        idx = compute_K_star_fast(Lambda, risk_matrix, tol)
        all_idx.update(idx.tolist())
    return np.array(sorted(all_idx), dtype=int)


# ---------------------------------------------------------------------------
# Continuous minimization helpers (for analytic / exact computation)
# ---------------------------------------------------------------------------

def minimize_weighted_objective(
    weights: np.ndarray,
    risk_fn_continuous: Callable[[np.ndarray], float],
    bounds: List[Tuple[float, float]],
    n_starts: int = 20,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """
    Minimize a weighted continuous objective using multiple restarts.

    Parameters
    ----------
    weights : np.ndarray
        Weight vector (for documentation; embedded in risk_fn_continuous).
    risk_fn_continuous : callable
        f(x) -> float, the full weighted objective as a function of x.
    bounds : list of (lo, hi)
        Box constraints for x.
    n_starts : int
        Number of random starting points.
    seed : int
        RNG seed.

    Returns
    -------
    x_opt : np.ndarray
    f_opt : float
    """
    rng = np.random.default_rng(seed)
    D = len(bounds)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_x, best_f = None, np.inf

    for _ in range(n_starts):
        x0 = lo + rng.random(D) * (hi - lo)
        res = minimize(risk_fn_continuous, x0, method="L-BFGS-B", bounds=bounds)
        if res.fun < best_f:
            best_f = res.fun
            best_x = res.x

    return best_x, best_f
