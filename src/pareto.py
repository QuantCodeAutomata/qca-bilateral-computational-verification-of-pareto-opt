"""
Pareto optimality computation for the finite-decision risk-sharing model.

A decision d* is classically Pareto optimal (PO) if no other feasible decision
d' satisfies:
  rho_i(Y_i(d')) <= rho_i(Y_i(d*))  for all i,  with strict inequality for at least one i.

We represent PO sets as subsets of a discretized feasible grid and provide
exact PO filtering by pairwise dominance checks.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Risk vector computation
# ---------------------------------------------------------------------------

def compute_risk_vectors(
    grid: np.ndarray,
    risk_fns: List[Callable[[np.ndarray], float]],
) -> np.ndarray:
    """
    Compute the risk vector (rho_1, ..., rho_N) for every decision on *grid*.

    Parameters
    ----------
    grid : np.ndarray
        Feasible decisions, shape (G, D).
    risk_fns : list of callable
        risk_fns[i](decision) -> float.

    Returns
    -------
    np.ndarray
        Risk matrix, shape (G, N).
    """
    G = len(grid)
    N = len(risk_fns)
    risks = np.zeros((G, N))
    for i, f in enumerate(risk_fns):
        risks[:, i] = [f(grid[g]) for g in range(G)]
    return risks


# ---------------------------------------------------------------------------
# Pareto dominance filter
# ---------------------------------------------------------------------------

def pareto_filter(
    grid: np.ndarray,
    risk_matrix: np.ndarray,
    tol: float = 1e-8,
    chunk_size: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter grid points that are not Pareto dominated (vectorized).

    Point *j* dominates point *i* if:
      risk_matrix[j, k] <= risk_matrix[i, k]  for all k   (j weakly better),
      risk_matrix[j, k] <  risk_matrix[i, k]  for some k  (j strictly better).

    Uses chunked numpy broadcasting for O(G²) work with O(chunk * G) memory.

    Parameters
    ----------
    grid : np.ndarray
        Decision grid, shape (G, D).
    risk_matrix : np.ndarray
        Agent risk values, shape (G, N).
    tol : float
        Tolerance: differences below *tol* are treated as zero.
    chunk_size : int
        Number of candidate (i) points processed per vectorised chunk.

    Returns
    -------
    po_grid : np.ndarray, shape (M, D)
        Pareto-optimal decisions.
    po_risks : np.ndarray, shape (M, N)
        Corresponding risk vectors.
    """
    G = len(grid)
    dominated = np.zeros(G, dtype=bool)

    for start in range(0, G, chunk_size):
        end = min(start + chunk_size, G)
        # diff[i_local, j, k] = risk_matrix[i, k] - risk_matrix[j, k]
        # Positive means j is better for i in dimension k.
        diff = (
            risk_matrix[start:end, np.newaxis, :]   # (chunk, 1, N)
            - risk_matrix[np.newaxis, :, :]          # (1, G, N)
        )                                            # -> (chunk, G, N)

        weakly_better = np.all(diff >= -tol, axis=2)   # (chunk, G)
        strictly_better = np.any(diff > tol, axis=2)   # (chunk, G)
        dominates = weakly_better & strictly_better     # j dominates i: (chunk, G)

        # Exclude self-dominance
        local_idx = np.arange(start, end)
        dominates[np.arange(end - start), local_idx] = False

        dominated[start:end] = np.any(dominates, axis=1)

    po_mask = ~dominated
    return grid[po_mask], risk_matrix[po_mask]


def compute_pareto_set(
    grid: np.ndarray,
    risk_fns: List[Callable[[np.ndarray], float]],
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the classical Pareto-optimal set over *grid*.

    Parameters
    ----------
    grid : np.ndarray
        Feasible decision grid, shape (G, D).
    risk_fns : list of callable
        risk_fns[i](decision) -> float.
    tol : float
        Dominance tolerance.

    Returns
    -------
    po_grid : np.ndarray, shape (M, D)
    po_risks : np.ndarray, shape (M, N)
    """
    risk_matrix = compute_risk_vectors(grid, risk_fns)
    return pareto_filter(grid, risk_matrix, tol)


def compute_pareto_set_fast(
    grid: np.ndarray,
    risk_matrix: np.ndarray,
    tol: float = 1e-8,
    chunk_size: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast variant of :func:`compute_pareto_set` that takes a precomputed risk
    matrix instead of per-point callable functions.

    Use this when the risk matrix has already been built via a vectorised batch
    function (e.g. :func:`src.model.batch_expected_shortfall`), avoiding the
    per-point Python overhead of :func:`compute_risk_vectors`.

    Parameters
    ----------
    grid : np.ndarray, shape (G, D)
        Feasible decision grid.
    risk_matrix : np.ndarray, shape (G, N)
        Pre-evaluated agent risk values for every grid point.
    tol : float
        Dominance tolerance.
    chunk_size : int
        Chunk size forwarded to :func:`pareto_filter`.

    Returns
    -------
    po_grid : np.ndarray, shape (M, D)
    po_risks : np.ndarray, shape (M, N)
    """
    return pareto_filter(grid, risk_matrix, tol, chunk_size=chunk_size)


def pareto_filter_indexed(
    risk_matrix: np.ndarray,
    current_idx: np.ndarray,
    tol: float = 1e-8,
    chunk_size: int = 200,
) -> np.ndarray:
    """
    Pareto-dominance filter operating on *indices* into a precomputed risk matrix.

    Parameters
    ----------
    risk_matrix : np.ndarray, shape (G, N)
        Full risk matrix for the original grid.
    current_idx : np.ndarray, shape (M,)
        Integer indices into *risk_matrix* for the current candidate set.
    tol : float
        Dominance tolerance.
    chunk_size : int
        Number of candidate rows processed per chunk to limit peak memory.

    Returns
    -------
    np.ndarray
        Subset of *current_idx* whose points are Pareto non-dominated within
        the candidate set.
    """
    sub_risk = risk_matrix[current_idx]   # (M, N)
    M = len(current_idx)
    dominated = np.zeros(M, dtype=bool)

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        # diff[i_local, j, k] = sub_risk[i,k] - sub_risk[j,k]
        # Positive value means j is lower-risk (better) than i in dimension k.
        diff = (
            sub_risk[start:end, np.newaxis, :]   # (chunk, 1, N)
            - sub_risk[np.newaxis, :, :]          # (1, M, N)
        )                                         # (chunk, M, N)
        weakly_better = np.all(diff >= -tol, axis=2)    # (chunk, M)
        strictly_better = np.any(diff > tol, axis=2)    # (chunk, M)
        dom = weakly_better & strictly_better            # j dominates i
        local_idx = np.arange(start, end)
        dom[np.arange(end - start), local_idx] = False  # exclude self
        dominated[start:end] = dom.any(axis=1)

    return current_idx[~dominated]


# ---------------------------------------------------------------------------
# Set membership and comparison utilities
# ---------------------------------------------------------------------------

def is_member(point: np.ndarray, point_set: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Check whether *point* is in *point_set* up to *tol*.

    Parameters
    ----------
    point : np.ndarray, shape (D,)
    point_set : np.ndarray, shape (M, D)
    tol : float

    Returns
    -------
    bool
    """
    if len(point_set) == 0:
        return False
    return bool(np.any(np.max(np.abs(point_set - point), axis=1) < tol))


def set_subset(A: np.ndarray, B: np.ndarray, tol: float = 1e-6) -> bool:
    """Check A ⊆ B (each row of A is near some row of B)."""
    if len(A) == 0:
        return True
    return all(is_member(a, B, tol) for a in A)


def set_equal(A: np.ndarray, B: np.ndarray, tol: float = 1e-6) -> bool:
    """Check A = B as sets."""
    return set_subset(A, B, tol) and set_subset(B, A, tol)
