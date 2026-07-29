"""
Inclusive and Fair Pareto Optimality (iFPO) module.

iFPO is defined via ordered set partitions of the agent set.  For each
ordered partition (N_1, ..., N_m):
  - Stage 1: minimize the convex-group risk for N_1 over the feasible set.
  - Stage l > 1: define the accumulated group H_{l-1} = union_{k<l} N_k with
    equal-weight combination lambda^{H_{l-1}}, and within the previous feasible
    set retain only decisions that are Pareto optimal between H_{l-1} and N_l
    (using their respective group-risk values).

The iFPO set is the union of the terminal feasible sets over all ordered partitions.

Reference: paper Definition 4.4 specialized to the insurance risk-sharing setting.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from src.combinatorics import ordered_set_partitions, OrderedPartition
from src.optimizer import compute_argmin_on_grid, compute_argmin_indexed
from src.pareto import pareto_filter, compute_risk_vectors, pareto_filter_indexed


# ---------------------------------------------------------------------------
# Group risk
# ---------------------------------------------------------------------------

def group_risk(
    decision: np.ndarray,
    group: frozenset,
    agent_risk_fns: List[Callable[[np.ndarray], float]],
    equal_weights: bool = True,
) -> float:
    """
    Compute the convex-group risk for a group of agents.

    Group risk = (1/|group|) * sum_{i in group} rho_i(Y_i(decision))
    (equal weights within the group, as a representative convex combination).

    Parameters
    ----------
    decision : np.ndarray
        Feasible ceding decision.
    group : frozenset of int
        Agent indices (1-based).
    agent_risk_fns : list of callable
        risk_fns[i-1](decision) -> float for agent i.
    equal_weights : bool
        If True, use equal weights 1/|group| (standard iFPO construction).

    Returns
    -------
    float
    """
    # Agents are 1-based; convert to 0-based for list indexing
    indices = [a - 1 for a in group]
    w = 1.0 / len(group)
    return float(sum(w * agent_risk_fns[idx](decision) for idx in indices))


# ---------------------------------------------------------------------------
# iFPO computation
# ---------------------------------------------------------------------------

def compute_iFPO(
    feasible_grid: np.ndarray,
    agent_risk_fns: List[Callable[[np.ndarray], float]],
    agent_set: frozenset,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Compute the iFPO set for all agents in *agent_set*.

    For each ordered set partition (N_1, ..., N_m) of *agent_set*:
      1. First-stage: minimize group-risk of N_1 over feasible_grid.
      2. For l = 2, ..., m: Pareto-filter the current feasible set with
         respect to the two-objective problem (group H_{l-1}, group N_l),
         where H_{l-1} = union_{k<l} N_k with equal weights.
         This retains all decisions in the current set that cannot be
         strictly improved in both group risks simultaneously.
      3. Union over all ordered partitions.

    Parameters
    ----------
    feasible_grid : np.ndarray
        Feasible decisions, shape (G, D).
    agent_risk_fns : list of callable
        risk_fns[i-1](decision) -> float for agent i (1-based indexing).
    agent_set : frozenset of int
        All agent indices, e.g. {1, 2} or {1, 2, 3}.
    tol : float
        Tolerance.

    Returns
    -------
    np.ndarray
        iFPO set, deduplicated, shape (M, D).
    """
    partitions = ordered_set_partitions(agent_set)
    all_ifpo: List[np.ndarray] = []

    for partition in partitions:
        terminal_set = _process_partition(
            partition, feasible_grid, agent_risk_fns, tol
        )
        all_ifpo.extend(terminal_set)

    if not all_ifpo:
        return np.empty((0, feasible_grid.shape[1]))

    combined = np.vstack(all_ifpo)
    return _deduplicate(combined, tol)


def _process_partition(
    partition: OrderedPartition,
    feasible_grid: np.ndarray,
    agent_risk_fns: List[Callable],
    tol: float,
) -> List[np.ndarray]:
    """
    Apply one ordered partition to produce a terminal iFPO subset.

    Returns a list of qualifying decision points.
    """
    # Stage 1: minimize group risk of N_1 over feasible_grid
    N_1 = partition[0]

    # Build weight vector for stage-1 agents (1-based -> 0-based)
    n_agents = len(agent_risk_fns)
    weights_1 = np.zeros(n_agents)
    for a in N_1:
        weights_1[a - 1] = 1.0 / len(N_1)

    minimizers_1, _ = compute_argmin_on_grid(
        feasible_grid, weights_1, agent_risk_fns, tol
    )
    current_set = minimizers_1

    if len(partition) == 1:
        return list(current_set)

    # Accumulated group H grows as we process more stages
    H = frozenset(N_1)

    for stage_idx in range(1, len(partition)):
        N_l = partition[stage_idx]

        # Two-objective Pareto filter: group H vs group N_l
        # Objective 0: group-risk of H (equal weights)
        def h_risk(d: np.ndarray, _H=H) -> float:
            return group_risk(d, _H, agent_risk_fns)

        def nl_risk(d: np.ndarray, _Nl=N_l) -> float:
            return group_risk(d, _Nl, agent_risk_fns)

        two_obj_fns = [h_risk, nl_risk]
        risk_matrix = compute_risk_vectors(current_set, two_obj_fns)
        po_decisions, _ = pareto_filter(current_set, risk_matrix, tol)
        current_set = po_decisions

        H = H | N_l

    return list(current_set)


def _deduplicate(points: np.ndarray, tol: float) -> np.ndarray:
    """Remove near-duplicate rows."""
    if len(points) == 0:
        return points
    unique = [points[0]]
    for p in points[1:]:
        if not any(np.max(np.abs(p - u)) < tol for u in unique):
            unique.append(p)
    return np.vstack(unique)


# ---------------------------------------------------------------------------
# Fast iFPO computation (precomputed risk matrix, index-based)
# ---------------------------------------------------------------------------

def compute_iFPO_fast(
    risk_matrix: np.ndarray,
    agent_set: frozenset,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Compute the iFPO set using a precomputed risk matrix; returns grid indices.

    This is the vectorised equivalent of :func:`compute_iFPO`: it avoids all
    per-point Python calls by operating entirely on *risk_matrix* (G×N array)
    via numpy index arithmetic.

    For each ordered set partition (N_1, ..., N_m) of *agent_set*:
      - Stage 1: weighted argmin with equal-weight group N_1 objective.
      - Stage l > 1: two-objective Pareto filter between accumulated group
        H_{l-1} and new group N_l, using equal-weight group risks derived
        from *risk_matrix*.

    Parameters
    ----------
    risk_matrix : np.ndarray, shape (G, N)
        Pre-evaluated agent risk values; column i-1 corresponds to agent i.
    agent_set : frozenset of int
        All agent indices (1-based).
    tol : float
        Tolerance for argmin and Pareto filter comparisons.

    Returns
    -------
    np.ndarray, dtype=int
        Sorted integer indices of the iFPO set into the original grid.
    """
    partitions = ordered_set_partitions(agent_set)
    G, N = risk_matrix.shape
    all_idx: set = set()

    for partition in partitions:
        # --- Stage 1: argmin of group N_1 risk ---
        N_1 = partition[0]
        w1 = _group_weight_vector(N_1, N)
        current_idx = compute_argmin_indexed(risk_matrix, w1, np.arange(G), tol)

        if len(partition) == 1:
            all_idx.update(current_idx.tolist())
            continue

        H = frozenset(N_1)

        # --- Stages 2..m: two-objective Pareto filter ---
        for stage_idx in range(1, len(partition)):
            N_l = partition[stage_idx]
            w_H  = _group_weight_vector(H, N)
            w_Nl = _group_weight_vector(N_l, N)

            # Build 2-column group-risk sub-matrix for current candidates
            sub = risk_matrix[current_idx]   # (M, N)
            two_obj = np.column_stack([
                sub @ w_H,    # group H risk for each candidate
                sub @ w_Nl,   # group N_l risk for each candidate
            ])  # (M, 2)

            # Two-objective Pareto filter (efficient for small M)
            M = len(current_idx)
            if M > 1:
                # diff[i,j,k] = two_obj[i,k] - two_obj[j,k]; positive → j better
                diff = two_obj[:, np.newaxis, :] - two_obj[np.newaxis, :, :]   # (M,M,2)
                weakly  = np.all(diff >= -tol, axis=2)   # j weakly better than i
                strictly = np.any(diff > tol, axis=2)    # j strictly better in ≥1 dim
                dom = weakly & strictly                   # j dominates i
                np.fill_diagonal(dom, False)
                current_idx = current_idx[~dom.any(axis=1)]

            H = H | frozenset(N_l)

        all_idx.update(current_idx.tolist())

    return np.array(sorted(all_idx), dtype=int)


def _group_weight_vector(group: frozenset, N: int) -> np.ndarray:
    """
    Build an N-dimensional equal-weight vector for *group* (1-based agent indices).

    Parameters
    ----------
    group : frozenset of int
        Subset of agents (1-based).
    N : int
        Total number of agents.

    Returns
    -------
    np.ndarray, shape (N,)
    """
    w = np.zeros(N)
    for a in group:
        w[a - 1] = 1.0 / len(group)
    return w
