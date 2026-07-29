"""
Combinatorial structures for balanced sequential optimization.

Implements:
- Ordered set partitions of agent sets N_n = {1, ..., n+1}.
- Balanced sequential matrix equivalence classes A_n (support patterns).
- The recursion d(A_n) = sum_{k=1}^{n+1} C(n+1,k) * d(A_{n-k}), d(A_{-1})=d(A_0)=1.
- Validation of balancedness constraints.

This is a pure combinatorial module; no optimization or probability is involved.
"""

from __future__ import annotations

import itertools
from math import comb
from typing import FrozenSet, Iterator, List, Tuple

import numpy as np


# Type alias: an ordered set partition is a tuple of frozensets
OrderedPartition = Tuple[FrozenSet[int], ...]


# ---------------------------------------------------------------------------
# Ordered set partitions
# ---------------------------------------------------------------------------

def ordered_set_partitions(agents: frozenset) -> List[OrderedPartition]:
    """
    Generate all ordered set partitions of *agents*.

    An ordered set partition of S is a sequence (S_1, ..., S_m) of nonempty,
    pairwise disjoint subsets whose union equals S, where the order matters.

    Parameters
    ----------
    agents : frozenset of int
        Agent indices to partition.

    Returns
    -------
    list of OrderedPartition
        All ordered partitions in lexicographic order.
    """
    agents = frozenset(agents)
    if not agents:
        return [()]  # one empty partition (boundary case)

    result: List[OrderedPartition] = []
    _osp_recurse(agents, (), result)
    return result


def _osp_recurse(
    remaining: frozenset,
    current: tuple,
    result: List[OrderedPartition],
) -> None:
    """Recursive helper: iterate over all nonempty first-stage subsets."""
    if not remaining:
        result.append(current)
        return
    # Iterate over all nonempty subsets of remaining as the next stage
    for r in range(1, len(remaining) + 1):
        for subset in itertools.combinations(sorted(remaining), r):
            group = frozenset(subset)
            _osp_recurse(remaining - group, current + (group,), result)


def count_ordered_partitions(m: int) -> int:
    """
    Return |P(N)| where N has m elements (ordered Bell / Fubini number).

    Parameters
    ----------
    m : int
        Number of elements.
    """
    if m == 0:
        return 1
    total = 0
    for k in range(1, m + 1):
        total += comb(m, k) * count_ordered_partitions(m - k)
    return total


# ---------------------------------------------------------------------------
# Balanced sequential matrix class A_n (support patterns)
# ---------------------------------------------------------------------------

def d_A_recursion(n: int) -> int:
    """
    Compute d(A_n) via the paper's recursion.

        d(A_n) = sum_{k=1}^{n+1} C(n+1, k) * d(A_{n-k})

    with boundary conditions d(A_{-1}) = d(A_0) = 1.

    Parameters
    ----------
    n : int
        Index (n >= -1).

    Returns
    -------
    int
        d(A_n).
    """
    # Memoisation via a local dict
    memo: dict[int, int] = {-1: 1, 0: 1}

    def _d(k: int) -> int:
        if k in memo:
            return memo[k]
        total = sum(comb(k + 1, j) * _d(k - j) for j in range(1, k + 2))
        memo[k] = total
        return total

    return _d(n)


def enumerate_support_patterns(
    agents: frozenset,
) -> List[List[FrozenSet[int]]]:
    """
    Enumerate all balanced sequential matrix support patterns for *agents*.

    Each support pattern is a list of nonempty frozensets (stages) whose
    union equals *agents* and which are pairwise disjoint.  These are in
    one-to-one correspondence with ordered set partitions.

    Parameters
    ----------
    agents : frozenset of int
        Agent indices (= N_n = {1, ..., n+1}).

    Returns
    -------
    list of list of frozenset
        One entry per support class; each entry is [stage_1, stage_2, ...].
    """
    partitions = ordered_set_partitions(agents)
    # Convert each tuple-of-frozensets to a list
    return [list(p) for p in partitions]


def support_pattern_to_matrix(
    stages: List[FrozenSet[int]],
    agents: frozenset,
    fill: str = "equal",
) -> np.ndarray:
    """
    Convert a support pattern (ordered stages) to a concrete (n+1)x(n+1)
    balanced sequential matrix Lambda.

    Each nonzero column corresponds to one stage; the support rows receive
    equal weights summing to 1 (simplex vertex with equal coefficients).
    Zero columns are appended on the right.

    Parameters
    ----------
    stages : list of frozenset
        Ordered stage supports, e.g. [{1,2}, {3}].
    agents : frozenset of int
        Full agent set, length n+1.
    fill : str
        Weight-filling strategy: 'equal' assigns 1/|S_k| to each agent in S_k.

    Returns
    -------
    np.ndarray
        Lambda matrix, shape (n+1, n+1).
    """
    m = len(agents)
    Lambda = np.zeros((m, m), dtype=float)
    # Agents are labeled 1..m; convert to 0-based index
    agent_list = sorted(agents)
    agent_idx = {a: i for i, a in enumerate(agent_list)}

    for col, stage in enumerate(stages):
        for a in stage:
            Lambda[agent_idx[a], col] = 1.0 / len(stage)

    return Lambda


def validate_support_pattern(
    stages: List[FrozenSet[int]],
    agents: frozenset,
) -> bool:
    """
    Validate that *stages* defines a valid balanced sequential support pattern.

    Checks:
      1. Every group in *stages* is nonempty.
      2. Groups are pairwise disjoint.
      3. Union of groups equals *agents*.
      4. Each agent appears in exactly one group (balancedness).

    Parameters
    ----------
    stages : list of frozenset
        Stage supports.
    agents : frozenset of int
        Full agent set.

    Returns
    -------
    bool
        True if all constraints hold.
    """
    if not stages:
        return False
    # 1. All nonempty
    if any(len(s) == 0 for s in stages):
        return False
    # 2 & 4. Pairwise disjoint
    seen: set = set()
    for s in stages:
        if seen & s:  # intersection with already-seen agents
            return False
        seen |= s
    # 3. Union equals agents
    return seen == agents


# ---------------------------------------------------------------------------
# Enumerate A_n for n = 1, 2, 3 with explicit listings
# ---------------------------------------------------------------------------

def enumerate_An(n: int) -> List[OrderedPartition]:
    """
    Enumerate all balanced sequential matrix equivalence classes (= ordered
    set partitions) for agent set N_n = {1, ..., n+1}.

    Parameters
    ----------
    n : int
        Number of policyholders (n >= 1).

    Returns
    -------
    list of OrderedPartition
        All d(A_n) classes.
    """
    agents = frozenset(range(1, n + 2))
    return ordered_set_partitions(agents)


def partition_to_str(partition: OrderedPartition) -> str:
    """Human-readable string for an ordered partition."""
    parts = []
    for stage in partition:
        parts.append("{" + ",".join(str(a) for a in sorted(stage)) + "}")
    return "(" + ", ".join(parts) + ")"


# ---------------------------------------------------------------------------
# Weight-vector sweeping for class-level union of K*(Lambda)
# ---------------------------------------------------------------------------

def simplex_weights_grid(k: int, n_steps: int = 20) -> List[np.ndarray]:
    """
    Return a grid of strictly-interior weight vectors in the (k-1)-simplex.

    Each returned vector has k positive entries summing to 1 (balancedness).

    Parameters
    ----------
    k : int
        Group size (number of agents in this stage).
    n_steps : int
        Resolution parameter.  For k=1 returns [[1.0]].  For k=2 returns
        n_steps-1 interior points.  For k>=3 uses a Stars-and-Bars grid.

    Returns
    -------
    list of np.ndarray, each of shape (k,)
    """
    if k == 1:
        return [np.array([1.0])]
    if k == 2:
        # λ_1 ranges over (0, 1) exclusive
        lam_vals = np.linspace(1.0 / n_steps, 1.0 - 1.0 / n_steps, n_steps - 1)
        return [np.array([lv, 1.0 - lv]) for lv in lam_vals]
    # k >= 3: generate via Dirichlet-like grid (Stars and Bars on integers)
    result: List[np.ndarray] = []
    N = n_steps + k  # interior points
    for combo in itertools.combinations(range(1, N), k - 1):
        parts = [combo[0]] + [combo[i] - combo[i - 1] for i in range(1, len(combo))] + [N - combo[-1]]
        w = np.array(parts, dtype=float) / N
        if np.all(w > 0):
            result.append(w)
    return result if result else [np.ones(k, dtype=float) / k]


def enumerate_class_lambdas(
    stages: List[FrozenSet[int]],
    agents: frozenset,
    n_weight_steps: int = 20,
) -> List[np.ndarray]:
    """
    Generate all Lambda matrices for a given support pattern (ordered partition)
    by sweeping over the weight simplex for each group independently.

    The K* for the class is the **union** of K*(Lambda) over all returned matrices,
    capturing the full range of outcomes as intra-group weights vary.

    Parameters
    ----------
    stages : list of frozenset
        Ordered stage supports.
    agents : frozenset of int
        Full agent set, length n+1.
    n_weight_steps : int
        Resolution for each group's simplex sweep.

    Returns
    -------
    list of np.ndarray
        Lambda matrices, each of shape (n+1, n+1).
    """
    m = len(agents)
    agent_list = sorted(agents)
    agent_idx = {a: i for i, a in enumerate(agent_list)}

    # For each stage, get all simplex weight vectors for agents in that stage
    per_stage_weights: List[List[np.ndarray]] = []
    for stage in stages:
        k = len(stage)
        per_stage_weights.append(simplex_weights_grid(k, n_steps=n_weight_steps))

    # Cartesian product: one weight choice per stage
    lambdas: List[np.ndarray] = []
    for weight_combo in itertools.product(*per_stage_weights):
        Lambda = np.zeros((m, m), dtype=float)
        for col, (stage, w) in enumerate(zip(stages, weight_combo)):
            for agent, wi in zip(sorted(stage), w):
                Lambda[agent_idx[agent], col] = wi
        lambdas.append(Lambda)

    return lambdas
