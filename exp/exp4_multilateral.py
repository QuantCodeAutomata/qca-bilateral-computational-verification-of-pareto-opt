"""
Experiment 4: Multilateral Set-Relation Verification.

For n=2 (three agents), verifies:
  1. union_{Lambda in A_2} K*(Lambda)  ⊆  PO
  2. iFPO = union_{Lambda in A_2} K*(Lambda)
  3. union_{Lambda in A_2'} K*(Lambda)  ⊆  PO  (inclusive but potentially unfair)
  4. Relationship between broad class tilde_A_2 and PO under Assumption (†).

Uses the same four-state three-agent ES model as Experiment 3 but focuses on
verifying set inclusions rather than reproducing a single published example.

Classes:
  A_2   (balanced): each agent in exactly one nonzero column.
  A_2'  (inclusive): each agent in at least one nonzero column, no column empty.
  A_2~  (broad): any column assignment with at least one agent per column.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
from typing import List, FrozenSet, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.model import expected_shortfall, RiskMeasure
from src.feasible import three_agent_feasible_grid
from src.combinatorics import (
    enumerate_An,
    support_pattern_to_matrix,
    partition_to_str,
    validate_support_pattern,
)
from src.optimizer import (
    compute_K_star, union_K_star, compute_argmin_on_grid,
    compute_K_star_fast, union_K_star_fast,
)
from src.pareto import (
    compute_pareto_set, set_subset, set_equal, compute_risk_vectors,
    compute_pareto_set_fast,
)
from src.ifpo import compute_iFPO, compute_iFPO_fast
from exp.exp3_es_example import (
    build_four_state_model,
    build_risk_matrix,
    PROBS, A_LOSS, B_LOSS,
    ALPHA_1, ALPHA_2, ALPHA,
    THETA_1, THETA_2,
)


# ---------------------------------------------------------------------------
# Matrix classes A_n' and tilde_A_n
# ---------------------------------------------------------------------------

def enumerate_An_prime(agents: frozenset) -> List[List[FrozenSet[int]]]:
    """
    Enumerate the inclusive but potentially unfair class A_n'.

    A_n' matrices: each nonzero column is in the simplex, zero columns only
    rightmost, and EACH AGENT appears in AT LEAST ONE nonzero column (inclusive),
    but agents may appear in multiple columns (not necessarily balanced).

    Since continuous weight assignments are infinite, we enumerate support
    patterns only. A support pattern for A_n' assigns each column a nonempty
    subset of agents, each column before the last nonzero column can be any
    nonempty subset, and every agent appears at least once across all columns.
    We limit to at most n+1 columns (= |agents| columns).

    Parameters
    ----------
    agents : frozenset of int
        Agent indices.

    Returns
    -------
    list of support patterns (list of frozensets, one per nonzero column).
    """
    m = len(agents)
    agent_list = sorted(agents)
    patterns: List[List[FrozenSet[int]]] = []

    def _nonempty_subsets(s: frozenset) -> list:
        sl = sorted(s)
        result = []
        for r in range(1, len(sl) + 1):
            for combo in itertools.combinations(sl, r):
                result.append(frozenset(combo))
        return result

    nonempty = _nonempty_subsets(agents)

    # Enumerate all sequences of 1..m nonempty subsets such that union = agents
    for n_cols in range(1, m + 1):
        for col_pattern in itertools.product(nonempty, repeat=n_cols):
            union = frozenset()
            for s in col_pattern:
                union |= s
            if union == agents:
                # Valid inclusive pattern
                stages = list(col_pattern)
                # Check it is not already a balanced pattern (for distinction)
                # We include ALL inclusive patterns (balanced ⊂ inclusive)
                patterns.append(stages)

    # Deduplicate
    seen = set()
    unique = []
    for p in patterns:
        key = tuple(frozenset(s) for s in p)
        if key not in seen:
            seen.add(key)
            unique.append(p)

    return unique


def enumerate_An_tilde(agents: frozenset) -> List[List[FrozenSet[int]]]:
    """
    Enumerate the broad (relaxed) class tilde_A_n.

    tilde_A_n: each nonzero column is a nonempty subset of agents (agents may
    repeat and need not cover all agents in each column).  We only require that
    at least one column is nonzero.  For computational tractability with m=3,
    we limit to at most m columns and enumerate all such patterns.

    Note: This is an over-approximation since full tilde_A_n may be larger.
    We enumerate all sequences of 1..m nonempty subsets (repetition allowed,
    coverage not required).
    """
    m = len(agents)
    nonempty = []
    agent_list = sorted(agents)
    for r in range(1, m + 1):
        for combo in itertools.combinations(agent_list, r):
            nonempty.append(frozenset(combo))

    patterns: List[List[FrozenSet[int]]] = []
    seen = set()

    for n_cols in range(1, m + 1):
        for col_pattern in itertools.product(nonempty, repeat=n_cols):
            stages = list(col_pattern)
            key = tuple(frozenset(s) for s in stages)
            if key not in seen:
                seen.add(key)
                patterns.append(stages)

    return patterns


def stages_to_matrix(
    stages: List[FrozenSet[int]],
    agents: frozenset,
) -> np.ndarray:
    """
    Convert stage support pattern to a balanced matrix using equal within-group weights.

    Parameters
    ----------
    stages : list of frozenset
        Ordered stage supports (may have repetitions for A_n' and tilde_A_n).
    agents : frozenset of int
        Full agent set.

    Returns
    -------
    np.ndarray
        Matrix of shape (|agents|, |agents|) with equal weights.
    """
    m = len(agents)
    Lambda = np.zeros((m, m))
    agent_list = sorted(agents)
    agent_idx = {a: i for i, a in enumerate(agent_list)}

    for col, stage in enumerate(stages):
        if col >= m:
            break
        for a in stage:
            if a in agent_idx:
                Lambda[agent_idx[a], col] = 1.0 / len(stage)

    return Lambda


# ---------------------------------------------------------------------------
# Attribution of PO points by class
# ---------------------------------------------------------------------------

def attribute_po_points(
    po_grid: np.ndarray,
    K_A: np.ndarray,
    K_Aprime: np.ndarray,
    K_tilde: np.ndarray,
    ifpo: np.ndarray,
    tol: float = 1e-5,
) -> List[dict]:
    """
    Attribute each PO point by which sets it belongs to.

    Parameters
    ----------
    po_grid : np.ndarray, shape (M, D)
    K_A, K_Aprime, K_tilde, ifpo : np.ndarray
        Union sets.
    tol : float

    Returns
    -------
    list of dict with membership flags.
    """
    attributions = []
    for pt in po_grid:
        def _in(S):
            if len(S) == 0:
                return False
            return bool(np.any(np.max(np.abs(S - pt), axis=1) < tol))

        attributions.append({
            "point": pt,
            "in_U_A":      _in(K_A),
            "in_iFPO":     _in(ifpo),
            "in_U_Aprime": _in(K_Aprime),
            "in_U_tilde":  _in(K_tilde),
        })
    return attributions


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp4(results_dir: str = "results") -> None:
    """Run experiment 4 and print/save results.

    Performance note
    ----------------
    All set computations use the fast-path pipeline:
      1. ``build_risk_matrix`` evaluates ES for every grid point in three
         vectorised numpy calls (one per agent), building a (G, 3) array.
      2. ``compute_pareto_set_fast``, ``union_K_star_fast``, and
         ``compute_iFPO_fast`` operate entirely on that cached array via
         index arithmetic — no per-point Python calls during the main loop.
    """
    import time
    os.makedirs(results_dir, exist_ok=True)
    lines = ["# Experiment 4 Results: Multilateral Set-Relation Verification\n\n"]

    print("\n" + "=" * 65)
    print("  Experiment 4: Multilateral Set-Relation Verification (n=2)")
    print("=" * 65)

    # --- Build model (callables kept only for backward-compat assertions) ---
    model = build_four_state_model(A_LOSS, B_LOSS)
    risk_fns = model["risk_fns"]
    agent_set = frozenset({1, 2, 3})

    # --- Feasible grid ---
    n_a, n_b = 101, 71
    grid = three_agent_feasible_grid(A_LOSS, B_LOSS, n_a=n_a, n_b=n_b)
    G = len(grid)
    print(f"  Grid size: {G} points ({n_a} × {n_b})")

    # ------------------------------------------------------------------ #
    # ONE-TIME risk matrix build — replaces 3·G Python function calls with
    # three batch numpy operations.
    # ------------------------------------------------------------------ #
    t0 = time.perf_counter()
    print("  Building risk matrix (vectorised batch ES)...")
    risk_matrix = build_risk_matrix(grid, A_LOSS, B_LOSS)   # (G, 3)
    t_rm = time.perf_counter() - t0
    print(f"  Risk matrix built in {t_rm:.2f}s  shape={risk_matrix.shape}")

    TOL = 1e-6   # tolerance used throughout

    # --- Classical PO (fast path) ---
    t0 = time.perf_counter()
    print("  Computing Pareto-optimal set PO (fast path)...")
    po_grid, po_risks = compute_pareto_set_fast(grid, risk_matrix, tol=TOL)
    print(f"  |PO| = {len(po_grid)}  ({time.perf_counter()-t0:.2f}s)")

    # --- Balanced sequential class A_2 (fast path) ---
    t0 = time.perf_counter()
    print("  Computing union K*(Λ) for balanced A_2 (13 classes, fast path)...")
    partitions_A2 = enumerate_An(n=2)
    Lambdas_A2 = [support_pattern_to_matrix(list(p), agent_set) for p in partitions_A2]
    ua_idx   = union_K_star_fast(Lambdas_A2, risk_matrix, tol=TOL)
    U_A      = grid[ua_idx]     # coordinate array for set comparisons & plots
    print(f"  |U_A| = {len(U_A)}  ({time.perf_counter()-t0:.2f}s)")

    # --- iFPO (fast path) ---
    t0 = time.perf_counter()
    print("  Computing iFPO (fast path)...")
    ifpo_idx = compute_iFPO_fast(risk_matrix, agent_set, tol=TOL)
    ifpo     = grid[ifpo_idx]
    print(f"  |iFPO| = {len(ifpo)}  ({time.perf_counter()-t0:.2f}s)")

    # --- Inclusive class A_2' (fast path) ---
    t0 = time.perf_counter()
    print("  Enumerating inclusive class A_2'...")
    stages_Aprime  = enumerate_An_prime(agent_set)
    Lambdas_Aprime = [stages_to_matrix(s, agent_set) for s in stages_Aprime]
    print(f"  |A_2'| = {len(Lambdas_Aprime)} support patterns")
    aprime_idx  = union_K_star_fast(Lambdas_Aprime, risk_matrix, tol=TOL)
    U_Aprime    = grid[aprime_idx]
    print(f"  |U_A'| = {len(U_Aprime)}  ({time.perf_counter()-t0:.2f}s)")

    # --- Broad class tilde_A_2 (fast path) ---
    t0 = time.perf_counter()
    print("  Enumerating broad class tilde_A_2...")
    stages_tilde  = enumerate_An_tilde(agent_set)
    Lambdas_tilde = [stages_to_matrix(s, agent_set) for s in stages_tilde]
    print(f"  |tilde_A_2| = {len(Lambdas_tilde)} support patterns")
    tilde_idx  = union_K_star_fast(Lambdas_tilde, risk_matrix, tol=TOL)
    U_tilde    = grid[tilde_idx]
    print(f"  |U_tilde| = {len(U_tilde)}  ({time.perf_counter()-t0:.2f}s)")

    # --- Set relation checks ---
    tol_cmp = 1e-5
    UA_sub_PO      = set_subset(U_A,      po_grid,  tol_cmp)
    PO_sub_UA      = set_subset(po_grid,  U_A,      tol_cmp)
    UA_eq_PO       = UA_sub_PO and PO_sub_UA
    iFPO_eq_UA     = set_equal(ifpo, U_A, tol_cmp)
    UAprime_sub_PO = set_subset(U_Aprime, po_grid,  tol_cmp)
    Utilde_sub_PO  = set_subset(U_tilde,  po_grid,  tol_cmp)
    PO_sub_Utilde  = set_subset(po_grid,  U_tilde,  tol_cmp)
    Utilde_eq_PO   = Utilde_sub_PO and PO_sub_Utilde

    print("\n  Set-Relation Results:")
    print(f"  U_A  ⊆ PO:       {UA_sub_PO}  {'✓' if UA_sub_PO else '✗'}")
    print(f"  PO   ⊆ U_A:      {PO_sub_UA}  (bilateral claim)")
    print(f"  PO   = U_A:      {UA_eq_PO}")
    print(f"  iFPO = U_A:      {iFPO_eq_UA}  {'✓' if iFPO_eq_UA else '✗'}")
    print(f"  U_A' ⊆ PO:       {UAprime_sub_PO}  {'✓' if UAprime_sub_PO else '✗'}")
    print(f"  U~   ⊆ PO:       {Utilde_sub_PO}")
    print(f"  PO   ⊆ U~:       {PO_sub_Utilde}  (Assumption † claim)")
    print(f"  PO   = U~:       {Utilde_eq_PO}")

    # Attribution
    attr = attribute_po_points(po_grid, U_A, U_Aprime, U_tilde, ifpo, tol_cmp)
    in_UA     = sum(1 for a in attr if a["in_U_A"])
    in_ifpo   = sum(1 for a in attr if a["in_iFPO"])
    in_Aprime = sum(1 for a in attr if a["in_U_Aprime"])
    in_tilde  = sum(1 for a in attr if a["in_U_tilde"])

    print(f"\n  Attribution of PO points:")
    print(f"    In U_A (balanced):   {in_UA}/{len(po_grid)}")
    print(f"    In iFPO:             {in_ifpo}/{len(po_grid)}")
    print(f"    In U_A' (incl.):     {in_Aprime}/{len(po_grid)}")
    print(f"    In U_tilde (broad):  {in_tilde}/{len(po_grid)}")

    # --- Write markdown ---
    lines += [
        "## Model\n",
        "- n=2, 4 states, ES risk measures\n",
        f"- Grid: {n_a}×{n_b} = {G} points\n",
        f"- Risk matrix built once in {t_rm:.2f}s\n\n",
        "## Set Sizes\n",
        "| Set | Size |\n|-----|------|\n",
        f"| PO | {len(po_grid)} |\n",
        f"| U_A (balanced A_2, 13 classes) | {len(U_A)} |\n",
        f"| iFPO | {len(ifpo)} |\n",
        f"| U_A' (inclusive, {len(Lambdas_Aprime)} patterns) | {len(U_Aprime)} |\n",
        f"| U_tilde (broad, {len(Lambdas_tilde)} patterns) | {len(U_tilde)} |\n\n",
        "## Set-Relation Results\n",
        "| Relation | Result | Expected |\n|----------|--------|----------|\n",
        f"| U_A ⊆ PO | {UA_sub_PO} | True |\n",
        f"| iFPO = U_A | {iFPO_eq_UA} | True (Assumption †) |\n",
        f"| U_A' ⊆ PO | {UAprime_sub_PO} | True |\n",
        f"| PO ⊆ U~ | {PO_sub_Utilde} | True (Assumption †) |\n",
        f"| PO = U~ | {Utilde_eq_PO} | True (Assumption †) |\n\n",
        "## PO Point Attribution\n",
        "| Set | PO Points Covered | Fraction |\n|-----|-------------------|----------|\n",
        f"| U_A (balanced) | {in_UA} | {in_UA/max(len(po_grid),1):.2%} |\n",
        f"| iFPO | {in_ifpo} | {in_ifpo/max(len(po_grid),1):.2%} |\n",
        f"| U_A' (inclusive) | {in_Aprime} | {in_Aprime/max(len(po_grid),1):.2%} |\n",
        f"| U_tilde (broad) | {in_tilde} | {in_tilde/max(len(po_grid),1):.2%} |\n\n",
    ]

    key_checks = [UA_sub_PO, iFPO_eq_UA, UAprime_sub_PO]
    overall_pass = all(key_checks)
    status = "PASS ✓" if overall_pass else "PARTIAL — check grid resolution"
    print(f"\n  Exp 4 Status: {status}")
    lines.append(f"## Overall Status: {status}\n")

    # --- Visualisation ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    def scatter_2d(ax, pts, title, color="steelblue", alpha=0.5, s=15):
        if len(pts) > 0:
            ax.scatter(pts[:, 0], pts[:, 1], c=color, alpha=alpha, s=s)
        ax.set_xlim(-0.05, A_LOSS + 0.05)
        ax.set_ylim(-0.05, B_LOSS + 0.05)
        ax.set_xlabel(r"$i_a$", fontsize=11)
        ax.set_ylabel(r"$i_b$", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3)

    scatter_2d(axes[0, 0], po_grid,  f"PO  (|PO|={len(po_grid)})", "blue")
    scatter_2d(axes[0, 1], U_A,      f"U_A balanced A_2 ({len(U_A)})", "red")
    scatter_2d(axes[0, 2], ifpo,     f"iFPO ({len(ifpo)})", "green")
    scatter_2d(axes[1, 0], U_Aprime, f"U_A' inclusive ({len(U_Aprime)})", "orange")
    scatter_2d(axes[1, 1], U_tilde,  f"U_tilde broad ({len(U_tilde)})", "purple")

    # Overlay: PO vs U_A vs iFPO
    ax_ov = axes[1, 2]
    if len(po_grid) > 0:
        ax_ov.scatter(po_grid[:, 0], po_grid[:, 1],
                      c="blue", alpha=0.4, s=10, label="PO")
    if len(U_A) > 0:
        ax_ov.scatter(U_A[:, 0], U_A[:, 1],
                      c="red", alpha=0.7, s=40, marker="x", linewidths=2,
                      label=r"$U_A$")
    if len(ifpo) > 0:
        ax_ov.scatter(ifpo[:, 0], ifpo[:, 1],
                      c="green", alpha=0.7, s=40, marker="^", label="iFPO")
    ax_ov.set_xlim(-0.05, A_LOSS + 0.05)
    ax_ov.set_ylim(-0.05, B_LOSS + 0.05)
    ax_ov.set_xlabel(r"$i_a$", fontsize=11)
    ax_ov.set_ylabel(r"$i_b$", fontsize=11)
    ax_ov.set_title("Overlay: PO ∪ U_A ∪ iFPO", fontsize=12)
    ax_ov.legend(fontsize=9)
    ax_ov.grid(True, alpha=0.3)

    plt.suptitle(
        "Multilateral Set-Relation Verification (n=2, 4-State ES Model)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp4_set_relations.png"), dpi=120)
    plt.close(fig)

    # Risk space plot — use precomputed risk_matrix rows (no extra calls)
    fig2, ax2 = plt.subplots(figsize=(8, 7))
    po_r12 = po_risks[:, :2]
    ax2.scatter(po_r12[:, 0], po_r12[:, 1],
                c="blue", alpha=0.4, s=8, label="PO")
    if len(ua_idx) > 0:
        ua_r = risk_matrix[ua_idx]
        ax2.scatter(ua_r[:, 0], ua_r[:, 1],
                    c="red", alpha=0.8, s=60, marker="x", linewidths=2,
                    label=r"$U_A$")
    if len(ifpo_idx) > 0:
        ifpo_r = risk_matrix[ifpo_idx]
        ax2.scatter(ifpo_r[:, 0], ifpo_r[:, 1],
                    c="green", alpha=0.8, s=60, marker="^", label="iFPO")
    ax2.set_xlabel(r"$\rho_1(Y_1)$", fontsize=12)
    ax2.set_ylabel(r"$\rho_2(Y_2)$", fontsize=12)
    ax2.set_title("Risk Space: (ρ₁, ρ₂) projection of PO/U_A/iFPO", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp4_risk_space.png"), dpi=120)
    plt.close(fig2)

    md_path = os.path.join(results_dir, "exp4_results.md")
    with open(md_path, "w") as f:
        f.writelines(lines)

    return overall_pass


if __name__ == "__main__":
    run_exp4()
