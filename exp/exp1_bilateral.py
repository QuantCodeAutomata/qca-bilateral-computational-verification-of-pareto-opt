"""
Experiment 1: Bilateral Computational Verification of Pareto Optimality,
Sequential Optimization, and iFPO Equivalence under Assumption (†).

Verifies in the n=1 (bilateral) case that:
  PO = union_{Lambda in A_1} K*(Lambda) = iFPO

under Assumption 2.1 (†): semi-linear premium, convex risk measures, convex I_1.

Model instance
--------------
Agent set: N_1 = {1, 2}  (policyholder = 1, insurer = 2)
Finite state space: 3 states with specified probabilities.
Loss X_1 in {0, a}: state 1 → 0, state 2 → a, state 3 → a (different probs).
Risk measures: Expected Shortfall (convex) for both agents.
Premium: expected-value principle (semi-linear in I_1).
Feasible set: I_1 = [0, a] (convex).
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.model import (
    FiniteStateSpace,
    expected_shortfall,
    expected_value_premium,
    batch_expected_shortfall,
    policyholder_position,
    insurer_position,
    RiskMeasure,
)
from src.feasible import bilateral_feasible_grid
from src.combinatorics import (
    enumerate_An,
    support_pattern_to_matrix,
    partition_to_str,
)
from src.optimizer import (
    compute_K_star, union_K_star,
    compute_K_star_fast, union_K_star_fast,
)
from src.pareto import (
    compute_pareto_set, set_subset, set_equal,
    compute_pareto_set_fast,
)
from src.ifpo import compute_iFPO, compute_iFPO_fast


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_bilateral_model(
    probs: np.ndarray = np.array([0.3, 0.5, 0.2]),
    a: float = 1.0,
    alpha1: float = 0.7,
    alpha2: float = 0.6,
    theta: float = 0.3,
) -> dict:
    """
    Construct the bilateral one-period model primitives.

    State space: 3 states.
    X_1 = 0 in state 1, X_1 = a in states 2 and 3.
    Ceding decision: i_a in [0, a] (scalar), I_1(X_1) = i_a if X_1 = a, else 0.
    Premium: Pi_1 = (1+theta) * E[I_1(X_1)] = (1+theta) * p_a * i_a.
    Risk measures: ES_{alpha1} for policyholder, ES_{alpha2} for insurer.

    Parameters
    ----------
    probs : np.ndarray
        State probabilities [p_0, p_a_state2, p_a_state3].
    a : float
        Positive scalar loss.
    alpha1, alpha2 : float
        ES confidence levels for policyholder and insurer.
    theta : float
        Loading factor for expected-value premium.

    Returns
    -------
    dict with model components.
    """
    assert abs(probs.sum() - 1.0) < 1e-10
    assert np.all(probs > 0)
    assert a > 0
    p_a = probs[1] + probs[2]  # P(X_1 = a)

    space = FiniteStateSpace(probabilities=probs)
    loss_X1 = np.array([0.0, a, a])  # X_1 in each state

    def make_ceded(ia: float) -> np.ndarray:
        """Ceded loss I_1(X_1) = ia when X_1 = a, 0 when X_1 = 0."""
        return np.where(loss_X1 > 0, ia, 0.0)

    def premium(ia: float) -> float:
        ceded = make_ceded(ia)
        return expected_value_premium(ceded, probs, theta)

    rho1 = RiskMeasure.es(alpha1)
    rho2 = RiskMeasure.es(alpha2)

    def risk1(decision: np.ndarray) -> float:
        ia = float(decision[0])
        ceded = make_ceded(ia)
        pi = premium(ia)
        Y1 = policyholder_position(loss_X1, ceded, pi)
        return rho1(Y1, probs)

    def risk2(decision: np.ndarray) -> float:
        ia = float(decision[0])
        ceded = make_ceded(ia)
        pi = premium(ia)
        Y2 = insurer_position([ceded], [pi])
        return rho2(Y2, probs)

    return {
        "space": space,
        "probs": probs,
        "a": a,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "theta": theta,
        "p_a": p_a,
        "risk_fns": [risk1, risk2],
        "make_ceded": make_ceded,
        "premium": premium,
        "agent_set": frozenset({1, 2}),
    }


# ---------------------------------------------------------------------------
# Vectorised risk-matrix builder for the bilateral (n=1) model
# ---------------------------------------------------------------------------

def build_risk_matrix_bilateral(grid: np.ndarray, model: dict) -> np.ndarray:
    """
    Build the (G, 2) risk matrix for all bilateral grid points in one pass.

    Replaces 2·G individual Python calls ``risk_fn(grid[g])`` with two
    vectorised :func:`batch_expected_shortfall` calls over the full (G, K)
    payoff matrix.

    Parameters
    ----------
    grid : np.ndarray, shape (G, 1)
        Each row is one feasible ceding decision ``[ia]``.
    model : dict
        Output of :func:`build_bilateral_model`.

    Returns
    -------
    np.ndarray, shape (G, 2)
        Columns: ES_{alpha1}(Y_1), ES_{alpha2}(Y_2) for every grid point.
    """
    a       = model["a"]
    probs   = model["probs"]
    alpha1  = model["alpha1"]
    alpha2  = model["alpha2"]
    theta   = model["theta"]
    p_a     = model["p_a"]

    ia = grid[:, 0]                         # (G,)
    Pi = (1.0 + theta) * p_a * ia           # (G,)

    # State losses: X_1 = [0, a, a]
    X1 = np.array([0.0, a, a])
    ceded_mask = np.array([0.0, 1.0, 1.0])  # I_1(X_1) = ia iff X_1 > 0

    ceded = ia[:, np.newaxis] * ceded_mask[np.newaxis, :]   # (G, 3)

    Y1 = X1[np.newaxis, :] - ceded + Pi[:, np.newaxis]      # (G, 3)
    Y2 = ceded              - Pi[:, np.newaxis]              # (G, 3)

    r1 = batch_expected_shortfall(Y1, probs, alpha1)         # (G,)
    r2 = batch_expected_shortfall(Y2, probs, alpha2)         # (G,)

    return np.column_stack([r1, r2])                         # (G, 2)


# ---------------------------------------------------------------------------
# Main verification
# ---------------------------------------------------------------------------

def verify_bilateral(model: dict, n_grid: int = 5001, tol: float = 1e-6) -> dict:
    """
    Run the full bilateral PO = U_A = iFPO verification.

    Parameters
    ----------
    model : dict
        Output of build_bilateral_model().
    n_grid : int
        Grid resolution for [0, a].
    tol : float
        Tolerance for set membership and dominance checks.

    Returns
    -------
    dict with results including pass/fail flags and set representations.
    """
    a         = model["a"]
    risk_fns  = model["risk_fns"]
    agent_set = model["agent_set"]

    # --- Feasible grid ---
    grid = bilateral_feasible_grid(a, n_points=n_grid)   # (G, 1)

    # ------------------------------------------------------------------ #
    # ONE-TIME risk matrix build — replaces 2·G Python calls with two
    # vectorised batch_expected_shortfall calls.
    # ------------------------------------------------------------------ #
    risk_matrix = build_risk_matrix_bilateral(grid, model)  # (G, 2)

    # --- Classical Pareto set (fast path) ---
    po_grid, po_risks = compute_pareto_set_fast(grid, risk_matrix, tol=tol)

    # --- Balanced sequential classes A_1 ---
    partitions = enumerate_An(n=1)   # exactly 3 ordered partitions of {1,2}
    assert len(partitions) == 3, f"Expected 3 A_1 classes, got {len(partitions)}."

    Lambdas = [
        support_pattern_to_matrix(list(p), agent_set) for p in partitions
    ]

    # --- K*(Lambda) for each class (fast path, then map indices → coordinates) ---
    K_star_sets = {}
    for Lambda, partition in zip(Lambdas, partitions):
        k_idx = compute_K_star_fast(Lambda, risk_matrix, tol=tol)
        K_star_sets[partition_to_str(partition)] = grid[k_idx]

    # --- Union of K*(Lambda) (fast path) ---
    ua_idx = union_K_star_fast(Lambdas, risk_matrix, tol=tol)
    U_A    = grid[ua_idx]

    # --- iFPO (fast path) ---
    ifpo_idx = compute_iFPO_fast(risk_matrix, agent_set, tol=tol)
    ifpo     = grid[ifpo_idx]

    # --- Set comparisons ---
    UA_sub_PO   = set_subset(U_A,     po_grid, tol=tol)
    PO_sub_UA   = set_subset(po_grid, U_A,     tol=tol)
    PO_eq_UA    = UA_sub_PO and PO_sub_UA

    iFPO_sub_UA = set_subset(ifpo, U_A,   tol=tol)
    UA_sub_iFPO = set_subset(U_A,  ifpo,  tol=tol)
    iFPO_eq_UA  = iFPO_sub_UA and UA_sub_iFPO

    PO_eq_iFPO  = set_equal(po_grid, ifpo, tol=tol)

    overall_pass = PO_eq_UA and iFPO_eq_UA and PO_eq_iFPO

    return {
        "partitions":  partitions,
        "K_star_sets": K_star_sets,
        "risk_matrix": risk_matrix,
        "po_grid":     po_grid,
        "po_risks":    po_risks,
        "U_A":         U_A,
        "iFPO":        ifpo,
        "ua_idx":      ua_idx,
        "ifpo_idx":    ifpo_idx,
        "UA_sub_PO":   UA_sub_PO,
        "PO_sub_UA":   PO_sub_UA,
        "PO_eq_UA":    PO_eq_UA,
        "iFPO_eq_UA":  iFPO_eq_UA,
        "PO_eq_iFPO":  PO_eq_iFPO,
        "PASS":        overall_pass,
    }


# ---------------------------------------------------------------------------
# Multiple test instances
# ---------------------------------------------------------------------------

INSTANCES = [
    # (probs, a, alpha1, alpha2, theta, label)
    (np.array([0.3, 0.5, 0.2]), 1.0, 0.7, 0.6, 0.3, "Instance-A"),
    (np.array([0.4, 0.4, 0.2]), 2.0, 0.8, 0.7, 0.2, "Instance-B"),
    (np.array([0.2, 0.6, 0.2]), 1.5, 0.85, 0.65, 0.5, "Instance-C"),
]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_risk_space(
    result: dict,
    model: dict,
    label: str,
    save_path: str,
) -> None:
    """
    Plot agent risk pairs for PO, U_A, and iFPO in the risk space.

    Parameters
    ----------
    result : dict
        Output of verify_bilateral().
    model : dict
        Model primitives.
    label : str
        Instance label for title.
    save_path : str
        File path for saving the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reuse the precomputed risk matrix from verify_bilateral (no re-evaluation).
    rm = result["risk_matrix"]   # (G, 2)

    # -- Risk space plot --
    ax = axes[0]
    ax.scatter(
        result["po_risks"][:, 0],
        result["po_risks"][:, 1],
        c="blue", alpha=0.5, s=10, label="PO",
    )
    if len(result["ua_idx"]) > 0:
        ua_r = rm[result["ua_idx"]]
        ax.scatter(ua_r[:, 0], ua_r[:, 1],
                   c="red", marker="x", s=80, linewidths=2,
                   label=r"$\cup K^*(\Lambda)$")
    if len(result["ifpo_idx"]) > 0:
        ifpo_r = rm[result["ifpo_idx"]]
        ax.scatter(ifpo_r[:, 0], ifpo_r[:, 1],
                   c="green", marker="^", s=80, label="iFPO")
    ax.set_xlabel(r"$\rho_1(Y_1)$", fontsize=12)
    ax.set_ylabel(r"$\rho_2(Y_2)$", fontsize=12)
    ax.set_title(f"Risk Space — {label}", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # -- Decision space plot —  a small 201-point recompute for the curve --
    ax2 = axes[1]
    a = model["a"]
    grid = bilateral_feasible_grid(a, n_points=201)
    rm_plot = build_risk_matrix_bilateral(grid, model)   # (201, 2)
    r1 = rm_plot[:, 0]
    r2 = rm_plot[:, 1]
    ax2.plot(grid[:, 0], r1, label=r"$\rho_1(Y_1(i_a))$", color="blue")
    ax2.plot(grid[:, 0], r2, label=r"$\rho_2(Y_2(i_a))$", color="orange")
    # Shade PO region rather than drawing one line per point
    po_ia = result["po_grid"][:, 0]
    if len(po_ia) > 0:
        ax2.axvspan(po_ia.min(), po_ia.max(), color="blue", alpha=0.1, label="PO region")
    if len(result["U_A"]) > 0:
        for d in result["U_A"]:
            ax2.axvline(d[0], color="red", alpha=0.7, linewidth=1.5, linestyle="--")
    ax2.set_xlabel(r"Ceding decision $i_a$", fontsize=12)
    ax2.set_ylabel("Agent risk", fontsize=12)
    ax2.set_title(f"Risk vs Decision — {label}", fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_exp1(results_dir: str = "results") -> None:
    """Run experiment 1 and print/save results."""
    os.makedirs(results_dir, exist_ok=True)
    lines = ["# Experiment 1 Results: Bilateral PO = U_A = iFPO\n"]

    all_pass = True

    for probs, a, alpha1, alpha2, theta, label in INSTANCES:
        model = build_bilateral_model(probs, a, alpha1, alpha2, theta)
        result = verify_bilateral(model, n_grid=1001, tol=1e-6)

        status = "PASS ✓" if result["PASS"] else "FAIL ✗"
        if not result["PASS"]:
            all_pass = False

        print(f"\n{'='*60}")
        print(f"  {label}  →  {status}")
        print(f"  A_1 classes: {len(result['partitions'])}")
        print(f"  |PO|  = {len(result['po_grid'])}")
        print(f"  |U_A| = {len(result['U_A'])}")
        print(f"  |iFPO|= {len(result['iFPO'])}")
        print(f"  U_A ⊆ PO:   {result['UA_sub_PO']}")
        print(f"  PO  ⊆ U_A:  {result['PO_sub_UA']}")
        print(f"  PO  = U_A:  {result['PO_eq_UA']}")
        print(f"  iFPO= U_A:  {result['iFPO_eq_UA']}")
        print(f"  PO  = iFPO: {result['PO_eq_iFPO']}")
        for pstr, K_pts in result["K_star_sets"].items():
            print(f"  K*({pstr}): {len(K_pts)} points")

        lines += [
            f"\n## {label}\n",
            f"- **Status**: {status}\n",
            f"- Params: probs={list(probs)}, a={a}, α₁={alpha1}, α₂={alpha2}, θ={theta}\n",
            f"- |PO|={len(result['po_grid'])}, |U_A|={len(result['U_A'])}, |iFPO|={len(result['iFPO'])}\n",
            f"- U_A ⊆ PO: {result['UA_sub_PO']}, PO ⊆ U_A: {result['PO_sub_UA']}\n",
            f"- PO = U_A: {result['PO_eq_UA']}, iFPO = U_A: {result['iFPO_eq_UA']}\n",
            f"- PO = iFPO: {result['PO_eq_iFPO']}\n",
        ]
        for pstr, K_pts in result["K_star_sets"].items():
            lines.append(f"  - K*({pstr}): {len(K_pts)} grid points\n")

        # Save plot
        plot_path = os.path.join(results_dir, f"exp1_{label.lower().replace('-','_')}.png")
        plot_risk_space(result, model, label, plot_path)

    print(f"\n{'='*60}")
    print(f"Exp 1 Overall: {'ALL PASS ✓' if all_pass else 'SOME FAILURES ✗'}")

    lines.append(f"\n## Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}\n")

    md_path = os.path.join(results_dir, "exp1_results.md")
    with open(md_path, "w") as f:
        f.writelines(lines)

    return all_pass


if __name__ == "__main__":
    run_exp1()
