"""
Experiment 2: Combinatorial Enumeration and Structural Validation of
Balanced Sequential Matrix Classes and Ordered Set Partitions.

Reproduces:
  d(A_1) = 3,  d(A_2) = 13,  d(A_3) = 75

and verifies that these counts equal |P(N_n)| (ordered Bell numbers for
n+1 agents) and the explicit enumeration count.

Recursion (paper's):
  d(A_n) = sum_{k=1}^{n+1} C(n+1, k) * d(A_{n-k})
  d(A_{-1}) = d(A_0) = 1
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import itertools
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.combinatorics import (
    enumerate_An,
    d_A_recursion,
    count_ordered_partitions,
    validate_support_pattern,
    partition_to_str,
    support_pattern_to_matrix,
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_all_partitions(n: int) -> tuple[bool, list]:
    """
    Validate all balanced sequential support patterns for n policyholders.

    Returns (all_valid, list_of_problems).
    """
    agents = frozenset(range(1, n + 2))
    partitions = enumerate_An(n)
    problems = []

    for p in partitions:
        stages = list(p)
        if not validate_support_pattern(stages, agents):
            problems.append(p)

    return (len(problems) == 0, problems)


def check_one_to_one_correspondence(n: int) -> bool:
    """
    Verify that the explicit enumeration matches |P(N_n)| for agent set N_n.
    """
    partitions = enumerate_An(n)
    seen = set()
    for p in partitions:
        key = tuple(frozenset(stage) for stage in p)
        if key in seen:
            return False  # duplicate
        seen.add(key)
    return len(partitions) == count_ordered_partitions(n + 1)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp2(results_dir: str = "results") -> None:
    """Run experiment 2 and print/save results."""
    os.makedirs(results_dir, exist_ok=True)

    lines = ["# Experiment 2 Results: Combinatorial Enumeration of A_n Classes\n\n"]

    TARGET = {1: 3, 2: 13, 3: 75}

    all_pass = True

    for n in [1, 2, 3]:
        agents = frozenset(range(1, n + 2))
        m = n + 1  # number of agents

        # Recursion count
        d_recur = d_A_recursion(n)
        # Ordered Bell number for m agents
        d_bell = count_ordered_partitions(m)
        # Explicit enumeration count
        partitions = enumerate_An(n)
        d_explicit = len(partitions)

        recur_ok = d_recur == TARGET[n]
        bell_ok = d_bell == TARGET[n]
        explicit_ok = d_explicit == TARGET[n]
        all_agree = recur_ok and bell_ok and explicit_ok

        # Structural validation
        valid_ok, problems = validate_all_partitions(n)
        bij_ok = check_one_to_one_correspondence(n)

        status = "PASS ✓" if (all_agree and valid_ok and bij_ok) else "FAIL ✗"
        if status != "PASS ✓":
            all_pass = False

        print(f"\n{'='*60}")
        print(f"  n={n}, N_{n} = {{1,...,{m}}}")
        print(f"  Target d(A_{n}) = {TARGET[n]}")
        print(f"  Recursion:  d(A_{n}) = {d_recur}  {'✓' if recur_ok else '✗'}")
        print(f"  Ord.Bell:   |P(N_{n})| = {d_bell}  {'✓' if bell_ok else '✗'}")
        print(f"  Explicit:   enum count = {d_explicit}  {'✓' if explicit_ok else '✗'}")
        print(f"  All valid:  {valid_ok}   Bijection: {bij_ok}")
        print(f"  Status: {status}")

        lines += [
            f"## n={n}  (agent set N_{n} = {{1,...,{m}}})\n",
            f"- **Target** d(A_{n}) = {TARGET[n]}\n",
            f"- Recursion: {d_recur}  {'✓' if recur_ok else '✗'}\n",
            f"- Ordered Bell: {d_bell}  {'✓' if bell_ok else '✗'}\n",
            f"- Explicit enum: {d_explicit}  {'✓' if explicit_ok else '✗'}\n",
            f"- Structural validity: {valid_ok}, Bijection: {bij_ok}\n",
            f"- **Status**: {status}\n\n",
        ]

        # Save explicit listings for n=1,2
        if n <= 2:
            listing = [partition_to_str(p) for p in partitions]
            lines.append(f"### Explicit listing for n={n}\n")
            for i, s in enumerate(listing, 1):
                lines.append(f"{i}. {s}\n")
            lines.append("\n")

            # Save JSON artifact
            json_data = {
                "n": n,
                "agent_set": sorted(agents),
                "d_A_n": d_explicit,
                "ordered_partitions": [
                    [sorted(stage) for stage in p] for p in partitions
                ],
            }
            json_path = os.path.join(results_dir, f"exp2_A{n}_partitions.json")
            with open(json_path, "w") as f:
                json.dump(json_data, f, indent=2)
            print(f"  Saved partition listing to {json_path}")

        # Summary table for n=3
        if n == 3:
            lines.append(f"### Count summary for n={n}: {d_explicit} ordered partitions\n\n")

    # Recursion demonstration table
    lines.append("## Recursion Verification Table\n\n")
    lines.append("| n | d(A_{n-1}) | Recursion formula | Result | Target | Match |\n")
    lines.append("|---|------------|-------------------|--------|--------|-------|\n")
    for n in [1, 2, 3]:
        d_n = d_A_recursion(n)
        terms = [f"C({n+1},{k})*d(A_{n-k})" for k in range(1, n + 2)]
        formula = " + ".join(terms)
        lines.append(f"| {n} | — | {formula} | {d_n} | {TARGET[n]} | {'✓' if d_n==TARGET[n] else '✗'} |\n")
    lines.append("\n")

    # Visualisation: bar chart
    ns = [1, 2, 3]
    d_vals = [d_A_recursion(n) for n in ns]
    bell_vals = [count_ordered_partitions(n + 1) for n in ns]
    explicit_vals = [len(enumerate_An(n)) for n in ns]

    x = np.arange(len(ns))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, d_vals, width, label="Recursion d(A_n)", color="steelblue")
    ax.bar(x, bell_vals, width, label="|P(N_n)| Ord. Bell", color="orange", alpha=0.8)
    ax.bar(x + width, explicit_vals, width, label="Explicit enum.", color="green", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_ylabel("Count")
    ax.set_title("d(A_n) vs |P(N_n)| vs Explicit Enumeration")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    for i, (d, b, e) in enumerate(zip(d_vals, bell_vals, explicit_vals)):
        ax.text(i - width, d + 0.5, str(d), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp2_counts.png"), dpi=120)
    plt.close(fig)

    # Matrix support pattern visualisation for n=1
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 3))
    partitions_n1 = enumerate_An(1)
    agents_n1 = frozenset({1, 2})
    for i, (p, ax) in enumerate(zip(partitions_n1, axes2)):
        Lambda = support_pattern_to_matrix(list(p), agents_n1)
        im = ax.imshow(Lambda, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(partition_to_str(p), fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["col1", "col2"])
        ax.set_yticklabels(["agent1", "agent2"])
        for ii in range(2):
            for jj in range(2):
                ax.text(jj, ii, f"{Lambda[ii,jj]:.2f}", ha="center", va="center",
                        color="white" if Lambda[ii,jj] > 0.5 else "black", fontsize=11)
    plt.suptitle("A_1 balanced sequential matrix support patterns (n=1)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp2_A1_matrices.png"), dpi=120)
    plt.close(fig2)

    overall = "ALL PASS" if all_pass else "SOME FAILURES"
    lines.append(f"\n## Overall: {overall}\n")
    print(f"\nExp 2 Overall: {overall}")

    md_path = os.path.join(results_dir, "exp2_results.md")
    with open(md_path, "w") as f:
        f.writelines(lines)

    return all_pass


if __name__ == "__main__":
    run_exp2()
