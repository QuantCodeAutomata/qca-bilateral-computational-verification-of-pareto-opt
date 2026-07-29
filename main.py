"""
Main runner: Bilateral Computational Verification of Pareto Optimality,
Sequential Optimization, and iFPO Equivalence.

Executes all four experiments in sequence and writes a consolidated
RESULTS.md summary to the results/ directory.

Usage
-----
    python main.py [--results-dir results]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


RESULTS_DIR = Path("results")


def _header(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_all(results_dir: str = "results") -> dict[str, bool]:
    """
    Run experiments 1–4 sequentially and collect pass/fail outcomes.

    Parameters
    ----------
    results_dir : str
        Directory for saving plots and per-experiment markdown files.

    Returns
    -------
    dict mapping experiment id to bool (True = passed).
    """
    os.makedirs(results_dir, exist_ok=True)
    outcomes: dict[str, bool] = {}

    # Exp 1 ─────────────────────────────────────────────────────────────────
    _header("Experiment 1: Bilateral PO = U_A = iFPO Verification")
    from exp.exp1_bilateral import run_exp1
    t0 = time.time()
    outcomes["exp1"] = bool(run_exp1(results_dir))
    print(f"  [Elapsed: {time.time()-t0:.1f}s]")

    # Exp 2 ─────────────────────────────────────────────────────────────────
    _header("Experiment 2: Combinatorial Enumeration d(A_1)=3, d(A_2)=13, d(A_3)=75")
    from exp.exp2_combinatorial import run_exp2
    t0 = time.time()
    outcomes["exp2"] = bool(run_exp2(results_dir))
    print(f"  [Elapsed: {time.time()-t0:.1f}s]")

    # Exp 3 ─────────────────────────────────────────────────────────────────
    _header("Experiment 3: Three-Agent ES Example — K*(A_2^(3)) = {(0,0),(a,a)}")
    from exp.exp3_es_example import run_exp3
    t0 = time.time()
    outcomes["exp3"] = bool(run_exp3(results_dir))
    print(f"  [Elapsed: {time.time()-t0:.1f}s]")

    # Exp 4 ─────────────────────────────────────────────────────────────────
    _header("Experiment 4: Multilateral Set-Relation Verification (n=2)")
    from exp.exp4_multilateral import run_exp4
    t0 = time.time()
    outcomes["exp4"] = bool(run_exp4(results_dir))
    print(f"  [Elapsed: {time.time()-t0:.1f}s]")

    return outcomes


def write_results_md(outcomes: dict[str, bool], results_dir: str) -> None:
    """Aggregate per-experiment markdown files into a single RESULTS.md."""
    overall = all(outcomes.values())
    lines = [
        "# RESULTS.md — Bilateral Computational Verification of Pareto Optimality\n\n",
        "## Summary\n\n",
        "| Experiment | Description | Status |\n",
        "|------------|-------------|--------|\n",
        f"| Exp 1 | Bilateral PO = U_A = iFPO | {'✅ PASS' if outcomes['exp1'] else '❌ FAIL'} |\n",
        f"| Exp 2 | Combinatorial: d(A_1)=3, d(A_2)=13, d(A_3)=75 | {'✅ PASS' if outcomes['exp2'] else '❌ FAIL'} |\n",
        f"| Exp 3 | Three-Agent ES: K*(A_2^(3))={{(0,0),(a,a)}} | {'✅ PASS' if outcomes['exp3'] else '❌ FAIL'} |\n",
        f"| Exp 4 | Multilateral set-relations (n=2) | {'✅ PASS' if outcomes['exp4'] else '❌ FAIL'} |\n\n",
        f"**Overall: {'ALL EXPERIMENTS PASSED ✅' if overall else 'SOME EXPERIMENTS FAILED ❌'}**\n\n",
        "---\n\n",
    ]

    # Append each per-experiment markdown
    for exp_id, fname in [
        ("exp1", "exp1_results.md"),
        ("exp2", "exp2_results.md"),
        ("exp3", "exp3_results.md"),
        ("exp4", "exp4_results.md"),
    ]:
        fpath = os.path.join(results_dir, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                lines.append(f.read())
            lines.append("\n---\n\n")

    out_path = os.path.join(results_dir, "RESULTS.md")
    with open(out_path, "w") as f:
        f.writelines(lines)
    print(f"\n  Results summary saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all experiments.")
    parser.add_argument(
        "--results-dir", default="results",
        help="Directory for output artifacts (default: results/).",
    )
    args = parser.parse_args()

    outcomes = run_all(args.results_dir)

    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    for exp_id, passed in outcomes.items():
        print(f"  {exp_id}: {'PASS ✓' if passed else 'FAIL ✗'}")
    overall = all(outcomes.values())
    print(f"\n  Overall: {'ALL PASS ✓' if overall else 'SOME FAILURES ✗'}")

    write_results_md(outcomes, args.results_dir)

    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
