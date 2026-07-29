# Bilateral Computational Verification of Pareto Optimality, Sequential Optimization, and iFPO

A self-contained Python research repository implementing and verifying the computational framework
for **Inclusive and Fair Pareto Optimality (iFPO)** in one-period centralized insurance risk-sharing
models. All four experiments use finite-state synthetic model primitives — no empirical market data.

## Research Context

This repository reproduces and computationally verifies four theorems from the paper on balanced
sequential risk-sharing optimization:

1. **Exp 1** — Bilateral theorem: `PO = ∪_{Λ∈A_1} K*(Λ) = iFPO` under Assumption (†)
2. **Exp 2** — Combinatorial counts: `d(A_1)=3`, `d(A_2)=13`, `d(A_3)=75` via recursion and bijection with ordered set partitions
3. **Exp 3** — Section 5 exact replication: `K*(A_2^(3)) = {(0,0),(a,a)}` in the three-agent ES example
4. **Exp 4** — Multilateral inclusions: `U_A ⊆ PO`, `iFPO = U_A`, `U_A' ⊆ PO` for n=2

## Repository Structure

```
.
├── data/                    # Placeholder (no empirical data required)
├── src/
│   ├── model.py             # Finite-state model: losses, premiums, risk measures (ES)
│   ├── feasible.py          # Feasible ceding decision grids and parameterisation
│   ├── combinatorics.py     # Ordered partitions, A_n / A_n' / tilde_A_n enumeration
│   ├── optimizer.py         # Weighted argmin K(λ;C) and recursive K*(Λ)
│   ├── pareto.py            # Classical Pareto dominance and PO set
│   └── ifpo.py              # Inclusive and Fair Pareto Optimality (Definition 4.4)
├── exp/
│   ├── exp1_bilateral.py    # Bilateral PO = U_A = iFPO (three instances)
│   ├── exp2_combinatorial.py# Combinatorial count verification d(A_n)
│   ├── exp3_es_example.py   # Three-agent ES example K*(A_2^(3)) = {(0,0),(a,a)}
│   └── exp4_multilateral.py # Multilateral set-relation verification (n=2)
├── tests/
│   ├── test_model.py
│   ├── test_combinatorics.py
│   ├── test_optimizer.py
│   ├── test_pareto.py
│   ├── test_ifpo.py
│   └── test_experiments.py
├── results/
│   ├── RESULTS.md           # Consolidated experiment summary and metrics
│   ├── exp1_instance_*.png
│   ├── exp2_counts.png
│   ├── exp3_risk_surfaces.png
│   ├── exp3_K_star_all_classes.png
│   ├── exp4_set_relations.png
│   └── exp4_risk_space.png
├── main.py                  # Run all four experiments sequentially
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

Run all four experiments:
```bash
python main.py
```

Or individually:
```bash
python exp/exp1_bilateral.py
python exp/exp2_combinatorial.py
python exp/exp3_es_example.py
python exp/exp4_multilateral.py
```

## Running Tests

```bash
python -m pytest tests/ -v
```

All 172 tests pass.

## Key Results

| Experiment | Verification Target | Status |
|------------|---------------------|--------|
| 1 | Bilateral `PO = U_A = iFPO` (3 instances) | **ALL PASS ✓** |
| 2 | `d(A_1)=3, d(A_2)=13, d(A_3)=75`; bijection | **ALL PASS ✓** |
| 3 | `K*(A_2^(3)) = {(0,0),(a,a)}`; `tilde_λ = 19/44` | **PASS ✓** |
| 4 | `U_A ⊆ PO`; `iFPO = U_A`; `U_A' ⊆ PO` (n=2) | **PASS ✓** |

See [`results/RESULTS.md`](results/RESULTS.md) for full metrics and discussion.

## Model Summary

- **Agents**: Policyholder(s) + single insurer
- **Probability space**: Finite state space (exact arithmetic)
- **Risk measures**: Expected Shortfall (CVaR) — implemented directly on scenario tables
- **Premium principle**: Expected-value premium with loading θ
- **Feasible ceding set**: Scalar or vector indemnity decisions in [0, loss_max]
- **Assumption (†)**: Semi-linear pricing + convex risk measures + convex feasible set

## Implementation Notes

- Expected Shortfall computed directly on finite distributions (no external library needed).
- Argmin sets are preserved exactly (set-valued); ties are never collapsed to a single optimizer.
- Combinatorial enumeration uses `itertools` for ordered partitions and a recursive Bell-number formula.
- `cvxpy` is available for convex subproblems but not required for the piecewise-linear ES model.
