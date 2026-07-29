# AGENTS.md — Repository Knowledge Base

## Project Identity
- **Repo**: `qca-bilateral-computational-verification-of-pareto-opt`
- **Purpose**: Computational verification of Pareto optimality, balanced sequential optimization (K*), and Inclusive & Fair Pareto Optimality (iFPO) in one-period insurance risk-sharing models.
- **No empirical data**: All experiments use synthetic finite-state probability spaces.

## Architecture Overview

### `src/` — Core Library
| File | Responsibility |
|------|---------------|
| `model.py` | `FiniteStateModel`, `ExpectedShortfall`, `ExpectedValuePremium`, scenario payoff tables |
| `feasible.py` | Grid-based feasible set over `[0,a]×[0,b]`; indemnity constraints |
| `combinatorics.py` | `enumerate_ordered_partitions`, `enumerate_An`, `d_An_recursion`; `partition_to_str` |
| `optimizer.py` | `weighted_argmin K(λ;C)`, `compute_K_star(Λ, feasible)`, `compute_all_K_star` |
| `pareto.py` | `is_pareto_dominated`, `pareto_optimal_set` |
| `ifpo.py` | `compute_iFPO` via Definition 4.4 ordered-partition procedure |

### `exp/` — Experiments
| File | Theorem |
|------|---------|
| `exp1_bilateral.py` | `PO = ∪_{Λ∈A_1} K*(Λ) = iFPO` for n=1 (three parameter instances) |
| `exp2_combinatorial.py` | `d(A_n)` recursion matches ordered-partition counts for n=1,2,3 |
| `exp3_es_example.py` | Section-5 ES example; `K*(A_2^(3)) = {(0,0),(a,a)}`; `tilde_λ = 19/44` |
| `exp4_multilateral.py` | `U_A ⊆ PO`, `iFPO = U_A`, `U_A' ⊆ PO` for n=2 |

## Key Design Decisions

### Expected Shortfall Convention
- `ES_alpha(Z)` with **alpha = confidence level** (e.g., 0.95 = focus on worst 5%).
- Implemented directly on sorted scenario values via:
  ```
  tail_weight = sum of prob_k * max(0, min(F_k,1) - max(F_{k-1},alpha)) / (1-alpha)
  ```
- No external library used; handles atoms at VaR threshold exactly.

### Set-Valued Argmin
- Argmin sets are lists of decision tuples, never collapsed to a single point.
- Ties are preserved by comparing objective values with tolerance `tol=1e-8`.

### Balanced Sequential Matrix Class A_n
- Indexed by **ordered set partitions** of `{1,...,n+1}`.
- `d(A_n)` recursion: `d(A_n) = Σ_{k=1}^{n+1} C(n+1,k) * d(A_{n-k})`, boundary `d(A_{-1})=d(A_0)=1`.
- Counts: `d(A_1)=3`, `d(A_2)=13`, `d(A_3)=75` (= ordered Bell / Fubini numbers for |N_n|).

### Class A_2^(3) Identification (Exp 3)
- Found dynamically via `partition_to_str` match for `'({1,3}, {2})'`.
- This corresponds to ordered partition `({1,3},{2})`: agents 1 & 3 (insurer) in stage 1, agent 2 in stage 2.
- First-stage weight parameter `lambda_1` governs the convex combination of `rho_1` and `rho_3`.
- Threshold `tilde_lambda = 19/44 ≈ 0.4318`.

### iFPO Computation (Definition 4.4)
- Iterates over all ordered set partitions of `N_n`.
- For each partition `(N_1,...,N_m)`: minimize group-weighted risk for `N_1`, then apply successive Pareto checks between accumulated group `H_{l-1}` and new group `N_l`.
- Union of all terminal sets = iFPO.

## Test Suite
- **172 tests** across 6 test files; all pass in ~0.58 s.
- `tests/test_combinatorics.py`: recursion counts, bijection, structural constraints.
- `tests/test_experiments.py`: integration tests reproducing published theorem outcomes.

## Known Gotchas
- `compute_all_K_star` returns a **4-tuple**: `(union_set, per_class_dict, partition_list, support_patterns)`.
- Exp3's class index must be located by `partition_to_str` match, not hardcoded integer index (the class ordering depends on the `enumerate_An` iteration order which is partition-dependent).
- ES with `alpha` close to 1 and small probability atoms: use exact cumulative-probability arithmetic, not floating-point sorting.

## Results Summary
| Exp | Key Metric | Value | Status |
|-----|-----------|-------|--------|
| 1 | PO = U_A = iFPO (3 instances) | All 3 PASS | ✓ |
| 2 | d(A_1), d(A_2), d(A_3) | 3, 13, 75 | ✓ |
| 3 | K*(A_2^(3)) | {(0,0),(a,a)} | ✓ |
| 3 | tilde_lambda | 19/44 ≈ 0.4318 | ✓ |
| 4 | U_A ⊆ PO, iFPO = U_A, U_A' ⊆ PO | All PASS | ✓ |
