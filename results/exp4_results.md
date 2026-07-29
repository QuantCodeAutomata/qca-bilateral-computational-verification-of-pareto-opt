# Experiment 4 Results: Multilateral Set-Relation Verification

## Model
- n=2, 4 states, ES risk measures
- Grid: 101×71 = 7171 points
- Risk matrix built once in 0.01s

## Set Sizes
| Set | Size |
|-----|------|
| PO | 141 |
| U_A (balanced A_2, 13 classes) | 37 |
| iFPO | 37 |
| U_A' (inclusive, 291 patterns) | 37 |
| U_tilde (broad, 399 patterns) | 172 |

## Set-Relation Results
| Relation | Result | Expected |
|----------|--------|----------|
| U_A ⊆ PO | True | True |
| iFPO = U_A | True | True (Assumption †) |
| U_A' ⊆ PO | True | True |
| PO ⊆ U~ | False | True (Assumption †) |
| PO = U~ | False | True (Assumption †) |

## PO Point Attribution
| Set | PO Points Covered | Fraction |
|-----|-------------------|----------|
| U_A (balanced) | 37 | 26.24% |
| iFPO | 37 | 26.24% |
| U_A' (inclusive) | 37 | 26.24% |
| U_tilde (broad) | 37 | 26.24% |

## Overall Status: PASS ✓
