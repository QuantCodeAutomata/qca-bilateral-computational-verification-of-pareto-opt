# Experiment 1 Results: Bilateral PO = U_A = iFPO

## Instance-A
- **Status**: PASS ✓
- Params: probs=[0.3, 0.5, 0.2], a=1.0, α₁=0.7, α₂=0.6, θ=0.3
- |PO|=1001, |U_A|=1001, |iFPO|=1001
- U_A ⊆ PO: True, PO ⊆ U_A: True
- PO = U_A: True, iFPO = U_A: True
- PO = iFPO: True
  - K*(({1}, {2})): 1 grid points
  - K*(({2}, {1})): 1 grid points
  - K*(({1,2})): 1001 grid points

## Instance-B
- **Status**: PASS ✓
- Params: probs=[0.4, 0.4, 0.2], a=2.0, α₁=0.8, α₂=0.7, θ=0.2
- |PO|=1001, |U_A|=1001, |iFPO|=1001
- U_A ⊆ PO: True, PO ⊆ U_A: True
- PO = U_A: True, iFPO = U_A: True
- PO = iFPO: True
  - K*(({1}, {2})): 1 grid points
  - K*(({2}, {1})): 1 grid points
  - K*(({1,2})): 1001 grid points

## Instance-C
- **Status**: PASS ✓
- Params: probs=[0.2, 0.6, 0.2], a=1.5, α₁=0.85, α₂=0.65, θ=0.5
- |PO|=1001, |U_A|=1001, |iFPO|=1001
- U_A ⊆ PO: True, PO ⊆ U_A: True
- PO = U_A: True, iFPO = U_A: True
- PO = iFPO: True
  - K*(({1}, {2})): 1 grid points
  - K*(({2}, {1})): 1 grid points
  - K*(({1,2})): 1001 grid points

## Overall: ALL PASS
