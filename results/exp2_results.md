# Experiment 2 Results: Combinatorial Enumeration of A_n Classes

## n=1  (agent set N_1 = {1,...,2})
- **Target** d(A_1) = 3
- Recursion: 3  ✓
- Ordered Bell: 3  ✓
- Explicit enum: 3  ✓
- Structural validity: True, Bijection: True
- **Status**: PASS ✓

### Explicit listing for n=1
1. ({1}, {2})
2. ({2}, {1})
3. ({1,2})

## n=2  (agent set N_2 = {1,...,3})
- **Target** d(A_2) = 13
- Recursion: 13  ✓
- Ordered Bell: 13  ✓
- Explicit enum: 13  ✓
- Structural validity: True, Bijection: True
- **Status**: PASS ✓

### Explicit listing for n=2
1. ({1}, {2}, {3})
2. ({1}, {3}, {2})
3. ({1}, {2,3})
4. ({2}, {1}, {3})
5. ({2}, {3}, {1})
6. ({2}, {1,3})
7. ({3}, {1}, {2})
8. ({3}, {2}, {1})
9. ({3}, {1,2})
10. ({1,2}, {3})
11. ({1,3}, {2})
12. ({2,3}, {1})
13. ({1,2,3})

## n=3  (agent set N_3 = {1,...,4})
- **Target** d(A_3) = 75
- Recursion: 75  ✓
- Ordered Bell: 75  ✓
- Explicit enum: 75  ✓
- Structural validity: True, Bijection: True
- **Status**: PASS ✓

### Count summary for n=3: 75 ordered partitions

## Recursion Verification Table

| n | d(A_{n-1}) | Recursion formula | Result | Target | Match |
|---|------------|-------------------|--------|--------|-------|
| 1 | — | C(2,1)*d(A_0) + C(2,2)*d(A_-1) | 3 | 3 | ✓ |
| 2 | — | C(3,1)*d(A_1) + C(3,2)*d(A_0) + C(3,3)*d(A_-1) | 13 | 13 | ✓ |
| 3 | — | C(4,1)*d(A_2) + C(4,2)*d(A_1) + C(4,3)*d(A_0) + C(4,4)*d(A_-1) | 75 | 75 | ✓ |


## Overall: ALL PASS
