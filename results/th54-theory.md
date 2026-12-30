1. V(next state) = (1 - p)^2 V(state), 2,000 random h and p: largest relative miss 7.9e-15
2. V is positive just where all four eigenvalues have size 1 - p? Smallest eigenvalue of V against the critic's bounds 2p <= h <= (2 - p)^2 / (2 sqrt(1 - p))
   12000 pairs: positive outside the bounds 0, inside the bounds and not positive 0
3. K(h, q), q = 2 p / h at the start: |s_t| <= K prod(1 - p) |s_1| for every falling sequence of pulls (a grid of pulls, upper bound only). Beside it the largest seen with
   p = 23 / (t + 46) from the very pull p = q h / 2 on, 200 starts. '-': p over 1/2, outside theorem 3. 'edge': condition (i) fails at that pull
   q = 0.25:  0.01: 1.3 (1.3, least 0.78)  0.03: 1.3 (1.3, least 0.78)  0.1: 1.3 (1.3, least 0.78)  0.3: 1.5 (1.3, least 0.75)  0.6: 1.7 (1.5, least 0.68)  1.0: 2.2 (1.9, least 0.53)  1.5: 3.9 (3.3, least 0.34)  1.8: edge
   q = 0.5:  0.01: 1.7 (1.7, least 0.59)  0.03: 1.8 (1.7, least 0.58)  0.1: 1.8 (1.7, least 0.60)  0.3: 2.0 (1.8, least 0.57)  0.6: 2.4 (2.0, least 0.54)  1.0: 3.2 (2.5, least 0.45)  1.5: 7.8 (5.2, least 0.30)  1.8: edge
   q = 0.75:  0.01: 2.7 (2.5, least 0.42)  0.03: 2.7 (2.5, least 0.42)  0.1: 2.8 (2.5, least 0.40)  0.3: 3.2 (2.7, least 0.42)  0.6: 3.9 (3.1, least 0.38)  1.0: 5.6 (4.1, least 0.36)  1.5: -  1.8: -
   q = 0.9:  0.01: 4.4 (3.5, least 0.29)  0.03: 4.4 (3.5, least 0.29)  0.1: 4.6 (3.6, least 0.37)  0.3: 5.3 (3.9, least 0.28)  0.6: 6.7 (4.6, least 0.24)  1.0: 10.3 (6.4, least 0.27)  1.5: -  1.8: -
4. A slide alone: passes until a sum R0 is gone that loses g a pass, over R0 / g. Foretold in the limit: (2c + 1) / (c + 1), and 2 for the growing constant
   c = 5: 1.750 1.819 1.831 1.833 1.833   (2c + 1) / (c + 1) = 1.833
   c = 23: 1.750 1.912 1.951 1.957 1.958   (2c + 1) / (c + 1) = 1.958
   c = log: 1.800 1.915 1.950 1.963 1.969   (2c + 1) / (c + 1) = 1.969 with c of the last pass
