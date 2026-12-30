1. V(next state) = (1 - p)^2 V(state), 2,000 random h and p: largest relative miss 7.9e-15
2. V is positive just where all four eigenvalues have size 1 - p? Smallest eigenvalue of V against the critic's bounds 2p <= h <= (2 - p)^2 / (2 sqrt(1 - p))
   12000 pairs: positive outside the bounds 0, inside the bounds and not positive 0
3. K(h, q), q = 2 p / h at the start: |s_t| <= K prod(1 - p) |s_1| for every falling sequence of pulls. Beside it the largest seen with p = c / (t + 2c), c = 5 log10(t + 1), 200 starts
   q = 0.25:  0.01: 1.3 (1.3, least 0.78)  0.03: 1.3 (1.3, least 0.78)  0.1: 1.3 (1.3, least 0.78)  0.3: 1.5 (1.3, least 0.75)  0.6: 1.7 (1.5, least 0.68)  1.0: 2.2 (1.9, least 0.55)  1.5: 3.8 (3.2, least 0.35)  1.8: inf (23.3, least 0.32)
   q = 0.5:  0.01: 1.7 (1.7, least 0.59)  0.03: 1.8 (1.7, least 0.61)  0.1: 1.8 (1.7, least 0.59)  0.3: 2.0 (1.8, least 0.57)  0.6: 2.4 (1.9, least 0.54)  1.0: 3.2 (2.4, least 0.47)  1.5: 7.0 (4.5, least 0.32)  1.8: inf (14401.4, least 0.41)
   q = 0.75:  0.01: 2.7 (2.5, least 0.41)  0.03: 2.7 (2.5, least 0.42)  0.1: 2.8 (2.5, least 0.42)  0.3: 3.2 (2.6, least 0.41)  0.6: 3.8 (2.8, least 0.42)  1.0: 4.9 (3.4, least 0.33)  1.5: 7.9 (4.7, least 0.30)  1.8: inf (14559.2, least 0.39)
   q = 0.9:  0.01: 4.4 (3.5, least 0.34)  0.03: 4.4 (3.4, least 0.30)  0.1: 4.6 (3.4, least 0.32)  0.3: 5.3 (3.4, least 0.34)  0.6: 5.9 (3.7, least 0.30)  1.0: 5.6 (3.8, least 0.33)  1.5: 7.9 (4.6, least 0.23)  1.8: inf (14556.8, least 0.26)
4. A slide alone: passes until a sum R0 is gone that loses g a pass, over R0 / g. Foretold in the limit: (2c + 1) / (c + 1), and 2 for the growing constant
   c = 5: 1.750 1.819 1.831 1.833 1.833   (2c + 1) / (c + 1) = 1.833
   c = 23: 1.750 1.912 1.951 1.957 1.958   (2c + 1) / (c + 1) = 1.958
   c = log: 1.800 1.915 1.950 1.963 1.969   (2c + 1) / (c + 1) = 1.969 with c of the last pass
