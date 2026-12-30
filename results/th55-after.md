Seen afterwards, no line hangs on it.

```
1. SECONDS. The reader left out cases where the plain pull never ran for 0.5 ms, that is, where it was quick
   left out: signal:seed=1100652 deal quiet 220 ladder 635; signal:seed=1102735+dup:1:0.25:1103568 deal quiet 28 ladder 1803; signal:seed=1106641 noise quiet 337 ladder 276; signal:seed=1106571 deal quiet 121 ladder 276; signal:seed=1106571 rare quiet 116 ladder 218; liars-dice:sides=2:dice=1-1:wild=0+mista deal quiet 26 ladder 608
   passes on the 78 cases it kept: 3.60 [1.69, 6.16]
   microseconds a pass and node, median of runs over 2 ms: {'pull': 0.0228, 'quiet': 0.024}
   seconds, all 84 cases, those 6 by the medians a node: 3.21 [1.38, 5.69]

2. WHO IS SLOW. Main cases at 1e-4
   quiet UC needs 200: 74 cases, kinds {'noise': 27, 'deal': 9, 'rare': 38}, quiet UC over ladder 4.12, medians quiet 1436, ladder 413, pull 8196
   only the ladder does: 10 cases, kinds {'noise': 2, 'deal': 5, 'rare': 3}, quiet UC over ladder 0.41, medians quiet 109, ladder 260, pull 142
   share of the ladder's passes spent on the first rung: median 60%, quarters 47% to 82%

3. ALL CASES, long or not, 1e-4 and 1e-5
   1e-4, ladder at once: quiet UC over it, main cases 2.76 [1.37, 4.96]; all 210: median 0.50, sum of passes 3.99, over 1.5 times slower in 54%
   1e-4, quiet UC for 100 passes, then the ladder from zero: quiet UC over it, main cases 2.08 [1.00, 4.01]; all 210: median 1.00, sum of passes 3.69, over 1.5 times slower in 15%
   1e-4, quiet UC for 200 passes, then the ladder from zero: quiet UC over it, main cases 1.77 [1.00, 3.10]; all 210: median 1.00, sum of passes 3.53, over 1.5 times slower in 8%
   1e-4, quiet UC for 400 passes, then the ladder from zero: quiet UC over it, main cases 1.25 [1.00, 2.45]; all 210: median 1.00, sum of passes 3.52, over 1.5 times slower in 1%
   1e-5, ladder at once: quiet UC over it, main cases 3.24 [2.26, 5.55]; all 210: median 0.56, sum of passes 4.72, over 1.5 times slower in 52%
   1e-5, quiet UC for 100 passes, then the ladder from zero: quiet UC over it, main cases 2.31 [1.47, 5.00]; all 210: median 1.00, sum of passes 4.52, over 1.5 times slower in 13%
   1e-5, quiet UC for 200 passes, then the ladder from zero: quiet UC over it, main cases 1.97 [1.05, 4.88]; all 210: median 1.00, sum of passes 4.31, over 1.5 times slower in 6%
   1e-5, quiet UC for 400 passes, then the ladder from zero: quiet UC over it, main cases 1.49 [1.00, 4.20]; all 210: median 1.00, sum of passes 4.10, over 1.5 times slower in 3%

4. TEN TIMES SMALLER, the same cases (S1's) for the others, the cap counted as 10,000
   ladder: median 1.28 of 100 there at 1e-4; quarters 1.15 to 1.39; never at 1e-5 1%
   ladder-half: median 1.21 of 100 there at 1e-4; quarters 1.03 to 1.48; never at 1e-5 1%
   jump: median 1.11 of 99 there at 1e-4; quarters 1.00 to 2.51; never at 1e-5 4%
   quiet: median 1.99 of 89 there at 1e-4; quarters 1.27 to 3.93; never at 1e-5 28%
   uc: median 1.62 of 91 there at 1e-4; quarters 1.22 to 3.98; never at 1e-5 31%
   pull: median 1.52 of 66 there at 1e-4; quarters 1.14 to 3.93; never at 1e-5 53%

5. STEPS OR ONE JUMP, 1e-4 and 1e-5: jump over ladder 1.00 [0.90, 1.00] ; over twice as slow in 14%, the ladder over twice as slow in 4%

6. THE MAIN LINE WITHOUT THE CHANCES (noise and rare card) 3.60 [1.58, 6.13]
```
