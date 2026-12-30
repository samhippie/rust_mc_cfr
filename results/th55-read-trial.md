```
45 cases on 15 trees. Either the ladder (paid) or quiet UC needs 200 passes: 16 cases on 9 trees at 1e-4, 19 on 11 at 1e-5
  1e-4: medians, passes: ladder 450 (never 0), ladder-half 450 (never 0), jump 542 (never 2), quiet 1262 (never 3), uc 1228 (never 2), pull 9475 (never 6)
  1e-5: medians, passes: ladder 512 (never 0), ladder-half 450 (never 1), jump 287 (never 4), quiet 6112 (never 8), uc 5280 (never 8), pull 10000 (never 14)

MAIN LINE, 1e-4: quiet UC's passes over the ladder's 3.44 [1.12, 9.34]; of 14 cases that UC or quiet UC solves the ladder misses 0.0%: MORE TREES NEEDED
  by kind: noise 5.78 [1.31, 10.14] (7 cases, 7 trees); deal 3.46 [3.46, 3.46] (1 cases, 1 trees); rare 3.01 [0.79, 14.26] (8 cases, 8 trees) - band not above 1, a yes does not hold for it
  by group: small 3.01 (8); large 4.62 (8)
  by family: signal 2.36 (6); leduc 3.44 (2); liars-dice 3.46 (5); goofspiel 9.34 (3)
  slower than quiet UC in 25%, over 1.5 times slower in 12%. At 1e-5: 4.54 [2.10, 19.53]. UC over the ladder: 1e-4 2.80 [1.26, 9.81], 1e-5 2.86 [0.79, 14.05]
  the other 29 cases (both under 200): quiet UC over the ladder 0.40, medians 7 and 30 passes

S1, the ladder at 1e-5 over 1e-4: 1.27 [1.16, 1.50], 19 cases: UNDECIDED   (plain pull where it came at both: 5.64)
S2, half prediction's ladder over the pull's: 0.97 [0.87, 1.00]: HOLDS
S3, one magnification and a jump misses 6 of 35, the ladder 0; difference of the shares 0.171 [0.000, 0.360]: UNDECIDED
S4 noise and chances, plain pull told from ten times the change: miss 1.09 [1.02, 1.61], 11 long ones that came, over 1.5 in 27%; 2 never came, told so in 100%: TOO FEW
S4 rare card, plain pull told from ten times the change: miss 1.38 [1.05, 2.60], 16 long ones that came, over 1.5 in 38%; 4 never came, told so in 100%: UNDECIDED
S5, the main line in seconds of the lab's program: 3.83 [1.31, 10.68], 16 cases: UNDECIDED. A pass of quiet UC over one of the pull: 1.16
S6, no free look (four passes a look, known only at an own look): 1.86 [0.69, 5.00]: UNDECIDED. The ladder was there before its last rung in 38% of the cases
S7, rare card, new places not known over known: 1.00 [1.00, 1.00], 18 cases, never 0 against 0, the same in 83%: HOLDS
```
