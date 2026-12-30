```
210 cases on 70 trees. Either the ladder (paid) or quiet UC needs 200 passes: 84 cases on 43 trees at 1e-4, 97 on 48 at 1e-5
  1e-4: medians, passes: ladder 381 (never 0), ladder-half 430 (never 0), jump 364 (never 1), quiet 816 (never 11), uc 988 (never 9), pull 5570 (never 33)
  1e-5: medians, passes: ladder 397 (never 1), ladder-half 489 (never 1), jump 397 (never 4), quiet 1565 (never 36), uc 2095 (never 37), pull 10000 (never 67)

MAIN LINE, 1e-4: quiet UC's passes over the ladder's 2.76 [1.40, 4.96]; of 77 cases that UC or quiet UC solves the ladder misses 0.0%: UNDECIDED
  by kind: noise 4.51 [1.95, 7.34] (29 cases, 29 trees); deal 0.95 [0.53, 7.73] (14 cases, 14 trees) - band not above 1, a yes does not hold for it; rare 2.48 [1.34, 6.13] (41 cases, 41 trees)
  by group: small 2.68 (71); large 2.84 (13)
  by family: signal 2.48 (29); duel 0.38 (3); leduc 1.37 (18); liars-dice 3.93 (26); goofspiel 10.93 (8)
  slower than quiet UC in 32%, over 1.5 times slower in 21%. At 1e-5: 3.24 [2.29, 5.55]. UC over the ladder: 1e-4 3.08 [1.55, 5.27], 1e-5 3.09 [1.65, 5.55]
  the other 126 cases (both under 200): quiet UC over the ladder 0.33, medians 7 and 31 passes

S1, the ladder at 1e-5 over 1e-4: 1.28 [1.19, 1.33], 100 cases: HOLDS   (plain pull where it came at both: 1.12)
S2, half prediction's ladder over the pull's: 1.00 [0.92, 1.05]: HOLDS
S3, one magnification and a jump misses 5 of 181, the ladder 1; difference of the shares 0.022 [0.005, 0.044]: HOLDS
S4 noise and chances, plain pull told from ten times the change: miss 1.11 [1.06, 1.16], 48 long ones that came, over 1.5 in 21%; 16 never came, told so in 100%: HOLDS
S4 rare card, plain pull told from ten times the change: miss 1.21 [1.11, 1.49], 75 long ones that came, over 1.5 in 39%; 18 never came, told so in 100%: UNDECIDED
S5, the main line in seconds of the lab's program: 4.09 [1.89, 6.48], 78 cases: HOLDS. A pass of quiet UC over one of the pull: 1.12
S6, no free look (four passes a look, known only at an own look): 1.56 [0.78, 3.41]: UNDECIDED. The ladder was there before its last rung in 23% of the cases
S7, rare card, new places not known over known: 1.00 [1.00, 1.00], 87 cases, never 0 against 1, the same in 77%: HOLDS
```
