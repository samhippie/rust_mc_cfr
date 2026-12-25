# Topic 49: easing off at the end of training, in tables

Made by `python experiments/t49_tables.py fresh`; the words are explained at the top of that script, the plan is topic 49 in claude-scratch. Fresh games: draws 231 to 310 of topic 44's chain games. Used games: draws 1 to 12, at six stages 1 to 6.

Each number is an effect: NashConv of an eased branch over that of `keep`. Above 1 easing hurts. In brackets the 90% band over the draws.

## The old lines, over all 80 games

| | What | Holds | Against | Fresh draws | Verdict | By the line alone | Used draws |
|---|---|---|---|---|---|---|---|
| **P1** | Two stages, 100 traversals, `pull+share` | at least 1.5 | at most 1.1 | 0.27 (0.17 to 0.43), 80 draws | **against** | against | 0.66 (0.28 to 1.31), 12 draws |
| **P2** | The same over the effect with exact values | at least 1.5 | at most 1.1 | 3.80 (2.99 to 4.92), 80 draws | **none, as P1 doesn't hold (by line and band: holds)** | holds | 4.39 (2.45 to 8.26), 12 draws |
| **P3** | The same over the effect at six stages, 100 and 1,600 | at least 1.5 in both | at most 1.1 in both | 100: 0.62 (0.49 to 0.76), 80 draws; 1,600: 0.66 (0.54 to 0.81), 80 draws | **none, as P1 doesn't hold (by line and band: against)** | against | 100: 0.39 (0.12 to 1.13), 6 draws; 1,600: 0.56 (0.20 to 1.41), 6 draws |
| **P4** | `pull` alone and `share` alone, parts of ln(`pull+share`) | one at least 0.75, the other at most 0.25 | both at least 0.4 | 0.89 and 0.43; `pull` over `share` 0.55 (0.42 to 0.70); 80 draws | **none, as P1 doesn't hold (by line and band: against)** | against | 0.89 and 0.70; `pull` over `share` 0.92 (0.61 to 1.30); 12 draws |

By the plan P2 to P4 get no verdict unless P1 holds.

## The new lines, by group

Luck-bound: averaging gains much (gauge at least 2). Pull-bound: averaging gains nothing (at most 1.5).

| | What | Holds | Against | Fresh draws | Verdict | By the line alone | Used draws |
|---|---|---|---|---|---|---|---|
| **P1a** | Luck-bound, two stages, 100: `pull+share` | at least 1.25 | at most 1.1 | 1.24 (1.10 to 1.38), 51 draws | **undecided** | between | 1.52 (1.27 to 1.80), 8 draws |
| **P1b** | Pull-bound, the same | at most 0.67 | at least 0.9 | 0.03 (0.01 to 0.06), 32 draws | **holds** | holds | 0.13 (0.03 to 0.52), 4 draws |
| **P2** | Luck-bound: the effect at 100 over the one with exact values | at least 1.5 | at most 1.1 | 7.09 (5.36 to 9.29), 51 draws | **holds** | holds | 8.44 (4.68 to 16.11), 8 draws |
| **P3** | Luck-bound at both lengths: two stages over six, 100 and 1,600 | at least 1.25 in both | at most 1.1 in both | 100: 0.93 (0.84 to 1.03), 46 draws; 1,600: 0.88 (0.78 to 0.97), 39 draws | **against** | against | 100: 1.05 (0.86 to 1.27), 3 draws; 1,600: 1.17 (0.95 to 1.43), 3 draws |
| **P4** | Luck-bound: `pull` and `share`, parts of ln(`pull+share`) | one at least 0.75, the other at most 0.25 | both at least 0.4 | 0.91 and -0.02; `pull` over `share` 1.22 (1.10 to 1.35); 51 draws | **holds** | holds | 0.85 and 0.11; `pull` over `share` 1.36 (1.11 to 1.65); 8 draws |
| **P5** | Luck-bound: `pull+step` | at most 1.05 | at least 1.15 | 1.23 (1.13 to 1.34), 51 draws | **against** | against | 1.32 (1.11 to 1.57), 8 draws |

## Everything else: no verdicts

## Which games are in which group

A run is sorted by the draw's other seed. "Both runs": draws with both runs in the group.

| Cell | Luck-bound: runs, draws, both runs | Pull-bound: runs, draws, both runs | Neither: runs, draws | Draws with runs in different groups | of these pull- and luck-bound | Gauge: quarter, median, three quarters of the runs |
|---|---|---|---|---|---|---|
| B, two stages, 100 | 96, 51, 45 | 56, 32, 24 | 8, 8 | 11 | 3 | 1.02, 3.36, 8.03 |
| B, two stages, 10,000 | 55, 31, 24 | 94, 50, 44 | 11, 9 | 10 | 3 | 1.00, 1.15, 3.81 |
| B, six stages, 100 | 98, 52, 46 | 55, 30, 25 | 7, 7 | 9 | 2 | 1.02, 2.66, 4.11 |
| B, six stages, 1,600 | 83, 42, 41 | 64, 33, 31 | 13, 8 | 3 | 0 | 1.00, 2.11, 4.60 |
| A, two stages, 100 | 33, 20, 13 | 117, 61, 56 | 10, 9 | 10 | 2 | 1.00, 1.03, 1.66 |
| A, two stages, 10,000 | 1, 1, 0 | 151, 77, 74 | 8, 6 | 4 | 0 | 0.99, 1.00, 1.02 |

## Effects by group, averaged policy

Branch over `keep`, geometric mean over the draws (90% band). Below 1 easing helps. Spread: standard deviation between draws of ln(effect of `pull+share`).

| Cell | Group | Draws | `pull` | `share` | `pull+share` | `pull+step` | Spread |
|---|---|---|---|---|---|---|---|
| B, two stages, 100 | luck-bound | 51 | 1.22 (1.09 to 1.35) | 1.00 (0.93 to 1.06) | **1.24** (1.10 to 1.38) | 1.23 (1.13 to 1.34) | 0.51 |
| B, two stages, 100 | pull-bound | 32 | 0.04 (0.02 to 0.08) | 0.26 (0.19 to 0.35) | **0.03** (0.01 to 0.06) | 0.13 (0.09 to 0.20) | 2.66 |
| B, two stages, 100 | all | 80 | 0.31 (0.21 to 0.47) | 0.57 (0.48 to 0.68) | **0.27** (0.17 to 0.43) | 0.50 (0.38 to 0.66) | 2.53 |
| B, two stages, 10,000 | luck-bound | 31 | 0.80 (0.69 to 0.94) | 0.81 (0.73 to 0.89) | **0.92** (0.77 to 1.10) | 0.96 (0.89 to 1.04) | 0.62 |
| B, two stages, 10,000 | pull-bound | 50 | 0.07 (0.04 to 0.11) | 0.28 (0.24 to 0.33) | **0.06** (0.03 to 0.10) | 0.19 (0.14 to 0.26) | 2.30 |
| B, two stages, 10,000 | all | 80 | 0.18 (0.12 to 0.25) | 0.42 (0.36 to 0.48) | **0.17** (0.11 to 0.25) | 0.36 (0.28 to 0.45) | 2.29 |
| B, six stages, 100 | luck-bound | 52 | 1.21 (1.11 to 1.31) | 1.01 (0.95 to 1.07) | **1.25** (1.13 to 1.37) | 1.22 (1.14 to 1.30) | 0.41 |
| B, six stages, 100 | pull-bound | 30 | 0.12 (0.08 to 0.19) | 0.33 (0.26 to 0.41) | **0.07** (0.04 to 0.13) | 0.30 (0.23 to 0.39) | 1.80 |
| B, six stages, 100 | all | 80 | 0.52 (0.40 to 0.68) | 0.66 (0.58 to 0.76) | **0.44** (0.32 to 0.61) | 0.73 (0.62 to 0.85) | 1.79 |
| B, six stages, 1,600 | luck-bound | 42 | 1.23 (1.09 to 1.38) | 1.11 (1.02 to 1.20) | **1.37** (1.20 to 1.54) | 1.25 (1.15 to 1.34) | 0.50 |
| B, six stages, 1,600 | pull-bound | 33 | 0.12 (0.08 to 0.18) | 0.34 (0.27 to 0.42) | **0.08** (0.05 to 0.13) | 0.30 (0.24 to 0.38) | 1.71 |
| B, six stages, 1,600 | all | 80 | 0.46 (0.35 to 0.59) | 0.67 (0.58 to 0.78) | **0.41** (0.29 to 0.56) | 0.68 (0.58 to 0.80) | 1.81 |
| A, two stages, 100 | luck-bound | 20 | 1.05 (0.93 to 1.17) | 0.93 (0.86 to 1.00) | **1.17** (1.07 to 1.28) | 1.09 (1.01 to 1.19) | 0.25 |
| A, two stages, 100 | pull-bound | 61 | 0.31 (0.24 to 0.38) | 0.53 (0.46 to 0.61) | **0.26** (0.19 to 0.35) | 0.50 (0.44 to 0.57) | 1.50 |
| A, two stages, 100 | all | 80 | 0.41 (0.34 to 0.49) | 0.60 (0.53 to 0.67) | **0.37** (0.28 to 0.47) | 0.61 (0.54 to 0.68) | 1.44 |
| A, two stages, 10,000 | pull-bound | 77 | 0.28 (0.24 to 0.33) | 0.51 (0.46 to 0.57) | **0.26** (0.21 to 0.34) | 0.49 (0.45 to 0.54) | 1.32 |
| A, two stages, 10,000 | all | 80 | 0.28 (0.24 to 0.33) | 0.52 (0.47 to 0.58) | **0.27** (0.21 to 0.34) | 0.50 (0.46 to 0.55) | 1.30 |
| B, two stages, exact | all | 80 | 0.10 (0.08 to 0.14) | 0.30 (0.27 to 0.35) | **0.07** (0.05 to 0.10) | 0.25 (0.20 to 0.30) | 1.94 |
| B, six stages, exact | all | 80 | 0.26 (0.21 to 0.32) | 0.57 (0.50 to 0.65) | **0.27** (0.20 to 0.36) | 0.49 (0.43 to 0.55) | 1.58 |
| A, two stages, exact | all | 80 | 0.26 (0.22 to 0.31) | 0.51 (0.46 to 0.57) | **0.25** (0.20 to 0.32) | 0.48 (0.44 to 0.52) | 1.29 |

## Effects by group, last policy

Branch over `keep`, geometric mean over the draws (90% band). Below 1 easing helps. Spread: standard deviation between draws of ln(effect of `pull+share`).

| Cell | Group | Draws | `pull` | `share` | `pull+share` | `pull+step` | Spread |
|---|---|---|---|---|---|---|---|
| B, two stages, 100 | luck-bound | 51 | 1.83 (1.60 to 2.07) | 1.02 (0.96 to 1.09) | **1.76** (1.50 to 2.03) | 0.64 (0.57 to 0.73) | 0.66 |
| B, two stages, 100 | pull-bound | 32 | 0.00 (0.00 to 0.01) | 0.22 (0.17 to 0.30) | **0.00** (0.00 to 0.00) | 0.05 (0.02 to 0.09) | 6.54 |
| B, two stages, 100 | all | 80 | 0.10 (0.04 to 0.24) | 0.56 (0.46 to 0.67) | **0.06** (0.02 to 0.17) | 0.22 (0.15 to 0.31) | 5.94 |
| B, two stages, 10,000 | luck-bound | 31 | 2.25 (2.08 to 2.46) | 1.09 (1.01 to 1.19) | **2.31** (2.09 to 2.56) | 0.64 (0.57 to 0.73) | 0.34 |
| B, two stages, 10,000 | pull-bound | 50 | 0.01 (0.00 to 0.04) | 0.33 (0.26 to 0.42) | **0.01** (0.00 to 0.03) | 0.11 (0.07 to 0.18) | 6.62 |
| B, two stages, 10,000 | all | 80 | 0.08 (0.03 to 0.22) | 0.51 (0.43 to 0.62) | **0.06** (0.02 to 0.18) | 0.21 (0.15 to 0.30) | 5.94 |
| B, six stages, 100 | luck-bound | 52 | 1.47 (1.32 to 1.61) | 1.00 (0.96 to 1.03) | **1.51** (1.34 to 1.67) | 0.63 (0.59 to 0.67) | 0.49 |
| B, six stages, 100 | pull-bound | 30 | 0.04 (0.02 to 0.09) | 0.29 (0.23 to 0.37) | **0.02** (0.01 to 0.04) | 0.19 (0.13 to 0.26) | 3.39 |
| B, six stages, 100 | all | 80 | 0.39 (0.25 to 0.60) | 0.63 (0.55 to 0.73) | **0.28** (0.16 to 0.49) | 0.40 (0.34 to 0.47) | 3.04 |
| B, six stages, 1,600 | luck-bound | 42 | 2.07 (1.94 to 2.20) | 1.11 (1.05 to 1.17) | **2.08** (1.95 to 2.22) | 0.63 (0.58 to 0.69) | 0.26 |
| B, six stages, 1,600 | pull-bound | 33 | 0.05 (0.02 to 0.12) | 0.32 (0.25 to 0.41) | **0.02** (0.01 to 0.06) | 0.21 (0.16 to 0.29) | 3.48 |
| B, six stages, 1,600 | all | 80 | 0.46 (0.28 to 0.72) | 0.67 (0.57 to 0.78) | **0.33** (0.18 to 0.58) | 0.41 (0.34 to 0.48) | 3.14 |
| A, two stages, 100 | luck-bound | 20 | 1.99 (1.80 to 2.21) | 1.02 (0.95 to 1.12) | **2.16** (1.98 to 2.39) | 0.69 (0.61 to 0.78) | 0.26 |
| A, two stages, 100 | pull-bound | 61 | 0.27 (0.18 to 0.39) | 0.52 (0.45 to 0.60) | **0.19** (0.11 to 0.32) | 0.41 (0.35 to 0.48) | 2.48 |
| A, two stages, 100 | all | 80 | 0.43 (0.30 to 0.59) | 0.61 (0.53 to 0.69) | **0.34** (0.21 to 0.52) | 0.46 (0.41 to 0.53) | 2.39 |
| A, two stages, 10,000 | pull-bound | 77 | 0.24 (0.18 to 0.33) | 0.51 (0.45 to 0.58) | **0.21** (0.14 to 0.31) | 0.43 (0.38 to 0.48) | 2.18 |
| A, two stages, 10,000 | all | 80 | 0.26 (0.20 to 0.35) | 0.53 (0.47 to 0.60) | **0.23** (0.15 to 0.33) | 0.44 (0.39 to 0.49) | 2.18 |
| B, two stages, exact | all | 80 | 0.02 (0.01 to 0.05) | 0.28 (0.24 to 0.32) | **0.01** (0.01 to 0.03) | 0.19 (0.13 to 0.26) | 5.14 |
| B, six stages, exact | all | 80 | 0.16 (0.11 to 0.23) | 0.54 (0.47 to 0.63) | **0.15** (0.09 to 0.24) | 0.45 (0.37 to 0.54) | 2.76 |
| A, two stages, exact | all | 80 | 0.18 (0.14 to 0.23) | 0.49 (0.44 to 0.55) | **0.16** (0.11 to 0.22) | 0.43 (0.38 to 0.48) | 2.00 |

35 readings of last policies are below 1e-15 (draws 301), which is rounding; those below 1e-17 count as 1e-17. They only matter in this table.

Exact values for the draws that are luck-bound at 100 traversals, two stages, base B (P2's pairs): `pull` 0.24 (0.22 to 0.26), `share` 0.39 (0.34 to 0.45), `pull+share` 0.17 (0.14 to 0.23), `pull+step` 0.42 (0.38 to 0.47).

## How large the errors are, and the gap between the two actions

NashConv of `keep` over the payoff range (score, geometric mean). Gap: the difference between the two actions' values, payoffs times 2 / range, both playing the final average of `keep`, weighted by how often a place is reached; mean over the draws, all stages and stage by stage.

| Cell | NashConv: all | Luck-bound | Pull-bound | Gap: all stages | Stage by stage |
|---|---|---|---|---|---|
| B, two stages, 100 | 0.00065 | 0.00219 | 0.00009 | 0.169 | 0.156, 0.182 |
| B, two stages, 10,000 | 0.00027 | 0.00066 | 0.00015 | 0.168 | 0.156, 0.181 |
| B, six stages, 100 | 0.00442 | 0.00943 | 0.00110 | 0.055 | 0.048, 0.050, 0.053, 0.055, 0.059, 0.065 |
| B, six stages, 1,600 | 0.00220 | 0.00388 | 0.00106 | 0.054 | 0.048, 0.050, 0.052, 0.054, 0.056, 0.062 |
| A, two stages, 100 | 0.00291 | 0.00608 | 0.00228 | 0.171 | 0.160, 0.183 |
| A, two stages, 10,000 | 0.00223 | 0.00222 | 0.00221 | 0.170 | 0.159, 0.181 |
| B, two stages, exact | 0.00024 | – | – | 0.168 | 0.156, 0.180 |
| B, six stages, exact | 0.00150 | – | – | 0.053 | 0.048, 0.050, 0.052, 0.054, 0.056, 0.061 |
| A, two stages, exact | 0.00221 | – | – | 0.170 | 0.159, 0.181 |

## Exploring: which trait puts a game into its group?

Two stages, base B, 100 traversals. The words are explained in t49_traits.py. Rank correlation with ln(gauge), mean of both seeds, 90% band over the draws. "Sorted": the chance that the trait is larger in a luck-bound draw than in a pull-bound one (0.5: no use; 0 or 1: perfect), for draws with both runs in the same group. Threshold: the best one on the fresh draws, and how many draws it puts into the right group there and, unchanged, on the used ones.

| Trait | Rank correlation, fresh | Used | Sorted, fresh | Sorted, used | Luck-bound if | Right, fresh | Right, used | Median: luck-bound, pull-bound |
|---|---|---|---|---|---|---|---|---|
| mix_reached | +0.84 (+0.77 to +0.88) | +0.82 (+0.50 to +0.97) | 1.00 | 1.00 | above 1.5 | 69 of 69 | 11 of 12 | 8, 0 |
| mix_all | +0.73 (+0.64 to +0.81) | +0.79 (+0.47 to +0.95) | 0.94 | 1.00 | above 5.5 | 59 of 69 | 12 of 12 | 9, 0 |
| mix_share | +0.85 (+0.79 to +0.89) | +0.75 (+0.37 to +0.92) | 1.00 | 1.00 | above 0.125 | 69 of 69 | 11 of 12 | 0.5, 0 |
| G | +0.75 (+0.65 to +0.81) | +0.89 (+0.64 to +0.99) | 0.91 | 0.94 | above 0.133 | 56 of 69 | 10 of 12 | 0.206, 0.0384 |
| gap_min | -0.71 (-0.79 to -0.59) | -0.87 (-0.97 to -0.59) | 0.03 | 0.00 | below 0.00382 | 68 of 69 | 10 of 12 | 1.43e-14, 0.0636 |
| gap_min_pure | -0.41 (-0.54 to -0.25) | -0.02 (-0.54 to +0.55) | 0.24 | 0.59 | below 0.0351 | 51 of 69 | 7 of 12 | 0.0135, 0.0636 |
| range | -0.03 (-0.21 to +0.16) | +0.17 (-0.44 to +0.74) | 0.47 | 0.41 | below 1.21 | 32 of 69 | 5 of 12 | 1.43, 1.44 |

Fresh draws by the number of reached places that mix:

| Mixing places reached | apart | luck-bound | pull-bound |
|---|---|---|---|
| 0 | 4 | 0 | 23 |
| 1 | 0 | 0 | 1 |
| 2 | 4 | 9 | 0 |
| 3 | 0 | 1 | 0 |
| 4 | 3 | 2 | 0 |
| 6 | 0 | 7 | 0 |
| 7 | 0 | 1 | 0 |
| 8 | 0 | 3 | 0 |
| 9 | 0 | 1 | 0 |
| 10 | 0 | 9 | 0 |
| 11 | 0 | 1 | 0 |
| 12 | 0 | 4 | 0 |
| 14 | 0 | 3 | 0 |
| 16 | 0 | 2 | 0 |
| 17 | 0 | 1 | 0 |
| 18 | 0 | 1 | 0 |

The solutions' NashConv over the range: at most 2e-07. Always putting a draw into the larger group is right for 45 of 69.
