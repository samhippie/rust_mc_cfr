# Topic 08 follow-ups (lab, 2026-12-21)

Written by analysis/f08_followups.py from experiments/f08_noise.py's and experiments/f08_endgame.py's results. All variances are exact closed forms at a fixed profile; NashConv is relative to the payoff range.

## 0. Checks

- The per-slot reimplementation (experiments/f08_noise.py `slot_parts`) against topic 08's totals on the same profiles: largest relative difference 3.9e-15 (signal, no-baseline and oracle variance). The corpus rerun against topic 08's recorded t08-games.csv: largest relative difference 2.7e-11 over 828 game x profile rows (the profiles are recomputed; same code).
- Per-infoset sums against the totals on E6's ladder (signal, no baseline, oracle, model): largest relative difference 4.1e-16.
- External sampling with the oracle baseline: `lab probe --est es/predict --warm 0 --samples 1000000` (uniform play held, the predictive baseline learning from zero) over the exact ES oracle variance: `kuhn` 0.9999, `leduc` 0.9996, `duel:seed=11` 1.0038, `liars-dice:sides=3:dice=1-1:wild=1` 1.0005, `goofspiel:3:order=random:info=bids:payoff=points` 1.0001; without a baseline (`--est es`) over the exact no-baseline variance: `kuhn` 1.0010, `leduc` 0.9996, `duel:seed=11` 1.0003, `liars-dice:sides=3:dice=1-1:wild=1` 1.0006, `goofspiel:3:order=random:info=bids:payoff=points` 0.9995 (all within 0.0038 of 1).

## 1. Follow-up 1: per-infoset noise on the dice against Leduc

Per infoset I: ratio = (outcome sampling's per-traversal variance, summed over I's actions) / (sum over I's actions of the exact counterfactual regret squared), epsilon 0.6, as `lab probe` sums them over the whole game. Share = the part of the game's total signal (both players) at infosets whose ratio is above the threshold. Primary: the oracle baseline at `cfr100_cur` (CFR's current iterate after 100 iterations), share above 1,000.

| Game | E6: `/predict` over default | Profile | Oracle: share > 1,000 | Oracle: signal-weighted median ratio | Oracle: total ratio | Model: share > 1,000 | No baseline: share > 1,000 | Infosets | Effective infosets carrying the signal |
|---|---|---|---|---|---|---|---|---|---|
| `liars-dice:sides=5:dice=1-1:wild=1` | 4.50 | cfr100_cur | **0.075** | 185 | 1400 | 0.386 | 0.537 | 5120 | 28 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 4.50 | cfr100 | **0.050** | 139 | 800 | 0.233 | 0.477 | 5120 | 24 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 4.50 | uniform | **0.086** | 149 | 1758 | 0.319 | 0.346 | 5120 | 27 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3.35 | cfr100_cur | **0.129** | 335 | 3429 | 0.503 | 0.552 | 24576 | 29 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3.35 | cfr100 | **0.096** | 72 | 2475 | 0.453 | 0.479 | 24576 | 22 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3.35 | uniform | **0.171** | 359 | 7994 | 0.437 | 0.491 | 24576 | 46 |
| `leduc:ranks=6` | 0.97 | cfr100_cur | **0.645** | 1567 | 2843 | 0.841 | 0.847 | 1116 | 44 |
| `leduc:ranks=6` | 0.97 | cfr100 | **0.376** | 138 | 1965 | 0.629 | 0.630 | 1116 | 20 |
| `leduc:ranks=6` | 0.97 | uniform | **0.289** | 54 | 1100 | 0.451 | 0.451 | 1116 | 36 |
| `leduc:ranks=8` | 0.99 | cfr100_cur | **0.519** | 1195 | 4320 | 0.709 | 0.709 | 1968 | 26 |
| `leduc:ranks=8` | 0.99 | cfr100 | **0.281** | 198 | 3265 | 0.575 | 0.593 | 1968 | 16 |
| `leduc:ranks=8` | 0.99 | uniform | **0.300** | 60 | 1617 | 0.451 | 0.451 | 1968 | 38 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1.02 | cfr100_cur | **0.136** | 94 | 479 | 0.302 | 0.500 | 34952 | 34 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1.02 | cfr100 | **0.043** | 3 | 178 | 0.112 | 0.201 | 34952 | 11 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1.02 | uniform | **0.079** | 5 | 547 | 0.244 | 0.244 | 34952 | 9 |

**Thresholds** (oracle baseline, `cfr100_cur`; share of signal above each ratio)

| Game | > 100 | > 300 | > 1,000 | > 3,000 | > 10,000 |
|---|---|---|---|---|---|
| `liars-dice:sides=5:dice=1-1:wild=1` | 0.564 | 0.373 | 0.075 | 0.037 | 0.023 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 0.568 | 0.510 | 0.129 | 0.055 | 0.031 |
| `leduc:ranks=6` | 0.767 | 0.725 | 0.645 | 0.275 | 0.057 |
| `leduc:ranks=8` | 0.707 | 0.637 | 0.519 | 0.370 | 0.120 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 0.462 | 0.290 | 0.136 | 0.019 | 0.002 |

Deciding number: the smaller dice share over Leduc-8's (oracle, `cfr100_cur`, > 1,000) = 0.15 (the prediction needs at least 2).

**Across E6's 12 mixed ladder games** (Spearman with E6's log `/predict` over default; n = 12, descriptive): oracle at cfr100_cur: share > 1,000 +0.59, total ratio +0.69; oracle at cfr100: share > 1,000 +0.41, total ratio +0.64; model at cfr100_cur: share > 1,000 +0.62, total ratio +0.71; model at cfr100: share > 1,000 +0.44, total ratio +0.67; no baseline at cfr100_cur: share > 1,000 +0.51, total ratio +0.69; no baseline at cfr100: share > 1,000 +0.45, total ratio +0.62; effective infosets carrying the signal +0.55, infosets +0.79.

**Exploratory (looked at after the verdict): the probe against the static-profile model.** E8's probe ratio (os:0.6/predict after 10,000 traversals, median of 8 seeds: seed 1 from results/e8-probe.csv, seeds 2-8 from results/t08-probe.csv) over topic 08's modelled predictive baseline at a fixed profile (results/t08-games.csv). Above 1: the probe sees more noise than a baseline learning at a held profile would leave.

| Game | E6: `/predict` over default | Probe, median of 8 | Model at cfr100_cur | Probe / model, cfr100_cur | Probe / model, cfr100 | Probe / oracle, cfr100_cur |
|---|---|---|---|---|---|---|
| `kuhn:5` | 0.57 | 35 | 48 | **0.72** | 0.77 | 0.72 |
| `liars-dice:sides=4:dice=1-1:wild=1` | 0.76 | 827 | 1511 | **0.55** | 1.08 | 1.22 |
| `kuhn:8` | 0.79 | 71 | 81 | **0.87** | 0.92 | 0.88 |
| `kuhn:13` | 0.87 | 114 | 127 | **0.90** | 0.92 | 0.90 |
| `leduc:ranks=3` | 0.88 | 762 | 1634 | **0.47** | 0.31 | 2.38 |
| `kuhn:3` | 0.89 | 11 | 31 | **0.35** | 0.38 | 0.35 |
| `leduc:ranks=4` | 0.95 | 2438 | 5727 | **0.43** | 0.37 | 3.02 |
| `leduc:ranks=6` | 0.97 | 5920 | 23947 | **0.25** | 0.36 | 2.08 |
| `leduc:ranks=8` | 0.99 | 10330 | 40861 | **0.25** | 0.36 | 2.39 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1.02 | 1404 | 3453 | **0.41** | 1.61 | 2.93 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3.35 | 28148 | 13199 | **2.13** | 2.60 | 8.21 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 4.50 | 6628 | 4542 | **1.46** | 2.37 | 4.74 |

Spearman over the 12 with E6's log ratio: probe / model at cfr100_cur -0.03; the probe's median alone +0.78.

**Exploratory: the probe with longer windows** (experiments/f08_noise.py `window`; results/f08-probe-window.csv). E8's probe, seeds 1-8, with the held strategy the same (the seed sets the sampled CFR run; the exact signal agrees across windows to 0e+00) and the 10,000 window reproducing the recorded probes (variance over the record: 1.000000 to 1.000000, 120 game-seeds). A longer window gives the predictive baseline time to settle at the held strategy, so the ratio falls toward the oracle ratio at the probe's own profile. Medians over the 8 seeds; the settling factor is per seed (10^4 window over 10^7), median and range.

| Game | E6: `/predict` over default | 10^4 (E8) | 10^5 | 10^6 | 10^7 | 10^7: min-max over seeds | Settling, 10^4 / 10^7 | Oracle at cfr100_cur | 10^7 / oracle at cfr100_cur | Oracle at uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| `liars-dice:sides=4:dice=1-1:wild=1` | 0.76 | 827 | 533 | 366 | 321 | 251-430 | 2.52 (1.83-9.08) | 677 | **0.47** | 369 |
| `leduc:ranks=6` | 0.97 | 5920 | 4757 | 2258 | 1238 | 751-1673 | 5.16 (4.45-6.33) | 2843 | **0.44** | 1100 |
| `leduc:ranks=8` | 0.99 | 10330 | 8806 | 4991 | 2225 | 1527-2702 | 4.78 (3.85-5.77) | 4320 | **0.52** | 1617 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1.02 | 1404 | 705 | 426 | 391 | 306-486 | 3.73 (3.26-4.28) | 479 | **0.82** | 547 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3.35 | 28148 | 23055 | 16565 | 12808 | 8058-24679 | 2.74 (1.70-20.22) | 3429 | **3.73** | 7994 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 4.50 | 6628 | 3807 | 2445 | 1686 | 1361-2171 | 3.94 (1.90-11.06) | 1400 | **1.20** | 1758 |

## 2. Follow-up 2: P3 re-posed on the 192 mixed games

Outcome per matched configuration pair: log10 of E4's NashConv at 10^8 nodes (median of 5 seeds, relative to the range) of the outcome-sampling configuration over its external-sampling twin (same rule and batch). Floors (2e-15 and 1e-15 of the range) bind on 0 and 0 of the mixed games' values. Predictor: log10 of the exact cost-adjusted variance ratio, (outcome sampling's variance x its nodes per traversal) / (external sampling's variance x its nodes per traversal), with the baseline variant that matches the pair: no baseline for `cfr os:0.6` vs `cfr es`, the oracle baseline (each scheme's) for the `/predict` pairs. Halves: E4's 192 mixed games split by analysis/e10.py `halves` (96 on A, 96 on B). Nothing is chosen, so both halves are reported; the prediction is stated on B. Bands: 5-95% over 2000 bootstrap resamples of the half's games.

| Pair (OS vs ES twin) | Baseline variant | Profile | Spearman, B | band, B | Spearman, A | All 192 | Mismatched variant (no baseline), B |
|---|---|---|---|---|---|---|---|
| `cfr os:0.6` vs `cfr es` | none | cfr100 | +0.45 | +0.30 to +0.58 | +0.62 | +0.55 | +0.45 |
| `cfr os:0.6/predict` vs `cfr es/predict` | oracle | cfr100 | +0.64 | +0.51 to +0.74 | +0.50 | +0.57 | +0.47 |
| `dcfr os:0.6/predict @1000` vs `dcfr es/predict @1000` | oracle | cfr100 | +0.37 | +0.21 to +0.53 | +0.26 | +0.31 | +0.26 |
| `dcfr:2:0.5:1 os:0.6/predict @1000` vs `dcfr:2:0.5:1 es/predict @1000` | oracle | cfr100 | +0.45 | +0.29 to +0.58 | +0.35 | +0.40 | +0.29 |
| `linear os:0.6/predict` vs `linear es/predict` | oracle | cfr100 | +0.42 | +0.26 to +0.56 | +0.31 | +0.36 | +0.27 |
| `plus os:0.6/predict` vs `plus es/predict` | oracle | cfr100 | +0.44 | +0.26 to +0.58 | +0.39 | +0.41 | +0.17 |
| `cfr os:0.6` vs `cfr es` | none | uniform | +0.37 | +0.20 to +0.52 | +0.51 | +0.45 | +0.37 |
| `cfr os:0.6/predict` vs `cfr es/predict` | oracle | uniform | +0.59 | +0.45 to +0.70 | +0.52 | +0.56 | +0.64 |
| `dcfr os:0.6/predict @1000` vs `dcfr es/predict @1000` | oracle | uniform | +0.41 | +0.25 to +0.56 | +0.36 | +0.38 | +0.23 |
| `dcfr:2:0.5:1 os:0.6/predict @1000` vs `dcfr:2:0.5:1 es/predict @1000` | oracle | uniform | +0.52 | +0.38 to +0.64 | +0.50 | +0.51 | +0.27 |
| `linear os:0.6/predict` vs `linear es/predict` | oracle | uniform | +0.35 | +0.20 to +0.50 | +0.35 | +0.37 | +0.30 |
| `plus os:0.6/predict` vs `plus es/predict` | oracle | uniform | +0.45 | +0.28 to +0.60 | +0.55 | +0.51 | +0.17 |
| `cfr os:0.6` vs `cfr es` | none | cfr100_cur | +0.42 | +0.26 to +0.55 | +0.60 | +0.52 | +0.42 |
| `cfr os:0.6/predict` vs `cfr es/predict` | oracle | cfr100_cur | +0.66 | +0.54 to +0.75 | +0.52 | +0.59 | +0.48 |
| `dcfr os:0.6/predict @1000` vs `dcfr es/predict @1000` | oracle | cfr100_cur | +0.33 | +0.16 to +0.49 | +0.23 | +0.28 | +0.23 |
| `dcfr:2:0.5:1 os:0.6/predict @1000` vs `dcfr:2:0.5:1 es/predict @1000` | oracle | cfr100_cur | +0.39 | +0.24 to +0.52 | +0.31 | +0.35 | +0.30 |
| `linear os:0.6/predict` vs `linear es/predict` | oracle | cfr100_cur | +0.36 | +0.19 to +0.51 | +0.27 | +0.33 | +0.25 |
| `plus os:0.6/predict` vs `plus es/predict` | oracle | cfr100_cur | +0.36 | +0.18 to +0.52 | +0.33 | +0.35 | +0.12 |

**The mean over the six pairs, half B** (bootstrap over B's games, all pairs together):

- cfr100: **+0.46** (band +0.37 to +0.55)
- uniform: **+0.45** (band +0.35 to +0.53)
- cfr100_cur: **+0.42** (band +0.32 to +0.51)

**Topic 08's comparison, redone:** the default pair (`dcfr:2:0.5:1 ... @1000`) on all 192, no-baseline cost ratio +0.31 (topic 08's +0.31), oracle cost ratio +0.40.
**The oracle ratio alone** (variance, no node cost), cfr100, half B, mean over the five `/predict` pairs: +0.25; nodes alone: +0.09.

## 3. Follow-up 3: luck against flatness within families

The 136 LP games. Luck: topic 08's chance-only luck share (the on-policy payoff variance decided at chance nodes), at CFR's 100-iteration average (primary), the LP's vertex (`star`) and uniform play. Flatness: log10 of analysis/sharpness.py's sharpness (negative correlation = more luck, flatter). Spearman within each family; bands 5-95% over 2000 bootstrap resamples of the family's games; halves are E9's split restricted to the 136.

| Family | Games | Luck at cfr100: min / median / max | Spearman, cfr100 | band | Half A | Half B | star | uniform |
|---|---|---|---|---|---|---|---|---|
| signal | 44 | 0.52 / 0.76 / 0.98 | **-0.38** | -0.58 to -0.15 | -0.55 (22) | -0.28 (22) | -0.16 | +0.46 |
| transformed | 32 | 0.00 / 0.79 / 1.00 | **+0.08** | -0.23 to +0.38 | +0.16 (18) | +0.07 (14) | +0.09 | +0.12 |
| duel | 29 | 0.78 / 0.99 / 1.00 | **-0.09** | -0.45 to +0.30 | -0.10 (16) | -0.03 (13) | -0.11 | -0.12 |
| classic | 10 | 0.69 / 0.87 / 0.92 | **-0.14** | -0.63 to +0.40 | -0.50 (3) | -0.11 (7) | -0.14 | +0.63 |
| matrix | 19 | 0.00 / 0.00 / 0.00 | **+nan** | +nan to +nan | +nan (9) | +nan (10) | +nan | +nan |
| dice | 2 | 0.02 / 0.17 / 0.33 | **-1.00** | +nan to +nan | +nan (1) | +nan (1) | +nan | +nan |
| all 136 | 136 | 0.00 / 0.81 / 1.00 | **-0.42** | -0.54 to -0.29 | -0.24 (69) | -0.60 (67) | -0.30 | -0.25 |

**Transformed games by the family of the base game**, and each base family with its transforms added (cfr100):

| Base family | Transformed games | Spearman (transformed only) | Base family + its transforms | Spearman |
|---|---|---|---|---|
| signal | 7 | -0.07 | 51 | -0.21 |
| classic | 20 | +0.21 | 30 | +0.13 |
| goofspiel | 3 | -0.87 | 3 | -0.87 |
| duel | 2 | -1.00 | 31 | -0.10 |

**Pooled within families** (ranks over the 136, family indicators removed from both by least squares): -0.15; with log sequences removed too: -0.22. Between families only (family medians, 6 families): -0.77. P4's partial (luck against E9's `pdcfr+` outcome given size and sharpness) with family indicators added, all 136: -0.00 (topic 08: -0.08 without them).

## 4. Follow-up 4: the learner's target noise on pokesim's endgames

experiments/f08_endgame.py. The learner's estimator, per episode: X(I, k) = 1[I visited] (1[a = k] - pi_k)(G - b), on-policy (see the script's docstring). Shares of its variance summed over every slot of both players. `above` = which history of I is visited (if any), by the kind of node that decides it; `at` = the action sampled at I; `below` = the return given the history and action, by kind. Baselines: none, a perfect infoset critic V(I), a perfect history critic v(h). An all-actions oracle (b = q(h, a)) leaves only `above`.

| Game | Profile | NashConv / range | Value (P1) | Variance, no baseline | at: own (none) | above: chance | above: opp | above: own | below: chance | below: opp | below: own | Infoset critic: total / none | at share | History critic: total / none | at share | All-actions oracle / none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e7 | uniform | 4.99e-01 | +0.451 | 1.73 | **0.618** | 0.017 | 0.007 | 0.003 | 0.149 | 0.123 | 0.083 | 0.447 | 0.145 | 0.424 | 0.097 | 0.027 |
| e7 | cfr100 | 8.39e-03 | +0.317 | 0.6915 | **0.362** | 0.001 | 0.000 | 0.000 | 0.619 | 0.010 | 0.008 | 0.663 | 0.038 | 0.663 | 0.038 | 0.001 |
| e7 | cfr100_cur | 0.00e+00 | +0.316 | 0.6281 | **0.315** | 0.000 | 0.000 | 0.000 | 0.685 | 0.000 | 0.000 | 0.685 | 0.000 | 0.685 | 0.000 | 0.000 |
| e7 | star | 2.78e-17 | +0.316 | 0.6281 | **0.315** | 0.000 | 0.000 | 0.000 | 0.685 | 0.000 | 0.000 | 0.685 | 0.000 | 0.685 | 0.000 | 0.000 |
| e2 | uniform | 5.82e-01 | -0.058 | 0.9139 | **0.453** | 0.016 | 0.014 | 0.006 | 0.145 | 0.213 | 0.153 | 0.708 | 0.228 | 0.625 | 0.126 | 0.036 |
| e2 | cfr100 | 1.42e-02 | -0.331 | 0.2118 | **0.676** | 0.002 | 0.002 | 0.001 | 0.274 | 0.024 | 0.022 | 0.424 | 0.235 | 0.406 | 0.202 | 0.005 |
| e2 | cfr100_cur | 1.69e-02 | -0.340 | 0.1204 | **0.702** | 0.001 | 0.000 | 0.000 | 0.297 | 0.000 | 0.000 | 0.315 | 0.055 | 0.298 | 0.001 | 0.001 |
| e2 | star | 2.96e-10 | -0.339 | 0.1124 | **0.708** | 0.000 | 0.002 | 0.000 | 0.283 | 0.007 | 0.000 | 0.315 | 0.073 | 0.296 | 0.015 | 0.002 |
| e10 | uniform | 3.82e-01 | -0.041 | 0.3193 | **0.471** | 0.011 | 0.016 | 0.007 | 0.081 | 0.265 | 0.149 | 0.667 | 0.206 | 0.638 | 0.170 | 0.034 |
| e10 | cfr100 | 1.04e-02 | -0.142 | 0.2453 | **0.563** | 0.015 | 0.070 | 0.000 | 0.138 | 0.182 | 0.033 | 0.504 | 0.133 | 0.512 | 0.145 | 0.085 |
| e10 | cfr100_cur | 1.03e-01 | -0.135 | 0.1826 | **0.580** | 0.029 | 0.073 | 0.001 | 0.157 | 0.134 | 0.025 | 0.473 | 0.113 | 0.467 | 0.102 | 0.103 |
| e10 | star | 1.76e-06 | -0.139 | 0.2074 | **0.553** | 0.028 | 0.074 | 0.000 | 0.141 | 0.184 | 0.021 | 0.494 | 0.094 | 0.507 | 0.118 | 0.102 |
| e9 | uniform | 4.99e-01 | +0.208 | 0.91 | **0.490** | 0.013 | 0.012 | 0.004 | 0.119 | 0.212 | 0.150 | 0.655 | 0.222 | 0.597 | 0.146 | 0.029 |
| e9 | cfr100 | 9.70e-03 | +0.074 | 0.07771 | **0.523** | 0.005 | 0.004 | 0.002 | 0.271 | 0.111 | 0.083 | 0.651 | 0.267 | 0.650 | 0.267 | 0.012 |
| e9 | cfr100_cur | 1.37e-02 | +0.066 | 0.02364 | **0.411** | 0.002 | 0.001 | 0.000 | 0.569 | 0.015 | 0.001 | 0.596 | 0.011 | 0.595 | 0.010 | 0.003 |
| e9 | star | 1.35e-09 | +0.065 | 0.03323 | **0.428** | 0.000 | 0.006 | 0.000 | 0.479 | 0.085 | 0.003 | 0.697 | 0.178 | 0.697 | 0.178 | 0.006 |
| e8 | uniform | 4.40e-01 | -0.077 | 0.2652 | **0.467** | 0.008 | 0.016 | 0.006 | 0.121 | 0.232 | 0.150 | 0.661 | 0.193 | 0.620 | 0.141 | 0.030 |
| e8 | cfr100 | 7.00e-03 | -0.163 | 0.07027 | **0.615** | 0.004 | 0.007 | 0.001 | 0.255 | 0.072 | 0.045 | 0.452 | 0.148 | 0.445 | 0.135 | 0.013 |
| e8 | cfr100_cur | 5.08e-03 | -0.157 | 0.01552 | **0.649** | 0.000 | 0.000 | 0.000 | 0.349 | 0.001 | 0.000 | 0.354 | 0.008 | 0.351 | 0.000 | 0.000 |
| e8 | star | 1.05e-06 | -0.158 | 0.01537 | **0.643** | 0.000 | 0.001 | 0.000 | 0.353 | 0.003 | 0.000 | 0.360 | 0.009 | 0.357 | 0.001 | 0.001 |

**The prediction's number**, the at share without a baseline at CFR's 100-iteration average (topic 08's rough profile), per endgame: e7 0.362, e2 0.676, e10 0.563, e9 0.523, e8 0.615; over every profile with nonzero variance: 0.315 to 0.708.

**Outcome sampling (epsilon 0.6, no baseline) on the same profiles**, topic 08's scheme, for comparison: shares of the regret variance summed over slots

| Game | Profile | at: own | above (= oracle) | below: chance | below: opp | below: own | Oracle ratio (variance / signal) | No-baseline ratio |
|---|---|---|---|---|---|---|---|---|
| e7 | uniform | 0.753 | 0.039 | 0.097 | 0.103 | 0.008 | 210 | 5336 |
| e7 | cfr100 | 0.917 | 0.009 | 0.049 | 0.015 | 0.010 | 25 | 2721 |
| e7 | cfr100_cur | 0.896 | 0.012 | 0.054 | 0.018 | 0.020 | 81 | 6698 |
| e7 | star | 0.914 | 0.009 | 0.048 | 0.015 | 0.014 | 29 | 3198 |
| e2 | uniform | 0.760 | 0.061 | 0.087 | 0.079 | 0.012 | 975 | 15920 |
| e2 | cfr100 | 0.909 | 0.032 | 0.037 | 0.005 | 0.017 | 157 | 4846 |
| e2 | cfr100_cur | 0.897 | 0.045 | 0.034 | 0.002 | 0.022 | 760 | 17032 |
| e2 | star | 0.898 | 0.039 | 0.038 | 0.001 | 0.024 | 754 | 19359 |
| e10 | uniform | 0.780 | 0.050 | 0.050 | 0.111 | 0.009 | 997 | 20054 |
| e10 | cfr100 | 0.842 | 0.020 | 0.045 | 0.083 | 0.010 | 165 | 8152 |
| e10 | cfr100_cur | 0.823 | 0.025 | 0.045 | 0.089 | 0.018 | 361 | 14334 |
| e10 | star | 0.838 | 0.024 | 0.047 | 0.073 | 0.018 | 460 | 19179 |
| e9 | uniform | 0.743 | 0.055 | 0.079 | 0.112 | 0.010 | 616 | 11153 |
| e9 | cfr100 | 0.863 | 0.042 | 0.066 | 0.019 | 0.010 | 170 | 4035 |
| e9 | cfr100_cur | 0.845 | 0.059 | 0.061 | 0.018 | 0.016 | 555 | 9408 |
| e9 | star | 0.834 | 0.062 | 0.063 | 0.025 | 0.016 | 553 | 8892 |
| e8 | uniform | 0.790 | 0.046 | 0.060 | 0.095 | 0.008 | 1386 | 29939 |
| e8 | cfr100 | 0.844 | 0.027 | 0.081 | 0.039 | 0.010 | 276 | 10403 |
| e8 | cfr100_cur | 0.834 | 0.034 | 0.078 | 0.038 | 0.016 | 765 | 22357 |
| e8 | star | 0.835 | 0.028 | 0.084 | 0.037 | 0.015 | 347 | 12224 |

**The value head's target** (the return G at a visited infoset), Var(G | I) weighted by the chance of visiting I, summed over infosets: shares

| Game | Profile | above (v(h) - V(I)) | at (own action) | below: chance | below: opp | below: own | luck share (chance only, whole game) |
|---|---|---|---|---|---|---|---|
| e7 | uniform | 0.071 | 0.132 | 0.322 | 0.277 | 0.197 | 0.375 |
| e7 | cfr100 | 0.060 | 0.007 | 0.909 | 0.015 | 0.009 | 0.984 |
| e7 | cfr100_cur | 0.062 | 0.000 | 0.938 | 0.000 | 0.000 | 1.000 |
| e7 | star | 0.062 | 0.000 | 0.938 | 0.000 | 0.000 | 1.000 |
| e2 | uniform | 0.116 | 0.166 | 0.204 | 0.299 | 0.215 | 0.304 |
| e2 | cfr100 | 0.064 | 0.018 | 0.882 | 0.026 | 0.011 | 0.942 |
| e2 | cfr100_cur | 0.069 | 0.000 | 0.931 | 0.000 | 0.000 | 0.999 |
| e2 | star | 0.063 | 0.001 | 0.935 | 0.001 | 0.000 | 0.997 |
| e10 | uniform | 0.040 | 0.192 | 0.124 | 0.408 | 0.235 | 0.115 |
| e10 | cfr100 | 0.067 | 0.204 | 0.421 | 0.236 | 0.071 | 0.428 |
| e10 | cfr100_cur | 0.089 | 0.208 | 0.481 | 0.183 | 0.038 | 0.474 |
| e10 | star | 0.082 | 0.195 | 0.455 | 0.204 | 0.064 | 0.462 |
| e9 | uniform | 0.077 | 0.158 | 0.189 | 0.327 | 0.249 | 0.187 |
| e9 | cfr100 | 0.004 | 0.072 | 0.733 | 0.125 | 0.066 | 0.613 |
| e9 | cfr100_cur | 0.001 | 0.003 | 0.983 | 0.007 | 0.007 | 0.980 |
| e9 | star | 0.000 | 0.028 | 0.910 | 0.042 | 0.020 | 0.835 |
| e8 | uniform | 0.057 | 0.166 | 0.182 | 0.355 | 0.240 | 0.219 |
| e8 | cfr100 | 0.047 | 0.031 | 0.840 | 0.049 | 0.033 | 0.863 |
| e8 | cfr100_cur | 0.036 | 0.000 | 0.963 | 0.000 | 0.000 | 0.999 |
| e8 | star | 0.036 | 0.000 | 0.963 | 0.001 | 0.000 | 0.999 |

**Per infoset** (no baseline): the at share's distribution over infosets with nonzero variance, unweighted and weighted by the infoset's variance; and the share of the total variance at infosets where `at` is below half

| Game | Profile | Infosets with variance > 0 | median at share | 10% | 90% | variance-weighted median | share of variance at infosets with at < 0.5 |
|---|---|---|---|---|---|---|---|
| e7 | uniform | 21143 | 0.668 | 0.176 | 0.976 | 0.516 | 0.292 |
| e7 | cfr100 | 21139 | 0.737 | 0.176 | 1.000 | 0.390 | 0.747 |
| e7 | cfr100_cur | 116 | 0.766 | 0.020 | 1.000 | 0.394 | 0.816 |
| e7 | star | 116 | 0.766 | 0.020 | 1.000 | 0.394 | 0.816 |
| e2 | uniform | 120607 | 0.779 | 0.345 | 0.953 | 0.340 | 0.601 |
| e2 | cfr100 | 120525 | 0.789 | 0.309 | 0.964 | 0.614 | 0.159 |
| e2 | cfr100_cur | 140 | 1.000 | 0.477 | 1.000 | 0.561 | 0.094 |
| e2 | star | 133 | 1.000 | 0.612 | 1.000 | 0.635 | 0.209 |
| e10 | uniform | 61958 | 0.857 | 0.534 | 0.959 | 0.501 | 0.499 |
| e10 | cfr100 | 61958 | 0.885 | 0.528 | 0.985 | 0.547 | 0.435 |
| e10 | cfr100_cur | 679 | 1.000 | 0.670 | 1.000 | 0.687 | 0.464 |
| e10 | star | 1731 | 0.936 | 0.396 | 1.000 | 0.563 | 0.435 |
| e9 | uniform | 107784 | 0.729 | 0.263 | 0.907 | 0.406 | 0.566 |
| e9 | cfr100 | 105572 | 0.725 | 0.244 | 0.923 | 0.541 | 0.354 |
| e9 | cfr100_cur | 89 | 1.000 | 0.158 | 1.000 | 0.094 | 0.641 |
| e9 | star | 789 | 0.996 | 0.249 | 1.000 | 0.092 | 0.533 |
| e8 | uniform | 89785 | 0.812 | 0.389 | 0.947 | 0.358 | 0.555 |
| e8 | cfr100 | 89552 | 0.840 | 0.416 | 0.967 | 0.473 | 0.508 |
| e8 | cfr100_cur | 107 | 1.000 | 0.947 | 1.000 | 0.437 | 0.612 |
| e8 | star | 1342 | 0.915 | 0.191 | 1.000 | 0.438 | 0.595 |

## 5. Follow-up 5: the four cfr100 mismatches

`lab features` (the target-alt2 build at 364f677, after the determinism fix 5011637) on the four games, with `--jobs 1` and `--jobs 4` (each job runs on a worker thread under `fp_mode::solving` either way: `runner::parallel`), plain and precise scoring; the recorded results/features.csv (Phase 6, 38daf0a, before the fix); topic 08's numpy CFR on the exported tree.

| Game | features.csv (before the fix) | Fixed: plain, jobs 1 | plain, jobs 4 | precise, jobs 1 | precise, jobs 4 | numpy (topic 08) | numpy / lab | numpy, regrets below 1e-15 x range read as 0: / lab | sign changes that causes |
|---|---|---|---|---|---|---|---|---|---|
| `kuhn:9` | 2.604722e-03 | 2.604722e-03 | 2.604722e-03 | 2.604722e-03 | 2.604722e-03 | 2.595373e-03 | 0.9964 | 1.0740 | 3 |
| `ocp` | 2.601199e-03 | 2.601199e-03 | 2.601199e-03 | 2.601199e-03 | 2.601199e-03 | 2.562343e-03 | 0.9851 | 0.9653 | 7 |
| `signal:seed=2` | 4.953662e-03 | 4.953662e-03 | 4.953662e-03 | 4.953662e-03 | 4.953662e-03 | 4.742569e-03 | 0.9574 | 0.8366 | 100 |
| `signal:seed=653+drop:0.5:575` | 2.008864e-03 | 2.008864e-03 | 2.008864e-03 | 2.008864e-03 | 2.008864e-03 | 1.929938e-03 | 0.9607 | 0.9607 | 0 |
