# Rounding copies, second pass: topic 09 P9, the big six and the 8 heavy stalled games

Written by `analysis/rep2_tables.py` from results/rep2-*.csv(.gz) (`experiments/rep2_shift.py`, pinned binaries built from d1e4dd0), the first pass's results/rep-*.csv(.gz) and the recorded runs. A rounding copy is the same game in exact arithmetic: payoffs shifted by a multiple of the range (copies `1/0` to `1/4`: 0, 1e-13, 0.0371, -0.2917, 0.618 x range) or scaled by 1 +- 1e-10 (copies `1.0000000001/0`, `0.9999999999/0`). Scores: log10 min(answer, last iterate) NashConv at the budget, floored at 1e-15 (abs), 5e-16 x range (rel) or 2e-15 x range (rel2). Ratios: geometric mean over games of the first rule's NashConv over the second's (below 1: the first rule is ahead). '5-95% over copies': 20,000 draws of one copy per game and rule. 'Wins / loses in every copy': every copy of the first rule ahead of (behind) every copy of the second by more than 0.01 in log10. '10x behind in every copy': the rule's best copy more than 10x behind the other's worst.

## Topic 09 P9: the step trigger against exact checks without extrapolation, half B at 5,000

P9 (research_topics/09-restart-cascades.md): the step trigger (`pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step`) works as a free trigger within 3x of exact checks (`pdcfr+/restart-avg:0.5:1.5/sparse`, same rule without the extrapolation) on half B. *Against:* it does no better than E12's bound trigger (`pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound`). Recorded (results/t09-tables.md, one run each, old binary at `--jobs 8`): 3.52x exact checks (refuted, outside 3x), 2.17x the bound trigger, 17.4x R/sparse; 10x or more behind exact checks on 13 games, the bound trigger on 5. Here every rule over five shifted copies (step: results/rep-t09.csv; exact checks and the bound trigger: results/rep2-t09p9.csv; R/sparse: results/rep-mixed.csv); copy 1/0 is `lab run --jobs 1` with the fixed binary.

| Ratio | Floor | Games | Recorded | Unshifted copies | Mean over copies | 5-95% over copies | Draws above 3x | Draws with the first rule ahead | First 10x behind in every copy | First 10x behind in some copy |
|---|---|---|---|---|---|---|---|---|---|---|
| step trigger / exact checks, no extrapolation | abs | 96 | 3.52 | 3.53 | 3.54 | 2.59 to 4.72 | 81% | 0.0% | 8 | 20 |
| step trigger / exact checks, no extrapolation | rel | 96 |  | 3.39 | 3.48 | 2.6 to 4.56 | 80% | 0.0% | 8 | 16 |
| step trigger / exact checks, no extrapolation | rel2 | 96 |  | 2.85 | 2.95 | 2.25 to 3.84 | 46% | 0.0% | 8 | 16 |
| step trigger / E12's bound trigger | abs | 96 | 2.17 | 2.16 | 2.33 | 1.71 to 3.16 | 9% | 0.0% | 7 | 17 |
| step trigger / E12's bound trigger | rel | 96 |  | 2.15 | 2.35 | 1.76 to 3.15 | 9% | 0.0% | 7 | 13 |
| step trigger / E12's bound trigger | rel2 | 96 |  | 1.92 | 2.09 | 1.59 to 2.77 | 1% | 0.0% | 7 | 13 |
| step trigger / R/sparse | abs | 96 | 17.4 | 17.5 | 17.1 | 12.7 to 22.7 | 100% | 0.0% | 17 | 26 |
| step trigger / R/sparse | rel | 96 |  | 16.8 | 17.3 | 13.1 to 22.6 | 100% | 0.0% | 17 | 22 |
| step trigger / R/sparse | rel2 | 96 |  | 12.9 | 13.5 | 10.4 to 17.3 | 100% | 0.0% | 17 | 22 |
| exact checks, no extrapolation / R/sparse | abs | 96 | 4.94 | 4.96 | 4.82 | 3.69 to 6.29 | 100% | 0.0% | 8 | 15 |
| exact checks, no extrapolation / R/sparse | rel | 96 |  | 4.96 | 4.98 | 3.85 to 6.43 | 100% | 0.0% | 8 | 10 |
| exact checks, no extrapolation / R/sparse | rel2 | 96 |  | 4.53 | 4.57 | 3.57 to 5.79 | 100% | 0.0% | 8 | 10 |
| E12's bound trigger / R/sparse | abs | 96 | 8.03 | 8.08 | 7.31 | 5.51 to 9.52 | 100% | 0.0% | 9 | 20 |
| E12's bound trigger / R/sparse | rel | 96 |  | 7.84 | 7.38 | 5.64 to 9.44 | 100% | 0.0% | 9 | 13 |
| E12's bound trigger / R/sparse | rel2 | 96 |  | 6.73 | 6.43 | 4.99 to 8.19 | 100% | 0.0% | 9 | 13 |

How far rounding alone moves each rule here (floor abs):

| Rule | Copies (per game) | Games | Moved > 0.1 | > 1 | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|
| step trigger | 5 | 96 | 34 | 8 | 9.22 (signal:seed=18) | -11.592 to -11.408 |
| exact checks, no extrapolation | 5 | 96 | 32 | 7 | 9.71 (goofspiel:4:order=random+skew:0.5:224) | -12.139 to -11.910 |
| E12's bound trigger | 5 | 96 | 32 | 10 | 9.18 (goofspiel:5:order=fixed:info=winners:payoff=winloss) | -11.957 to -11.736 |
| R/sparse | 5 | 96 | 38 | 9 | 9.74 (goofspiel:4:order=random+skew:0.5:224) | -12.803 to -12.582 |

## E11's six big games at E19's budgets

Copies: the recorded run (results/e19-free-bigsix, e18-uc-big, e18-big, e12-big; on these non-duel games the fixed binary's to the last bit, see experiments/rep2_shift.py) and the game scaled by 1.0000000001 and 0.9999999999 (results/rep2-bigsix.csv, UCF, UC and UNDO); PDCFR+ and R/sparse: the recorded run, plus the game scaled by 1.0000000001 where results/rep2-bigplain.csv has it. Budgets: liars-dice:sides=8 10,000 (UC's and UNDO's recorded runs end at 10,002), goofspiel:6:order=fixed 5,000, leduc:ranks=10 and liars-dice:dice=2-1:sides=4 50,000, leduc:ranks=13 and liars-dice:sides=7 20,000.

**How far rounding alone moves each rule** (floor abs)

| Rule | Copies (per game) | Games | Moved > 0.1 | > 1 | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|
| UCF | 3 | 6 | 4 | 2 | 8.83 (liars-dice:sides=7) | -13.599 to -12.106 |
| UC | 3 | 6 | 5 | 2 | 6.48 (goofspiel:6:order=fixed) | -12.604 to -12.079 |
| UNDO | 3 | 6 | 5 | 2 | 7.86 (liars-dice:sides=7) | -12.839 to -11.628 |
| R/sparse | 1 | 6 | 0 | 0 | 0.00 (goofspiel:6:order=fixed) | -10.224 to -10.224 |
| PDCFR+ | 1 | 6 | 0 | 0 | 0.00 (goofspiel:6:order=fixed) | -7.994 to -7.994 |

**All six**

| Comparison | Floor | Games | Recorded (one run) | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind in every copy | Second 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 6 | 2.48e-06 (6) | 2.48e-06 | 2.32e-05 | 2.23e-06 to 0.00192 | 100% | 5 | 0 | 1 | 0 | 0 | 4 |
| UCF / PDCFR+ | rel | 6 | 3.26e-06 (6) | 3.26e-06 | 3.16e-05 | 3.15e-06 to 0.00262 | 100% | 5 | 0 | 1 | 0 | 0 | 4 |
| UCF / PDCFR+ | rel2 | 6 | 7.88e-06 (6) | 7.88e-06 | 6.3e-05 | 7.88e-06 to 0.00397 | 100% | 5 | 0 | 1 | 0 | 0 | 4 |
| UCF / R/sparse | abs | 6 | 0.000422 (6) | 0.000422 | 0.00393 | 0.000397 to 0.326 | 100% | 3 | 0 | 1 | 2 | 0 | 3 |
| UCF / R/sparse | rel | 6 | 0.000553 (6) | 0.000553 | 0.00537 | 0.000539 to 0.446 | 100% | 3 | 0 | 1 | 2 | 0 | 3 |
| UCF / R/sparse | rel2 | 6 | 0.00107 (6) | 0.00107 | 0.0086 | 0.00107 to 0.542 | 100% | 3 | 0 | 2 | 1 | 0 | 3 |
| UCF / UC | abs | 6 | 0.0302 (6) | 0.0302 | 0.466 | 0.00632 to 38.7 | 60% | 0 | 1 | 0 | 5 | 0 | 0 |
| UCF / UC | rel | 6 | 0.0302 (6) | 0.0302 | 0.442 | 0.00612 to 32.4 | 62% | 0 | 1 | 1 | 4 | 0 | 0 |
| UCF / UC | rel2 | 6 | 0.0468 (6) | 0.0468 | 0.507 | 0.0111 to 53 | 57% | 0 | 1 | 2 | 3 | 0 | 0 |
| UCF / UNDO | abs | 6 | 0.174 (6) | 0.174 | 0.421 | 0.00581 to 38.4 | 60% | 0 | 0 | 0 | 6 | 0 | 0 |
| UCF / UNDO | rel | 6 | 0.155 (6) | 0.155 | 0.384 | 0.00676 to 37.6 | 61% | 0 | 0 | 1 | 5 | 0 | 0 |
| UCF / UNDO | rel2 | 6 | 0.202 (6) | 0.202 | 0.439 | 0.00333 to 27 | 61% | 0 | 0 | 3 | 3 | 0 | 0 |
| UC / UNDO | abs | 6 | 5.76 (6) | 5.76 | 0.903 | 0.0227 to 37.5 | 50% | 0 | 0 | 0 | 6 | 0 | 0 |
| UC / UNDO | rel | 6 | 5.12 (6) | 5.12 | 0.869 | 0.0219 to 34.4 | 51% | 0 | 0 | 1 | 5 | 0 | 0 |
| UC / UNDO | rel2 | 6 | 4.31 (6) | 4.31 | 0.866 | 0.0273 to 27.4 | 51% | 0 | 0 | 2 | 4 | 0 | 0 |

**Per game** (floor abs)

| Game | Budget | UCF: recorded; lowest / median / highest (copies) | UC: recorded; lowest / median / highest (copies) | UNDO: recorded; lowest / median / highest (copies) | R/sparse: recorded; lowest / median / highest (copies) | PDCFR+: recorded; lowest / median / highest (copies) |
|---|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | -15.00; -15.00 / -14.74 / -6.43 (3) | -12.21; -12.21 / -8.45 / -6.26 (3) | -10.16; -11.14 / -10.16 / -6.59 (3) | -4.97; -4.97 / -4.97 / -4.97 (1) | -5.16; -5.16 / -5.16 / -5.16 (1) |
| `goofspiel:6:order=fixed` | 5,000 | -14.90; -15.00 / -14.90 / -14.74 (3) | -8.52; -15.00 / -15.00 / -8.52 (3) | -15.00; -15.00 / -15.00 / -14.78 (3) | -14.90; -14.90 / -14.90 / -14.90 (1) | -9.95; -9.95 / -9.95 / -9.95 (1) |
| `leduc:ranks=10` | 50,000 | -14.59; -14.90 / -14.60 / -14.59 (3) | -14.59; -15.00 / -14.90 / -14.59 (3) | -14.90; -15.00 / -14.90 / -14.90 (3) | -6.04; -6.04 / -6.04 / -6.04 (1) | -6.05; -6.05 / -6.05 / -6.05 (1) |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00; -15.00 / -15.00 / -15.00 (3) | -15.00; -15.00 / -15.00 / -14.92 (3) | -15.00; -15.00 / -15.00 / -14.95 (3) | -15.00; -15.00 / -15.00 / -15.00 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) |
| `leduc:ranks=13` | 20,000 | -7.11; -7.11 / -7.09 / -7.07 (3) | -7.20; -7.45 / -7.26 / -7.20 (3) | -7.18; -7.26 / -7.18 / -6.75 (3) | -5.97; -5.97 / -5.97 / -5.97 (1) | -5.77; -5.77 / -5.77 / -5.77 (1) |
| `liars-dice:sides=7` | 20,000 | -15.00; -15.00 / -15.00 / -6.17 (3) | -14.95; -14.95 / -14.90 / -14.73 (3) | -14.80; -15.00 / -14.80 / -7.14 (3) | -14.46; -14.46 / -14.46 / -14.46 (1) | -6.03; -6.03 / -6.03 / -6.03 (1) |

## E11's 69 stalled games at 50,000 iterations

The 61 from the first pass (five shifted copies of UCF, UC and UNDO; PDCFR+ and R/sparse unscaled and scaled by 1.0000000001; results/rep-stalled61-*.csv) and the 8 heavy games (6 goofspiels, 2 leduc+reveal): UCF, UC and UNDO on the recorded run (bit-identical to the fixed binary on non-duel games) and the game scaled by 1 +- 1e-10 (results/rep2-stalled8.csv); PDCFR+ and R/sparse on the recorded run and the game scaled by 1.0000000001 (results/rep2-s8plain.csv). 'Recorded' is every rule's own single run on all 69 (results/e19-free-long, e18-uc-long, e17-long, e11-long).

The budget stopped the runs before 3 of the 8 heavy games had three copies of UCF, UC and UNDO: `goofspiel:5:order=fixed:info=winners:payoff=winloss`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc+reveal:0.3+reveal:0.1`. They enter the tables below with what they have (the recorded run, plus any scaled copy); PDCFR+ and R/sparse have only the recorded run on all 8.

**How far rounding alone moves each rule** (floor abs; the 8 heavy games)

| Rule | Copies (per game) | Games | Moved > 0.1 | > 1 | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|
| UCF | 1-3 | 8 | 2 | 0 | 0.59 (goofspiel:4:order=random:info=winners:payoff=points) | -14.431 to -14.431 |
| UC | 1-3 | 8 | 2 | 0 | 0.59 (goofspiel:4:order=random:info=winners:payoff=points) | -14.426 to -14.426 |
| UNDO | 1-3 | 8 | 3 | 0 | 0.59 (goofspiel:4:order=random:info=winners:payoff=points) | -14.469 to -14.469 |
| R/sparse | 1 | 8 | 0 | 0 | 0.00 (goofspiel:4:order=random:info=bids:payoff=points) | -14.753 to -14.753 |
| PDCFR+ | 1 | 8 | 0 | 0 | 0.00 (goofspiel:4:order=random:info=bids:payoff=points) | -11.638 to -11.638 |

**The 5 heavy games with three copies**

| Comparison | Floor | Games | Recorded (one run) | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind in every copy | Second 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 5 | 0.00281 (5) | 0.00281 | 0.00243 | 0.002 to 0.003 | 100% | 3 | 1 | 1 | 0 | 0 | 3 |
| UCF / PDCFR+ | rel | 5 | 0.00278 (5) | 0.00278 | 0.0025 | 0.00235 to 0.00278 | 100% | 3 | 0 | 2 | 0 | 0 | 2 |
| UCF / PDCFR+ | rel2 | 5 | 0.00541 (5) | 0.00541 | 0.00541 | 0.00541 to 0.00541 | 100% | 3 | 0 | 2 | 0 | 0 | 2 |
| UCF / R/sparse | abs | 5 | 2.2 (5) | 2.2 | 1.9 | 1.56 to 2.34 | 0% | 1 | 3 | 1 | 0 | 0 | 0 |
| UCF / R/sparse | rel | 5 | 0.984 (5) | 0.984 | 0.884 | 0.832 to 0.984 | 100% | 1 | 0 | 4 | 0 | 0 | 0 |
| UCF / R/sparse | rel2 | 5 | 1 (5) | 1 | 1 | 1 to 1 | 0% | 0 | 0 | 5 | 0 | 0 | 0 |
| UCF / UC | abs | 5 | 0.981 (5) | 0.981 | 0.971 | 0.732 to 1.29 | 56% | 0 | 0 | 1 | 4 | 0 | 0 |
| UCF / UC | rel | 5 | 1 (5) | 1 | 1 | 0.846 to 1.18 | 34% | 0 | 0 | 4 | 1 | 0 | 0 |
| UCF / UC | rel2 | 5 | 1 (5) | 1 | 1 | 1 to 1 | 0% | 0 | 0 | 5 | 0 | 0 | 0 |
| UCF / UNDO | abs | 5 | 1.06 (5) | 1.06 | 1 | 0.752 to 1.34 | 50% | 0 | 0 | 1 | 4 | 0 | 0 |
| UCF / UNDO | rel | 5 | 1 (5) | 1 | 1 | 0.846 to 1.18 | 33% | 0 | 0 | 4 | 1 | 0 | 0 |
| UCF / UNDO | rel2 | 5 | 1 (5) | 1 | 1 | 1 to 1 | 0% | 0 | 0 | 5 | 0 | 0 | 0 |
| UC / UNDO | abs | 5 | 1.08 (5) | 1.08 | 1.03 | 0.783 to 1.37 | 42% | 0 | 0 | 1 | 4 | 0 | 0 |
| UC / UNDO | rel | 5 | 1 (5) | 1 | 1 | 0.846 to 1.18 | 33% | 0 | 0 | 4 | 1 | 0 | 0 |
| UC / UNDO | rel2 | 5 | 1 (5) | 1 | 1 | 1 to 1 | 0% | 0 | 0 | 5 | 0 | 0 | 0 |

**Per game, the 8 heavy games** (floor abs)

| Game | Budget | UCF: recorded; lowest / median / highest (copies) | UC: recorded; lowest / median / highest (copies) | UNDO: recorded; lowest / median / highest (copies) | R/sparse: recorded; lowest / median / highest (copies) | PDCFR+: recorded; lowest / median / highest (copies) |
|---|---|---|---|---|---|---|
| `goofspiel:4:order=random:info=bids:payoff=points` | 50,000 | -14.31; -14.34 / -14.33 / -14.31 (3) | -14.31; -14.34 / -14.33 / -14.31 (3) | -14.31; -14.34 / -14.33 / -14.31 (3) | -14.94; -14.94 / -14.94 / -14.94 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) |
| `goofspiel:4:order=random:info=winners:payoff=points` | 50,000 | -13.73; -14.32 / -14.07 / -13.73 (3) | -13.73; -14.32 / -14.07 / -13.73 (3) | -13.73; -14.32 / -14.07 / -13.73 (3) | -13.70; -13.70 / -13.70 / -13.70 (1) | -6.53; -6.53 / -6.53 / -6.53 (1) |
| `goofspiel:4:order=random:info=winners:payoff=winloss` | 50,000 | -15.00; -15.00 / -15.00 / -15.00 (3) | -15.00; -15.00 / -15.00 / -15.00 (3) | -15.00; -15.00 / -15.00 / -15.00 (3) | -15.00; -15.00 / -15.00 / -15.00 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) |
| `goofspiel:5:order=fixed:info=bids:payoff=points` | 50,000 | -14.04; -14.04 / -14.04 / -14.00 (3) | -14.00; -14.06 / -14.04 / -14.00 (3) | -14.20; -14.20 / -14.20 / -13.98 (3) | -14.56; -14.56 / -14.56 / -14.56 (1) | -12.94; -12.94 / -12.94 / -12.94 (1) |
| `goofspiel:5:order=fixed:info=winners:payoff=points` | 50,000 | -14.40; -14.55 / -14.40 / -14.27 (3) | -14.40; -14.40 / -14.34 / -14.27 (3) | -14.37; -14.37 / -14.34 / -14.23 (3) | -15.00; -15.00 / -15.00 / -15.00 (1) | -9.26; -9.26 / -9.26 / -9.26 (1) |
| `goofspiel:5:order=fixed:info=winners:payoff=winloss` | 50,000 | -15.00; -15.00 / -15.00 / -15.00 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) | -15.00; -15.00 / -15.00 / -15.00 (2) | -15.00; -15.00 / -15.00 / -15.00 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) |
| `leduc+reveal:0.1+dup:2:0.5:930` | 50,000 | -14.30; -14.30 / -14.30 / -14.30 (1) | -14.30; -14.30 / -14.30 / -14.30 (1) | -14.48; -14.48 / -14.48 / -14.48 (1) | -14.83; -14.83 / -14.83 / -14.83 (1) | -9.28; -9.28 / -9.28 / -9.28 (1) |
| `leduc+reveal:0.3+reveal:0.1` | 50,000 | -14.66; -14.66 / -14.66 / -14.66 (1) | -14.66; -14.66 / -14.66 / -14.66 (1) | -14.66; -14.66 / -14.66 / -14.66 (1) | -15.00; -15.00 / -15.00 / -15.00 (1) | -10.09; -10.09 / -10.09 / -10.09 (1) |

**All 69** (3 heavy games with fewer copies)

| Comparison | Floor | Games | Recorded (one run) | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind in every copy | Second 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 69 | 0.000151 (69) | 0.000149 | 0.00017 | 0.000126 to 0.000238 | 100% | 42 | 1 | 14 | 12 | 0 | 38 |
| UCF / PDCFR+ | rel | 69 | 0.000235 (69) | 0.000233 | 0.000226 | 0.000169 to 0.000297 | 100% | 41 | 0 | 25 | 3 | 0 | 37 |
| UCF / PDCFR+ | rel2 | 69 | 0.000469 (69) | 0.000469 | 0.000454 | 0.000346 to 0.000582 | 100% | 40 | 0 | 27 | 2 | 0 | 36 |
| UCF / R/sparse | abs | 69 | 0.0398 (69) | 0.0386 | 0.0465 | 0.0343 to 0.0645 | 100% | 20 | 7 | 17 | 25 | 0 | 12 |
| UCF / R/sparse | rel | 69 | 0.0469 (69) | 0.0457 | 0.0449 | 0.0336 to 0.0592 | 100% | 19 | 0 | 35 | 15 | 0 | 12 |
| UCF / R/sparse | rel2 | 69 | 0.059 (69) | 0.0588 | 0.0573 | 0.0435 to 0.0736 | 100% | 15 | 0 | 49 | 5 | 0 | 11 |
| UCF / UC | abs | 69 | 1 (69) | 1 | 0.88 | 0.547 to 1.39 | 68% | 0 | 0 | 24 | 45 | 0 | 0 |
| UCF / UC | rel | 69 | 0.996 (69) | 0.996 | 0.876 | 0.581 to 1.32 | 70% | 0 | 0 | 42 | 27 | 0 | 0 |
| UCF / UC | rel2 | 69 | 1 (69) | 1 | 0.887 | 0.613 to 1.28 | 70% | 0 | 0 | 60 | 9 | 0 | 0 |
| UCF / UNDO | abs | 69 | 0.66 (69) | 0.66 | 0.732 | 0.464 to 1.14 | 88% | 1 | 1 | 24 | 43 | 0 | 1 |
| UCF / UNDO | rel | 69 | 0.665 (69) | 0.665 | 0.716 | 0.472 to 1.06 | 92% | 1 | 0 | 43 | 25 | 0 | 1 |
| UCF / UNDO | rel2 | 69 | 0.692 (69) | 0.692 | 0.734 | 0.497 to 1.05 | 92% | 1 | 0 | 60 | 8 | 0 | 1 |
| UC / UNDO | abs | 69 | 0.659 (69) | 0.659 | 0.832 | 0.51 to 1.33 | 74% | 1 | 1 | 23 | 44 | 0 | 1 |
| UC / UNDO | rel | 69 | 0.667 (69) | 0.667 | 0.817 | 0.521 to 1.24 | 78% | 1 | 0 | 42 | 26 | 0 | 1 |
| UC / UNDO | rel2 | 69 | 0.692 (69) | 0.692 | 0.827 | 0.542 to 1.23 | 78% | 1 | 0 | 59 | 9 | 0 | 1 |

**The 66 with copies** (the 61 and the 5 heavy games with three copies)

| Comparison | Floor | Games | Recorded (one run) | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind in every copy | Second 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 66 | 0.000141 (66) | 0.00014 | 0.000161 | 0.000116 to 0.000226 | 100% | 40 | 1 | 13 | 12 | 0 | 36 |
| UCF / PDCFR+ | rel | 66 | 0.000215 (66) | 0.000214 | 0.000207 | 0.000153 to 0.000276 | 100% | 39 | 0 | 24 | 3 | 0 | 35 |
| UCF / PDCFR+ | rel2 | 66 | 0.000425 (66) | 0.000425 | 0.000411 | 0.000309 to 0.000533 | 100% | 38 | 0 | 26 | 2 | 0 | 34 |
| UCF / R/sparse | abs | 66 | 0.0333 (66) | 0.0323 | 0.0392 | 0.0284 to 0.0556 | 100% | 20 | 5 | 16 | 25 | 0 | 12 |
| UCF / R/sparse | rel | 66 | 0.0408 (66) | 0.0397 | 0.039 | 0.029 to 0.0519 | 100% | 19 | 0 | 32 | 15 | 0 | 12 |
| UCF / R/sparse | rel2 | 66 | 0.0519 (66) | 0.0517 | 0.0503 | 0.0378 to 0.0652 | 100% | 15 | 0 | 46 | 5 | 0 | 11 |
| UCF / UC | abs | 66 | 1 (66) | 1 | 0.875 | 0.537 to 1.42 | 67% | 0 | 0 | 21 | 45 | 0 | 0 |
| UCF / UC | rel | 66 | 0.996 (66) | 0.996 | 0.871 | 0.568 to 1.32 | 69% | 0 | 0 | 39 | 27 | 0 | 0 |
| UCF / UC | rel2 | 66 | 1 (66) | 1 | 0.882 | 0.598 to 1.3 | 70% | 0 | 0 | 57 | 9 | 0 | 0 |
| UCF / UNDO | abs | 66 | 0.643 (66) | 0.643 | 0.717 | 0.447 to 1.13 | 88% | 1 | 0 | 22 | 43 | 0 | 1 |
| UCF / UNDO | rel | 66 | 0.653 (66) | 0.653 | 0.705 | 0.458 to 1.06 | 92% | 1 | 0 | 40 | 25 | 0 | 1 |
| UCF / UNDO | rel2 | 66 | 0.681 (66) | 0.681 | 0.723 | 0.479 to 1.05 | 92% | 1 | 0 | 57 | 8 | 0 | 1 |
| UC / UNDO | abs | 66 | 0.642 (66) | 0.642 | 0.82 | 0.494 to 1.35 | 74% | 1 | 0 | 21 | 44 | 0 | 1 |
| UC / UNDO | rel | 66 | 0.655 (66) | 0.655 | 0.81 | 0.504 to 1.26 | 78% | 1 | 0 | 39 | 26 | 0 | 1 |
| UC / UNDO | rel2 | 66 | 0.681 (66) | 0.681 | 0.82 | 0.532 to 1.24 | 78% | 1 | 0 | 56 | 9 | 0 | 1 |

