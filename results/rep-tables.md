# Rounding copies: UCF against PDCFR+, UC, UNDO and R/sparse

Written by `analysis/rep_tables.py` from results/rep-*.csv(.gz) (`experiments/rep_shift.py`). Each game ran under each rule on several rounding copies: trees that are the same game in exact arithmetic (payoffs shifted by 0, 1e-13, 0.0371, -0.2917 and 0.618 times the payoff range; some sets also on the game scaled by 1.0000000001), so every difference between copies of one rule is rounding alone. Copy `1/0` is the unshifted game, which equals `lab run --jobs 1` with the fixed binary bit for bit.

Scores: log10 min(answer, last iterate) NashConv at the budget. Floor `abs`: 1e-15 (the lab's); floor `rel`: 5e-16 x the payoff range; floor `rel2` (in the all-games tables): 2e-15 x the range, above the most negative NashConv seen on these copies (-1.5e-15 x range, results/rep-mixed.csv). The stalled set leaves out its 8 most expensive games (6 goofspiels and 2 leduc+reveal games, 70% of UCF's time; experiments/rep_shift.py stalled_split). Ratios are geometric means of the first rule's NashConv over the second's (below 1: the first rule is ahead). 'Recorded' is the decision's own single run (old binary; most of these at `--jobs 4`, where 14 of the 39 duels in the 192 got a slightly different tree), with the number of games in brackets. '5-95% over copies': 20,000 draws, each taking one random copy per game and rule. 'Wins/loses in every copy': every copy of the first rule is ahead of (behind) every copy of the second by more than 0.01 in log10; 'ties': all copies of both within 0.01; else 'depends on the copy'. '10x behind, every copy': the first rule's best copy is more than 10x behind the second's worst; 'some copy': its worst copy is more than 10x behind the second's best.

## The 192 mixed games at 5,000 iterations

Copies per rule: UCF 5, UC 5, UNDO 5, R/sparse 5, PDCFR+ 5; 192 games.

**How far rounding alone moves each rule** (spread = highest minus lowest copy, log10, floor abs)

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 192 | 104 | 86 | 24 | 0.524 | 9.14 (liars-dice:sides=5:dice=1-1:wild=1) | -13.880 to -13.721 |
| UC | 5 | 192 | 104 | 85 | 24 | 0.526 | 9.27 (liars-dice:sides=5:dice=1-1:wild=1) | -13.850 to -13.756 |
| UNDO | 5 | 192 | 104 | 86 | 23 | 0.516 | 10.26 (signal:seed=280+mistake:30:0.5:335+noise:0.03:555) | -13.842 to -13.757 |
| R/sparse | 5 | 192 | 84 | 68 | 14 | 0.340 | 10.20 (signal:seed=52) | -12.817 to -12.623 |
| PDCFR+ | 5 | 192 | 65 | 47 | 9 | 0.241 | 11.39 (signal:seed=55) | -11.884 to -11.793 |

Floor rel:

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 192 | 69 | 47 | 17 | 0.367 | 9.14 (liars-dice:sides=5:dice=1-1:wild=1) | -13.584 to -13.430 |
| UC | 5 | 192 | 69 | 46 | 17 | 0.368 | 9.27 (liars-dice:sides=5:dice=1-1:wild=1) | -13.501 to -13.466 |
| UNDO | 5 | 192 | 67 | 47 | 17 | 0.365 | 8.96 (liars-dice:sides=5:dice=1-1:wild=1) | -13.543 to -13.436 |
| R/sparse | 5 | 192 | 45 | 26 | 6 | 0.202 | 9.82 (signal:seed=52) | -12.505 to -12.404 |
| PDCFR+ | 5 | 192 | 34 | 15 | 5 | 0.146 | 9.99 (signal:seed=55) | -11.592 to -11.554 |

**All games** (192 games)

| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 192 | 0.0102 (192) | 0.0106 | 0.0105 | 0.00857 to 0.0129 | 100% | 66 | 6 | 66 | 54 | 0 / 10 | 58 / 67 |
| UCF / PDCFR+ | rel | 192 | 0.0118 (192) | 0.0123 | 0.012 | 0.00994 to 0.0145 | 100% | 65 | 2 | 101 | 24 | 0 / 1 | 57 / 63 |
| UCF / PDCFR+ | rel2 | 192 | 0.0158 (192) | 0.0165 | 0.016 | 0.0134 to 0.0191 | 100% | 65 | 0 | 121 | 6 | 0 / 1 | 55 / 60 |
| UCF / UC | abs | 192 | 0.985 (192) | 0.985 | 0.971 | 0.77 to 1.22 | 58% | 0 | 0 | 88 | 104 | 0 / 24 | 0 / 24 |
| UCF / UC | rel | 192 | 0.999 (192) | 0.999 | 0.977 | 0.786 to 1.21 | 57% | 0 | 0 | 123 | 69 | 0 / 17 | 0 / 17 |
| UCF / UC | rel2 | 192 | 1 (192) | 1 | 0.978 | 0.798 to 1.2 | 57% | 0 | 0 | 162 | 30 | 0 / 17 | 0 / 17 |
| UCF / UNDO | abs | 192 | 0.838 (192) | 0.838 | 0.955 | 0.755 to 1.21 | 62% | 1 | 0 | 87 | 104 | 0 / 23 | 0 / 24 |
| UCF / UNDO | rel | 192 | 0.859 (192) | 0.859 | 0.955 | 0.766 to 1.19 | 63% | 1 | 0 | 123 | 68 | 0 / 16 | 0 / 17 |
| UCF / UNDO | rel2 | 192 | 0.863 (192) | 0.863 | 0.952 | 0.776 to 1.17 | 65% | 1 | 0 | 162 | 29 | 0 / 16 | 0 / 17 |
| UCF / R/sparse | abs | 192 | 0.0871 (192) | 0.0913 | 0.0847 | 0.0686 to 0.104 | 100% | 43 | 8 | 71 | 70 | 3 / 13 | 31 / 45 |
| UCF / R/sparse | rel | 192 | 0.0961 (192) | 0.101 | 0.0929 | 0.0759 to 0.113 | 100% | 41 | 4 | 108 | 39 | 3 / 3 | 30 / 40 |
| UCF / R/sparse | rel2 | 192 | 0.109 (192) | 0.114 | 0.105 | 0.0869 to 0.125 | 100% | 38 | 3 | 142 | 9 | 3 / 3 | 30 / 38 |
| UC / UNDO | abs | 192 | 0.851 (192) | 0.851 | 0.983 | 0.776 to 1.25 | 55% | 1 | 0 | 87 | 104 | 0 / 22 | 0 / 23 |
| UC / UNDO | rel | 192 | 0.86 (192) | 0.86 | 0.978 | 0.775 to 1.22 | 56% | 1 | 0 | 123 | 68 | 0 / 16 | 0 / 17 |
| UC / UNDO | rel2 | 192 | 0.863 (192) | 0.863 | 0.974 | 0.788 to 1.2 | 58% | 1 | 0 | 162 | 29 | 0 / 16 | 0 / 17 |
| UNDO / R/sparse | abs | 192 | 0.104 (192) | 0.109 | 0.0887 | 0.0711 to 0.11 | 100% | 41 | 8 | 72 | 71 | 3 / 11 | 31 / 45 |
| UNDO / R/sparse | rel | 192 | 0.112 (192) | 0.117 | 0.0973 | 0.0789 to 0.119 | 100% | 39 | 4 | 109 | 40 | 3 / 3 | 29 / 40 |
| UNDO / R/sparse | rel2 | 192 | 0.126 (192) | 0.132 | 0.11 | 0.0908 to 0.133 | 100% | 36 | 3 | 142 | 11 | 3 / 3 | 29 / 38 |

**Half A** (96 games)

| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 96 | 0.0132 (96) | 0.0137 | 0.0127 | 0.00916 to 0.0174 | 100% | 31 | 3 | 39 | 23 | 0 / 7 | 27 / 31 |
| UCF / PDCFR+ | rel | 96 | 0.0147 (96) | 0.0153 | 0.0143 | 0.0106 to 0.0193 | 100% | 30 | 0 | 55 | 11 | 0 / 1 | 27 / 30 |
| UCF / UC | abs | 96 | 1.01 (96) | 1.01 | 0.997 | 0.728 to 1.36 | 51% | 0 | 0 | 51 | 45 | 0 / 12 | 0 / 12 |
| UCF / UC | rel | 96 | 1 (96) | 1 | 0.996 | 0.735 to 1.35 | 51% | 0 | 0 | 70 | 26 | 0 / 9 | 0 / 9 |
| UCF / UNDO | abs | 96 | 0.964 (96) | 0.964 | 0.996 | 0.725 to 1.37 | 51% | 1 | 0 | 50 | 45 | 0 / 12 | 0 / 12 |
| UCF / UNDO | rel | 96 | 0.958 (96) | 0.958 | 0.994 | 0.73 to 1.35 | 52% | 1 | 0 | 70 | 25 | 0 / 9 | 0 / 9 |
| UCF / R/sparse | abs | 96 | 0.0637 (96) | 0.0663 | 0.0592 | 0.0433 to 0.0794 | 100% | 23 | 2 | 41 | 30 | 0 / 6 | 16 / 22 |
| UCF / R/sparse | rel | 96 | 0.0683 (96) | 0.0711 | 0.0633 | 0.0467 to 0.084 | 100% | 22 | 0 | 59 | 15 | 0 / 0 | 15 / 22 |
| UC / UNDO | abs | 96 | 0.959 (96) | 0.959 | 0.999 | 0.732 to 1.37 | 50% | 1 | 0 | 50 | 45 | 0 / 12 | 0 / 12 |
| UC / UNDO | rel | 96 | 0.954 (96) | 0.954 | 0.998 | 0.733 to 1.36 | 50% | 1 | 0 | 70 | 25 | 0 / 9 | 0 / 9 |
| UNDO / R/sparse | abs | 96 | 0.0661 (96) | 0.0688 | 0.0594 | 0.0436 to 0.0797 | 100% | 22 | 2 | 41 | 31 | 0 / 5 | 17 / 22 |
| UNDO / R/sparse | rel | 96 | 0.0713 (96) | 0.0742 | 0.0637 | 0.0471 to 0.0844 | 100% | 21 | 0 | 59 | 16 | 0 / 0 | 15 / 22 |

**Half B** (96 games)

| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 96 | 0.00786 (96) | 0.00825 | 0.0087 | 0.00682 to 0.0112 | 100% | 35 | 3 | 27 | 31 | 0 / 3 | 31 / 36 |
| UCF / PDCFR+ | rel | 96 | 0.00947 (96) | 0.00993 | 0.0101 | 0.00804 to 0.0127 | 100% | 35 | 2 | 46 | 13 | 0 / 0 | 30 / 33 |
| UCF / UC | abs | 96 | 0.965 (96) | 0.965 | 0.946 | 0.675 to 1.33 | 61% | 0 | 0 | 37 | 59 | 0 / 12 | 0 / 12 |
| UCF / UC | rel | 96 | 0.994 (96) | 0.994 | 0.958 | 0.7 to 1.32 | 59% | 0 | 0 | 53 | 43 | 0 / 8 | 0 / 8 |
| UCF / UNDO | abs | 96 | 0.729 (96) | 0.729 | 0.915 | 0.644 to 1.3 | 66% | 0 | 0 | 37 | 59 | 0 / 11 | 0 / 12 |
| UCF / UNDO | rel | 96 | 0.771 (96) | 0.771 | 0.917 | 0.665 to 1.26 | 67% | 0 | 0 | 53 | 43 | 0 / 7 | 0 / 8 |
| UCF / R/sparse | abs | 96 | 0.119 (96) | 0.126 | 0.121 | 0.0898 to 0.159 | 100% | 20 | 6 | 30 | 40 | 3 / 7 | 15 / 23 |
| UCF / R/sparse | rel | 96 | 0.135 (96) | 0.143 | 0.136 | 0.103 to 0.175 | 100% | 19 | 4 | 49 | 24 | 3 / 3 | 15 / 18 |
| UC / UNDO | abs | 96 | 0.755 (96) | 0.755 | 0.968 | 0.671 to 1.38 | 55% | 0 | 0 | 37 | 59 | 0 / 10 | 0 / 11 |
| UC / UNDO | rel | 96 | 0.775 (96) | 0.775 | 0.957 | 0.687 to 1.33 | 58% | 0 | 0 | 53 | 43 | 0 / 7 | 0 / 8 |
| UNDO / R/sparse | abs | 96 | 0.164 (96) | 0.173 | 0.132 | 0.0959 to 0.181 | 100% | 19 | 6 | 31 | 40 | 3 / 6 | 14 / 23 |
| UNDO / R/sparse | rel | 96 | 0.175 (96) | 0.185 | 0.149 | 0.111 to 0.197 | 100% | 18 | 4 | 50 | 24 | 3 / 3 | 14 / 18 |

Games where UCF against PDCFR+ depends on the copy (54; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | PDCFR+ copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=55` | -15.00, -14.89, -13.75 | -15.00, -14.15, -3.61 |
| `liars-dice:sides=5:dice=1-1:wild=1` | -15.00, -15.00, -5.86 | -13.47, -13.29, -11.43 |
| `duel:seed=24` | -8.16, -6.32, -5.19 | -5.31, -5.31, -5.31 |
| `liars-dice:4+mistake:100:0.5:258` | -15.00, -15.00, -13.15 | -15.00, -15.00, -13.55 |
| `liars-dice:4+mistake:30:1:896` | -15.00, -14.45, -13.52 | -15.00, -15.00, -14.15 |
| `goofspiel:4:order=random+mistake:30:0.25:927+depth:4` | -14.29, -14.14, -13.45 | -15.00, -14.88, -13.55 |
| `kuhn+mistake:100:0.25:953` | -15.00, -15.00, -13.85 | -15.00, -15.00, -13.55 |
| `signal:seed=21` | -15.00, -13.82, -13.71 | -15.00, -15.00, -15.00 |
| `goofspiel:4:info=winners+drop:0.5:821` | -15.00, -15.00, -15.00 | -15.00, -15.00, -13.76 |
| `signal:seed=318+mistake:100:1:912` | -13.85, -13.51, -13.51 | -15.00, -15.00, -13.85 |
| `leduc+depth:6` | -15.00, -15.00, -14.05 | -15.00, -15.00, -14.75 |
| `signal:seed=73` | -15.00, -15.00, -14.45 | -15.00, -15.00, -14.05 |
| `signal:seed=65` | -15.00, -14.82, -14.27 | -15.00, -15.00, -14.57 |
| `signal:seed=18` | -15.00, -15.00, -15.00 | -15.00, -14.75, -14.29 |
| `signal:seed=16` | -15.00, -15.00, -14.57 | -15.00, -15.00, -14.35 |
| `matrix:seed=38` | -15.00, -14.95, -14.40 | -15.00, -15.00, -14.88 |
| `signal:seed=10` | -15.00, -15.00, -14.88 | -15.00, -15.00, -14.40 |
| `signal:seed=17` | -15.00, -15.00, -15.00 | -15.00, -15.00, -14.40 |
| `goofspiel:4:info=winners+mistake:15:1:622+skew:0.5:597` | -15.00, -14.93, -14.45 | -15.00, -15.00, -14.45 |
| `leduc+drop:0.5:452+mistake:30:1:365` | -15.00, -15.00, -14.45 | -15.00, -15.00, -14.45 |
| `signal:seed=113+noise:0.1:119+depth:6` | -15.00, -15.00, -14.57 | -15.00, -15.00, -14.45 |
| `signal:seed=42` | -15.00, -15.00, -14.75 | -15.00, -15.00, -14.45 |
| `signal:seed=45` | -15.00, -15.00, -14.45 | -15.00, -14.75, -14.45 |
| `signal:seed=68` | -15.00, -15.00, -14.45 | -15.00, -15.00, -15.00 |
| `matrix:seed=25` | -15.00, -14.51, -14.50 | -15.00, -15.00, -15.00 |

Games where UCF against UNDO depends on the copy (104; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UNDO copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -15.00, -14.75, -7.01 | -15.00, -13.50, -4.74 |
| `liars-dice:sides=5:dice=1-1:wild=1` | -15.00, -15.00, -5.86 | -15.00, -15.00, -6.04 |
| `signal:seed=34` | -14.11, -9.27, -6.42 | -14.11, -9.27, -6.42 |
| `signal:seed=5` | -13.17, -7.59, -5.79 | -13.25, -7.59, -6.01 |
| `leduc` | -13.85, -11.86, -8.11 | -13.85, -11.86, -8.11 |
| `leduc+reveal:0.1` | -14.02, -13.85, -10.18 | -14.08, -13.97, -8.77 |
| `signal:seed=6` | -10.29, -8.50, -7.10 | -9.62, -8.27, -7.66 |
| `duel:seed=24` | -8.16, -6.32, -5.19 | -5.98, -5.53, -4.81 |
| `leduc+reveal:0.3+reveal:0.1` | -13.91, -11.89, -11.01 | -13.91, -11.89, -11.01 |
| `duel:seed=65` | -13.67, -11.97, -10.84 | -13.67, -11.97, -10.84 |
| `signal:seed=890+skew:1:891` | -12.18, -10.94, -9.66 | -11.21, -10.45, -9.40 |
| `leduc:suits=3` | -14.22, -13.02, -11.86 | -14.22, -13.02, -11.86 |
| `liars-dice:4+mistake:100:0.5:258` | -15.00, -15.00, -13.15 | -15.00, -15.00, -14.57 |
| `signal:seed=554+mistake:30:1:257` | -7.68, -6.14, -6.00 | -7.68, -6.29, -6.00 |
| `liars-dice:4+mistake:30:1:896` | -15.00, -14.45, -13.52 | -15.00, -14.45, -13.52 |
| `duel:seed=10` | -9.14, -8.53, -7.85 | -9.14, -8.53, -7.85 |
| `signal:seed=21` | -15.00, -13.82, -13.71 | -15.00, -14.03, -13.71 |
| `signal:seed=55` | -15.00, -14.89, -13.75 | -15.00, -15.00, -13.75 |
| `duel:seed=68` | -10.53, -10.37, -9.32 | -10.53, -10.37, -9.32 |
| `duel:seed=56` | -7.35, -6.61, -6.15 | -7.35, -6.61, -6.15 |
| `leduc:ranks=4` | -14.77, -14.31, -13.60 | -14.35, -13.91, -13.73 |
| `kuhn+mistake:100:0.25:953` | -15.00, -15.00, -13.85 | -15.00, -15.00, -13.85 |
| `signal:seed=20` | -15.00, -14.57, -13.85 | -15.00, -14.57, -13.85 |
| `leduc+reveal:0.1+dup:2:0.5:930` | -14.75, -14.12, -13.86 | -14.75, -13.91, -13.73 |
| `duel:seed=55` | -6.80, -6.55, -5.77 | -6.80, -6.55, -5.77 |

Games where UCF against UC depends on the copy (104; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UC copies (lowest, median, highest) |
|---|---|---|
| `liars-dice:sides=5:dice=1-1:wild=1` | -15.00, -15.00, -5.86 | -15.00, -14.81, -5.73 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -15.00, -14.75, -7.01 | -15.00, -13.27, -6.06 |
| `signal:seed=34` | -14.11, -9.27, -6.42 | -14.11, -9.27, -6.42 |
| `signal:seed=5` | -13.17, -7.59, -5.79 | -13.17, -7.59, -5.79 |
| `leduc` | -13.85, -11.86, -8.11 | -13.85, -11.86, -8.11 |
| `leduc+reveal:0.1` | -14.02, -13.85, -10.18 | -14.02, -13.85, -10.18 |
| `signal:seed=6` | -10.29, -8.50, -7.10 | -9.32, -8.50, -7.10 |
| `duel:seed=24` | -8.16, -6.32, -5.19 | -8.16, -5.30, -5.12 |
| `leduc+reveal:0.3+reveal:0.1` | -13.91, -11.89, -11.01 | -13.91, -11.89, -11.01 |
| `duel:seed=65` | -13.67, -11.97, -10.84 | -13.67, -11.97, -10.84 |
| `signal:seed=890+skew:1:891` | -12.18, -10.94, -9.66 | -12.18, -10.94, -9.66 |
| `leduc:suits=3` | -14.22, -13.02, -11.86 | -14.22, -13.02, -11.86 |
| `liars-dice:4+mistake:100:0.5:258` | -15.00, -15.00, -13.15 | -15.00, -15.00, -13.15 |
| `signal:seed=554+mistake:30:1:257` | -7.68, -6.14, -6.00 | -7.68, -6.14, -6.00 |
| `liars-dice:4+mistake:30:1:896` | -15.00, -14.45, -13.52 | -15.00, -14.45, -13.52 |
| `duel:seed=10` | -9.14, -8.53, -7.85 | -9.14, -8.53, -7.85 |
| `signal:seed=21` | -15.00, -13.82, -13.71 | -15.00, -13.82, -13.71 |
| `signal:seed=55` | -15.00, -14.89, -13.75 | -15.00, -14.63, -13.75 |
| `duel:seed=68` | -10.53, -10.37, -9.32 | -10.53, -10.37, -9.32 |
| `duel:seed=56` | -7.35, -6.61, -6.15 | -7.35, -6.61, -6.15 |
| `leduc:ranks=4` | -14.77, -14.31, -13.60 | -14.77, -14.03, -13.60 |
| `kuhn+mistake:100:0.25:953` | -15.00, -15.00, -13.85 | -15.00, -15.00, -13.85 |
| `signal:seed=20` | -15.00, -14.57, -13.85 | -15.00, -14.57, -13.85 |
| `duel:seed=55` | -6.80, -6.55, -5.77 | -6.80, -6.55, -5.77 |
| `leduc+depth:6` | -15.00, -15.00, -14.05 | -15.00, -15.00, -14.05 |

## The 14 hard games at 100,000 iterations

Copies per rule: UCF 5, UC 5, UNDO 5, R/sparse 2, PDCFR+ 2; 14 games.

**How far rounding alone moves each rule** (spread = highest minus lowest copy, log10, floor abs)

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 14 | 14 | 14 | 3 | 1.535 | 7.76 (duel:seed=53) | -13.009 to -12.437 |
| UC | 5 | 14 | 14 | 14 | 4 | 1.573 | 7.76 (duel:seed=53) | -13.044 to -12.423 |
| UNDO | 5 | 14 | 14 | 13 | 6 | 2.363 | 10.24 (signal:seed=30) | -12.381 to -11.443 |
| R/sparse | 2 | 14 | 7 | 3 | 0 | 0.107 | 0.88 (signal:seed=890+skew:1:891) | -8.150 to -8.117 |
| PDCFR+ | 2 | 14 | 6 | 3 | 0 | 0.051 | 0.36 (signal:seed=5) | -7.429 to -7.408 |

Floor rel:

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 14 | 8 | 8 | 2 | 1.136 | 8.24 (duel:seed=53) | -12.701 to -12.082 |
| UC | 5 | 14 | 9 | 9 | 2 | 1.154 | 8.24 (duel:seed=53) | -12.701 to -12.082 |
| UNDO | 5 | 14 | 10 | 8 | 4 | 1.925 | 9.53 (signal:seed=30) | -12.358 to -11.099 |
| R/sparse | 2 | 14 | 6 | 2 | 0 | 0.047 | 0.36 (leduc:bets=2-2) | -7.978 to -7.954 |
| PDCFR+ | 2 | 14 | 6 | 3 | 0 | 0.051 | 0.36 (signal:seed=5) | -7.349 to -7.329 |

**All games** (14 games)

| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 14 | 2.66e-06 (14) | 2.63e-06 | 4.58e-06 | 1.13e-06 to 1.31e-05 | 100% | 11 | 2 | 0 | 1 | 0 / 2 | 10 / 11 |
| UCF / PDCFR+ | rel | 14 | 4.5e-06 (14) | 4.45e-06 | 7.17e-06 | 1.76e-06 to 1.92e-05 | 100% | 11 | 1 | 0 | 2 | 0 / 1 | 10 / 11 |
| UCF / PDCFR+ | rel2 | 14 | 1.2e-05 (14) | 1.2e-05 | 1.77e-05 | 4.68e-06 to 4.48e-05 | 100% | 11 | 1 | 1 | 1 | 0 / 1 | 9 / 10 |
| UCF / UC | abs | 14 | 1.08 (14) | 1.08 | 1.04 | 0.155 to 7.2 | 47% | 0 | 0 | 0 | 14 | 0 / 3 | 0 / 3 |
| UCF / UC | rel | 14 | 1 (14) | 1 | 0.99 | 0.113 to 8.93 | 51% | 0 | 0 | 5 | 9 | 0 / 2 | 0 / 2 |
| UCF / UC | rel2 | 14 | 1 (14) | 1 | 0.995 | 0.125 to 8.03 | 50% | 0 | 0 | 10 | 4 | 0 / 2 | 0 / 2 |
| UCF / UNDO | abs | 14 | 0.209 (14) | 0.209 | 0.172 | 0.0172 to 1.56 | 92% | 1 | 0 | 0 | 13 | 0 / 3 | 1 / 6 |
| UCF / UNDO | rel | 14 | 0.226 (14) | 0.226 | 0.19 | 0.0199 to 1.94 | 93% | 1 | 0 | 4 | 9 | 0 / 2 | 1 / 5 |
| UCF / UNDO | rel2 | 14 | 0.249 (14) | 0.249 | 0.211 | 0.0242 to 1.92 | 93% | 1 | 0 | 8 | 5 | 0 / 2 | 1 / 5 |
| UCF / R/sparse | abs | 14 | 1.4e-05 (14) | 1.38e-05 | 2.38e-05 | 5.85e-06 to 6.96e-05 | 100% | 9 | 2 | 0 | 3 | 0 / 2 | 8 / 9 |
| UCF / R/sparse | rel | 14 | 1.81e-05 (14) | 1.79e-05 | 3.04e-05 | 7.49e-06 to 8.12e-05 | 100% | 9 | 1 | 1 | 3 | 0 / 1 | 8 / 9 |
| UCF / R/sparse | rel2 | 14 | 3.95e-05 (14) | 3.95e-05 | 6.17e-05 | 1.64e-05 to 0.000156 | 100% | 9 | 1 | 3 | 1 | 0 / 1 | 8 / 9 |
| UC / UNDO | abs | 14 | 0.193 (14) | 0.193 | 0.165 | 0.0179 to 1.51 | 92% | 1 | 0 | 0 | 13 | 0 / 4 | 1 / 7 |
| UC / UNDO | rel | 14 | 0.226 (14) | 0.226 | 0.192 | 0.0193 to 1.96 | 93% | 1 | 0 | 4 | 9 | 0 / 2 | 1 / 5 |
| UC / UNDO | rel2 | 14 | 0.249 (14) | 0.249 | 0.212 | 0.0247 to 1.91 | 93% | 1 | 0 | 8 | 5 | 0 / 2 | 1 / 5 |
| UNDO / R/sparse | abs | 14 | 6.71e-05 (14) | 6.63e-05 | 0.000138 | 2.78e-05 to 0.000832 | 100% | 6 | 3 | 0 | 5 | 0 / 4 | 5 / 8 |
| UNDO / R/sparse | rel | 14 | 8.02e-05 (14) | 7.93e-05 | 0.000159 | 3.28e-05 to 0.000819 | 100% | 6 | 2 | 1 | 5 | 0 / 3 | 5 / 8 |
| UNDO / R/sparse | rel2 | 14 | 0.000159 (14) | 0.000159 | 0.000292 | 6.56e-05 to 0.00136 | 100% | 6 | 2 | 3 | 3 | 0 / 3 | 5 / 8 |

Games where UCF against PDCFR+ depends on the copy (1; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | PDCFR+ copies (lowest, median, highest) |
|---|---|---|
| `leduc+noise:0.1:953+skew:2:122` | -6.28, -6.19, -5.97 | -5.97, -5.96, -5.96 |

Games where UCF against UNDO depends on the copy (13; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UNDO copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=30` | -14.88, -14.36, -14.01 | -14.93, -14.55, -4.69 |
| `duel:seed=53` | -15.00, -7.24, -7.24 | -15.00, -7.35, -7.24 |
| `duel:seed=27` | -14.59, -9.06, -8.80 | -14.91, -14.20, -8.44 |
| `signal:seed=34` | -15.00, -14.02, -13.67 | -15.00, -14.02, -13.67 |
| `signal:seed=9` | -6.71, -6.33, -5.92 | -6.62, -6.03, -5.40 |
| `signal:seed=19` | -14.64, -14.47, -14.05 | -14.95, -14.30, -13.82 |
| `leduc+skew:2:883+drop:0.25:838` | -14.52, -13.89, -13.64 | -14.52, -13.89, -13.64 |
| `signal:seed=890+skew:1:891` | -14.48, -14.44, -14.15 | -14.70, -14.57, -13.85 |
| `signal:seed=5` | -14.88, -14.45, -14.05 | -15.00, -14.88, -14.15 |
| `leduc:cap=1` | -15.00, -14.53, -14.45 | -15.00, -14.33, -14.21 |
| `leduc+noise:0.1:953+skew:2:122` | -6.28, -6.19, -5.97 | -6.30, -6.20, -5.54 |
| `signal:seed=63` | -14.67, -14.27, -14.15 | -14.67, -14.27, -14.15 |
| `duel:seed=51` | -15.00, -14.97, -14.84 | -15.00, -14.97, -14.84 |

Games where UCF against UC depends on the copy (14; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UC copies (lowest, median, highest) |
|---|---|---|
| `duel:seed=53` | -15.00, -7.24, -7.24 | -15.00, -7.32, -7.24 |
| `duel:seed=27` | -14.59, -9.06, -8.80 | -14.59, -9.06, -8.80 |
| `signal:seed=19` | -14.64, -14.47, -14.05 | -15.00, -14.61, -13.67 |
| `signal:seed=34` | -15.00, -14.02, -13.67 | -15.00, -14.02, -13.67 |
| `signal:seed=30` | -14.88, -14.36, -14.01 | -15.00, -14.56, -14.07 |
| `leduc+skew:2:883+drop:0.25:838` | -14.52, -13.89, -13.64 | -14.52, -13.89, -13.64 |
| `signal:seed=5` | -14.88, -14.45, -14.05 | -14.88, -14.45, -14.05 |
| `leduc:bets=2-2` | -15.00, -14.88, -14.21 | -15.00, -14.81, -14.57 |
| `signal:seed=9` | -6.71, -6.33, -5.92 | -6.71, -6.33, -5.92 |
| `leduc:cap=1` | -15.00, -14.53, -14.45 | -15.00, -14.53, -14.45 |
| `signal:seed=63` | -14.67, -14.27, -14.15 | -14.67, -14.27, -14.15 |
| `leduc+noise:0.1:953+skew:2:122` | -6.28, -6.19, -5.97 | -6.28, -6.19, -5.87 |
| `signal:seed=890+skew:1:891` | -14.48, -14.44, -14.15 | -14.48, -14.44, -14.15 |
| `duel:seed=51` | -15.00, -14.97, -14.84 | -15.00, -14.97, -14.84 |

## E11's stalled games at 50,000 iterations: the 61 cheaper of the 69

Copies per rule: UCF 5, UC 5, UNDO 5, R/sparse 2, PDCFR+ 2; 61 games.

**How far rounding alone moves each rule** (spread = highest minus lowest copy, log10, floor abs)

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 61 | 40 | 40 | 7 | 0.749 | 7.99 (signal:seed=280+mistake:30:0.5:335+noise:0.03:555) | -14.275 to -14.145 |
| UC | 5 | 61 | 41 | 41 | 10 | 0.950 | 7.68 (signal:seed=280+mistake:30:0.5:335+noise:0.03:555) | -14.276 to -14.058 |
| UNDO | 5 | 61 | 39 | 38 | 7 | 0.765 | 10.31 (signal:seed=30) | -14.178 to -13.907 |
| R/sparse | 2 | 61 | 28 | 13 | 0 | 0.078 | 0.72 (leduc:suits=3) | -12.686 to -12.634 |
| PDCFR+ | 2 | 61 | 15 | 4 | 0 | 0.018 | 0.20 (signal:seed=31) | -10.315 to -10.313 |

Floor rel:

| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |
|---|---|---|---|---|---|---|---|---|
| UCF | 5 | 61 | 24 | 20 | 5 | 0.466 | 6.62 (duel:seed=27) | -13.930 to -13.786 |
| UC | 5 | 61 | 26 | 22 | 7 | 0.658 | 6.66 (leduc:bets=2-2) | -13.856 to -13.699 |
| UNDO | 5 | 61 | 20 | 19 | 5 | 0.516 | 9.53 (signal:seed=30) | -13.849 to -13.540 |
| R/sparse | 2 | 61 | 16 | 4 | 0 | 0.019 | 0.40 (duel:seed=10) | -12.335 to -12.324 |
| PDCFR+ | 2 | 61 | 11 | 1 | 0 | 0.009 | 0.19 (leduc:bets=2-2) | -10.078 to -10.077 |

**All games** (61 games)

| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UCF / PDCFR+ | abs | 61 | 0.000111 (61) | 0.000109 | 0.000129 | 9.1e-05 to 0.000185 | 100% | 37 | 0 | 12 | 12 | 0 / 2 | 33 / 33 |
| UCF / PDCFR+ | rel | 61 | 0.000175 (61) | 0.000173 | 0.000169 | 0.000122 to 0.00023 | 100% | 36 | 0 | 22 | 3 | 0 / 2 | 33 / 33 |
| UCF / PDCFR+ | rel2 | 61 | 0.000345 (61) | 0.000345 | 0.000333 | 0.000246 to 0.000442 | 100% | 35 | 0 | 24 | 2 | 0 / 2 | 32 / 32 |
| UCF / UC | abs | 61 | 1 (61) | 1 | 0.867 | 0.508 to 1.46 | 67% | 0 | 0 | 20 | 41 | 0 / 8 | 0 / 9 |
| UCF / UC | rel | 61 | 0.996 (61) | 0.996 | 0.861 | 0.541 to 1.36 | 70% | 0 | 0 | 35 | 26 | 0 / 5 | 0 / 7 |
| UCF / UC | rel2 | 61 | 1 (61) | 1 | 0.873 | 0.57 to 1.32 | 70% | 0 | 0 | 52 | 9 | 0 / 5 | 0 / 7 |
| UCF / UNDO | abs | 61 | 0.618 (61) | 0.618 | 0.698 | 0.416 to 1.14 | 88% | 1 | 0 | 21 | 39 | 0 / 8 | 1 / 7 |
| UCF / UNDO | rel | 61 | 0.63 (61) | 0.63 | 0.685 | 0.428 to 1.05 | 92% | 1 | 0 | 36 | 24 | 0 / 5 | 1 / 6 |
| UCF / UNDO | rel2 | 61 | 0.66 (61) | 0.66 | 0.704 | 0.45 to 1.06 | 92% | 1 | 0 | 52 | 8 | 0 / 5 | 1 / 6 |
| UCF / R/sparse | abs | 61 | 0.0236 (61) | 0.0229 | 0.0285 | 0.0202 to 0.0413 | 100% | 19 | 2 | 15 | 25 | 0 / 6 | 12 / 14 |
| UCF / R/sparse | rel | 61 | 0.0314 (61) | 0.0305 | 0.0302 | 0.0217 to 0.0411 | 100% | 18 | 0 | 28 | 15 | 0 / 4 | 12 / 14 |
| UCF / R/sparse | rel2 | 61 | 0.0407 (61) | 0.0406 | 0.0394 | 0.0289 to 0.0522 | 100% | 15 | 0 | 41 | 5 | 0 / 4 | 11 / 13 |
| UC / UNDO | abs | 61 | 0.616 (61) | 0.616 | 0.805 | 0.465 to 1.38 | 74% | 1 | 0 | 20 | 40 | 0 / 10 | 1 / 8 |
| UC / UNDO | rel | 61 | 0.633 (61) | 0.633 | 0.796 | 0.474 to 1.29 | 78% | 1 | 0 | 35 | 25 | 0 / 6 | 1 / 6 |
| UC / UNDO | rel2 | 61 | 0.66 (61) | 0.66 | 0.807 | 0.501 to 1.26 | 78% | 1 | 0 | 51 | 9 | 0 / 6 | 1 / 6 |
| UNDO / R/sparse | abs | 61 | 0.0383 (61) | 0.037 | 0.0409 | 0.0295 to 0.0619 | 100% | 18 | 4 | 16 | 23 | 0 / 5 | 11 / 14 |
| UNDO / R/sparse | rel | 61 | 0.0498 (61) | 0.0484 | 0.0441 | 0.0323 to 0.0663 | 100% | 16 | 2 | 30 | 13 | 0 / 3 | 11 / 13 |
| UNDO / R/sparse | rel2 | 61 | 0.0617 (61) | 0.0615 | 0.0559 | 0.0415 to 0.0815 | 100% | 13 | 1 | 42 | 5 | 0 / 3 | 10 / 12 |

Games where UCF against PDCFR+ depends on the copy (12; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | PDCFR+ copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -15.00, -15.00, -7.01 | -15.00, -15.00, -15.00 |
| `signal:seed=9` | -6.67, -6.33, -4.99 | -6.47, -6.42, -6.37 |
| `signal:seed=49` | -15.00, -14.95, -14.15 | -15.00, -15.00, -15.00 |
| `signal:seed=22` | -15.00, -14.93, -14.45 | -15.00, -15.00, -15.00 |
| `signal:seed=7` | -15.00, -14.98, -14.45 | -15.00, -15.00, -15.00 |
| `signal:seed=20` | -15.00, -14.84, -14.52 | -15.00, -15.00, -15.00 |
| `goofspiel:4:info=winners+mistake:100:1:166` | -15.00, -15.00, -14.57 | -15.00, -15.00, -15.00 |
| `signal:seed=1` | -15.00, -14.94, -14.65 | -14.65, -14.64, -14.62 |
| `signal:seed=13` | -15.00, -15.00, -14.75 | -15.00, -15.00, -14.99 |
| `signal:seed=48` | -15.00, -14.91, -14.75 | -15.00, -14.94, -14.89 |
| `matrix:seed=27` | -15.00, -15.00, -14.81 | -15.00, -15.00, -15.00 |
| `signal:seed=29` | -15.00, -15.00, -14.81 | -14.82, -14.74, -14.65 |

Games where UCF against UNDO depends on the copy (39; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UNDO copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=30` | -14.84, -14.35, -14.01 | -15.00, -14.52, -4.69 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -15.00, -15.00, -7.01 | -15.00, -15.00, -15.00 |
| `duel:seed=27` | -14.59, -8.49, -7.97 | -14.22, -11.54, -8.19 |
| `signal:seed=554+mistake:30:1:257` | -15.00, -13.75, -8.44 | -15.00, -13.64, -8.60 |
| `duel:seed=24` | -15.00, -14.75, -10.28 | -14.61, -9.62, -8.44 |
| `signal:seed=9` | -6.67, -6.33, -4.99 | -6.48, -6.41, -5.13 |
| `leduc+skew:2:883+drop:0.25:838` | -14.88, -13.89, -13.64 | -14.88, -13.89, -13.64 |
| `signal:seed=19` | -14.52, -14.37, -13.85 | -14.72, -14.39, -13.67 |
| `signal:seed=5` | -14.95, -14.10, -13.92 | -14.97, -14.17, -14.15 |
| `leduc:cap=1` | -15.00, -14.47, -14.05 | -14.75, -14.57, -14.27 |
| `leduc:ranks=4` | -15.00, -14.93, -14.10 | -15.00, -14.98, -14.06 |
| `signal:seed=6` | -14.36, -14.02, -13.45 | -15.00, -14.31, -14.16 |
| `leduc` | -14.63, -14.09, -13.77 | -14.63, -14.09, -13.77 |
| `signal:seed=49` | -15.00, -14.95, -14.15 | -15.00, -14.95, -14.15 |
| `signal:seed=890+skew:1:891` | -14.34, -14.27, -14.02 | -14.72, -14.29, -13.97 |
| `duel:seed=53` | -7.96, -7.87, -7.24 | -7.96, -7.87, -7.24 |
| `leduc+reveal:0.1` | -14.56, -14.10, -13.85 | -14.62, -14.35, -13.97 |
| `signal:seed=63` | -14.67, -14.21, -14.04 | -14.67, -14.21, -14.04 |
| `leduc:suits=3` | -14.75, -14.44, -14.15 | -14.75, -14.44, -14.15 |
| `signal:seed=22` | -15.00, -14.93, -14.45 | -15.00, -14.93, -14.45 |
| `signal:seed=7` | -15.00, -14.98, -14.45 | -15.00, -14.98, -14.45 |
| `signal:seed=20` | -15.00, -14.84, -14.52 | -15.00, -14.84, -14.52 |
| `goofspiel:4:info=winners+mistake:100:1:166` | -15.00, -15.00, -14.57 | -15.00, -15.00, -14.57 |
| `signal:seed=44` | -14.94, -14.75, -14.57 | -14.94, -14.75, -14.57 |
| `signal:seed=1` | -15.00, -14.94, -14.65 | -15.00, -15.00, -14.76 |

Games where UCF against UC depends on the copy (41; largest copy spread first, at most 25, floor abs):

| Game | UCF copies (lowest, median, highest) | UC copies (lowest, median, highest) |
|---|---|---|
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -15.00, -15.00, -7.01 | -15.00, -15.00, -7.32 |
| `leduc:bets=2-2` | -15.00, -14.71, -14.15 | -15.00, -14.85, -7.39 |
| `duel:seed=27` | -14.59, -8.49, -7.97 | -14.59, -8.49, -7.97 |
| `signal:seed=554+mistake:30:1:257` | -15.00, -13.75, -8.44 | -15.00, -13.75, -8.44 |
| `duel:seed=24` | -15.00, -14.75, -10.28 | -15.00, -11.69, -9.59 |
| `liars-dice:sides=5:dice=1-1:wild=1` | -15.00, -15.00, -15.00 | -15.00, -15.00, -10.37 |
| `signal:seed=9` | -6.67, -6.33, -4.99 | -6.67, -6.33, -4.99 |
| `signal:seed=19` | -14.52, -14.37, -13.85 | -15.00, -14.47, -13.67 |
| `leduc+skew:2:883+drop:0.25:838` | -14.88, -13.89, -13.64 | -14.88, -13.89, -13.64 |
| `signal:seed=5` | -14.95, -14.10, -13.92 | -14.95, -14.10, -13.92 |
| `leduc:cap=1` | -15.00, -14.47, -14.05 | -15.00, -14.47, -14.05 |
| `signal:seed=6` | -14.36, -14.02, -13.45 | -14.36, -14.15, -13.71 |
| `leduc:ranks=4` | -15.00, -14.93, -14.10 | -15.00, -14.93, -14.10 |
| `leduc` | -14.63, -14.09, -13.77 | -14.63, -14.09, -13.77 |
| `signal:seed=49` | -15.00, -14.95, -14.15 | -15.00, -14.95, -14.15 |
| `signal:seed=30` | -14.84, -14.35, -14.01 | -14.75, -14.60, -14.07 |
| `duel:seed=53` | -7.96, -7.87, -7.24 | -7.96, -7.87, -7.24 |
| `leduc+reveal:0.1` | -14.56, -14.10, -13.85 | -14.56, -14.10, -13.85 |
| `signal:seed=63` | -14.67, -14.21, -14.04 | -14.67, -14.21, -14.04 |
| `leduc:suits=3` | -14.75, -14.44, -14.15 | -14.75, -14.44, -14.15 |
| `signal:seed=22` | -15.00, -14.93, -14.45 | -15.00, -14.93, -14.45 |
| `signal:seed=7` | -15.00, -14.98, -14.45 | -15.00, -14.98, -14.45 |
| `leduc+noise:0.1:953+skew:2:122` | -6.20, -6.09, -5.96 | -6.20, -6.07, -5.73 |
| `signal:seed=20` | -15.00, -14.84, -14.52 | -15.00, -14.84, -14.52 |
| `goofspiel:4:info=winners+mistake:100:1:166` | -15.00, -15.00, -14.57 | -15.00, -15.00, -14.57 |

