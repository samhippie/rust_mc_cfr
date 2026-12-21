# Topic 16 follow-up 3: a held-out check of UCF against the published rules

Written by `analysis/f16_heldout_tables.py`.     python analysis/f16_heldout_tables.py screen   # the 10 screen games: writes results/f16-ho-chosen.txt     python analysis/f16_heldout_tables.py          # writes results/f16-heldout-tables.md Games: results/f16-heldout-games.csv (experiments/f16_heldout.py; 30 games drawn with E4's generators and transforms from seeds no earlier game used, 20 to 20,000 nodes, not degenerate; 10 screen games, 20 report games, fixed before any run). Budget 50,000 for every rule. Screen (results/f16-hos.csv, 2 copies: the game scaled by 1 and 1 + 1e-10): each published rule's main parameter at three values: Restarted PCFR+'s fraction (0.25, 1/e, 1/2), the guess weight theta of SAPCFR+ with PDCFR+'s discount (1/6, 1/3, 2/3) and APCFR+'s alpha_max (3, 5, 9). The choice is the value with the best mean rel2 score over the 10 games and their copies; the published value (1/2, 1/3, 5) is kept when it is within 1.25x (0.097 in log10) of the best.

## Screen, the 10 screen games (results/f16-hos.csv)

| parameter | rule | games | mean score rel2 | mean score abs | gm ratio over UCF (rel2) |
|---|---|---|---|---|---|
| fraction | `pcfr+/restart-avg:0.25` | 10 | -13.882 | -14.891 | 1 (1-1) |
| fraction | `pcfr+/restart-avg:0.3679` | 10 | -13.882 | -15.000 | 1 (1-1) |
| fraction | `pcfr+/restart-avg:0.5` | 10 | -13.882 | -15.000 | 1 (1-1) |
| theta | `pdcfr+/guess:cur:1:0.1666666667` | 10 | -12.619 | -13.359 | 18.3 (18.2-18.4) |
| theta | `pdcfr+/guess:cur:1:0.3333333333` | 10 | -13.185 | -14.012 | 4.97 (4.97-4.97) |
| theta | `pdcfr+/guess:cur:1:0.6666666667` | 10 | -13.601 | -14.521 | 1.91 (1.91-1.91) |
| alpha_max | `pcfr+/apc:3` | 10 | -12.853 | -13.602 | 10.7 (10.7-10.7) |
| alpha_max | `pcfr+/apc:5` | 10 | -12.902 | -13.651 | 9.53 (9.53-9.53) |
| alpha_max | `pcfr+/apc:9` | 10 | -12.890 | -13.638 | 9.82 (9.82-9.82) |
| - | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 10 | -13.882 | -15.000 | |
| - | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 10 | -13.882 | -14.995 | |

Chosen: fraction `pcfr+/restart-avg:0.5`, theta `pdcfr+/guess:cur:1:0.6666666667`, alpha_max `pcfr+/apc:5` (results/f16-ho-chosen.txt)

## Report, the 20 report games (results/f16-hor.csv)

| rule | floor | games | copies (rule / UCF) | gm ratio over UCF (5-95% band) | draws with the rule ahead | rule wins in every copy | loses in every copy | depends on the copy | rule 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | rel2 | 20 | 2 / 5 | 4.32 (2.5-7.28) | 0% | 0 | 2 | 2 | 1 |
| R/sparse | abs | 20 | 2 / 5 | 4.49 (2.26-8.9) | 0% | 1 | 2 | 4 | 1 |
| Restarted PCFR+ (1/2) | rel2 | 20 | 2 / 5 | 5.73 (5.28-6) | 0% | 0 | 4 | 0 | 2 |
| Restarted PCFR+ (1/2) | abs | 20 | 2 / 5 | 6.37 (5.5-7.34) | 0% | 2 | 5 | 2 | 2 |
| Restarted PCFR+ (1/e) | rel2 | 20 | 2 / 5 | 2.11 (1.95-2.21) | 0% | 0 | 3 | 0 | 1 |
| Restarted PCFR+ (1/e) | abs | 20 | 2 / 5 | 2.26 (1.92-2.66) | 0% | 1 | 5 | 2 | 1 |
| SAPCFR+ with PDCFR+'s discount (theta 1/3) | rel2 | 20 | 2 / 5 | 82.9 (61.7-111) | 0% | 0 | 7 | 2 | 6 |
| SAPCFR+ with PDCFR+'s discount (theta 1/3) | abs | 20 | 2 / 5 | 137 (93.5-202) | 0% | 1 | 7 | 2 | 6 |
| APCFR+ (alpha_max 5) | rel2 | 20 | 2 / 5 | 33.2 (22.1-48.9) | 0% | 0 | 6 | 2 | 4 |
| APCFR+ (alpha_max 5) | abs | 20 | 2 / 5 | 49.5 (29.1-84.1) | 0% | 1 | 7 | 2 | 4 |
| SAPCFR+ with PDCFR+'s discount (theta 2/3) | rel2 | 20 | 2 / 5 | 22.4 (20.7-23.4) | 0% | 0 | 6 | 1 | 4 |
| SAPCFR+ with PDCFR+'s discount (theta 2/3) | abs | 20 | 2 / 5 | 31.8 (27.7-35.8) | 0% | 1 | 6 | 3 | 4 |

### Per game (rel2; UCF lowest / median / highest copy; the others' median of 2)

| game | nodes | UCF | R/sparse | Restarted PCFR+ (1/2) | Restarted PCFR+ (1/e) | SAPCFR+ with PDCFR+'s discount (theta 1/3) | APCFR+ (alpha_max 5) | SAPCFR+ with PDCFR+'s discount (theta 2/3) |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=1702` | 4801 | -5.95 / -5.89 / -5.74 | -5.38 | -5.45 | -5.54 | -5.71 | -5.81 | -5.41 |
| `signal:seed=98039` | 18271 | -13.19 / -13.19 / -13.19 | -9.01 | -13.19 | -13.19 | -5.24 | -10.16 | -13.19 |
| `signal:seed=72166` | 253 | -13.40 / -13.40 / -13.40 | -13.40 | -13.40 | -13.40 | -13.40 | -13.40 | -13.40 |
| `signal:seed=74131` | 3151 | -13.44 / -13.44 / -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 |
| `signal:seed=20111` | 16741 | -13.28 / -13.28 / -13.28 | -13.28 | -13.28 | -13.28 | -9.39 | -8.68 | -9.59 |
| `signal:seed=24896` | 18271 | -13.28 / -13.28 / -13.28 | -13.28 | -13.28 | -13.28 | -13.28 | -13.28 | -13.28 |
| `duel:seed=43055` | 161 | -14.40 / -14.40 / -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 |
| `duel:seed=14412` | 11053 | -14.40 / -14.34 / -13.65 | -6.25 | -7.40 | -8.55 | -6.06 | -6.57 | -6.16 |
| `duel:seed=69329` | 361 | -14.57 / -14.57 / -14.57 | -14.57 | -14.57 | -14.57 | -7.40 | -7.28 | -7.22 |
| `duel:seed=30484` | 1013 | -14.40 / -14.40 / -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 |
| `duel:seed=33341` | 280 | -14.80 / -14.80 / -14.80 | -14.80 | -14.80 | -14.80 | -12.90 | -14.02 | -14.57 |
| `signal:seed=49181+depth:6` | 505 | -13.70 / -13.70 / -13.70 | -13.70 | -13.70 | -13.70 | -13.70 | -13.70 | -13.70 |
| `liars-dice:4+noise:0.03:99220+noise:0.3:46535` | 8177 | -14.09 / -14.09 / -14.09 | -14.09 | -6.66 | -14.09 | -12.16 | -14.09 | -14.09 |
| `duel:seed=11830+noise:0.03:37217` | 1964 | -14.36 / -14.36 / -14.36 | -14.36 | -14.36 | -14.36 | -7.25 | -7.74 | -7.20 |
| `kuhn+drop:0.25:45266+noise:0.1:53408` | 46 | -14.08 / -14.08 / -14.08 | -14.08 | -14.08 | -14.08 | -14.08 | -14.08 | -14.08 |
| `liars-dice:4+drop:0.25:8993` | 7705 | -14.40 / -14.40 / -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 |
| `duel:seed=30810+mistake:15:0.25:40638` | 10066 | -5.42 / -5.28 / -5.01 | -5.16 | -4.75 | -4.73 | -5.15 | -4.84 | -5.16 |
| `matrix:seed=53396` | 43 | -14.10 / -14.10 / -14.10 | -14.10 | -14.10 | -14.10 | -14.10 | -14.10 | -14.10 |
| `matrix:seed=73649` | 26 | -14.14 / -14.14 / -14.14 | -14.14 | -14.14 | -14.14 | -14.14 | -14.14 | -14.14 |
| `matrix:seed=92635` | 37 | -14.13 / -14.13 / -14.13 | -14.13 | -14.13 | -14.13 | -14.13 | -14.13 | -14.13 |

### The same runs at earlier checkpoints (secondary; rel2)

| rule | at 5,623: gm ratio over UCF (band) | games at the floor, rule / UCF median copy | at 10,000 | at 50,000 |
|---|---|---|---|---|
| R/sparse | 28.8 (27.2-30.6) | 13 / 17 | 14.4 (12.8-16.5) | 4.32 (2.5-7.28) |
| Restarted PCFR+ (1/2) | 57.6 (50.7-66.2) | 11 / 17 | 12.3 (11-14.1) | 5.73 (5.28-6) |
| Restarted PCFR+ (1/e) | 30.2 (28.9-31.9) | 12 / 17 | 9.06 (8.16-10.4) | 2.11 (1.95-2.21) |
| SAPCFR+ with PDCFR+'s discount (theta 1/3) | 1.16e+03 (1.05e+03-1.28e+03) | 9 / 17 | 500 (442-581) | 82.9 (61.7-111) |
| APCFR+ (alpha_max 5) | 1.22e+03 (1.17e+03-1.29e+03) | 9 / 17 | 680 (547-867) | 33.2 (22.1-48.9) |
| SAPCFR+ with PDCFR+'s discount (theta 2/3) | 510 (362-726) | 10 / 17 | 61.8 (55.6-71.1) | 22.4 (20.7-23.4) |

Games at the rel2 floor at 50,000 (median copy): R/sparse 16, Restarted PCFR+ (1/2) 16, Restarted PCFR+ (1/e) 17, SAPCFR+ with PDCFR+'s discount (theta 1/3) 11, APCFR+ (alpha_max 5) 12, SAPCFR+ with PDCFR+'s discount (theta 2/3) 13, UCF 17 (of 20).

## Verdict lines

- rel2: nearest published rule Restarted PCFR+ (1/e) at 2.11 (1.95-2.21) x UCF on the 20; every published rule's ratio: Restarted PCFR+ (1/2) 5.73, Restarted PCFR+ (1/e) 2.11, SAPCFR+ with PDCFR+'s discount (theta 1/3) 82.9, APCFR+ (alpha_max 5) 33.2, SAPCFR+ with PDCFR+'s discount (theta 2/3) 22.4
- abs: nearest published rule Restarted PCFR+ (1/e) at 2.26 (1.92-2.66) x UCF on the 20; every published rule's ratio: Restarted PCFR+ (1/2) 6.37, Restarted PCFR+ (1/e) 2.26, SAPCFR+ with PDCFR+'s discount (theta 1/3) 137, APCFR+ (alpha_max 5) 49.5, SAPCFR+ with PDCFR+'s discount (theta 2/3) 31.8

