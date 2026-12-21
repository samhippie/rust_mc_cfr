# Topic 16 follow-up 5: floors scaled per infoset

Written by `analysis/f16_floors.py`. The reach-scaled floor's unit at an infoset is the payoff range times the infoset's counterfactual reach in its latest pass (chance's and the other player's reach, summed over the infoset's histories): the size the infoset's counterfactual regrets have. MI-SPCFR+'s floor is count x unit / ETA (count: iterations, or with `local` the infoset's own updates); Smooth PCFR+'s is K x unit. The last-pass versions (topic 14) use the L1 size of the regrets the infoset's last pass added (`/mi:...:rel`), or for Smooth the largest such size so far (`/chop:K` without `:abs`). Screen (half A at 5,000, 2 copies, results/f16-fu5a.csv): pcfr+/mi:ETA:reach and pcfr+/mi:ETA:local:reach at ETA 1, 100, 10000, and pcfr+/chop:K:reach at K 0.001, 0.01, 0.1. Each family's choice is the level with the best mean rel2 score over half A's games and copies; a level within 1.25x (0.097 in log10) of the best that is larger (a stronger floor: smaller ETA or larger K) is preferred, so the floor is kept where it costs nothing. Report (half B at 5,000, 2 copies, results/f16-fu5b.csv): the chosen levels, MI at ETA 1 with the reach unit (the published eta), the last-pass versions at the same levels and PCFR+. 

## Screen, half A at 5,000 (results/f16-fu5a.csv, 2 copies)

| family | level | rule | games | mean score rel2 | mean score abs |
|---|---|---|---|---|---|
| mi | 1 | `pcfr+/mi:reach` | 96 | -5.776 | -5.824 |
| mi | 100 | `pcfr+/mi:100:reach` | 96 | -7.275 | -7.363 |
| mi | 10000 | `pcfr+/mi:10000:reach` | 96 | -9.056 | -9.421 |
| mi_local | 1 | `pcfr+/mi:local:reach` | 96 | -1.696 | -1.696 |
| mi_local | 100 | `pcfr+/mi:100:local:reach` | 96 | -3.616 | -3.641 |
| mi_local | 10000 | `pcfr+/mi:10000:local:reach` | 96 | -8.413 | -8.701 |
| chop | 0.1 | `pcfr+/chop:0.1:reach` | 96 | -11.287 | -11.876 |
| chop | 0.01 | `pcfr+/chop:0.01:reach` | 96 | -11.294 | -11.916 |
| chop | 0.001 | `pcfr+/chop:0.001:reach` | 96 | -10.986 | -11.575 |

Chosen: mi 10000, mi_local 10000, chop 0.1 (results/f16-fu5-chosen.txt)

## Half B at 5,000 (results/f16-fu5b.csv, 2 copies), against PCFR+ (same copies)

| rule | string | floor | games | gm ratio over PCFR+ (5-95% band) | wins in every copy | loses in every copy | 10x behind in every copy |
|---|---|---|---|---|---|---|---|
| MI-SPCFR+, reach unit, ETA 1 (published eta) | `pcfr+/mi:reach` | rel2 | 96 | 1.37e+05 (1.34e+05-1.4e+05) | 0 | 90 | 84 |
| MI-SPCFR+, reach unit, ETA 1 (published eta) | `pcfr+/mi:reach` | abs | 96 | 5.81e+05 (5.65e+05-5.98e+05) | 0 | 92 | 85 |
| MI-SPCFR+, reach unit, ETA 10000 (screened) | `pcfr+/mi:10000:reach` | rel2 | 96 | 435 (303-625) | 2 | 45 | 32 |
| MI-SPCFR+, reach unit, ETA 10000 (screened) | `pcfr+/mi:10000:reach` | abs | 96 | 981 (644-1.49e+03) | 2 | 46 | 32 |
| MI-SPCFR+ local count, reach unit, ETA 10000 (screened) | `pcfr+/mi:10000:local:reach` | rel2 | 96 | 2.21e+03 (1.26e+03-3.78e+03) | 3 | 56 | 35 |
| MI-SPCFR+ local count, reach unit, ETA 10000 (screened) | `pcfr+/mi:10000:local:reach` | abs | 96 | 5.73e+03 (3.03e+03-1.05e+04) | 3 | 56 | 35 |
| Smooth PCFR+, reach unit, K 0.1 (screened) | `pcfr+/chop:0.1:reach` | rel2 | 96 | 2.05 (2.04-2.05) | 14 | 20 | 8 |
| Smooth PCFR+, reach unit, K 0.1 (screened) | `pcfr+/chop:0.1:reach` | abs | 96 | 2.34 (2.29-2.39) | 14 | 22 | 10 |
| MI-SPCFR+ local count, last-pass unit, ETA 1 (topic 14's) | `pcfr+/mi:local:rel` | rel2 | 96 | 1.74e+08 (1.47e+08-2.07e+08) | 0 | 89 | 87 |
| MI-SPCFR+ local count, last-pass unit, ETA 1 (topic 14's) | `pcfr+/mi:local:rel` | abs | 96 | 7.41e+08 (6.17e+08-8.91e+08) | 0 | 89 | 87 |
| MI-SPCFR+, last-pass unit, ETA 10000 | `pcfr+/mi:10000:rel` | rel2 | 96 | 1.41 (1.26-1.59) | 3 | 3 | 2 |
| MI-SPCFR+, last-pass unit, ETA 10000 | `pcfr+/mi:10000:rel` | abs | 96 | 1.5 (1.3-1.75) | 3 | 3 | 2 |
| MI-SPCFR+ local count, last-pass unit, ETA 10000 | `pcfr+/mi:10000:local:rel` | rel2 | 96 | 1.33 (1.21-1.47) | 3 | 3 | 1 |
| MI-SPCFR+ local count, last-pass unit, ETA 10000 | `pcfr+/mi:10000:local:rel` | abs | 96 | 1.43 (1.25-1.63) | 3 | 3 | 1 |
| Smooth PCFR+, regret-scaled (largest last pass so far), K 0.1 | `pcfr+/chop:0.1` | rel2 | 96 | 1.11 (1.1-1.11) | 6 | 5 | 1 |
| Smooth PCFR+, regret-scaled (largest last pass so far), K 0.1 | `pcfr+/chop:0.1` | abs | 96 | 1.11 (1.08-1.13) | 6 | 5 | 1 |

## Verdict lines

- MI-SPCFR+, reach unit, ETA 1 (published eta), rel2: 1.37e+05 (1.34e+05-1.4e+05) x PCFR+ on half B (96 games)
- MI-SPCFR+, reach unit, ETA 1 (published eta), abs: 5.81e+05 (5.65e+05-5.98e+05) x PCFR+ on half B (96 games)
- MI-SPCFR+, reach unit, ETA 10000 (screened), rel2: 435 (303-625) x PCFR+ on half B (96 games)
- MI-SPCFR+, reach unit, ETA 10000 (screened), abs: 981 (644-1.49e+03) x PCFR+ on half B (96 games)
- MI-SPCFR+ local count, reach unit, ETA 10000 (screened), rel2: 2.21e+03 (1.26e+03-3.78e+03) x PCFR+ on half B (96 games)
- MI-SPCFR+ local count, reach unit, ETA 10000 (screened), abs: 5.73e+03 (3.03e+03-1.05e+04) x PCFR+ on half B (96 games)

