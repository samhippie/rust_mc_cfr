# Predicting E4

Written by analysis/predict.py. Error is |predicted − actual| in log10 of relative NashConv at 10^8 nodes, over every game and configuration; 'within 3×' is the share of predictions within a factor of 3. Mixed games are the 192 of 276 that aren't degenerate.

## Accuracy

| test | model | features | median error | within 3× | median error, mixed | within 3×, mixed |
|---|---|---|---|---|---|---|
| leave a family out | mean |  | 1.44 | 17% | 1.21 | 20% |
| leave a family out | bound |  | 1.36 | 17% | 1.19 | 20% |
| leave a family out | ridge | tree | 1.18 | 21% | 1.00 | 25% |
| leave a family out | ridge | solved | 0.80 | 34% | 0.69 | 38% |
| leave a family out | ridge | probe | 0.55 | 44% | 0.49 | 49% |
| leave a family out | trees | tree | 0.82 | 35% | 0.59 | 43% |
| leave a family out | trees | solved | 0.41 | 54% | 0.32 | 63% |
| leave a family out | trees | probe | 0.31 | 64% | 0.22 | 79% |
| 5-fold | mean |  | 1.38 | 17% | 1.18 | 20% |
| 5-fold | bound |  | 1.34 | 17% | 1.16 | 19% |
| 5-fold | ridge | tree | 0.89 | 30% | 0.73 | 35% |
| 5-fold | ridge | solved | 0.63 | 41% | 0.54 | 45% |
| 5-fold | ridge | probe | 0.41 | 56% | 0.33 | 64% |
| 5-fold | trees | tree | 0.54 | 47% | 0.39 | 56% |
| 5-fold | trees | solved | 0.25 | 70% | 0.21 | 77% |
| 5-fold | trees | probe | 0.19 | 80% | 0.15 | 89% |

Median error per held-out family, mixed games only:

| model | classic | dice | duel | goofspiel | matrix | signal | transformed |
|---|---|---|---|---|---|---|---|
| mean | 1.55 | 2.08 | 0.66 | 2.17 | 0.95 | 1.52 | 1.15 |
| bound | 1.50 | 1.39 | 1.07 | 0.54 | 1.98 | 1.50 | 0.88 |
| ridge (tree) | 0.83 | 0.71 | 1.33 | 0.62 | 0.78 | 0.91 | 1.30 |
| ridge (probe) | 0.28 | 0.84 | 0.81 | 0.38 | 0.70 | 0.33 | 0.58 |
| trees (tree) | 0.15 | 1.09 | 1.26 | 0.29 | 2.28 | 0.49 | 0.45 |
| trees (probe) | 0.08 | 0.49 | 0.27 | 0.18 | 0.22 | 0.18 | 0.29 |

## Choosing a configuration

For each held-out game, the configuration with the lowest predicted NashConv, against the one configuration that does best on the training families (by median ratio to the best), per game: the chosen configuration's NashConv over the best one's.

| test | model | features | games | median | within 1.5× | worst | default's median | default within 1.5× |
|---|---|---|---|---|---|---|---|---|
| leave a family out | bound |  | all | 1.53 | 49% | 1.23e+05 | 1.51 | 50% |
| leave a family out | bound |  | mixed | 1.59 | 41% | 122 | 1.30 | 65% |
| leave a family out | ridge | tree | all | 1.54 | 47% | 8.51e+07 | 1.51 | 50% |
| leave a family out | ridge | tree | mixed | 1.52 | 49% | 142 | 1.30 | 65% |
| leave a family out | ridge | solved | all | 1.40 | 54% | 1.92e+07 | 1.51 | 50% |
| leave a family out | ridge | solved | mixed | 1.53 | 49% | 19 | 1.30 | 65% |
| leave a family out | ridge | probe | all | 1.40 | 54% | 7.41e+04 | 1.51 | 50% |
| leave a family out | ridge | probe | mixed | 1.52 | 49% | 68.7 | 1.30 | 65% |
| leave a family out | trees | tree | all | 1.59 | 46% | 5.82e+09 | 1.51 | 50% |
| leave a family out | trees | tree | mixed | 1.49 | 51% | 14.6 | 1.30 | 65% |
| leave a family out | trees | solved | all | 1.32 | 60% | 5.07e+08 | 1.51 | 50% |
| leave a family out | trees | solved | mixed | 1.32 | 62% | 5 | 1.30 | 65% |
| leave a family out | trees | probe | all | 1.28 | 63% | 7.41e+04 | 1.51 | 50% |
| leave a family out | trees | probe | mixed | 1.26 | 67% | 46.1 | 1.30 | 65% |
| 5-fold | bound |  | all | 1.54 | 47% | 1.23e+05 | 1.33 | 54% |
| 5-fold | bound |  | mixed | 1.58 | 40% | 122 | 1.12 | 75% |
| 5-fold | ridge | tree | all | 1.45 | 55% | 8.51e+07 | 1.33 | 54% |
| 5-fold | ridge | tree | mixed | 1.51 | 50% | 5.48 | 1.12 | 75% |
| 5-fold | ridge | solved | all | 1.34 | 59% | 7.41e+04 | 1.33 | 54% |
| 5-fold | ridge | solved | mixed | 1.40 | 55% | 19 | 1.12 | 75% |
| 5-fold | ridge | probe | all | 1.41 | 55% | 1.23e+05 | 1.33 | 54% |
| 5-fold | ridge | probe | mixed | 1.50 | 50% | 35.8 | 1.12 | 75% |
| 5-fold | trees | tree | all | 1.41 | 56% | 2.88e+08 | 1.33 | 54% |
| 5-fold | trees | tree | mixed | 1.41 | 58% | 122 | 1.12 | 75% |
| 5-fold | trees | solved | all | 1.20 | 66% | 1.23e+05 | 1.33 | 54% |
| 5-fold | trees | solved | mixed | 1.24 | 66% | 122 | 1.12 | 75% |
| 5-fold | trees | probe | all | 1.17 | 70% | 1.23e+05 | 1.33 | 54% |
| 5-fold | trees | probe | mixed | 1.21 | 72% | 4.96 | 1.12 | 75% |

The same, with models fitted to each configuration's log NashConv less the mean over the twelve on the same game (how the configurations differ, without the game's overall difficulty):

| test | model | features | games | median | within 1.5× | worst | default's median | default within 1.5× |
|---|---|---|---|---|---|---|---|---|
| leave a family out | ridge | tree | all | 1.61 | 46% | 8.51e+07 | 1.51 | 50% |
| leave a family out | ridge | tree | mixed | 1.56 | 46% | 142 | 1.30 | 65% |
| leave a family out | ridge | solved | all | 1.34 | 57% | 7.88e+04 | 1.51 | 50% |
| leave a family out | ridge | solved | mixed | 1.45 | 51% | 19 | 1.30 | 65% |
| leave a family out | ridge | probe | all | 1.35 | 56% | 7.41e+04 | 1.51 | 50% |
| leave a family out | ridge | probe | mixed | 1.48 | 51% | 68.7 | 1.30 | 65% |
| leave a family out | trees | tree | all | 1.46 | 53% | 2.16e+07 | 1.51 | 50% |
| leave a family out | trees | tree | mixed | 1.41 | 56% | 5.28 | 1.30 | 65% |
| leave a family out | trees | solved | all | 1.28 | 60% | 2.33e+07 | 1.51 | 50% |
| leave a family out | trees | solved | mixed | 1.27 | 65% | 22.1 | 1.30 | 65% |
| leave a family out | trees | probe | all | 1.18 | 67% | 7.41e+04 | 1.51 | 50% |
| leave a family out | trees | probe | mixed | 1.19 | 71% | 35.8 | 1.30 | 65% |
| 5-fold | ridge | tree | all | 1.46 | 54% | 8.51e+07 | 1.33 | 54% |
| 5-fold | ridge | tree | mixed | 1.53 | 49% | 5.48 | 1.12 | 75% |
| 5-fold | ridge | solved | all | 1.35 | 58% | 7.41e+04 | 1.33 | 54% |
| 5-fold | ridge | solved | mixed | 1.40 | 54% | 5 | 1.12 | 75% |
| 5-fold | ridge | probe | all | 1.38 | 57% | 9.28e+04 | 1.33 | 54% |
| 5-fold | ridge | probe | mixed | 1.48 | 51% | 122 | 1.12 | 75% |
| 5-fold | trees | tree | all | 1.35 | 59% | 2.31e+07 | 1.33 | 54% |
| 5-fold | trees | tree | mixed | 1.38 | 59% | 5 | 1.12 | 75% |
| 5-fold | trees | solved | all | 1.14 | 67% | 1.23e+05 | 1.33 | 54% |
| 5-fold | trees | solved | mixed | 1.18 | 67% | 5 | 1.12 | 75% |
| 5-fold | trees | probe | all | 1.15 | 70% | 1.23e+05 | 1.33 | 54% |
| 5-fold | trees | probe | mixed | 1.18 | 73% | 35.8 | 1.12 | 75% |

## What the bound's shape misses

Spearman correlation of the bound model's residual (actual less predicted, mixed games) with each feature, over the twelve configurations; the 15 strongest:

| feature | median ρ | min | max |
|---|---|---|---|
| log_bound_os | -0.60 | -0.70 | -0.25 |
| depth | -0.59 | -0.73 | -0.30 |
| log_bound_es | -0.59 | -0.70 | -0.22 |
| log_sequences_p1 | -0.59 | -0.69 | -0.22 |
| log_actions | -0.58 | -0.69 | -0.22 |
| log_m_max | -0.58 | -0.68 | -0.24 |
| log_infosets | -0.58 | -0.68 | -0.22 |
| log_sequences_p2 | -0.57 | -0.68 | -0.21 |
| uniform_length | -0.56 | -0.69 | -0.15 |
| log_es_nodes | -0.52 | -0.68 | -0.13 |
| log_nodes | -0.50 | -0.61 | -0.19 |
| log_reach_min | +0.42 | +0.15 | +0.51 |
| entropy | +0.38 | +0.21 | +0.69 |
| mix_share | +0.38 | +0.21 | +0.73 |
| log_es_share | +0.36 | +0.16 | +0.44 |

The bound's term against the actual log NashConv on mixed games (the bound says slope 1):

| config | slope | ρ |
|---|---|---|
| cfr es | 0.50 | 0.58 |
| cfr es/predict | 0.61 | 0.73 |
| cfr os:0.6 | 0.62 | 0.66 |
| cfr os:0.6/predict | 0.88 | 0.84 |
| dcfr es/predict @1000 | 0.49 | 0.63 |
| dcfr os:0.6/predict @1000 | 0.62 | 0.69 |
| dcfr:2:0.5:1 es/predict @1000 | 0.50 | 0.63 |
| dcfr:2:0.5:1 os:0.6/predict @1000 | 0.62 | 0.71 |
| linear es/predict | 0.56 | 0.67 |
| linear os:0.6/predict | 0.69 | 0.68 |
| plus es/predict | 0.49 | 0.67 |
| plus os:0.6/predict | 0.65 | 0.73 |

## Spotting a degenerate game

5-fold accuracy (always guessing 'mixed' scores 70%):

| features | accuracy |
|---|---|
| tree | 75% |
| solved | 95% |
| plain CFR's last iterate below 1e-12 after 1,000 iterations | 99% |
| the solved equilibrium mixes nowhere on its path | 90% |

## Reference points for choosing

The noise ceiling scores a choice made on two of E4's seeds against the other three, so it shows how much of the 'best' configuration is noise. The probe pick runs three configurations for 10^6 nodes each on other seeds and keeps the best:

| choice | games | median | within 1.5× | worst |
|---|---|---|---|---|
| noise ceiling: best on seeds 1-2, scored on 3-5 | all | 1.02 | 75% | 7.34e+03 |
| noise ceiling: best on seeds 1-2, scored on 3-5 | mixed | 1.07 | 73% | 14.9 |
| the default (dcfr:2:0.5:1 os/predict @1000), scored on 3-5 | all | 1.41 | 53% | 3.15e+04 |
| the default (dcfr:2:0.5:1 os/predict @1000), scored on 3-5 | mixed | 1.17 | 74% | 22.4 |
| probe pick: best of the 3 probed configurations at 10^6 nodes | all | 1.61 | 47% | 2.49e+04 |
| probe pick: best of the 3 probed configurations at 10^6 nodes | mixed | 1.27 | 67% | 13.4 |

## Which features the trees use

Permutation importance for the trees with every feature, on held-out folds: how much shuffling a feature adds to the median error (log10), averaged over the twelve configurations; the 12 largest:

| feature | error added |
|---|---|
| log_cfr_last_end | 0.366 |
| log_pdcfr_nc_100 | 0.148 |
| log_nodes | 0.061 |
| entropy | 0.050 |
| mix_share | 0.030 |
| log_reach_min | 0.023 |
| log_cfr_nc_end | 0.021 |
| log_es_nodes | 0.021 |
| gap_near | 0.019 |
| mix_share_all | 0.015 |
| log_sequences_p2 | 0.015 |
| log_infosets | 0.014 |
