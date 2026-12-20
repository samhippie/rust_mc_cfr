# Topic 11, P1: tier-1 traits as predictors of E4

Written by analysis/t11_predict.py. Phase 6's protocol (analysis/predict.py): log10 relative NashConv at 10^8 nodes per game and E4 configuration, one model per configuration, leave a family out; 'within 3x' over every (game, configuration) pair; mixed = the 192 games that aren't degenerate. Tier-1 traits are measured at plain CFR's average after 100 full iterations (results/t11-traits.csv, t07/t11 coupling, t08 luck).

Missing tier-1 values before median fill: none.

## Accuracy, leave a family out

| model | features | n features | median error | within 3x | median error, mixed | within 3x, mixed |
|---|---|---|---|---|---|---|
| trees | tree | 23 | 0.816 | 35% | 0.594 | 43% |
| trees | solved | 33 | 0.41 | 55% | 0.321 | 63% |
| trees | probe | 50 | 0.307 | 64% | 0.223 | 79% |
| trees | tree+t1 | 41 | 0.364 | 58% | 0.257 | 69% |
| trees | tree+t1-noG | 36 | 0.389 | 57% | 0.296 | 67% |
| trees | tree+t1+noise | 42 | 0.388 | 55% | 0.273 | 67% |
| trees | tree+t1+nc100 | 42 | 0.348 | 58% | 0.252 | 69% |
| trees | tree+t1+noise+nc100 | 43 | 0.378 | 56% | 0.268 | 67% |
| trees | probe+t1 | 68 | 0.267 | 68% | 0.185 | 84% |
| ridge | tree | 23 | 1.178 | 21% | 0.995 | 25% |
| ridge | solved | 33 | 0.803 | 34% | 0.686 | 38% |
| ridge | probe | 50 | 0.554 | 44% | 0.485 | 49% |
| ridge | tree+t1 | 41 | 0.989 | 27% | 0.85 | 32% |
| ridge | tree+t1-noG | 36 | 0.875 | 31% | 0.751 | 35% |
| ridge | tree+t1+noise | 42 | 0.926 | 30% | 0.829 | 33% |
| ridge | tree+t1+nc100 | 42 | 0.924 | 30% | 0.8 | 35% |
| ridge | tree+t1+noise+nc100 | 43 | 0.884 | 31% | 0.775 | 35% |
| ridge | probe+t1 | 68 | 0.508 | 48% | 0.417 | 55% |

## Within 3x per held-out family (trees, mixed games)

| features | classic | dice | duel | goofspiel | matrix | signal | transformed |
|---|---|---|---|---|---|---|---|
| tree | 83% | 15% | 23% | 67% | 1% | 49% | 53% |
| solved | 95% | 23% | 49% | 59% | 42% | 83% | 56% |
| probe | 92% | 47% | 75% | 92% | 89% | 88% | 67% |
| tree+t1 | 96% | 63% | 48% | 84% | 64% | 91% | 54% |
| tree+t1-noG | 95% | 45% | 46% | 71% | 61% | 83% | 61% |
| tree+t1+noise | 96% | 47% | 45% | 91% | 43% | 90% | 56% |
| tree+t1+nc100 | 97% | 53% | 48% | 84% | 70% | 91% | 54% |
| tree+t1+noise+nc100 | 96% | 38% | 44% | 92% | 37% | 91% | 58% |
| probe+t1 | 99% | 82% | 74% | 94% | 85% | 96% | 73% |
