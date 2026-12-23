# Topic 36, P6: does the step grow near the solution?

Built by `experiments/t36_map_tables.py`, whose docstring defines the terms.

## Both games

**R/sparse, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 96 of 97 (99%) | 41 of 97 (42%) | 25 of 40 (62%) | 61 |
| h above 2/3 | 96 of 97 (99%) | 41 of 97 (42%) | 25 of 40 (62%) | 61 |
| product of the passes | 96 of 97 (99%) | 41 of 97 (42%) | 25 of 40 (62%) | 61 |
| along the run | 95 of 97 (98%) | 95 of 97 (98%) | 33 of 40 (82%) | 80 |

**R/sparse, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 23 of 24 (96%) | 15 of 24 (62%) | 25 of 38 (66%) | 62 |
| h above 2/3 | 23 of 24 (96%) | 15 of 24 (62%) | 25 of 38 (66%) | 62 |
| product of the passes | 23 of 24 (96%) | 15 of 24 (62%) | 25 of 38 (66%) | 62 |
| along the run | 23 of 24 (96%) | 23 of 24 (96%) | 31 of 38 (82%) | 77 |

**UCF, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 94 of 97 (97%) | 92 of 97 (95%) | 29 of 34 (85%) | 82 |
| h above 2/3 | 97 of 97 (100%) | 1 of 97 (1%) | 0 of 34 (0%) | 0 |
| product of the passes | 94 of 97 (97%) | 90 of 97 (93%) | 28 of 34 (82%) | 79 |
| along the run | 94 of 97 (97%) | 90 of 97 (93%) | 28 of 34 (82%) | 79 |

**UCF, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 21 of 24 (88%) | 21 of 24 (88%) | 29 of 32 (91%) | 78 |
| h above 2/3 | 24 of 24 (100%) | 1 of 24 (4%) | 0 of 32 (0%) | 0 |
| product of the passes | 22 of 24 (92%) | 21 of 24 (88%) | 27 of 32 (84%) | 76 |
| along the run | 22 of 24 (92%) | 21 of 24 (88%) | 27 of 32 (84%) | 76 |

**UCF, early window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 95 of 97 (98%) | 95 of 97 (98%) | 15 of 27 (56%) | 53 |
| h above 2/3 | 97 of 97 (100%) | 2 of 97 (2%) | 0 of 27 (0%) | 0 |
| product of the passes | 97 of 97 (100%) | 90 of 97 (93%) | 11 of 27 (41%) | 41 |
| along the run | 96 of 97 (99%) | 89 of 97 (92%) | 12 of 27 (44%) | 43 |

**UCF, early window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 24 of 24 (100%) | 24 of 24 (100%) | 14 of 25 (56%) | 56 |
| h above 2/3 | 24 of 24 (100%) | 2 of 24 (8%) | 0 of 25 (0%) | 0 |
| product of the passes | 24 of 24 (100%) | 24 of 24 (100%) | 10 of 25 (40%) | 40 |
| along the run | 23 of 24 (96%) | 23 of 24 (96%) | 11 of 25 (44%) | 40 |

## `leduc:cap=1+mistake:15:1:1876`

**R/sparse, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 30 of 31 (97%) | 30 of 31 (97%) | 23 of 32 (72%) | 69 |
| h above 2/3 | 30 of 31 (97%) | 30 of 31 (97%) | 23 of 32 (72%) | 69 |
| product of the passes | 30 of 31 (97%) | 30 of 31 (97%) | 23 of 32 (72%) | 69 |
| along the run | 29 of 31 (94%) | 29 of 31 (94%) | 28 of 32 (88%) | 81 |

**R/sparse, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 4 of 5 (80%) | 4 of 5 (80%) | 23 of 30 (77%) | 57 |
| h above 2/3 | 4 of 5 (80%) | 4 of 5 (80%) | 23 of 30 (77%) | 57 |
| product of the passes | 4 of 5 (80%) | 4 of 5 (80%) | 23 of 30 (77%) | 57 |
| along the run | 4 of 5 (80%) | 4 of 5 (80%) | 26 of 30 (87%) | 67 |

**UCF, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 28 of 31 (90%) | 27 of 31 (87%) | 24 of 27 (89%) | 79 |
| h above 2/3 | 31 of 31 (100%) | 0 of 31 (0%) | 0 of 27 (0%) | 0 |
| product of the passes | 28 of 31 (90%) | 28 of 31 (90%) | 23 of 27 (85%) | 76 |
| along the run | 28 of 31 (90%) | 28 of 31 (90%) | 23 of 27 (85%) | 76 |

**UCF, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 2 of 5 (40%) | 2 of 5 (40%) | 24 of 25 (96%) | 36 |
| h above 2/3 | 5 of 5 (100%) | 0 of 5 (0%) | 0 of 25 (0%) | 0 |
| product of the passes | 3 of 5 (60%) | 3 of 5 (60%) | 22 of 25 (88%) | 48 |
| along the run | 3 of 5 (60%) | 3 of 5 (60%) | 22 of 25 (88%) | 48 |

**UCF, early window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 29 of 31 (94%) | 29 of 31 (94%) | 14 of 20 (70%) | 64 |
| h above 2/3 | 31 of 31 (100%) | 0 of 31 (0%) | 0 of 20 (0%) | 0 |
| product of the passes | 31 of 31 (100%) | 24 of 31 (77%) | 10 of 20 (50%) | 50 |
| along the run | 30 of 31 (97%) | 23 of 31 (74%) | 12 of 20 (60%) | 57 |

**UCF, early window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 5 of 5 (100%) | 5 of 5 (100%) | 13 of 18 (72%) | 72 |
| h above 2/3 | 5 of 5 (100%) | 0 of 5 (0%) | 0 of 18 (0%) | 0 |
| product of the passes | 5 of 5 (100%) | 5 of 5 (100%) | 9 of 18 (50%) | 50 |
| along the run | 4 of 5 (80%) | 4 of 5 (80%) | 11 of 18 (61%) | 41 |

## `signal:seed=1777+skew:2:8787`

**UCF, early window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 66 of 66 (100%) | 66 of 66 (100%) | 1 of 7 (14%) | 14 |
| h above 2/3 | 66 of 66 (100%) | 2 of 66 (3%) | 0 of 7 (0%) | 0 |
| product of the passes | 66 of 66 (100%) | 66 of 66 (100%) | 1 of 7 (14%) | 14 |
| along the run | 66 of 66 (100%) | 66 of 66 (100%) | 0 of 7 (0%) | 0 |

**UCF, early window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 19 of 19 (100%) | 19 of 19 (100%) | 1 of 7 (14%) | 14 |
| h above 2/3 | 19 of 19 (100%) | 2 of 19 (11%) | 0 of 7 (0%) | 0 |
| product of the passes | 19 of 19 (100%) | 19 of 19 (100%) | 1 of 7 (14%) | 14 |
| along the run | 19 of 19 (100%) | 19 of 19 (100%) | 0 of 7 (0%) | 0 |

**UCF, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 66 of 66 (100%) | 65 of 66 (98%) | 5 of 7 (71%) | 71 |
| h above 2/3 | 66 of 66 (100%) | 1 of 66 (2%) | 0 of 7 (0%) | 0 |
| product of the passes | 66 of 66 (100%) | 62 of 66 (94%) | 5 of 7 (71%) | 71 |
| along the run | 66 of 66 (100%) | 62 of 66 (94%) | 5 of 7 (71%) | 71 |

**UCF, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 19 of 19 (100%) | 19 of 19 (100%) | 5 of 7 (71%) | 71 |
| h above 2/3 | 19 of 19 (100%) | 1 of 19 (5%) | 0 of 7 (0%) | 0 |
| product of the passes | 19 of 19 (100%) | 18 of 19 (95%) | 5 of 7 (71%) | 71 |
| along the run | 19 of 19 (100%) | 18 of 19 (95%) | 5 of 7 (71%) | 71 |

**R/sparse, late window, all versions**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 66 of 66 (100%) | 11 of 66 (17%) | 2 of 8 (25%) | 25 |
| h above 2/3 | 66 of 66 (100%) | 11 of 66 (17%) | 2 of 8 (25%) | 25 |
| product of the passes | 66 of 66 (100%) | 11 of 66 (17%) | 2 of 8 (25%) | 25 |
| along the run | 66 of 66 (100%) | 66 of 66 (100%) | 5 of 8 (62%) | 62 |

**R/sparse, late window, only versions whose F2 changed**

| Sign | stuck: grows | stuck: grows, but not without the switching | cured: doesn't grow | points between |
|---|---|---|---|---|
| factor, the run's own weights | 19 of 19 (100%) | 11 of 19 (58%) | 2 of 8 (25%) | 25 |
| h above 2/3 | 19 of 19 (100%) | 11 of 19 (58%) | 2 of 8 (25%) | 25 |
| product of the passes | 19 of 19 (100%) | 11 of 19 (58%) | 2 of 8 (25%) | 25 |
| along the run | 19 of 19 (100%) | 19 of 19 (100%) | 5 of 8 (62%) | 62 |

## Sizes with all actions, UCF

| Game | Window | Outcome | n | median h | median factor | share of the largest mode at switching infosets |
|---|---|---|---|---|---|---|
| `leduc:cap=1+mistake:15:1:1876` | early | between | 2 | 2.03 | 2.866 | 0.47 |
| `leduc:cap=1+mistake:15:1:1876` | early | cured | 20 | 1.81 | 1.000 | 0.00 |
| `leduc:cap=1+mistake:15:1:1876` | early | stuck | 31 | 2.88 | 9.126 | 0.59 |
| `leduc:cap=1+mistake:15:1:1876` | late | between | 2 | 1.42 | 0.995 | 0.00 |
| `leduc:cap=1+mistake:15:1:1876` | late | cured | 27 | 1.68 | 1.000 | 0.00 |
| `leduc:cap=1+mistake:15:1:1876` | late | stuck | 31 | 1.94 | 3.908 | 0.12 |
| `signal:seed=1777+skew:2:8787` | early | between | 3 | 5.08 | 32.341 | 1.00 |
| `signal:seed=1777+skew:2:8787` | early | cured | 7 | 3.63 | 12.907 | 0.93 |
| `signal:seed=1777+skew:2:8787` | early | stuck | 66 | 8.10 | 99.038 | 0.99 |
| `signal:seed=1777+skew:2:8787` | late | between | 3 | 1.02 | 0.998 | 0.00 |
| `signal:seed=1777+skew:2:8787` | late | cured | 7 | 1.77 | 1.000 | 0.00 |
| `signal:seed=1777+skew:2:8787` | late | stuck | 66 | 7.58 | 105.525 | 1.00 |
