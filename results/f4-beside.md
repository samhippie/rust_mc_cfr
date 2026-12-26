The scorers of t51_folds.py and dropped_moves.py differ by 0e+00 on 48 policies; both use the sequence form, so this only shows that they read the game alike. The independent check is in f4-recount.md.

**Error by pass,** thin games, single readings, geometric mean over three games and two seeds

| Player, rate | Pull | 14 | 49 | 98 | 203 | 301 | 399 | 504 | 602 | 805 | 903 | 994 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| table, 0.3 times | 0.045 | 20.31% | 16.21% | 13.30% | 8.54% | 6.41% | 5.61% | 5.45% | 5.59% | 5.45% | 5.37% | 5.35% |
| table, 0.3 times | 0.1 | 20.34% | 16.21% | 13.17% | 8.80% | 6.60% | 5.54% | 5.06% | 5.01% | 5.08% | 5.05% | 5.02% |
| table, 1 times | 0.045 | 16.58% | 10.21% | 5.85% | 4.29% | 3.76% | 3.63% | 4.03% | 4.59% | 4.82% | 4.74% | 4.66% |
| table, 1 times | 0.1 | 16.57% | 10.21% | 6.41% | 4.13% | 3.48% | 3.33% | 3.31% | 3.42% | 3.95% | 3.97% | 3.96% |
| table, 2 times | 0.045 | 13.98% | 6.03% | 4.63% | 3.35% | 3.50% | 3.82% | 3.66% | 3.43% | 3.23% | 3.12% | 3.01% |
| table, 2 times | 0.1 | 13.80% | 6.64% | 4.97% | 3.38% | 3.02% | 2.93% | 3.12% | 3.16% | 3.05% | 2.95% | 2.90% |
| table, 4 times | 0.045 | 10.66% | 5.33% | 3.83% | 3.45% | 3.75% | 3.89% | 3.78% | 3.63% | 3.08% | 2.99% | 2.91% |
| table, 4 times | 0.1 | 10.46% | 5.34% | 4.47% | 3.21% | 2.93% | 3.02% | 3.15% | 3.07% | 3.00% | 2.85% | 2.79% |
| network, 1 times | 0.045 | 5.54% | 4.36% | 4.52% | 3.46% | 4.17% | 4.25% | 3.65% | 3.40% | 2.90% | 2.84% | 2.53% |
| network, 1 times | 0.1 | 5.54% | 4.70% | 4.35% | 3.16% | 2.92% | 2.51% | 2.99% | 2.84% | 2.22% | 2.24% | 1.90% |
| network, 2 times | 0.045 | 5.05% | 4.50% | 4.45% | 3.79% | 3.25% | 3.06% | 3.21% | 2.90% | 3.00% | 2.72% | 2.05% |
| network, 2 times | 0.1 | 5.95% | 4.73% | 4.28% | 2.81% | 2.67% | 2.40% | 2.46% | 2.44% | 2.38% | 2.47% | 1.89% |

**The line's ratio by pass,** three neighbouring readings

| Settings | 21 | 49 | 98 | 203 | 301 | 399 | 504 | 602 | 700 | 805 | 903 | 994 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| topic 64's (one rate each) | 0.39 | 0.41 | 0.68 | 0.82 | 0.79 | 0.76 | 0.81 | 0.79 | 0.73 | 0.59 | 0.53 | 0.50 |
| all rates | 0.55 | 0.79 | 1.05 | 0.97 | 0.89 | 0.87 | 0.81 | 0.81 | 0.82 | 0.76 | 0.76 | 0.72 |

**Slide undone,** mean error over games and seeds, pass 400's play put back at places with a fold

| Player, rate | Pull | Pass 400 | Stage, as it is | Put back where it moved to folding | Where it moved away | At all of them |
|---|---|---|---|---|---|---|
| thin: table, 0.3 times | 0.045 | 5.60% | 5.40% | 5.13% | 5.39% | 5.17% |
| thin: table, 0.3 times | 0.1 | 5.54% | 5.06% | 4.85% | 5.00% | 4.94% |
| thin: table, 1 times | 0.045 | 3.64% | 4.70% | 2.84% | 4.46% | 2.88% |
| thin: table, 1 times | 0.1 | 3.34% | 3.98% | 3.08% | 3.59% | 3.00% |
| thin: table, 2 times | 0.045 | 3.85% | 3.05% | 2.92% | 4.43% | 4.37% |
| thin: table, 2 times | 0.1 | 2.95% | 2.91% | 2.56% | 3.38% | 2.91% |
| thin: table, 4 times | 0.045 | 3.88% | 2.92% | 2.80% | 3.84% | 3.68% |
| thin: table, 4 times | 0.1 | 3.05% | 2.86% | 2.78% | 3.59% | 3.39% |
| thin: network, 1 times | 0.045 | 4.12% | 2.72% | 2.61% | 3.14% | 3.09% |
| thin: network, 1 times | 0.1 | 2.65% | 2.10% | 2.13% | 2.42% | 2.45% |
| thin: network, 2 times | 0.045 | 3.08% | 2.41% | 2.39% | 2.82% | 2.94% |
| thin: network, 2 times | 0.1 | 2.37% | 2.01% | 1.96% | 2.33% | 2.25% |
| thick: table, 1 times | 0.045 | 0.42% | 0.21% | 0.29% | 0.38% | 0.42% |
| thick: table, 1 times | 0.1 | 0.88% | 0.38% | 0.45% | 0.69% | 0.72% |
| thick: network, 1 times | 0.045 | 1.15% | 0.82% | 0.88% | 1.16% | 1.23% |
| thick: network, 1 times | 0.1 | 1.14% | 0.56% | 0.64% | 0.88% | 0.97% |

| The line's ratio | topic 64's settings | all settings |
|---|---|---|
| as it is | 0.526 | 0.742 |
| slide undone in the table | 0.736 | 0.790 |
| slide undone in both | 0.743 | 0.768 |
| all folding places put back in both | 0.861 | 0.852 |

**Lost calls** by deciding hands a pass, sums over three games and two seeds

| Player, rate | Pull | under 1 | 1 to 3 | 3 or more | All | Such places, call had or not |
|---|---|---|---|---|---|---|
| thin: table, 0.3 times | 0.045 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: table, 0.3 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: table, 1 times | 0.045 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: table, 1 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: table, 2 times | 0.045 | 1 of 13 | 0 of 0 | 0 of 0 | 1 of 13 | 14 |
| thin: table, 2 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: table, 4 times | 0.045 | 3 of 15 | 0 of 0 | 0 of 0 | 3 of 15 | 17 |
| thin: table, 4 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 |
| thin: network, 1 times | 0.045 | 0 of 39 | 0 of 0 | 0 of 0 | 0 of 39 | 39 |
| thin: network, 1 times | 0.1 | 0 of 1 | 0 of 0 | 0 of 0 | 0 of 1 | 1 |
| thin: network, 2 times | 0.045 | 0 of 12 | 0 of 0 | 0 of 0 | 0 of 12 | 12 |
| thin: network, 2 times | 0.1 | 0 of 1 | 0 of 0 | 0 of 0 | 0 of 1 | 1 |
| thick: table, 1 times | 0.045 | 0 of 0 | 0 of 2 | 0 of 47 | 0 of 49 | 50 |
| thick: table, 1 times | 0.1 | 0 of 3 | 0 of 1 | 0 of 46 | 0 of 50 | 54 |
| thick: network, 1 times | 0.045 | 0 of 4 | 0 of 2 | 0 of 43 | 0 of 49 | 50 |
| thick: network, 1 times | 0.1 | 0 of 0 | 0 of 3 | 0 of 45 | 0 of 48 | 53 |

The same, places met in one of 24,940 games or more (0.08 a pass in the thin games)

| Player, rate | Pull | under 0.1 | 0.1 to 0.3 | 0.3 to 1 | 1 or more | All | Such places, call had or not |
|---|---|---|---|---|---|---|---|
| thin: table, 0.3 times | 0.045 | 0 of 123 | 0 of 218 | 0 of 221 | 0 of 0 | 0 of 562 | 769 |
| thin: table, 0.3 times | 0.1 | 0 of 112 | 0 of 214 | 0 of 229 | 0 of 0 | 0 of 555 | 774 |
| thin: table, 1 times | 0.045 | 50 of 192 | 57 of 323 | 0 of 85 | 0 of 0 | 107 of 600 | 655 |
| thin: table, 1 times | 0.1 | 11 of 178 | 41 of 353 | 0 of 113 | 0 of 0 | 52 of 644 | 698 |
| thin: table, 2 times | 0.045 | 33 of 199 | 19 of 350 | 0 of 83 | 0 of 0 | 52 of 632 | 667 |
| thin: table, 2 times | 0.1 | 25 of 173 | 18 of 356 | 0 of 112 | 0 of 0 | 43 of 641 | 692 |
| thin: table, 4 times | 0.045 | 31 of 135 | 26 of 277 | 1 of 144 | 0 of 0 | 58 of 556 | 600 |
| thin: table, 4 times | 0.1 | 38 of 159 | 21 of 326 | 0 of 121 | 0 of 0 | 59 of 606 | 647 |
| thin: network, 1 times | 0.045 | 15 of 171 | 2 of 232 | 0 of 100 | 0 of 0 | 17 of 503 | 518 |
| thin: network, 1 times | 0.1 | 24 of 279 | 1 of 319 | 0 of 61 | 0 of 0 | 25 of 659 | 689 |
| thin: network, 2 times | 0.045 | 29 of 241 | 5 of 278 | 0 of 48 | 0 of 0 | 34 of 567 | 596 |
| thin: network, 2 times | 0.1 | 27 of 255 | 4 of 367 | 0 of 32 | 0 of 0 | 31 of 654 | 689 |
| thick: table, 1 times | 0.045 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 49 | 0 of 49 | 50 |
| thick: table, 1 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 3 | 0 of 47 | 0 of 50 | 54 |
| thick: network, 1 times | 0.045 | 0 of 0 | 0 of 0 | 0 of 4 | 0 of 45 | 0 of 49 | 50 |
| thick: network, 1 times | 0.1 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 48 | 0 of 48 | 53 |

**Dropped moves** a run by pass

| Player, rate | Pull | 100 | 200 | 300 | 400 | 500 | 600 | 800 | 1000 | With such a lead, pass 1,000 | 10 visits or more |
|---|---|---|---|---|---|---|---|---|---|---|---|
| thin: table, 0.3 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 21 | 77 |
| thin: table, 0.3 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 24 | 78 |
| thin: table, 1 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 16 | 78 |
| thin: table, 1 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14 | 78 |
| thin: table, 2 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 17 | 78 |
| thin: table, 2 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 17 | 79 |
| thin: table, 4 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 16 | 78 |
| thin: table, 4 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 16 | 78 |
| thin: network, 1 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11 | 74 |
| thin: network, 1 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 13 | 78 |
| thin: network, 2 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11 | 78 |
| thin: network, 2 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 15 | 78 |
| thick: table, 1 times | 0.045 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 120 | 286 |
| thick: table, 1 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 124 | 295 |
| thick: network, 1 times | 0.045 | 0.2 | 0.2 | 0.5 | 0.5 | 1.0 | 0.5 | 0.7 | 0.8 | 123 | 274 |
| thick: network, 1 times | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.3 | 0.3 | 127 | 296 |
