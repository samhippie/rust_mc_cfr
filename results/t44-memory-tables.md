# Topic 44: the loss of little memory, by the way the policy was found

Made by `python experiments/t44_memory.py tables`; the words are explained in that script. Losses are in % of uniform play's NashConv.

## Test: draws 141 to 150, N = 4

| Median loss | last2 | counts |
| --- | --- | --- |
| A100 | 0.558 | 0.173 |
| A300 | 0.568 | 0.389 |
| A | 0.579 | 0.265 |
| A avg | 0.579 | 0.265 |
| A last | 1.326 | 0.903 |
| A seen | 0.456 | 0.169 |
| B100 | 0.250 | 0.069 |
| B300 | 0.129 | 0.027 |
| B | 0.096 | 0.022 |
| B avg | 0.096 | 0.022 |
| B last | 0.994 | 0.491 |
| B seen | 0.092 | 0.021 |
| C median start | 0.067 | 0.073 |
| C worst start | 0.077 | 0.088 |
| C | 0.054 | 0.059 |
| other | 0.024 | 0.022 |
| all three | 0.024 | 0.022 |

`all` with A, 1,000 passes: median loss 0.0018, largest 0.0908.

C: 8 starts, 5000 steps.

| Share of A's loss removed: 1 - median / median, 90% band over draws | last2 | counts |
| --- | --- | --- |
| other | 96% (86 to 96; none in 38%) | 92% (84 to 100; none in 17%) |
| B | 83% (66 to 85; none in 38%) | 92% (83 to 100; none in 17%) |
| C | 91% (82 to 96; none in 38%) | 78% (40 to 97; none in 17%) |
| other, against A seen | 95% (81 to 95; none in 38%) | 87% (66 to 100; none in 17%) |
| other, median of the draws' own shares | 86% | 89% |
| draws where A has a loss (over 0.01%) | 5 of 10 | 6 of 10 |
| other, medians over those draws only | 93% (86 to 97) | 97% (84 to 99) |
| other, sums over all draws | 89% | 94% |
| draws where other removes more than a third | 5 of 10 | 6 of 10 |

| Loss at 1,000 passes over that at 300, draws with a loss: smallest, median, largest | last2 | counts |
| --- | --- | --- |
| A | 0.92, 1.02, 1.03 (5 draws) | 0.59, 1.00, 1.18 (6 draws) |
| B | 0.74, 0.88, 0.97 (5 draws) | 0.80, 0.89, 0.91 (5 draws) |

| Draw | last2 A | last2 B | last2 C | last2 other | counts A | counts B | counts C | counts other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 141 | 0.000 | 0.000 | 0.043 | 0.000 | 0.000 | 0.000 | 0.048 | 0.000 |
| 142 | 1.159 | 0.389 | 0.049 | 0.049 | 0.789 | 0.143 | 0.129 | 0.123 |
| 143 | 0.000 | 0.000 | 0.043 | 0.000 | 0.000 | 0.000 | 0.039 | 0.000 |
| 144 | 5.499 | 1.073 | 0.176 | 0.176 | 3.452 | 0.043 | 0.118 | 0.043 |
| 145 | 0.000 | 0.000 | 0.051 | 0.000 | 0.000 | 0.000 | 0.045 | 0.000 |
| 146 | 1.271 | 0.192 | 0.219 | 0.182 | 0.354 | 0.055 | 0.079 | 0.055 |
| 147 | 0.000 | 0.000 | 0.051 | 0.000 | 0.000 | 0.000 | 0.051 | 0.000 |
| 148 | 2.367 | 0.588 | 0.170 | 0.170 | 3.687 | 0.511 | 0.063 | 0.063 |
| 149 | 0.000 | 0.000 | 0.058 | 0.000 | 0.175 | 0.000 | 0.054 | 0.000 |
| 150 | 29.312 | 4.937 | 3.967 | 3.967 | 27.476 | 1.989 | 1.732 | 1.732 |

## Exploring: draws 1 to 12, N = 6

| Median loss | last2 | counts |
| --- | --- | --- |
| A100 | 20.281 | 9.414 |
| A300 | 21.886 | 9.753 |
| A | 24.771 | 9.970 |
| A avg | 24.925 | 9.970 |
| A last | 32.730 | 15.056 |
| A seen | 14.248 | 5.927 |
| B100 | 5.984 | 1.256 |
| B300 | 5.338 | 0.882 |
| B | 5.139 | 0.772 |
| B avg | 5.139 | 0.773 |
| B last | 7.519 | 4.458 |
| B seen | 4.837 | 0.737 |
| C median start | 2.857 | 0.892 |
| C worst start | 3.182 | 0.932 |
| C | 2.802 | 0.785 |
| other | 2.754 | 0.640 |
| all three | 2.754 | 0.640 |

C: 5 starts, 4000 steps.

| Share of A's loss removed: 1 - median / median, 90% band over draws | last2 | counts |
| --- | --- | --- |
| other | 89% (81 to 91; none in 0%) | 94% (85 to 95; none in 0%) |
| B | 79% (68 to 88; none in 0%) | 92% (83 to 93; none in 0%) |
| C | 89% (81 to 91; none in 0%) | 92% (84 to 95; none in 0%) |
| other, against A seen | 81% (73 to 85; none in 0%) | 89% (83 to 94; none in 0%) |
| other, median of the draws' own shares | 86% | 91% |
| draws where A has a loss (over 0.01%) | 12 of 12 | 11 of 12 |
| other, medians over those draws only | 89% (81 to 91) | 93% (85 to 96) |
| other, sums over all draws | 84% | 91% |
| draws where other removes more than a third | 11 of 12 | 11 of 12 |

| Loss at 1,000 passes over that at 300, draws with a loss: smallest, median, largest | last2 | counts |
| --- | --- | --- |
| A | 0.64, 1.01, 1.21 (12 draws) | 0.58, 1.01, 1.06 (11 draws) |
| B | 0.94, 0.98, 1.01 (12 draws) | 0.23, 0.94, 0.96 (11 draws) |

| Draw | last2 A | last2 B | last2 C | last2 other | counts A | counts B | counts C | counts other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.049 | 0.057 | 0.628 | 0.050 | 0.000 | 0.000 | 0.075 | 0.000 |
| 2 | 16.413 | 4.785 | 2.289 | 2.289 | 0.174 | 0.040 | 0.353 | 0.040 |
| 3 | 53.298 | 12.174 | 9.421 | 9.421 | 31.519 | 2.928 | 2.498 | 2.490 |
| 4 | 34.468 | 5.493 | 2.995 | 2.995 | 13.939 | 0.827 | 0.557 | 0.464 |
| 5 | 26.605 | 2.601 | 2.384 | 2.228 | 9.251 | 0.718 | 0.945 | 0.718 |
| 6 | 14.110 | 2.514 | 1.678 | 1.678 | 6.651 | 0.562 | 0.625 | 0.562 |
| 7 | 10.915 | 5.765 | 3.141 | 3.141 | 3.121 | 0.670 | 0.471 | 0.471 |
| 8 | 5.525 | 0.857 | 0.719 | 0.719 | 3.119 | 0.509 | 0.509 | 0.497 |
| 9 | 22.936 | 2.934 | 2.608 | 2.514 | 10.690 | 1.202 | 1.494 | 1.202 |
| 10 | 43.879 | 9.770 | 8.636 | 8.636 | 27.436 | 3.781 | 3.668 | 3.610 |
| 11 | 40.644 | 11.149 | 9.185 | 9.185 | 22.725 | 2.206 | 2.069 | 2.031 |
| 12 | 38.505 | 13.071 | 5.349 | 5.349 | 15.039 | 1.636 | 1.134 | 1.134 |

## Exploring: draws 1 to 6, N = 4 (A and B only, for the comparison with the pilot)

| Median loss | last2 | counts |
| --- | --- | --- |
| A100 | 8.422 | 5.412 |
| A300 | 10.256 | 5.865 |
| A | 10.467 | 5.983 |
| A avg | 10.520 | 5.992 |
| A last | 14.989 | 12.329 |
| A seen | 5.359 | 2.318 |
| B100 | 2.517 | 0.530 |
| B300 | 2.151 | 0.329 |
| B | 2.056 | 0.310 |
| B avg | 2.056 | 0.310 |
| B last | 5.045 | 3.665 |
| B seen | 2.046 | 0.305 |

`all` with A, 1,000 passes: median loss 0.0103, largest 0.0493.

| Loss at 1,000 passes over that at 300, draws with a loss: smallest, median, largest | last2 | counts |
| --- | --- | --- |
| A | 0.65, 1.00, 1.09 (5 draws) | 0.96, 1.02, 1.11 (5 draws) |
| B | 0.88, 0.96, 0.99 (5 draws) | 0.71, 0.87, 0.96 (5 draws) |

| Draw | last2 A | last2 B | counts A | counts B |
| --- | --- | --- | --- | --- |
| 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 | 5.760 | 3.113 | 0.169 | 0.024 |
| 3 | 27.577 | 7.339 | 27.753 | 2.625 |
| 4 | 20.932 | 2.856 | 20.403 | 0.908 |
| 5 | 15.174 | 1.256 | 10.800 | 0.495 |
| 6 | 4.247 | 0.829 | 1.166 | 0.125 |
