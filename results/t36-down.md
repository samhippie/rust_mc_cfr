# Topic 36: one thing taken away

Built by `experiments/t36_tables.py`. The script's docstring defines the terms.

## `leduc:cap=1+mistake:15:1:1876`

Unchanged: UCF stuck, level -6.9; 360 sequences; F1 0.019, F2 0.0048, F3 0.014, smallest gap 5.7e-05.

**Outcomes by kind**

| Removed | n | cured | between | stuck | median F1 | median gap |
|---|---|---|---|---|---|---|
| action | 46 | 17 | 2 | 27 | 0.019 | 5.7e-05 |
| history | 8 | 5 | 0 | 3 | 0.021 | 0.00036 |
| deal | 9 | 8 | 0 | 1 | 0.085 | 0.00046 |
| merge | 6 | 6 | 0 | 0 | 0.26 | 0.00036 |
| board | 3 | 3 | 0 | 0 | 0.026 | 0.00037 |
| rank | 3 | 3 | 0 | 0 | nan | 0.0031 |
| raises | 2 | 2 | 0 | 0 | 1 | 0.0016 |
| round | 1 | 1 | 0 | 0 | 1 | 0.0014 |
| transform | 1 | 1 | 0 | 0 | 0.019 | 0.0001 |
| unused | 1 | 1 | 0 | 0 | 0.02 | nan |

**P1: how many show one of the two signs**

Flatness undefined: rank 0 (cured), rank 1 (cured), rank 2 (cured). Only one coupled direction, so F1 is 1: raises of round 2 (cured), round 2 (cured).

| Flatness | Removals | cured: either | flatness x5 | near-tie gone | stuck: either | flatness x5 | near-tie gone |
|---|---|---|---|---|---|---|---|
| F1 | all | 18 of 47 | 18 of 47 | 0 of 47 | 0 of 31 | 0 of 31 | 0 of 31 |
| F1 | one action at one infoset | 3 of 17 | 3 of 17 | 0 of 17 | 0 of 27 | 0 of 27 | 0 of 27 |
| F1 | larger cuts | 15 of 30 | 15 of 30 | 0 of 30 | 0 of 4 | 0 of 4 | 0 of 4 |
| F2 | all | 29 of 47 | 29 of 47 | 0 of 47 | 1 of 31 | 1 of 31 | 0 of 31 |
| F2 | one action at one infoset | 9 of 17 | 9 of 17 | 0 of 17 | 0 of 27 | 0 of 27 | 0 of 27 |
| F2 | larger cuts | 20 of 30 | 20 of 30 | 0 of 30 | 1 of 4 | 1 of 4 | 0 of 4 |
| F3 | all | 24 of 47 | 24 of 47 | 0 of 47 | 1 of 31 | 1 of 31 | 0 of 31 |
| F3 | one action at one infoset | 6 of 17 | 6 of 17 | 0 of 17 | 0 of 27 | 0 of 27 | 0 of 27 |
| F3 | larger cuts | 18 of 30 | 18 of 30 | 0 of 30 | 1 of 4 | 1 of 4 | 0 of 4 |

**The pilot's lines on the changed games** (flatness under 1e-3 or gap under 1e-6)

|  | stuck | between | cured |
|---|---|---|---|
| flat | 0 | 0 | 0 |
| near-tie | 0 | 0 | 0 |
| neither | 31 | 2 | 47 |

**P3**, 80 removals without a near-tie, 49 of them solved: rank correlation with UCF's iterations: F1 -0.69, F2 -0.85, F3 -0.85, gap -0.68, sequences 0.45, nodes 0.56.

**P2**, a deal left out: solved by 50,000 in most copies 8 of 9, by 10,000 8 of 9.

## `signal:seed=1777+skew:2:8787`

Unchanged: UCF stuck, level -7.0; 1760 sequences; F1 0.0012, F2 0.00059, F3 0.013, smallest gap 2.6e-07.

**Outcomes by kind**

| Removed | n | cured | between | stuck | median F1 | median gap |
|---|---|---|---|---|---|---|
| action | 35 | 0 | 0 | 35 | 0.0012 | 2.6e-07 |
| history | 8 | 0 | 0 | 8 | 0.0012 | 2.6e-07 |
| deal | 12 | 2 | 1 | 9 | 0.0016 | 2.6e-07 |
| merge | 12 | 1 | 1 | 10 | 0.00049 | 3.5e-07 |
| board | 4 | 2 | 0 | 2 | 0.0018 | 4.5e-06 |
| rank | 4 | 3 | 1 | 0 | 0.56 | 0.00033 |
| raises | 2 | 1 | 0 | 1 | 0.014 | 0.00051 |
| round | 1 | 1 | 0 | 0 | 1 | 0.00015 |
| transform | 1 | 1 | 0 | 0 | 0.0074 | 0.00031 |
| unused | 1 | 0 | 0 | 1 | 0.0013 | nan |

**P1: how many show one of the two signs**

Flatness undefined: rank 1 (cured), rank 2 (cured). Only one coupled direction, so F1 is 1: rank 0 (between), round 2 (cured).

| Flatness | Removals | cured: either | flatness x5 | near-tie gone | stuck: either | flatness x5 | near-tie gone |
|---|---|---|---|---|---|---|---|
| F1 | all | 10 of 11 | 5 of 11 | 10 of 11 | 9 of 66 | 1 of 66 | 9 of 66 |
| F1 | one action at one infoset | 0 of 0 | 0 of 0 | 0 of 0 | 1 of 35 | 0 of 35 | 1 of 35 |
| F1 | larger cuts | 10 of 11 | 5 of 11 | 10 of 11 | 8 of 31 | 1 of 31 | 8 of 31 |
| F2 | all | 11 of 11 | 10 of 11 | 10 of 11 | 9 of 66 | 2 of 66 | 9 of 66 |
| F2 | one action at one infoset | 0 of 0 | 0 of 0 | 0 of 0 | 1 of 35 | 0 of 35 | 1 of 35 |
| F2 | larger cuts | 11 of 11 | 10 of 11 | 10 of 11 | 8 of 31 | 2 of 31 | 8 of 31 |
| F3 | all | 10 of 11 | 5 of 11 | 10 of 11 | 11 of 66 | 3 of 66 | 9 of 66 |
| F3 | one action at one infoset | 0 of 0 | 0 of 0 | 0 of 0 | 2 of 35 | 1 of 35 | 1 of 35 |
| F3 | larger cuts | 10 of 11 | 5 of 11 | 10 of 11 | 9 of 31 | 2 of 31 | 8 of 31 |

**The pilot's lines on the changed games** (flatness under 1e-3 or gap under 1e-6)

|  | stuck | between | cured |
|---|---|---|---|
| flat | 12 | 2 | 1 |
| near-tie | 57 | 2 | 0 |
| neither | 6 | 1 | 10 |

**P3**, 21 removals without a near-tie, 12 of them solved: rank correlation with UCF's iterations: F1 -0.48, F2 -0.72, F3 -0.48, gap -0.47, sequences 0.27, nodes 0.36.

**P2**, a deal left out: solved by 50,000 in most copies 3 of 12, by 10,000 2 of 12.
