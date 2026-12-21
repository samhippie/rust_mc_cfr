# Topic 01 follow-up 4: the prototype's PDCFR+ with the lab's discount timing

Written by `analysis/f01_audit.py` from `experiments/f01_audit.py`'s results. Lab order: `analysis/prototype.py` patched so each iteration plays RM+(d(t) R + m), as `lab run` does, instead of RM+(R + m); everything else (games, iterations, measures) is the recorded experiment's own function. Rounding copy: the prototype as it was, on the game scaled by 1 + 1e-10, to show how far a recorded number moves with no change of rule.

**The patch against `lab run`** (`experiments/f01_audit.py verify`; NashConv, not over the range)

```
kuhn           at  10: last  lab-order 1.154911791723e-01  t01 1.154911791723e-01  lab 1.154911791723e-01  prototype 2.331169103786e-01
                       average5  5.043631472450e-02  lab 5.043631472450e-02  prototype's linear 4.783016237529e-02
kuhn           at 100: last  lab-order 1.467665347588e-08  t01 1.467665347588e-08  lab 1.467665314006e-08  prototype 4.411025988915e-09
                       average5  2.994543833734e-07  lab 2.994543835658e-07  prototype's linear 5.652529019855e-04
duel:seed=11   at  10: last  lab-order 3.166992112156e-03  t01 3.166992112156e-03  lab 3.166992112156e-03  prototype 3.319124654100e-03
                       average5  8.792252356316e-04  lab 8.792252356316e-04  prototype's linear 1.965239247853e-03
duel:seed=11   at 100: last  lab-order 4.514955973443e-03  t01 4.514955973443e-03  lab 4.514955973441e-03  prototype 4.744272374486e-03
                       average5  3.056539423812e-04  lab 3.056539423812e-04  prototype's linear 3.412605546009e-04
leduc          at  10: last  lab-order 8.137017960853e-01  t01 8.137017960853e-01  lab 8.137017960851e-01  prototype 9.740089380244e-01
                       average5  1.161247239670e+00  lab 1.161247239670e+00  prototype's linear 1.426996631403e+00
leduc          at 100: last  lab-order 3.804026650620e-01  t01 3.804026650620e-01  lab 3.804018954929e-01  prototype 3.737816826935e-01
                       average5  4.103666861030e-02  lab 4.103665788808e-02  prototype's linear 4.049193104127e-02
```

## E12 `dynamics` (e12_resist.py, 5,000 iterations, 34 stalled games)

Recorded claim (`analysis/e12.py`'s tables): at 5,000 iterations the midpoint of the last two iterates beats the last iterate by 10 times or more on some hard games and some solved ones ("early on, cycling isn't confined to them"). Hard: the stalled games neither restart rule solved by 50,000 iterations (`e12_resist.stalled()`); only those with at most 2,100 sequences a player are run.

| Run | Hard: midpoint 10x better | Solved: midpoint 10x better | Median last | Median midpoint | Median average (weights t) | Median polish at 5,000 |
|---|---|---|---|---|---|---|
| recorded | 2 of 5 | 4 of 29 | 4.3e-06 | 1.8e-06 | 1.2e-06 | 4.2e-17 |
| lab order | 3 of 5 | 5 of 29 | 4.7e-06 | 2.6e-06 | 1.5e-06 | 3.1e-17 |
| rounding copy | 3 of 5 | 5 of 29 | 5.8e-06 | 1.8e-06 | 1.2e-06 | 3.8e-17 |

**Per game, against the recorded run** (NashConv floored at 2e-15 of the range; the 1e-15 floor gives the same counts unless shown)

| Run over recorded | Measure | Least | Median | Largest | Within 2x | Beyond 10x |
|---|---|---|---|---|---|---|
| lab order | last | 0.17 | 1.00 | 3.1e+08 | 29 of 34 | 2 |
| lab order | midpoint | 0.03 | 1.00 | 3.1e+08 | 27 of 34 | 4 |
| lab order | average | 0.85 | 1.00 | 1.8 | 34 of 34 | 0 |
| rounding copy | last | 0.72 | 1.00 | 79 | 33 of 34 | 1 |
| rounding copy | midpoint | 0.029 | 1.00 | 1.2 | 33 of 34 | 1 |
| rounding copy | average | 0.99 | 1.00 | 1.1 | 34 of 34 | 0 |

Games where either run is more than 2x from the recorded last iterate:

| Game | Recorded last | Lab order | Rounding copy |
|---|---|---|---|
| `duel:seed=62` | 5.4e-13 | 1.6e-12 | 5.4e-13 |
| `signal:seed=31` | 5.6e-18 | 2.9e-08 | 2.1e-18 |
| `signal:seed=43` | 1.9e-07 | 3.3e-08 | 1.4e-07 |
| `signal:seed=30` | 2.8e-04 | 1.0e-04 | 2.8e-04 |
| `signal:seed=7` | 3.2e-17 | 6.2e-07 | 1.2e-17 |
| `signal:seed=48` | 4.3e-06 | 5.2e-06 | 3.4e-04 |

The lab's t^5 average over the prototype's linear one (lab order): median 0.51.

**Where the last iterate collapses on the two games that moved most** (first checkpoint, every 25 iterations, at 1e-13 of the range). For reference, the lab's own `pdcfr+` in E11 (`results/e11-long.csv.gz`, Rust, before the determinism fix, checkpoints a factor 1.78 apart): the last checkpoint above 1e-13 and the first at or below.

| Game | Prototype as recorded | Its rounding copy | Lab order | Lab (E11): above, at or below |
|---|---|---|---|---|
| `signal:seed=31` | 800 | 800 | 13,750 | 10,000, 17,783 |
| `signal:seed=7` | 1,325 | 1,325 | 6,900 | 3,162, 5,623 |

## E12 `check` (e12_cycle.py, 20,000 iterations, the 14 hard games)

Recorded claim: 10 of the 14 cycle with period two (the plans move far in one iteration and come back in two; kind = cycle when the move in two is under a fifth of the move in one), the midpoint beating the better iterate by 3 to 1,550 times; the three duels and `leduc:bets=2-2` drift.

| Game | Recorded: last, kind, midpoint gain | Lab order: last, kind, gain | Rounding copy: last, kind, gain |
|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | 2.7e-04, cycle, 825 | 2.8e-04, cycle, 851 | 2.9e-04, cycle, 824 |
| `leduc:cap=1` | 1.3e-04, cycle, 224 | 1.3e-04, cycle, 226 | 1.3e-04, cycle, 224 |
| `duel:seed=53` | 8.9e-08, drift, 1 | 8.9e-08, drift, 1 | 8.9e-08, drift, 1 |
| `signal:seed=30` | 6.7e-04, cycle, 10 | 5.1e-05, drift, 1 | 6.6e-05, drift, 1 |
| `leduc:bets=2-2` | 2.6e-06, drift, 1 | 1.5e-06, drift, 1 | 1.1e-06, drift, 1 |
| `signal:seed=34` | 2.5e-04, cycle, 337 | 2.4e-04, cycle, 309 | 2.5e-04, cycle, 338 |
| `leduc+noise:0.1:953+skew:2:122` | 1.9e-04, cycle, 7 | 2.0e-04, cycle, 5 | 1.8e-04, cycle, 14 |
| `duel:seed=27` | 3.9e-06, drift, 1 | 3.3e-06, drift, 1 | 3.9e-06, drift, 1 |
| `signal:seed=9` | 6.6e-05, cycle, 106 | 9.6e-05, cycle, 148 | 6.3e-05, cycle, 89 |
| `signal:seed=63` | 1.1e-04, cycle, 6 | 9.6e-05, cycle, 14 | 8.3e-05, cycle, 6 |
| `signal:seed=5` | 2.8e-04, cycle, 1555 | 2.8e-04, cycle, 1183 | 2.8e-04, cycle, 1346 |
| `duel:seed=51` | 1.3e-07, drift, 1 | 1.3e-07, drift, 1 | 1.3e-07, drift, 1 |
| `signal:seed=890+skew:1:891` | 1.3e-04, cycle, 10 | 1.4e-04, cycle, 12 | 1.6e-04, cycle, 14 |
| `signal:seed=19` | 5.2e-04, cycle, 3 | 5.1e-04, cycle, 3 | 2.6e-04, cycle, 5 |

- recorded: 10 of 14 cycle, midpoint gain 3 to 1555; drift: `duel:seed=53`, `leduc:bets=2-2`, `duel:seed=27`, `duel:seed=51`
- lab: 9 of 14 cycle, midpoint gain 3 to 1183; drift: `duel:seed=53`, `signal:seed=30`, `leduc:bets=2-2`, `duel:seed=27`, `duel:seed=51`
- copy: 9 of 14 cycle, midpoint gain 5 to 1346; drift: `duel:seed=53`, `signal:seed=30`, `leduc:bets=2-2`, `duel:seed=27`, `duel:seed=51`
Kind as recorded: lab, 13 of 14 games.
Kind as recorded: copy, 13 of 14 games.

**Half the prediction** (`MODE=theta:0.5 check`; recorded claim: the three games still cycle)

| Game | Recorded: last, kind, gain | Lab order: last, kind, gain |
|---|---|---|
| `leduc:cap=1` | 6.0e-05, cycle, 5 | 1.6e-04, cycle, 5 |
| `leduc+skew:2:883+drop:0.25:838` | 2.8e-04, cycle, 617 | 2.5e-04, cycle, 5222 |
| `signal:seed=30` | 5.3e-04, cycle, 10 | 9.1e-05, drift, 2 |

## E12 `restart` (e12_cycle.py: PDCFR+ to 20,000, then a restart; the last iterate's NashConv k iterations later)

Recorded claims: a restart from the average or the midpoint is back on the cycle within 1 to 10 iterations; with the regret sum tripled at the midpoint, `leduc+skew:2:883+drop:0.25:838` reaches 2.8e-14 three thousand iterations later (ten times is slower, a hundred times worse); on `leduc:cap=1` the tripled sum keeps the iterate 5 to 30 times below the cycle.

| Game | From | Run | +0 | +1 | +3 | +10 | +100 | +1,000 | +3,000 |
|---|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | carry on | recorded | 2.7e-04 | 2.9e-04 | 2.9e-04 | 2.7e-04 | 2.7e-04 | 2.7e-04 | 2.5e-04 |
| `leduc+skew:2:883+drop:0.25:838` | carry on | lab order | 2.8e-04 | 2.9e-04 | 2.9e-04 | 2.8e-04 | 2.8e-04 | 2.8e-04 | 2.5e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average | recorded | 5.6e-06 | 2.5e-04 | 2.6e-04 | 2.5e-04 | 2.9e-04 | 2.9e-04 | 2.8e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average | lab order | 5.6e-06 | 2.5e-04 | 2.6e-04 | 2.5e-04 | 2.9e-04 | 2.9e-04 | 2.8e-04 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint | recorded | 3.3e-07 | 1.8e-04 | 2.5e-04 | 3.1e-04 | 2.8e-04 | 2.9e-04 | 2.8e-04 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint | lab order | 3.3e-07 | 1.8e-04 | 2.5e-04 | 3.1e-04 | 2.9e-04 | 2.9e-04 | 2.8e-04 |
| `leduc:cap=1` | carry on | recorded | 1.3e-04 | 2.0e-04 | 2.0e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 |
| `leduc:cap=1` | carry on | lab order | 1.3e-04 | 2.0e-04 | 2.0e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 |
| `leduc:cap=1` | average | recorded | 2.7e-05 | 1.9e-04 | 1.3e-04 | 9.0e-05 | 1.4e-04 | 1.3e-04 | 1.3e-04 |
| `leduc:cap=1` | average | lab order | 2.7e-05 | 1.9e-04 | 1.3e-04 | 9.3e-05 | 1.7e-04 | 2.0e-04 | 1.9e-04 |
| `leduc:cap=1` | midpoint | recorded | 6.0e-07 | 1.9e-05 | 3.0e-05 | 1.7e-04 | 2.0e-04 | 2.0e-04 | 1.9e-04 |
| `leduc:cap=1` | midpoint | lab order | 6.0e-07 | 1.8e-05 | 2.7e-05 | 1.6e-04 | 2.0e-04 | 2.0e-04 | 1.9e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average x3 | recorded | 5.6e-06 | 1.2e-04 | 1.7e-04 | 1.2e-04 | 3.4e-06 | 1.9e-06 | 8.4e-07 |
| `leduc+skew:2:883+drop:0.25:838` | average x3 | lab order | 5.6e-06 | 1.1e-04 | 1.7e-04 | 1.2e-04 | 3.4e-06 | 1.6e-06 | 6.4e-07 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x3 | recorded | 3.3e-07 | 5.8e-05 | 6.7e-05 | 3.8e-05 | 3.0e-07 | 1.3e-09 | 2.8e-14 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x3 | lab order | 3.3e-07 | 5.8e-05 | 6.7e-05 | 3.8e-05 | 3.0e-07 | 1.2e-09 | 2.2e-14 |
| `leduc+skew:2:883+drop:0.25:838` | average x10 | recorded | 5.6e-06 | 3.5e-06 | 3.1e-05 | 1.7e-04 | 1.2e-04 | 6.2e-06 | 2.6e-06 |
| `leduc+skew:2:883+drop:0.25:838` | average x10 | lab order | 5.6e-06 | 3.5e-06 | 2.9e-05 | 1.6e-04 | 1.2e-04 | 6.2e-06 | 3.2e-06 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x10 | recorded | 3.3e-07 | 1.7e-05 | 3.3e-05 | 7.3e-05 | 3.9e-05 | 4.5e-07 | 5.0e-08 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x10 | lab order | 3.3e-07 | 1.7e-05 | 3.3e-05 | 7.2e-05 | 3.9e-05 | 4.7e-07 | 4.4e-08 |
| `leduc+skew:2:883+drop:0.25:838` | average x100 | recorded | 5.6e-06 | 3.1e-06 | 3.1e-06 | 3.3e-06 | 1.6e-04 | 2.5e-04 | 1.9e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average x100 | lab order | 5.6e-06 | 3.1e-06 | 3.1e-06 | 3.3e-06 | 1.6e-04 | 2.5e-04 | 1.9e-04 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x100 | recorded | 3.3e-07 | 1.0e-06 | 2.8e-06 | 8.9e-06 | 7.4e-05 | 8.8e-05 | 6.8e-05 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x100 | lab order | 3.3e-07 | 1.0e-06 | 2.7e-06 | 8.8e-06 | 7.4e-05 | 8.8e-05 | 6.9e-05 |
| `leduc:cap=1` | average x3 | recorded | 2.7e-05 | 7.6e-05 | 8.6e-05 | 1.4e-04 | 7.7e-05 | 4.0e-05 | 3.7e-05 |
| `leduc:cap=1` | average x3 | lab order | 2.7e-05 | 7.4e-05 | 8.4e-05 | 1.3e-04 | 7.7e-05 | 4.1e-05 | 3.7e-05 |
| `leduc:cap=1` | midpoint x3 | recorded | 6.0e-07 | 1.1e-05 | 9.9e-06 | 2.6e-05 | 8.7e-06 | 4.0e-06 | 6.2e-06 |
| `leduc:cap=1` | midpoint x3 | lab order | 6.0e-07 | 1.0e-05 | 9.8e-06 | 2.5e-05 | 9.8e-06 | 3.9e-06 | 6.4e-06 |
| `leduc:cap=1` | average x10 | recorded | 2.7e-05 | 5.2e-05 | 4.3e-05 | 6.5e-05 | 1.4e-04 | 1.2e-04 | 1.0e-04 |
| `leduc:cap=1` | average x10 | lab order | 2.7e-05 | 5.2e-05 | 4.5e-05 | 6.3e-05 | 1.4e-04 | 1.2e-04 | 9.2e-05 |
| `leduc:cap=1` | midpoint x10 | recorded | 6.0e-07 | 4.8e-06 | 8.2e-06 | 9.9e-06 | 2.8e-05 | 1.4e-05 | 9.1e-06 |
| `leduc:cap=1` | midpoint x10 | lab order | 6.0e-07 | 4.5e-06 | 7.7e-06 | 9.4e-06 | 2.7e-05 | 1.4e-05 | 8.4e-06 |
| `leduc:cap=1` | average x100 | recorded | 2.7e-05 | 2.3e-05 | 2.4e-05 | 2.9e-05 | 5.7e-05 | 1.4e-04 | 1.2e-04 |
| `leduc:cap=1` | average x100 | lab order | 2.7e-05 | 2.4e-05 | 2.4e-05 | 2.9e-05 | 5.7e-05 | 1.4e-04 | 1.2e-04 |
| `leduc:cap=1` | midpoint x100 | recorded | 6.0e-07 | 9.2e-07 | 1.4e-06 | 3.1e-06 | 1.0e-05 | 3.0e-05 | 2.0e-05 |
| `leduc:cap=1` | midpoint x100 | lab order | 6.0e-07 | 9.0e-07 | 1.3e-06 | 2.9e-06 | 9.8e-06 | 2.9e-05 | 2.0e-05 |

## E12 `predict` (e12_cycle.py, to 100,000 iterations)

Each cell: the iteration the better of the last iterate and the (linear) average first reaches 1e-13 of the range, or the last iterate's and the average's NashConv at 100,000. Recorded claims: half the prediction brings `leduc+skew:2:883+drop:0.25:838` to the floor at 42,170 against 74,989 and `leduc:cap=1`'s last iterate to 6.9e-7 against 8.8e-5, and changes nothing on `signal:seed=30` and 34; the mean of the last two changes nothing (610 to 1,770 times above the average); without the prediction the last iterate stays 750 to 6,200 times above the average on the four cycling games. `none` has no prediction, so the order can't change it (the lab-order run reproduces it); its last column is the last iterate over the lab's t^5 average.

| Game | Mode | Recorded | Lab order | Rounding copy (as published) | Last / average at the end: recorded, lab order | ... / t^5 average (lab order) |
|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | as published | at 74,989 | at 74,989 | at 74,989 | 0, 0 | 0 |
| `leduc+skew:2:883+drop:0.25:838` | half | at 42,170 | at 42,170 |  | 0, 0 | 0 |
| `leduc+skew:2:883+drop:0.25:838` | mean of the last two | at 74,989 | at 100,000 |  | 0, 0 | 0 |
| `leduc+skew:2:883+drop:0.25:838` | none | 2e-04, 3e-08 | 2e-04, 3e-08 |  | 6224, 6224 | 8794 |
| `leduc:cap=1` | as published | 9e-05, 1e-07 | 9e-05, 1e-07 | 9e-05, 1e-07 | 759, 765 | 1089 |
| `leduc:cap=1` | half | 7e-07, 5e-08 | 6e-07, 5e-08 |  | 14, 13 | 87 |
| `leduc:cap=1` | mean of the last two | 7e-05, 1e-07 | 7e-05, 1e-07 |  | 657, 660 | 1174 |
| `leduc:cap=1` | none | 2e-04, 1e-07 | 2e-04, 1e-07 |  | 1548, 1548 | 2389 |
| `signal:seed=30` | as published | 2e-04, 2e-07 | 2e-04, 2e-07 | 2e-04, 2e-07 | 966, 1021 | 1584 |
| `signal:seed=30` | half | 2e-04, 2e-07 | 1e-04, 2e-07 |  | 1053, 873 | 1468 |
| `signal:seed=30` | mean of the last two | 1e-04, 2e-07 | 2e-04, 2e-07 |  | 612, 1013 | 1669 |
| `signal:seed=30` | none | 1e-05, 2e-08 | 1e-05, 2e-08 |  | 751, 751 | 2721 |
| `signal:seed=34` | as published | 1e-04, 1e-07 | 1e-04, 1e-07 | 1e-04, 1e-07 | 1107, 1136 | 1166 |
| `signal:seed=34` | half | 1e-04, 1e-07 | 1e-04, 1e-07 |  | 990, 913 | 1005 |
| `signal:seed=34` | mean of the last two | 2e-04, 9e-08 | 6e-05, 9e-08 |  | 1770, 736 | 832 |
| `signal:seed=34` | none | 8e-05, 3e-08 | 8e-05, 3e-08 |  | 2387, 2387 | 2200 |
| `duel:seed=53` | as published | 9e-08, 9e-08 | 9e-08, 9e-08 | 9e-08, 9e-08 | 1, 1 | 1 |
| `duel:seed=53` | half | 9e-08, 9e-08 | 9e-08, 9e-08 |  | 1, 1 | 1 |
| `duel:seed=53` | mean of the last two | 9e-08, 9e-08 | 9e-08, 9e-08 |  | 1, 1 | 1 |
| `duel:seed=53` | none | 8e-08, 4e-08 | 8e-08, 4e-08 |  | 2, 2 | 3 |

## E12 `oracle` (e12_resist.py, 20,000 iterations at most)

| Game | Kind | Recorded: best at the end | Lab order |
|---|---|---|---|
| `duel:seed=53` | support | 1.6e-14 at 207 | 8.0e-14 at 207 |
| `duel:seed=53` | support+unreached | 1.6e-14 at 207 | 8.0e-14 at 207 |
| `duel:seed=53` | full | 8.8e-08 at 20,000 | 8.8e-08 at 20,000 |
| `leduc:cap=1` | support | 6.4e-03 at 20,000 | 6.4e-03 at 20,000 |
| `leduc:cap=1` | support+unreached | 3.9e-03 at 20,000 | 3.9e-03 at 20,000 |
| `leduc:cap=1` | full | 9.3e-07 at 20,000 | 9.2e-07 at 20,000 |
| `leduc+skew:2:883+drop:0.25:838` | support | 3.2e-03 at 20,000 | 3.2e-03 at 20,000 |
| `leduc+skew:2:883+drop:0.25:838` | support+unreached | 1.5e-02 at 20,000 | 1.5e-02 at 20,000 |
| `leduc+skew:2:883+drop:0.25:838` | full | 7.6e-07 at 20,000 | 7.6e-07 at 20,000 |

## E12 `sharpness` at the points PDCFR+ visits (e12_resist.py: NashConv over the distance to the equilibria, the smallest over the average and the last iterate at 100, 300, 1,000 and 3,000 iterations)

Recorded claim (E12's table): of the solved games, 20 of 44 are at or below the hard games' largest value.

| Run | Games | Hard: median, largest | Solved: median | Solved at or below the hard games' largest | Where the smallest is: last iterate, average |
|---|---|---|---|---|---|
| recorded | 58 (14 hard) | 1.3e-05, 3.0e-05 | 3.6e-05 | 20 of 44 | 10, 48 |
| lab order | 58 (14 hard) | 1.3e-05, 3.6e-05 | 3.6e-05 | 22 of 44 | 8, 50 |

Per game, lab order over recorded: 0.56 to 1.2 (median 1.00).

## E16 oracle (e16_oracle.py, 20,000 iterations)

Oracle solved (1e-13 of the range in the full game, the least of last iterate and average every 50 iterations): recorded 6 of 34, lab order 6 of 34; the same verdict on 34 games. Changed: none.

- lab order, on_path_unique against solved: False: {False: np.int64(28), True: np.int64(5)}; True: {False: np.int64(0), True: np.int64(1)}
- lab order, plan_unique against solved: False: {False: np.int64(28), True: np.int64(5)}; True: {False: np.int64(0), True: np.int64(1)}
- lab order, cut_same against solved: False: {False: np.int64(17), True: np.int64(0)}; True: {False: np.int64(11), True: np.int64(6)}

**`compare`** (E16's classification of the cut-down run; recorded claim: 17 find an equilibrium the game lacks, 16 no faster, `duel:seed=53` helps; the uncut run reaches the floor on the other 5 games the oracle solved)

| Cut-down run | Recorded games | Lab order games | Uncut at 1e-13 or below: recorded, lab order |
|---|---|---|---|
| finds an equilibrium the game lacks | 17 | 17 | 5, 5 |
| no faster | 16 | 16 | 5, 5 |
| helps | 1 | 1 | 0, 0 |

Games whose class changed: none.
`duel:seed=53`: uncut 8.6e-08 → 8.5e-08, cut 1.0e-15 → 1.0e-15.

## E12 `settle` (e12_resist.py: PDCFR+ until the last iterate is at 1e-13 of the range)

Recorded claim: on the five games the last iterate's NashConv starts its fall at the checkpoint where the set of actions it plays stops changing, or at the next one, and passes 1e-13 within four more (a factor of at most 1.8). The recorded runs have checkpoints 16 a decade (the grid of 10,000,000 iterations); the reruns were given 2,000,000, so theirs are 17.8 a decade and fall on other iterations. Columns: the collapse (first checkpoint at 1e-13, with the checkpoint before it: the collapse lies between); the support settles: the first checkpoint from which the played set (behaviour probability above 1e-9, at infosets the final iterate reaches) is the final one at every later checkpoint (E12's "support last changes"); the fall: the first checkpoint at a tenth or less of the plateau (the highest NashConv over the four checkpoints before the support settles); the checkpoints from the support settling to the fall and from the fall to the collapse; and the last iterate's NashConv at the checkpoint before the support settles and at it.

| Game | Run | Collapse (after) | Support settles | Fall | Checkpoints: settle to fall, fall to collapse | NashConv: before it settles, when it settles |
|---|---|---|---|---|---|---|
| `duel:seed=53` | recorded | 700,211 (616,716) | 700,211 | 700,211 | 0, 0 | 1.3e-08, 0.0e+00 |
| `duel:seed=53` | lab order | 709,507 (623,300) | 709,507 | 709,507 | 0, 0 | 1.3e-08, 0.0e+00 |
| `duel:seed=53` | rounding copy | 709,507 (623,300) | 709,507 | 709,507 | 0, 0 | 1.2e-08, 0.0e+00 |
| `leduc+skew:2:883+drop:0.25:838` | recorded | 62,555 (54,296) | 62,555 | 62,555 | 0, 0 | 2.4e-04, 2.0e-16 |
| `leduc+skew:2:883+drop:0.25:838` | lab order | 68,911 (60,539) | 46,721 | 60,539 | 2, 1 | 2.4e-04, 2.7e-04 |
| `leduc+skew:2:883+drop:0.25:838` | rounding copy | 68,911 (60,539) | 60,539 | 60,539 | 0, 1 | 2.4e-04, 5.5e-13 |
| `leduc:cap=1` | recorded | 795,011 (700,211) | 543,178 | 543,178 | 0, 3 | 3.5e-05, 1.6e-07 |
| `leduc:cap=1` | lab order | 807,636 (709,507) | 481,037 | 547,568 | 1, 3 | 3.6e-05, 5.8e-05 |
| `signal:seed=5` | recorded | 95,660 (83,031) | 72,069 | 72,069 | 0, 2 | 5.3e-05, 2.0e-06 |
| `signal:seed=5` | lab order | 101,641 (89,291) | 78,442 | 78,442 | 0, 2 | 5.9e-05, 2.0e-10 |
| `signal:seed=34` | recorded | 296,932 (257,731) | 168,537 | 194,171 | 1, 3 | 1.2e-04, 1.1e-04 |
| `signal:seed=34` | lab order | 286,511 (251,700) | 149,915 | 170,650 | 1, 4 | 1.2e-04, 1.1e-04 |

**The played set on the plateau, by the parity of the checkpoint** (checkpoints from 1,000 on with NashConv above 1e-9). An iterate in a cycle of period two plays an action in one iteration and not in the next, so its played set matches the final one in one phase only: at checkpoints of one parity.

| Game | Run | Plateau checkpoints | ... with the final played set | ... of them odd, even | Plateau checkpoints odd, even |
|---|---|---|---|---|---|
| `duel:seed=53` | recorded | 51 | 0 | 0, 0 | 24, 27 |
| `duel:seed=53` | lab order | 50 | 0 | 0, 0 | 22, 28 |
| `duel:seed=53` | rounding copy | 50 | 0 | 0, 0 | 22, 28 |
| `leduc+skew:2:883+drop:0.25:838` | recorded | 29 | 2 | 0, 2 | 10, 19 |
| `leduc+skew:2:883+drop:0.25:838` | lab order | 31 | 6 | 6, 0 | 14, 17 |
| `leduc+skew:2:883+drop:0.25:838` | rounding copy | 31 | 5 | 1, 4 | 14, 17 |
| `leduc:cap=1` | recorded | 50 | 5 | 4, 1 | 24, 26 |
| `leduc:cap=1` | lab order | 48 | 4 | 4, 0 | 22, 26 |
| `signal:seed=5` | recorded | 31 | 7 | 1, 6 | 12, 19 |
| `signal:seed=5` | lab order | 33 | 4 | 4, 0 | 16, 17 |
| `signal:seed=34` | recorded | 37 | 8 | 7, 1 | 14, 23 |
| `signal:seed=34` | lab order | 40 | 15 | 13, 2 | 19, 21 |

