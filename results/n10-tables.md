# Next-rule experiment B: GTPOOL on the wider sets, a coin for its test, growth on the half-prediction rules

Written by `analysis/n10_tables.py`:

```
Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse, G = /pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double):
  UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  GTPOOL   UCF with G before the restarts
  RANDOM   GTPOOL with a seeded coin for the test's verdict, P per game = GTPOOL's keep share there
  OWN      the same with P per infoset (three games)
  NEW, NEWCF, NEW+G, NEWCF+G   experiment A's rules, without and with G

Copies (the game scaled by K = 1 + k 1e-10, k = 0, 1, -1, 2, -2, `lab run --jobs 1`, precise, unless said):
  GTPOOL, RANDOM   results/n10-gtlong, n10-randlong (the 69 at 50,000; 5 copies, 3 on 7 of the heavy 8) and
                   n10-gthalfb, n10-randhalfb (half B at 5,000; 5 copies)
  OWN              results/n10-own (the two growth games and signal:seed=34 at 50,000; 5 copies)
  NEWCF+G, NEW+G   results/n10-combo, n10-combonew (the 15 at 50,000; 5 copies)
  UCF, NEW, NEWCF  as experiment A assembled them (analysis/n16_tables.py data_69, half_data): UCF is the
                   re-check's shifted copies (plain scoring; 1-5 copies on the heavy 8), NEW and NEWCF
                   results/n16-long69 plus n10-base (k = 2, -2 on the one of the 15 that is a heavy game)
  GROW             UCF + /pacegrow:8:10:1.5 (topic 14), its copies from f14-growref and f10-grow
  "UCF, pooled"    UCF's copies with topic 10 follow-up 1's five precise ones (f10-ucf) added on its 16 games

Scores: log10 min(answer, last iterate) NashConv at the budget, floored first: rel2 = 2e-15 x range decides,
abs = 1e-15 alongside. Ratios: geometric mean over games of the first arm's NashConv over the second's,
5-95% band over 20,000 draws of one copy per game and arm (analysis/rep2_tables.py compare). A game is won in
every copy when the first arm's worst copy beats the second's best by more than 0.01. Gaps are per game, in
orders: the first arm's mean over copies less the second's (positive: the first is worse).
```

## Reproduction

Follow-up 1's GTPOOL runs (`f10-gtpool.csv.gz`), rerun with this round's binary: 80 of 80 identical at every checkpoint (steps, touches, both NashConvs, to the last bit).

## Q1: GTPOOL against UCF

### GTPOOL / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 69 | 69 | 1.87 (1.25-2.82) | 2.07 (1.29-3.33) | 2.25x | 1.51-2.36 | 1.65 (1.16-2.34) | 2 / 4 | 4 / 8 | 2 | 52 | 3-5; 1-5 |
| the 67, without the two growth games | 67 | 2.22 (1.48-3.39) | 2.47 (1.52-4.05) | 2.29x | 1.79-2.79 | 1.97 (1.38-2.81) | 0 / 4 | 2 / 8 | 2 | 52 | 3-5; 1-5 |
| the two growth games | 2 | 0.00569 (0.000655-0.047) | 0.00569 (0.000655-0.047) | 71.8x | 0.00166-0.019 | - | 2 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 12.6 (2.14-62) | 16.6 (2.1-101) | 28.9x | 5.16-31.1 | 0.962 (0.188-4.49) | 0 / 2 | 1 / 3 | 0 | 7 | 5; 3-5 |
| the rest (55) | 55 | 1.52 (1.12-2.25) | 1.63 (1.11-2.55) | 2.01x | 1.27-1.85 | 1.29 (1.04-1.71) | 0 / 2 | 1 / 5 | 2 | 45 | 3-5; 1-5 |
| the 15 | 15 | 8.05 (1.88-30.8) | 11 (2.04-49.1) | 16.4x | 3.85-16.4 | 0.874 (0.215-3.89) | 2 / 3 | 3 / 4 | 1 | 7 | 5; 3-5 |

- all 69: furthest behind on `signal:seed=30` +5.08, `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `signal:seed=34` +4.87, `duel:seed=24` +4.41; furthest ahead on `duel:seed=53` -5.65, `leduc+noise:0.1:953+skew:2:122` -2.51, `signal:seed=9` -1.98, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=53`, `signal:seed=30`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`, `signal:seed=9`. Losses in every copy: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=30`, `signal:seed=34`, `signal:seed=554+mistake:30:1:257`.
- the 67, without the two growth games: furthest behind on `signal:seed=30` +5.08, `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `signal:seed=34` +4.87, `duel:seed=24` +4.41; furthest ahead on `duel:seed=53` -5.65, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=53`, `signal:seed=30`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=30`, `signal:seed=34`, `signal:seed=554+mistake:30:1:257`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.51, `signal:seed=9` -1.98. Wins in every copy: `signal:seed=9`, `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `duel:seed=24` +4.41, `signal:seed=554+mistake:30:1:257` +3.94, `duel:seed=27` +1.03; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=554+mistake:30:1:257`. Wins in every copy: none. Losses in every copy: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.
- the rest (55): furthest behind on `signal:seed=30` +5.08, `signal:seed=34` +4.87, `signal:seed=63` +1.86, `leduc+reveal:0.1` +1.75; furthest ahead on `duel:seed=53` -5.65. Dropped as the 3 largest gaps: `duel:seed=53`, `signal:seed=30`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=30`, `signal:seed=34`.
- the 15: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `signal:seed=34` +4.87, `duel:seed=24` +4.41, `signal:seed=554+mistake:30:1:257` +3.94; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.51, `signal:seed=9` -1.98, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`, `duel:seed=24`. Wins in every copy: `signal:seed=9`, `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.

With follow-up 1's five precise UCF copies added on its 16 games (a sensitivity row):

### GTPOOL / UCF, pooled at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 69 | 69 | 1.72 (1.14-2.61) | 1.89 (1.17-3.06) | 2.29x | 1.41-2.11 | 1.52 (1.04-2.23) | 2 / 2 | 4 / 8 | 2 | 51 | 3-5; 1-10 |
| the 67, without the two growth games | 67 | 2.05 (1.36-3.17) | 2.27 (1.4-3.71) | 2.33x | 1.67-2.54 | 1.82 (1.24-2.67) | 0 / 2 | 2 / 8 | 2 | 51 | 3-5; 1-10 |
| the two growth games | 2 | 0.00426 (0.000243-0.0448) | 0.00426 (0.000243-0.0448) | 185x | 0.00131-0.0129 | - | 2 / 0 | 2 / 0 | 0 | 0 | 5; 10 |
| the 12 PMU froze | 12 | 8.23 (1.36-43.5) | 10.2 (1.32-65.8) | 32x | 3.81-17.7 | 1.04 (0.215-4.42) | 0 / 0 | 1 / 3 | 0 | 6 | 5; 8-10 |

- all 69: furthest behind on `signal:seed=30` +5.08, `signal:seed=34` +4.87, `goofspiel:4:order=random:info=winners:payoff=points` +4.42, `signal:seed=554+mistake:30:1:257` +3.24; furthest ahead on `duel:seed=53` -5.74, `leduc+noise:0.1:953+skew:2:122` -2.52, `signal:seed=9` -2.22, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -0.59. Dropped as the 3 largest gaps: `duel:seed=53`, `signal:seed=30`, `signal:seed=34`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`, `signal:seed=9`. Losses in every copy: `signal:seed=30`, `signal:seed=34`.
- the 67, without the two growth games: furthest behind on `signal:seed=30` +5.08, `signal:seed=34` +4.87, `goofspiel:4:order=random:info=winners:payoff=points` +4.42, `signal:seed=554+mistake:30:1:257` +3.24; furthest ahead on `duel:seed=53` -5.74, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -0.59. Dropped as the 3 largest gaps: `duel:seed=53`, `signal:seed=30`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=30`, `signal:seed=34`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.52, `signal:seed=9` -2.22. Wins in every copy: `signal:seed=9`, `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +4.42, `signal:seed=554+mistake:30:1:257` +3.24, `duel:seed=24` +3.17, `duel:seed=27` +0.75; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -0.59. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`, `duel:seed=24`. Wins in every copy: none. Losses in every copy: none.

### GTPOOL / UCF at 5,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 96 (no growth game among them) | 96 | 4.78 (3.24-6.9) | 5.05 (3.26-7.6) | 2.13x | 3.89-5.86 | 2.83 (1.91-4.11) | 1 / 12 | 6 / 18 | 7 | 70 | 5; 5 |
| the 8 of the 12 in half B | 8 | 449 (31.9-4.19e+03) | 696 (29.3-8.34e+03) | 131x | 121-1.6e+03 | 3.26 (0.196-18.1) | 0 / 3 | 1 / 7 | 2 | 0 | 5; 5 |
| the rest (88) | 88 | 3.16 (2.22-4.45) | 3.23 (2.18-4.69) | 2x | 2.64-3.8 | 1.88 (1.35-2.62) | 1 / 9 | 5 / 11 | 5 | 70 | 5; 5 |

- all 96 (no growth game among them): furthest behind on `leduc+reveal:0.1+dup:2:0.5:930` +8.26, `duel:seed=35` +8.15, `duel:seed=9` +6.82, `signal:seed=44` +6.28; furthest ahead on `signal:seed=19` -2.44, `duel:seed=53` -1.64, `signal:seed=5` -1.01, `signal:seed=30` -0.50. Dropped as the 3 largest gaps: `leduc+reveal:0.1+dup:2:0.5:930`, `duel:seed=35`, `duel:seed=9`. Wins in every copy: `signal:seed=19`. Losses in every copy: `duel:seed=27`, `duel:seed=35`, `duel:seed=38`, `duel:seed=65`, `duel:seed=9`, `duel:seed=932+reveal:0.7`, `goofspiel:5:order=fixed:info=winners:payoff=points`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:suits=3`, `signal:seed=34`, `signal:seed=44`, `signal:seed=890+skew:1:891`.
- the 8 of the 12 in half B: furthest behind on `duel:seed=35` +8.15, `duel:seed=9` +6.82, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` +3.68, `duel:seed=24` +1.22; furthest ahead on `goofspiel:4:order=random:info=winners:payoff=points` -0.08. Dropped as the 3 largest gaps: `duel:seed=35`, `duel:seed=9`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`. Wins in every copy: none. Losses in every copy: `duel:seed=27`, `duel:seed=35`, `duel:seed=9`.
- the rest (88): furthest behind on `leduc+reveal:0.1+dup:2:0.5:930` +8.26, `signal:seed=44` +6.28, `liars-dice:4+mistake:100:0.5:258` +6.09, `signal:seed=34` +5.67; furthest ahead on `signal:seed=19` -2.44, `duel:seed=53` -1.64, `signal:seed=5` -1.01, `signal:seed=30` -0.50. Dropped as the 3 largest gaps: `leduc+reveal:0.1+dup:2:0.5:930`, `signal:seed=44`, `liars-dice:4+mistake:100:0.5:258`. Wins in every copy: `signal:seed=19`. Losses in every copy: `duel:seed=38`, `duel:seed=65`, `duel:seed=932+reveal:0.7`, `goofspiel:5:order=fixed:info=winners:payoff=points`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:suits=3`, `signal:seed=34`, `signal:seed=44`, `signal:seed=890+skew:1:891`.

### The cost at 5,000 and at 50,000

The 38 games of half B that are among the 69, each arm against UCF at both budgets (rel2):

| arm | ratio at 5,000 | ratio at 50,000 | games an order or more behind in the mean at 5,000 | of those, still so at 50,000 | games an order or more behind at 50,000 only |
|---|---|---|---|---|---|
| GTPOOL | 35.9 (14.1-87.3) | 2.6 (1.4-5) | 12 | 2 | 4 |
| RANDOM | 26.5 (11.9-60.3) | 4.21 (1.85-10.1) | 11 | 4 | 5 |

- GTPOOL, gap at 5,000 and at 50,000: `leduc+reveal:0.1+dup:2:0.5:930` +8.26, +0.00; `duel:seed=35` +8.15, +0.00; `duel:seed=9` +6.82, +0.00; `signal:seed=44` +6.28, +0.00; `signal:seed=34` +5.67, +4.87; `duel:seed=38` +5.00, +0.00; `leduc:suits=3` +4.73, +0.19; `duel:seed=65` +4.37, +0.00; `goofspiel:5:order=fixed:info=winners:payoff=points` +3.77, +0.00; `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` +3.68, -1.18; `signal:seed=890+skew:1:891` +3.41, +0.00; `duel:seed=24` +1.22, +4.41; `duel:seed=27` +0.56, +1.03; `goofspiel:4:order=random:info=winners:payoff=points` -0.08, +5.01; `signal:seed=63` -0.12, +1.86; `signal:seed=30` -0.50, +5.08.
- RANDOM, gap at 5,000 and at 50,000: `duel:seed=35` +9.11, +0.00; `leduc+reveal:0.1+dup:2:0.5:930` +8.02, +0.04; `duel:seed=9` +7.34, +1.33; `leduc:suits=3` +6.86, +0.90; `signal:seed=890+skew:1:891` +5.49, +1.06; `signal:seed=34` +5.47, +3.30; `signal:seed=44` +4.02, +0.00; `duel:seed=65` +3.79, +0.00; `goofspiel:5:order=fixed:info=winners:payoff=points` +2.28, +0.08; `duel:seed=64` +1.61, +2.21; `signal:seed=22` +1.11, +0.00; `duel:seed=56` +0.94, +2.77; `duel:seed=24` +0.84, +5.94; `goofspiel:4:order=random:info=winners:payoff=points` -0.14, +7.19; `signal:seed=30` -0.45, +5.16; `signal:seed=5` -1.29, +2.07.

Across games, Spearman correlation of the gap to UCF with GTPOOL's growth there (held; kept per copy):

- the 69 at 50,000 (69 games): held -0.01 (p 0.92); kept +0.29 (p 0.016).
- half B at 5,000 (96 games): held +0.11 (p 0.3); kept +0.23 (p 0.023).

## Q2: the three named games at 50,000

| game | UCF: lowest / median / highest (copies) | GTPOOL: lowest / median / highest (copies) | RANDOM: lowest / median / highest (copies) | OWN: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEW+G: lowest / median / highest (copies) | NEWCF+G: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | -6.67 / -6.33 / -4.99 (5) | -8.37 / -8.27 / -7.42 (5) | -12.34 / -8.24 / -7.56 (5) | -11.11 / -8.14 / -6.33 (5) | -6.32 / -5.53 / -5.09 (5) | -6.87 / -6.26 / -5.94 (5) | -7.41 / -6.85 / -5.46 (5) | -8.04 / -7.08 / -6.50 (5) |
| `leduc+noise:0.1:953+skew:2:122` | -6.20 / -6.09 / -5.96 (5) | -10.15 / -8.56 / -7.17 (5) | -13.28 / -8.82 / -5.90 (5) | -13.28 / -8.94 / -7.00 (5) | -6.16 / -6.06 / -6.04 (5) | -6.18 / -6.09 / -5.93 (5) | -8.14 / -7.53 / -7.09 (5) | -7.64 / -6.85 / -6.74 (5) |
| `signal:seed=34` | -13.22 / -13.22 / -13.22 (5) | -9.32 / -8.23 / -7.59 (5) | -13.22 / -8.72 / -7.27 (5) | -9.50 / -8.37 / -7.92 (5) | -13.22 / -13.22 / -13.22 (5) | -13.22 / -13.22 / -13.22 (5) | -8.96 / -7.91 / -6.77 (5) | -9.24 / -8.21 / -6.93 (5) |

The same with the abs floor:

| game | UCF: lowest / median / highest (copies) | GTPOOL: lowest / median / highest (copies) | RANDOM: lowest / median / highest (copies) | OWN: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEW+G: lowest / median / highest (copies) | NEWCF+G: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | -6.67 / -6.33 / -4.99 (5) | -8.37 / -8.27 / -7.42 (5) | -12.34 / -8.24 / -7.56 (5) | -11.11 / -8.14 / -6.33 (5) | -6.32 / -5.53 / -5.09 (5) | -6.87 / -6.26 / -5.94 (5) | -7.41 / -6.85 / -5.46 (5) | -8.04 / -7.08 / -6.50 (5) |
| `leduc+noise:0.1:953+skew:2:122` | -6.20 / -6.09 / -5.96 (5) | -10.15 / -8.56 / -7.17 (5) | -14.00 / -8.82 / -5.90 (5) | -14.04 / -8.94 / -7.00 (5) | -6.16 / -6.06 / -6.04 (5) | -6.18 / -6.09 / -5.93 (5) | -8.14 / -7.53 / -7.09 (5) | -7.64 / -6.85 / -6.74 (5) |
| `signal:seed=34` | -13.97 / -13.70 / -13.67 (5) | -9.32 / -8.23 / -7.59 (5) | -13.77 / -8.72 / -7.27 (5) | -9.50 / -8.37 / -7.92 (5) | -14.08 / -13.84 / -13.55 (5) | -14.08 / -13.84 / -13.55 (5) | -8.96 / -7.91 / -6.77 (5) | -9.24 / -8.21 / -6.93 (5) |

- `signal:seed=9`: GTPOOL worst -7.42, best -8.37; UCF worst -4.99, best -6.67: GTPOOL wins in every copy (by +0.75 worst-against-best, +1.94 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: GTPOOL worst -7.17, best -10.15; UCF worst -5.96, best -6.20: GTPOOL wins in every copy (by +0.97 worst-against-best, +2.47 by medians; rel2)
- `signal:seed=34`: GTPOOL worst -7.59, best -9.32; UCF worst -13.22, best -13.22: GTPOOL loses in every copy (by -5.63 worst-against-best, -4.99 by medians; rel2)
- `signal:seed=9`: RANDOM worst -7.56, best -12.34; UCF worst -4.99, best -6.67: RANDOM wins in every copy (by +0.90 worst-against-best, +1.91 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: RANDOM worst -5.90, best -13.28; UCF worst -5.96, best -6.20: RANDOM neither (by -0.31 worst-against-best, +2.73 by medians; rel2)
- `signal:seed=34`: RANDOM worst -7.27, best -13.22; UCF worst -13.22, best -13.22: RANDOM neither (by -5.95 worst-against-best, -4.50 by medians; rel2)
- `signal:seed=9`: OWN worst -6.33, best -11.11; UCF worst -4.99, best -6.67: OWN neither (by -0.33 worst-against-best, +1.81 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: OWN worst -7.00, best -13.28; UCF worst -5.96, best -6.20: OWN wins in every copy (by +0.80 worst-against-best, +2.85 by medians; rel2)
- `signal:seed=34`: OWN worst -7.92, best -9.50; UCF worst -13.22, best -13.22: OWN loses in every copy (by -5.31 worst-against-best, -4.85 by medians; rel2)

Against UCF's pooled copies (follow-up 1's added):

- `signal:seed=9`: GTPOOL worst -7.42, best -8.37; UCF, pooled worst -4.86, best -6.67: GTPOOL wins in every copy (by +0.75 worst-against-best, +2.24 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: GTPOOL worst -7.17, best -10.15; UCF, pooled worst -5.89, best -6.20: GTPOOL wins in every copy (by +0.97 worst-against-best, +2.45 by medians; rel2)
- `signal:seed=34`: GTPOOL worst -7.59, best -9.32; UCF, pooled worst -13.22, best -13.22: GTPOOL loses in every copy (by -5.63 worst-against-best, -4.99 by medians; rel2)

## Q3: the coin against the test

The 69 at 50,000:

| arm | games with every copy at the rel2 floor | copies above it |
|---|---|---|
| UCF | 62 of 69 | 24 of 323 |
| GTPOOL | 53 of 69 | 55 of 331 |
| RANDOM | 45 of 69 | 71 of 331 |

Half B at 5,000:

| arm | games with every copy at the rel2 floor | copies above it |
|---|---|---|
| UCF | 79 of 96 | 77 of 480 |
| GTPOOL | 70 of 96 | 120 of 480 |
| RANDOM | 69 of 96 | 109 of 480 |

### RANDOM / GTPOOL at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 69 | 69 | 1.41 (0.791-2.54) | 1.57 (0.824-3.02) | 3.22x | 1.03-1.93 | 1.38 (0.792-2.43) | 1 / 0 | 4 / 10 | 0 | 43 | 3-5; 3-5 |
| the 67, without the two growth games | 67 | 1.48 (0.834-2.67) | 1.66 (0.882-3.19) | 3.2x | 1.1-2.04 | 1.45 (0.847-2.51) | 1 / 0 | 3 / 9 | 0 | 43 | 3-5; 3-5 |
| the two growth games | 2 | 0.298 (0.000334-86.1) | 0.252 (0.000275-86.1) | 2.58e+05x | 0.00955-7.52 | - | 0 / 0 | 1 / 1 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 4.14 (0.592-36) | 4.72 (0.638-43.9) | 60.7x | 1.42-12.4 | 5.09 (0.985-40.3) | 1 / 0 | 1 / 3 | 0 | 4 | 5; 5 |
| the rest (55) | 55 | 1.18 (0.679-2.01) | 1.32 (0.699-2.49) | 2.96x | 0.878-1.58 | 1.26 (0.75-2.1) | 0 / 0 | 2 / 6 | 0 | 39 | 3-5; 3-5 |
| the 15 | 15 | 2.08 (0.304-15.9) | 2.23 (0.303-18.3) | 52.1x | 0.753-6.2 | 2.05 (0.297-15.7) | 1 / 0 | 3 / 4 | 0 | 4 | 5; 5 |

- all 69: furthest behind on `duel:seed=56` +2.77, `duel:seed=64` +2.21, `goofspiel:4:order=random:info=winners:payoff=points` +2.18, `signal:seed=5` +2.07; furthest ahead on `duel:seed=27` -3.94, `signal:seed=63` -1.74, `signal:seed=34` -1.57, `leduc+reveal:0.1` -1.11. Dropped as the 3 largest gaps: `duel:seed=27`, `duel:seed=56`, `duel:seed=64`. Wins in every copy: `duel:seed=27`. Losses in every copy: none.
- the 67, without the two growth games: furthest behind on `duel:seed=56` +2.77, `duel:seed=64` +2.21, `goofspiel:4:order=random:info=winners:payoff=points` +2.18, `signal:seed=5` +2.07; furthest ahead on `duel:seed=27` -3.94, `signal:seed=63` -1.74, `signal:seed=34` -1.57, `leduc+reveal:0.1` -1.11. Dropped as the 3 largest gaps: `duel:seed=27`, `duel:seed=56`, `duel:seed=64`. Wins in every copy: `duel:seed=27`. Losses in every copy: none.
- the two growth games: furthest behind on none; furthest ahead on `signal:seed=9` -0.76, `leduc+noise:0.1:953+skew:2:122` -0.30. Wins in every copy: none. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=56` +2.77, `duel:seed=64` +2.21, `goofspiel:4:order=random:info=winners:payoff=points` +2.18, `duel:seed=24` +1.52; furthest ahead on `duel:seed=27` -3.94. Dropped as the 3 largest gaps: `duel:seed=27`, `duel:seed=56`, `duel:seed=64`. Wins in every copy: `duel:seed=27`. Losses in every copy: none.
- the rest (55): furthest behind on `signal:seed=5` +2.07, `signal:seed=6` +1.56, `leduc+skew:2:883+drop:0.25:838` +1.45, `duel:seed=53` +1.30; furthest ahead on `signal:seed=63` -1.74, `signal:seed=34` -1.57, `leduc+reveal:0.1` -1.11, `signal:seed=19` -0.08. Dropped as the 3 largest gaps: `signal:seed=5`, `signal:seed=63`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: none.
- the 15: furthest behind on `duel:seed=56` +2.77, `duel:seed=64` +2.21, `goofspiel:4:order=random:info=winners:payoff=points` +2.18, `duel:seed=24` +1.52; furthest ahead on `duel:seed=27` -3.94, `signal:seed=34` -1.57, `signal:seed=9` -0.76, `leduc+noise:0.1:953+skew:2:122` -0.30. Dropped as the 3 largest gaps: `duel:seed=27`, `duel:seed=56`, `duel:seed=64`. Wins in every copy: `duel:seed=27`. Losses in every copy: none.

### RANDOM / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 69 | 69 | 2.64 (1.53-4.56) | 3.26 (1.75-6.04) | 2.97x | 1.97-3.58 | 1.46 (0.85-2.53) | 1 / 4 | 4 / 10 | 3 | 44 | 3-5; 1-5 |
| the 67, without the two growth games | 67 | 3.28 (1.95-5.68) | 4.11 (2.26-7.64) | 2.91x | 2.49-4.4 | 1.8 (1.07-3.11) | 0 / 4 | 2 / 10 | 3 | 44 | 3-5; 1-5 |
| the two growth games | 2 | 0.00169 (2.34e-06-0.266) | 0.00143 (1.94e-06-0.266) | 1.13e+05x | 4.91e-05-0.0426 | - | 1 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 52.2 (5.93-542) | 78.5 (6.59-1.02e+03) | 91.5x | 16.6-184 | 2.17 (0.214-39.8) | 0 / 3 | 1 / 3 | 2 | 3 | 5; 3-5 |
| the rest (55) | 55 | 1.8 (1.19-2.74) | 2.16 (1.33-3.57) | 2.3x | 1.44-2.26 | 1.55 (1.19-2.07) | 0 / 1 | 1 / 7 | 1 | 41 | 3-5; 1-5 |
| the 15 | 15 | 16.8 (2.14-142) | 24.4 (2.46-244) | 66.3x | 5.65-51.5 | 1.16 (0.107-14.1) | 1 / 3 | 3 / 4 | 2 | 3 | 5; 3-5 |

- all 69: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +7.19, `duel:seed=24` +5.94, `signal:seed=30` +5.16, `signal:seed=554+mistake:30:1:257` +4.45; furthest ahead on `duel:seed=53` -4.34, `duel:seed=27` -2.91, `leduc+noise:0.1:953+skew:2:122` -2.81, `signal:seed=9` -2.73. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=30`. Wins in every copy: `signal:seed=9`. Losses in every copy: `duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=30`, `signal:seed=554+mistake:30:1:257`.
- the 67, without the two growth games: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +7.19, `duel:seed=24` +5.94, `signal:seed=30` +5.16, `signal:seed=554+mistake:30:1:257` +4.45; furthest ahead on `duel:seed=53` -4.34, `duel:seed=27` -2.91, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=30`. Wins in every copy: none. Losses in every copy: `duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=30`, `signal:seed=554+mistake:30:1:257`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.81, `signal:seed=9` -2.73. Wins in every copy: `signal:seed=9`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +7.19, `duel:seed=24` +5.94, `signal:seed=554+mistake:30:1:257` +4.45, `duel:seed=56` +2.77; furthest ahead on `duel:seed=27` -2.91, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=554+mistake:30:1:257`. Wins in every copy: none. Losses in every copy: `duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.
- the rest (55): furthest behind on `signal:seed=30` +5.16, `signal:seed=34` +3.30, `signal:seed=6` +2.10, `signal:seed=5` +2.07; furthest ahead on `duel:seed=53` -4.34. Dropped as the 3 largest gaps: `signal:seed=30`, `duel:seed=53`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=30`.
- the 15: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +7.19, `duel:seed=24` +5.94, `signal:seed=554+mistake:30:1:257` +4.45, `signal:seed=34` +3.30; furthest ahead on `duel:seed=27` -2.91, `leduc+noise:0.1:953+skew:2:122` -2.81, `signal:seed=9` -2.73, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=554+mistake:30:1:257`. Wins in every copy: `signal:seed=9`. Losses in every copy: `duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.

Named games, RANDOM against GTPOOL:

- `signal:seed=9`: RANDOM worst -7.56, best -12.34; GTPOOL worst -7.42, best -8.37: RANDOM neither (by -0.80 worst-against-best, -0.03 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: RANDOM worst -5.90, best -13.28; GTPOOL worst -7.17, best -10.15: RANDOM neither (by -4.26 worst-against-best, +0.27 by medians; rel2)
- `signal:seed=34`: RANDOM worst -7.27, best -13.22; GTPOOL worst -7.59, best -9.32: RANDOM neither (by -2.06 worst-against-best, +0.49 by medians; rel2)

### RANDOM / GTPOOL at 5,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 96 (no growth game among them) | 96 | 0.795 (0.528-1.23) | 0.758 (0.481-1.25) | 2.33x | 0.63-1.01 | 1.07 (0.762-1.49) | 1 / 0 | 14 / 10 | 0 | 69 | 5; 5 |
| the 8 of the 12 in half B | 8 | 0.882 (0.0854-15.5) | 0.658 (0.0498-20) | 181x | 0.23-3.87 | 1.16 (0.333-5.15) | 0 / 0 | 3 / 5 | 0 | 0 | 5; 5 |
| the rest (88) | 88 | 0.787 (0.536-1.18) | 0.768 (0.502-1.21) | 2.21x | 0.641-0.972 | 1.05 (0.756-1.46) | 1 / 0 | 11 / 5 | 0 | 69 | 5; 5 |

- all 96 (no growth game among them): furthest behind on `leduc:suits=3` +2.13, `signal:seed=890+skew:1:891` +2.08, `duel:seed=64` +1.61, `signal:seed=22` +1.11; furthest ahead on `liars-dice:4+mistake:100:0.5:258` -4.57, `duel:seed=38` -4.22, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -3.33, `signal:seed=44` -2.26. Dropped as the 3 largest gaps: `liars-dice:4+mistake:100:0.5:258`, `duel:seed=38`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`. Wins in every copy: `signal:seed=44`. Losses in every copy: none.
- the 8 of the 12 in half B: furthest behind on `duel:seed=64` +1.61, `duel:seed=35` +0.96, `duel:seed=9` +0.53, `duel:seed=27` +0.17; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -3.33, `duel:seed=24` -0.38, `goofspiel:4:order=random:info=winners:payoff=points` -0.07. Dropped as the 3 largest gaps: `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `duel:seed=64`, `duel:seed=35`. Wins in every copy: none. Losses in every copy: none.
- the rest (88): furthest behind on `leduc:suits=3` +2.13, `signal:seed=890+skew:1:891` +2.08, `signal:seed=22` +1.11, `signal:seed=19` +0.94; furthest ahead on `liars-dice:4+mistake:100:0.5:258` -4.57, `duel:seed=38` -4.22, `signal:seed=44` -2.26, `goofspiel:5:order=fixed:info=winners:payoff=points` -1.49. Dropped as the 3 largest gaps: `liars-dice:4+mistake:100:0.5:258`, `duel:seed=38`, `signal:seed=44`. Wins in every copy: `signal:seed=44`. Losses in every copy: none.

### RANDOM / UCF at 5,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 96 (no growth game among them) | 96 | 3.8 (2.71-5.41) | 3.83 (2.6-5.79) | 2x | 3.14-4.57 | 2.16 (1.53-3.11) | 0 / 11 | 7 / 14 | 8 | 69 | 5; 5 |
| the 8 of the 12 in half B | 8 | 396 (52.4-4.04e+03) | 457 (35.3-8.01e+03) | 77.2x | 143-1.17e+03 | 3.5 (0.138-134) | 0 / 4 | 1 / 6 | 2 | 0 | 5; 5 |
| the rest (88) | 88 | 2.49 (1.8-3.48) | 2.48 (1.73-3.65) | 1.94x | 2.09-2.98 | 1.48 (1.07-2.06) | 0 / 7 | 6 / 8 | 6 | 69 | 5; 5 |

- all 96 (no growth game among them): furthest behind on `duel:seed=35` +9.11, `leduc+reveal:0.1+dup:2:0.5:930` +8.02, `duel:seed=9` +7.34, `leduc:suits=3` +6.86; furthest ahead on `duel:seed=53` -1.56, `signal:seed=19` -1.50, `signal:seed=5` -1.29, `signal:seed=30` -0.45. Dropped as the 3 largest gaps: `duel:seed=35`, `leduc+reveal:0.1+dup:2:0.5:930`, `duel:seed=9`. Wins in every copy: none. Losses in every copy: `duel:seed=27`, `duel:seed=35`, `duel:seed=64`, `duel:seed=65`, `duel:seed=9`, `duel:seed=932+reveal:0.7`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:suits=3`, `signal:seed=34`, `signal:seed=44`, `signal:seed=890+skew:1:891`.
- the 8 of the 12 in half B: furthest behind on `duel:seed=35` +9.11, `duel:seed=9` +7.34, `duel:seed=64` +1.61, `duel:seed=56` +0.94; furthest ahead on `goofspiel:4:order=random:info=winners:payoff=points` -0.14. Dropped as the 3 largest gaps: `duel:seed=35`, `duel:seed=9`, `duel:seed=64`. Wins in every copy: none. Losses in every copy: `duel:seed=27`, `duel:seed=35`, `duel:seed=64`, `duel:seed=9`.
- the rest (88): furthest behind on `leduc+reveal:0.1+dup:2:0.5:930` +8.02, `leduc:suits=3` +6.86, `signal:seed=890+skew:1:891` +5.49, `signal:seed=34` +5.47; furthest ahead on `duel:seed=53` -1.56, `signal:seed=19` -1.50, `signal:seed=5` -1.29, `signal:seed=30` -0.45. Dropped as the 3 largest gaps: `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:suits=3`, `signal:seed=890+skew:1:891`. Wins in every copy: none. Losses in every copy: `duel:seed=65`, `duel:seed=932+reveal:0.7`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:suits=3`, `signal:seed=34`, `signal:seed=44`, `signal:seed=890+skew:1:891`.

GROW (topic 14: `/pacegrow:8:10:1.5`, no test; follow-up 1's copies) on the 15. It grows by 1.5, not 4, so the test is not the only difference.

### GTPOOL / GROW at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the two growth games | 2 | 71 (0.0152-5.08e+03) | 147 (0.0152-1.26e+04) | 3.34e+05x | 1.45-1.24e+03 | - | 0 / 0 | 0 / 2 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 0.00191 (0.000419-0.00968) | 0.00144 (0.000308-0.00767) | 23.1x | 0.000845-0.00447 | 0.0401 (0.00563-0.335) | 3 / 0 | 8 / 1 | 0 | 3 | 5; 5 |

- the two growth games: furthest behind on `leduc+noise:0.1:953+skew:2:122` +3.08, `signal:seed=9` +0.62; furthest ahead on none. Wins in every copy: none. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `signal:seed=554+mistake:30:1:257` +1.04; furthest ahead on `duel:seed=68` -6.96, `duel:seed=56` -6.88, `duel:seed=64` -6.22, `duel:seed=35` -4.77. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=56`, `duel:seed=64`. Wins in every copy: `duel:seed=56`, `duel:seed=64`, `duel:seed=68`. Losses in every copy: none.

### RANDOM / GROW at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the two growth games | 2 | 21.1 (0.000798-2.76e+04) | 36.9 (0.000496-6.88e+04) | 3.46e+07x | 0.129-1.77e+03 | - | 0 / 0 | 0 / 2 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 0.0079 (0.00103-0.0813) | 0.00678 (0.000807-0.0764) | 79.3x | 0.00262-0.0251 | 0.101 (0.00845-1.73) | 2 / 1 | 6 / 2 | 0 | 2 | 5; 5 |

- the two growth games: furthest behind on `leduc+noise:0.1:953+skew:2:122` +2.79; furthest ahead on `signal:seed=9` -0.13. Wins in every copy: none. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `signal:seed=554+mistake:30:1:257` +1.55, `duel:seed=55` +0.81, `goofspiel:4:order=random:info=winners:payoff=points` +0.34; furthest ahead on `duel:seed=68` -6.96, `duel:seed=35` -4.77, `duel:seed=27` -4.52, `duel:seed=56` -4.11. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=35`, `duel:seed=27`. Wins in every copy: `duel:seed=27`, `duel:seed=68`. Losses in every copy: `signal:seed=554+mistake:30:1:257`.

OWN (P per infoset) on the three named games:

- `signal:seed=9`: OWN worst -6.33, best -11.11; GTPOOL worst -7.42, best -8.37: OWN neither (by -2.03 worst-against-best, -0.12 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: OWN worst -7.00, best -13.28; GTPOOL worst -7.17, best -10.15: OWN neither (by -3.15 worst-against-best, +0.38 by medians; rel2)
- `signal:seed=34`: OWN worst -7.92, best -9.50; GTPOOL worst -7.59, best -9.32: OWN neither (by -1.41 worst-against-best, +0.14 by medians; rel2)
- `signal:seed=9`: OWN worst -6.33, best -11.11; RANDOM worst -7.56, best -12.34: OWN neither (by -6.00 worst-against-best, -0.10 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: OWN worst -7.00, best -13.28; RANDOM worst -5.90, best -13.28: OWN neither (by -6.27 worst-against-best, +0.12 by medians; rel2)
- `signal:seed=34`: OWN worst -7.92, best -9.50; RANDOM worst -7.27, best -13.22: OWN neither (by -5.31 worst-against-best, -0.35 by medians; rel2)

### OWN / GTPOOL at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the two growth games | 2 | 0.0988 (0.000129-36.2) | 0.0828 (0.000102-36.2) | 2.8e+05x | 0.00365-2.64 | - | 0 / 0 | 1 / 1 | 0 | 0 | 5; 5 |
| the three named games | 3 | 0.203 (0.0024-13) | 0.181 (0.0017-13) | 5.43e+03x | 0.0206-1.92 | - | 0 / 0 | 2 / 1 | 0 | 0 | 5; 5 |

- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.47, `signal:seed=9` -0.54. Wins in every copy: none. Losses in every copy: none.
- the three named games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.47, `signal:seed=9` -0.54, `signal:seed=34` -0.07. Wins in every copy: none. Losses in every copy: none.

## Growth counts

Per copy (mean over copies): growths started, kept, undone and ended by a restart first; the keep rate is kept over kept + undone. Held: the mean over infosets and iterations of log10 of the product of growths standing (the pace's later shrinks not counted).

### The 69 at 50,000 (sums over games of the per-copy means)

| set | arm | games | started | kept | undone | keep rate (pooled) | games where the two arms' kept counts are more than 1.5x apart (coin more / test more) | median over games of kept, coin over test |
|---|---|---|---|---|---|---|---|---|
| all 69 | GTPOOL | 69 | 88,486 | 58,613 | 18,148 | 0.764 | - | - |
| all 69 | RANDOM | 69 | 99,337 | 67,057 | 20,896 | 0.762 | 2 / 0 of 69 | 1.09 |
| the 67, without the two growth games | GTPOOL | 67 | 82,783 | 54,432 | 16,773 | 0.764 | - | - |
| the 67, without the two growth games | RANDOM | 67 | 93,586 | 62,831 | 19,502 | 0.763 | 2 / 0 of 67 | 1.1 |
| the two growth games | GTPOOL | 2 | 5,703 | 4,181 | 1,375 | 0.752 | - | - |
| the two growth games | RANDOM | 2 | 5,751 | 4,226 | 1,394 | 0.752 | 0 / 0 of 2 | 0.949 |
| the 12 PMU froze | GTPOOL | 12 | 30,812 | 20,217 | 9,578 | 0.679 | - | - |
| the 12 PMU froze | RANDOM | 12 | 36,223 | 23,896 | 11,385 | 0.677 | 0 / 0 of 12 | 1.14 |
| the rest (55) | GTPOOL | 55 | 51,971 | 34,215 | 7,195 | 0.826 | - | - |
| the rest (55) | RANDOM | 55 | 57,362 | 38,935 | 8,116 | 0.828 | 2 / 0 of 55 | 1.06 |

### Half B at 5,000

| set | arm | games | started | kept | undone | keep rate (pooled) | games where the two arms' kept counts are more than 1.5x apart (coin more / test more) | median over games of kept, coin over test |
|---|---|---|---|---|---|---|---|---|
| all 96 (no growth game among them) | GTPOOL | 96 | 30,501 | 17,417 | 4,144 | 0.808 | - | - |
| all 96 (no growth game among them) | RANDOM | 96 | 30,980 | 18,018 | 4,315 | 0.807 | 1 / 1 of 86 | 1 |
| the 8 of the 12 in half B | GTPOOL | 8 | 5,712 | 4,155 | 1,184 | 0.778 | - | - |
| the 8 of the 12 in half B | RANDOM | 8 | 6,369 | 4,653 | 1,310 | 0.780 | 0 / 0 of 8 | 0.989 |
| the rest (88) | GTPOOL | 88 | 24,789 | 13,262 | 2,960 | 0.818 | - | - |
| the rest (88) | RANDOM | 88 | 24,611 | 13,365 | 3,005 | 0.816 | 1 / 1 of 78 | 1 |

- the 69, more than 1.5x apart in kept growths: `signal:seed=14` (408.0 kept by the test, 685.8 by the coin); `signal:seed=890+skew:1:891` (2812.4 kept by the test, 4570.8 by the coin).
- half B, more than 1.5x apart in kept growths: `matrix:seed=28` (1.0 kept by the test, 2.0 by the coin); `signal:seed=838+skew:0.5:159` (1.4 kept by the test, 0.6 by the coin).

### Does the test's verdict depend on the infoset?

| set | games | median over games: GTPOOL | RANDOM | games where GTPOOL's is higher |
|---|---|---|---|---|
| the 69 at 50,000 | 45 | 1.44 | 1.07 | 38 of 45 |
| `signal:seed=9` | 1 | 2.49 | 1.09 | |
| `leduc+noise:0.1:953+skew:2:122` | 1 | 2.29 | 1.11 | |
| `signal:seed=34` | 1 | 1.58 | 1.27 | |
| half B at 5,000 | 21 | 1.33 | 1.06 | 18 of 21 |

Keep rate under half prediction against GTPOOL's, on the 15: NEWCF+G's is higher on 15 (medians 0.835 and 0.701), NEW+G's on 15 (median 0.826).

P per game: 69: median 0.832, range 0.452-1.000, fallback 0.7 on 0 of 69; half B: median 0.837, range 0.450-1.000, fallback 0.7 on 21 of 96 (`results/n10-p.csv`).

### The three named games

| game | arm | copies | started | kept (lowest-highest copy) | undone | ended by a restart | keep rate | P given | infosets that grew | held |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | GTPOOL | 5 | 4,720 | 3,530 (3,306-3,860) | 1,078 | 112 | 0.766 | - | 253 | 0.2036 |
| `signal:seed=9` | RANDOM | 5 | 4,909 | 3,667 (3,485-4,099) | 1,137 | 105 | 0.763 | 0.7661 | 258 | 0.2309 |
| `signal:seed=9` | OWN | 5 | 4,202 | 3,119 (2,598-3,396) | 975 | 108 | 0.762 | per infoset | 250 | 0.2654 |
| `signal:seed=9` | NEWCF+G | 5 | 5,239 | 4,280 (3,424-4,838) | 802 | 157 | 0.842 | - | 250 | 0.2411 |
| `signal:seed=9` | NEW+G | 5 | 5,078 | 4,058 (3,295-4,655) | 857 | 163 | 0.826 | - | 250 | 0.263 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 5 | 983 | 651 (551-724) | 297 | 35 | 0.686 | - | 69 | 0.1305 |
| `leduc+noise:0.1:953+skew:2:122` | RANDOM | 5 | 842 | 559 (405-699) | 257 | 26 | 0.685 | 0.6864 | 70 | 0.1711 |
| `leduc+noise:0.1:953+skew:2:122` | OWN | 5 | 910 | 612 (491-707) | 274 | 25 | 0.691 | per infoset | 68 | 0.1457 |
| `leduc+noise:0.1:953+skew:2:122` | NEWCF+G | 5 | 1,070 | 793 (590-905) | 246 | 31 | 0.763 | - | 66 | 0.1686 |
| `leduc+noise:0.1:953+skew:2:122` | NEW+G | 5 | 1,023 | 750 (540-908) | 241 | 32 | 0.757 | - | 66 | 0.1829 |
| `signal:seed=34` | GTPOOL | 5 | 1,682 | 1,170 (1,014-1,278) | 478 | 34 | 0.710 | - | 81 | 0.1891 |
| `signal:seed=34` | RANDOM | 5 | 1,743 | 1,216 (1,157-1,259) | 493 | 34 | 0.711 | 0.7098 | 81 | 0.1946 |
| `signal:seed=34` | OWN | 5 | 1,699 | 1,205 (1,091-1,300) | 472 | 22 | 0.719 | per infoset | 81 | 0.2125 |
| `signal:seed=34` | NEWCF+G | 5 | 2,225 | 1,835 (1,482-2,365) | 363 | 27 | 0.835 | - | 75 | 0.2732 |
| `signal:seed=34` | NEW+G | 5 | 2,076 | 1,731 (1,525-2,263) | 317 | 28 | 0.845 | - | 75 | 0.3224 |

### The 12 PMU froze

| game | arm | copies | started | kept (lowest-highest copy) | undone | ended by a restart | keep rate | P given | infosets that grew | held |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=10` | GTPOOL | 5 | 1,131 | 808 (675-913) | 242 | 81 | 0.769 | - | 70 | 0.4592 |
| `duel:seed=10` | RANDOM | 5 | 1,633 | 1,194 (1,112-1,285) | 365 | 74 | 0.766 | 0.7694 | 70 | 0.4655 |
| `duel:seed=10` | NEWCF+G | 5 | 1,437 | 1,155 (1,070-1,286) | 185 | 97 | 0.862 | - | 70 | 0.8003 |
| `duel:seed=10` | NEW+G | 5 | 1,376 | 1,107 (951-1,286) | 179 | 90 | 0.861 | - | 70 | 0.8233 |
| `duel:seed=24` | GTPOOL | 5 | 72 | 53 (32-74) | 19 | 0 | 0.731 | - | 4 | 0.8746 |
| `duel:seed=24` | RANDOM | 5 | 62 | 46 (38-56) | 16 | 0 | 0.740 | 0.7306 | 4 | 1.481 |
| `duel:seed=24` | NEWCF+G | 5 | 60 | 47 (39-58) | 12 | 0 | 0.795 | - | 4 | 1.182 |
| `duel:seed=24` | NEW+G | 5 | 35 | 27 (16-35) | 8 | 0 | 0.764 | - | 4 | 1.931 |
| `duel:seed=27` | GTPOOL | 5 | 10,771 | 7,671 (7,340-8,115) | 2,815 | 285 | 0.732 | - | 548 | 0.6239 |
| `duel:seed=27` | RANDOM | 5 | 12,257 | 8,757 (8,191-9,449) | 3,221 | 279 | 0.731 | 0.7315 | 544 | 0.2941 |
| `duel:seed=27` | NEWCF+G | 5 | 13,095 | 10,310 (8,665-12,520) | 2,459 | 323 | 0.807 | - | 538 | 0.6484 |
| `duel:seed=27` | NEW+G | 5 | 13,251 | 10,356 (8,733-11,163) | 2,572 | 323 | 0.801 | - | 543 | 0.6441 |
| `duel:seed=35` | GTPOOL | 5 | 95 | 58 (47-74) | 32 | 5 | 0.647 | - | 6 | 0.262 |
| `duel:seed=35` | RANDOM | 5 | 104 | 62 (45-82) | 36 | 6 | 0.631 | 0.6467 | 6 | 0.3696 |
| `duel:seed=35` | NEWCF+G | 5 | 132 | 122 (48-177) | 8 | 2 | 0.940 | - | 6 | 0.2238 |
| `duel:seed=35` | NEW+G | 5 | 132 | 122 (48-177) | 8 | 2 | 0.940 | - | 6 | 0.2238 |
| `duel:seed=55` | GTPOOL | 5 | 1,731 | 1,176 (1,095-1,358) | 511 | 44 | 0.697 | - | 146 | 0.1738 |
| `duel:seed=55` | RANDOM | 5 | 2,202 | 1,500 (1,398-1,679) | 641 | 62 | 0.701 | 0.6972 | 146 | 0.2312 |
| `duel:seed=55` | NEWCF+G | 5 | 2,538 | 2,141 (1,767-2,379) | 319 | 78 | 0.870 | - | 142 | 0.2433 |
| `duel:seed=55` | NEW+G | 5 | 2,538 | 2,141 (1,767-2,379) | 319 | 78 | 0.870 | - | 142 | 0.2433 |
| `duel:seed=56` | GTPOOL | 5 | 130 | 90 (66-116) | 38 | 2 | 0.701 | - | 6 | 0.3135 |
| `duel:seed=56` | RANDOM | 5 | 141 | 99 (82-122) | 39 | 2 | 0.718 | 0.7011 | 6 | 0.8569 |
| `duel:seed=56` | NEWCF+G | 5 | 291 | 259 (214-299) | 28 | 5 | 0.904 | - | 6 | 0.9615 |
| `duel:seed=56` | NEW+G | 5 | 291 | 259 (214-299) | 28 | 5 | 0.904 | - | 6 | 0.9615 |
| `duel:seed=64` | GTPOOL | 5 | 80 | 46 (22-62) | 31 | 2 | 0.598 | - | 6 | 0.551 |
| `duel:seed=64` | RANDOM | 5 | 88 | 52 (33-66) | 33 | 3 | 0.613 | 0.5979 | 6 | 0.8907 |
| `duel:seed=64` | NEWCF+G | 5 | 137 | 115 (82-142) | 17 | 6 | 0.871 | - | 6 | 0.73 |
| `duel:seed=64` | NEW+G | 5 | 137 | 115 (82-142) | 17 | 6 | 0.871 | - | 6 | 0.73 |
| `duel:seed=68` | GTPOOL | 5 | 13,415 | 8,087 (7,472-8,720) | 4,959 | 368 | 0.620 | - | 942 | 0.3041 |
| `duel:seed=68` | RANDOM | 5 | 16,344 | 9,954 (9,350-10,384) | 6,095 | 294 | 0.620 | 0.6199 | 942 | 0.4775 |
| `duel:seed=68` | NEWCF+G | 5 | 23,259 | 17,833 (16,610-19,681) | 5,052 | 373 | 0.779 | - | 942 | 1.11 |
| `duel:seed=68` | NEW+G | 5 | 23,486 | 17,774 (16,031-18,626) | 5,234 | 478 | 0.773 | - | 942 | 0.9367 |
| `duel:seed=9` | GTPOOL | 5 | 84 | 50 (39-78) | 31 | 3 | 0.616 | - | 6 | 0.602 |
| `duel:seed=9` | RANDOM | 5 | 104 | 61 (33-90) | 40 | 3 | 0.606 | 0.6163 | 6 | 0.7098 |
| `duel:seed=9` | NEWCF+G | 5 | 131 | 97 (71-119) | 30 | 3 | 0.766 | - | 6 | 0.4699 |
| `duel:seed=9` | NEW+G | 5 | 131 | 97 (71-119) | 30 | 3 | 0.766 | - | 6 | 0.4699 |
| `goofspiel:4:order=random:info=winners:payoff=points` | GTPOOL | 5 | 1,696 | 1,110 (757-1,460) | 448 | 138 | 0.713 | - | 143 | 0.006465 |
| `goofspiel:4:order=random:info=winners:payoff=points` | RANDOM | 5 | 1,398 | 899 (830-985) | 365 | 134 | 0.711 | 0.7127 | 147 | 0.009074 |
| `goofspiel:4:order=random:info=winners:payoff=points` | NEWCF+G | 5 | 1,959 | 1,380 (1,018-1,633) | 444 | 135 | 0.757 | - | 133 | 0.006332 |
| `goofspiel:4:order=random:info=winners:payoff=points` | NEW+G | 5 | 2,143 | 1,550 (1,183-1,830) | 454 | 139 | 0.774 | - | 134 | 0.00585 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | GTPOOL | 5 | 463 | 304 (258-349) | 91 | 68 | 0.769 | - | 83 | 0.06018 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | RANDOM | 5 | 592 | 403 (236-552) | 125 | 64 | 0.764 | 0.7686 | 91 | 0.0899 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | NEWCF+G | 5 | 400 | 302 (180-419) | 53 | 44 | 0.850 | - | 75 | 0.05212 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | NEW+G | 5 | 381 | 278 (207-421) | 49 | 54 | 0.851 | - | 76 | 0.04698 |
| `signal:seed=554+mistake:30:1:257` | GTPOOL | 5 | 1,145 | 764 (628-1,005) | 360 | 20 | 0.680 | - | 161 | 0.08383 |
| `signal:seed=554+mistake:30:1:257` | RANDOM | 5 | 1,299 | 869 (670-1,000) | 410 | 20 | 0.680 | 0.68 | 161 | 0.1289 |
| `signal:seed=554+mistake:30:1:257` | NEWCF+G | 5 | 796 | 636 (520-937) | 146 | 14 | 0.814 | - | 151 | 0.05656 |
| `signal:seed=554+mistake:30:1:257` | NEW+G | 5 | 788 | 627 (520-937) | 145 | 15 | 0.812 | - | 152 | 0.05494 |

### How the undos spread over infosets (mean over copies)

| game | arm | share of undos on the tenth of growing infosets with the most | share of growing infosets never undone | most undos at one infoset | longest block at the end, over the first |
|---|---|---|---|---|---|
| `signal:seed=9` | GTPOOL | 0.19 | 0.15 | 8.0 | 256 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 0.20 | 0.21 | 8.0 | 256 |
| `signal:seed=34` | GTPOOL | 0.15 | 0.13 | 8.0 | 256 |
| `signal:seed=9` | RANDOM | 0.19 | 0.21 | 8.0 | 256 |
| `leduc+noise:0.1:953+skew:2:122` | RANDOM | 0.23 | 0.24 | 7.8 | 230 |
| `signal:seed=34` | RANDOM | 0.14 | 0.12 | 8.0 | 256 |
| `signal:seed=9` | OWN | 0.21 | 0.18 | 8.0 | 256 |
| `leduc+noise:0.1:953+skew:2:122` | OWN | 0.22 | 0.24 | 8.0 | 256 |
| `signal:seed=34` | OWN | 0.15 | 0.14 | 8.0 | 256 |

## Q4: growth on the half-prediction rules

### NEWCF+G / NEWCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 30.6 (4.68-198) | 42.9 (6-310) | 42.4x | 10.7-82.3 | 3.33 (0.388-30.5) | 1 / 2 | 3 / 5 | 2 | 3 | 5; 5 |
| the two growth games | 2 | 0.112 (0.0238-0.381) | 0.112 (0.0238-0.381) | 16x | 0.0532-0.223 | - | 1 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 38.6 (3.75-398) | 52.8 (4.48-619) | 106x | 11.1-128 | 3.05 (0.235-42.1) | 0 / 1 | 1 / 4 | 1 | 3 | 5; 5 |
| the 13 without the growth games | 13 | 72.5 (8.38-634) | 107 (10.9-1.05e+03) | 75.7x | 22.4-229 | 6.56 (0.503-88.8) | 0 / 2 | 1 / 5 | 2 | 3 | 5; 5 |

- the 15: furthest behind on `duel:seed=68` +6.37, `signal:seed=34` +5.15, `duel:seed=27` +4.49, `goofspiel:4:order=random:info=winners:payoff=points` +3.82; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.03, `duel:seed=24` -1.03, `signal:seed=9` -0.87, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `signal:seed=34`, `duel:seed=27`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `duel:seed=68`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.03, `signal:seed=9` -0.87. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=68` +6.37, `duel:seed=27` +4.49, `goofspiel:4:order=random:info=winners:payoff=points` +3.82, `duel:seed=10` +2.57; furthest ahead on `duel:seed=24` -1.03, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=27`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=68`.
- the 13 without the growth games: furthest behind on `duel:seed=68` +6.37, `signal:seed=34` +5.15, `duel:seed=27` +4.49, `goofspiel:4:order=random:info=winners:payoff=points` +3.82; furthest ahead on `duel:seed=24` -1.03, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `signal:seed=34`, `duel:seed=27`. Wins in every copy: none. Losses in every copy: `signal:seed=34`, `duel:seed=68`.

### NEW+G / NEW at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 33.6 (6.27-178) | 48.6 (8.14-287) | 28.4x | 13.4-81.6 | 2.92 (0.374-23.6) | 1 / 3 | 3 / 5 | 3 | 3 | 5; 5 |
| the two growth games | 2 | 0.0581 (0.0125-0.418) | 0.0581 (0.0125-0.418) | 33.5x | 0.0238-0.15 | - | 1 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 47.5 (5.95-361) | 67.4 (7.33-584) | 60.7x | 15.8-139 | 3.7 (0.452-42.6) | 0 / 2 | 1 / 4 | 2 | 3 | 5; 5 |
| the 13 without the growth games | 13 | 89.4 (13.2-601) | 137 (17.9-1.04e+03) | 45.4x | 31.9-246 | 6.39 (0.564-72.6) | 0 / 3 | 1 / 5 | 3 | 3 | 5; 5 |

- the 15: furthest behind on `duel:seed=68` +6.36, `duel:seed=27` +5.70, `signal:seed=34` +5.25, `goofspiel:4:order=random:info=winners:payoff=points` +2.94; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.46, `signal:seed=9` -1.01, `duel:seed=24` -0.28, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=27`, `signal:seed=34`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `duel:seed=27`, `duel:seed=68`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.46, `signal:seed=9` -1.01. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=68` +6.36, `duel:seed=27` +5.70, `goofspiel:4:order=random:info=winners:payoff=points` +2.94, `duel:seed=10` +2.52; furthest ahead on `duel:seed=24` -0.28, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=27`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=27`, `duel:seed=68`.
- the 13 without the growth games: furthest behind on `duel:seed=68` +6.36, `duel:seed=27` +5.70, `signal:seed=34` +5.25, `goofspiel:4:order=random:info=winners:payoff=points` +2.94; furthest ahead on `duel:seed=24` -0.28, `duel:seed=56` -0.06. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=27`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=34`, `duel:seed=27`, `duel:seed=68`.

### NEWCF+G / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 87.3 (15.4-491) | 142 (19.7-970) | 32x | 34-220 | 9.19 (1.13-76.9) | 1 / 3 | 2 / 6 | 3 | 2 | 5; 3-5 |
| the two growth games | 2 | 0.0992 (0.0146-0.418) | 0.0992 (0.0146-0.418) | 28.6x | 0.0395-0.233 | - | 1 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 146 (17.4-1.26e+03) | 241 (21.1-2.61e+03) | 72x | 46.9-438 | 8.67 (0.721-112) | 0 / 2 | 0 / 5 | 2 | 2 | 5; 3-5 |
| the 13 without the growth games | 13 | 248 (34-1.85e+03) | 435 (44.9-4.04e+03) | 54.3x | 85.5-724 | 22.7 (1.84-287) | 0 / 3 | 0 / 6 | 3 | 2 | 5; 3-5 |

- the 15: furthest behind on `duel:seed=68` +6.37, `goofspiel:4:order=random:info=winners:payoff=points` +6.03, `signal:seed=34` +5.15, `duel:seed=24` +5.12; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=9` -1.01, `leduc+noise:0.1:953+skew:2:122` -1.00. Dropped as the 3 largest gaps: `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`.
- the two growth games: furthest behind on none; furthest ahead on `signal:seed=9` -1.01, `leduc+noise:0.1:953+skew:2:122` -1.00. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=68` +6.37, `goofspiel:4:order=random:info=winners:payoff=points` +6.03, `duel:seed=24` +5.12, `signal:seed=554+mistake:30:1:257` +3.18; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`. Wins in every copy: none. Losses in every copy: `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`.
- the 13 without the growth games: furthest behind on `duel:seed=68` +6.37, `goofspiel:4:order=random:info=winners:payoff=points` +6.03, `signal:seed=34` +5.15, `duel:seed=24` +5.12; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=34`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`.

### NEW+G / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 121 (23-651) | 198 (29.4-1.27e+03) | 28.3x | 49.7-282 | 8.66 (1.19-67) | 1 / 3 | 2 / 6 | 3 | 2 | 5; 3-5 |
| the two growth games | 2 | 0.104 (0.0149-0.763) | 0.104 (0.0149-0.763) | 51.3x | 0.0384-0.276 | - | 1 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 215 (26.9-1.7e+03) | 356 (33-3.56e+03) | 63.2x | 74.6-615 | 10.1 (1.03-115) | 0 / 2 | 0 / 5 | 2 | 2 | 5; 3-5 |
| the 13 without the growth games | 13 | 360 (52.8-2.45e+03) | 634 (71-5.38e+03) | 46.3x | 131-963 | 21 (1.89-227) | 0 / 3 | 0 / 6 | 3 | 2 | 5; 3-5 |

- the 15: furthest behind on `duel:seed=24` +8.40, `duel:seed=68` +6.36, `signal:seed=34` +5.25, `goofspiel:4:order=random:info=winners:payoff=points` +4.16; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.45, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=9` -0.52. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=68`, `signal:seed=34`. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `duel:seed=24`, `duel:seed=68`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -1.45, `signal:seed=9` -0.52. Wins in every copy: `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=24` +8.40, `duel:seed=68` +6.36, `goofspiel:4:order=random:info=winners:payoff=points` +4.16, `signal:seed=554+mistake:30:1:257` +3.26; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=24`, `duel:seed=68`.
- the 13 without the growth games: furthest behind on `duel:seed=24` +8.40, `duel:seed=68` +6.36, `signal:seed=34` +5.25, `goofspiel:4:order=random:info=winners:payoff=points` +4.16; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=68`, `signal:seed=34`. Wins in every copy: none. Losses in every copy: `signal:seed=34`, `duel:seed=24`, `duel:seed=68`.

### NEWCF+G / GTPOOL at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 10.8 (2.36-56.2) | 13 (2.72-70.7) | 23.8x | 4.66-25.2 | 2.65 (0.522-15) | 0 / 1 | 2 / 6 | 1 | 3 | 5; 5 |
| the two growth games | 2 | 17.4 (2.05-196) | 17.4 (2.05-196) | 95.4x | 5.18-59.4 | - | 0 / 0 | 0 / 2 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 11.6 (1.8-82.8) | 14.5 (2.15-111) | 46x | 4.19-31.9 | 2.05 (0.309-14.9) | 0 / 1 | 2 / 3 | 1 | 3 | 5; 5 |
| the 13 without the growth games | 13 | 10.1 (1.77-64.1) | 12.4 (2.07-84) | 36.3x | 4.02-26 | 2.03 (0.361-12.6) | 0 / 1 | 2 / 4 | 1 | 3 | 5; 5 |

- the 15: furthest behind on `duel:seed=68` +6.37, `duel:seed=10` +2.57, `leduc+noise:0.1:953+skew:2:122` +1.51, `goofspiel:4:order=random:info=winners:payoff=points` +1.02; furthest ahead on `signal:seed=554+mistake:30:1:257` -0.76. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=10`, `leduc+noise:0.1:953+skew:2:122`. Wins in every copy: none. Losses in every copy: `duel:seed=68`.
- the two growth games: furthest behind on `leduc+noise:0.1:953+skew:2:122` +1.51, `signal:seed=9` +0.97; furthest ahead on none. Wins in every copy: none. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=68` +6.37, `duel:seed=10` +2.57, `goofspiel:4:order=random:info=winners:payoff=points` +1.02, `duel:seed=56` +0.95; furthest ahead on `signal:seed=554+mistake:30:1:257` -0.76. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=10`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=68`.
- the 13 without the growth games: furthest behind on `duel:seed=68` +6.37, `duel:seed=10` +2.57, `goofspiel:4:order=random:info=winners:payoff=points` +1.02, `duel:seed=56` +0.95; furthest ahead on `signal:seed=554+mistake:30:1:257` -0.76. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=10`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=68`.

### NEW+G / GTPOOL at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 15.1 (3.52-71.6) | 18.1 (4.04-91.6) | 20.3x | 6.82-33.9 | 2.51 (0.591-12) | 0 / 3 | 2 / 6 | 1 | 3 | 5; 5 |
| the two growth games | 2 | 18.2 (1.73-199) | 18.2 (1.73-199) | 115x | 5.28-67.5 | - | 0 / 1 | 0 / 2 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 17 (2.95-112) | 21.4 (3.5-150) | 38x | 6.41-44.3 | 1.63 (0.253-11.7) | 0 / 2 | 2 / 3 | 1 | 3 | 5; 5 |
| the 13 without the growth games | 13 | 14.6 (2.83-85.6) | 18.1 (3.33-113) | 30.2x | 6-36.3 | 1.69 (0.313-10.4) | 0 / 2 | 2 / 4 | 1 | 3 | 5; 5 |

- the 15: furthest behind on `duel:seed=68` +6.36, `duel:seed=24` +3.99, `duel:seed=10` +2.52, `signal:seed=9` +1.46; furthest ahead on `goofspiel:4:order=random:info=winners:payoff=points` -0.85, `signal:seed=554+mistake:30:1:257` -0.68. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=24`, `duel:seed=10`. Wins in every copy: none. Losses in every copy: `signal:seed=9`, `duel:seed=24`, `duel:seed=68`.
- the two growth games: furthest behind on `signal:seed=9` +1.46, `leduc+noise:0.1:953+skew:2:122` +1.06; furthest ahead on none. Wins in every copy: none. Losses in every copy: `signal:seed=9`.
- the 12 PMU froze: furthest behind on `duel:seed=68` +6.36, `duel:seed=24` +3.99, `duel:seed=10` +2.52, `duel:seed=27` +1.04; furthest ahead on `goofspiel:4:order=random:info=winners:payoff=points` -0.85, `signal:seed=554+mistake:30:1:257` -0.68. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=24`, `duel:seed=10`. Wins in every copy: none. Losses in every copy: `duel:seed=24`, `duel:seed=68`.
- the 13 without the growth games: furthest behind on `duel:seed=68` +6.36, `duel:seed=24` +3.99, `duel:seed=10` +2.52, `duel:seed=27` +1.04; furthest ahead on `goofspiel:4:order=random:info=winners:payoff=points` -0.85, `signal:seed=554+mistake:30:1:257` -0.68. Dropped as the 3 largest gaps: `duel:seed=68`, `duel:seed=24`, `duel:seed=10`. Wins in every copy: none. Losses in every copy: `duel:seed=24`, `duel:seed=68`.

### NEWCF / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 2.85 (0.52-16.5) | 3.31 (0.464-23.8) | 31.8x | 1.12-7.16 | 1.33 (0.305-5.94) | 0 / 1 | 1 / 3 | 1 | 7 | 5; 3-5 |
| the two growth games | 2 | 0.885 (0.194-2.4) | 0.885 (0.194-2.4) | 12.4x | 0.419-1.66 | - | 0 / 0 | 0 / 1 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 3.78 (0.436-35.6) | 4.58 (0.381-55.3) | 81.6x | 1.21-12 | 1.5 (0.22-11.3) | 0 / 1 | 1 / 2 | 1 | 6 | 5; 3-5 |
| the 13 without the growth games | 13 | 3.42 (0.473-26.4) | 4.06 (0.415-40.1) | 55.7x | 1.17-9.78 | 1.44 (0.256-8.84) | 0 / 1 | 1 / 2 | 1 | 7 | 5; 3-5 |

- the 15: furthest behind on `duel:seed=24` +6.15, `goofspiel:4:order=random:info=winners:payoff=points` +2.21, `signal:seed=554+mistake:30:1:257` +1.74, `duel:seed=56` +1.01; furthest ahead on `duel:seed=27` -3.01, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=9` -0.14. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=27`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=24`.
- the two growth games: furthest behind on `leduc+noise:0.1:953+skew:2:122` +0.03; furthest ahead on `signal:seed=9` -0.14. Wins in every copy: none. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `duel:seed=24` +6.15, `goofspiel:4:order=random:info=winners:payoff=points` +2.21, `signal:seed=554+mistake:30:1:257` +1.74, `duel:seed=56` +1.01; furthest ahead on `duel:seed=27` -3.01, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=27`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=24`.
- the 13 without the growth games: furthest behind on `duel:seed=24` +6.15, `goofspiel:4:order=random:info=winners:payoff=points` +2.21, `signal:seed=554+mistake:30:1:257` +1.74, `duel:seed=56` +1.01; furthest ahead on `duel:seed=27` -3.01, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `duel:seed=24`, `duel:seed=27`, `goofspiel:4:order=random:info=winners:payoff=points`. Wins in every copy: none. Losses in every copy: `duel:seed=24`.

### GTPOOL / UCF at 50,000

| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians | 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the 15 | 15 | 8.05 (1.88-30.8) | 11 (2.04-49.1) | 16.4x | 3.85-16.4 | 0.874 (0.215-3.89) | 2 / 3 | 3 / 4 | 1 | 7 | 5; 3-5 |
| the two growth games | 2 | 0.00569 (0.000655-0.047) | 0.00569 (0.000655-0.047) | 71.8x | 0.00166-0.019 | - | 2 / 0 | 2 / 0 | 0 | 0 | 5; 5 |
| the 12 PMU froze | 12 | 12.6 (2.14-62) | 16.6 (2.1-101) | 28.9x | 5.16-31.1 | 0.962 (0.188-4.49) | 0 / 2 | 1 / 3 | 0 | 7 | 5; 3-5 |
| the 13 without the growth games | 13 | 24.6 (4.81-108) | 35.1 (5.1-188) | 22.5x | 10.5-54.8 | 2.39 (0.375-14.6) | 0 / 3 | 1 / 4 | 1 | 7 | 5; 3-5 |

- the 15: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `signal:seed=34` +4.87, `duel:seed=24` +4.41, `signal:seed=554+mistake:30:1:257` +3.94; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.51, `signal:seed=9` -1.98, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`, `duel:seed=24`. Wins in every copy: `signal:seed=9`, `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: `signal:seed=34`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.
- the two growth games: furthest behind on none; furthest ahead on `leduc+noise:0.1:953+skew:2:122` -2.51, `signal:seed=9` -1.98. Wins in every copy: `signal:seed=9`, `leduc+noise:0.1:953+skew:2:122`. Losses in every copy: none.
- the 12 PMU froze: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `duel:seed=24` +4.41, `signal:seed=554+mistake:30:1:257` +3.94, `duel:seed=27` +1.03; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `duel:seed=24`, `signal:seed=554+mistake:30:1:257`. Wins in every copy: none. Losses in every copy: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.
- the 13 without the growth games: furthest behind on `goofspiel:4:order=random:info=winners:payoff=points` +5.01, `signal:seed=34` +4.87, `duel:seed=24` +4.41, `signal:seed=554+mistake:30:1:257` +3.94; furthest ahead on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18. Dropped as the 3 largest gaps: `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`, `duel:seed=24`. Wins in every copy: none. Losses in every copy: `signal:seed=34`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`.

### Per game, the 15 (rel2: lowest / median / highest)

| game | UCF: lowest / median / highest (copies) | GTPOOL: lowest / median / highest (copies) | RANDOM: lowest / median / highest (copies) | OWN: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEW+G: lowest / median / highest (copies) | NEWCF+G: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | -6.67 / -6.33 / -4.99 (5) | -8.37 / -8.27 / -7.42 (5) | -12.34 / -8.24 / -7.56 (5) | -11.11 / -8.14 / -6.33 (5) | -6.32 / -5.53 / -5.09 (5) | -6.87 / -6.26 / -5.94 (5) | -7.41 / -6.85 / -5.46 (5) | -8.04 / -7.08 / -6.50 (5) |
| `leduc+noise:0.1:953+skew:2:122` | -6.20 / -6.09 / -5.96 (5) | -10.15 / -8.56 / -7.17 (5) | -13.28 / -8.82 / -5.90 (5) | -13.28 / -8.94 / -7.00 (5) | -6.16 / -6.06 / -6.04 (5) | -6.18 / -6.09 / -5.93 (5) | -8.14 / -7.53 / -7.09 (5) | -7.64 / -6.85 / -6.74 (5) |
| `signal:seed=34` | -13.22 / -13.22 / -13.22 (5) | -9.32 / -8.23 / -7.59 (5) | -13.22 / -8.72 / -7.27 (5) | -9.50 / -8.37 / -7.92 (5) | -13.22 / -13.22 / -13.22 (5) | -13.22 / -13.22 / -13.22 (5) | -8.96 / -7.91 / -6.77 (5) | -9.24 / -8.21 / -6.93 (5) |
| `duel:seed=10` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | - | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -7.95 (5) | -14.40 / -14.40 / -7.70 (5) |
| `duel:seed=24` | -14.40 / -14.40 / -10.28 (5) | -12.11 / -9.17 / -6.20 (5) | -9.46 / -6.98 / -6.30 (5) | - | -4.92 / -4.68 / -4.14 (5) | -9.15 / -6.25 / -6.07 (5) | -5.49 / -4.77 / -4.70 (5) | -12.22 / -7.90 / -5.76 (5) |
| `duel:seed=27` | -14.40 / -8.49 / -7.97 (5) | -9.46 / -8.59 / -7.69 (5) | -14.00 / -12.59 / -10.30 (5) | - | -13.97 / -13.13 / -12.82 (5) | -14.40 / -13.34 / -8.01 (5) | -8.32 / -7.58 / -6.68 (5) | -10.57 / -7.49 / -6.72 (5) |
| `duel:seed=35` | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) | - | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) |
| `duel:seed=55` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -10.33 (5) | - | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) |
| `duel:seed=56` | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -6.66 (5) | - | -14.88 / -14.88 / -9.82 (5) | -14.88 / -14.88 / -9.82 (5) | -14.88 / -14.88 / -10.13 (5) | -14.88 / -14.88 / -10.13 (5) |
| `duel:seed=64` | -14.70 / -14.70 / -14.70 (5) | -14.70 / -14.70 / -14.70 (5) | -14.70 / -14.70 / -9.09 (5) | - | -14.70 / -14.70 / -14.70 (5) | -14.70 / -14.70 / -14.70 (5) | -14.70 / -14.70 / -11.91 (5) | -14.70 / -14.70 / -11.91 (5) |
| `duel:seed=68` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | - | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -8.57 / -7.86 / -7.53 (5) | -8.37 / -8.13 / -7.36 (5) |
| `duel:seed=9` | -14.57 / -14.57 / -14.57 (5) | -14.57 / -14.57 / -14.57 (5) | -14.57 / -14.57 / -7.94 (5) | - | -14.57 / -14.57 / -14.57 (5) | -14.57 / -14.57 / -14.57 (5) | -14.57 / -14.57 / -10.14 (5) | -14.57 / -14.57 / -10.14 (5) |
| `goofspiel:4:order=random:info=winners:payoff=points` | -13.49 / -13.49 / -13.49 (3) | -12.83 / -7.83 / -6.83 (5) | -6.92 / -6.60 / -5.28 (5) | - | -13.49 / -13.49 / -7.38 (5) | -13.49 / -13.49 / -7.38 (5) | -13.49 / -8.50 / -6.78 (5) | -8.82 / -8.06 / -5.81 (5) |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -12.92 / -12.92 / -7.01 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | - | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -12.92 / -8.44 (5) | -8.04 / -7.01 / -6.45 (5) | -7.20 / -6.83 / -6.28 (5) | - | -12.92 / -8.51 / -5.78 (5) | -12.92 / -8.51 / -5.85 (5) | -8.85 / -7.66 / -7.39 (5) | -8.85 / -7.79 / -7.64 (5) |

- `signal:seed=9`: NEWCF+G worst -6.50, best -8.04; NEWCF worst -5.94, best -6.87: NEWCF+G neither (by -0.37 worst-against-best, +0.82 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: NEWCF+G worst -6.74, best -7.64; NEWCF worst -5.93, best -6.18: NEWCF+G wins in every copy (by +0.57 worst-against-best, +0.77 by medians; rel2)
- `signal:seed=34`: NEWCF+G worst -6.93, best -9.24; NEWCF worst -13.22, best -13.22: NEWCF+G loses in every copy (by -6.29 worst-against-best, -5.02 by medians; rel2)
- `duel:seed=10`: NEWCF+G worst -7.70, best -14.40; NEWCF worst -14.40, best -14.40: NEWCF+G neither (by -6.69 worst-against-best, -0.00 by medians; rel2)
- `duel:seed=24`: NEWCF+G worst -5.76, best -12.22; NEWCF worst -6.07, best -9.15: NEWCF+G neither (by -3.39 worst-against-best, +1.65 by medians; rel2)
- `duel:seed=27`: NEWCF+G worst -6.72, best -10.57; NEWCF worst -8.01, best -14.40: NEWCF+G neither (by -7.68 worst-against-best, -5.85 by medians; rel2)
- `duel:seed=35`: NEWCF+G worst -14.88, best -14.88; NEWCF worst -14.88, best -14.88: NEWCF+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=55`: NEWCF+G worst -14.40, best -14.40; NEWCF worst -14.40, best -14.40: NEWCF+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=56`: NEWCF+G worst -10.13, best -14.88; NEWCF worst -9.82, best -14.88: NEWCF+G neither (by -4.75 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=64`: NEWCF+G worst -11.91, best -14.70; NEWCF worst -14.70, best -14.70: NEWCF+G neither (by -2.79 worst-against-best, -0.00 by medians; rel2)
- `duel:seed=68`: NEWCF+G worst -7.36, best -8.37; NEWCF worst -14.40, best -14.40: NEWCF+G loses in every copy (by -7.04 worst-against-best, -6.27 by medians; rel2)
- `duel:seed=9`: NEWCF+G worst -10.14, best -14.57; NEWCF worst -14.57, best -14.57: NEWCF+G neither (by -4.43 worst-against-best, +0.00 by medians; rel2)
- `goofspiel:4:order=random:info=winners:payoff=points`: NEWCF+G worst -5.81, best -8.82; NEWCF worst -7.38, best -13.49: NEWCF+G neither (by -7.69 worst-against-best, -5.43 by medians; rel2)
- `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`: NEWCF+G worst -12.92, best -12.92; NEWCF worst -12.92, best -12.92: NEWCF+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `signal:seed=554+mistake:30:1:257`: NEWCF+G worst -7.64, best -8.85; NEWCF worst -5.85, best -12.92: NEWCF+G neither (by -5.28 worst-against-best, -0.72 by medians; rel2)

- `signal:seed=9`: NEW+G worst -5.46, best -7.41; NEW worst -5.09, best -6.32: NEW+G neither (by -0.86 worst-against-best, +1.33 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: NEW+G worst -7.09, best -8.14; NEW worst -6.04, best -6.16: NEW+G wins in every copy (by +0.93 worst-against-best, +1.47 by medians; rel2)
- `signal:seed=34`: NEW+G worst -6.77, best -8.96; NEW worst -13.22, best -13.22: NEW+G loses in every copy (by -6.45 worst-against-best, -5.31 by medians; rel2)
- `duel:seed=10`: NEW+G worst -7.95, best -14.40; NEW worst -14.40, best -14.40: NEW+G neither (by -6.45 worst-against-best, -0.00 by medians; rel2)
- `duel:seed=24`: NEW+G worst -4.70, best -5.49; NEW worst -4.14, best -4.92: NEW+G neither (by -0.23 worst-against-best, +0.09 by medians; rel2)
- `duel:seed=27`: NEW+G worst -6.68, best -8.32; NEW worst -12.82, best -13.97: NEW+G loses in every copy (by -7.29 worst-against-best, -5.55 by medians; rel2)
- `duel:seed=35`: NEW+G worst -14.88, best -14.88; NEW worst -14.88, best -14.88: NEW+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=55`: NEW+G worst -14.40, best -14.40; NEW worst -14.40, best -14.40: NEW+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=56`: NEW+G worst -10.13, best -14.88; NEW worst -9.82, best -14.88: NEW+G neither (by -4.75 worst-against-best, +0.00 by medians; rel2)
- `duel:seed=64`: NEW+G worst -11.91, best -14.70; NEW worst -14.70, best -14.70: NEW+G neither (by -2.79 worst-against-best, -0.00 by medians; rel2)
- `duel:seed=68`: NEW+G worst -7.53, best -8.57; NEW worst -14.40, best -14.40: NEW+G loses in every copy (by -6.86 worst-against-best, -6.54 by medians; rel2)
- `duel:seed=9`: NEW+G worst -10.14, best -14.57; NEW worst -14.57, best -14.57: NEW+G neither (by -4.43 worst-against-best, +0.00 by medians; rel2)
- `goofspiel:4:order=random:info=winners:payoff=points`: NEW+G worst -6.78, best -13.49; NEW worst -7.38, best -13.49: NEW+G neither (by -6.71 worst-against-best, -4.99 by medians; rel2)
- `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`: NEW+G worst -12.92, best -12.92; NEW worst -12.92, best -12.92: NEW+G neither (by -0.00 worst-against-best, +0.00 by medians; rel2)
- `signal:seed=554+mistake:30:1:257`: NEW+G worst -7.39, best -8.85; NEW worst -5.78, best -12.92: NEW+G neither (by -5.53 worst-against-best, -0.85 by medians; rel2)

## Two checks on the every-copy verdicts

RANDOM against GTPOOL, by chance:

| set | games where some copy of either arm is above the floor | games split in every copy, expected from relabelled copies | seen |
|---|---|---|---|
| the 69 at 50,000 | 26 | 0.18 | 1 |
| half B at 5,000 | 27 | 0.19 | 1 |

| comparison | set | every-copy wins and losses | the same on the average alone |
|---|---|---|---|
| GTPOOL / UCF | the 69 at 50,000 | 6 | 6 |
| GTPOOL / UCF | half B at 5,000 | 13 | 13 |
| RANDOM / GTPOOL | the 69 at 50,000 | 1 | 1 |
| RANDOM / GTPOOL | half B at 5,000 | 1 | 1 |
| NEWCF+G / NEWCF | the 15 at 50,000 | 3 | 3 |
| NEW+G / NEW | the 15 at 50,000 | 4 | 4 |

## Cost

| part | runs | process-hours of solving |
|---|---|---|
| gtlong | 331 | 3.16 |
| gthalfb | 480 | 0.30 |
| randlong | 331 | 3.08 |
| randhalfb | 480 | 0.29 |
| own | 15 | 0.09 |
| base | 4 | 0.23 |
| combo | 75 | 0.60 |
| combonew | 75 | 0.60 |
| all | | 8.35 |

