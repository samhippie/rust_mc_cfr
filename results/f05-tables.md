# Topic 05's follow-ups

Written by analysis/f05_hidden.py from experiments/f05_hidden.py's results. Definitions in the module docstring.

## Follow-up 1: P4's pairs on rounding copies, `pdcfr+` and UCF

Games: topic 05's P4 set (34 games, 24 mixed with private state). Revealed: GAME+refine:1:0:all+refine:2:0:past. 5,000 iterations, five copies (scales 1, 1±1e-10, 1±2e-10) per rule, precise scoring. NashConv over the range; lo / hi = lowest / highest copy.

| Game | recorded `pdcfr+` (orig → rev) | `pdcfr+` orig lo–hi | `pdcfr+` rev lo–hi | UCF orig lo–hi | UCF rev lo–hi |
|---|---|---|---|---|---|
| `duel:seed=11` (17) | 1.8e-05 → 4.6e-17 | 1.8e-05–1.8e-05 | 2.5e-17–6.2e-17 | 2.1e-17–5.2e-16 | 5.2e-17–7.4e-17 |
| `duel:seed=16` | 2.8e-17 → 9.0e-17 | 5.4e-18–2.9e-17 | 4.6e-17–1.1e-16 | 8.2e-18–7.0e-17 | 1.1e-16–3.0e-16 |
| `duel:seed=2` | 4.2e-17 → 8.3e-17 | 8.1e-19–1.3e-17 | 5.6e-17–1.1e-16 | 4.4e-19–1.1e-17 | 2.0e-16–7.2e-16 |
| `duel:seed=24` (17) | 2.5e-06 → 1.7e-17 | 2.5e-06–2.5e-06 | 9.9e-18–1.8e-17 | 3.4e-09–4.9e-06 | 5.3e-17–6.5e-17 |
| `duel:seed=35` (17) | 8.2e-08 → 1.6e-17 | 8.2e-08–8.2e-08 | 2.0e-17–3.3e-17 | 1.7e-17–2.7e-16 | 1.4e-17–3.0e-17 |
| `duel:seed=31` (17) | 5.4e-12 → 8.3e-17 | 5.4e-12–5.4e-12 | 5.2e-17–1.4e-16 | 3.2e-16–9.2e-16 | 3.0e-17–5.8e-17 |
| `duel:seed=383+depth:5` (17) | 2.6e-07 → 0 | 2.6e-07–2.6e-07 | 1.7e-17–2.1e-16 | 2.8e-17–2.1e-16 | 2.7e-17–3.6e-17 |
| `duel:seed=10` (17) | 5.6e-06 → 8.3e-17 | 5.6e-06–5.6e-06 | 6.7e-17–1.3e-16 | 4.1e-10–7.1e-09 | 1.6e-16–2.3e-16 |
| `duel:seed=42` | -3.5e-17 → 3.4e-07 | 1.1e-18–2.2e-17 | 3.4e-07–3.4e-07 | 6.8e-18–7.6e-16 | 2.4e-16–6.5e-16 |
| `duel:seed=44` | 8.3e-17 → 8.3e-17 | 4.8e-19–4.9e-17 | 6.9e-17–1.3e-16 | 7.0e-19–1.5e-17 | 8.5e-16–8.8e-16 |
| `duel:seed=4` (17) | 3.1e-12 → 1.8e-16 | 3.1e-12–3.1e-12 | 1.4e-16–2.2e-16 | 9.0e-17–3.1e-16 | 1.7e-17–3.7e-17 |
| `duel:seed=53` (17) | 8.9e-08 → 4.2e-17 | 8.9e-08–8.9e-08 | 2.3e-17–6.0e-17 | 6.6e-08–8.6e-08 | 1.3e-16–1.4e-16 |
| `duel:seed=56` (17) | 1.6e-05 → 2.1e-17 | 1.6e-05–1.6e-05 | 1.5e-17–3.6e-17 | 1.0e-07–7.2e-07 | 5.8e-17–9.0e-17 |
| `duel:seed=57` (17) | 1.7e-07 → 1.1e-16 | 1.7e-07–1.7e-07 | 1.2e-16–2.6e-16 | 9.2e-18–5.8e-17 | 9.2e-16–1.0e-15 |
| `duel:seed=62` (17) | 1.3e-12 → 5.6e-17 | 1.3e-12–1.3e-12 | 3.4e-17–8.3e-17 | 1.2e-16–5.6e-16 | 4.4e-17–7.0e-17 |
| `duel:seed=63` | 1.0e-17 → 3.1e-17 | 1.0e-18–1.2e-17 | 1.7e-17–5.3e-17 | 3.0e-18–4.3e-16 | 3.8e-17–7.9e-17 |
| `duel:seed=64` (17) | 2.7e-08 → -1.0e-17 | 2.7e-08–2.7e-08 | 6.6e-18–2.5e-17 | 1.1e-10–3.8e-10 | 7.0e-18–1.8e-17 |
| `duel:seed=38` (17) | 3.4e-07 → 7.5e-17 | 3.4e-07–3.4e-07 | 8.4e-17–1.5e-16 | 3.2e-16–7.4e-16 | 7.3e-17–1.0e-16 |
| `duel:seed=55` (17) | 5.8e-06 → 1.3e-16 | 5.8e-06–5.8e-06 | 1.0e-16–1.9e-16 | 6.6e-08–1.4e-07 | 1.8e-16–2.0e-16 |
| `duel:seed=9` (17) | 4.4e-07 → 1.7e-16 | 4.3e-07–4.4e-07 | 2.9e-17–2.3e-16 | 1.3e-16–9.0e-11 | 3.3e-17–4.0e-17 |
| `duel:seed=65` (17) | 2.9e-06 → 3.1e-16 | 2.9e-06–2.9e-06 | 1.7e-16–3.6e-16 | 8.6e-16–1.6e-11 | 2.8e-16–8.3e-16 |
| `goofspiel:4:info=winners+drop:0.25:997` (17) | 6.4e-13 → 0 | 6.4e-13–6.4e-13 | 0–0 | 5.9e-17–2.4e-16 | 0–0 |
| `goofspiel:4:info=winners+drop:0.5:821` | 8.6e-18 → 2.7e-12 | 3.1e-18–4.1e-17 | 2.7e-12–2.7e-12 | 1.5e-17–5.7e-17 | 9.2e-18–1.5e-16 |
| `goofspiel:4:info=winners` | 5.0e-17 → 0 | 3.9e-17–8.9e-17 | 0–0 | 3.9e-17–1.4e-16 | 0–0 |

- **`pdcfr+`.** Of the 17, 17 reach 1e-13 after the reveal in every copy (17 in some copy). Its own hard set (original above 1e-13 in every copy): 17 games (17 in some copy); 17 of them reach 1e-13 after the reveal in every copy, median change -8.1 decades (rel2; -8.5 at the 1e-15 floor). Solved in every copy before and unsolved in every copy after: `duel:seed=42`, `goofspiel:4:info=winners+drop:0.5:821`.
- **UCF.** Of the 17, 17 reach 1e-13 after the reveal in every copy (17 in some copy). Its own hard set (original above 1e-13 in every copy): 6 games (8 in some copy); 6 of them reach 1e-13 after the reveal in every copy, median change -7.7 decades (rel2; -8.0 at the 1e-15 floor). Solved in every copy before and unsolved in every copy after: none.

- `duel:seed=42` revealed: `pdcfr+` 3.447e-07–3.447e-07, UCF 2.4e-16–6.5e-16 (original: `pdcfr+` up to 2.2e-17, UCF up to 7.6e-16).

Rechecked games (the analysis session's list), `pdcfr+` orig / rev in every copy above or at most 1e-13:

- `duel:seed=42`: `pdcfr+` solved → unsolved; UCF solved → solved
- `goofspiel:4:info=winners+drop:0.5:821`: `pdcfr+` solved → unsolved; UCF solved → solved
- `duel:seed=24`: `pdcfr+` unsolved → solved; UCF unsolved → solved
- `duel:seed=56`: `pdcfr+` unsolved → solved; UCF unsolved → solved
- `goofspiel:4:info=winners+drop:0.25:997`: `pdcfr+` unsolved → solved; UCF solved → solved
- `duel:seed=62`: `pdcfr+` unsolved → solved; UCF solved → solved
- `duel:seed=4`: `pdcfr+` unsolved → solved; UCF solved → solved
- `duel:seed=31`: `pdcfr+` unsolved → solved; UCF solved → solved

## Follow-up 3: payoff-irrelevant splits against the ladder levels (sampled default)

The sampled default (dcfr:2:0.5:1/predict, os:0.6/predict, batch 1,000, 10^8 nodes), seeds 1–32. Cost = mean log10 NashConv (over the range, rel2 floor) minus level 0's; 5–95% bootstrap bands over seeds. Control: level 0 with `blind:K` shown by `refine:P:WHEN:c1`, K matched on the split player's infoset count.

| Instance | Level | Infosets P1/P2 (ladder; control) | Control splits | Ladder cost | Control cost | Control − ladder | Judged |
|---|---|---|---|---|---|---|---|
| `leduc` | 1 | 144/1254; 144/1224 | P2@e1x13 | -0.48 (-0.52 to -0.45) | +0.26 (+0.24 to +0.28) | +0.75 (+0.72 to +0.78) |  |
| `leduc` | 2 | 144/1890; 144/1872 | P2@0x13 | -0.87 (-0.91 to -0.83) | +0.22 (+0.20 to +0.24) | +1.09 (+1.05 to +1.12) |  |
| `leduc:cap=1` | 1 | 60/726; 60/708 | P2@e1x13 | -0.25 (-0.30 to -0.20) | +0.29 (+0.26 to +0.32) | +0.54 (+0.50 to +0.58) |  |
| `leduc:cap=1` | 2 | 60/780; 60/780 | P2@0x13 | -0.38 (-0.43 to -0.34) | +0.29 (+0.26 to +0.32) | +0.67 (+0.63 to +0.71) |  |
| `ld-1-2` | 1 | 116/96; 116/96 | P1@1x2 | +0.22 (+0.14 to +0.29) | -0.07 (-0.17 to +0.02) | -0.29 (-0.38 to -0.21) |  |
| `ld-1-2` | 2 | 128/96; 128/96 | P1@0x2 | +0.26 (+0.19 to +0.33) | -0.06 (-0.14 to +0.02) | -0.32 (-0.38 to -0.25) | yes |
| `ld-2-1` | 1 | 96/96; 96/96 | P2@1x2 | +0.01 (-0.09 to +0.12) | +0.04 (-0.05 to +0.13) | +0.03 (-0.06 to +0.11) |  |
| `ld-2-1` | 2 | 96/126; 96/126 | P2@0x2 | +0.32 (+0.24 to +0.41) | +0.10 (+0.00 to +0.19) | -0.23 (-0.29 to -0.16) | yes |
| `goofspiel:4:info=winners` | 1 | 369/737; 369/737 | P2@1x2 | +0.18 (+0.06 to +0.29) | +0.15 (+0.05 to +0.24) | -0.03 (-0.12 to +0.07) | yes |
| `goofspiel:4:info=winners+drop:0.25:997` | 1 | 283/522; 283/565 | P2@1x2 | +0.11 (+0.03 to +0.19) | +0.07 (+0.01 to +0.13) | -0.04 (-0.11 to +0.03) | yes |
| `duel:seed=57` | 1 | 39/39; 39/39 | P1@1x2;P2@1x2 | +0.06 (+0.04 to +0.09) | +0.15 (+0.13 to +0.18) | +0.09 (+0.07 to +0.11) |  |
| `duel:seed=57` | 2 | 39/117; 39/126 | P1@1x2;P2@0x6 | +0.30 (+0.28 to +0.33) | +0.27 (+0.24 to +0.29) | -0.04 (-0.06 to -0.02) |  |
| `duel:seed=57` | 3 | 117/117; 126/126 | P1@0x6;P2@0x6 | +0.25 (+0.22 to +0.27) | +0.34 (+0.32 to +0.37) | +0.10 (+0.08 to +0.11) | yes |
| `duel:seed=4` | 1 | 26/26; 26/26 | P1@1x2;P2@1x2 | +0.08 (+0.03 to +0.12) | +0.17 (+0.13 to +0.21) | +0.10 (+0.06 to +0.14) |  |
| `duel:seed=4` | 2 | 26/52; 26/56 | P1@1x2;P2@0x4 | +0.20 (+0.17 to +0.24) | +0.34 (+0.30 to +0.37) | +0.13 (+0.11 to +0.16) |  |
| `duel:seed=4` | 3 | 52/52; 56/56 | P1@0x4;P2@0x4 | +0.12 (+0.08 to +0.16) | +0.30 (+0.27 to +0.34) | +0.18 (+0.15 to +0.21) | yes |

At the judged levels (6 instances): control within 0.1 decades of the ladder level in 3; control cost under a third of the ladder's in 2 (ladder costs +0.26, +0.32, +0.18, +0.11, +0.25, +0.12; control costs -0.06, +0.10, +0.15, +0.07, +0.34, +0.30).

Recheck of topic 05's sampled changes along the mixed levels (8 seeds, old binary) against seeds 1–32 here:

- `ld-1-2` level 2: recorded +0.37; seeds 1–8 here +0.37; seeds 1–32 +0.26 (+0.19 to +0.33)
- `ld-2-1` level 2: recorded +0.31; seeds 1–8 here +0.31; seeds 1–32 +0.32 (+0.24 to +0.41)
- `goofspiel:4:info=winners` level 1: recorded +0.10; seeds 1–8 here +0.10; seeds 1–32 +0.18 (+0.06 to +0.29)
- `goofspiel:4:info=winners+drop:0.25:997` level 1: recorded +0.16; seeds 1–8 here +0.16; seeds 1–32 +0.11 (+0.03 to +0.19)
- `duel:seed=57` level 3: recorded +0.26; seeds 1–8 here +0.26; seeds 1–32 +0.25 (+0.22 to +0.27)
- `duel:seed=4` level 3: recorded +0.11; seeds 1–8 here -0.01; seeds 1–32 +0.12 (+0.08 to +0.16)

## Follow-up 4: ladders on stalled bases (`pdcfr+` and UCF, five copies, 5,000 iterations)

Level scores: mean over copies of log10 NashConv over the range (rel2 floor; abs floor in brackets where it differs). Pure: E4's test (cfr's last iterate below 1e-12 of the range). G: root G_min of both players summed (over the range). Share: the largest step's share of the total drop; it passes if ≥ 0.8 at a designated step (→ the last-private-state level or the first pure level).

| Set | Ladder | Rule | Level scores 0→4 | Pure | G root 0→4 | Total drop | Largest step: share (copies 5–95%) [abs floor] | Step / designated | Passes (copy draws) | Corr. with G's fall | G's share at that step | G's largest fall at step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| new | `leduc:bets=2-2` | pdcfr | -6.1 / -8.3 / -14.7 / -14.7 / -14.7 | mmmPP | 0.096 / 0.060 / 0.020 / 0.011 / 0.000 | 8.6 | 0.75 (0.71–0.76) [0.79 at 2] | 2.0 / [3, 4] | no (0%) | +0.87 | 0.41 | 2 |
| new | `leduc:bets=2-2` | ucf | -6.6 / -14.7 / -14.7 / -14.7 / -14.7 | mmmPP | 0.096 / 0.060 / 0.020 / 0.011 / 0.000 | 8.1 | 1.00 (1.00–1.00) [0.98 at 1] | 1.0 / [3, 4] | no (0%) | +0.49 | 0.37 | 2 |
| new | `signal:seed=48` | pdcfr | -5.3 / -14.7 / -14.7 / -14.7 / -14.7 | mmmPP | 0.107 / 0.051 / 0.025 / 0.005 / 0.000 | 9.4 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | +0.90 | 0.52 | 1 |
| new | `signal:seed=48` | ucf | -14.7 / -14.7 / -14.7 / -14.7 / -14.7 | mmmPP | – | 0 | floor at level 0 (untestable) | – | – | – | – | – |
| new | `duel:seed=55` | pdcfr | -5.2 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | 0.023 / 0.023 / 0.023 / 0.023 / 0.000 | 9.5 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | -0.33 | 0.00 | 4 |
| new | `duel:seed=55` | ucf | -7.0 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | 0.023 / 0.023 / 0.023 / 0.023 / 0.000 | 7.7 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | -0.33 | 0.00 | 4 |
| new | `leduc+noise:0.1:953+skew:2:122` | pdcfr | -5.1 / -7.1 / -6.0 / -9.7 / -14.7 | mmmmP | 0.122 / 0.042 / 0.032 / 0.014 / 0.000 | 9.6 | 0.52 (0.51–0.52) [0.59 at 4] | 4.0 / [4] | no (0%) | -0.01 | 0.11 | 1 |
| new | `leduc+noise:0.1:953+skew:2:122` | ucf | -6.7 / -14.7 / -13.2 / -14.7 / -14.7 | mmmmP | 0.122 / 0.042 / 0.032 / 0.014 / 0.000 | 8.0 | 1.00 (1.00–1.00) [0.98 at 1] | 1.0 / [4] | no (0%) | +0.98 | 0.66 | 1 |
| replicate | `duel:seed=10` | pdcfr | -5.2 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | 0.052 / 0.052 / 0.052 / 0.052 / 0.000 | 9.5 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | -0.33 | 0.00 | 4 |
| replicate | `duel:seed=10` | ucf | -8.9 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | 0.052 / 0.052 / 0.052 / 0.052 / 0.000 | 5.8 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | -0.33 | 0.00 | 4 |
| replicate | `leduc` | pdcfr | -5.3 / -8.6 / -14.7 / -14.7 / -14.7 | mmmPP | 0.105 / 0.046 / 0.027 / 0.008 / 0.000 | 9.4 | 0.65 (0.65–0.65) [0.71 at 2] | 2.0 / [3, 4] | no (0%) | +0.31 | 0.18 | 1 |
| replicate | `leduc` | ucf | -13.3 / -14.7 / -14.7 / -14.7 / -14.7 | mmmPP | 0.105 / 0.046 / 0.027 / 0.008 / 0.000 | 1.4 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | +0.97 | 0.56 | 1 |
| replicate | `leduc:cap=1` | pdcfr | -5.9 / -7.5 / -14.7 / -14.7 / -14.7 | mmmPP | 0.117 / 0.051 / 0.045 / 0.010 / 0.000 | 8.8 | 0.82 (0.82–0.82) [0.84 at 2] | 2.0 / [3, 4] | no (0%) | -0.38 | 0.05 | 1 |
| replicate | `leduc:cap=1` | ucf | -14.7 / -14.7 / -14.7 / -14.7 / -14.7 | mmmPP | – | 0 | floor at level 0 (untestable) | – | – | – | – | – |
| replicate | `duel:seed=57` | pdcfr | -5.7 / -6.8 / -5.4 / -14.7 / -14.7 | mmmmP | 0.139 / 0.143 / 0.143 / 0.038 / 0.000 | 9.0 | 1.04 (1.04–1.04) [1.03 at 3] | 3.0 / [3, 4] | yes (100%) | +0.91 | 0.75 | 3 |
| replicate | `duel:seed=57` | ucf | -14.7 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | – | 0 | floor at level 0 (untestable) | – | – | – | – | – |
| replicate | `duel:seed=4` | pdcfr | -6.3 / -11.5 / -14.7 / -14.7 / -14.7 | mmmmP | 0.015 / 0.015 / 0.018 / 0.015 / 0.000 | 8.4 | 0.62 (0.62–0.62) [0.58 at 1] | 1.0 / [3, 4] | no (0%) | -0.67 | 0.00 | 4 |
| replicate | `duel:seed=4` | ucf | -8.8 / -14.7 / -14.7 / -14.7 / -14.7 | mmmmP | 0.015 / 0.015 / 0.018 / 0.015 / 0.000 | 5.9 | 1.00 (1.00–1.00) [1.00 at 1] | 1.0 / [3, 4] | no (0%) | -0.32 | 0.00 | 4 |
| replicate | `goofspiel:4:info=winners+drop:0.25:997` | pdcfr | -12.2 / -14.7 / -14.7 / -14.7 / -14.7 | mmPPP | 0.537 / 0.565 / 0.000 / 0.000 / 0.000 | 2.5 | 1.00 (1.00–1.00) [0.99 at 1] | 1.0 / [2, 4] | no (0%) | -0.38 | -0.05 | 2 |
| replicate | `goofspiel:4:info=winners+drop:0.25:997` | ucf | -14.7 / -14.7 / -14.7 / -14.7 / -14.7 | mmPPP | – | 0 | floor at level 0 (untestable) | – | – | – | – | – |

- **pdcfr, new ladders:** testable 4 of 4 (the rest at the floor at level 0); one step carries ≥ 80% in 2; that step is a designated one in 1; both (passes) in 0. Largest step: 2, 1, 1, 4.
- **pdcfr, replicate set:** testable 6 of 6 (the rest at the floor at level 0); one step carries ≥ 80% in 4; that step is a designated one in 1; both (passes) in 1. Largest step: 1, 2, 2, 3, 1, 1.
- **ucf, new ladders:** testable 3 of 4 (the rest at the floor at level 0); one step carries ≥ 80% in 3; that step is a designated one in 0; both (passes) in 0. Largest step: 1, 1, 1.
- **ucf, replicate set:** testable 3 of 6 (the rest at the floor at level 0); one step carries ≥ 80% in 3; that step is a designated one in 0; both (passes) in 0. Largest step: 1, 1, 1.

Topic 05's P1 `pdcfr+` verdicts on its duel ladders (`analysis/t05_hidden.py` `verdict`, solved line 1e-13), recorded single runs against the copies' geometric means:

- `duel:seed=57`: recorded 1.9e-06 → 1.7e-07 → 4.2e-06 → 1.1e-16 → 0 (yes); copies 1.9e-06 → 1.7e-07 → 4.2e-06 → 1.9e-16 → 0 (yes); copy range per level 1.9e-06–1.9e-06, 1.7e-07–1.7e-07, 4.2e-06–4.2e-06, 1.2e-16–2.6e-16, 0–0
- `duel:seed=4`: recorded 4.9e-07 → 3.1e-12 → 3.9e-17 → 1.8e-16 → 0 (strict); copies 4.9e-07 → 3.1e-12 → 3.7e-17 → 1.6e-16 → 0 (strict); copy range per level 4.9e-07–4.9e-07, 3.1e-12–3.1e-12, 3.0e-17–6.1e-17, 1.4e-16–2.2e-16, 0–0
- `leduc`: recorded 5.2e-06 → 2.7e-09 → 1.1e-17 → 0 → 0 (strict); copies 5.2e-06 → 2.7e-09 → 7.7e-18 → 0 → 0 (strict); copy range per level 5.2e-06–5.2e-06, 2.7e-09–2.7e-09, 2.8e-18–1.6e-17, -4.7e-34–0, 0–0
- `leduc:cap=1`: recorded 1.2e-06 → 2.8e-08 → 7.9e-18 → -4.0e-18 → 0 (strict); copies 1.2e-06 → 2.8e-08 → 1.6e-17 → 0 → 0 (strict); copy range per level 1.2e-06–1.2e-06, 2.8e-08–2.8e-08, 6.7e-18–4.0e-17, 0–0, 0–0

## Follow-up 5: the precision dial (poker hints)

`hint2=A`: P2 gets a signal of P1's rank right after the deal, right with probability A (each other rank (1−A)/(ranks−1)); `both`: hint1=A:hint2=A. Leduc (3 ranks) and signal:seed=48 (3 ranks). 5,000 iterations; `pdcfr+` and UCF, mean over five copies of log10 NashConv over the range (rel2 floor), lowest–highest copy in brackets; pure = E4's test.

- `leduc:` with no hint: `pdcfr+` -5.28 (-5.28 to -5.28), UCF -13.28 (-14.70 to -7.83)
- `signal:seed=48` with no hint: `pdcfr+` -5.26 (-5.26 to -5.26), UCF -14.70 (-14.70 to -14.70)

**`leduc:` dial `p2`**

| t | A | Pure | `pdcfr+` | UCF |
|---|---|---|---|---|
| 0 | 0.3333 | no | -5.28 (-5.28 to -5.28) | -11.61 (-11.65 to -11.55) |
| 0.1 | 0.4 | no | -6.12 (-6.23 to -5.85) | -6.42 (-6.76 to -6.16) |
| 0.25 | 0.5 | no | -5.51 (-5.51 to -5.51) | -6.11 (-6.14 to -6.08) |
| 0.4 | 0.6 | no | -5.26 (-5.27 to -5.25) | -6.24 (-6.27 to -6.18) |
| 0.55 | 0.7 | no | -5.50 (-5.53 to -5.47) | -7.00 (-7.68 to -6.48) |
| 0.7 | 0.8 | no | -5.36 (-5.38 to -5.33) | -6.06 (-6.43 to -5.81) |
| 0.85 | 0.9 | no | -5.41 (-5.53 to -5.34) | -6.07 (-6.28 to -5.73) |
| 0.925 | 0.95 | no | -4.92 (-5.12 to -4.75) | -5.83 (-5.97 to -5.67) |
| 0.985 | 0.99 | no | -5.32 (-5.33 to -5.29) | -5.59 (-5.94 to -5.35) |
| 0.9985 | 0.999 | no | -5.03 (-5.04 to -5.03) | -5.95 (-6.22 to -5.63) |
| 1 | 1 | no | -14.70 (-14.70 to -14.70) | -14.70 (-14.70 to -14.70) |


**`leduc:` dial `both`**

| t | A | Pure | `pdcfr+` | UCF |
|---|---|---|---|---|
| 0 | 0.3333 | no | -5.28 (-5.28 to -5.28) | -10.77 (-11.34 to -8.57) |
| 0.1 | 0.4 | no | -5.84 (-6.03 to -5.77) | -6.42 (-7.38 to -5.56) |
| 0.25 | 0.5 | no | -5.40 (-5.40 to -5.40) | -6.27 (-7.03 to -5.56) |
| 0.4 | 0.6 | no | -5.82 (-5.82 to -5.82) | -11.81 (-13.24 to -9.61) |
| 0.55 | 0.7 | no | -5.58 (-5.63 to -5.53) | -6.81 (-7.52 to -6.16) |
| 0.7 | 0.8 | no | -5.60 (-5.63 to -5.58) | -6.30 (-6.47 to -6.14) |
| 0.85 | 0.9 | no | -5.61 (-5.65 to -5.58) | -5.96 (-6.06 to -5.73) |
| 0.925 | 0.95 | no | -5.63 (-5.65 to -5.62) | -5.75 (-5.92 to -5.59) |
| 0.985 | 0.99 | no | -5.56 (-5.57 to -5.56) | -5.92 (-6.11 to -5.72) |
| 0.9985 | 0.999 | no | -5.31 (-5.32 to -5.29) | -6.00 (-6.12 to -5.76) |
| 1 | 1 | yes | -14.70 (-14.70 to -14.70) | -14.70 (-14.70 to -14.70) |


**`signal:seed=48` dial `p2`**

| t | A | Pure | `pdcfr+` | UCF |
|---|---|---|---|---|
| 0 | 0.3333 | no | -5.26 (-5.26 to -5.26) | -11.77 (-11.77 to -11.77) |
| 0.1 | 0.4 | no | -7.06 (-7.06 to -7.06) | -14.70 (-14.70 to -14.70) |
| 0.25 | 0.5 | no | -6.29 (-6.37 to -6.22) | -14.70 (-14.70 to -14.70) |
| 0.4 | 0.6 | no | -5.61 (-5.61 to -5.61) | -6.41 (-6.81 to -5.89) |
| 0.55 | 0.7 | no | -5.54 (-5.60 to -5.52) | -13.94 (-14.70 to -10.91) |
| 0.7 | 0.8 | no | -5.71 (-5.72 to -5.71) | -10.87 (-14.70 to -7.23) |
| 0.85 | 0.9 | no | -5.31 (-5.33 to -5.29) | -6.31 (-6.37 to -6.21) |
| 0.925 | 0.95 | no | -5.18 (-5.19 to -5.16) | -6.28 (-6.42 to -6.19) |
| 0.985 | 0.99 | no | -5.59 (-5.60 to -5.59) | -6.09 (-6.48 to -5.83) |
| 0.9985 | 0.999 | no | -5.36 (-5.37 to -5.36) | -6.04 (-6.37 to -5.76) |
| 1 | 1 | no | -14.70 (-14.70 to -14.70) | -14.70 (-14.70 to -14.70) |


**`signal:seed=48` dial `both`**

| t | A | Pure | `pdcfr+` | UCF |
|---|---|---|---|---|
| 0 | 0.3333 | no | -5.28 (-5.28 to -5.28) | -11.41 (-11.41 to -11.40) |
| 0.1 | 0.4 | no | -6.48 (-6.48 to -6.47) | -8.79 (-12.59 to -6.32) |
| 0.25 | 0.5 | no | -6.44 (-6.49 to -6.36) | -14.70 (-14.70 to -14.70) |
| 0.4 | 0.6 | no | -6.18 (-6.19 to -6.18) | -6.96 (-7.01 to -6.84) |
| 0.55 | 0.7 | no | -5.66 (-5.70 to -5.62) | -6.69 (-6.74 to -6.63) |
| 0.7 | 0.8 | no | -5.70 (-5.73 to -5.66) | -6.11 (-6.23 to -6.01) |
| 0.85 | 0.9 | no | -5.43 (-5.46 to -5.41) | -5.73 (-6.00 to -5.49) |
| 0.925 | 0.95 | no | -5.19 (-5.21 to -5.17) | -5.57 (-5.69 to -5.41) |
| 0.985 | 0.99 | no | -5.16 (-5.18 to -5.14) | -5.42 (-5.61 to -5.28) |
| 0.9985 | 0.999 | no | -4.83 (-4.86 to -4.79) | -5.69 (-5.91 to -5.38) |
| 1 | 1 | yes | -14.70 (-14.70 to -14.70) | -14.70 (-14.70 to -14.70) |


| Base | Dial | Rule | Pure from | Over A < 1: min to max (range) | t = 0 → 0.9985 | Spearman with t (A < 1) | At A = 1 | Drop into A = 1 | Range over the mixed levels |
|---|---|---|---|---|---|---|---|---|---|
| `leduc:` | p2 | pdcfr | never | -6.12 to -4.92 (1.20) | +0.25 | +0.50 | -14.70 (mixed) | +9.67 | 9.78 |
| `leduc:` | p2 | ucf | never | -11.61 to -5.59 (6.02) | +5.66 | +0.87 | -14.70 (mixed) | +8.75 | 9.11 |
| `leduc:` | both | pdcfr | t = 1 | -5.84 to -5.28 (0.55) | -0.03 | +0.08 | -14.70 (pure) | +9.39 | 0.55 |
| `leduc:` | both | ucf | t = 1 | -11.81 to -5.75 (6.06) | +4.76 | +0.75 | -14.70 (pure) | +8.69 | 6.06 |
| `signal:seed=48` | p2 | pdcfr | never | -7.06 to -5.18 (1.89) | -0.10 | +0.36 | -14.70 (mixed) | +9.34 | 9.52 |
| `signal:seed=48` | p2 | ucf | never | -14.70 to -6.04 (8.65) | +5.73 | +0.88 | -14.70 (mixed) | +8.65 | 8.65 |
| `signal:seed=48` | both | pdcfr | t = 1 | -6.48 to -4.83 (1.64) | +0.44 | +0.73 | -14.70 (pure) | +9.86 | 1.64 |
| `signal:seed=48` | both | ucf | t = 1 | -14.70 to -5.42 (9.27) | +5.71 | +0.93 | -14.70 (pure) | +9.01 | 9.27 |

## Follow-up 2: e10 with the hidden team made public (pokesim, 3,000 work)

NashConv as pokesim reports it (payoffs in [−1, 1], range 2); best of the average, the last iterate and the last restart's answer.

| Game | Rule | Threads | Nodes | Infosets | NashConv at 500 / 1,000 / 2,000 / 3,000 work | Over the range | Value (P1) | Exact value | Restarts | Train s |
|---|---|---|---|---|---|---|---|---|---|---|
| e10 | e17 | 2 | 8,454,509 | 991,951 | 1.4e-05 / 1.2e-05 / 9.4e-06 / 3.5e-06 | 1.8e-06 | -0.139406 | – | 11 | 602 |
| e10 | plain | 2 | 8,454,509 | 991,951 | 1.9e-05 / 1.3e-05 / 1.2e-05 / 9.7e-06 | 4.9e-06 | -0.139408 | – | 0 | 441 |
| e10-protect | e17 | 4 | 2,347,131 | 381,225 | 2.5e-05 / 1.3e-07 / 2.4e-12 / 1.8e-15 | 8.9e-16 | -0.149216 | -0.149216 | 27 | 203 |
| e10-refresh | e17 | 4 | 2,456,505 | 402,966 | 1.5e-06 / 9.8e-07 / 5.8e-08 / 2.1e-08 | 1.0e-08 | -0.112085 | -0.112085 | 14 | 185 |
| e10-icebeam | e17 | 4 | 3,650,872 | 529,480 | 6.6e-06 / 3.8e-07 / 6.9e-08 / 4.7e-08 | 2.3e-08 | -0.113777 | -0.113777 | 14 | 274 |
| e10-protect | e17 | 3 | 2,347,131 | 381,225 | 2.5e-05 / 1.3e-07 / 2.4e-12 / 1.8e-15 | 8.9e-16 | -0.149216 | -0.149216 | 27 | 208 |
| e10-refresh | e17 | 3 | 2,456,505 | 402,966 | 1.5e-06 / 9.8e-07 / 5.8e-08 / 2.1e-08 | 1.0e-08 | -0.112085 | -0.112085 | 14 | 198 |
| e10-icebeam | e17 | 3 | 3,650,872 | 529,480 | 6.6e-06 / 3.8e-07 / 6.9e-08 / 4.7e-08 | 2.3e-08 | -0.113777 | -0.113777 | 14 | 273 |
| e10-protect | e17 | 2 | 2,347,131 | 381,225 | 2.5e-05 / 1.3e-07 / 2.4e-12 / 1.8e-15 | 8.9e-16 | -0.149216 | -0.149216 | 27 | 200 |
| e10-protect | plain | 2 | 2,347,131 | 381,225 | 4.1e-05 / 1.6e-05 / 8.8e-07 / 2.5e-07 | 1.2e-07 | -0.149216 | -0.149216 | 0 | 126 |
| e10-refresh | e17 | 2 | 2,456,505 | 402,966 | 1.5e-06 / 9.8e-07 / 5.8e-08 / 2.1e-08 | 1.0e-08 | -0.112085 | -0.112085 | 14 | 190 |
| e10-refresh | plain | 2 | 2,456,505 | 402,966 | 2.8e-05 / 1.5e-05 / 1.2e-06 / 4.8e-07 | 2.4e-07 | -0.112085 | -0.112085 | 0 | 132 |
| e10-icebeam | e17 | 2 | 3,650,872 | 529,480 | 6.6e-06 / 3.8e-07 / 6.9e-08 / 4.7e-08 | 2.3e-08 | -0.113777 | -0.113777 | 14 | 269 |
| e10-icebeam | plain | 2 | 3,650,872 | 529,480 | 1.7e-05 / 2.8e-06 / 7.5e-07 / 5.2e-07 | 2.6e-07 | -0.113777 | -0.113777 | 0 | 207 |

Deal-weighted value of the public-team game for P1 (weights 6:3:2): exact -0.132646 (solver -0.132646); e10's value at its best strategy -0.139406. Δv for P1 = +0.006760 (+0.00338 of the range). Topic 12's G for P1's team at the root 0.14442 (0.0722 of the range; results/t12-g.csv): Δv/G = 0.047.
