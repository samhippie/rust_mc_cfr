# Topic 25: the revelation curve

v(p): the value of the game in which a player sees the hidden state with probability p, by a private coin tossed before the game. Over the payoff range.

## P1: the curve against topic 04 and against the game with the coin

| Shown | Cases | Usable | Slope at 0 against G_min, largest difference | the same with the least slope of any line through v(0) | Over 1e-7 | dv against topic 04 | v(0) against topic 04 | Curve against the game with the coin, 21 values of p | Largest second difference there | Largest fall there | Line above its LP value |
|---|---|---|---|---|---|---|---|---|---|---|---|
| root | 272 | 234 | 7.1e-05 | 7.1e-05 | 42 | 8.2e-10 | 1.9e-10 | 8.2e-10 | 4.4e-16 | 2.2e-16 | 5.9e-11 |
| late | 69 | 32 | 7.7e-05 | 7.7e-05 | 14 | 1.2e-10 | 4.4e-16 | 6.7e-10 | 1.4e-15 | 8.3e-17 | 3.9e-11 |
| e1 | 161 | 119 | 7.7e-05 | 7.7e-05 | 29 | 1.9e-10 | 1.9e-10 | 5.4e-10 | 1.4e-15 | 9.7e-17 | 7.9e-11 |

85 cases are over 1e-7, all with a slope above topic 04's G_min: True. The largest: leduc+noise:0.1:953+skew:2:122 P1 late 0.044360 against 0.044284; leduc+noise:0.1:953+skew:2:122 P1 e1 0.044472 against 0.044396; leduc+noise:0.1:953+skew:2:122 P1 root 0.057786 against 0.057714.

Those cases again, with topic 04's own LP and less slack in the opponent's equilibrium set:

| Slack | Cases | Slope minus G_min, median | largest | over 1e-7 |
|---|---|---|---|---|
| 1e-09 | 85 | 3.4e-07 | 7.7e-05 | 85 |
| 1e-10 | 85 | 3.4e-08 | 7.7e-06 | 27 |
| 1e-11 | 85 | 3.4e-09 | 3.4e-06 | 11 |

## P2: all at once or in steps?

234 usable root cases, 11 of them straight lines. s = first bend / p*; h = height at p* over dv; h' = (h - p*) / (1 - p*).

| Cases | Number | Median s | 10% to 90% | Median h | Median h' | Median p* | Median first bend | Median last bend | Bends, median and most |
|---|---|---|---|---|---|---|---|---|---|
| **without straight lines** | 223 | **0.280** (0.20 to 0.39) | 0.01 to 1.00 | 0.795 (0.77 to 0.83) | 0.478 (0.43 to 0.55) | 0.49 | 0.100 | 0.60 | 4, 498 |
| with them | 234 | **0.306** (0.20 to 0.45) | 0.01 to 1.00 | 0.808 (0.78 to 0.84) |  | 0.51 | 0.111 | 0.57 | 4, 498 |

| Family | Cases | Median s | h | h' | p* | First bend | Last bend | Bends | One bend only |
|---|---|---|---|---|---|---|---|---|---|
| duel | 47 | 0.50 | 0.95 | 0.92 | 0.30 | 0.060 | 0.34 | 5 | 14.9% |
| goofspiel | 3 | 0.26 | 0.71 | 0.55 | 0.35 | 0.092 | 0.67 | 4 | 33.3% |
| kuhn | 36 | 0.44 | 0.84 | 0.58 | 0.57 | 0.289 | 0.67 | 3 | 16.7% |
| leduc | 22 | 0.05 | 0.71 | 0.43 | 0.49 | 0.018 | 0.70 | 8 | 18.2% |
| matrix | 19 | 0.65 | 0.89 | 0.72 | 0.51 | 0.347 | 0.60 | 2 | 26.3% |
| ocp | 2 | 0.15 | 0.79 | 0.40 | 0.64 | 0.095 | 0.96 | 18 | 0.0% |
| signal | 94 | 0.14 | 0.73 | 0.33 | 0.53 | 0.062 | 0.60 | 4 | 20.2% |

| Bends | Cases | Median s | h | h' |
|---|---|---|---|---|
| 1 | 42 | 1.00 | 1.00 | 1.00 |
| 2 | 37 | 0.58 | 0.90 | 0.83 |
| 3 to 4 | 45 | 0.26 | 0.78 | 0.43 |
| 5 to 8 | 34 | 0.20 | 0.79 | 0.51 |
| more | 65 | 0.02 | 0.71 | 0.42 |

First bend below 0.01 on 19.3% of cases, below 0.1 on 49.8%. Rank correlations over the bent cases: s with the number of bends -0.76, h' with it -0.31, s with p* 0.04, h' with p* -0.30, s with h' 0.62.

How small a bend counts: the root cases without straight lines again, leaving out bends that change the curve by at most this much.

| Left out | Median s | Median number of bends | One bend only |
|---|---|---|---|
| 1e-9 of the range (as above) | 0.28 | 4 | 18.8% |
| 1e-6 of the range | 0.30 | 3 | 20.2% |
| 0.1% of dv | 0.33 | 3 | 19.7% |
| 1% of dv | 0.46 | 2 | 26.5% |
| 5% of dv | 0.68 | 1 | 52.9% |

Rank correlation with the number of the opponent's sequences: s -0.62, h' -0.44, number of bends 0.63.

## P3: late against early information

| Late case | Usable pairs | Without straight lines | Games | Median difference of s | the same against another game's root | Median s late minus root | Median s: late, root | Rank correlation of s | Median difference of h; against another game | of h'; against another game | Median h': late, root | Bends: late, root | p*: late, root |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **latest reveal in the last third** | 32 | 32 | 29 | **0.057** (0.03 to 0.17) | 0.190 | +0.054 | 0.15, 0.01 | 0.76 | 0.086, 0.164 | 0.271, 0.360 | 0.70, 0.41 | 26, 58 | 0.17, 0.49 |
| beyond two thirds only | 25 | 25 | 23 | **0.051** (0.03 to 0.08) | 0.076 | +0.039 | 0.06, 0.01 | 0.71 | 0.089, 0.128 | 0.277, 0.332 | 0.65, 0.35 | 29, 88 | 0.13, 0.49 |
| last decision (e1) | 119 | 117 | 81 | **0.057** (0.03 to 0.09) | 0.334 | +0.036 | 0.27, 0.13 | 0.78 | 0.080, 0.163 | 0.181, 0.294 | 0.66, 0.44 | 3, 8 | 0.41, 0.51 |

Is that the same shape, or is s near 0 both times?

| Late case | Pairs | Both s below 0.1 | Pairs with s at the root of 0.1 or more, and median difference there | Difference over 0.15 | over 0.3 | h' late minus root, median | h' higher when late |
|---|---|---|---|---|---|---|---|
| latest reveal in the last third | 32 | 50.0% | 10, 0.20 | 34.4% | 28.1% | +0.27 (0.18 to 0.40) | 93.8% |
| last decision (e1) | 117 | 34.2% | 67, 0.13 | 32.5% | 21.4% | +0.17 (0.14 to 0.22) | 86.3% |

What a chance p of a leak already gives, as a share of what seeing it always gives (medians, without straight lines; a straight line would give p). Matched pairs only in the second half.

| Shown | Curves | p = 0.01 | p = 0.05 | p = 0.1 | p = 0.25 | p = 0.5 | Flat at the end |
|---|---|---|---|---|---|---|---|
| root | 223 | 0.02 | 0.10 | 0.19 | 0.43 | 0.70 | 49.3% |
| latest reveal in the last third | 32 | 0.06 | 0.27 | 0.51 | 0.87 | 1.00 | 100.0% |
| root of the same 32 games and players | 32 | 0.02 | 0.10 | 0.19 | 0.42 | 0.70 | 31.2% |
| last decision (e1) | 117 | 0.02 | 0.12 | 0.22 | 0.50 | 0.84 | 56.4% |
| root of the same 117 games and players | 117 | 0.02 | 0.10 | 0.19 | 0.43 | 0.70 | 37.6% |

## P4: is the opponent's G a ceiling on the loss of determinized play?

**New games:** 413 games, 826 pairs, 313 with a loss above 1e-6; 12 break the ceiling, **3.8%** (1.9 to 6.2%) of those with a loss.

| Family | Games | Pairs | Loss above 1e-6 | Break the ceiling | Largest loss over the opponent's G | Median of it | Loss, median | Loss over the player's own G: over 1 |
|---|---|---|---|---|---|---|---|---|
| duel | 57 | 114 | 8 | 0 | 0.33 | 0.05 | 4.9e-03 | 37.5% |
| goofspiel | 29 | 58 | 11 | 11 | no G | no G | 5.6e-03 | 100.0% |
| kuhn | 92 | 184 | 94 | 0 | 0.64 | 0.19 | 6.8e-03 | 1.1% |
| leduc | 92 | 184 | 101 | 0 | 0.46 | 0.07 | 2.5e-03 | 1.0% |
| liars-dice | 17 | 34 | 1 | 0 | 0.56 | 0.56 | 1.2e-02 | 0.0% |
| matrix | 34 | 68 | 5 | 1 | no G | 0.22 | 1.1e-02 | 80.0% |
| ocp | 12 | 24 | 22 | 0 | 0.26 | 0.11 | 6.7e-03 | 0.0% |
| signal | 80 | 160 | 71 | 0 | 0.75 | 0.09 | 5.4e-03 | 1.4% |
| all | 413 | 826 | 313 | 12 | no G | 0.11 | 4.2e-03 | 6.7% |

| Breaks | Player | Loss | Opponent's G | Own G | Equilibrium, ties | Variants that break |
|---|---|---|---|---|---|---|
| goofspiel:3+skew:0.5:4621+dup:2:0.5:4011 | 2 | 0.125 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3+reveal:0.5+reveal:0.3 | 2 | 0.0875 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:payoff=points+drop:0.25:4613 | 2 | 0.08333 | 0 | 0 | star, first | 8 of 8 |
| goofspiel:3:info=winners+drop:0.25:1658 | 2 | 0.08333 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:order=random+skew:0.5:8277 | 2 | 0.04655 | 0 | 0 | star_int, uniform | 7 of 8 |
| goofspiel:3+mistake:15:1:8384 | 2 | 0.005556 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:info=winners:payoff=points+mistake:30:0.5:3163 | 2 | 0.003333 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:info=winners+mistake:30:1:7636 | 2 | 0.003333 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:info=winners+mistake:100:1:2350+drop:0.5:1762 | 2 | 0.001667 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3:info=winners:payoff=points+mistake:30:0.5:6824+mistake:100:0.25:1410 | 2 | 0.001 | 0 | 0 | star_int, first | 4 of 8 |
| goofspiel:3+mistake:100:1:9115+mistake:100:1:6816 | 2 | 0.0005 | 0 | 0 | star_int, first | 4 of 8 |
| matrix:seed=3622+mistake:100:0.5:7290 | 2 | 1.227e-06 | 2.776e-19 | 0.004224 | star, uniform_1e-5 | 2 of 8 |

The parts, loss = (v - V) + F - D, V the value when both see everything, F fusion, D the opponent's gift (6608 losses): off by at most 2.2e-16. v - V exceeds the opponent's G by at most 1.4e-16, the loss exceeds G + F by at most 1.4e-16. Among the 313 pairs with a loss: F <= D, where the ceiling G is proved, on 24.3%; F = 0 on 10.5%; loss over G + F, median 0.07, largest 1.00; loss over F, median 0.23.

**Topic 04's games:** 136 games, 272 pairs, 118 with a loss above 1e-6; 0 break the ceiling, **0.0%** (0.0 to 0.0%) of those with a loss.

| Family | Games | Pairs | Loss above 1e-6 | Break the ceiling | Largest loss over the opponent's G | Median of it | Loss, median | Loss over the player's own G: over 1 |
|---|---|---|---|---|---|---|---|---|
| duel | 31 | 62 | 5 | 0 | 0.29 | 0.03 | 2.1e-03 | 20.0% |
| goofspiel | 3 | 6 | 2 | 0 | 0.33 | 0.17 | 8.3e-02 | 100.0% |
| kuhn | 18 | 36 | 17 | 0 | 0.59 | 0.26 | 1.9e-02 | 11.8% |
| leduc | 11 | 22 | 16 | 0 | 0.09 | 0.06 | 1.9e-03 | 0.0% |
| liars-dice | 2 | 4 | 0 | 0 |  |  |  |  |
| matrix | 19 | 38 | 2 | 0 | 0.39 | 0.21 | 6.1e-02 | 100.0% |
| ocp | 1 | 2 | 2 | 0 | 0.13 | 0.13 | 1.1e-02 | 0.0% |
| signal | 51 | 102 | 74 | 0 | 0.39 | 0.10 | 4.3e-03 | 0.0% |
| all | 136 | 272 | 118 | 0 | 0.59 | 0.09 | 4.2e-03 | 5.9% |

The parts, loss = (v - V) + F - D, V the value when both see everything, F fusion, D the opponent's gift (2176 losses): off by at most 1.5e-16. v - V exceeds the opponent's G by at most 0.0e+00, the loss exceeds G + F by at most -9.2e-04. Among the 118 pairs with a loss: F <= D, where the ceiling G is proved, on 23.7%; F = 0 on 19.5%; loss over G + F, median 0.07, largest 0.59; loss over F, median 0.27.
