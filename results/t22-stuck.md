# Topic 22's exact finish on topic 17's 29 stuck games

Built by `experiments/t22_stuck.py table` from `t22-stuck.csv.gz` and `t22-stuck-short.csv.gz`.

Checks: 174 of 174 readings come from runs equal to topic 17's at every shared checkpoint (19 or more a run). The full linear program's NashConv is at most 1.2e-14 of the range; one solve takes 0.01 s in the median and 0.3 at most. The counts at 1e-13 are the same.

## Games solved (two of three copies at or below 1e-12 of the range)

| Iterations | Games | n | Loop, 5 rounds | Loop, 10 rounds | First solve | One-sided | One-sided, 1000 iterates | Nearest point | Nearest, loop's set | UCF itself |
|---|---|---|---|---|---|---|---|---|---|---|
| 5,000 | All | 29 | 27 | 29 | 11 | 15 | 21 | 6 | 7 | 0 |
| 5,000 | Unsolved at 500,000 | 15 | 15 | 15 | 5 | 6 | 10 | 2 | 2 | 0 |
| 5,000 | Solved by 500,000 | 14 | 12 | 14 | 6 | 9 | 11 | 4 | 5 | 0 |
| 5,000 | duel | 19 | 19 | 19 | 10 | 11 | 16 | 5 | 5 | 0 |
| 5,000 | leduc | 5 | 5 | 5 | 1 | 2 | 3 | 0 | 1 | 0 |
| 5,000 | signal | 5 | 3 | 5 | 0 | 2 | 2 | 1 | 1 | 0 |
| 5,000 | *Single copies* | 87 | 79 | 86 | 37 | 47 | 61 | 20 | 22 | 1 |
| 50,000 | All | 29 | 26 | 29 | 16 | 21 | 26 | 12 | 12 | 0 |
| 50,000 | Unsolved at 500,000 | 15 | 14 | 15 | 8 | 10 | 12 | 4 | 5 | 0 |
| 50,000 | Solved by 500,000 | 14 | 12 | 14 | 8 | 11 | 14 | 8 | 7 | 0 |
| 50,000 | duel | 19 | 19 | 19 | 14 | 15 | 17 | 9 | 8 | 0 |
| 50,000 | leduc | 5 | 5 | 5 | 1 | 3 | 5 | 2 | 2 | 0 |
| 50,000 | signal | 5 | 2 | 5 | 1 | 3 | 4 | 1 | 2 | 0 |
| 50,000 | *Single copies* | 87 | 77 | 86 | 50 | 68 | 79 | 36 | 41 | 2 |

Both sets hold an equilibrium strategy at 5,000 and at 50,000: 43 copies; only at 50,000: 25; only at 5,000: 4; at neither: 15.

## What the short sets lack

A side is one player's set in one reading. *Loss*: what the player loses when held to the set, over the range. *Missing*: outside actions that repair it, none of which can be left out.

| Iterations | Short sides | One missing | Two to five | More | None played in 100 iterates | None played in 1000 | Set of all played in 1000 holds | Median loss | Largest | UCF's NashConv over the loss, median |
|---|---|---|---|---|---|---|---|---|---|---|
| 5,000 | 42 | 31 | 8 | 3 | 36 | 21 | 16 | 3.8e-09 | 2.7e-07 | 88 |
| 50,000 | 19 | 15 | 1 | 3 | 13 | 7 | 11 | 7.3e-10 | 5.1e-09 | 16 |

| Game | Iterations | Copies short | Player | Missing | Loss | UCF's NashConv | Own reach there | Probability it needs | Probability in the last 1000 iterates |
|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=3402` | 5,000 | 3 | 1 | 1 | 9e-12 | 3e-08 to 3e-07 | 0.73 | 2e-06 | 0e+00 to 8e-06 |
| `signal:seed=3402` | 50,000 | 3 | 1 | 1 | 9e-12 | 1e-09 to 4e-09 | 0.73 | 2e-06 | 0e+00 |
| `signal:seed=3066+noise:0.03:8102` | 5,000 | 2 | 1 | 1 | 1e-08 | 2e-07 | 0.89 | 2e-05 | 0e+00 |
| `duel:seed=9347` | 5,000 | 3 | 1 | 20 to 25 | 6e-10 to 9e-10 | 5e-09 to 1e-08 | 0.0039 to 0.0046 | 8e-03 to 8e-01 | 8e-03 to 3e-01 |
| `duel:seed=9347` | 50,000 | 3 | 1 | 22 to 26 | 7e-10 to 9e-10 | 6e-10 to 8e-10 | 0.0041 to 0.0042 | 3e-01 | 2e-01 to 3e-01 |
| `leduc:bets=2-2+mistake:15:0.5:8216` | 5,000 | 1 | 2 | 1 | 3e-09 | 3e-07 | 0.3 | 1e-04 | 0e+00 |
| `leduc:bets=2-2+mistake:15:0.5:8216` | 50,000 | 2 | 2 | 1 | 3e-09 | 1e-09 to 5e-08 | 0.3 | 1e-04 | 1e-04 |
| `duel:seed=3447` | 5,000 | 3 | 2 | 3 to 4 | 1e-09 to 3e-09 | 7e-08 to 1e-07 | 0.011 to 0.012 | 1e-01 | 6e-08 to 2e-02 |
| `duel:seed=3447` | 50,000 | 2 | 2 | 1 to 2 | 4e-10 to 6e-10 | 2e-09 to 5e-09 | 0.01 | 1e-01 | 1e-07 to 8e-06 |
| `leduc:bets=2-2+mistake:30:0.25:6046` | 5,000 | 3 | 2 | 1 | 1e-09 | 8e-08 to 3e-07 | 0.3 | 1e-04 | 0e+00 to 3e-04 |
| `leduc:bets=2-2+mistake:30:0.25:6046` | 50,000 | 2 | 2 | 1 | 1e-09 | 2e-08 to 3e-08 | 0.3 | 1e-04 | 1e-04 |
| `signal:seed=4448` | 5,000 | 3 | 1 | 2 to 5 | 1e-08 to 3e-07 | 2e-06 to 3e-06 | 0.014 to 0.7 | 4e-03 to 1e+00 | 0e+00 to 4e-05 |
| `signal:seed=4448` | 5,000 | 1 | 2 | 1 | 4e-08 | 2e-06 | 0.015 | 1e+00 | 1e-01 |
| `leduc:ranks=4:cap=1+skew:1:2880` | 5,000 | 2 | 1 | 1 | 4e-11 | 6e-08 to 1e-07 | 0.17 | 4e-04 | 0e+00 to 2e-09 |
| `duel:seed=5787+mistake:100:0.5:6256` | 5,000 | 3 | 2 | 1 | 1e-09 | 2e-06 | 0.37 | 5e-01 | 0e+00 |
| `duel:seed=5787+mistake:100:0.5:6256` | 50,000 | 3 | 1 | 1 | 4e-10 | 3e-07 to 4e-07 | 0.21 | 2e-01 | 0e+00 to 7e-06 |
| `leduc:bets=2-2+noise:0.03:8029` | 5,000 | 1 | 1 | 1 | 4e-08 | 9e-07 | 0.5 | 2e-04 | 0e+00 |
| `duel:seed=6204` | 5,000 | 2 | 1 | 1 | 2e-09 | 9e-07 to 1e-06 | 0.24 | 6e-03 | 4e-04 to 5e-04 |
| `duel:seed=1346` | 5,000 | 2 | 1 | 1 | 5e-09 to 2e-08 | 7e-07 to 1e-06 | 0.98 to 0.99 | 1e-02 to 3e-02 | 1e-04 to 2e-03 |
| `duel:seed=1346` | 50,000 | 2 | 1 | 1 | 5e-09 | 3e-08 to 7e-08 | 0.99 | 1e-02 | 0e+00 |
| `duel:seed=5910` | 5,000 | 2 | 1 | 1 | 2e-09 to 4e-08 | 6e-07 to 9e-07 | 1 | 2e-04 | 0e+00 to 1e-04 |
| `leduc:cap=1+mistake:15:1:1876` | 5,000 | 3 | 2 | 1 | 3e-08 | 6e-07 to 2e-06 | 0.0064 to 0.0065 | 6e-03 | 0e+00 |
| `duel:seed=7969` | 5,000 | 3 | 1 | 1 to 2 | 3e-08 to 7e-08 | 5e-07 to 1e-06 | 1 | 1e-02 to 2e-02 | 9e-06 to 3e-03 |
| `duel:seed=7969` | 5,000 | 1 | 2 | 1 | 2e-08 | 5e-07 | 0.38 | 6e-02 | 1e-02 |
| `signal:seed=1777+skew:2:8787` | 5,000 | 1 | 2 | 1 | 5e-09 | 2e-06 | 0.84 | 1e-05 | 2e-05 |
| `signal:seed=1777+skew:2:8787` | 50,000 | 2 | 2 | 1 | 5e-09 | 1e-07 to 2e-07 | 0.84 | 1e-05 | 2e-05 |
| `duel:seed=5067` | 5,000 | 3 | 2 | 1 | 6e-09 | 7e-07 | 1 | 5e-03 | 0e+00 |

## Unplayed actions with a gap of zero in the full program's solution

| Games | n | Both players | One | Neither |
|---|---|---|---|---|
| One-sided solves exact at 5,000 | 15 | 8 | 0 | 7 |
| Not exact | 14 | 9 | 4 | 1 |
