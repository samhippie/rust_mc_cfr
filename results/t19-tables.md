# Topic 19: tables

Built by `analysis/t19_tables.py` from `results/t19-*.csv.gz`. Copy 2 is the game with its payoffs times 1.0000000001.

## Plain `pdcfr+` on the runs that never settle

S at the recorded cycling infoset (in units of payoff), its share at the passes it is played, between passes 100,000 and 1,000,000. Growth ratio: (S at 1,000,000 less S at 500,000) over (S at 200,000 less S at 100,000): 5 for a sum that grows steadily, 0.2 for one that closes in on a limit as 1/T. P4b's `share x T constant` is within 20%. A dash: the action did not flicker there.

| Game | Copy | Last support change | S, 100k | S, 1M | Change | Growth ratio | Share, 100k | Share, 1M | Share x T, 100k | 1M | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=63` | 1 | 999,999 | 0.17706 | 0.17724 | 0.10% | 0.21 | 2.2e-04 | 2.2e-05 | 21.9 | 22.5 | 1.03 |
| `signal:seed=63` | 2 | 999,999 | 0.17675 | 0.17693 | 0.10% | 0.20 | 2.4e-04 | 2.4e-05 | 23.7 | 23.5 | 0.99 |
| `signal:seed=44` | 1 | 999,999 | 0.34195 | 0.34279 | 0.24% | 0.21 | 4.0e-04 | 4.2e-05 | 39.9 | 41.6 | 1.04 |
| `signal:seed=44` | 2 | 999,999 | 0.34195 | 0.34279 | 0.24% | 0.21 | 4.0e-04 | 4.2e-05 | 39.9 | 41.6 | 1.04 |
| `signal:seed=9` | 1 | 1,121,656 | 0.17640 | 0.17661 | 0.12% | 4.47 | 8.7e-05 | 8.6e-05 | 8.7 | 86.3 | 9.96 |
| `signal:seed=9` | 2 | 911,244 | 0.17742 | 0.17761 | 0.11% | 3.88 | 8.6e-05 | – | 8.6 | – | – |
| `signal:seed=19` | 1 | 999,999 | 0.23585 | 0.35217 | 49.32% | 3.96 | 5.6e-04 | 8.0e-04 | 55.6 | 798.5 | 14.37 |
| `signal:seed=19` | 2 | 999,999 | 0.23111 | 0.34925 | 51.12% | 3.91 | 5.7e-04 | 8.2e-04 | 57.0 | 822.3 | 14.43 |
| `leduc:bets=2-2` | 1 | 999,999 | 0.18777 | 0.19951 | 6.25% | 1.42 | – | 4.5e-04 | – | 451.5 | – |
| `leduc:bets=2-2` | 2 | 999,999 | 0.18824 | 0.19998 | 6.23% | 1.39 | – | 3.9e-04 | – | 392.5 | – |
| `leduc+noise:0.1:953+skew:2:122` | 1 | 999,997 | 0.66432 | 0.69134 | 4.07% | 2.59 | 5.7e-04 | – | 57.4 | – | – |
| `leduc+noise:0.1:953+skew:2:122` | 2 | 999,999 | 0.68581 | 0.71519 | 4.28% | 2.13 | 6.7e-04 | – | 66.9 | – | – |

Copy 1: S moves by under 1% on signal:seed=63, signal:seed=44, signal:seed=9; share x T is constant within 20% on signal:seed=63, signal:seed=44; the growth ratio is below 1 on signal:seed=63, signal:seed=44.

Copy 2: S moves by under 1% on signal:seed=63, signal:seed=44, signal:seed=9; share x T is constant within 20% on signal:seed=63, signal:seed=44; the growth ratio is below 1 on signal:seed=63, signal:seed=44.

### h max along the runs

Closed form at the midpoint of two consecutive iterates. Union: every action either plays. Core: without the actions that flicker. Without: without the recorded cycling action only.

| Game | Copy | Support | 10,000 | 31,623 | 100,000 | 316,228 | 500,000 | 1,000,000 | 100k to 1M |
|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=63` | 1 | union | 0.9398 | 0.8279 | 0.7589 | 0.7584 | 0.7583 | 0.7582 | -0.10% |
| `signal:seed=63` | 1 | core | 0.6617 | 0.6622 | 0.6653 | 0.6653 | 0.6653 | 0.6653 | -0.00% |
| `signal:seed=63` | 1 | without | 0.9398 | 0.8279 | 0.6653 | 0.6653 | 0.6653 | 0.6653 | -0.00% |
| `signal:seed=63` | 2 | union | 0.9320 | 0.8220 | 0.7582 | 0.7576 | 0.7575 | 0.7574 | -0.11% |
| `signal:seed=63` | 2 | core | 0.6623 | 0.6632 | 0.6652 | 0.6652 | 0.6652 | 0.6652 | -0.00% |
| `signal:seed=63` | 2 | without | 0.9320 | 0.8220 | 0.6652 | 0.6652 | 0.6652 | 0.6652 | -0.00% |
| `signal:seed=44` | 1 | union | 0.6772 | 0.6725 | 0.6707 | 0.6701 | 0.6700 | 0.6699 | -0.12% |
| `signal:seed=44` | 1 | core | 0.5825 | 0.5813 | 0.5807 | 0.5806 | 0.5805 | 0.5805 | -0.04% |
| `signal:seed=44` | 1 | without | 0.6154 | 0.6126 | 0.6115 | 0.6111 | 0.6111 | 0.6110 | -0.08% |
| `signal:seed=44` | 2 | union | 0.6772 | 0.6725 | 0.6707 | 0.6701 | 0.6700 | 0.6699 | -0.12% |
| `signal:seed=44` | 2 | core | 0.5825 | 0.5813 | 0.5807 | 0.5806 | 0.5805 | 0.5805 | -0.04% |
| `signal:seed=44` | 2 | without | 0.6154 | 0.6126 | 0.6115 | 0.6111 | 0.6111 | 0.6110 | -0.08% |
| `signal:seed=9` | 1 | union | 1.0008 | 0.6747 | 0.6701 | 0.6687 | 0.6680 | 0.6669 | -0.49% |
| `signal:seed=9` | 1 | core | 0.6621 | 0.6601 | 0.6633 | 0.6616 | 0.6610 | 0.6605 | -0.42% |
| `signal:seed=9` | 1 | without | 1.0008 | 0.6690 | 0.6633 | 0.6616 | 0.6610 | 0.6605 | -0.42% |
| `signal:seed=9` | 2 | union | 1.0030 | 0.6742 | 0.6697 | 0.6683 | 0.6676 | 0.6666 | -0.46% |
| `signal:seed=9` | 2 | core | 0.6626 | 0.6604 | 0.6634 | 0.6618 | 0.6612 | 0.6666 | 0.49% |
| `signal:seed=9` | 2 | without | 1.0030 | 0.6689 | 0.6634 | 0.6618 | 0.6612 | 0.6608 | -0.39% |
| `signal:seed=19` | 1 | union | 1.1609 | 2.0078 | 1.4210 | 1.2284 | 1.1312 | 0.9661 | -32.01% |
| `signal:seed=19` | 1 | core | 0.5311 | 0.6267 | 0.6039 | 0.6071 | 0.6054 | 0.6020 | -0.31% |
| `signal:seed=19` | 1 | without | 1.1609 | 1.5785 | 0.9897 | 0.8519 | 0.7887 | 0.6917 | -30.11% |
| `signal:seed=19` | 2 | union | 1.5454 | 1.2189 | 1.4336 | 1.2372 | 1.1381 | 0.6927 | -51.68% |
| `signal:seed=19` | 2 | core | 0.5301 | 0.6265 | 0.6036 | 0.6072 | 0.6054 | 0.6020 | -0.27% |
| `signal:seed=19` | 2 | without | 1.5454 | 1.2189 | 0.9920 | 0.8537 | 0.7902 | 0.6927 | -30.16% |
| `leduc:bets=2-2` | 1 | union | 0.6571 | 0.6472 | 0.6457 | 0.7291 | 0.7238 | 0.7154 | 10.80% |
| `leduc:bets=2-2` | 1 | core | 0.6571 | 0.6472 | 0.6457 | 0.6450 | 0.6449 | 0.6448 | -0.14% |
| `leduc:bets=2-2` | 1 | without | 0.6571 | 0.6472 | 0.6457 | 0.6450 | 0.6449 | 0.6448 | -0.14% |
| `leduc:bets=2-2` | 2 | union | 0.6584 | 0.6476 | 0.6451 | 0.6445 | 0.6443 | 0.7154 | 10.89% |
| `leduc:bets=2-2` | 2 | core | 0.6584 | 0.6476 | 0.6451 | 0.6445 | 0.6443 | 0.6441 | -0.15% |
| `leduc:bets=2-2` | 2 | without | 0.6584 | 0.6476 | 0.6451 | 0.6445 | 0.6443 | 0.6441 | -0.15% |
| `leduc+noise:0.1:953+skew:2:122` | 1 | union | 0.7814 | 0.6802 | 0.6685 | 1.5016 | 1.5992 | 1.5720 | 135.16% |
| `leduc+noise:0.1:953+skew:2:122` | 1 | core | 0.6379 | 0.6627 | 0.6625 | 0.6614 | 0.6621 | 0.6603 | -0.34% |
| `leduc+noise:0.1:953+skew:2:122` | 1 | without | 0.7814 | 0.6701 | 0.6634 | 1.5016 | 1.4890 | 1.4639 | 120.66% |
| `leduc+noise:0.1:953+skew:2:122` | 2 | union | 0.7817 | 0.6816 | 0.6750 | 0.6609 | 1.6541 | 0.6593 | -2.32% |
| `leduc+noise:0.1:953+skew:2:122` | 2 | core | 0.6510 | 0.6626 | 0.6640 | 0.6609 | 0.6611 | 0.6593 | -0.70% |
| `leduc+noise:0.1:953+skew:2:122` | 2 | without | 0.7817 | 0.6716 | 0.6664 | 0.6609 | 1.5523 | 0.6593 | -1.05% |

## Where a cycle ends, and where h max crosses 2/3

Before, after: h max (union) at the last reading with the action still swinging and at the first one after.

| Game | Copy | Cycling action's last change | Run settles | h max crosses 2/3 | Off by | h before | h after | h at the end |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | 1 | 1,119,935 | 1,121,656 | 1,123,372 | 0.31% | 0.66692 | 0.66683 | 0.66665 |
| `signal:seed=9` | 2 | 909,695 | 911,244 | 912,691 | 0.33% | 0.66694 | 0.66694 | 0.66665 |
| `signal:seed=890+skew:1:891` | 1 | 67,816 | 67,816 | 67,832 | 0.02% | 0.68951 | 0.66208 | 0.66205 |
| `signal:seed=890+skew:1:891` | 2 | 65,089 | 65,089 | 65,101 | 0.02% | 0.69119 | 0.66172 | 0.66208 |

## Is the cycling action free at the equilibrium? (P4d)

Least and greatest realisation probability of the action over all equilibria of its player (two linear programs, value slack 1e-11 of the range, and 1e-10). An isolated value's bounds open tenfold with the slack; a family's do not.

| Game | Action | Least | Greatest | Greatest at 1e-10 | Family | Its infoset's own reach |
|---|---|---|---|---|---|---|
| `signal:seed=63` | P2I499a1 | 0 | 0.00153637 | 0.00153651 | yes | 0.2702 to 0.2702 |
| `signal:seed=44` | P1I104a1 | 0 | 0.0192386 | 0.0192389 | yes | 0.6365 to 0.8691 |
| `signal:seed=44` | P1I102a1 (another that flickers at the end) | 0 | 0.0192386 | 0.0192389 | yes | 0.6365 to 0.8691 |
| `signal:seed=9` | P2I476a2 | 2.24815e-05 | 2.2742e-05 | 2.37038e-05 | no | 0.5245 to 0.5245 |
| `signal:seed=19` | P2I454a1 | 0 | 1.04447e-06 | 1.04447e-05 | no | 0.7644 to 0.7644 |
| `signal:seed=19` | P1I485a2 (another that flickers at the end) | 0.000512525 | 0.000512531 | 0.000512566 | no | 0.9948 to 0.9948 |
| `signal:seed=19` | P1I698a0 (another that flickers at the end) | 0 | 1.54785e-07 | 1.54785e-06 | no | 0.0000 to 0.0000 |
| `leduc:bets=2-2` | P2I19a2 | 4.27458e-05 | 4.28602e-05 | 4.3091e-05 | no | 0.3006 to 0.3006 |
| `leduc+noise:0.1:953+skew:2:122` | P2I151a2 | 0 | 6.72082e-06 | 6.72083e-05 | no | 1.0000 to 1.0000 |
| `leduc+noise:0.1:953+skew:2:122` | P1I190a2 (another that flickers at the end) | 3.28384e-05 | 3.28429e-05 | 3.28608e-05 | no | 1.0000 to 1.0000 |

## The 1/T law

q: the share at the midpoint of the two iterates. Drift: change of q a pass over q squared, measured from the run and predicted from the conservation and the identity's growth at the same pass. If it stays constant, q T tends to 1 / drift (sign aside). NashConv over the range, times T, at the two iterates and at their mean.

| Game | Copy | T | q | q T | 1 / drift predicted | Drift measured | Drift predicted | NC T | NC T, next | NC T, midpoint |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=63` | 1 | 17,784 | 7.571e-04 | 13.463 | 9.354 | -1.12621 | -0.10691 | 1.320 | 2.125 | 7.3e-02 |
| `signal:seed=63` | 1 | 56,234 | 2.007e-04 | 11.289 | 10.615 | 2.88731 | -0.09421 | 2.369 | 3.174 | 9.6e-02 |
| `signal:seed=63` | 1 | 100,000 | 1.086e-04 | 10.864 | 11.091 | 1.68501 | -0.09016 | 0.150 | 0.334 | 1.8e-02 |
| `signal:seed=63` | 1 | 177,828 | 6.173e-05 | 10.978 | 11.200 | 0.12089 | -0.08928 | 0.153 | 0.331 | 1.4e-03 |
| `signal:seed=63` | 1 | 350,000 | 3.174e-05 | 11.110 | 11.276 | -0.08835 | -0.08868 | 0.155 | 0.335 | 9.6e-06 |
| `signal:seed=63` | 1 | 562,342 | 1.988e-05 | 11.178 | 11.307 | -0.08845 | -0.08844 | 0.156 | 0.337 | 5.0e-06 |
| `signal:seed=63` | 1 | 1,000,000 | 1.124e-05 | 11.239 | 11.329 | -0.08828 | -0.08827 | 0.157 | 0.339 | 2.8e-06 |
| `signal:seed=63` | 2 | 17,783 | 8.069e-04 | 14.349 | 10.202 | -0.80503 | -0.09802 | 1.783 | 1.462 | 1.1e-01 |
| `signal:seed=63` | 2 | 56,235 | 2.110e-04 | 11.865 | 11.659 | 2.17640 | -0.08577 | 2.940 | 2.489 | 5.0e-02 |
| `signal:seed=63` | 2 | 100,001 | 1.179e-04 | 11.791 | 11.537 | 1.15337 | -0.08667 | 0.159 | 0.366 | 1.5e-02 |
| `signal:seed=63` | 2 | 350,001 | 3.350e-05 | 11.724 | 11.760 | -0.08481 | -0.08503 | 0.159 | 0.358 | 9.9e-06 |
| `signal:seed=63` | 2 | 562,341 | 2.088e-05 | 11.744 | 11.795 | -0.08479 | -0.08478 | 0.160 | 0.359 | 5.4e-06 |
| `signal:seed=63` | 2 | 1,000,001 | 1.177e-05 | 11.772 | 11.820 | -0.08461 | -0.08460 | 0.160 | 0.360 | 3.1e-06 |
| `signal:seed=44` | 1 | 17,784 | 9.798e-04 | 17.424 | 20.235 | -0.02269 | -0.04942 | 2.862 | 2.538 | 2.2e-03 |
| `signal:seed=44` | 1 | 56,234 | 3.450e-04 | 19.400 | 20.704 | -0.04840 | -0.04830 | 3.136 | 2.780 | 4.2e-04 |
| `signal:seed=44` | 1 | 100,000 | 1.996e-04 | 19.962 | 20.812 | -0.04811 | -0.04805 | 3.216 | 2.850 | 2.5e-04 |
| `signal:seed=44` | 1 | 177,828 | 1.143e-04 | 20.332 | 20.875 | -0.04794 | -0.04790 | 3.269 | 2.897 | 1.4e-04 |
| `signal:seed=44` | 1 | 350,000 | 5.886e-05 | 20.602 | 20.916 | -0.04783 | -0.04781 | 3.308 | 2.931 | 7.5e-05 |
| `signal:seed=44` | 1 | 562,342 | 3.685e-05 | 20.721 | 20.932 | -0.04778 | -0.04777 | 3.325 | 2.946 | 4.7e-05 |
| `signal:seed=44` | 1 | 1,000,000 | 2.081e-05 | 20.814 | 20.944 | -0.04775 | -0.04775 | 3.339 | 2.958 | 2.7e-05 |
| `signal:seed=44` | 2 | 17,784 | 9.798e-04 | 17.424 | 20.235 | -0.02269 | -0.04942 | 2.862 | 2.538 | 2.2e-03 |
| `signal:seed=44` | 2 | 56,234 | 3.450e-04 | 19.400 | 20.704 | -0.04840 | -0.04830 | 3.136 | 2.780 | 4.2e-04 |
| `signal:seed=44` | 2 | 100,000 | 1.996e-04 | 19.962 | 20.812 | -0.04811 | -0.04805 | 3.216 | 2.850 | 2.5e-04 |
| `signal:seed=44` | 2 | 177,828 | 1.143e-04 | 20.332 | 20.875 | -0.04794 | -0.04790 | 3.269 | 2.897 | 1.4e-04 |
| `signal:seed=44` | 2 | 350,000 | 5.886e-05 | 20.602 | 20.916 | -0.04783 | -0.04781 | 3.308 | 2.931 | 7.5e-05 |
| `signal:seed=44` | 2 | 562,342 | 3.685e-05 | 20.721 | 20.932 | -0.04778 | -0.04777 | 3.325 | 2.946 | 4.7e-05 |
| `signal:seed=44` | 2 | 1,000,000 | 2.081e-05 | 20.814 | 20.944 | -0.04775 | -0.04775 | 3.339 | 2.958 | 2.7e-05 |

From pass 350,000 on, 84 readings: the largest gap between the two drifts is 0.39%. The regret sums R are never clipped at the infoset (largest u-.u- 0).

The identity's terms at the cycling infoset over two passes, divided by the first (r.r):

| Game | T | Sum of r.r | -2 m.r | -2 z-.r | -u-.u- | Growth of R.R |
|---|---|---|---|---|---|---|
| `signal:seed=63` | 100,000 | 6.3e-10 | 1.9996 | -0.8347 | 0.0000 | 2.1650 |
| `signal:seed=63` | 350,000 | 5.4e-11 | 2.0000 | -0.8308 | 0.0000 | 2.1692 |
| `signal:seed=63` | 1,000,000 | 6.7e-12 | 2.0000 | -0.8296 | 0.0000 | 2.1704 |
| `signal:seed=44` | 100,000 | 4.4e-09 | 2.0000 | -0.0898 | 0.0000 | 2.9103 |
| `signal:seed=44` | 350,000 | 3.8e-10 | 2.0000 | -0.0753 | 0.0000 | 2.9247 |
| `signal:seed=44` | 1,000,000 | 4.7e-11 | 2.0000 | -0.0714 | 0.0000 | 2.9286 |

What the regrets conserve: the projections of the player's regret vector (discount divided out) on the moves inside its equilibrium set, since pass 100,000.

| Game | Copy | Moves | Largest change of a projection, over the size of R | Largest projection, over the size of R | Change of R itself, over its size |
|---|---|---|---|---|---|
| `signal:seed=63` | 1 | 73 | 2.6e-13 | 0.189 | 4.4e-04 |
| `signal:seed=63` | 2 | 72 | 2.1e-13 | 0.165 | 4.9e-04 |
| `signal:seed=44` | 1 | 4 | 1.4e-13 | 0.192 | 2.0e-03 |
| `signal:seed=44` | 2 | 4 | 1.5e-13 | 0.200 | 2.0e-03 |

### Random 2 x 3 matrix games

P2 has a line of equilibria; s0 is the point of that line's hull nearest to the origin. Flicker: an action's support status changes on each of the 8 passes after T.

| T | Games | s0 outside the simplex | Flicker | of them with s0 outside | h max above 2/3 | of them flicker | Largest h max of the rest |
|---|---|---|---|---|---|---|---|
| 1,000 | 2000 | 254 | 50 | 48 | 63 | 50 | 3.2858 |
| 3,000 | 2000 | 254 | 40 | 40 | 49 | 40 | 2.3983 |
| 10,000 | 2000 | 254 | 38 | 38 | 40 | 38 | 1.7091 |
| 30,000 | 2000 | 254 | 37 | 37 | 38 | 37 | 1.2715 |
| 100,000 | 2000 | 254 | 34 | 34 | 34 | 34 | 0.6666 |
| 200,000 | 2000 | 254 | 34 | 34 | 35 | 34 | 2.2875 |
| 300,000 | 2000 | 254 | 34 | 34 | 35 | 34 | 2.0551 |

The 34 games that still flicker at 300,000: s0 at the flickering action from -0.161 to -0.020; h max from 0.6682 to 0.7816 with the action and 0.032 to 0.424 without it. Share x T at 300,000 against the formula: within 1% on 23, within 5% on 30; median error 0.5% (1.7% at 100,000). The three furthest, still falling towards it:

| Game | h max | Share x T, 100k | 200k | 300k | Formula | Error |
|---|---|---|---|---|---|---|
| 642 | 0.7816 | 202.04 | 47.16 | 16.56 | 7.22 | 129% |
| 1469 | 0.7816 | 13.27 | 9.99 | 9.24 | 8.02 | 15% |
| 1434 | 0.7732 | 9.56 | 8.57 | 8.29 | 7.77 | 7% |

## The seven at the stall under R/sparse (P1, P1a, P1b)

Last stretch without a restart before the budget (200 passes recorded at most). h max as in t19-ladder (union, core). Swing: variance of the played sums over the stretch in the map's coordinates; unstable: all modes above 2/3; then the two largest shares with their h. Fit: R2 of each pass's regrets from the map; from the strategies, and from R + m without the clipping. Period 2: variance a strict alternation explains.

| Game | Copy | Budget | Passes | NC answer | NC last | h max | core | Unstable modes | Largest | Second | In no mode | Fit | Fit, unclipped | Period 2 | Alternating infosets | Flickering |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | 1 | 20,000 | 200 | 4.4e-07 | 2.8e-04 | 0.960 | 0.659 | 93% | 81% at 0.960 | 12% at 0.680 | 5.1% | 0.954 | 0.506 | 1.000 | 10 of 86 | 2 |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 50,000 | 200 | 3.0e-08 | 2.4e-04 | 0.697 | 0.665 | 98% | 98% at 0.697 | 0% at 0.557 | 1.7% | 1.000 | 0.991 | 1.000 | 8 of 86 | 1 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 20,000 | 200 | 4.4e-07 | 2.9e-04 | 0.959 | 0.659 | 93% | 81% at 0.959 | 12% at 0.680 | 5.1% | 0.954 | 0.504 | 1.000 | 10 of 86 | 2 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 50,000 | 200 | 3.0e-08 | 2.6e-04 | 0.696 | 0.665 | 98% | 98% at 0.696 | 0% at 0.558 | 1.7% | 1.000 | 0.992 | 1.000 | 8 of 86 | 1 |
| `signal:seed=63` | 1 | 20,000 | 200 | 2.4e-07 | 7.5e-05 | 0.864 | 0.664 | 77% | 63% at 0.864 | 20% at 0.659 | 1.3% | 0.991 | 0.788 | 1.000 | 142 of 501 | 3 |
| `signal:seed=63` | 1 | 50,000 | 200 | 5.2e-08 | 5.2e-05 | 0.769 | 0.664 | 88% | 84% at 0.769 | 10% at 0.655 | 0.9% | 0.997 | 0.919 | 1.000 | 139 of 501 | 3 |
| `signal:seed=63` | 2 | 20,000 | 200 | 2.2e-07 | 7.6e-05 | 0.867 | 0.665 | 75% | 64% at 0.867 | 21% at 0.659 | 1.3% | 0.990 | 0.779 | 1.000 | 143 of 501 | 3 |
| `signal:seed=63` | 2 | 50,000 | 200 | 5.6e-08 | 5.4e-05 | 1.779 | 0.665 | 51% | 47% at 1.779 | 12% at 0.655 | 20.9% | 0.661 | -1.539 | 0.915 | 130 of 501 | 4 |
| `signal:seed=5` | 1 | 20,000 | 200 | 1.9e-07 | 2.8e-04 | 0.908 | 0.645 | 99% | 96% at 0.669 | 3% at 0.908 | 0.9% | 0.997 | 0.981 | 1.000 | 69 of 395 | 3 |
| `signal:seed=5` | 1 | 50,000 | 200 | 6.7e-08 | 5.5e-05 | 0.729 | 0.659 | 46% | 53% at 0.657 | 46% at 0.729 | 0.5% | 1.000 | 0.978 | 0.978 | 61 of 395 | 1 |
| `signal:seed=5` | 2 | 20,000 | 200 | 2.0e-07 | 2.7e-04 | 0.904 | 0.653 | 69% | 66% at 0.743 | 14% at 0.556 | 0.9% | 0.955 | 0.914 | 1.000 | 67 of 393 | 3 |
| `signal:seed=5` | 2 | 50,000 | 200 | 6.4e-08 | 6.4e-05 | 0.728 | 0.660 | 45% | 54% at 0.658 | 45% at 0.728 | 0.4% | 1.000 | 0.982 | 1.000 | 67 of 392 | 1 |
| `signal:seed=890+skew:1:891` | 1 | 20,000 | 200 | 3.4e-07 | 1.7e-04 | 0.956 | 0.642 | 86% | 71% at 0.766 | 15% at 0.956 | 2.1% | 0.990 | 0.831 | 1.000 | 181 of 610 | 3 |
| `signal:seed=890+skew:1:891` | 1 | 50,000 | 200 | 2.1e-07 | 1.7e-04 | 0.765 | 0.664 | 24% | 71% at 0.664 | 24% at 0.765 | 1.2% | 0.996 | 0.985 | 1.000 | 180 of 610 | 2 |
| `signal:seed=890+skew:1:891` | 2 | 20,000 | 200 | 3.5e-07 | 2.0e-04 | 0.949 | 0.634 | 80% | 64% at 0.764 | 16% at 0.949 | 1.8% | 0.989 | 0.837 | 1.000 | 182 of 610 | 3 |
| `signal:seed=890+skew:1:891` | 2 | 50,000 | 200 | 2.1e-07 | 9.8e-05 | 0.757 | 0.663 | 48% | 48% at 0.757 | 46% at 0.663 | 1.6% | 0.991 | 0.976 | 1.000 | 181 of 610 | 2 |
| `signal:seed=29` | 1 | 5,000 | 200 | 1.9e-07 | 4.4e-05 | 0.664 | 0.646 | 0% | 83% at 0.664 | 16% at 0.030 | 0.8% | 0.999 | 0.999 | 0.998 | 18 of 233 | 1 |
| `signal:seed=29` | 2 | 5,000 | 200 | 1.9e-07 | 4.4e-05 | 0.664 | 0.646 | 0% | 83% at 0.664 | 16% at 0.030 | 0.8% | 0.999 | 0.999 | 0.998 | 18 of 233 | 1 |
| `signal:seed=43` | 1 | 5,000 | 200 | 1.9e-06 | 7.1e-05 | 0.664 | 0.664 | 0% | 99% at 0.664 | 0% at 0.104 | 1.2% | 1.000 | 1.000 | 1.000 | 25 of 102 | 0 |
| `signal:seed=43` | 2 | 5,000 | 200 | 1.9e-06 | 6.4e-05 | 0.664 | 0.664 | 0% | 99% at 0.664 | 0% at 0.104 | 1.0% | 1.000 | 1.000 | 1.000 | 25 of 102 | 0 |
| `signal:seed=44` | 1 | 5,000 | 200 | 1.2e-06 | 5.1e-04 | 0.666 | 0.666 | 0% | 99% at 0.666 | 0% at 0.038 | 1.0% | 1.000 | 1.000 | 1.000 | 46 of 113 | 0 |
| `signal:seed=44` | 2 | 5,000 | 200 | 1.2e-06 | 5.1e-04 | 0.666 | 0.666 | 0% | 99% at 0.666 | 0% at 0.038 | 1.0% | 1.000 | 1.000 | 1.000 | 46 of 113 | 0 |

Comparison games at the same budgets (they were chosen as solved there):

| Game | Copy | Budget | NC answer | NC last | h max |
|---|---|---|---|---|---|
| `leduc` | 1 | 50,000 | 4.5e-16 | 7.7e-17 | 0.664 |
| `leduc` | 2 | 50,000 | 9.7e-16 | 4.7e-17 | 0.664 |
| `signal:seed=13` | 1 | 50,000 | 9.4e-16 | 9.1e-17 | 0.666 |
| `signal:seed=13` | 2 | 50,000 | 9.3e-16 | 1.2e-17 | 0.666 |
| `signal:seed=554+mistake:30:1:257` | 1 | 50,000 | 9.9e-16 | 8.6e-17 | 0.665 |
| `signal:seed=554+mistake:30:1:257` | 2 | 50,000 | 4.9e-16 | 4.4e-17 | 0.665 |
| `signal:seed=6` | 1 | 50,000 | 8.0e-16 | 3.0e-16 | 0.666 |
| `signal:seed=6` | 2 | 50,000 | 6.8e-16 | 6.4e-16 | 0.666 |
| `signal:seed=18` | 1 | 5,000 | 5.3e-16 | 6.3e-18 | 0.643 |
| `signal:seed=18` | 2 | 5,000 | 5.3e-16 | 1.3e-17 | 0.643 |
| `signal:seed=12` | 1 | 5,000 | -1.4e-34 | -3.5e-34 | 0.000 |
| `signal:seed=12` | 2 | 5,000 | -1.8e-34 | -6.0e-35 | 0.000 |
| `signal:seed=65` | 1 | 5,000 | 9.8e-16 | 3.1e-17 | 0.529 |
| `signal:seed=65` | 2 | 5,000 | 3.5e-16 | 1.1e-17 | 0.504 |

Copy 1: h max above 2/3 on 4 of 7 stall games and 0 of 7 comparison games; between 2/3 and 1 on 4; an unstable mode has the largest share of the swing on 2; a mode with h above 0.65 on 7.

Copy 2: h max above 2/3 on 4 of 7 stall games and 0 of 7 comparison games; between 2/3 and 1 on 3; an unstable mode has the largest share of the swing on 3; a mode with h above 0.65 on 7.

### The swap test

Last iterate, reference: the equilibrium nearest to it. Fault: fall in NashConv when one infoset's row is replaced. Gain: the largest singular value of the infoset's own rows of H (its h if it moved alone). Group: every alternating infoset at once, against 200 random sets of as many played infosets matched on reach. Dead rows: change of NashConv, over the range, from the reference's rows where its own player never goes.

| Game | Copy | Budget | Three largest faults | Group | Group removes | with UCF as reference | Random sets: median, 95% | Answer: group removes | Random sets | Dead rows |
|---|---|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | 1 | 50,000 | P2I34 92% (g 0.70); P2I48 2% (g 0.54); P1I125 2% (g 0.48) | 8 of 68 | 100.0% | 100.0% | 0.0%, 0.0% | 99.9% | 0.1%, 0.1% | 0.0e+00 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 50,000 | P1I4 93% (g 0.69); P2I34 4% (g 0.69); P1I45 1% (g 0.29) | 8 of 69 | 100.0% | 100.0% | 0.0%, 0.0% | 99.9% | 0.0%, 0.1% | 0.0e+00 |
| `signal:seed=63` | 1 | 50,000 | P2I232 35% (g 0.76); P2I182 11% (g 0.57); P2I44 8% (g 0.56) | 139 of 499 | 99.9% | 100.0% | 0.0%, 0.0% | 8.6% | -81.0%, -0.4% | 0.0e+00 |
| `signal:seed=63` | 2 | 50,000 | P2I232 34% (g 0.76); P2I44 11% (g 0.56); P2I182 10% (g 0.57) | 130 of 499 | 96.7% | 96.7% | 1.5%, 2.0% | -526.7% | -942.7%, -164.1% | 0.0e+00 |
| `signal:seed=5` | 1 | 50,000 | P2I258 30% (g 0.50); P2I101 16% (g 0.53); P1I812 9% (g 0.35) | 61 of 394 | 97.9% | 97.9% | 0.0%, 0.0% | 53.0% | -3.7%, -0.3% | 0.0e+00 |
| `signal:seed=5` | 2 | 50,000 | P1I766 19% (g 0.32); P1I552 14% (g 0.38); P2I258 10% (g 0.50) | 67 of 392 | 100.0% | 100.0% | 0.0%, 0.0% | 99.9% | -0.0%, 0.0% | 0.0e+00 |
| `signal:seed=890+skew:1:891` | 1 | 50,000 | P2I118 27% (g 0.59); P1I114 8% (g 0.37); P1I453 8% (g 0.44) | 180 of 610 | 100.0% | 100.0% | -0.0%, 0.0% | 98.4% | -1.3%, -0.0% | 0.0e+00 |
| `signal:seed=890+skew:1:891` | 2 | 50,000 | P1I550 14% (g 0.70); P1I774 11% (g 0.52); P2I182 9% (g 0.47) | 181 of 610 | 100.0% | 100.0% | 0.0%, 0.0% | 99.8% | -0.0%, 0.0% | 0.0e+00 |
| `signal:seed=29` | 1 | 5,000 | P2I1 50% (g 0.62); P1I365 12% (g 0.59); P1I2 9% (g 0.44) | 18 of 233 | 100.0% | 100.0% | 0.0%, 0.0% | 100.0% | -0.0%, -0.0% | 0.0e+00 |
| `signal:seed=29` | 2 | 5,000 | P2I1 50% (g 0.62); P1I365 12% (g 0.59); P1I2 9% (g 0.44) | 18 of 233 | 100.0% | 100.0% | 0.0%, 0.0% | 100.0% | -0.0%, 0.0% | 0.0e+00 |
| `signal:seed=43` | 1 | 5,000 | P1I92 40% (g 0.64); P2I69 30% (g 0.64); P2I19 4% (g 0.55) | 25 of 102 | 100.0% | 100.0% | 0.0%, 0.0% | 100.0% | 0.0%, 0.0% | 0.0e+00 |
| `signal:seed=43` | 2 | 5,000 | P1I92 40% (g 0.64); P2I69 30% (g 0.64); P2I19 4% (g 0.55) | 25 of 102 | 100.0% | 100.0% | 0.0%, 0.0% | 100.0% | 0.0%, 0.0% | 0.0e+00 |
| `signal:seed=44` | 1 | 5,000 | P2I1 31% (g 0.54); P1I102 16% (g 0.33); P1I0 13% (g 0.41) | 46 of 113 | 100.0% | 100.0% | 0.0%, 0.0% | 99.8% | 0.1%, 0.1% | 0.0e+00 |
| `signal:seed=44` | 2 | 5,000 | P2I1 31% (g 0.54); P1I102 16% (g 0.33); P1I0 13% (g 0.41) | 46 of 113 | 100.0% | 100.0% | 0.0%, 0.0% | 99.8% | 0.1%, 0.1% | 0.0e+00 |

Copy 1: the infoset most at fault alternates on 7 of 7, and its gain lies between 0.6 and 1.1 on 4 (0.70, 0.76, 0.50, 0.59, 0.62, 0.64, 0.54). 
Copy 2: the infoset most at fault alternates on 7 of 7, and its gain lies between 0.6 and 1.1 on 5 (0.69, 0.76, 0.32, 0.70, 0.62, 0.64, 0.54). 

## The dose ladder (P2, P2a, P2b)

log10 of the better of the answer's and the last iterate's NashConv over the range (bold: within two orders of the floor, 2e-13), with h max (union) below. Edge: 2 / (1 + 2 theta).

| Game | Copy | Budget | 0.5 (edge 1.000) | 0.6 (edge 0.909) | 0.7 (edge 0.833) | 0.8 (edge 0.769) | 0.9 (edge 0.714) | 1 (edge 0.667) |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=29` | 1 | 5,000 | **-16.8**<br>0.950 | **-15.8**<br>0.909 | **-14.9**<br>0.833 | **-16.1**<br>0.773* | **-15.7**<br>0.714 | -6.7<br>0.664 |
| `signal:seed=29` | 2 | 5,000 | **-16.9**<br>0.950 | **-16.5**<br>0.909 | **-14.9**<br>0.833 | **-15.8**<br>0.773* | **-15.7**<br>0.714 | -6.7<br>0.664 |
| `signal:seed=43` | 1 | 5,000 | **-16.0**<br>0.995 | **-16.2**<br>0.905 | **-16.0**<br>0.829 | **-16.3**<br>0.766 | **-14.3**<br>0.711 | -5.7<br>0.664 |
| `signal:seed=43` | 2 | 5,000 | **-16.6**<br>0.995 | **-16.9**<br>0.905 | **-16.4**<br>0.829 | **-15.9**<br>0.766 | **-14.3**<br>0.711 | -5.7<br>0.664 |
| `signal:seed=44` | 1 | 5,000 | **-13.8**<br>1.003* | -12.6<br>0.909* | -9.7<br>0.832 | -10.2<br>0.771* | -7.2<br>0.713 | -5.9<br>0.666 |
| `signal:seed=44` | 2 | 5,000 | **-13.8**<br>1.003* | -12.6<br>0.909* | -9.7<br>0.832 | -10.2<br>0.771* | -7.2<br>0.713 | -5.9<br>0.666 |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 20,000 | -6.9<br>1.166* | -6.7<br>1.109* | -6.6<br>1.060* | -6.5<br>1.024* | -6.4<br>0.985* | -6.4<br>0.960* |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 20,000 | -6.9<br>1.172* | -6.7<br>1.114* | -6.6<br>1.063* | -6.5<br>1.023* | -6.4<br>0.990* | -6.4<br>0.959* |
| `signal:seed=63` | 1 | 20,000 | -6.5<br>1.149* | -6.9<br>1.101* | -6.7<br>1.040* | -6.7<br>1.007* | -6.6<br>0.895* | -6.6<br>0.864* |
| `signal:seed=63` | 2 | 20,000 | -7.0<br>2.288* | -7.0<br>1.102* | -6.6<br>1.036* | -6.6<br>1.011* | -6.6<br>0.904* | -6.7<br>0.867* |
| `signal:seed=5` | 1 | 20,000 | -7.1<br>1.123* | -7.1<br>1.048* | -6.9<br>0.980* | -6.9<br>0.956* | -6.9<br>0.928* | -6.7<br>0.908* |
| `signal:seed=5` | 2 | 20,000 | -7.2<br>1.090* | -7.1<br>1.052* | -6.9<br>0.991* | -6.9<br>0.960* | -6.8<br>0.928* | -6.7<br>0.904* |
| `signal:seed=890+skew:1:891` | 1 | 20,000 | -6.4<br>1.225* | -6.5<br>1.134* | -6.5<br>1.083* | -6.5<br>1.034* | -6.5<br>0.982* | -6.5<br>0.956* |
| `signal:seed=890+skew:1:891` | 2 | 20,000 | -6.2<br>1.222* | -6.5<br>1.134* | -6.5<br>1.082* | -6.2<br>1.037* | -6.5<br>0.983* | -6.5<br>0.949* |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 50,000 | **-17.0**<br>0.998 | **-16.8**<br>0.908 | **-17.0**<br>0.832 | -10.9<br>0.768 | -7.6<br>0.721* | -7.5<br>0.697* |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 50,000 | **-16.9**<br>0.998 | **-16.7**<br>0.908 | **-16.3**<br>0.832 | **-16.2**<br>0.768 | -7.6<br>0.722* | -7.5<br>0.696* |
| `signal:seed=63` | 1 | 50,000 | -7.4<br>1.001* | -7.4<br>0.955* | -7.3<br>0.904* | -7.4<br>0.883* | -7.2<br>1.818* | -7.3<br>0.769* |
| `signal:seed=63` | 2 | 50,000 | -8.0<br>0.998 | -7.3<br>0.956* | -7.3<br>0.900* | -7.4<br>0.885* | -7.2<br>0.802* | -7.3<br>1.779* |
| `signal:seed=5` | 1 | 50,000 | **-16.0**<br>0.999 | **-15.6**<br>0.908 | -7.3<br>0.833 | -7.2<br>0.784* | -7.2<br>0.752* | -7.2<br>0.729* |
| `signal:seed=5` | 2 | 50,000 | **-16.6**<br>0.999 | -10.4<br>0.908 | -7.3<br>0.833 | -7.2<br>0.786* | -7.2<br>0.754* | -7.2<br>0.728* |
| `signal:seed=890+skew:1:891` | 1 | 50,000 | -9.3<br>0.991 | -11.3<br>0.903 | -7.1<br>0.828 | -7.0<br>0.824* | -6.8<br>0.785* | -6.7<br>0.765* |
| `signal:seed=890+skew:1:891` | 2 | 50,000 | **-15.3**<br>0.996 | -10.8<br>0.903 | -8.4<br>0.829 | -6.8<br>0.827* | -6.8<br>0.785* | -6.7<br>0.757* |

An asterisk: h max is at or above the edge.

Critical theta: midpoint between the highest solved level below the first unsolved one and that one. Width: levels from the first unsolved one to the first within ten times the NashConv at theta 1 (1: a step between two neighbours). P2a: first level with h max at or above the edge. P2b: 1 / h max - 1/2 from the run at theta 1. P2: 1 / g - 1/2 with g the own gain of the infoset most at fault there.

| Game | Copy | Budget | First unsolved | Critical theta | Width | P2a: first above the edge | P2b: from theta 1 | P2: from the gain |
|---|---|---|---|---|---|---|---|---|
| `signal:seed=29` | 1 | 5,000 | 1 | 0.95 | 1 | 0.8 | 1.01 | 1.12 |
| `signal:seed=29` | 2 | 5,000 | 1 | 0.95 | 1 | 0.8 | 1.01 | 1.12 |
| `signal:seed=43` | 1 | 5,000 | 1 | 0.95 | 1 | none | 1.01 | 1.06 |
| `signal:seed=43` | 2 | 5,000 | 1 | 0.95 | 1 | none | 1.01 | 1.06 |
| `signal:seed=44` | 1 | 5,000 | 0.6 | 0.55 | 5 | 0.5 | 1.00 | 1.33 |
| `signal:seed=44` | 2 | 5,000 | 0.6 | 0.55 | 5 | 0.5 | 1.00 | 1.33 |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.54 | 0.54 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.54 | 0.55 |
| `signal:seed=63` | 1 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.66 | 0.67 |
| `signal:seed=63` | 2 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.65 | 0.66 |
| `signal:seed=5` | 1 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.60 | 1.48 |
| `signal:seed=5` | 2 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.61 | 2.07 |
| `signal:seed=890+skew:1:891` | 1 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.55 | 1.56 |
| `signal:seed=890+skew:1:891` | 2 | 20,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.55 | 1.57 |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 50,000 | 0.8 | 0.75 | 2 | 0.9 | 0.93 | 0.94 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 50,000 | 0.9 | 0.85 | 1 | 0.9 | 0.94 | 0.95 |
| `signal:seed=63` | 1 | 50,000 | 0.5 | below 0.5 | 1 | 0.5 | 0.80 | 0.82 |
| `signal:seed=63` | 2 | 50,000 | 0.5 | below 0.5 | 1 | 0.6 | 0.06 | 0.82 |
| `signal:seed=5` | 1 | 50,000 | 0.7 | 0.65 | 1 | 0.8 | 0.87 | 1.52 |
| `signal:seed=5` | 2 | 50,000 | 0.6 | 0.55 | 2 | 0.8 | 0.87 | 2.66 |
| `signal:seed=890+skew:1:891` | 1 | 50,000 | 0.5 | below 0.5 | 3 | 0.8 | 0.81 | 1.21 |
| `signal:seed=890+skew:1:891` | 2 | 50,000 | 0.6 | 0.55 | 3 | 0.8 | 0.82 | 0.94 |

Half B at 5,000 and the four at 50,000, 14 ladders: P2a within one level on 9 (exact on 2); P2b within 0.1 on 5 (6 if a forecast of at most 0.6 counts where no level solves the game); P2: a step of width 1 or 2 with both sides seen on 8 ladders, critical theta within 0.15 of the gain's on 3.

Half B at 5,000 and the four at 20,000, 14 ladders: P2a within one level on 12 (exact on 8); P2b within 0.1 on 4 (8 if a forecast of at most 0.6 counts where no level solves the game); P2: a step of width 1 or 2 with both sides seen on 4 ladders, critical theta within 0.15 of the gain's on 2.

## Damping by infoset (P3, P3a)

Prediction at 0.5 on the set and 1 elsewhere, from the first pass. log10 of the better NashConv over the range at the budget; bold: solved (2e-13). In brackets: infosets in the set. +n: infosets outside the set that alternate at the end.

| Game | Copy | Budget | Played | None damped | All damped | P3: at fault | P3a: round 1 | Round 2 | Round 3 | Random: median | The five |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | 1 | 50,000 | 68 | -7.5 | **-17.0** | **-16.9** (1) +0 | **-16.7** (8) +0 | – | – | -7.5 | -7.6 -7.6 -7.5 -7.5 -7.5 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 50,000 | 69 | -7.5 | **-16.9** | -7.7 (1) +7 | **-17.0** (8) +0 | – | – | -7.5 | -7.6 -7.6 -7.5 -7.5 -7.5 |
| `signal:seed=63` | 1 | 50,000 | 499 | -7.3 | -7.4 | -7.6 (84) +58 | -7.7 (139) +0 | – | – | -7.2 | -7.3 -7.2 -7.2 -7.2 -7.2 |
| `signal:seed=63` | 2 | 50,000 | 499 | -7.3 | -8.0 | -7.8 (100) +1 | **-15.1** (130) +0 | – | – | -7.2 | -7.3 -7.3 -7.2 -7.2 -7.2 |
| `signal:seed=5` | 1 | 50,000 | 394 | -7.2 | **-16.0** | **-16.3** (41) +0 | **-16.1** (61) +0 | – | – | -7.2 | -7.2 -7.2 -7.2 -7.2 -7.2 |
| `signal:seed=5` | 2 | 50,000 | 392 | -7.2 | **-16.6** | -11.7 (14) +0 | **-16.6** (67) +0 | – | – | -7.2 | -7.2 -7.2 -7.2 -7.2 -7.2 |
| `signal:seed=890+skew:1:891` | 1 | 50,000 | 610 | -6.7 | -9.3 | **-15.8** (81) +0 | **-14.4** (180) +0 | – | – | -6.7 | -6.8 -6.7 -6.7 -6.7 -6.6 |
| `signal:seed=890+skew:1:891` | 2 | 50,000 | 610 | -6.7 | **-15.3** | **-15.5** (60) +0 | **-15.6** (181) +0 | – | – | -6.6 | -6.7 -6.7 -6.6 -6.6 -6.6 |
| `signal:seed=29` | 1 | 5,000 | 233 | -6.7 | **-16.8** | **-17.0** (12) +0 | **-16.5** (18) +0 | – | – | **-15.3** | **-15.7** **-15.6** **-15.3** **-15.2** -9.4 |
| `signal:seed=29` | 2 | 5,000 | 233 | -6.7 | **-16.9** | **-16.8** (12) +0 | **-17.0** (18) +0 | – | – | -10.8 | **-15.5** **-15.4** -10.8 -7.8 -6.6 |
| `signal:seed=43` | 1 | 5,000 | 102 | -5.7 | **-16.0** | **-16.8** (17) +0 | **-16.6** (25) +0 | – | – | -6.0 | -10.2 -6.2 -6.0 -5.8 -5.8 |
| `signal:seed=43` | 2 | 5,000 | 102 | -5.7 | **-16.6** | **-16.3** (17) +0 | **-17.0** (25) +0 | – | – | -5.9 | -12.2 -7.5 -5.9 -5.7 -5.7 |
| `signal:seed=44` | 1 | 5,000 | 113 | -5.9 | **-13.8** | -7.7 (21) +25 | -7.1 (46) +0 | – | – | -8.5 | -10.0 -8.8 -8.5 -7.2 -7.0 |
| `signal:seed=44` | 2 | 5,000 | 113 | -5.9 | **-13.8** | -7.7 (21) +25 | -7.1 (46) +0 | – | – | -7.4 | -9.6 -9.5 -7.4 -7.1 -7.0 |

Copy 1, solved of 7: at fault 5, round one 5, last round 5, median random set 1, all damped 5.

Copy 2, solved of 7: at fault 3, round one 6, last round 6, median random set 0, all damped 6.

## R/sparse to 500,000 (P4)

| Game | Copy | 50k | 70k | 100k | 125k | 150k | 200k | 250k | 300k | 350k | 400k | 450k | 499k | 500k | Restarts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | 1 | -7.5<br>0.697 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -16.6<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -16.7<br>0.666 | -17.0<br>0.666 | 12 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | -7.5<br>0.696 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | -17.0<br>0.666 | 12 |
| `signal:seed=63` | 1 | -7.3<br>0.769 | -7.4<br>0.726 | -7.6<br>0.709 | -8.0<br>0.706 | -8.2<br>0.702 | -8.5<br>0.699 | -8.6<br>0.695 | -8.7<br>0.693 | -8.8<br>0.691 | -9.0<br>0.690 | -9.0<br>0.689 | -9.0<br>0.688 | -9.0<br>0.688 | 19 |
| `signal:seed=63` | 2 | -7.3<br>1.779 | -7.3<br>0.739 | -7.7<br>0.738 | -8.2<br>0.737 | -8.7<br>0.737 | -9.2<br>0.736 | -9.6<br>0.736 | -9.8<br>0.736 | -10.0<br>0.736 | -10.1<br>0.736 | -10.2<br>0.736 | -10.3<br>0.736 | -10.3<br>0.736 | 14 |
| `signal:seed=5` | 1 | -7.2<br>0.729 | -7.2<br>1.340 | -16.1<br>0.666 | -16.8<br>0.666 | -16.2<br>0.666 | -16.0<br>0.666 | -16.2<br>0.666 | -16.0<br>0.666 | -16.8<br>0.666 | -16.0<br>0.666 | -16.0<br>0.666 | -16.0<br>0.666 | -16.4<br>0.666 | 14 |
| `signal:seed=5` | 2 | -7.2<br>0.728 | -7.2<br>0.668 | -16.1<br>0.666 | -16.8<br>0.666 | -16.6<br>0.666 | -16.7<br>0.666 | -16.4<br>0.666 | -16.8<br>0.666 | -16.8<br>0.666 | -16.7<br>0.666 | -16.5<br>0.666 | -16.1<br>0.666 | -16.3<br>0.666 | 14 |

Above: log10 of the better NashConv over the range; below: h max (union).

S at every infoset that flickers at 100,000 or later, in units of the range:

| Game | Copy | Infoset | Last seen flickering | 100k | 200k | 300k | 400k | 500k | Change |
|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=63` | 1 | P2I499 | 500,000 | 0.010883 | 0.011061 | 0.011156 | 0.011204 | 0.011251 | 3.38% |
| `signal:seed=63` | 2 | P2I499 | 500,000 | 0.009901 | 0.009919 | 0.009924 | 0.009927 | 0.009928 | 0.27% |

## Recorded run times

| Part | Hours |
|---|---|
| Plain `pdcfr+` to 1,000,000 or 1,500,000 (14 runs, Python) | 0.81 |
| Dose ladder and comparison games (98 runs, lab) | 0.62 |
| Damping by infoset (98 runs, lab, with their windows) | 0.40 |
| R/sparse to 500,000 (6 runs, lab) | 0.29 |
| Sum | 2.11 |
