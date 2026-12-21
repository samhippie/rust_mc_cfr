# Topic 16 follow-up 2: fidelity of APDCFR+ and of Restarted PCFR+'s restart

Written by `analysis/f16_fidelity.py`.     python analysis/f16_fidelity.py        # writes results/f16-fidelity.md (a) APDCFR+'s discount. The APCFR+ paper (arXiv 2503.12770v2, Appendix C) prints APDCFR+'s update as     R^_t = [ w_t R_t + r_{t-1} / (1 + alpha_t) ]+   and   R_{t+1} = [ R_t + w_t r_t ]+,     w_t = lambda t^beta / (kappa + t^beta) (lambda 20, kappa 500, beta 1.5, alpha_max 9): the weight sits on     the accumulated regrets in the prediction step and on each iteration's regrets in the accumulation     step. The lab's wpcfr+/apc:9 (topic 16's APDCFR+) discounts the accumulated regrets by the weights'     ratio, so lambda cancels and the prediction step carries no weight. wpcfr+/apc:9/wlit:20 is the     printed form (alpha's |dR|^2 in the printed R's units too). Half B at 5,000, 2 copies each of the     printed form, the lab's form and APCFR+ (pcfr+/apc:5), all new runs (results/f16-fu2a.csv), with PCFR+'s     2 copies from follow-up 5 (results/f16-fu5b.csv) for scale. (b) Restarted PCFR+'s restart. The lab's pcfr+/restart-avg:0.5 restarts by giving each infoset's regrets     the candidate's shares at the regrets' own mass (kept mass), and keeps the average's sums and clock.     pcfr+/restart-avg:0.5/fresh starts a fresh run: the regrets keep a 1e-12 trace spread as the     candidate (so the candidate is played next and the next pass outweighs it), the guess goes, the     average strategy's sums empty and its clock restarts, and the candidate is the fresh run's own     average. Half B at 5,000 (results/f16-halfb.csv) and the 69 at 50,000 (results/f16-long69.csv), 2     copies each, 5 on signal:seed=9 and signal:seed=554+mistake:30:1:257. Scores: log10 min(answer, last iterate) NashConv at the budget (precise scoring on every run here), floored at rel2 (2e-15 x range) and abs (1e-15); ratios as analysis/rep2_tables.py (geometric mean over games, 5-95% band over 20,000 draws of one copy per game and rule). 

## (a) APDCFR+ on half B at 5,000

| comparison | floor | games | copies per game | gm ratio, mean over copies (5-95% band) | first wins in every copy | first loses in every copy | depends on the copy | first 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|
| APDCFR+ as printed (wlit) / APCFR+ | rel2 | 96 | 2 / 2 | 8.1e+03 (6.66e+03-9.86e+03) | 13 | 73 | 7 | 54 |
| APDCFR+, the lab's reading / APCFR+ | rel2 | 96 | 2 / 2 | 821 (715-941) | 23 | 58 | 2 | 46 |
| APDCFR+ as printed (wlit) / APDCFR+, the lab's reading | rel2 | 96 | 2 / 2 | 9.87 (8.71-11.2) | 36 | 50 | 8 | 31 |
| APDCFR+ as printed (wlit) / PCFR+ | rel2 | 96 | 2 / 2 | 8.69e+03 (7.77e+03-9.73e+03) | 22 | 66 | 5 | 54 |
| APDCFR+, the lab's reading / PCFR+ | rel2 | 96 | 2 / 2 | 881 (841-922) | 31 | 47 | 3 | 47 |
| APCFR+ / PCFR+ | rel2 | 96 | 2 / 2 | 1.07 (0.969-1.19) | 22 | 13 | 3 | 5 |
| APDCFR+ as printed (wlit) / APCFR+ | abs | 96 | 2 / 2 | 3.4e+04 (2.74e+04-4.23e+04) | 13 | 78 | 3 | 57 |
| APDCFR+, the lab's reading / APCFR+ | abs | 96 | 2 / 2 | 2.31e+03 (1.97e+03-2.7e+03) | 23 | 58 | 4 | 46 |
| APDCFR+ as printed (wlit) / APDCFR+, the lab's reading | abs | 96 | 2 / 2 | 14.7 (12.9-16.9) | 36 | 51 | 7 | 31 |
| APDCFR+ as printed (wlit) / PCFR+ | abs | 96 | 2 / 2 | 3.88e+04 (3.44e+04-4.38e+04) | 22 | 71 | 1 | 57 |
| APDCFR+, the lab's reading / PCFR+ | abs | 96 | 2 / 2 | 2.63e+03 (2.5e+03-2.78e+03) | 31 | 47 | 6 | 47 |
| APCFR+ / PCFR+ | abs | 96 | 2 / 2 | 1.14 (1-1.3) | 23 | 14 | 9 | 5 |

Games where the lab's reading is furthest behind APCFR+ (rel2, mean over copies, log10):

| game | APCFR+ | lab's reading | printed | lab - APCFR+ | printed - APCFR+ |
|---|---|---|---|---|---|
| `matrix:seed=16` | -14.02 | -5.95 | -7.08 | +8.07 | +6.95 |
| `matrix:seed=38` | -14.03 | -6.00 | -6.85 | +8.03 | +7.18 |
| `matrix:seed=21` | -14.23 | -6.23 | -7.65 | +8.01 | +6.58 |
| `goofspiel:4:order=random+skew:0.5:224` | -14.40 | -6.43 | -4.02 | +7.96 | +10.38 |
| `duel:seed=69` | -14.40 | -6.48 | -4.17 | +7.92 | +10.23 |
| `kuhn+noise:0.03:905` | -14.09 | -6.21 | -7.21 | +7.87 | +6.87 |
| `matrix:seed=22` | -14.23 | -6.40 | -7.30 | +7.83 | +6.93 |
| `matrix:seed=28` | -14.09 | -6.37 | -6.61 | +7.73 | +7.48 |
| `matrix:seed=19` | -14.13 | -6.41 | -13.56 | +7.72 | +0.57 |
| `goofspiel:4:order=random:info=bids:payoff=winloss` | -14.40 | -6.71 | -4.12 | +7.69 | +10.28 |

Games the lab's reading trails APCFR+ by more than 1 order: 46 of 96; the printed form: 56.

## (b) Restarted PCFR+'s restart, half B at 5,000

| comparison | floor | games | copies per game | gm ratio, mean over copies (5-95% band) | first wins in every copy | first loses in every copy | depends on the copy | first 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|
| Restarted PCFR+, fresh state / Restarted PCFR+, kept mass | rel2 | 96 | 2 / 2 | 28.7 (22.1-37.2) | 2 | 39 | 6 | 21 |
| Restarted PCFR+, fresh state / PCFR+ | rel2 | 96 | 2 / 2 | 11 (8.48-14.3) | 3 | 40 | 4 | 18 |
| Restarted PCFR+, kept mass / PCFR+ | rel2 | 96 | 2 / 2 | 0.383 (0.38-0.387) | 19 | 13 | 3 | 1 |
| Restarted PCFR+, fresh state / Restarted PCFR+, kept mass | abs | 96 | 2 / 2 | 33.7 (24.4-46.5) | 2 | 41 | 8 | 22 |
| Restarted PCFR+, fresh state / PCFR+ | abs | 96 | 2 / 2 | 12.3 (8.91-16.9) | 3 | 42 | 7 | 19 |
| Restarted PCFR+, kept mass / PCFR+ | abs | 96 | 2 / 2 | 0.364 (0.357-0.371) | 20 | 15 | 9 | 1 |

PCFR+ without restarts: follow-up 5's 2 copies (results/f16-fu5b.csv, precise).

## (b) Restarted PCFR+'s restart, the 69 at 50,000

| comparison | floor | games | copies per game | gm ratio, mean over copies (5-95% band) | first wins in every copy | first loses in every copy | depends on the copy | first 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|
| Restarted PCFR+, fresh state / Restarted PCFR+, kept mass | rel2 | 69 | 2-5 / 2-5 | 6.67e+03 (4.98e+03-8.89e+03) | 2 | 47 | 5 | 41 |
| Restarted PCFR+, fresh state / PCFR+ | rel2 | 69 | 2-5 / 1 | 44.9 (33.9-59.5) | 5 | 46 | 5 | 30 |
| Restarted PCFR+, kept mass / PCFR+ | rel2 | 69 | 2-5 / 1 | 0.00673 (0.00642-0.00705) | 35 | 7 | 2 | 1 |
| Restarted PCFR+, fresh state / Restarted PCFR+, kept mass | abs | 69 | 2-5 / 2-5 | 1.87e+04 (1.33e+04-2.63e+04) | 3 | 47 | 6 | 41 |
| Restarted PCFR+, fresh state / PCFR+ | abs | 69 | 2-5 / 1 | 52.2 (37.8-72.3) | 7 | 46 | 5 | 30 |
| Restarted PCFR+, kept mass / PCFR+ | abs | 69 | 2-5 / 1 | 0.00279 (0.00253-0.00307) | 37 | 8 | 3 | 1 |

PCFR+ without restarts: E11's single recorded run (results/e11-long.csv, plain scoring).

| game | rule | copies | lowest / median / highest (rel2) |
|---|---|---|---|
| `signal:seed=9` | Restarted PCFR+, kept mass | 5 | -6.86 / -6.74 / -6.52 |
| `signal:seed=9` | Restarted PCFR+, fresh state | 5 | -4.99 / -4.87 / -4.82 |
| `signal:seed=554+mistake:30:1:257` | Restarted PCFR+, kept mass | 5 | -12.92 / -12.92 / -12.92 |
| `signal:seed=554+mistake:30:1:257` | Restarted PCFR+, fresh state | 5 | -5.70 / -5.40 / -5.22 |

the 61: fresh over kept 4.35e+03 (3.49e+03-5.41e+03) (61 games)

the heavy 8: fresh over kept 1.73e+05 (3.84e+04-7.77e+05) (8 games)

## Verdict lines

- (a) rel2: APDCFR+ as printed (wlit) over APCFR+ on half B = 8.1e+03 (6.66e+03-9.86e+03) (96 games)
- (a) rel2: APDCFR+, the lab's reading over APCFR+ on half B = 821 (715-941) (96 games)
- (a) abs: APDCFR+ as printed (wlit) over APCFR+ on half B = 3.4e+04 (2.74e+04-4.23e+04) (96 games)
- (a) abs: APDCFR+, the lab's reading over APCFR+ on half B = 2.31e+03 (1.97e+03-2.7e+03) (96 games)
- (b) half B at 5,000, rel2: fresh over kept = 28.7 (22.1-37.2) (96 games; fresh behind in every copy on 39, ahead in every copy on 2)
- (b) half B at 5,000, rel2: fresh over PCFR+ without restarts = 11 (8.48-14.3) (96 games)
- (b) half B at 5,000, abs: fresh over kept = 33.7 (24.4-46.5) (96 games; fresh behind in every copy on 41, ahead in every copy on 2)
- (b) half B at 5,000, abs: fresh over PCFR+ without restarts = 12.3 (8.91-16.9) (96 games)
- (b) the 69 at 50,000, rel2: fresh over kept = 6.67e+03 (4.98e+03-8.89e+03) (69 games; fresh behind in every copy on 47, ahead in every copy on 2)
- (b) the 69 at 50,000, rel2: fresh over PCFR+ without restarts = 44.9 (33.9-59.5) (69 games)
- (b) the 69 at 50,000, abs: fresh over kept = 1.87e+04 (1.33e+04-2.63e+04) (69 games; fresh behind in every copy on 47, ahead in every copy on 3)
- (b) the 69 at 50,000, abs: fresh over PCFR+ without restarts = 52.2 (37.8-72.3) (69 games)

