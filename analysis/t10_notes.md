# Topic 10: derivation notes (lab, 2026-12-20)

One note per problem, each with the check that was run against it. Models are in
`experiments/t10_models.py` (part named in each check), lab analyses in `analysis/t10_theory.py`,
tables in `results/t10-tables.md`. Notation: an infoset's regret sum S = Σ R⁺, its strategy
σ = R⁺/S (with the prediction, of R⁺ + θm, m the last pass's regrets), its response k (how
much its regrets fall per unit of its own move), its gain g = k/S. "Guess" marks what was not
checked.

## Note 1. Regret matching as a gradient step with step 1/S (problem 1, P1)

Under RM+ an infoset adds its instantaneous regret r to R, and σ = R⁺/S moves by
Δσ = (I − σ1ᵀ) r / S on the positive support (to first order, with S fixed over a pass). So
regret matching is a projected gradient step in strategy space with step 1/S (and direction
the counterfactual regret, which is the gradient weighted by the infoset's counterfactual
reach). Two regimes:

- **Far from the target (constant force).** If the best action's counterfactual regret is
  steady at c = reach × margin, its share grows by c/S a pass and the others lose as much, so
  the L1 move is 2c/S a pass and a distance d takes S·d/c passes. An unplayed-at-z action with
  share s and counterfactual gap c leaves in s·S/c passes.
- **Near the target (linear response).** With r = −k(σ − σ*), the error contracts by
  (1 − g) a pass; the time constant is S/k = 1/g. The rate of a set of uncoupled infosets is
  set by min over infosets of g, which is local sharpness (k) times step (1/S): yes to the
  question in problem 1, for the linear regime. With coupling it is the spectrum of the
  joint map (note 2).

The far formula holds only while the force is steady. Where an infoset goes back and forth
(a cycle or a slow rotation), a single pass's regret measures the size of the step, not the
drift; the drift follows the regret averaged over the cycle.

**Checks.** (a) e10 (E16's drift record, `results/t10-p1-e10.csv`): the single-pass L1 move
is 1.36× the predicted 2c/S at the median over 217 recorded infosets (74% within 2×); the
drift of the two-iteration mean matches only on the 4 steady infosets (single-pass move
under twice the drift): 0.87 on the three crawlers E16 named (365710, 365676, 365642) and
0.35 on the root; on the other 213 the drift is ~300× below 2c/S because they oscillate.
(b) Topic 03's runs (`results/t10-p1-exit.csv`, LP margins): for unplayed-at-z actions that
leave the support once, measured passes over s·S/c from L/2 have median 1.51, 56% within 2×,
88% within 5× (43 actions, 20 games; Spearman +0.72); for the 1,306 that re-enter before
leaving for good, the formula is off by ~100× (median 116). (c) A_δ's slow stage
(`results/t10-forget.csv`): player 2's speed over |r|₁/S is 1.19–1.30 for every rule at
δ ≤ 0.03.

## Note 2. The threshold for n actions and two coupled infosets (problem 2, P2)

Linearise the update of an n-action infoset at σ (all actions in the support, S fixed) with
response u = −K(σ − σ*). The regret is r = (I − 1σᵀ)u and the move is Δσ = (I − σ1ᵀ)r/S, so the
error map is e' = e − (Q K / S) ẽ with Q = (I − σ1ᵀ)(I − 1σᵀ), ẽ the played error (with the
prediction). Q is symmetric PSD with Q1 = 0 on the tangent space; Q_aa = 1 − 2s + n s² for an
action of share s when the others share the rest equally. For each eigenvalue μ of QK/S the
scalar recurrence is E12's: e_{t+1} = (1 − (1+θ)μ) e_t + θ μ e_{t−1}, so for real μ the onset is
μ = 2/(1+2θ) whatever n is.

What the lab measures matters. The lab's projected fit k = −Δσ·(PΔr)/|Δσ|² reads S·μ exactly on
the dominant real mode, so in the lab's own units the threshold is 2/(1+2θ) for any n and any
share. A raw own-action slope (the response c of the action's regret to its own share) reads
c = Sμ / Q_aa, so in those units the onset is 2/(1+2θ) / (1 − 2s + n s²): a factor depending on
n and s that tends to 1 as s → 0 (n enters at order n s²). This is P2's "factor that depends
only on the share", but only for the raw slope.

Complex μ (needs three or more actions with a rotational response, or two infosets) changes
the band: for |μ|e^{iφ} the stable upper end at θ = 0 is 2cos φ, while at θ = 1 it barely moves
(0.667 to 0.600 at φ = 85°). For topic 07's pair (self gain g, cross gain h, alternating
passes) the upper end of g falls linearly, to 2/(1+2θ) − h; simultaneous passes move it less
but add a lower end.

**An identification fact.** On any motion of period two, whatever causes it, the per-pass
projected fit reads exactly 2S/(1+2θ) (note 5's formula with c1 = −1, c2 = 1). On the pair just
above onset each infoset's fit reads g + h, which is that same number. So a cycling infoset's
fitted gain always sits at the threshold, and cannot tell its own cycle from a neighbour's.

**Checks.** (a) One-infoset simulation (`p2`, `results/t10-p2-model.csv`, n = 2, 3, 5, 10,
shares 0.003–0.3, θ = 0, 0.5, 1, three response kinds): the simulated onset equals the
eigenvalue prediction (ratio 0.9998–1.0005) on all 108 real-μ cases and the complex-band
prediction (0.9998–1.0002) on the 24 complex cases; the projected fit just above onset over Sμ
has median 1.0000 for real μ (range 0.991–1.17, the outliers rotational responses at θ = 0)
and 0.73–0.99 for complex μ, where the fit reads less than |μ|; for the
rank-one own response, the onset in raw units equals 2/(1+2θ)/(1 − 2s + ns²) within 1.0001.
(b) Complex and pair bands (`thresh`, `results/t10-thresh.csv`). (c) An infoset with no
response of its own, moved by an alternating push (`ident`, `results/t10-ident.csv`): pooled
fit over S = 2.0000, 1.0000, 0.6667 at θ = 0, 0.5, 1 for n = 2, 3, 5. (d) Lab (`lab cycle`,
ten cycling games, 20,000 + 40, `results/t10-p2-cycle.csv`): cycling infosets' ratio_proj
has median 1.00 for two actions and 1.00 for three or more at θ = 1 (209 and 147 infosets),
1.00 and 1.01 at θ = 0.5 (113 and 79); 1.38 and 1.36 where the cycling action's share is
below 1% (13 and 13). By the identification fact this agreement is expected and does not test
the threshold.

## Note 3. Restarts and S (problem 3, P4)

At a restart from a point x̂ near the target, the infoset's next steps are |r|/S. Keeping S
(E12) keeps g = k/S, which was set by the run; if g was near the threshold before, it is after,
and a cycle returns within a few passes. Resetting S to K|r| (P4's rule; topic 09's `/unit:K`,
which sets S to K times the ℓ1 of the last pass's instantaneous regret and keeps the target
strategy) gives g' = k/(K|r|). Near convergence |r| ~ k|e|, so g' ~ 1/(K|e|), far above the
threshold: the first passes after the restart overshoot by a factor that grows as the run
converges. A reset that is safe in the linear model sets S = k̂/g* with g* below 2/(1+2θ)
(the "gain" restart). With it every restart starts with contraction |1 − g*| per pass on the
modes the fit sees; a linear rate follows if restarts come often enough that the fit's k̂ is
current (guess for coupled games: the coupled spectrum, note 2, is not covered).

Cai et al.'s restarted SPRM+ resets the regret vector to norm 1 with a step η ≤ 1/(8L_F); in the
lab's terms S_eff = 1/η ≥ 8L_F, a lower bound on S proportional to the game's Lipschitz
constant, not to |r|. So their linear rate does not support P4's rule.

**Checks.** (`restart`, `results/t10-restart.csv`; 2×2 rare, rare2, A_0.05, 3×3 farina,
rps-skew; PDCFR+ matrix model with gainp, restart from the average when its NashConv is
half the last anchor). The median g right after a restart is 0.54–0.80 when S is kept, 0.5
for the gain restart, and 1.6–1.2e6 for `unit:K`; on rare2 it falls as 1/K (55, 16, 4.7, 1.6 for
K = 1, 3, 10, 30). The NashConv in the 20 passes after a restart peaks at 0.32–1.05× its value
before when S is kept, and at 2× to 4e6× under `unit:K`. Passes to 1e-12: keep 121, 1061, 271,
235, 104; `unit:K` 200–280, 2725–4445, 1005–1425, 461–541, 150–173; gain 182, 149, 216, 547, 109.
No period-two cycle appeared under any rule in these games (plain PDCFR+ converges in
125–1619 passes), so they cannot show cycles persisting or being removed.

## Note 4. The pace as forgetting (problem 4)

The pace multiplies S by max(g/LO, RATE, |r|₁/S) where 0 < g < LO, so it holds S ≤ k̂/LO: it
throws away regret mass the infoset's current response does not justify. That is forgetting in
Cai et al. (2024)'s sense: in A_δ the slow phase is player 2 unwinding an accumulated sum at a
speed O(δ)/S (note 1), and a rule that shrinks S there shortens it. The pace forgets one way
only. After the slow phase the shrunk infoset has g far above the threshold and nothing gives
the mass back until a restart (UNDO) or a refund (E18).

Safe rate. The shrink fires when k̂/S < LO. With a noisy fit, k̂ is lowest at its noise minima,
so shrinks are concentrated at troughs of k̂ (a selection bias): over n passes the pace can
shrink by RATE^n while the true g never was below LO. RATE bounds that loss per pass. A gate on
the fit's significance (shrink only where k̂ + Z·SE < LO·S, and only to that bound) removes the
trough selection to first order; that is P3's modifier, `/pacesig:Z` (src/lab/solver.rs, test
`pace_significant`).

**Checks.** A_δ (`forget`, `results/t10-forget.csv`, passes to NashConv 1e-10): PDCFR+ needs
129, 305, 624, 2539, 17,833, 135,859 for δ = 0.3 … 0.001 (about δ^-1.7 at small δ); RM+ (θ = 0)
never converges; gainp needs 84–1,036 (prediction damping is the forgetting here); gainp + pace
is 5,453, 15,490, 75,498 at δ = 0.01, 0.003, 0.001 (pace product on player 2 down to 0.145,
0.034, 0.011), 38–73× worse than gainp; with E18's refund above 1 it is 140, 249, 347, better
than gainp. The cap (100) and FREE (0.001) don't bind here. P3's lab runs are note 4's check of
the gate (results in the Investigation section).

## Note 5. Why growing sums fails (problem 5)

Take an infoset whose regrets are driven by a push it does not cause: u_t = x_t v with x a
stationary series with lag correlations c1, c2. To first order Δσ_t ∝ ((1+θ)x_{t−1} − θx_{t−2})/S
and Δr_t ∝ x_t − x_{t−1}, so the per-pass projected fit reads, in expectation of numerator over
denominator,

  k̂/S = ((1+θ) − (1+2θ)c1 + θc2) / ((1+θ)² + θ² − 2θ(1+θ)c1).

This does not depend on S. For white noise it is (1+θ)/((1+θ)² + θ²): 0.4 at θ = 1, 0.6 at
θ = 0.5, 1 at θ = 0; for an alternating push it is 2/(1+2θ) (note 2); for slow pushes (period
above about 6) it is near zero or negative. When an infoset's own motion falls below the push
(it slows down, the push does not), its fitted gain goes to this floor, not to its true g. Then
a lift at HI below the floor keeps lifting: each lift lowers the true g further and leaves k̂/S
at the floor. Averaging more passes removes variance but not this bias, so no window makes
growth safe on noise-driven infosets. The running k (each pass clipped at 0) reads higher still.
Growth is safe only where k̂ answers a lift: after multiplying S by L, a self-caused k̂/S falls
by 1/L, a push-caused one does not (a response test; guess, not run).

**Checks.** (`noise`, `results/t10-noise.csv`, two-action infoset, S held, white push, true g from
0.5 to 0.0005): pooled fit over S 0.397–0.503 at θ = 1 and 1.00–1.14 at θ = 0 (formula 0.4, 1);
median running k̂/S 0.85–0.90 at θ = 1 and 1.93–2.02 at θ = 0 at every S; 25–31% of passes have
k̂/S above 1.2 at θ = 1 (88–92% at θ = 0). `ident` (`results/t10-ident.csv`): the formula
matches simulated pooled fits within 5% for white, AR(1) (0.5, 0.9, −0.5), alternating and
sinusoidal pushes, n = 2, 3, 5. Lab (`lab cycle`, 3,000 + 60, gainp and E17's lift
`/pace:0.4:2` on leduc:bets=2-2, duel:seed=24, duel:seed=56, `results/t10-p5-cycle.csv`): under
the lift the moving infosets' running k/S has median 0.60, 0.53, 0.92 against the floor formula
at their θ 0.60, 0.53, 0.86, and 27–38% of their per-pass fits are negative. That fits a fit
reading noise, but the coincidence may come from gainp's θ = C/g − 1/2 feeding back (at C = 0.6
the fixed point of g = floor(θ), θ = C/g − 1/2 is g = 0.6, θ = 0.5); not separated. Guess: E18's
"moving infosets at g ≈ 2 with θ = 0" on signal:seed=9 is also what a push the infoset doesn't
cause reads with the clipped running mean at θ = 0 (1.93–2.02 here).

## Note 6. The dips (E19's period-19 oscillation)

Two infosets that exchange regret (r1 = −a p1 + c p2, r2 = −a p2 − c p1, a self term, c a cross
term) rotate. With a = 0 and alternating passes the map has eigenvalues e^{±iφ} with
cos φ = 1 − h²/2, h = c/S, so the period is 2π/arccos(1 − h²/2): a period of 19 means h ≈ 0.33.
The self term damps the rotation, and the prediction (θ = 1) damps it much more. On rotating
motion the fit −Δr·Δp/Δp² swings with the phase (note 5's formula for a sinusoid of period 19
reads −0.04 at θ = 1), so k̂ swings by large factors within a period without the infoset's
response changing. The pace, firing on the low phase, shrinks S, which raises h and shortens
the period; in the linear model it does not make the amplitude grow per period.

**Checks.** (`dips`, `results/t10-dips.csv`, 6,000 passes): at θ = 0 the measured period equals
2π/arccos(1 − h²/2) within 1% (18.95 against 18.95 at h = 0.33, 62.2–62.7 against 62.8 at
h = 0.1), and with the pace it equals the formula at the final S (12.92 against 12.92, 9.11
against 9.34). k̂ swings 85–475× over the last third without the pace. Amplitude growth per
period with/without the pace: 1.00/1.00, 0.90/0.91, 0.62/0.68, 0.72/0.73, 0.17/0.28 (never
larger with the pace). At θ = 1 the rotation decays by 0.06–0.38 a period. Whether the dip on
leduc:bets=2-2 has h ≈ 0.33 between two infosets was not checked.

## Not reached

The prediction's built-in shrinking of S (Zhang, Anagnostides & Sandholm's Lemma 3.1 with the
prediction), IREG-PRM+, and the effect of the floor (the clip) on any of the thresholds; the
coupled spectrum of a whole game (note 3's linear-rate condition for coupled games); a
response test for growth (note 5); the dips' h on leduc:bets=2-2.
