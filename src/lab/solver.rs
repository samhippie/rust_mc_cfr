//! CFR on a `GameTree`: full passes, external sampling and outcome sampling, with the
//! regret-matching family of update rules and magnetic mirror descent
//!
//! The basic update rules and the two sampling schemes are the ones `full_width` and `cfr`
//! implement on `Game`s (the tests hold them to the same answers), restated on arrays.
//! Discounts are exact however long an infoset goes unvisited (see `regret::discount`).

use super::tree::{Evaluator, GameTree, Kind};
use crate::extrapolation::Snapshots;
use crate::regret::{RegretConfig, discount};
use crate::rng::FastRng;

/// How an infoset turns the regrets it is fed into strategies, and how the average
/// strategy is weighted
///
/// Before iteration t's update, positive accumulated regrets are multiplied by
/// d(t - 1) = (t - 1)^alpha / ((t - 1)^alpha + 1), negative ones likewise with `beta`, and
/// iteration t's strategy enters the average with weight t^gamma (Brown & Sandholm 2019).
/// The strategy is regret matching on the accumulated regrets.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// None = never discount positive regrets
    pub alpha: Option<f64>,
    /// None = never discount negative regrets
    pub beta: Option<f64>,
    pub gamma: f64,
    /// Clamp accumulated regret at 0 after every update (regret matching+)
    pub floor: bool,
    /// Play regret matching on the accumulated regrets plus the regrets the last iteration
    /// added, as a guess at the next ones (predictive regret matching: Farina, Kroer &
    /// Sandholm 2021)
    pub predict: bool,
    /// Iterations left out of the average: iteration t weighs max(t - delay, 0)^gamma
    /// (CFR+ as published: Tammelin 2014)
    pub delay: u64,
    /// Both players update from the same strategies, in one walk of the tree; otherwise
    /// P2 updates against P1's already-updated strategy
    pub simultaneous: bool,
    /// Exponents that change over the run, in place of `alpha`, `beta` and `gamma`
    pub schedule: Option<Schedule>,
    /// Magnetic mirror descent in place of regret matching
    pub mmd: Option<Mmd>,
    /// Once iteration 1 ends, multiply regrets and the average's sums by this factor, on
    /// top of any other discount ("Initial Discount MCCFR": Brown & Sandholm 2019 used
    /// 1/10 after the first period)
    pub initial: Option<f64>,
    /// Under sampling with prediction: where the guess at the next regrets comes from
    pub guess: Guess,
    /// With full passes and prediction (`/guessat`, topic 19): multiply each infoset's guess by
    /// the value the per-infoset file gives it (`lab run --pace-signal`, `Solver::pace_signal`),
    /// by 1 where the file names none. On top of the rule's own scale; a gain then holds the
    /// product to what it allows. The regrets, the average and the restarts are untouched.
    pub guess_at: bool,
    /// With full passes of a floored predictive rule (`/pull:C`, theory topic 54): in place of
    /// the guess, each pass pulls the regrets R towards their running average U by the share
    /// p = C / (t + 2C): R <- [R + r - p (R - U)]+ and then U <- U + p (R - U), r the pass's
    /// regrets, U discounted as R is. The strategy is R's shares.
    pub pull: Option<f64>,
    /// With full passes of a floored rule (`/sumat:N`, topic 30): from iteration N on, after
    /// every pass, multiply the updated infosets' regrets so that their sum is the value the
    /// per-infoset file gives (`lab run --pace-signal`, `Solver::pace_signal`, in payoff units).
    /// Infosets the file gives none, and those without a positive regret, are left alone. It
    /// comes after the gain's update, whose k doesn't depend on the sum, so g follows the held
    /// sum at once. A restart hands the sum on as it stands, so it leaves the held one. The
    /// average is untouched.
    pub sum_at: Option<u64>,
    /// Discount an infoset's regrets and weigh its strategies by the iterations it has been
    /// visited in, not by the global clock
    pub local: bool,
    /// Under sampling: floor accumulated regret at -K times the root mean square of the
    /// updates the action has had, in place of 0 (or of no floor)
    pub soft_floor: Option<f64>,
    /// Under sampling with prediction from the current iteration: scale each infoset's guess
    /// by how well its past guesses predicted the next iteration's regrets (a least-squares
    /// fit, kept within [0, 1])
    pub fit: bool,
    /// Under sampling with prediction from the current iteration: scale each infoset's guess
    /// by signal^2 / (signal^2 + K noise^2), from the running mean and variance of its
    /// actions' regrets per iteration visited
    pub shrink: Option<f64>,
    /// With full passes, for floored rules: project each infoset's regrets (and the guess
    /// plus regrets it plays) onto {R >= 0, sum R >= K s}, where s is the largest regret
    /// vector (L1) an iteration has added there: Smooth Predictive RM+'s chopped orthant
    /// (Farina et al. 2023), scaled per infoset
    pub chop: Option<f64>,
    /// With full passes, for floored rules: when every regret at an infoset is at most
    /// K s, set them all to K s and drop the next guess: Stable Predictive RM+'s restart
    /// (Farina et al. 2023), scaled per infoset
    pub restart: Option<f64>,
    /// With full passes and simultaneous updates: each iteration weighs its regrets and
    /// strategies by the weight that minimises the regret-matching potential of the
    /// weighted average regret, summed over both players' infosets, at least F times the
    /// mean weight so far (Zhang, Lerer & Brown 2022; one weight for both players is what
    /// their guarantee needs)
    pub greedy: Option<f64>,
    /// With full passes, for floored rules: restart from a better strategy when one has at
    /// most this share of the NashConv at the last restart. The candidates are the average
    /// since the last restart (as in restarted primal-dual LP solvers: Applegate et al.
    /// 2023) and, with `extrapolate`, an extrapolation of the latest iterates. A restart
    /// sets each infoset's regrets to the strategy times their sum as it stood, and drops
    /// the guess. Candidates are checked on a geometric schedule; each check is an exact
    /// NashConv, counted as an iteration's work (`Solver::checks`).
    pub average_restart: Option<f64>,
    /// With restarts: the factor from one check to the next, in iterations since the last
    /// restart (1.2 unless given)
    pub check_growth: f64,
    /// With restarts: leave the regrets alone. A candidate that would have been restarted
    /// from only becomes the run's answer, and the average starts again.
    pub observe: bool,
    /// With restarts: a candidate gives no weight to an action the current iterate
    /// doesn't play, so a restart never brings back an action the run has dropped
    pub sparse: bool,
    /// With full passes and exact restart checks: a third candidate, E12's trend restart.
    /// The iterate's plans (the mean of the last two iterations', which cancels a cycle of
    /// period two) are extrapolated along their drift since about half the iterations
    /// since the last restart ago, until the first sequence reaches zero
    pub trend: bool,
    /// With restarts: a restart scales each infoset's regret total by the candidate's
    /// NashConv over the current iterate's (at most 1), so the regrets the run adds next,
    /// smaller by about that much, move the strategy as much as before
    pub rescale: bool,
    /// With restarts: (K, R): a restart multiplies each infoset's regret total by K, so the
    /// regrets the run adds next move the strategy that much less: a smaller step, against
    /// the cycle of period two regret matching+ can fall into at an action the
    /// equilibrium plays rarely. With R above 0, only a restart whose candidate has at
    /// most 1/R of the current iterate's NashConv does (the iterate far worse than the
    /// average is how the cycle shows); with 0, every restart
    pub restart_mass: Option<(f64, f64)>,
    /// With restarts: keep the regrets as they stood before each restart, and go back to
    /// them if the run then goes this many times the last stretch between restarts (at
    /// least 100 iterations) without another
    pub rollback: Option<f64>,
    /// With restarts: also try the affine combination of the last M snapshots of the
    /// iterates' realisation plans, taken every S iterations, whose combined step is
    /// smallest (reduced rank extrapolation, a form of Anderson acceleration): (M, S)
    pub extrapolate: Option<(u32, u32)>,
    /// With restarts: restart at most this many times (not counting checks where only the
    /// average starts again), and stop checking after the last
    pub restart_cap: Option<u32>,
    /// With restarts: no checks before iteration (or traversal) N; restarts then start as
    /// if the run began there, with the NashConv at N to beat and the average from N on
    pub warmup: Option<u64>,
    /// With full passes and restarts (`/freecheck[:every]`): checks that score nothing. The
    /// run's own regrets, summed since the last restart as each pass gave them, tell the exact
    /// NashConv of the average of the plays that met each other since then, and the last
    /// passes' that of the plays they were made of, by a walk over the infosets
    /// (`Solver::renew_free`). An extrapolation is read the same way from its snapshots'
    /// regrets, and passed over where it can't be (a weight below 0, or cut by `sparse`). No
    /// check counts as an iteration. With true, a check after every iteration, else as
    /// `check_growth` says
    pub free_check: Option<bool>,
    /// With restarts: what decides a restart, in place of exact NashConv checks
    pub trigger: Trigger,
    /// With full passes and exact restart checks (topic 09's support-stability trigger):
    /// (K, ONCE): a check waits until the last iterate's support (the sequences it plays with
    /// realisation probability above 1e-6) has gone K iterations without changing; with
    /// ONCE, only until the first restart
    pub stable: Option<(u64, bool)>,
    /// With `stable` (topic 09's follow-up 2): a share S in (0, 1). A check waits only until
    /// fewer than S of all sequences changed support status within the last K iterations
    /// (and K iterations have passed), in place of none changing
    pub stable_share: Option<f64>,
    /// With `stable`: the realisation probability above which the gate counts a sequence as
    /// played, in place of 1e-6 (`SUPPORT_LEVEL`); a support log (`lab run --support`) then
    /// logs at this level too
    pub stable_level: Option<f64>,
    /// With full passes and restarts (topic 09, after Cai et al. 2025, who rescale the regret
    /// vector to unit size at a restart): a restart sets each infoset's regret sum to K times
    /// the size (L1) of the regrets its last pass added, in place of the sum as it stood,
    /// spread over the actions as the candidate's strategy says. An infoset whose last pass
    /// added nothing keeps its sum.
    pub unit_mass: Option<f64>,
    /// With full passes and prediction: (M, LOW): scale each infoset's guess by how well
    /// its guesses predicted the regrets that came next: each iteration's least-squares fit
    /// of the infoset's regrets on the guess it played (within [-1, 1]), averaged over
    /// about M iterations and kept within [LOW, 1]. The cycle of period two PDCFR+ falls
    /// into at a rarely played action shows as a fit near -1, so the guess is cut there
    /// and nowhere else.
    pub adapt: Option<(u32, f64)>,
    /// With full passes and prediction: (M, LOW): scale each infoset's guess down where its
    /// strategy's support flips with period two (the actions played this iteration differ
    /// from the last iteration's and match the one before), the cycle the floor and the
    /// guess make at a rarely played action. The share of such iterations, averaged over
    /// about M, cuts the scale linearly from 1 (none) to LOW (half or more).
    pub flip: Option<(u32, f64)>,
    /// With full passes and prediction: (M, C, MASS): E12's cycle model per infoset. Each
    /// iteration fits k, how fast the regrets the infoset's pass adds fall per unit of share
    /// an action plays (from the change in its regrets and in its strategy since the last
    /// pass), and takes the gain g = k/S, S the infoset's accumulated regret, averaged over
    /// about M iterations. A guess at scale theta cycles where g > 2 / (1 + 2 theta), so
    /// the infoset's scale is held to at most C/g - 1/2 (at least 0), with C below 1 for a
    /// margin. With MASS, where even no guess can't stop it (g > 2C), the infoset's regrets
    /// are multiplied by g / 2C, which keeps its strategy and brings g to 2C.
    pub gain: Option<(u32, f64, bool)>,
    /// With `gain`, `/gainp` instead of `/gain` (E16): k is fitted to the change in regrets
    /// projected through the strategy's normalisation, -(dx . (dr - m (1 . dr))) / |dx|^2
    /// with m the mean of the two strategies, the response the cycle model's g is about.
    /// The plain fit -(dx . dr) / |dx|^2 reads a rare action's response as half of it: the
    /// rare action's regret moves while the others' barely do, but the strategy moves as
    /// much on both sides.
    pub gain_projected: bool,
    /// With `gain` (`/gain:M:C:pooled`): k fitted as one ratio of running sums,
    /// -sum(dr . dx) / sum(|dx|^2) over about M passes, clipped at 0 once, rather than as
    /// the running mean of each pass's ratio clipped at 0. A pass whose strategy barely
    /// moved has a noisy ratio, and clipping each one reads that noise as a larger k, so an
    /// infoset slowed down by a larger sum read ever larger gains and was lifted again
    /// (E17's lift); pooled, such a pass weighs |dx|^2 and adds no bias. Each infoset's
    /// first pass after a restart, whose move is the restart's, is left out (E18).
    pub gain_pooled: bool,
    /// With an unpooled `gain` (`/fitmin:X`, topic 20): the least an infoset's strategy must
    /// move in a pass (the L2 size of the change) for the pass to enter the fit of k, in place
    /// of 1e-9. X is above 0 and at most 1e-9, which is the rule without it.
    pub fit_min: Option<f64>,
    /// With an unpooled `gain` and restarts (`/fitskip`, topic 20): each infoset's first pass
    /// after a restart, whose move is the restart's, is left out of the fit of k, as
    /// `gain_pooled` leaves it out. (Moved or not, that pass uses the skip up.)
    pub fit_skip: bool,
    /// With `gain` (`/gain:M:C:noguess`, topic 14 follow-up 2): the gain does not hold the
    /// guess's scale; only the pace (and with `mass`, the lift) reads g. With `/apc`, that
    /// puts APCFR+'s alpha in the gain's place on the guess while the pace keeps its signal.
    pub gain_noguess: bool,
    /// With `gain` (`/gain:M:C:times`, the next-rule experiment A): the hold multiplies the
    /// guess's scale by C/g - 1/2 (kept within [0, 1]) rather than capping the scale there.
    /// With a full guess (scale 1) the two are the same; with a scaled one, such as
    /// `guess:cur:1:0.5`, the hold is a further cut, 0.5 times the hold, in place of the
    /// smaller of 0.5 and the hold.
    pub gain_times: bool,
    /// With `gain`: (LO, HI, RATE): a step size per infoset, set from the same gain g = k/S.
    /// Under regret matching+ an infoset's step is about 1/S, and in the cycle model its
    /// error shrinks by |1 - g| a pass: with g far below 1 it crawls (an S built up early in
    /// the run is far too large for the regrets it gets now), and with g above 2 it cycles.
    /// After each pass, where 0 < g < LO the infoset's regrets are multiplied by g/LO, which
    /// brings g up to LO, but by no less than RATE in one pass, and never so far that the
    /// regrets the pass added would outweigh the new sum; with HI, where g > HI they are
    /// multiplied by g/HI, which brings g down to HI. Only the accumulated regrets are
    /// scaled, so the fit of k keeps seeing the game's own regrets and the guess moves the
    /// infoset at its new pace at once.
    pub pace: Option<(f64, Option<f64>, f64)>,
    /// With `pace` and restarts (`/pace:...:undo`): a restart takes back what the pace did.
    /// A restart sets the iterate to a better point but keeps each infoset's sum, and with
    /// the pace's smaller sums the next steps can carry it straight off that point (E17); so
    /// each infoset keeps the product of the factors its pace applied, and a restart divides
    /// its sum by that product, which the pace then shrinks again where the infoset still
    /// crawls.
    pub pace_undo: bool,
    /// With `pace` and HI (`/pace:LO:HI...:refund`): a lift gives back only what the pace
    /// took. Where g > HI the regrets grow by g/HI but by no more than the inverse of the
    /// product of the factors the pace has applied to the infoset (since the last restart,
    /// with `undo`; else since the start), so an infoset is never lifted above the sum it
    /// would have without the pace. E17's lift alone grew sums without bound where a noisy
    /// fit of k read large (E18).
    pub pace_refund: bool,
    /// With `pace` (`/pacecap:CAP`): the most the pace may shrink an infoset's regrets, all
    /// told, since the last restart (with undo) or the start: its product of factors is
    /// held at 1/CAP or more. Once restarts stop, the pace can keep shrinking infosets that
    /// drift (products down to 1e-11 on E17's sensitive games), which keeps them drifting and
    /// makes the next undo a lift by as much (E18).
    pub pace_cap: Option<f64>,
    /// With `pace_cap` (`/pacecap:CAP:FREE`): the cap holds only for shrinks where g is
    /// FREE or more; below it the pace may shrink without limit. There the gain sees next
    /// to no self-feedback (k near 0, as on infosets swinging with the other player): on
    /// E19's games much of the deep shrinking the big games need happens there, and the
    /// shrinking that harms the sensitive games, after which k swings or g rises past the
    /// cycling threshold, above it. FREE 0.001 with CAP 100 is E19's UCF. Shrinks below FREE count in the product too, so after them a
    /// shrink where g is FREE or more still may not take it below 1/CAP.
    pub pace_cap_free: Option<f64>,
    /// With `pace` (`/pacefrom:N`, topic 30): the pace does nothing before iteration N
    pub pace_from: Option<u64>,
    /// With `pace` undone at restarts (`/undopeak`, topic 20): a bounded undo. A restart
    /// multiplies an infoset's regret sum S by peak / S, kept within 1 and the plain undo's
    /// 1 / product, in place of 1 / product itself, which overshoots when the sum regained
    /// regret after its shrinks. The peak is the largest S has been since the last restart (or
    /// the start of the run): read after every pass's update and before the pace acts on it,
    /// not discounted, and set by a restart to the sum it leaves. An S of 0 (or one not
    /// finite) is left alone. The product starts again at 1. A reanchor (the iterate won, only
    /// the average starts again) is no restart for this, as it is none for the plain undo.
    pub undo_peak: bool,
    /// With `pace` undone at restarts (`/undoadd`, topic 20): the undo by the amount taken.
    /// Each infoset keeps the regret sum its pace has taken away since the last restart, (1 -
    /// f) T for a shrink of the sum T by f, discounted each pass as its positive regrets are;
    /// a restart multiplies S by (S + taken) / S, kept within 1 and 1 / product, and the count
    /// starts again at 0. So S comes back to where the same increments would have left it
    /// without the pace (but for the floor). S of 0 and reanchors as for `undo_peak`.
    pub undo_add: bool,
    /// With `pace` undone at restarts (`/undowin:A:B`, topic 20): (A, B). The undo (the plain
    /// one, or `undo_peak`'s or `undo_add`'s) lifts the sums only at restarts made after an
    /// iteration t with A <= t < B, t being `Solver::steps` at the restart: the iterations
    /// finished, counted from 1 without the checks, the `step` of the restart's line in `lab
    /// run --events` (not its `work`). At other restarts the sums keep their size, and all else
    /// the undo does (the product back to 1, and with it the cap's room, the peak, what was
    /// taken) still happens. B is `u64::MAX` for `inf`.
    pub undo_win: Option<(u64, u64)>,
    /// With `pace` undone at restarts (`/pacehold:F[:MIN]`): (F, MIN). When the run goes F
    /// times as many iterations as it had at its last restart or reanchor (counted as at
    /// least MIN, 100 unless given) without another, as `/switch` reads it, the pace is taken
    /// back as a restart would take it back and holds, shrinking nothing, until the next
    /// restart or reanchor. Where restarts keep coming the pace works as before; once they
    /// stop, it no longer shrinks infosets that drift (E18), and the run goes on as the gain
    /// alone would.
    pub pace_hold: Option<(f64, u64)>,
    /// With `pace` (`/pacewait:N`): the pace shrinks an infoset only once its gain has been
    /// below LO for N passes in a row. A crawling infoset's g stays far below LO pass after
    /// pass; a moving one's dips below it now and then as its fit of k jitters, and since
    /// only a restart takes a shrink back, those dips ratchet its sum down by orders
    /// (leduc:bets=2-2, E19). Rejected: it also holds back the short shrinks other games
    /// need (duel:seed=53) and lets through long ones that harm (duel:seed=24).
    pub pace_wait: Option<u32>,
    /// With `pace` (`/pacesym`, topic 14): symmetric control. A shrink where the gain sees
    /// self-feedback (all of them without `/pacecap:CAP:FREE`; with it, those where g is
    /// FREE or more) is provisional: the pace makes it only on a pass whose regret increment
    /// keeps its direction (the dot product of the instantaneous regrets of this pass and the
    /// last, over the actions either played, at least 0), and the next pass where the
    /// increment flips (the dot product below 0) takes back every provisional shrink since
    /// the last flip, so a shrink made in a dip's trough is undone once the swing turns.
    /// Shrinks below FREE are kept, flip or not. Takes nothing back above the sum the
    /// infoset would have without them. Undone at restarts as the pace is.
    pub pace_sym: bool,
    /// With `pace` (`/pacegrow:M:W:F[:MAX]`, topic 14): Kesten-style growth. Where the
    /// regret increment (as for `pace_sym`) flipped on at least M of the infoset's last W
    /// passes and its gain is at least LO (where the pace does not shrink), its regrets
    /// grow by F, and the count starts again; at most MAX (100 unless given) all told since
    /// the last restart with undo, or the start. The trigger is the sign flips alone, never
    /// the fitted gain's size (E17's and E18's lifts grew sums from it and ran away).
    pub pace_grow: Option<(u32, u32, f64, f64)>,
    /// With `pace_cap` (`/pacefreeh:T:N[:g]`, topic 14): the cap does not hold for a shrink
    /// where the infoset's running k (with `:g`, its g) has been below T for each of its
    /// last N passes; "no self-feedback" from k's history rather than from g at the shrink.
    /// With FREE as well, either frees a shrink.
    pub pace_free_history: Option<(f64, u32, bool)>,
    /// With `pace_cap` (`/paceexempt:STEP:GLO:GHI`, topic 14, a hand experiment): the
    /// infosets whose g is between GLO and GHI on the pass after STEP iterations are exempt
    /// from the cap from then on.
    pub pace_exempt: Option<(u64, f64, f64)>,
    /// With `pace_cap` (`/pacefreeflip:FRAC:W`, topic 14 follow-up 3): the cap does not hold
    /// for a shrink where the infoset's regret increment (as for `pace_sym`) flipped on more
    /// than FRAC times W of its last W passes: a two-cycle with the other player, topic 14's
    /// floor crawl, told apart by sign flips rather than by g < FREE. With FREE as well,
    /// either frees a shrink.
    pub pace_free_flip: Option<(f64, u32)>,
    /// With `pace_grow` (`/pacegrowoff`, topic 14 follow-up 4): growth only where the
    /// infoset's guess is off, its scale 0 (with the gain's hold, g at least 2C), as the
    /// pass leaves it
    pub pace_grow_off: bool,
    /// With `pace_grow` (`/pacegrowtest:W:Q:B[:pooled][:double]`, topic 10 follow-up 1): a
    /// response test for each growth. After a growth by F the infoset's k is fitted afresh
    /// over its next W passes that move (the first one left out), and the growth is kept
    /// only if g afterwards over g before is at most Q / F; otherwise it is undone (the
    /// regrets, the pace's product and the growths' product divided by F) and the infoset
    /// grows no more for B W iterations (with `:double`, twice as long after each undo
    /// there). No growth starts while a test is pending, or where g / F would fall below
    /// LO. g before is the running k over the sum at the growth; afresh, the mean of the
    /// passes' k (each clipped at 0, as the running k takes them) over the sum as the test
    /// ends. With `:pooled`, both are pooled fits instead (the sum of -dr.dx over the sum of
    /// |dx|^2): before, over running means of the last W passes. A test still short of W
    /// moving passes after 4 W decides on what it has (none: kept); a restart ends it.
    pub pace_grow_test: Option<(u32, f64, f64, bool, bool)>,
    /// With `pace_grow_test` (`/pacegrowcoin:P:SEED[:own]`, next-rule experiment B): a
    /// control for that test. Everything stays as it is (the growths, when each is decided,
    /// the undo and its block) except the verdict: a growth is kept with probability P,
    /// whatever its readings (one decided without a moving pass too, which the test always
    /// keeps). The draw is a hash of SEED, the infoset and how many of its growths were
    /// decided before (`grow_coin`), so it depends on no visiting order and takes nothing
    /// from the run's random stream. With `:own`, P is the infoset's own value in
    /// `Solver::pace_signal` where it has one, and the P given elsewhere.
    pub pace_grow_coin: Option<(f64, u64, bool)>,
    /// With `pace_grow` (`/pacegrowfrom:N`, topic 21): no growth starts while `Solver::steps`
    /// is below N. During iteration t (counted from 1, checks not counted) `steps` still reads
    /// t - 1, in both players' passes, so the first N iterations start no growth and iteration
    /// N + 1 is the first that may; after N iterations the run is still the one without
    /// `/pacegrow`. (`/pacefrom:N` counts otherwise: its pace acts from iteration N on.) Only
    /// the start is held back: the flips are recorded from the first pass as always, so an
    /// infoset whose last W passes already flipped M times grows in iteration N + 1.
    pub pace_grow_from: Option<u64>,
    /// With `pace` (`/pacesig:Z`, topic 10): a shrink gated by the gain fit's standard
    /// error. Each pass's fitted k (clipped at 0, as the running mean takes it) also feeds
    /// a running mean of k squared, so the fit has a variance; its standard error is that
    /// variance over the passes the running mean holds (the count while it is a plain mean,
    /// 2M - 1 once it is a running mean with rate 1/M). The pace shrinks only where the
    /// upper bound (k + Z SE) / S is below LO, and by g_hi / LO rather than g / LO, so even
    /// the upper bound lands at LO: a fit that is noise (a dip's trough, where k swings)
    /// shrinks nothing, while a crawl at the floor (k near 0 on every pass, SE near 0)
    /// shrinks as before.
    pub pace_sig: Option<f64>,
    /// With `pace` (`/pacepun:C`, topic 11): the pace's signal swapped for a static one. In
    /// place of the fitted gain g = k/S, the pace reads g = C v / S, where v is the infoset's
    /// punishability (topic 02: how fast its player's guarantee falls per unit L-infinity
    /// sequence-space move toward an action, the least rate over the directions that cost
    /// anything) times the payoff range, given per infoset with `lab run --pace-signal`
    /// (`Solver::pace_signal`). A flat infoset (small v) then reads a small g, and the pace
    /// gives it a smaller sum, so longer steps; everything else about the pace (LO, RATE,
    /// the cap and FREE, undo) is unchanged, and the gain still sets the guess's scale. An
    /// infoset without a value (NaN: not reached by its own player at the equilibrium the
    /// values came from, or one action) is left alone by the pace.
    pub pace_pun: Option<f64>,
    /// With `pace` (`/pacegate`, topic 11 follow-up 2): a gate on where the pace acts, read
    /// from the same per-infoset file as `/pacepun` (`lab run --pace-signal`,
    /// `Solver::pace_signal`). The pace leaves alone every infoset the file gives a value of
    /// 0 or below: no shrink, no lift, no factor in its product. Every other infoset, given
    /// a value or not, is paced as without the gate, by the fitted gain; the gain, the
    /// guess's scale, the cap and undo are unchanged.
    pub pace_gate: bool,
    /// With full passes, prediction and exact restart checks: (SCALE, F): when the run goes
    /// F times as many iterations as it had at its last restart (or reanchor, or switch;
    /// counted as at least MIN, 100 unless given) without another, the guess's scale
    /// switches between the rule's and
    /// SCALE
    pub switch: Option<(f64, f64, u64)>,
    /// With `chop` (`/chop:K:abs`, topic 16): the level is K itself, in payoff units, not K
    /// times the infoset's largest regret increment: Smooth Predictive RM+ as published
    /// (Farina et al. 2023), whose floor 1 at step size eta is 1/eta in regret units. The
    /// sum is projected onto the chopped orthant directly, not floored first, and regrets
    /// start at K spread evenly.
    pub chop_abs: bool,
    /// With `restart` (`/restart:K:abs`, topic 16): the level is K itself, in payoff units:
    /// Stable Predictive RM+ as published (R0 / eta)
    pub restart_abs: bool,
    /// With full passes and prediction (`/apc:AMAX`, topic 16): APCFR+'s asymmetric step
    /// (Meng, Yang, Zhang, Ge & Gao 2025). Each infoset's guess is multiplied by
    /// 1 / (1 + alpha), alpha = min(sqrt(sum |r(t) - r(t-1)|^2 / sum |R(t+1) - R(t)|^2), AMAX)
    /// over its passes so far: r the regrets a pass adds, R the accumulated regrets (after
    /// any discount, before and after the pass)
    pub apc: Option<f64>,
    /// With full passes, prediction and the floor (`/ir`, topic 16): IR-PCFR+, the
    /// optimistic IREG-PRM+ of Zhang, Anagnostides & Sandholm (2025) at each infoset. The
    /// point played is [R + m - gamma]+ with gamma chosen so its L2 norm equals R's (m the
    /// guess), and the pass's regrets go in with the same uniform shift, <m, x> - gamma, so
    /// the norm never falls. An infoset whose R is 0 plays uniform and takes no shift.
    pub ir: bool,
    /// With full passes, prediction and the floor (`/mi[:ETA][:local]`, topic 16):
    /// MI-SPCFR+ (Meng, Zhang, Yang, Li, Ding & Gao 2026). Smooth PRM+'s chopped orthant
    /// with a floor that starts at 1/ETA (in regret units; ETA 1 unless given) and grows by
    /// 1/ETA after each iteration where |F(t) - F(t-1)|^2 exceeds (|w(t) - z(t-1)|^2 +
    /// |w(t) - z(t)|^2) / 4, F an iteration's instantaneous regrets, w the regrets before its
    /// update and z the point it played, all summed over every infoset of both players (one
    /// floor for the game); with `local`, each infoset's own floor and test.
    pub mi: Option<(f64, bool)>,
    /// With `mi` (`/mi:...:rel`, topic 14 follow-up 6 and topic 16 follow-up 5): the floor in
    /// units of each infoset's own regret scale, not payoff units: its level is the floor's
    /// count (as before: 1, plus 1 at each failed test) over ETA times the L1 size of the
    /// regrets the infoset's last pass added, so the count never falls but the level follows
    /// the infoset's regrets as they shrink; regrets start at 0 (no pass yet: level 0). The
    /// floor is then scale-free: the rule plays the same on the game with its payoffs scaled.
    pub mi_rel: bool,
    /// APDCFR+'s weights (the `wpcfr+` base, topic 16): (KAPPA, BETA). Iteration t's regrets
    /// enter with weight w(t) = t^BETA / (KAPPA + t^BETA), so the regrets are discounted by
    /// w(t - 1) / w(t) before each iteration (positive and negative alike)
    pub weights: Option<(f64, f64)>,
    /// With `unit_mass` (`/unit:K:abs`, topic 16): a restart sets each infoset's regret sum
    /// to K itself, in payoff units (Cai et al.'s unit size, with a floor of K)
    pub unit_abs: bool,
    /// With restarts that need no evaluation (`/restart-cur`, topic 16): a restart keeps
    /// the current iterate and only resets the regret sums (Cai et al. 2025's restart), in
    /// place of restarting from the average since the last one
    pub restart_current: bool,
    /// With a pace or restarts (`/margin:M`, a trial in results/stab-report.md): each
    /// discrete decision whose quantity lies within M (relative) of its threshold goes the
    /// conservative way: the pace's crawl test (g in (M LO, LO (1 - M))), its FREE test
    /// (g < FREE (1 - M)), its lift test (g > HI (1 + M)) and a shrink only by a factor
    /// below 1 - M; a restart check only when the anchor is above floor (1 + M), a candidate
    /// accepted only at or below share x anchor x (1 - M), a later candidate preferred only
    /// when below the earlier's NashConv x (1 - M), and the iterate kept (a reanchor) when
    /// its NashConv is below the candidate's x (1 + M). The same in sampled runs' exact
    /// checks; the cheap triggers (`/trigger:...`) have no margin
    pub margin: Option<f64>,
    /// With restarts (`/precise`): the restart checks evaluate NashConv with
    /// `Evaluator::precise` (double-double, a rounding error near 1e-30 x range) in place of
    /// the plain f64 passes
    pub precise: bool,
    /// With `chop` (`/chop:K:reach`, topic 16 follow-up 5): the level is K times the payoff
    /// range times the infoset's counterfactual reach (chance's and the other player's,
    /// summed over its histories, from its latest pass): Smooth PRM+'s floor in the units its
    /// counterfactual regrets come in. As with `:abs` the sum is projected directly, not
    /// floored first; regrets start at 0 (no pass yet: level 0).
    pub chop_reach: bool,
    /// With `mi` (`/mi:...:reach`, topic 16 follow-up 5): as `mi_rel`, but the unit is the
    /// payoff range times the infoset's counterfactual reach in its last pass, in place of
    /// the L1 size of the regrets that pass added
    pub mi_reach: bool,
    /// With exact restart checks (`/restart-avg:F[:G]/fresh`, topic 16 follow-up 2b): a restart
    /// starts a fresh run from the candidate, the reading of Chakrabarti, Diakonikolas & Kroer
    /// (2023) in which the new run keeps nothing: each infoset's regrets become the candidate's
    /// shares (where it has none, the current strategy's, which is what the check evaluated
    /// there) times `FRESH_TRACE` of their sum as it stood (so the candidate is what the next
    /// iteration plays, and the regrets the next pass adds outweigh it by about twelve orders),
    /// every guess is dropped, and the average strategy's sums empty and its clock starts
    /// again (iteration 1 after the restart weighs 1). The candidate is that average, the
    /// rule's own weighted average since the last restart, in place of the plain one. A
    /// reanchor (the iterate better than the candidate) keeps the regrets and starts the
    /// average again in the same way. For undiscounted rules only.
    pub restart_fresh: bool,
    /// With APDCFR+'s weights (`wpcfr+/.../wlit:LAMBDA`, topic 16 follow-up 2a): Eq. 40 of
    /// Meng et al. (2025) as printed, the weight w(t) = LAMBDA t^BETA / (KAPPA + t^BETA) on the
    /// accumulated regrets in the prediction step, [w(t) R(t) + r(t-1) / (1 + alpha)]+, as well
    /// as on the regrets each iteration adds, R(t+1) = [R(t) + w(t) r(t)]+; APCFR+'s alpha
    /// then measures |R(t+1) - R(t)| in those units. Without it, wpcfr+ reads the weight as
    /// multiplying each iteration's regrets in both steps, where LAMBDA cancels.
    pub weights_literal: Option<f64>,
}

/// With `restart_fresh`: the share of an infoset's regret sum a fresh restart leaves, spread as
/// the candidate plays
pub const FRESH_TRACE: f64 = 1e-12;

/// The realisation probability above which the support tracking counts a sequence as played
pub const SUPPORT_LEVEL: f64 = 1e-6;

/// The smallest product of pace factors an infoset may reach (audit finding 6): the undo,
/// `/pacehold` and the refund multiply its regrets by the product's inverse, which must stay
/// far from overflow (1 / PACE_MIN times a regret sum below 1e100 is finite). No recorded run
/// came near: the smallest product in 48 games x 20,000 UCF iterations was 2.5e-3.
pub const PACE_MIN: f64 = 1e-200;

/// What decides a restart from the average since the last one
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trigger {
    /// The candidates' exact NashConv, against the NashConv at the last restart
    Exact,
    /// A bound on the average's NashConv from the regrets the iterations since the last
    /// restart added (unfloored and undiscounted): the sum over infosets of the largest
    /// positive one, over the number of iterations (Zinkevich et al. 2007), against the
    /// bound at the last restart. Needs no evaluation, so it costs nothing.
    Bound,
    /// No check at all: restart from the average after N iterations, then 2N, 4N and so on
    Double(u64),
    /// The step the regrets take in an iteration (L1 over every action, of the regrets as
    /// stored: discounted and floored), as the mean of the last two iterations' steps (which
    /// cancels a cycle of period two), against its value at the last restart (topic 09, after
    /// Cai et al. 2025, who restart when the step in regret space falls below a threshold
    /// that halves at each restart). Checked on the exact checks' schedule; needs no
    /// evaluation.
    Step,
}

/// The guess predictive regret matching adds to the accumulated regrets, under sampling
///
/// With full passes it is always the regrets the last iteration added. Under sampling
/// that is a noisy estimate, and these are the alternatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess {
    pub source: GuessSource,
    /// Each finished iteration's estimate enters the guess with this weight, the rest
    /// carried over (1 = only the last iteration; iterations an infoset wasn't visited in
    /// count as zero)
    pub smooth: f64,
    /// The guess is multiplied by this before it is added
    pub scale: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GuessSource {
    /// What this iteration has added so far, or the last iteration that added anything
    /// (the original behaviour)
    Current,
    /// What the last finished iteration added
    Previous,
    /// The regrets the baseline implies at each history visited: each action's baseline
    /// value against the strategy's, with no sampled value in it
    Baseline,
}

impl Default for Guess {
    fn default() -> Guess {
        Guess { source: GuessSource::Current, smooth: 1.0, scale: 1.0 }
    }
}

impl Guess {
    /// `cur`, `prev` or `base`, then optionally `:SMOOTH` and `:SCALE`
    fn parse(text: &str) -> Result<Guess, String> {
        let fields: Vec<&str> = text.split(':').collect();
        let source = match fields[0] {
            "cur" => GuessSource::Current,
            "prev" => GuessSource::Previous,
            "base" => GuessSource::Baseline,
            _ => return Err(format!("Unknown guess: {} (cur, prev or base)", text)),
        };
        if fields.len() > 3 {
            return Err(format!("Too many fields in guess:{}", text));
        }
        let number = |i: usize, default: f64| -> Result<f64, String> {
            fields.get(i).map_or(Ok(default), |s| s.parse().map_err(|_| format!("Bad number in guess:{}", text)))
        };
        let (smooth, scale) = (number(1, 1.0)?, number(2, 1.0)?);
        if !(smooth > 0.0 && smooth <= 1.0) || !(scale >= 0.0) {
            return Err(format!("guess:{}: the smoothing is in (0, 1] and the scale at least 0", text));
        }
        if source == GuessSource::Current && smooth != 1.0 {
            return Err(String::from("The current iteration's guess can't be smoothed: use prev"));
        }
        Ok(Guess { source, smooth, scale })
    }

    fn label(&self) -> String {
        let source = match self.source {
            GuessSource::Current => "cur",
            GuessSource::Previous => "prev",
            GuessSource::Baseline => "base",
        };
        match (self.smooth, self.scale) {
            (_, scale) if scale != 1.0 => format!("{}:{}:{}", source, self.smooth, scale),
            (1.0, _) => source.to_string(),
            (smooth, _) => format!("{}:{}", source, smooth),
        }
    }
}

/// Hyperparameter schedules (Zhang, McAleer & Sandholm 2026): over `horizon` iterations
/// gamma falls from `gamma` by 5 and, with `regrets`, alpha rises from 1 to 4 and beta
/// falls from -1 to -3. The factor that carries regrets from iteration t to t + 1 uses the
/// exponents at t; past the horizon they stay at their last values.
///
/// Iteration t weighs t^gamma(t) in the average, which is how OpenSpiel's DCFR (which the
/// paper's code builds on) weighs it. The paper prints the average as a sum that shrinks
/// by (t / (t + 1))^gamma before each addition. The two agree while gamma is fixed, but not
/// once it moves: as printed, the weights keep growing like t^25 to t^30, and a larger
/// starting gamma does worse on Kuhn, Leduc and Liar's dice, the opposite of what the
/// paper reports. With t^gamma(t) the weights peak around a third of the way in and the
/// paper's ordering comes out. `as_printed` selects the printed form.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    /// gamma at the start (the paper's settings: 30 or 15)
    pub gamma: f64,
    /// Schedule alpha and beta too (HS-DCFR); otherwise regrets aren't discounted (HS-PCFR+)
    pub regrets: bool,
    /// The run's length in iterations, which the schedules are fitted to. 0 = not set yet.
    pub horizon: u64,
    /// Average with the shrinking sum the paper prints, not t^gamma(t)
    pub as_printed: bool,
}

impl Schedule {
    fn progress(&self, t: u64) -> f64 {
        assert!(self.horizon > 0, "A scheduled rule needs its horizon (the run's iterations)");
        t.min(self.horizon) as f64 / self.horizon as f64
    }

    pub fn alpha(&self, t: u64) -> f64 {
        1.0 + 3.0 * self.progress(t)
    }

    pub fn beta(&self, t: u64) -> f64 {
        -1.0 - 2.0 * self.progress(t)
    }

    pub fn gamma(&self, t: u64) -> f64 {
        self.gamma - 5.0 * self.progress(t)
    }
}

/// Magnetic mirror descent with the entropy mirror map, applied at every infoset (Sokota
/// et al. 2023): pi' ∝ [pi · magnet^(alpha eta) · exp(eta q)]^(1 / (1 + alpha eta)), where
/// q(a) is the value of a given that the infoset was reached. Every infoset of both
/// players updates from the same strategies.
#[derive(Clone, Debug, PartialEq)]
pub struct Mmd {
    /// Step size
    pub eta: f64,
    /// Temperature: how hard the magnet pulls
    pub alpha: f64,
    /// Divide both by sqrt(t), which takes the iterates to an equilibrium of the game
    /// itself; fixed, they go to the one regularised by `alpha`
    pub anneal: bool,
    /// The magnet starts uniform. 0 keeps it there; otherwise it follows the iterates:
    /// magnet' ∝ magnet^(1 - rate) · pi'^rate
    pub magnet_rate: f64,
}

/// How many iterations a fitted guess's running means are over, at most
const FIT_MEMORY: u32 = 1000;

/// Names for whole rules; anything else is spelled out
const PRESETS: &[&str] = &["cfr", "linear", "dcfr", "plus", "pcfr+", "dcfr+", "pdcfr+", "wpcfr+"];

impl Rule {
    pub fn vanilla() -> Rule {
        Rule {
            alpha: None,
            beta: None,
            gamma: 0.0,
            floor: false,
            predict: false,
            delay: 0,
            simultaneous: false,
            schedule: None,
            mmd: None,
            initial: None,
            guess: Guess::default(),
            guess_at: false,
            pull: None,
            sum_at: None,
            local: false,
            soft_floor: None,
            fit: false,
            shrink: None,
            chop: None,
            restart: None,
            greedy: None,
            average_restart: None,
            check_growth: 1.2,
            observe: false,
            sparse: false,
            trend: false,
            rescale: false,
            restart_mass: None,
            rollback: None,
            extrapolate: None,
            restart_cap: None,
            warmup: None,
            free_check: None,
            trigger: Trigger::Exact,
            stable: None,
            stable_share: None,
            stable_level: None,
            unit_mass: None,
            adapt: None,
            gain: None,
            gain_projected: false,
            gain_pooled: false,
            fit_min: None,
            fit_skip: false,
            gain_noguess: false,
            gain_times: false,
            pace: None,
            pace_undo: false,
            pace_refund: false,
            pace_cap: None,
            pace_cap_free: None,
            pace_from: None,
            undo_peak: false,
            undo_add: false,
            undo_win: None,
            pace_hold: None,
            pace_wait: None,
            pace_sym: false,
            pace_grow: None,
            pace_free_history: None,
            pace_exempt: None,
            pace_free_flip: None,
            pace_grow_off: false,
            pace_grow_test: None,
            pace_grow_coin: None,
            pace_grow_from: None,
            pace_sig: None,
            pace_pun: None,
            pace_gate: false,
            flip: None,
            switch: None,
            chop_abs: false,
            restart_abs: false,
            apc: None,
            ir: false,
            mi: None,
            mi_rel: false,
            weights: None,
            unit_abs: false,
            restart_current: false,
            margin: None,
            precise: false,
            chop_reach: false,
            mi_reach: false,
            restart_fresh: false,
            weights_literal: None,
        }
    }

    pub fn linear() -> Rule {
        Rule { alpha: Some(1.0), beta: Some(1.0), gamma: 1.0, ..Rule::vanilla() }
    }

    pub fn discounted() -> Rule {
        Rule { alpha: Some(1.5), beta: Some(0.0), gamma: 2.0, ..Rule::vanilla() }
    }

    /// Regret matching+ with linear averaging: CFR+ without the averaging delay
    pub fn plus() -> Rule {
        Rule { gamma: 1.0, floor: true, ..Rule::vanilla() }
    }

    /// Predictive CFR+ with quadratic averaging (Farina, Kroer & Sandholm 2021)
    pub fn predictive_plus() -> Rule {
        Rule { gamma: 2.0, floor: true, predict: true, ..Rule::vanilla() }
    }

    /// DCFR+: discounted and floored, with the exponents AutoCFR's search found
    /// (Xu et al. 2022, as given by Xu et al. 2024)
    pub fn discounted_plus() -> Rule {
        Rule { alpha: Some(1.5), gamma: 4.0, floor: true, ..Rule::vanilla() }
    }

    /// PDCFR+ (Xu et al. 2024): discounted, floored and predictive
    pub fn predictive_discounted_plus() -> Rule {
        Rule { alpha: Some(2.3), gamma: 5.0, floor: true, predict: true, ..Rule::vanilla() }
    }

    /// APDCFR+'s weights and averaging without its asymmetric step (Meng et al. 2025,
    /// Eq. 40-41): regrets weighted by t^1.5 / (500 + t^1.5), the average by t^2.5. APDCFR+
    /// is `wpcfr+/apc:9`. (Their lambda, 20, scales every weight alike and drops out.)
    pub fn weighted_predictive_plus() -> Rule {
        Rule { weights: Some((500.0, 1.5)), gamma: 2.5, floor: true, predict: true, ..Rule::vanilla() }
    }

    fn preset(name: &str) -> Option<Rule> {
        Some(match name {
            "cfr" | "vanilla" => Rule::vanilla(),
            "linear" | "lcfr" => Rule::linear(),
            "dcfr" | "discounted" => Rule::discounted(),
            "plus" => Rule::plus(),
            "pcfr+" => Rule::predictive_plus(),
            "dcfr+" => Rule::discounted_plus(),
            "pdcfr+" => Rule::predictive_discounted_plus(),
            "wpcfr+" => Rule::weighted_predictive_plus(),
            _ => return None,
        })
    }

    /// A base, then modifiers after slashes.
    ///
    /// Bases: `cfr`, `linear`, `dcfr`, `plus`, `pcfr+`, `dcfr+`, `pdcfr+`;
    /// `dcfr:ALPHA:BETA:GAMMA` with `-` for an exponent that never discounts, and a
    /// trailing `+` to floor regrets at 0; `hs-dcfr[:GAMMA[:HORIZON]]` and
    /// `hs-pcfr+[:GAMMA[:HORIZON]]` (gamma starts at 30 unless given); `mmd[:ETA:ALPHA]`
    /// (annealed), `mmd-fixed[:ETA:ALPHA]`, `mmd-moving[:ETA:ALPHA:RATE]`.
    ///
    /// Modifiers: `/predict`, `/delay:N`, `/sim`, `/initial:F`, and for the scheduled rules `/eq3`.
    pub fn parse(text: &str) -> Result<Rule, String> {
        let mut parts = text.split('/');
        let base = parts.next().unwrap_or("");
        let number = |s: &str| -> Result<f64, String> { s.parse().map_err(|_| format!("Bad number in {}: {}", text, s)) };
        let fields: Vec<&str> = base.split(':').collect();
        let mut rule = if let Some(rule) = Rule::preset(base) {
            rule
        } else if fields[0] == "hs-dcfr" || fields[0] == "hs-pcfr+" {
            if fields.len() > 3 {
                return Err(format!("Too many fields in {}", text));
            }
            let schedule = Schedule {
                gamma: fields.get(1).map(|g| number(g)).transpose()?.unwrap_or(30.0),
                regrets: fields[0] == "hs-dcfr",
                horizon: match fields.get(2) {
                    Some(n) => n.parse().map_err(|_| format!("Bad horizon in {}: {}", text, n))?,
                    None => 0,
                },
                as_printed: false,
            };
            let floor = !schedule.regrets;
            Rule { floor, predict: floor, schedule: Some(schedule), ..Rule::vanilla() }
        } else if fields[0].starts_with("mmd") {
            let defaults: &[f64] = match fields[0] {
                "mmd" => &[1.0, 1.0],
                "mmd-fixed" => &[0.1, 1.0],
                "mmd-moving" => &[0.1, 1.0, 0.05],
                _ => return Err(format!("Unknown algorithm: {}", text)),
            };
            let mut values = defaults.to_vec();
            if fields.len() > 1 {
                if fields.len() != 1 + defaults.len() {
                    return Err(format!("{} takes {} numbers", fields[0], defaults.len()));
                }
                values = fields[1..].iter().map(|f| number(f)).collect::<Result<_, _>>()?;
            }
            if values.iter().any(|&v| v <= 0.0 || v.is_nan()) {
                return Err(format!("{}'s numbers must be positive", text));
            }
            let mmd = Mmd {
                eta: values[0],
                alpha: values[1],
                anneal: fields[0] == "mmd",
                magnet_rate: values.get(2).copied().unwrap_or(0.0),
            };
            Rule { simultaneous: true, mmd: Some(mmd), ..Rule::vanilla() }
        } else {
            let (body, floor) = match base.strip_suffix('+') {
                Some(body) => (body, true),
                None => (base, false),
            };
            let mut rule = match Rule::preset(body) {
                Some(rule) => rule,
                None => {
                    let fields: Vec<&str> = body.split(':').collect();
                    if fields.len() != 4 || fields[0] != "dcfr" {
                        return Err(format!("Unknown algorithm: {}", text));
                    }
                    let exponent = |s: &str| -> Result<Option<f64>, String> { if s == "-" { Ok(None) } else { number(s).map(Some) } };
                    Rule { alpha: exponent(fields[1])?, beta: exponent(fields[2])?, gamma: exponent(fields[3])?.unwrap_or(0.0), ..Rule::vanilla() }
                }
            };
            rule.floor |= floor;
            rule
        };
        for modifier in parts {
            if rule.mmd.is_some() {
                return Err(format!("{} takes no modifiers", base));
            }
            match modifier.split_once(':') {
                None if modifier == "predict" => rule.predict = true,
                None if modifier == "sim" => rule.simultaneous = true,
                None if modifier == "eq3" && rule.schedule.is_some() => rule.schedule.as_mut().unwrap().as_printed = true,
                None if modifier == "local" => rule.local = true,
                None if modifier == "fit" => rule.fit = true,
                None if modifier == "shrink" => rule.shrink = Some(1.0),
                None if modifier == "greedy" => rule.greedy = Some(1.0),
                Some(("greedy", f)) => {
                    rule.greedy = Some(number(f).ok().filter(|&f| f >= 0.0).ok_or_else(|| format!("{}: a weight floor is a multiple of the mean weight, at least 0", text))?)
                }
                Some(("chop", k)) => {
                    let (k, abs, reach) = match (k.strip_suffix(":abs"), k.strip_suffix(":reach")) {
                        (Some(k), _) => (k, true, false),
                        (None, Some(k)) => (k, false, true),
                        (None, None) => (k, false, false),
                    };
                    rule.chop = Some(number(k).ok().filter(|&k| k >= 0.0 && (!(abs || reach) || k > 0.0)).ok_or_else(|| format!("{}: chopping takes a multiple of the regret scale, at least 0 (a level above 0 with abs or reach)", text))?);
                    rule.chop_abs = abs;
                    rule.chop_reach = reach;
                }
                Some(("restart", k)) => {
                    let (k, abs) = match k.strip_suffix(":abs") {
                        Some(k) => (k, true),
                        None => (k, false),
                    };
                    rule.restart = Some(number(k).ok().filter(|&k| k > 0.0).ok_or_else(|| format!("{}: restarting takes a multiple of the regret scale, above 0", text))?);
                    rule.restart_abs = abs;
                }
                Some(("apc", m)) => {
                    rule.apc = Some(number(m).ok().filter(|&m| m >= 0.0 && m.is_finite()).ok_or_else(|| format!("{}: apc takes AMAX, the largest alpha, at least 0", text))?)
                }
                None if modifier == "ir" => rule.ir = true,
                None if modifier == "mi" => rule.mi = Some((1.0, false)),
                Some(("mi", spec)) => {
                    let bad = || format!("{}: mi takes [ETA][:local][:rel or :reach], ETA above 0", text);
                    let mut parts: Vec<&str> = spec.split(':').collect();
                    let (mut local, mut rel, mut reach) = (false, false, false);
                    while let Some(&last) = parts.last() {
                        match last {
                            "local" if !local => local = true,
                            "rel" if !rel && !reach => rel = true,
                            "reach" if !reach && !rel => reach = true,
                            "rel" | "reach" => return Err(bad()),
                            _ => break,
                        }
                        parts.pop();
                    }
                    rule.mi_reach = reach;
                    let eta = match parts[..] {
                        [] => 1.0,
                        [eta] => number(eta).ok().filter(|&e| e > 0.0 && e.is_finite()).ok_or_else(bad)?,
                        _ => return Err(bad()),
                    };
                    rule.mi = Some((eta, local));
                    rule.mi_rel = rel;
                }
                None if modifier == "restart-cur" => rule.restart_current = true,
                None if modifier == "fresh" => rule.restart_fresh = true,
                Some(("wlit", l)) => {
                    rule.weights_literal = Some(number(l).ok().filter(|&l| l > 0.0 && l.is_finite()).ok_or_else(|| format!("{}: wlit takes LAMBDA, above 0", text))?)
                }
                None if modifier == "precise" => rule.precise = true,
                Some(("margin", m)) => {
                    rule.margin = Some(number(m).ok().filter(|&m| (0.0..0.1).contains(&m)).ok_or_else(|| format!("{}: margin takes a relative margin in [0, 0.1)", text))?)
                }
                None if modifier == "observe" => rule.observe = true,
                None if modifier == "sparse" => rule.sparse = true,
                None if modifier == "freecheck" => rule.free_check = Some(false),
                Some(("freecheck", "every")) => rule.free_check = Some(true),
                None if modifier == "trend" => rule.trend = true,
                None if modifier == "rescale" => rule.rescale = true,
                Some(("mass", spec)) => {
                    let (k, r) = match spec.split_once(':') {
                        Some((k, r)) => (k, Some(r)),
                        None => (spec, None),
                    };
                    let k = number(k).ok().filter(|&k| k > 0.0).ok_or_else(|| format!("{}: a restart's mass is a multiple of the regret total, above 0", text))?;
                    let r = match r {
                        Some(r) => number(r).ok().filter(|&r| r >= 1.0).ok_or_else(|| format!("{}: a restart's mass applies when the iterate is at least R times the candidate, R at least 1", text))?,
                        None => 0.0,
                    };
                    rule.restart_mass = Some((k, r));
                }
                Some(("rollback", r)) => {
                    rule.rollback = Some(number(r).ok().filter(|&r| r > 1.0).ok_or_else(|| format!("{}: rolling back takes a multiple of the last stretch between restarts, above 1", text))?)
                }
                Some(("warmup", n)) => rule.warmup = Some(n.parse().ok().filter(|&n| n >= 1).ok_or_else(|| format!("{}: a warm-up is a whole number of iterations, at least 1", text))?),
                Some(("cap", k)) => rule.restart_cap = Some(k.parse().map_err(|_| format!("{}: a cap is a whole number of restarts", text))?),
                Some(("trigger", "bound")) => rule.trigger = Trigger::Bound,
                Some(("trigger", "step")) => rule.trigger = Trigger::Step,
                Some(("stable", spec)) => {
                    let bad = || format!("{}: a support-stability trigger takes K[:once], K a whole number of iterations, at least 1", text);
                    let (k, once) = match spec.split_once(':') {
                        Some((k, "once")) => (k, true),
                        Some(_) => return Err(bad()),
                        None => (spec, false),
                    };
                    rule.stable = Some((k.parse().ok().filter(|&k| k >= 1).ok_or_else(bad)?, once));
                }
                Some(("stableshare", s)) => {
                    rule.stable_share = Some(number(s).ok().filter(|&s| s > 0.0 && s < 1.0).ok_or_else(|| format!("{}: the support gate's share is a fraction of the sequences, in (0, 1)", text))?)
                }
                Some(("stablelevel", l)) => {
                    rule.stable_level = Some(number(l).ok().filter(|&l| l > 0.0 && l < 1.0).ok_or_else(|| format!("{}: the support gate's level is a realisation probability, in (0, 1)", text))?)
                }
                Some(("unit", k)) => {
                    let (k, abs) = match k.strip_suffix(":abs") {
                        Some(k) => (k, true),
                        None => (k, false),
                    };
                    rule.unit_mass = Some(number(k).ok().filter(|&k| k > 0.0).ok_or_else(|| format!("{}: a restart's unit mass is a multiple of the last pass's regrets, above 0", text))?);
                    rule.unit_abs = abs;
                }
                Some(("trigger", "double")) => rule.trigger = Trigger::Double(10),
                Some(("trigger", t)) if t.starts_with("double:") => {
                    rule.trigger = Trigger::Double(t["double:".len()..].parse().ok().filter(|&n| n >= 1).ok_or_else(|| format!("{}: doubling starts from a whole number of iterations, at least 1", text))?)
                }
                Some(("restart-avg", fields)) => {
                    let (f, growth) = fields.split_once(':').unwrap_or((fields, "1.2"));
                    rule.average_restart = Some(number(f).ok().filter(|&f| f > 0.0 && f < 1.0).ok_or_else(|| format!("{}: restarting from the average takes a share of the NashConv, between 0 and 1", text))?);
                    rule.check_growth = number(growth).ok().filter(|&g| g >= 1.0).ok_or_else(|| format!("{}: checks are spaced by a factor of at least 1", text))?;
                }
                Some(("extrapolate", fields)) => {
                    let whole = |n: &str| n.parse::<u32>().ok();
                    let pair = fields.split_once(':').and_then(|(m, every)| Some((whole(m)?, whole(every)?)));
                    rule.extrapolate = Some(pair.filter(|&(m, every)| m >= 2 && every >= 1).ok_or_else(|| format!("{}: extrapolating takes SNAPSHOTS:SPACING, at least 2 and 1", text))?)
                }
                Some(("shrink", k)) => {
                    rule.shrink = Some(number(k).ok().filter(|&k| k > 0.0).ok_or_else(|| format!("{}: shrinking weighs the noise by a factor above 0", text))?)
                }
                Some(("guess", g)) => rule.guess = Guess::parse(g)?,
                Some(("pull", c)) => {
                    rule.pull = Some(number(c).ok().filter(|&c| c > 0.0 && c.is_finite()).ok_or_else(|| format!("{}: a pull takes its constant, above 0", text))?)
                }
                Some((kind @ ("adapt" | "flip"), spec)) => {
                    let (m, low) = spec.split_once(':').unwrap_or((spec, "0"));
                    let m = m.parse::<u32>().ok().filter(|&m| m >= 1);
                    let low = number(low).ok().filter(|&l| (0.0..=1.0).contains(&l));
                    let pair = Some(m.zip(low).ok_or_else(|| format!("{}: {} takes MEMORY[:LOW], at least 1 iteration and LOW in [0, 1]", text, kind))?);
                    if kind == "adapt" {
                        rule.adapt = pair;
                    } else {
                        rule.flip = pair;
                    }
                }
                Some((key @ ("gain" | "gainp"), spec)) => {
                    let parts: Vec<&str> = spec.split(':').collect();
                    let bad = || format!("{}: {} takes MEMORY[:C[:mass][:pooled][:noguess][:times]], at least 1 iteration and C in (0, 1]", text, key);
                    let m = parts[0].parse::<u32>().ok().filter(|&m| m >= 1).ok_or_else(bad)?;
                    let c = match parts.get(1) {
                        Some(c) => number(c).ok().filter(|&c| c > 0.0 && c <= 1.0).ok_or_else(bad)?,
                        None => 0.8,
                    };
                    let mut mass = false;
                    for flag in parts.iter().skip(2) {
                        match *flag {
                            "mass" if !mass => mass = true,
                            "pooled" if !rule.gain_pooled => rule.gain_pooled = true,
                            "noguess" if !rule.gain_noguess => rule.gain_noguess = true,
                            "times" if !rule.gain_times => rule.gain_times = true,
                            _ => return Err(bad()),
                        }
                    }
                    rule.gain = Some((m, c, mass));
                    rule.gain_projected = key == "gainp";
                }
                Some(("fitmin", spec)) => {
                    rule.fit_min = Some(number(spec).ok().filter(|&x| x > 0.0 && x <= 1e-9)
                        .ok_or_else(|| format!("{}: fitmin takes X, the least move the gain's fit reads, above 0 and at most 1e-9", text))?);
                }
                None if modifier == "fitskip" => rule.fit_skip = true,
                Some(("pace", spec)) => {
                    let mut parts: Vec<&str> = spec.split(':').collect();
                    let bad = || format!("{}: pace takes LO[:HI[:RATE]][:refund][:undo], LO at least 0, HI 0 (none) or above LO, RATE in (0, 1), LO or HI above 0, and HI with refund", text);
                    while parts.len() > 1 {
                        match parts.last() {
                            Some(&"undo") if !rule.pace_undo => rule.pace_undo = true,
                            Some(&"refund") if !rule.pace_refund => rule.pace_refund = true,
                            _ => break,
                        }
                        parts.pop();
                    }
                    if parts.len() > 3 {
                        return Err(bad());
                    }
                    let low = number(parts[0]).ok().filter(|&l| l >= 0.0 && l.is_finite()).ok_or_else(bad)?;
                    let high = match parts.get(1) {
                        Some(h) => number(h).ok().filter(|&h| h == 0.0 || (h > low && h.is_finite())).ok_or_else(bad)?,
                        None => 0.0,
                    };
                    let rate = match parts.get(2) {
                        Some(r) => number(r).ok().filter(|&r| r > 0.0 && r < 1.0).ok_or_else(bad)?,
                        None => 0.5,
                    };
                    // neither bound: nothing to do; a refund is a lift's
                    if (low == 0.0 && high == 0.0) || (rule.pace_refund && high == 0.0) {
                        return Err(bad());
                    }
                    rule.pace = Some((low, (high > 0.0).then_some(high), rate));
                }
                Some(("pacecap", spec)) => {
                    let bad = || format!("{}: pacecap takes CAP[:FREE], CAP at least 1 and FREE above 0", text);
                    let (cap, free) = match spec.split_once(':') {
                        Some((cap, free)) => (cap, Some(number(free).ok().filter(|&f| f > 0.0 && f.is_finite()).ok_or_else(bad)?)),
                        None => (spec, None),
                    };
                    rule.pace_cap = Some(number(cap).ok().filter(|&c| c >= 1.0 && c.is_finite()).ok_or_else(bad)?);
                    rule.pace_cap_free = free;
                }
                Some(("pacehold", spec)) => {
                    let parts: Vec<&str> = spec.split(':').collect();
                    let pair = match parts[..] {
                        [f] => number(f).ok().map(|f| (f, 100)),
                        [f, m] => number(f).ok().zip(m.parse::<u64>().ok()),
                        _ => None,
                    };
                    rule.pace_hold = Some(pair.filter(|&(f, m)| f > 0.0 && f.is_finite() && m >= 1)
                        .ok_or_else(|| format!("{}: pacehold takes F[:MIN], F above 0 and MIN at least 1", text))?);
                }
                None if modifier == "pacesym" => rule.pace_sym = true,
                Some(("pacegrow", spec)) => {
                    let bad = || format!("{}: pacegrow takes M:W:F[:MAX], 1 <= M <= W <= 64, F above 1 and MAX at least F", text);
                    let parts: Vec<&str> = spec.split(':').collect();
                    if parts.len() < 3 || parts.len() > 4 {
                        return Err(bad());
                    }
                    let m = parts[0].parse::<u32>().map_err(|_| bad())?;
                    let w = parts[1].parse::<u32>().map_err(|_| bad())?;
                    let f = number(parts[2]).map_err(|_| bad())?;
                    let max = match parts.get(3) {
                        Some(x) => number(x).map_err(|_| bad())?,
                        None => 100.0,
                    };
                    if !(m >= 1 && m <= w && w <= 64 && f > 1.0 && f.is_finite() && max >= f && max.is_finite()) {
                        return Err(bad());
                    }
                    rule.pace_grow = Some((m, w, f, max));
                }
                Some(("pacefreeh", spec)) => {
                    let bad = || format!("{}: pacefreeh takes T:N[:g], T above 0 and N at least 1", text);
                    let parts: Vec<&str> = spec.split(':').collect();
                    let on_g = match parts[..] {
                        [_, _] => false,
                        [_, _, "g"] => true,
                        _ => return Err(bad()),
                    };
                    let t = number(parts[0]).ok().filter(|&t| t > 0.0 && t.is_finite()).ok_or_else(bad)?;
                    let n = parts[1].parse::<u32>().ok().filter(|&n| n >= 1).ok_or_else(bad)?;
                    rule.pace_free_history = Some((t, n, on_g));
                }
                Some(("paceexempt", spec)) => {
                    let bad = || format!("{}: paceexempt takes STEP:GLO:GHI, GLO at most GHI", text);
                    let parts: Vec<&str> = spec.split(':').collect();
                    if parts.len() != 3 {
                        return Err(bad());
                    }
                    let step = parts[0].parse::<u64>().map_err(|_| bad())?;
                    let lo = number(parts[1]).map_err(|_| bad())?;
                    let hi = number(parts[2]).map_err(|_| bad())?;
                    if !(lo <= hi) {
                        return Err(bad());
                    }
                    rule.pace_exempt = Some((step, lo, hi));
                }
                Some(("pacefreeflip", spec)) => {
                    let bad = || format!("{}: pacefreeflip takes FRAC:W, FRAC in [0, 1] and 1 <= W <= 64", text);
                    let (frac, w) = spec.split_once(':').ok_or_else(bad)?;
                    let frac = number(frac).ok().filter(|&f| (0.0..=1.0).contains(&f)).ok_or_else(bad)?;
                    let w = w.parse::<u32>().ok().filter(|&w| (1..=64).contains(&w)).ok_or_else(bad)?;
                    rule.pace_free_flip = Some((frac, w));
                }
                None if modifier == "pacegrowoff" => rule.pace_grow_off = true,
                None if modifier == "pacegate" => rule.pace_gate = true,
                None if modifier == "guessat" => rule.guess_at = true,
                Some(("sumat", spec)) => {
                    rule.sum_at = Some(spec.parse::<u64>().ok().filter(|&n| n >= 1)
                        .ok_or_else(|| format!("{}: sumat takes N, the iteration it starts at, at least 1", text))?);
                }
                Some(("pacefrom", spec)) => {
                    rule.pace_from = Some(spec.parse::<u64>().ok().filter(|&n| n >= 1)
                        .ok_or_else(|| format!("{}: pacefrom takes N, the iteration the pace starts at, at least 1", text))?);
                }
                None if modifier == "undopeak" => rule.undo_peak = true,
                None if modifier == "undoadd" => rule.undo_add = true,
                Some(("undowin", spec)) => {
                    let bad = || format!("{}: undowin takes A:B, the iterations from A up to but not including B, A at most B, and inf for no end", text);
                    let (from, to) = spec.split_once(':').ok_or_else(bad)?;
                    let from = from.parse::<u64>().map_err(|_| bad())?;
                    let to = if to == "inf" { u64::MAX } else { to.parse::<u64>().map_err(|_| bad())? };
                    if from > to {
                        return Err(bad());
                    }
                    rule.undo_win = Some((from, to));
                }
                Some(("pacegrowtest", spec)) => {
                    let bad = || format!("{}: pacegrowtest takes W:Q:B[:pooled][:double], W at least 1, Q above 0 and B at least 0", text);
                    let parts: Vec<&str> = spec.split(':').collect();
                    if parts.len() < 3 {
                        return Err(bad());
                    }
                    let w = parts[0].parse::<u32>().ok().filter(|&w| w >= 1).ok_or_else(bad)?;
                    let q = number(parts[1]).ok().filter(|&q| q > 0.0 && q.is_finite()).ok_or_else(bad)?;
                    let b = number(parts[2]).ok().filter(|&b| b >= 0.0 && b.is_finite()).ok_or_else(bad)?;
                    let (mut pooled, mut double) = (false, false);
                    for flag in &parts[3..] {
                        match *flag {
                            "pooled" if !pooled && !double => pooled = true,
                            "double" if !double => double = true,
                            _ => return Err(bad()),
                        }
                    }
                    rule.pace_grow_test = Some((w, q, b, pooled, double));
                }
                Some(("pacegrowcoin", spec)) => {
                    let bad = || format!("{}: pacegrowcoin takes P:SEED[:own], P in [0, 1] and SEED a whole number", text);
                    let parts: Vec<&str> = spec.split(':').collect();
                    let own = match parts[..] {
                        [_, _] => false,
                        [_, _, "own"] => true,
                        _ => return Err(bad()),
                    };
                    let p = number(parts[0]).ok().filter(|p| (0.0..=1.0).contains(p)).ok_or_else(bad)?;
                    let seed = parts[1].parse::<u64>().map_err(|_| bad())?;
                    rule.pace_grow_coin = Some((p, seed, own));
                }
                Some(("pacegrowfrom", spec)) => {
                    rule.pace_grow_from = Some(spec.parse::<u64>().ok().filter(|&n| n >= 1)
                        .ok_or_else(|| format!("{}: pacegrowfrom takes N, the iterations before any growth starts, a whole number at least 1", text))?);
                }
                Some(("pacesig", spec)) => {
                    rule.pace_sig = Some(number(spec).ok().filter(|&z| z > 0.0 && z.is_finite())
                        .ok_or_else(|| format!("{}: pacesig takes Z, above 0", text))?);
                }
                Some(("pacepun", spec)) => {
                    rule.pace_pun = Some(number(spec).ok().filter(|&c| c > 0.0 && c.is_finite())
                        .ok_or_else(|| format!("{}: pacepun takes C, above 0", text))?);
                }
                Some(("pacewait", spec)) => {
                    rule.pace_wait = Some(spec.parse::<u32>().ok().filter(|&n| n >= 1)
                        .ok_or_else(|| format!("{}: pacewait takes N, at least 1 pass", text))?);
                }
                Some(("switch", spec)) => {
                    let parts: Vec<&str> = spec.split(':').collect();
                    let triple = match parts[..] {
                        [k, f] => number(k).ok().zip(number(f).ok()).map(|(k, f)| (k, f, 100)),
                        [k, f, m] => number(k).ok().zip(number(f).ok()).zip(m.parse::<u64>().ok()).map(|((k, f), m)| (k, f, m)),
                        _ => None,
                    };
                    rule.switch = Some(triple.filter(|&(k, f, m)| k >= 0.0 && f > 0.0 && m >= 1).ok_or_else(|| format!("{}: switching takes SCALE:F[:MIN], SCALE at least 0, F above 0 and MIN at least 1", text))?)
                }
                Some(("floor", k)) => {
                    rule.soft_floor = Some(number(k).ok().filter(|&k| k >= 0.0).ok_or_else(|| format!("{}: a floor is a multiple of the noise, at least 0", text))?)
                }
                Some(("delay", n)) => rule.delay = n.parse().map_err(|_| format!("Bad delay in {}: {}", text, n))?,
                Some(("initial", f)) => {
                    rule.initial = Some(number(f).ok().filter(|&f| f > 0.0 && f < 1.0).ok_or_else(|| format!("{}: an initial discount is a factor between 0 and 1", text))?)
                }
                _ => return Err(format!("Unknown modifier in {}: {}", text, modifier)),
            }
        }
        Ok(rule)
    }

    /// The text `parse` reads back
    pub fn label(&self) -> String {
        if let Some(mmd) = &self.mmd {
            return match (mmd.anneal, mmd.magnet_rate > 0.0) {
                (true, _) => format!("mmd:{}:{}", mmd.eta, mmd.alpha),
                (false, false) => format!("mmd-fixed:{}:{}", mmd.eta, mmd.alpha),
                (false, true) => format!("mmd-moving:{}:{}:{}", mmd.eta, mmd.alpha, mmd.magnet_rate),
            };
        }
        // the rule without its modifiers, by name if it has one
        let mut core = Rule { delay: 0, simultaneous: false, initial: None, guess: Guess::default(), guess_at: false, pull: None, sum_at: None, local: false, soft_floor: None, fit: false, shrink: None, chop: None, restart: None, greedy: None, average_restart: None, check_growth: 1.2, observe: false, sparse: false, trend: false, rescale: false, restart_mass: None, rollback: None, extrapolate: None, restart_cap: None, warmup: None, free_check: None, trigger: Trigger::Exact, stable: None, stable_share: None, stable_level: None, unit_mass: None, adapt: None, flip: None, gain: None, gain_projected: false, gain_pooled: false, fit_min: None, fit_skip: false, gain_noguess: false, gain_times: false, pace: None, pace_undo: false, pace_refund: false, pace_cap: None, pace_cap_free: None, pace_from: None, undo_peak: false, undo_add: false, undo_win: None, pace_hold: None, pace_wait: None, pace_sym: false, pace_grow: None, pace_free_history: None, pace_exempt: None, pace_free_flip: None, pace_grow_off: false, pace_grow_test: None, pace_grow_coin: None, pace_grow_from: None, pace_sig: None, pace_pun: None, pace_gate: false, switch: None, chop_abs: false, restart_abs: false, apc: None, ir: false, mi: None, mi_rel: false, unit_abs: false, restart_current: false, margin: None, precise: false, chop_reach: false, mi_reach: false, restart_fresh: false, weights_literal: None, ..self.clone() };
        let mut predict = false;
        let name = |core: &Rule| PRESETS.iter().find(|name| Rule::preset(name).as_ref() == Some(core)).map(|name| name.to_string());
        let mut label = if let Some(schedule) = &self.schedule {
            // the scheduled bases fix the rest
            predict = self.predict && schedule.regrets;
            let base = if schedule.regrets { "hs-dcfr" } else { "hs-pcfr+" };
            match schedule.horizon {
                0 => format!("{}:{}", base, schedule.gamma),
                n => format!("{}:{}:{}", base, schedule.gamma, n),
            }
        } else if let Some(name) = name(&core) {
            name
        } else {
            predict = core.predict;
            core.predict = false;
            name(&core).unwrap_or_else(|| {
                let exponent = |e: Option<f64>| e.map(|e| e.to_string()).unwrap_or_else(|| String::from("-"));
                format!("dcfr:{}:{}:{}{}", exponent(core.alpha), exponent(core.beta), core.gamma, if core.floor { "+" } else { "" })
            })
        };
        if predict {
            label += "/predict";
        }
        if self.schedule.as_ref().is_some_and(|s| s.as_printed) {
            label += "/eq3";
        }
        if self.delay > 0 {
            label += &format!("/delay:{}", self.delay);
        }
        if self.simultaneous {
            label += "/sim";
        }
        if let Some(f) = self.initial {
            label += &format!("/initial:{}", f);
        }
        if self.guess != Guess::default() {
            label += &format!("/guess:{}", self.guess.label());
        }
        if self.guess_at {
            label += "/guessat";
        }
        if let Some(c) = self.pull {
            label += &format!("/pull:{}", c);
        }
        if let Some(n) = self.sum_at {
            label += &format!("/sumat:{}", n);
        }
        if self.local {
            label += "/local";
        }
        if let Some(k) = self.soft_floor {
            label += &format!("/floor:{}", k);
        }
        if self.fit {
            label += "/fit";
        }
        match self.shrink {
            Some(k) if k == 1.0 => label += "/shrink",
            Some(k) => label += &format!("/shrink:{}", k),
            None => {}
        }
        match self.adapt {
            Some((m, low)) if low == 0.0 => label += &format!("/adapt:{}", m),
            Some((m, low)) => label += &format!("/adapt:{}:{}", m, low),
            None => {}
        }
        match self.flip {
            Some((m, low)) if low == 0.0 => label += &format!("/flip:{}", m),
            Some((m, low)) => label += &format!("/flip:{}:{}", m, low),
            None => {}
        }
        if let Some((m, c, mass)) = self.gain {
            label += &format!("/{}:{}", if self.gain_projected { "gainp" } else { "gain" }, m);
            if c != 0.8 || mass || self.gain_pooled || self.gain_noguess || self.gain_times {
                label += &format!(":{}", c);
            }
            if mass {
                label += ":mass";
            }
            if self.gain_pooled {
                label += ":pooled";
            }
            if self.gain_noguess {
                label += ":noguess";
            }
            if self.gain_times {
                label += ":times";
            }
        }
        if let Some(x) = self.fit_min {
            label += &format!("/fitmin:{:e}", x);
        }
        if self.fit_skip {
            label += "/fitskip";
        }
        if let Some((low, high, rate)) = self.pace {
            label += &format!("/pace:{}", low);
            if high.is_some() || rate != 0.5 {
                label += &format!(":{}", high.unwrap_or(0.0));
            }
            if rate != 0.5 {
                label += &format!(":{}", rate);
            }
            if self.pace_refund {
                label += ":refund";
            }
            if self.pace_undo {
                label += ":undo";
            }
            if let Some(cap) = self.pace_cap {
                label += &format!("/pacecap:{}", cap);
                if let Some(free) = self.pace_cap_free {
                    label += &format!(":{}", free);
                }
            }
            if let Some(n) = self.pace_from {
                label += &format!("/pacefrom:{}", n);
            }
            label += &self.undo_label();
            match self.pace_hold {
                Some((f, 100)) => label += &format!("/pacehold:{}", f),
                Some((f, m)) => label += &format!("/pacehold:{}:{}", f, m),
                None => {}
            }
            if let Some(n) = self.pace_wait {
                label += &format!("/pacewait:{}", n);
            }
            if self.pace_sym {
                label += "/pacesym";
            }
            match self.pace_grow {
                Some((m, w, f, max)) if max == 100.0 => label += &format!("/pacegrow:{}:{}:{}", m, w, f),
                Some((m, w, f, max)) => label += &format!("/pacegrow:{}:{}:{}:{}", m, w, f, max),
                None => {}
            }
            match self.pace_free_history {
                Some((t, n, true)) => label += &format!("/pacefreeh:{}:{}:g", t, n),
                Some((t, n, false)) => label += &format!("/pacefreeh:{}:{}", t, n),
                None => {}
            }
            if let Some((step, lo, hi)) = self.pace_exempt {
                label += &format!("/paceexempt:{}:{}:{}", step, lo, hi);
            }
            if let Some((frac, w)) = self.pace_free_flip {
                label += &format!("/pacefreeflip:{}:{}", frac, w);
            }
            if self.pace_grow_off {
                label += "/pacegrowoff";
            }
            if let Some((w, q, b, pooled, double)) = self.pace_grow_test {
                label += &format!("/pacegrowtest:{}:{}:{}{}{}", w, q, b, if pooled { ":pooled" } else { "" }, if double { ":double" } else { "" });
            }
            if let Some((p, seed, own)) = self.pace_grow_coin {
                label += &format!("/pacegrowcoin:{}:{}{}", p, seed, if own { ":own" } else { "" });
            }
            if let Some(n) = self.pace_grow_from {
                label += &format!("/pacegrowfrom:{}", n);
            }
            if let Some(z) = self.pace_sig {
                label += &format!("/pacesig:{}", z);
            }
            if let Some(c) = self.pace_pun {
                label += &format!("/pacepun:{}", c);
            }
            if self.pace_gate {
                label += "/pacegate";
            }
        } else {
            // refused by `check`, but kept in the label so the refusal names them
            label += &self.undo_label();
            if let Some(c) = self.pace_pun {
                label += &format!("/pacepun:{}", c);
            }
            if self.pace_gate {
                label += "/pacegate";
            }
        }
        if let Some(amax) = self.apc {
            label += &format!("/apc:{}", amax);
        }
        if let Some(lambda) = self.weights_literal {
            label += &format!("/wlit:{}", lambda);
        }
        if self.ir {
            label += "/ir";
        }
        match self.mi {
            Some((eta, false)) if eta == 1.0 => label += "/mi",
            Some((eta, true)) if eta == 1.0 => label += "/mi:local",
            Some((eta, false)) => label += &format!("/mi:{}", eta),
            Some((eta, true)) => label += &format!("/mi:{}:local", eta),
            None => {}
        }
        if self.mi.is_some() && self.mi_rel {
            label += ":rel";
        }
        if self.mi.is_some() && self.mi_reach {
            label += ":reach";
        }
        if let Some(k) = self.chop {
            label += &format!("/chop:{}{}", k, if self.chop_abs { ":abs" } else if self.chop_reach { ":reach" } else { "" });
        }
        if let Some(k) = self.restart {
            label += &format!("/restart:{}{}", k, if self.restart_abs { ":abs" } else { "" });
        }
        match self.greedy {
            Some(f) if f == 1.0 => label += "/greedy",
            Some(f) => label += &format!("/greedy:{}", f),
            None => {}
        }
        match self.average_restart {
            Some(f) if self.check_growth == 1.2 => label += &format!("/restart-avg:{}", f),
            Some(f) => label += &format!("/restart-avg:{}:{}", f, self.check_growth),
            None => {}
        }
        if let Some((snapshots, spacing)) = self.extrapolate {
            label += &format!("/extrapolate:{}:{}", snapshots, spacing);
        }
        if self.observe {
            label += "/observe";
        }
        if self.sparse {
            label += "/sparse";
        }
        if self.trend {
            label += "/trend";
        }
        if self.rescale {
            label += "/rescale";
        }
        if let Some((k, r)) = self.restart_mass {
            label += &format!("/mass:{}", k);
            if r > 0.0 {
                label += &format!(":{}", r);
            }
        }
        if let Some(r) = self.rollback {
            label += &format!("/rollback:{}", r);
        }
        if let Some(k) = self.restart_cap {
            label += &format!("/cap:{}", k);
        }
        if let Some(n) = self.warmup {
            label += &format!("/warmup:{}", n);
        }
        if let Some(every) = self.free_check {
            label += if every { "/freecheck:every" } else { "/freecheck" };
        }
        match self.trigger {
            Trigger::Exact => {}
            Trigger::Bound => label += "/trigger:bound",
            Trigger::Double(10) => label += "/trigger:double",
            Trigger::Double(n) => label += &format!("/trigger:double:{}", n),
            Trigger::Step => label += "/trigger:step",
        }
        match self.stable {
            Some((k, false)) => label += &format!("/stable:{}", k),
            Some((k, true)) => label += &format!("/stable:{}:once", k),
            None => {}
        }
        if let Some(s) = self.stable_share {
            label += &format!("/stableshare:{}", s);
        }
        if let Some(l) = self.stable_level {
            label += &format!("/stablelevel:{}", l);
        }
        if let Some(k) = self.unit_mass {
            label += &format!("/unit:{}{}", k, if self.unit_abs { ":abs" } else { "" });
        }
        if self.restart_current {
            label += "/restart-cur";
        }
        if self.restart_fresh {
            label += "/fresh";
        }
        match self.switch {
            Some((k, f, 100)) => label += &format!("/switch:{}:{}", k, f),
            Some((k, f, m)) => label += &format!("/switch:{}:{}:{}", k, f, m),
            None => {}
        }
        if let Some(m) = self.margin {
            label += &format!("/margin:{}", m);
        }
        if self.precise {
            label += "/precise";
        }
        label
    }

    /// The label's part for what changes the pace's undo
    fn undo_label(&self) -> String {
        let mut label = String::new();
        if self.undo_peak {
            label += "/undopeak";
        }
        if self.undo_add {
            label += "/undoadd";
        }
        match self.undo_win {
            Some((from, u64::MAX)) => label += &format!("/undowin:{}:inf", from),
            Some((from, to)) => label += &format!("/undowin:{}:{}", from, to),
            None => {}
        }
        label
    }

    /// Whether this is one of the rules the `Game`-walking solvers have (`to_config`)
    pub fn is_basic(&self) -> bool {
        !self.predict
            && self.delay == 0
            && !self.simultaneous
            && self.schedule.is_none()
            && self.mmd.is_none()
            && self.initial.is_none()
            && self.guess == Guess::default()
            && !self.guess_at
            && self.sum_at.is_none()
            && !self.local
            && self.soft_floor.is_none()
            && !self.fit
            && self.shrink.is_none()
            && self.chop.is_none()
            && self.restart.is_none()
            && self.greedy.is_none()
            && self.average_restart.is_none()
            && self.extrapolate.is_none()
            && !self.observe
            && !self.sparse
            && !self.trend
            && !self.rescale
            && self.restart_mass.is_none()
            && self.rollback.is_none()
            && self.restart_cap.is_none()
            && self.warmup.is_none()
            && self.free_check.is_none()
            && self.trigger == Trigger::Exact
            && self.stable.is_none()
            && self.stable_share.is_none()
            && self.stable_level.is_none()
            && self.unit_mass.is_none()
            && self.adapt.is_none()
            && self.flip.is_none()
            && self.gain.is_none()
            && self.pace.is_none()
            && self.switch.is_none()
            && self.apc.is_none()
            && !self.ir
            && self.mi.is_none()
            && self.weights.is_none()
            && !self.restart_current
            && self.margin.is_none()
            && !self.precise
    }

    /// Iteration t's weight in the average, for the rules without a schedule
    fn plain_weight(&self, t: u64) -> f64 {
        let counted = t.saturating_sub(self.delay) as f64;
        if self.gamma == 0.0 { if counted > 0.0 { 1.0 } else { 0.0 } } else { counted.powf(self.gamma) }
    }

    /// The same rule for the `Game`-walking solvers
    pub fn to_config(&self) -> RegretConfig {
        assert!(self.is_basic(), "{} isn't a rule the Game-walking solvers have", self.label());
        RegretConfig {
            alpha: self.alpha.map(|a| a as f32),
            beta: self.beta.map(|b| b as f32),
            gamma: self.gamma as f32,
            floor: self.floor,
            is_strategy: false,
        }
    }

    /// Sets a scheduled rule's horizon if it has none yet
    pub fn with_horizon(mut self, iterations: u64) -> Rule {
        if let Some(schedule) = &mut self.schedule
            && schedule.horizon == 0
        {
            schedule.horizon = iterations;
        }
        self
    }

    pub fn needs_horizon(&self) -> bool {
        self.schedule.as_ref().is_some_and(|s| s.horizon == 0)
    }

    /// Whether regrets are ever discounted
    fn discounts(&self) -> bool {
        self.initial.is_some()
            || self.weights.is_some()
            || match &self.schedule {
            Some(schedule) => schedule.regrets,
            None => self.alpha.is_some() || self.beta.is_some(),
        }
    }

    /// What regrets brought up to date at iteration `from` owe at iteration `to`: the
    /// factors for positive and for negative ones
    fn discount(&self, from: u64, to: u64) -> (f64, f64) {
        let (positive, negative) = if let Some((kappa, beta)) = self.weights {
            // regrets added at iteration s weigh w(s); stored divided by the weight of the
            // last iteration they took in, they owe w(from) / w(to)
            let w = |t: u64| {
                let x = (t as f64).powf(beta);
                x / (kappa + x)
            };
            let f = if from == 0 || from >= to { 1.0 } else { w(from) / w(to) };
            (f, f)
        } else {
            match &self.schedule {
            Some(schedule) if schedule.regrets => {
                let (mut positive, mut negative) = (1.0, 1.0);
                for t in from.max(1)..to {
                    positive *= discount::factor(schedule.alpha(t), t);
                    negative *= discount::factor(schedule.beta(t), t);
                }
                (positive, negative)
            }
            Some(_) => (1.0, 1.0),
            None => (
                self.alpha.map_or(1.0, |e| discount::product(e, from, to)),
                self.beta.map_or(1.0, |e| discount::product(e, from, to)),
            ),
            }
        };
        match self.initial {
            Some(f) if from <= 1 && to > 1 => (positive * f, negative * f),
            _ => (positive, negative),
        }
    }

    /// The initial discount's share of iteration t's weight in the average
    fn initial_weight(&self, t: u64) -> f64 {
        match self.initial {
            Some(f) if t <= 1 => f,
            _ => 1.0,
        }
    }
}

/// Where an iteration's regrets come from
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Estimator {
    /// A pass over the whole tree per player: exact counterfactual values
    Full,
    /// The updating player tries every action; the opponent and chance are sampled
    External,
    /// One sampled path, the updating player exploring uniformly with probability
    /// `epsilon`; regrets and the average strategy are importance weighted
    Outcome { epsilon: f64 },
    /// Chance is sampled; both players try every action (Zinkevich et al. 2007)
    Chance,
}

impl Estimator {
    /// `full`, `es`, `cs`, `os` (epsilon 0.6) or `os:EPSILON`
    pub fn parse(text: &str) -> Result<Estimator, String> {
        match text {
            "full" => Ok(Estimator::Full),
            "es" | "external" => Ok(Estimator::External),
            "cs" | "chance" => Ok(Estimator::Chance),
            "os" | "outcome" => Ok(Estimator::Outcome { epsilon: 0.6 }),
            _ => match text.strip_prefix("os:").map(|e| e.parse::<f64>()) {
                Some(Ok(epsilon)) if epsilon > 0.0 && epsilon <= 1.0 => Ok(Estimator::Outcome { epsilon }),
                _ => Err(format!("Unknown estimator: {} (full, es, cs, os or os:EPSILON)", text)),
            },
        }
    }

    pub fn label(&self) -> String {
        match self {
            Estimator::Full => String::from("full"),
            Estimator::External => String::from("es"),
            Estimator::Outcome { epsilon } => format!("os:{}", epsilon),
            Estimator::Chance => String::from("cs"),
        }
    }
}

/// Whose outcome or action a sampled traversal draws
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum DrawOf {
    Chance,
    /// The opponent's action (external and outcome sampling)
    Opponent,
    /// The updating player's own action (outcome sampling)
    Own,
}

/// How a sampled traversal makes its draws
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Draws {
    /// Independently
    Independent,
    /// Each chance node spreads its outcomes evenly over its visits (Li, Chen & Huang 2026)
    Even,
    /// `Even` for each traverser on its own. The players' traversals reach a chance node
    /// below decisions in random order, so of a sequence they share, each sees a random part.
    /// Under chance sampling the order isn't random, and a player's part can stay uneven
    /// however long the run.
    ///
    /// Spreads the draws up to `upto` in `DrawOf`'s order: chance's, then also the
    /// opponent's, then also the player's own. By depth, the sequences belong not to nodes
    /// but to the first, second, ... such draw on a path: each moves on once a traversal,
    /// and all of a traversal's branches use the same point of it.
    Each { upto: DrawOf, by_depth: bool },
    /// `Each` by depth for chance, with independent points in place of evenly spread ones:
    /// what sharing them between a traversal's branches does on its own
    Common,
}

impl Draws {
    const ALL: [Draws; 9] = [
        Draws::Independent,
        Draws::Even,
        Draws::Each { upto: DrawOf::Chance, by_depth: false },
        Draws::Each { upto: DrawOf::Opponent, by_depth: false },
        Draws::Each { upto: DrawOf::Own, by_depth: false },
        Draws::Each { upto: DrawOf::Chance, by_depth: true },
        Draws::Each { upto: DrawOf::Opponent, by_depth: true },
        Draws::Each { upto: DrawOf::Own, by_depth: true },
        Draws::Common,
    ];

    /// What follows the estimator in `Algo::estimator_label`
    fn suffix(&self) -> &'static str {
        match self {
            Draws::Independent => "",
            Draws::Even => "+even",
            Draws::Each { upto: DrawOf::Chance, by_depth: false } => "+even:each",
            Draws::Each { upto: DrawOf::Opponent, by_depth: false } => "+even:opp",
            Draws::Each { upto: DrawOf::Own, by_depth: false } => "+even:all",
            Draws::Each { upto: DrawOf::Chance, by_depth: true } => "+even:each:depth",
            Draws::Each { upto: DrawOf::Opponent, by_depth: true } => "+even:opp:depth",
            Draws::Each { upto: DrawOf::Own, by_depth: true } => "+even:all:depth",
            Draws::Common => "+common",
        }
    }

    /// Whether these draws take a point from `Points`, not an independent number
    fn covers(&self, draw: DrawOf) -> bool {
        match *self {
            Draws::Independent => false,
            Draws::Even | Draws::Common => draw == DrawOf::Chance,
            Draws::Each { upto, .. } => draw <= upto,
        }
    }

    /// Whether `estimator` makes the draws this is about
    fn check(&self, estimator: Estimator) -> Result<(), String> {
        let problem = match estimator {
            Estimator::Full if *self != Draws::Independent => "a full pass samples nothing to spread",
            Estimator::Chance if self.covers(DrawOf::Opponent) => "chance sampling draws no actions to spread",
            Estimator::External if self.covers(DrawOf::Own) => "external sampling draws no action of the player's own to spread",
            _ => return Ok(()),
        };
        Err(format!("{}{}: {}", estimator.label(), self.suffix(), problem))
    }
}

/// A control variate for sampled values (Schmid et al. 2019; Davis, Schmid & Bowling 2020)
///
/// Each edge of the tree (a history and an action) has a baseline value b. Where a
/// traversal samples an action with probability q, the sampled action's value is estimated
/// as b + (v - b) / q and the others' as b, where v is the value sampled below. That stays
/// unbiased for any b fixed before the sample, and the closer b is to the action's true
/// value, the smaller the variance. Values are P1's, so both players share the baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Baseline {
    /// Plain Monte Carlo estimates
    None,
    /// The baseline machinery with b = 0: the same estimates as `None`, a different code path
    Zero,
    /// An exponentially decaying average of the values sampled below the edge (the
    /// learned history baseline, with weight `alpha` on the newest)
    Learned { alpha: f64 },
    /// The plain average of the values sampled below the edge
    Mean,
    /// The value sampled below the edge, re-evaluated under the strategy after this
    /// traversal's updates (the predictive baseline)
    Predictive,
}

impl Baseline {
    /// `none`, `zero`, `learned` (alpha 0.5), `learned:ALPHA`, `mean` or `predict`
    pub fn parse(text: &str) -> Result<Baseline, String> {
        Ok(match text {
            "none" => Baseline::None,
            "zero" => Baseline::Zero,
            "learned" => Baseline::Learned { alpha: 0.5 },
            "mean" => Baseline::Mean,
            "predict" | "predictive" => Baseline::Predictive,
            _ => match text.strip_prefix("learned:").map(|a| a.parse::<f64>()) {
                Some(Ok(alpha)) if alpha > 0.0 && alpha <= 1.0 => Baseline::Learned { alpha },
                _ => return Err(format!("Unknown baseline: {} (none, zero, learned[:ALPHA], mean or predict)", text)),
            },
        })
    }

    pub fn label(&self) -> String {
        match self {
            Baseline::None => String::from("none"),
            Baseline::Zero => String::from("zero"),
            Baseline::Learned { alpha } => format!("learned:{}", alpha),
            Baseline::Mean => String::from("mean"),
            Baseline::Predictive => String::from("predict"),
        }
    }
}

/// How many traversals of a player come in a row, with the strategies standing still
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hold {
    /// The same number throughout; 1 is no hold
    Fixed(u64),
    /// Growing with the run: in each iteration the largest divisor of the batch that is not
    /// above this times the square root of the traversals each player made before it (1 if
    /// there is none)
    Sqrt(f64),
}

impl Hold {
    /// The hold in an iteration of `batch` traversals per player, each having made `before`
    fn at(self, batch: u64, before: u64) -> u64 {
        match self {
            Hold::Fixed(hold) => hold,
            Hold::Sqrt(c) => {
                let most = (c * (before as f64).sqrt()).min(batch as f64) as u64;
                (2..=most).rev().find(|h| batch % h == 0).unwrap_or(1)
            }
        }
    }

    /// `H`, or `sqrt:C`
    fn parse(text: &str) -> Option<Hold> {
        match text.strip_prefix("sqrt:") {
            Some(c) => c.parse().ok().filter(|&c: &f64| c > 0.0 && c.is_finite()).map(Hold::Sqrt),
            None => text.parse().ok().filter(|&h| h > 0).map(Hold::Fixed),
        }
    }

    fn label(&self) -> String {
        match self {
            Hold::Fixed(hold) => hold.to_string(),
            Hold::Sqrt(c) => format!("sqrt:{}", c),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Algo {
    pub rule: Rule,
    pub estimator: Estimator,
    /// With sampling: traversals per player in one iteration. The discounts and the
    /// average's weights advance once per iteration; players alternate every `hold`
    /// traversals.
    pub batch: u64,
    /// With sampling: this many traversals of a player in a row, whose regrets are summed
    /// and added together after the last, so the strategies stand still in between. It
    /// divides `batch`.
    pub hold: Hold,
    pub baseline: Baseline,
    /// With sampling, if not 0: an iteration is this many nodes visited, in place of `batch`
    /// traversals (the discount clock runs on work done)
    pub clock_nodes: u64,
    /// With sampling, if not 0: the clock stops at this iteration, and with it discounting
    /// and the growth of the average's weights (as Pluribus stopped discounting)
    pub stop: u64,
    /// With sampling: how the outcomes of chance, and maybe the sampled actions, are drawn
    pub chance: Draws,
}

impl Default for Algo {
    fn default() -> Algo {
        Algo { rule: Rule::vanilla(), estimator: Estimator::External, batch: 1, hold: Hold::Fixed(1), baseline: Baseline::None, clock_nodes: 0, stop: 0, chance: Draws::Independent }
    }
}

impl Algo {
    pub fn new(rule: Rule, estimator: Estimator, batch: u64) -> Algo {
        Algo { rule, estimator, batch, ..Algo::default() }
    }

    /// The estimator, then how it draws if not independently (`Draws::suffix`), and the
    /// baseline after a slash if there is one: `es`, `es/predict`, `es+even:opp/predict`
    pub fn estimator_label(&self) -> String {
        let mut label = self.estimator.label() + self.chance.suffix();
        if self.baseline != Baseline::None {
            label += &format!("/{}", self.baseline.label());
        }
        label
    }

    /// Reads `estimator_label`'s form into (estimator, chance, baseline)
    pub fn parse_sampling(text: &str) -> Result<(Estimator, Draws, Baseline), String> {
        let (scheme, baseline) = match text.split_once('/') {
            Some((scheme, baseline)) => (scheme, Baseline::parse(baseline)?),
            None => (text, Baseline::None),
        };
        // every text ends in the empty suffix of independent draws, so that comes last
        let mut suffixed = Draws::ALL.into_iter().rev().filter_map(|c| Some((scheme.strip_suffix(c.suffix())?, c)));
        let (estimator, chance) = suffixed.next().expect("the empty suffix fits");
        let estimator = Estimator::parse(estimator).map_err(|error| {
            let draws = "after es, cs or os: +even, +even:each, +even:opp, +even:all, the last three also with :depth, or +common";
            if scheme.contains('+') { format!("{}; {}", error, draws) } else { error }
        })?;
        chance.check(estimator)?;
        Ok((estimator, chance, baseline))
    }

    /// `parse_sampling` for callers that only draw independently: `+even` is an error
    pub fn parse_estimator(text: &str) -> Result<(Estimator, Baseline), String> {
        match Algo::parse_sampling(text)? {
            (estimator, Draws::Independent, baseline) => Ok((estimator, baseline)),
            _ => Err(format!("{}: only independent draws are there for this", text)),
        }
    }

    /// What an iteration is: `BATCH` traversals per player or `nodes:N`, then `/hold:H` if
    /// not 1 (or `/hold:sqrt:C`) and `/stop:T`
    pub fn clock_label(&self) -> String {
        let mut label = if self.clock_nodes > 0 { format!("nodes:{}", self.clock_nodes) } else { self.batch.to_string() };
        if self.hold != Hold::Fixed(1) {
            label += &format!("/hold:{}", self.hold.label());
        }
        if self.stop > 0 {
            label += &format!("/stop:{}", self.stop);
        }
        label
    }

    /// Reads `clock_label`'s form into (batch, clock_nodes, stop, hold)
    pub fn parse_clock(text: &str) -> Result<(u64, u64, u64, Hold), String> {
        let bad = || format!("Bad clock: {} (BATCH or nodes:N, then optionally /hold:H or /hold:sqrt:C and /stop:T)", text);
        let mut parts = text.split('/');
        let clock = parts.next().ok_or_else(bad)?;
        let (mut stop, mut hold) = (None, None);
        for part in parts {
            let again = match part.split_once(':') {
                Some(("stop", value)) => stop.replace(value.parse::<u64>().ok().filter(|&t| t > 0).ok_or_else(bad)?).is_some(),
                Some(("hold", value)) => hold.replace(Hold::parse(value).ok_or_else(bad)?).is_some(),
                _ => return Err(bad()),
            };
            if again {
                return Err(bad());
            }
        }
        let (batch, nodes) = match clock.strip_prefix("nodes:") {
            Some(n) => (1, n.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(bad)?),
            None => (clock.parse::<u64>().ok().filter(|&b| b > 0).ok_or_else(bad)?, 0),
        };
        Ok((batch, nodes, stop.unwrap_or(0), hold.unwrap_or(Hold::Fixed(1))))
    }

    /// Whether the solver has this combination
    pub fn check(&self) -> Result<(), String> {
        let rule = &self.rule;
        let sampled = self.estimator != Estimator::Full;
        let holding = self.hold != Hold::Fixed(1);
        if sampled && rule.simultaneous && rule.mmd.is_none() {
            return Err(format!("{} needs --est full: simultaneous updates aren't there for sampling", rule.label()));
        }
        // with full passes the guess is the last iteration's regrets, and only its scale can change
        let scaled = rule.guess.source == GuessSource::Current && rule.guess.smooth == 1.0;
        if rule.guess != Guess::default() && !(rule.predict && (sampled || scaled)) {
            return Err(format!("{}: a guess is for prediction under sampling, or with full passes guess:cur:1:SCALE", rule.label()));
        }
        if rule.guess.source == GuessSource::Baseline && self.baseline == Baseline::None {
            return Err(format!("{}: guessing from the baseline needs one", rule.label()));
        }
        if rule.guess_at && (sampled || !rule.predict) {
            return Err(format!("{}: /guessat scales the guess per infoset, so it needs prediction and --est full", rule.label()));
        }
        if rule.guess_at && (rule.pace_pun.is_some() || rule.pace_gate || rule.pace_grow_coin.is_some_and(|(_, _, own)| own)) {
            return Err(format!("{}: /guessat, /pacepun, /pacegate and /pacegrowcoin:...:own read the same per-infoset values, so only one of them can", rule.label()));
        }
        if rule.pull.is_some()
            && (sampled || *rule != Rule { alpha: rule.alpha, beta: rule.beta, gamma: rule.gamma, delay: rule.delay, simultaneous: rule.simultaneous, pull: rule.pull, ..Rule::predictive_plus() })
        {
            return Err(format!("{}: /pull takes the guess's place in a floored predictive rule with full passes, and goes with no other modifier than /delay and /sim", rule.label()));
        }
        if rule.sum_at.is_some() && (sampled || !rule.floor || rule.mmd.is_some() || rule.greedy.is_some()) {
            return Err(format!("{}: /sumat holds the regret sums of a floored rule with full passes", rule.label()));
        }
        if rule.sum_at.is_some()
            && (rule.guess_at || rule.pace.is_some() || rule.gain.is_some_and(|(_, _, mass)| mass) || rule.chop.is_some() || rule.restart.is_some() || rule.mi.is_some()
                || rule.rescale || rule.restart_mass.is_some() || rule.unit_mass.is_some() || rule.rollback.is_some() || rule.restart_fresh)
        {
            return Err(format!("{}: /sumat sets the infosets' regret sums, which /pace, a lifting gain, /chop, /restart, /mi, /rescale, /mass, /unit, /rollback and /fresh move too, and reads the values /guessat reads, so it goes with none of them", rule.label()));
        }
        if (rule.fit || rule.shrink.is_some()) && !(sampled && rule.predict && rule.guess.source == GuessSource::Current) {
            return Err(format!("{}: fitting or shrinking the guess is for sampled prediction from the current iteration", rule.label()));
        }
        if rule.pace_undo && rule.average_restart.is_none() {
            return Err(format!("{}: the pace's undo takes it back at restarts, so it needs /restart-avg", rule.label()));
        }
        if rule.pace_from.is_some() && rule.pace.is_none() {
            return Err(format!("{}: /pacefrom says when the pace starts, so it needs /pace", rule.label()));
        }
        if rule.undo_peak || rule.undo_add || rule.undo_win.is_some() {
            if !(rule.pace.is_some() && rule.pace_undo) {
                return Err(format!("{}: /undopeak, /undoadd and /undowin change how a restart undoes the pace, so they need /pace:...:undo", rule.label()));
            }
            if rule.undo_peak && rule.undo_add {
                return Err(format!("{}: /undopeak and /undoadd each say how far a restart lifts the sums, so only one of them can", rule.label()));
            }
            if rule.pace_hold.is_some() || rule.observe || rule.unit_mass.is_some() || rule.rollback.is_some() {
                return Err(format!("{}: /undopeak, /undoadd and /undowin are for restarts that undo the pace, and /pacehold undoes it between them, /observe makes none, /unit sets the sums without the undo and /rollback takes a restart back", rule.label()));
            }
        }
        if rule.undo_peak || rule.undo_add {
            if rule.pace.is_some_and(|(_, high, _)| high.is_some()) || rule.pace_sym || rule.pace_grow.is_some() {
                return Err(format!("{}: /undopeak and /undoadd count on a pace that only shrinks, so they don't go with HI, :refund, /pacesym or /pacegrow", rule.label()));
            }
            if rule.gain.is_some_and(|(_, _, mass)| mass) || rule.chop.is_some() || rule.restart.is_some() || rule.mi.is_some() || rule.rescale || rule.restart_mass.is_some() {
                return Err(format!("{}: /undopeak and /undoadd follow the sums the passes and the pace leave, which a lifting gain, /chop, /restart, /mi, /rescale and /mass move too, so they go with none of them", rule.label()));
            }
        }
        if (rule.fit_min.is_some() || rule.fit_skip) && (rule.gain.is_none() || rule.gain_pooled) {
            return Err(format!("{}: /fitmin and /fitskip say which passes the gain's per-pass fit reads, so they need /gain or /gainp without :pooled", rule.label()));
        }
        if (rule.fit_min.is_some() || rule.fit_skip) && rule.pace_grow_test.is_some() {
            return Err(format!("{}: /pacegrowtest fits k on its own, with its own least move, so it doesn't go with /fitmin or /fitskip", rule.label()));
        }
        if rule.fit_skip && (rule.average_restart.is_none() || rule.observe) {
            return Err(format!("{}: /fitskip leaves the pass after a restart out of the gain's fit, so it needs /restart-avg, and not /observe, which never restarts", rule.label()));
        }
        if rule.pace_hold.is_some() && !(rule.pace.is_some() && rule.pace_undo) {
            return Err(format!("{}: /pacehold takes the pace back when restarts stop, so it needs /pace:...:undo", rule.label()));
        }
        if rule.pace_cap.is_some() && rule.pace.is_none() {
            return Err(format!("{}: /pacecap caps what the pace shrinks, so it needs /pace", rule.label()));
        }
        if (rule.pace_sym || rule.pace_grow.is_some()) && rule.pace.is_none() {
            return Err(format!("{}: /pacesym and /pacegrow act on the pace's sums, so they need /pace", rule.label()));
        }
        if (rule.pace_free_history.is_some() || rule.pace_exempt.is_some() || rule.pace_free_flip.is_some()) && rule.pace_cap.is_none() {
            return Err(format!("{}: /pacefreeh, /paceexempt and /pacefreeflip free shrinks from the cap, so they need /pacecap", rule.label()));
        }
        if rule.pace_grow_off && rule.pace_grow.is_none() {
            return Err(format!("{}: /pacegrowoff limits /pacegrow, so it needs /pacegrow", rule.label()));
        }
        if rule.pace_grow_from.is_some() && rule.pace_grow.is_none() {
            return Err(format!("{}: /pacegrowfrom says when /pacegrow may start to grow, so it needs /pacegrow", rule.label()));
        }
        if rule.pace_grow_test.is_some() && rule.pace_grow.is_none() {
            return Err(format!("{}: /pacegrowtest tests what /pacegrow grows, so it needs /pacegrow", rule.label()));
        }
        if rule.pace_grow_coin.is_some() && rule.pace_grow_test.is_none() {
            return Err(format!("{}: /pacegrowcoin decides in place of /pacegrowtest's test, so it needs /pacegrowtest", rule.label()));
        }
        if rule.pace_grow_coin.is_some_and(|(_, _, own)| own) && (rule.pace_pun.is_some() || rule.pace_gate) {
            return Err(format!("{}: /pacegrowcoin:...:own, /pacepun and /pacegate read the same per-infoset values, so only one of them can", rule.label()));
        }
        if rule.gain_noguess && rule.pace.is_none() && !rule.gain.is_some_and(|(_, _, mass)| mass) {
            return Err(format!("{}: a gain that holds no guess is only read by the pace or its mass lift, so noguess needs /pace or :mass", rule.label()));
        }
        if rule.gain_times && rule.gain_noguess {
            return Err(format!("{}: :times says how the gain holds the guess, and :noguess that it holds none", rule.label()));
        }
        if rule.pace_sig.is_some() && (rule.pace.is_none() || rule.gain_pooled) {
            return Err(format!("{}: /pacesig gates the pace's shrinks by the per-pass fit's standard error, so it needs /pace with an unpooled /gain or /gainp", rule.label()));
        }
        if rule.pace_wait.is_some() && rule.pace.is_none() {
            return Err(format!("{}: /pacewait waits before the pace shrinks, so it needs /pace", rule.label()));
        }
        if rule.pace_pun.is_some() && (rule.pace.is_none() || rule.pace_sig.is_some()) {
            return Err(format!("{}: /pacepun swaps the pace's signal for the infosets' punishability, so it needs /pace (and not /pacesig, which reads the fit's error)", rule.label()));
        }
        if rule.pace_gate && (rule.pace.is_none() || rule.pace_pun.is_some()) {
            return Err(format!("{}: /pacegate limits where the pace acts, so it needs /pace (and not /pacepun, which reads the same file as a signal)", rule.label()));
        }
        if rule.margin.is_some() && rule.pace.is_none() && rule.average_restart.is_none() {
            return Err(format!("{}: /margin widens the pace's and the restarts' tests, so it needs /pace or /restart-avg", rule.label()));
        }
        if rule.precise && rule.average_restart.is_none() {
            return Err(format!("{}: /precise is how the restart checks evaluate, so it needs /restart-avg", rule.label()));
        }
        if rule.pace.is_some() && rule.gain.is_none() {
            return Err(format!("{}: /pace sets each infoset's step from the gain's g, so it needs /gain or /gainp", rule.label()));
        }
        if (rule.adapt.is_some() || rule.flip.is_some() || rule.gain.is_some() || rule.pace.is_some()) && (sampled || !rule.predict || !scaled || rule.fit || rule.shrink.is_some()) {
            return Err(format!("{}: adapting the guess is for prediction with full passes", rule.label()));
        }
        if rule.switch.is_some() && (sampled || !rule.predict || !scaled || rule.average_restart.is_none() || rule.trigger != Trigger::Exact) {
            return Err(format!("{}: switching the guess's scale is for prediction with full passes and exact restart checks", rule.label()));
        }
        if (rule.chop.is_some() || rule.restart.is_some()) && (sampled || !rule.floor || rule.greedy.is_some()) {
            return Err(format!("{}: chopping and restarting are for floored rules with full passes", rule.label()));
        }
        if rule.apc.is_some() && (sampled || !rule.predict || !scaled || rule.fit || rule.shrink.is_some()) {
            return Err(format!("{}: the asymmetric step is for prediction with full passes", rule.label()));
        }
        if (rule.ir || rule.mi.is_some())
            && (sampled || !rule.predict || !rule.floor || rule.chop.is_some() || rule.restart.is_some() || rule.greedy.is_some() || rule.mmd.is_some())
        {
            return Err(format!("{}: /ir and /mi are for floored predictive rules with full passes, without /chop or /restart", rule.label()));
        }
        if rule.ir && rule.mi.is_some() {
            return Err(format!("{}: /ir and /mi don't go together", rule.label()));
        }
        if rule.weights_literal.is_some() && (sampled || rule.weights.is_none() || !rule.predict || !scaled) {
            return Err(format!("{}: /wlit is APDCFR+'s weight as printed, for the wpcfr+ base with full passes", rule.label()));
        }
        if rule.restart_fresh
            && (sampled || rule.average_restart.is_none() || rule.trigger != Trigger::Exact || rule.discounts() || rule.schedule.is_some() || rule.local
                || rule.delay > 0 || rule.extrapolate.is_some() || rule.sparse || rule.trend || rule.observe || rule.rescale || rule.restart_mass.is_some()
                || rule.rollback.is_some() || rule.unit_mass.is_some() || rule.pace.is_some() || rule.gain.is_some())
        {
            return Err(format!("{}: /fresh restarts a run afresh from its own average: for undiscounted rules with full passes and exact checks, without other restart modifiers, a pace or a gain", rule.label()));
        }
        if rule.restart_current && (sampled || rule.average_restart.is_none() || rule.trigger == Trigger::Exact) {
            return Err(format!("{}: /restart-cur keeps the iterate at restarts without checks: it needs /restart-avg with a /trigger", rule.label()));
        }
        if rule.greedy.is_some()
            && (sampled || rule.predict || rule.discounts() || rule.schedule.is_some() || rule.delay > 0 || !rule.simultaneous || rule.local)
        {
            return Err(format!("{}: greedy weights are for full passes with /sim (one weight for both players), without prediction or discounts", rule.label()));
        }
        if rule.average_restart.is_some() && !sampled && (!rule.floor || rule.greedy.is_some() || rule.mmd.is_some()) {
            return Err(format!("{}: with full passes, restarting from the average is for floored rules", rule.label()));
        }
        if rule.average_restart.is_some()
            && sampled
            && (rule.mmd.is_some() || rule.local || rule.extrapolate.is_some() || rule.sparse || rule.rescale || rule.restart_mass.is_some() || rule.observe || rule.rollback.is_some() || rule.trigger == Trigger::Bound
                || rule.trigger == Trigger::Step || rule.stable.is_some() || rule.unit_mass.is_some())
        {
            return Err(format!("{}: under sampling, restarting from the average takes exact checks or doubling, and no other restart modifier but /cap", rule.label()));
        }
        if rule.trend && (sampled || rule.trigger != Trigger::Exact) {
            return Err(format!("{}: trend restarts are for full passes with exact checks", rule.label()));
        }
        if (rule.extrapolate.is_some() || rule.observe || rule.sparse || rule.trend || rule.rescale || rule.restart_mass.is_some() || rule.rollback.is_some() || rule.restart_cap.is_some() || rule.warmup.is_some() || rule.trigger != Trigger::Exact
            || rule.stable.is_some() || rule.unit_mass.is_some() || rule.restart_current)
            && rule.average_restart.is_none()
        {
            return Err(format!("{}: /extrapolate, /observe, /sparse, /rescale, /mass, /rollback, /cap, /warmup, /trigger, /stable and /unit change what /restart-avg does", rule.label()));
        }
        if rule.free_check.is_some()
            && (sampled || rule.average_restart.is_none() || rule.trigger != Trigger::Exact || rule.observe || rule.trend || rule.rescale || rule.restart_mass.is_some() || rule.rollback.is_some()
                || rule.stable.is_some() || rule.unit_mass.is_some() || rule.restart_fresh || rule.margin.is_some() || rule.precise || rule.chop.is_some() || rule.restart.is_some() || rule.ir
                || rule.mi.is_some())
        {
            return Err(format!("{}: /freecheck reads the checks of /restart-avg off the run's own regrets, with full passes, and goes with /extrapolate, /sparse, /cap, /warmup, the gain and the pace, and no other restart modifier", rule.label()));
        }
        if rule.stable.is_some() && rule.trigger != Trigger::Exact {
            return Err(format!("{}: the support-stability trigger holds back exact checks", rule.label()));
        }
        if (rule.stable_share.is_some() || rule.stable_level.is_some()) && rule.stable.is_none() {
            return Err(format!("{}: /stableshare and /stablelevel change what /stable waits for", rule.label()));
        }
        if rule.unit_mass.is_some() && (rule.rescale || rule.restart_mass.is_some() || rule.observe) {
            return Err(format!("{}: a unit mass sets the regret sum a restart leaves, which /rescale and /mass scale and observing never sets", rule.label()));
        }
        if rule.restart_mass.is_some() && rule.observe {
            return Err(format!("{}: a restart's mass needs a restart, which observing never makes", rule.label()));
        }
        if rule.restart_mass.is_some_and(|(_, r)| r > 0.0) && rule.trigger != Trigger::Exact {
            return Err(format!("{}: a conditional mass compares the candidate's NashConv with the iterate's, which only exact checks have", rule.label()));
        }
        if rule.rescale && (rule.trigger != Trigger::Exact || rule.observe) {
            return Err(format!("{}: rescaling takes the NashConv of the candidate and of the iterate, which only exact checks have, and a restart", rule.label()));
        }
        if rule.trigger != Trigger::Exact && (rule.extrapolate.is_some() || rule.observe || rule.rollback.is_some()) {
            return Err(format!("{}: without exact checks there is no telling whether an extrapolation is better, nor anything to observe or roll back to", rule.label()));
        }
        if rule.observe && rule.rollback.is_some() {
            return Err(format!("{}: observing never restarts, so there is nothing to roll back", rule.label()));
        }
        if rule.soft_floor.is_some() && !sampled {
            return Err(format!("{}: a floor set by the noise is for sampling", rule.label()));
        }
        if rule.local && rule.schedule.is_some() {
            return Err(format!("{}: local clocks and schedules don't go together", rule.label()));
        }
        if self.estimator == Estimator::Full && (self.baseline != Baseline::None || self.clock_nodes > 0 || self.stop > 0 || self.batch != 1 || holding) {
            return Err(String::from("A full pass has no baseline, batch, hold or clock"));
        }
        self.chance.check(self.estimator)?;
        if self.batch == 0 {
            return Err(String::from("The batch must be at least 1"));
        }
        let divides = match self.hold {
            Hold::Fixed(hold) => self.batch.checked_rem(hold) == Some(0),
            Hold::Sqrt(_) => true,
        };
        if self.clock_nodes > 0 && holding || !divides {
            return Err(format!("{}: a hold must divide a batch of traversals, so that no discount falls inside it", self.clock_label()));
        }
        if let Hold::Sqrt(c) = self.hold
            && !(c > 0.0 && c.is_finite())
        {
            return Err(format!("{}: a growing hold is a positive number times a square root", self.clock_label()));
        }
        if holding && (rule.mmd.is_some() || rule.average_restart.is_some() || rule.fit || rule.shrink.is_some() || rule.soft_floor.is_some()) {
            return Err(format!("{}: MMD, /restart-avg, /fit, /shrink and a floor set by the noise go by each traversal's updates or by whole iterations, so they don't go with a hold", rule.label()));
        }
        if sampled && rule.average_restart.is_some() && self.clock_nodes > 0 {
            return Err(format!("{}: under sampling, restarts need a clock of traversals (a clock of nodes would count the checks)", rule.label()));
        }
        if rule.needs_horizon() {
            return Err(format!("{} needs a horizon (the run's iterations)", rule.label()));
        }
        Ok(())
    }
}

/// With `pace_grow_test`: one infoset's response test (see `Rule::pace_grow_test`)
#[derive(Clone, Copy, Debug, Default)]
struct GrowTest {
    /// a growth is being tested
    pending: bool,
    /// the growth under test, and g before it
    factor: f64,
    g_before: f64,
    /// the next moving pass is the first after the growth (left out)
    skip: bool,
    /// passes since the growth, and the moving ones counted
    age: u32,
    moving: u32,
    /// over those: the passes' k clipped at 0, -dr.dx and |dx|^2
    sum_k: f64,
    sum_cross: f64,
    sum_square: f64,
    /// with `:pooled`: running means of -dr.dx and |dx|^2 over the last W moving passes
    run_cross: f64,
    run_square: f64,
    run_count: u32,
    /// no growth before this iteration, and the next block's length in multiples of W
    blocked_until: u64,
    block: f64,
    /// over the whole run: the infoset's growths started, kept and undone, those of the kept
    /// and undone that were decided without a moving pass, and those a restart ended first
    grown: u32,
    kept: u32,
    undone: u32,
    still: u32,
    ended: u32,
}

/// `/pacegrowcoin`'s draw, uniform in [0, 1): the seed, the infoset and the count of growths
/// decided there before, mixed one after the other with SplitMix64's step
fn grow_coin(seed: u64, infoset: usize, decided: u32) -> f64 {
    let mix = |x: u64| {
        let z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let bits = mix(mix(mix(seed) ^ infoset as u64) ^ decided as u64);
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

pub struct Solver<'g> {
    game: &'g GameTree,
    algo: Algo,
    /// Accumulated regrets per action (`GameTree::actions`); under MMD, the strategy's
    /// log-probabilities
    pub regrets: Vec<f64>,
    /// Average-strategy sums, per action
    pub strategy_sums: Vec<f64>,
    /// The iteration each infoset's regrets are discounted up to (0 = never touched)
    last: Vec<u64>,
    /// The regrets the last iteration added, per action: the prediction, and MMD's feedback
    instant: Vec<f64>,
    /// With a pull: the running average of the regrets, per action
    pulled: Vec<f64>,
    /// With sampling and prediction: the iteration whose regrets `instant` holds, per
    /// infoset; with a guess that isn't the current one, the iteration `pending` is
    /// collecting; under sampled MMD, the iteration whose feedback `instant` collects
    instant_at: Vec<u64>,
    /// With a guess from the previous iteration or the baseline: what the iteration in
    /// `instant_at` has given so far, per action (`instant` holds the guess)
    pending: Vec<f64>,
    /// With local clocks or sampled MMD: the iterations each infoset has been visited in,
    /// or (MMD) has taken a step in
    local_count: Vec<u64>,
    /// With a floor set by the noise: the running mean square of each action's updates,
    /// and how many it is over (capped, so it follows the latest thousand)
    noise: Vec<f64>,
    noise_count: Vec<u32>,
    /// With a fitted guess: per action, the regrets of the iteration before the one in
    /// `instant`; per infoset, running means of that guess times what followed it and of its
    /// square, and how many iterations they are over (capped, so they follow the latest)
    fit_before: Vec<f64>,
    fit_cross: Vec<f64>,
    fit_square: Vec<f64>,
    fit_count: Vec<u32>,
    /// With a shrunk guess: per action, running means of its regrets per iteration visited
    /// and of their squares; per infoset, how many iterations they are over (capped)
    shrink_mean: Vec<f64>,
    shrink_square: Vec<f64>,
    shrink_count: Vec<u32>,
    /// With an adapted guess: per action, the guess the infoset played this iteration; per
    /// infoset, the running mean of its fits and how many iterations it is over (capped)
    adapt_before: Vec<f64>,
    adapt_fit: Vec<f64>,
    adapt_count: Vec<u32>,
    /// With flip detection: per action, whether it was played the last iteration (bit 0)
    /// and the one before (bit 1); per infoset, the running share of iterations whose
    /// support flipped with period two, and how many it is over (capped)
    flip_support: Vec<u8>,
    flip_share: Vec<f64>,
    flip_count: Vec<u32>,
    /// With a gain-held guess: per action, the regrets the infoset's last pass added and
    /// the strategy it played; per infoset, the running mean of its k and how many passes
    /// it has seen (capped)
    gain_before: Vec<f64>,
    gain_sigma: Vec<f64>,
    gain_k: Vec<f64>,
    gain_count: Vec<u32>,
    /// With `pace_sig`: per infoset, the running mean of the per-pass k squared (same rate)
    gain_k2: Vec<f64>,
    /// With a pooled gain: per infoset, the running means of -dr . dx and of |dx|^2 whose
    /// ratio is its k, and (with `fit_skip` too) whether its next pass follows a restart (and
    /// is left out)
    gain_cross: Vec<f64>,
    gain_square: Vec<f64>,
    gain_skip: Vec<bool>,
    /// Infosets' regrets multiplied by a gain's MASS, all told
    pub lifts: u64,
    /// With a pace: infosets' regrets shrunk because their gain was below LO, and lifted
    /// because it was above HI, all told
    pub paced_down: u64,
    pub paced_up: u64,
    /// With `pace_hold`: whether the pace holds now, the iteration of the last restart or
    /// reanchor, and how many times it was taken back and held
    holding: bool,
    hold_mark: u64,
    pub holds: u64,
    /// With a pace: per infoset, the product of the factors its pace has applied since the
    /// last restart (with undo) or the start; the undo and the refund use it
    pace_factor: Vec<f64>,
    /// With `undo_peak`: per infoset, the largest its regret sum has been since the last
    /// restart or the start, read before the pace acts
    undo_peaks: Vec<f64>,
    /// With `undo_add`: per infoset, the regret sum its pace has taken since the last restart
    /// or the start, discounted as its positive regrets are
    undo_taken: Vec<f64>,
    /// With `pace_wait`: per infoset, the passes in a row its gain has been below LO
    pace_streak: Vec<u32>,
    /// With `pace_sym` or `pace_grow`: per infoset, whether its last pass's regret
    /// increment pointed against the one before (the dot product over the actions either
    /// pass played below 0)
    pace_flip: Vec<bool>,
    /// With `pace_sym`: per infoset, the product of its provisional shrinks since its last
    /// flip
    pace_pending: Vec<f64>,
    /// With `pace_grow`: per infoset, its last W passes' flips (bit 0 the last) and its
    /// product of growths since the last restart (with undo) or the start
    pace_flips: Vec<u64>,
    pace_grown: Vec<f64>,
    /// With `pace_grow_test`: per infoset, its response test
    grow_test: Vec<GrowTest>,
    /// With `pace_free_history`: per infoset, the passes in a row its k (or g) was below T
    pace_free_streak: Vec<u32>,
    /// With `pace_free_flip`: per infoset, its last W passes' flips (bit 0 the last), kept
    /// through restarts
    pace_free_flips: Vec<u64>,
    /// With `pace_exempt`: per infoset, 0 undecided, 1 exempt from the cap, 2 not
    pace_exempt_state: Vec<u8>,
    /// With `pace_sym`: provisional shrinks taken back at flips, all told (as passes that
    /// took any back); with `pace_grow`: growths
    pub paced_back: u64,
    pub paced_grown: u64,
    /// With `pace_grow_test`: growths kept and undone by the test
    pub grow_kept: u64,
    pub grow_undone: u64,
    /// With a pace, for tests: per infoset, the sum of its positive regrets just before its
    /// last pass paced it
    #[cfg(test)]
    pace_before: Vec<f64>,
    /// With a switched scale: whether the guess is on the switch's scale now, and the
    /// iteration of the last restart, reanchor or switch
    switched: bool,
    switch_mark: u64,
    /// With chopping or restarts: per infoset, the largest regret vector (L1) an iteration
    /// has added
    scale_max: Vec<f64>,
    /// With `apc`: per action, the regrets the infoset's last pass added and its regrets
    /// before this pass's update; per infoset, the running sums of |r(t) - r(t-1)|^2 and
    /// |R(t+1) - R(t)|^2
    apc_prev: Vec<f64>,
    apc_base: Vec<f64>,
    apc_num: Vec<f64>,
    apc_den: Vec<f64>,
    /// With `ir`: per infoset, the uniform shift its next update adds, set with the strategy
    ir_shift: Vec<f64>,
    /// With `mi`: per action, F(t-1) (the regrets the last pass added) and z(t-1) (the point
    /// the last pass played); the floor's count (the level is count / eta), one for the game
    /// or per infoset; this iteration's test sums (|dF|^2, the movement term); the floor's
    /// growths all told and the iteration of the last
    mi_prev: Vec<f64>,
    mi_point: Vec<f64>,
    mi_count: f64,
    mi_local: Vec<f64>,
    mi_sums: (f64, f64),
    /// With `mi_rel`: per infoset, the L1 size of the regrets its last pass added, the unit
    /// of its floor
    mi_unit: Vec<f64>,
    pub mi_growths: u64,
    pub mi_last_growth: u64,
    /// With `chop_reach` or `mi_reach`: per infoset, the counterfactual reach (chance's and
    /// the other player's) summed over its histories in its latest pass, and the payoff
    /// range, whose product is the unit of its floor
    floor_reach: Vec<f64>,
    payoff_span: f64,
    /// With `restart_fresh`: the iteration of the last fresh restart or reanchor, from which
    /// the average's clock counts
    clock_origin: u64,
    /// With greedy weights: per action, the pass's own-reach-weighted strategy, before
    /// it is weighted; the weights so far and how many
    sums_now: Vec<f64>,
    greedy_sum: f64,
    greedy_count: u64,
    /// With restarts from the average: what they keep
    renewal: Option<Box<Renewal<'g>>>,
    /// Exact NashConv evaluations made to decide restarts: each is about an iteration's
    /// work, and runs count them with the iterations
    pub checks: u64,
    /// Restarts from the average or an extrapolation, and checks where the current iterate
    /// was better than either, so only the average started again (`resets` counts those)
    pub restarts: u64,
    pub resets: u64,
    /// Restarts undone (`Rule::rollback`)
    pub rollbacks: u64,
    /// With restarts, when set to `Some`: every check, for study. Logging evaluates the
    /// current iterate at every check, which isn't counted as work and changes nothing else.
    pub events: Option<Vec<RestartEvent>>,
    /// With `stable` or the support log: per sequence, whether the last iterate plays it
    /// (realisation probability above `SUPPORT_LEVEL`); the infosets in an order that puts
    /// each one's parent sequence first, with that sequence's slot (`u32::MAX` at the root);
    /// two buffers; and the last iteration at which the support changed
    support: Vec<bool>,
    support_order: Vec<(u32, u32)>,
    support_buffers: (Vec<f64>, Vec<f64>),
    support_changed: u64,
    /// With `stable_share`: per sequence, the last iteration at which its status changed, and
    /// how many sequences changed within the last K iterations (K the gate's)
    support_flipped_at: Vec<u64>,
    support_recent: u64,
    /// With restarts, when set to `Some`: the iterations after which the last iterate's
    /// support changed, as runs of consecutive iterations (first, last, sequences that
    /// changed status, all told). Changes nothing else.
    pub support_log: Option<Vec<(u64, u64, u64)>>,
    /// With exact restart checks, when set to `Some`: at each restart, before it moves the
    /// regrets, the sizes of the regret sums it keeps (`SumsRow`). Changes nothing else.
    pub sums_log: Option<Vec<SumsRow>>,
    /// With `pace_pun`: per infoset, the static signal v (punishability times the payoff
    /// range) the pace reads as k, NaN where there is none; set before the first step. With
    /// `pace_gate`, the gate: the pace leaves alone the infosets whose value is 0 or below.
    /// With `guess_at`, what each infoset's guess is multiplied by, NaN for 1. With `sum_at`,
    /// the regret sum each infoset is held at, NaN for an infoset left alone
    pub pace_signal: Vec<f64>,
    /// Per edge (`GameTree::children`): the baseline, and for `Baseline::Mean` the samples
    baseline: Vec<f64>,
    visits: Vec<u32>,
    /// Statistics of the sampled regrets, when measuring their variance
    probe: Option<Box<Probe>>,
    /// Per infoset: the opponent's and chance's reach, summed over its histories (MMD)
    reach_sum: Vec<f64>,
    /// MMD's magnet, as log-probabilities, if it moves
    magnet: Vec<f64>,
    /// The average's weight for iteration `weight_at`, where it is built up step by step
    weight_at: u64,
    weight: f64,
    rng: FastRng,
    points: Points,
    /// The hold in the iteration of the next step
    hold: u64,
    /// With a hold: per action, the regrets its traversals have sampled so far, and the
    /// infosets they are at (as a list, and marked)
    held: Vec<f64>,
    held_infosets: Vec<usize>,
    held_marks: Vec<bool>,
    /// Nodes visited so far: the measure of work that doesn't depend on the machine
    pub touches: u64,
    /// Full-width iterations (a pass per player each, or one for both), or sampled traversals
    pub steps: u64,
    /// Play this strategy instead of the rule's, to measure what the updates expect
    pub frozen: Option<Vec<f64>>,
    // a full pass's buffers: the current strategy per action, then per node and player
    sigma: Vec<f64>,
    reach_cf: [Vec<f64>; 2],
    reach_own: [Vec<f64>; 2],
    values: Vec<f64>,
    // a traversal's buffers, as a stack
    scratch: Vec<f64>,
    top: usize,
}

impl<'g> Solver<'g> {
    pub fn new(game: &'g GameTree, algo: Algo, seed: u64) -> Solver<'g> {
        if let Err(message) = algo.check() {
            panic!("{}", message);
        }
        let actions = game.num_actions();
        let nodes = if algo.estimator == Estimator::Full { game.nodes.len() } else { 0 };
        let rule = &algo.rule;
        let renew = rule.average_restart.is_some();
        let instant = rule.predict || rule.mmd.is_some() || rule.chop.is_some() || rule.restart.is_some() || rule.greedy.is_some() || renew;
        let moving = rule.mmd.as_ref().is_some_and(|m| m.magnet_rate > 0.0);
        let sampled = algo.estimator != Estimator::Full;
        let sampled_prediction = rule.predict && sampled;
        let sampled_mmd = rule.mmd.is_some() && sampled;
        let pending = sampled_prediction && rule.guess.source != GuessSource::Current;
        let edges = if algo.baseline != Baseline::None { game.children.len() } else { 0 };
        let infosets = game.infosets();
        let holding = algo.hold != Hold::Fixed(1);
        let mut solver = Solver {
            game,
            regrets: vec![0.0; actions],
            strategy_sums: vec![0.0; actions],
            last: vec![0; infosets],
            instant: vec![0.0; if instant { actions } else { 0 }],
            pulled: vec![0.0; if rule.pull.is_some() { actions } else { 0 }],
            instant_at: vec![0; if sampled_prediction || sampled_mmd { infosets } else { 0 }],
            pending: vec![0.0; if pending { actions } else { 0 }],
            local_count: vec![0; if rule.local || sampled_mmd { infosets } else { 0 }],
            noise: vec![0.0; if rule.soft_floor.is_some() { actions } else { 0 }],
            noise_count: vec![0; if rule.soft_floor.is_some() { actions } else { 0 }],
            fit_before: vec![0.0; if rule.fit { actions } else { 0 }],
            fit_cross: vec![0.0; if rule.fit { infosets } else { 0 }],
            fit_square: vec![0.0; if rule.fit { infosets } else { 0 }],
            fit_count: vec![0; if rule.fit { infosets } else { 0 }],
            shrink_mean: vec![0.0; if rule.shrink.is_some() { actions } else { 0 }],
            shrink_square: vec![0.0; if rule.shrink.is_some() { actions } else { 0 }],
            shrink_count: vec![0; if rule.shrink.is_some() { infosets } else { 0 }],
            adapt_before: vec![0.0; if rule.adapt.is_some() { actions } else { 0 }],
            adapt_fit: vec![1.0; if rule.adapt.is_some() { infosets } else { 0 }],
            adapt_count: vec![0; if rule.adapt.is_some() { infosets } else { 0 }],
            flip_support: vec![0; if rule.flip.is_some() { actions } else { 0 }],
            flip_share: vec![0.0; if rule.flip.is_some() { infosets } else { 0 }],
            flip_count: vec![0; if rule.flip.is_some() { infosets } else { 0 }],
            gain_before: vec![0.0; if rule.gain.is_some() { actions } else { 0 }],
            gain_sigma: vec![0.0; if rule.gain.is_some() { actions } else { 0 }],
            gain_k: vec![0.0; if rule.gain.is_some() { infosets } else { 0 }],
            gain_count: vec![0; if rule.gain.is_some() { infosets } else { 0 }],
            gain_k2: vec![0.0; if rule.pace_sig.is_some() { infosets } else { 0 }],
            gain_cross: vec![0.0; if rule.gain_pooled { infosets } else { 0 }],
            gain_square: vec![0.0; if rule.gain_pooled { infosets } else { 0 }],
            gain_skip: vec![false; if rule.gain_pooled || rule.fit_skip { infosets } else { 0 }],
            lifts: 0,
            paced_down: 0,
            paced_up: 0,
            holding: false,
            hold_mark: 0,
            holds: 0,
            pace_factor: vec![1.0; if rule.pace.is_some() { infosets } else { 0 }],
            undo_peaks: vec![0.0; if rule.undo_peak { infosets } else { 0 }],
            undo_taken: vec![0.0; if rule.undo_add { infosets } else { 0 }],
            pace_streak: vec![0; if rule.pace_wait.is_some() { infosets } else { 0 }],
            pace_flip: vec![false; if rule.pace_sym || rule.pace_grow.is_some() || rule.pace_free_flip.is_some() { infosets } else { 0 }],
            pace_pending: vec![1.0; if rule.pace_sym { infosets } else { 0 }],
            pace_flips: vec![0; if rule.pace_grow.is_some() { infosets } else { 0 }],
            pace_grown: vec![1.0; if rule.pace_grow.is_some() { infosets } else { 0 }],
            grow_test: match rule.pace_grow_test {
                Some((_, _, b, _, _)) => vec![GrowTest { block: b, ..GrowTest::default() }; infosets],
                None => Vec::new(),
            },
            pace_free_streak: vec![0; if rule.pace_free_history.is_some() { infosets } else { 0 }],
            pace_free_flips: vec![0; if rule.pace_free_flip.is_some() { infosets } else { 0 }],
            pace_exempt_state: vec![0; if rule.pace_exempt.is_some() { infosets } else { 0 }],
            paced_back: 0,
            paced_grown: 0,
            grow_kept: 0,
            grow_undone: 0,
            #[cfg(test)]
            pace_before: vec![f64::NAN; if rule.pace.is_some() { infosets } else { 0 }],
            switched: false,
            switch_mark: 0,
            scale_max: vec![0.0; if rule.chop.is_some() || rule.restart.is_some() { infosets } else { 0 }],
            apc_prev: vec![0.0; if rule.apc.is_some() { actions } else { 0 }],
            apc_base: vec![0.0; if rule.apc.is_some() { actions } else { 0 }],
            apc_num: vec![0.0; if rule.apc.is_some() { infosets } else { 0 }],
            apc_den: vec![0.0; if rule.apc.is_some() { infosets } else { 0 }],
            ir_shift: vec![0.0; if rule.ir { infosets } else { 0 }],
            mi_prev: vec![0.0; if rule.mi.is_some() { actions } else { 0 }],
            mi_point: vec![0.0; if rule.mi.is_some() { actions } else { 0 }],
            mi_count: 1.0,
            mi_local: vec![1.0; if rule.mi.is_some_and(|(_, local)| local) { infosets } else { 0 }],
            mi_sums: (0.0, 0.0),
            mi_unit: vec![0.0; if rule.mi.is_some() && (rule.mi_rel || rule.mi_reach) { infosets } else { 0 }],
            mi_growths: 0,
            mi_last_growth: 0,
            floor_reach: vec![0.0; if rule.chop_reach || (rule.mi.is_some() && rule.mi_reach) { infosets } else { 0 }],
            payoff_span: if rule.chop_reach || rule.mi_reach {
                let (low, high) = game.payoff_range();
                high - low
            } else {
                0.0
            },
            clock_origin: 0,
            sums_now: vec![0.0; if rule.greedy.is_some() || renew { actions } else { 0 }],
            greedy_sum: 0.0,
            greedy_count: 0,
            renewal: renew.then(|| Box::new(Renewal::new(game, algo.rule.precise))),
            checks: 0,
            restarts: 0,
            resets: 0,
            rollbacks: 0,
            events: None,
            support: vec![],
            support_order: vec![],
            support_buffers: (vec![], vec![]),
            support_changed: 0,
            support_flipped_at: vec![],
            support_recent: 0,
            support_log: None,
            sums_log: None,
            pace_signal: vec![],
            baseline: vec![0.0; edges],
            visits: vec![0; if algo.baseline == Baseline::Mean { edges } else { 0 }],
            probe: None,
            reach_sum: vec![0.0; if rule.mmd.is_some() { game.infosets() } else { 0 }],
            // uniform: the constant doesn't matter
            magnet: vec![0.0; if moving { actions } else { 0 }],
            weight_at: 1,
            weight: 1.0,
            rng: FastRng::from_seed(seed),
            points: Points::new(game, algo.chance, seed),
            hold: algo.hold.at(algo.batch, 0),
            held: vec![0.0; if holding { actions } else { 0 }],
            held_infosets: vec![],
            held_marks: vec![false; if holding { infosets } else { 0 }],
            touches: 0,
            steps: 0,
            frozen: None,
            sigma: vec![0.0; if nodes > 0 { actions } else { 0 }],
            reach_cf: [vec![0.0; nodes], vec![0.0; nodes]],
            reach_own: [vec![0.0; nodes], vec![0.0; nodes]],
            values: vec![0.0; nodes],
            scratch: vec![],
            top: 0,
            algo,
        };
        // Smooth PRM+ and MI-SPRM+ start at the floor, spread evenly (as does z(0))
        let start = {
            let rule = &solver.algo.rule;
            if let Some((eta, _)) = rule.mi {
                // a relative floor has no unit before the first pass: level 0
                if rule.mi_rel || rule.mi_reach { None } else { Some(1.0 / eta) }
            } else if rule.chop_abs {
                rule.chop
            } else {
                None
            }
        };
        if let Some(level) = start {
            for infoset in 0..game.infosets() {
                let range = game.actions(infoset);
                let each = level / range.len() as f64;
                solver.regrets[range.clone()].fill(each);
                if !solver.mi_point.is_empty() {
                    solver.mi_point[range].fill(each);
                }
            }
        }
        solver
    }

    /// One full-width iteration, or one sampled traversal
    pub fn step(&mut self) {
        match self.algo.estimator {
            Estimator::Full => self.full_iteration(),
            estimator => {
                let (player, t) = self.traversal();
                let w = self.weight(t);
                // sampled MMD collects its feedback in the walk that takes baselines
                let mmd = self.algo.rule.mmd.is_some();
                match (estimator, self.algo.baseline) {
                    (Estimator::External, Baseline::None) if !mmd => {
                        self.external(0, player, t, w);
                    }
                    (Estimator::Outcome { epsilon }, Baseline::None) if !mmd => {
                        self.outcome(0, player, t, w, epsilon, 1.0);
                    }
                    _ => {
                        let (value, _) = self.walk(0, player, t, w, 1.0);
                        if let Some(probe) = &mut self.probe {
                            probe.root[0] += 1.0;
                            probe.root[1] += value;
                            probe.root[2] += value * value;
                        }
                    }
                }
                self.steps += 1;
                self.points.finish(player);
                if let Some(probe) = &mut self.probe {
                    probe.flush(player);
                }
                if self.hold > 1 && self.steps % self.hold == 0 {
                    self.end_hold(t);
                }
                if matches!(self.algo.hold, Hold::Sqrt(_)) && self.steps % (2 * self.algo.batch) == 0 {
                    self.hold = self.algo.hold.at(self.algo.batch, self.steps / 2);
                }
                if self.renewal.is_some() && self.traversal().1 > t {
                    self.renew_sampled();
                }
            }
        }
    }

    /// The next traversal's player and iteration (counted from 1)
    fn traversal(&self) -> (u8, u64) {
        let algo = &self.algo;
        // a clock of 0 nodes means the clock runs on traversals
        let t = self.touches.checked_div(algo.clock_nodes).unwrap_or(self.steps / (2 * algo.batch)) + 1;
        ((self.steps / self.hold % 2) as u8, if algo.stop > 0 { t.min(algo.stop) } else { t })
    }

    /// The iteration the next step belongs to
    fn next_iteration(&self) -> u64 {
        match self.algo.estimator {
            Estimator::Full => self.steps + 1,
            _ => self.traversal().1,
        }
    }

    /// Iteration t's weight in the average strategy. (Iterations only go forward.)
    fn weight(&mut self, t: u64) -> f64 {
        let initial = self.algo.rule.initial_weight(t);
        initial * self.base_weight(t)
    }

    /// The weight strategies at `infoset` enter the average with: the iteration's `w`, or
    /// with local clocks the weight of the infoset's own iteration count
    fn weight_here(&self, infoset: usize, w: f64) -> f64 {
        let rule = &self.algo.rule;
        if !rule.local {
            return w;
        }
        let n = self.local_count[infoset];
        rule.initial_weight(n) * rule.plain_weight(n)
    }

    fn base_weight(&mut self, t: u64) -> f64 {
        let rule = &self.algo.rule;
        match &rule.schedule {
            Some(schedule) if !schedule.as_printed => (t as f64).powf(schedule.gamma(t)),
            // A sum that shrinks by (t / (t + 1))^gamma before iteration t + 1 is added:
            // dividing that out, iteration t + 1 weighs ((t + 1) / t)^gamma times what
            // iteration t did
            Some(schedule) => {
                while self.weight_at < t {
                    let at = self.weight_at as f64;
                    self.weight *= ((at + 1.0) / at).powf(schedule.gamma(self.weight_at));
                    self.weight_at += 1;
                }
                self.weight
            }
            None => rule.plain_weight(t),
        }
    }

    /// Applies the discounts an infoset's regrets owe at iteration `t`
    fn catch_up(&mut self, infoset: usize, t: u64) {
        let rule = &self.algo.rule;
        if rule.local {
            // the infoset's own clock: one tick per iteration it is visited in
            if self.last[infoset] >= t {
                return;
            }
            self.last[infoset] = t;
            self.local_count[infoset] += 1;
            let n = self.local_count[infoset];
            if n > 1 && rule.discounts() {
                let (positive, negative) = rule.discount(n - 1, n);
                for r in self.regrets[self.game.actions(infoset)].iter_mut() {
                    *r *= if *r > 0.0 { positive } else { negative };
                }
                if !self.undo_taken.is_empty() {
                    self.undo_taken[infoset] *= positive;
                }
            }
            return;
        }
        if !rule.discounts() {
            return;
        }
        let last = self.last[infoset];
        if last >= t {
            return;
        }
        self.last[infoset] = t;
        if last == 0 {
            return;
        }
        let (positive, negative) = rule.discount(last, t);
        for r in self.regrets[self.game.actions(infoset)].iter_mut() {
            *r *= if *r > 0.0 { positive } else { negative };
        }
        if !self.undo_taken.is_empty() {
            // what the pace took would have been discounted with the rest
            self.undo_taken[infoset] *= positive;
        }
    }

    /// The strategy an infoset's state gives (its regrets already discounted), into `out`
    fn strategy_of(&self, infoset: usize, out: &mut [f64]) {
        let range = self.game.actions(infoset);
        if let Some(frozen) = &self.frozen {
            out.copy_from_slice(&frozen[range]);
        } else if self.algo.rule.mmd.is_some() {
            softmax(&self.regrets[range], out);
        } else if self.algo.rule.predict {
            let scale = self.guess_scale(infoset);
            for ((o, &r), &guess) in out.iter_mut().zip(&self.regrets[range.clone()]).zip(&self.instant[range.clone()]) {
                *o = r + scale * guess;
            }
            if self.algo.rule.ir {
                let norm2: f64 = self.regrets[range].iter().map(|r| r.max(0.0).powi(2)).sum();
                ir_point(out, norm2);
            } else {
                if let Some(level) = self.chop_level(infoset) {
                    chop(out, level);
                }
                normalise_positive(out);
            }
        } else {
            regret_match(&self.regrets[range], out);
        }
    }

    /// The level an infoset's regrets (and the point it plays) are projected up to, if any:
    /// `/chop`'s (scaled or absolute) or MI-SPRM+'s floor
    fn chop_level(&self, infoset: usize) -> Option<f64> {
        let rule = &self.algo.rule;
        if let Some((eta, local)) = rule.mi {
            let count = if local { self.mi_local[infoset] } else { self.mi_count };
            return Some(if rule.mi_rel || rule.mi_reach { count * self.mi_unit[infoset] / eta } else { count / eta });
        }
        rule.chop.map(|k| {
            if rule.chop_abs {
                k
            } else if rule.chop_reach {
                k * self.payoff_span * self.floor_reach[infoset]
            } else {
                k * self.scale_max[infoset]
            }
        })
    }

    /// With `apc`: an infoset's alpha, from its sums so far (0 before any)
    fn apc_alpha(&self, infoset: usize, amax: f64) -> f64 {
        let (num, den) = (self.apc_num[infoset], self.apc_den[infoset]);
        if !(num > 0.0) {
            0.0
        } else if !(den > 0.0) {
            amax
        } else {
            (num / den).sqrt().min(amax)
        }
    }

    /// The strategy an infoset plays at iteration `t`, into `out`
    fn strategy_at(&mut self, infoset: usize, t: u64, out: &mut [f64]) {
        if self.frozen.is_none() {
            self.catch_up(infoset, t);
            self.fold(infoset, t);
        }
        self.strategy_of(infoset, out);
    }

    /// At an infoset's first visit in a new iteration, under sampling: a guess that isn't
    /// the current one takes in the iterations since it last did, and sampled MMD takes the
    /// step its collected feedback calls for
    fn fold(&mut self, infoset: usize, t: u64) {
        if self.instant_at.is_empty() {
            return;
        }
        let at = self.instant_at[infoset];
        if at >= t {
            return;
        }
        let range = self.game.actions(infoset);
        if self.algo.rule.mmd.is_some() {
            let reach = self.reach_sum[infoset];
            if reach > 0.0 {
                self.local_count[infoset] += 1;
                self.mmd_step(infoset, self.local_count[infoset], reach);
                self.instant[range].fill(0.0);
                self.reach_sum[infoset] = 0.0;
            }
            self.instant_at[infoset] = t;
            return;
        }
        let guess = self.algo.rule.guess;
        if guess.source == GuessSource::Current {
            // `start_instant` keeps this guess
            return;
        }
        if at > 0 {
            let lambda = guess.smooth;
            // the iterations between added nothing here
            let decay = (1.0 - lambda).powf((t - at - 1) as f64);
            for slot in range {
                self.instant[slot] = decay * ((1.0 - lambda) * self.instant[slot] + lambda * self.pending[slot]);
                self.pending[slot] = 0.0;
            }
        }
        self.instant_at[infoset] = t;
    }

    /// The guess an infoset would play with at iteration `t`, per action, into `out`
    fn guess_at(&self, infoset: usize, t: u64, out: &mut [f64]) {
        let range = self.game.actions(infoset);
        let guess = self.algo.rule.guess;
        out.copy_from_slice(&self.instant[range.clone()]);
        if self.pending.is_empty() {
            return;
        }
        let at = self.instant_at[infoset];
        if at > 0 && at < t {
            let lambda = guess.smooth;
            let decay = (1.0 - lambda).powf((t - at - 1) as f64);
            for (o, &p) in out.iter_mut().zip(&self.pending[range]) {
                *o = decay * ((1.0 - lambda) * *o + lambda * p);
            }
        }
    }

    #[inline(always)]
    fn add_regret(&mut self, slot: usize, regret: f64) {
        let rule = &self.algo.rule;
        let floor = match rule.soft_floor {
            Some(k) => {
                let count = &mut self.noise_count[slot];
                *count = (*count + 1).min(1000);
                let rate = 1.0 / *count as f64;
                let mean_square = &mut self.noise[slot];
                *mean_square += rate * (regret * regret - *mean_square);
                Some(-k * mean_square.sqrt())
            }
            None if rule.floor => Some(0.0),
            None => None,
        };
        let r = &mut self.regrets[slot];
        *r += regret;
        if let Some(floor) = floor
            && *r < floor
        {
            *r = floor;
        }
        if !self.instant_at.is_empty() {
            if self.pending.is_empty() {
                self.instant[slot] += regret;
            } else if rule.guess.source == GuessSource::Previous {
                self.pending[slot] += regret;
            }
        }
    }

    /// Before a traversal's regrets at an infoset: starts its update, or with a hold notes it
    /// for the hold's end
    #[inline(always)]
    fn start_regrets(&mut self, infoset: usize, t: u64) {
        if self.hold == 1 {
            self.start_instant(infoset, t);
        } else if !std::mem::replace(&mut self.held_marks[infoset], true) {
            self.held_infosets.push(infoset);
        }
    }

    /// A regret a traversal sampled: added to the action's, or with a hold to the hold's sum
    #[inline(always)]
    fn sampled_regret(&mut self, slot: usize, regret: f64) {
        if self.hold == 1 {
            self.add_regret(slot, regret);
        } else {
            self.held[slot] += regret;
        }
        if let Some(probe) = &mut self.probe {
            probe.add(slot, regret);
        }
    }

    /// Adds what a hold's traversals sampled, as one update of each infoset they updated
    fn end_hold(&mut self, t: u64) {
        while let Some(infoset) = self.held_infosets.pop() {
            self.held_marks[infoset] = false;
            self.start_instant(infoset, t);
            for slot in self.game.actions(infoset) {
                let regret = std::mem::take(&mut self.held[slot]);
                self.add_regret(slot, regret);
            }
        }
    }

    /// Under sampling with prediction: an infoset's prediction is what its latest iteration
    /// added, so the first update of an iteration clears what the one before added
    fn start_instant(&mut self, infoset: usize, t: u64) {
        if self.instant_at.is_empty() || !self.pending.is_empty() || self.instant_at[infoset] == t {
            return;
        }
        let range = self.game.actions(infoset);
        if self.algo.rule.fit && self.instant_at[infoset] > 0 {
            // how well the iteration before predicted the one `instant` holds
            let (mut cross, mut square) = (0.0, 0.0);
            for (&before, &after) in self.fit_before[range.clone()].iter().zip(&self.instant[range.clone()]) {
                cross += before * after;
                square += before * before;
            }
            let count = &mut self.fit_count[infoset];
            *count = (*count + 1).min(FIT_MEMORY);
            let rate = 1.0 / *count as f64;
            self.fit_cross[infoset] += rate * (cross - self.fit_cross[infoset]);
            self.fit_square[infoset] += rate * (square - self.fit_square[infoset]);
            self.fit_before[range.clone()].copy_from_slice(&self.instant[range.clone()]);
        }
        if self.algo.rule.shrink.is_some() && self.instant_at[infoset] > 0 {
            // `instant` holds a finished iteration's regrets
            let count = &mut self.shrink_count[infoset];
            *count = (*count + 1).min(FIT_MEMORY);
            let rate = 1.0 / *count as f64;
            for slot in range.clone() {
                let x = self.instant[slot];
                self.shrink_mean[slot] += rate * (x - self.shrink_mean[slot]);
                self.shrink_square[slot] += rate * (x * x - self.shrink_square[slot]);
            }
        }
        self.instant_at[infoset] = t;
        self.instant[range].fill(0.0);
    }

    /// With an adapted guess, after a full pass: how well the guess the infoset played
    /// predicted the regrets the pass added, folded into its running mean
    fn adapt_update(&mut self, infoset: usize, memory: u32) {
        let range = self.game.actions(infoset);
        let (mut cross, mut square) = (0.0, 0.0);
        for (&before, &after) in self.adapt_before[range.clone()].iter().zip(&self.instant[range]) {
            cross += before * after;
            square += before * before;
        }
        // no guess (the first iteration, or just after a restart): nothing to judge
        if !(square > 0.0) {
            return;
        }
        let count = &mut self.adapt_count[infoset];
        *count = (*count + 1).min(memory);
        let rate = 1.0 / *count as f64;
        let fit = (cross / square).clamp(-1.0, 1.0);
        self.adapt_fit[infoset] += rate * (fit - self.adapt_fit[infoset]);
    }

    /// With a gain-held guess, after a full pass (its regrets added and floored): the
    /// cycle model's gain at the infoset, folded into its running mean; with MASS, its
    /// regrets lifted where no scale would stop a cycle
    fn gain_update(&mut self, infoset: usize, memory: u32, c: f64, mass: bool) {
        let range = self.game.actions(infoset);
        let (mut cross, mut square, mut tilt, mut total) = (0.0, 0.0, 0.0, 0.0);
        for a in range.clone() {
            let (dr, dx) = (self.instant[a] - self.gain_before[a], self.sigma[a] - self.gain_sigma[a]);
            cross += dr * dx;
            square += dx * dx;
            tilt += 0.5 * (self.sigma[a] + self.gain_sigma[a]) * dx;
            total += dr;
        }
        if self.algo.rule.gain_projected {
            // dr projected through the normalisation: dx . (dr - m (1 . dr))
            cross -= tilt * total;
        }
        if !self.pace_flip.is_empty() {
            // the regret increment against the last pass's, over the actions either played
            let mut dot = 0.0;
            for a in range.clone() {
                if self.sigma[a] > 1e-9 || self.gain_sigma[a] > 1e-9 {
                    dot += self.instant[a] * self.gain_before[a];
                }
            }
            self.pace_flip[infoset] = self.gain_count[infoset] > 0 && dot < 0.0;
            if let Some((_, w)) = self.algo.rule.pace_free_flip {
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                self.pace_free_flips[infoset] = ((self.pace_free_flips[infoset] << 1) | self.pace_flip[infoset] as u64) & mask;
            }
        }
        self.gain_sigma[range.clone()].copy_from_slice(&self.sigma[range.clone()]);
        let seen = self.gain_count[infoset];
        if seen == 0 {
            // the first pass: nothing to compare with
            self.gain_count[infoset] = 1;
            return;
        }
        if let Some((w, q, _, pooled, double)) = self.algo.rule.pace_grow_test {
            self.grow_test_update(infoset, -cross, square, w, q, pooled, double);
        }
        if self.algo.rule.gain_pooled {
            if std::mem::replace(&mut self.gain_skip[infoset], false) {
                // the move was the restart's
            } else if square > 0.0 {
                let n = seen.min(memory) as f64;
                self.gain_count[infoset] = (seen + 1).min(memory + 1);
                self.gain_cross[infoset] += (-cross - self.gain_cross[infoset]) / n;
                self.gain_square[infoset] += (square - self.gain_square[infoset]) / n;
                self.gain_k[infoset] = (self.gain_cross[infoset] / self.gain_square[infoset]).max(0.0);
            }
        } else if !self.gain_skip.is_empty() && std::mem::replace(&mut self.gain_skip[infoset], false) {
            // with /fitskip: the move was the restart's
        } else if square > self.algo.rule.fit_min.map_or(1e-18, |x| x * x) {
            // a strategy that didn't move says nothing about k
            let k = (-cross / square).max(0.0);
            let n = seen.min(memory);
            self.gain_count[infoset] = (seen + 1).min(memory + 1);
            self.gain_k[infoset] += (k - self.gain_k[infoset]) / n as f64;
            if !self.gain_k2.is_empty() {
                self.gain_k2[infoset] += (k * k - self.gain_k2[infoset]) / n as f64;
            }
        }
        if mass {
            let g = self.gain(infoset);
            if g > 2.0 * c {
                // no scale stops this cycle: a larger regret sum takes smaller steps
                let factor = g / (2.0 * c);
                for r in self.regrets[range].iter_mut() {
                    *r *= factor;
                }
                self.lifts += 1;
            }
        }
    }

    /// With `pace_grow_test`, on each pass after the first: this pass's fit terms (-dr.dx
    /// and |dx|^2, as the gain takes them) into the running pooled means and a pending
    /// test, and the test's decision once it has W moving passes (or after 4 W)
    #[allow(clippy::too_many_arguments)]
    fn grow_test_update(&mut self, infoset: usize, cross: f64, square: f64, w: u32, q: f64, pooled: bool, double: bool) {
        let moving = square > 1e-18;
        let test = &mut self.grow_test[infoset];
        if moving {
            let n = (test.run_count + 1).min(w) as f64;
            test.run_count = (test.run_count + 1).min(w);
            test.run_cross += (cross - test.run_cross) / n;
            test.run_square += (square - test.run_square) / n;
        }
        if !test.pending {
            return;
        }
        test.age += 1;
        if moving {
            if test.skip {
                test.skip = false;
            } else {
                test.moving += 1;
                test.sum_k += (cross / square).max(0.0);
                test.sum_cross += cross;
                test.sum_square += square;
            }
        }
        if test.moving < w && test.age <= 4 * w {
            return;
        }
        test.pending = false;
        let (factor, g_before, count) = (test.factor, test.g_before, test.moving);
        let k_after = if pooled {
            if test.sum_square > 0.0 { (test.sum_cross / test.sum_square).max(0.0) } else { 0.0 }
        } else if count > 0 {
            test.sum_k / count as f64
        } else {
            0.0
        };
        let range = self.game.actions(infoset);
        let total: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
        let g_after = if total > 0.0 { k_after / total } else { 0.0 };
        let undo = match self.algo.rule.pace_grow_coin {
            // experiment B's control: the same moment, a coin in place of the readings
            Some((p, seed, own)) => {
                let p = match self.pace_signal.get(infoset) {
                    Some(&v) if own && v.is_finite() => v,
                    _ => p,
                };
                let test = &self.grow_test[infoset];
                grow_coin(seed, infoset, test.kept + test.undone) >= p
            }
            None => count > 0 && g_after > q / factor * g_before,
        };
        if count == 0 {
            self.grow_test[infoset].still += 1;
        }
        if undo {
            // the gain did not fall with the sum: the growth is undone, and the infoset waits
            let back = 1.0 / factor;
            for r in self.regrets[range].iter_mut() {
                *r *= back;
            }
            if !self.pace_factor.is_empty() {
                self.pace_factor[infoset] *= back;
            }
            self.pace_grown[infoset] *= back;
            let test = &mut self.grow_test[infoset];
            test.blocked_until = self.steps + (test.block * w as f64).ceil() as u64;
            if double {
                test.block *= 2.0;
            }
            test.undone += 1;
            self.grow_undone += 1;
        } else {
            self.grow_test[infoset].kept += 1;
            self.grow_kept += 1;
        }
    }

    /// With `pace_grow`, for `lab run --growth`: per infoset, its product of growths now
    pub fn grown_now(&self) -> &[f64] {
        &self.pace_grown
    }

    /// With `pace_grow_test`, for `lab run --growth`: the infoset's growths over the run, as
    /// [started, kept, undone, decided without a moving pass, ended by a restart], and its
    /// next block (in multiples of W)
    pub fn growth_counts(&self, infoset: usize) -> ([u32; 5], f64) {
        let t = &self.grow_test[infoset];
        ([t.grown, t.kept, t.undone, t.still, t.ended], t.block)
    }

    /// `lab cycle --kick` (topic 10's follow-up 5): multiply one infoset's regrets by
    /// `factor`, its sum's intervention alone (its strategy is unchanged; the pace's product
    /// and every other record are left as they are)
    pub fn scale_regrets(&mut self, infoset: usize, factor: f64) {
        let range = self.game.actions(infoset);
        for r in self.regrets[range].iter_mut() {
            *r *= factor;
        }
    }

    /// With `sum_at`, after an infoset's update: its regrets multiplied so that their sum is
    /// the value given for it
    fn hold_sum(&mut self, infoset: usize) {
        let Some(&target) = self.pace_signal.get(infoset) else { return };
        let total: f64 = self.regrets[self.game.actions(infoset)].iter().map(|r| r.max(0.0)).sum();
        if target > 0.0 && target.is_finite() && total > 0.0 {
            self.scale_regrets(infoset, target / total);
        }
    }

    /// With a gain-held guess: the cycle model's gain at the infoset now, its running k
    /// over its accumulated regret (0 with none)
    fn gain(&self, infoset: usize) -> f64 {
        let total: f64 = self.regrets[self.game.actions(infoset)].iter().map(|r| r.max(0.0)).sum();
        if total > 0.0 { self.gain_k[infoset] / total } else { 0.0 }
    }

    /// With `pace_sig`: the standard error of the infoset's running k, from the running
    /// means of k and k squared over the passes the mean holds (the count while it is a
    /// plain mean, 2M - 1 once it runs at rate 1/M)
    fn gain_se(&self, infoset: usize) -> f64 {
        let Some((memory, _, _)) = self.algo.rule.gain else { return 0.0 };
        let seen = self.gain_count[infoset].saturating_sub(1).max(1);
        let n = if seen < memory { seen } else { 2 * memory - 1 } as f64;
        let k = self.gain_k[infoset];
        ((self.gain_k2[infoset] - k * k).max(0.0) / n).sqrt()
    }

    /// With a pace, after the infoset's `gain_update`: its regrets multiplied so that its
    /// gain moves into [LOW, HIGH]. Below LOW they shrink by g / LOW, but by no less than
    /// RATE and not below what the pass added (its regrets' L1 norm over their sum); above
    /// HIGH they grow by g / HIGH. Nothing until the gain has a fit.
    fn pace_update(&mut self, infoset: usize, low: f64, high: Option<f64>, rate: f64) {
        if self.gain_count[infoset] < 2 {
            return;
        }
        let range = self.game.actions(infoset);
        let mut total: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
        #[cfg(test)]
        {
            self.pace_before[infoset] = total;
        }
        if self.algo.rule.pace_gate && self.pace_signal.get(infoset).is_some_and(|&v| v <= 0.0) {
            // topic 11 follow-up 2: an infoset the gate closes is left alone
            return;
        }
        if total <= 0.0 {
            // no positive regret: no gain to set a pace by
            return;
        }
        let rule = &self.algo.rule;
        let (sym, grow, free_history, exempt) = (rule.pace_sym, rule.pace_grow, rule.pace_free_history, rule.pace_exempt);
        let flipped = !self.pace_flip.is_empty() && self.pace_flip[infoset];
        if sym && flipped && self.pace_pending[infoset] < 1.0 {
            // the increment turned: take back the provisional shrinks since the last turn
            let back = 1.0 / std::mem::replace(&mut self.pace_pending[infoset], 1.0);
            self.pace_factor[infoset] *= back;
            for r in self.regrets[range.clone()].iter_mut() {
                *r *= back;
            }
            total *= back;
            self.paced_back += 1;
        }
        let g = match self.algo.rule.pace_pun {
            // topic 11: the static punishability signal in place of the fitted k
            Some(c) => match self.pace_signal.get(infoset) {
                Some(&v) if v.is_finite() => c * v / total,
                _ => return,
            },
            None => self.gain_k[infoset] / total,
        };
        // with /pacesig: the fit's upper bound, k + Z SE, over the sum
        let g_hi = match self.algo.rule.pace_sig {
            Some(z) => g + z * self.gain_se(infoset) / total,
            None => g,
        };
        // with /margin:M, a gain within M (relative) of a threshold goes the conservative
        // way: no crawl, no freedom from the cap (with M = 0 these are the plain tests)
        let margin = self.algo.rule.margin.unwrap_or(0.0);
        let crawling = g > margin * low && g_hi < low * (1.0 - margin);
        if !self.pace_streak.is_empty() {
            let streak = &mut self.pace_streak[infoset];
            *streak = if crawling { streak.saturating_add(1) } else { 0 };
        }
        if let Some((t, _, on_g)) = free_history {
            let x = if on_g { g } else { self.gain_k[infoset] };
            let streak = &mut self.pace_free_streak[infoset];
            *streak = if x < t { streak.saturating_add(1) } else { 0 };
        }
        if let Some((step, lo, hi)) = exempt
            && self.pace_exempt_state[infoset] == 0
            && self.steps >= step
        {
            // decided once, on the pass after STEP iterations
            self.pace_exempt_state[infoset] = if self.steps == step && g >= lo && g <= hi { 1 } else { 2 };
        }
        if let Some((_, w, _, _)) = grow {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            self.pace_flips[infoset] = ((self.pace_flips[infoset] << 1) | flipped as u64) & mask;
        }
        // where the gain sees no self-feedback: no cap, and shrinks are kept, flip or not
        let free = self.algo.rule.pace_cap_free.is_some_and(|free| g < free * (1.0 - margin))
            || free_history.is_some_and(|(_, n, _)| self.pace_free_streak[infoset] >= n)
            || (exempt.is_some() && self.pace_exempt_state[infoset] == 1)
            || self.algo.rule.pace_free_flip.is_some_and(|(frac, w)| self.pace_free_flips[infoset].count_ones() as f64 > frac * w as f64);
        let waited = self.algo.rule.pace_wait.is_none_or(|n| self.pace_streak[infoset] >= n);
        let factor = match high {
            Some(high) if g > high * (1.0 + margin) => {
                // a step so long the infoset would cycle: a larger sum takes shorter ones,
                // with a refund only as much larger as the pace made it smaller
                let factor = g / high;
                if self.algo.rule.pace_refund {
                    let back = 1.0 / self.pace_factor[infoset];
                    if back <= 1.0 {
                        return;
                    }
                    if factor >= back {
                        // all of it back: the product is 1 again, exactly
                        self.pace_factor[infoset] = 1.0;
                        self.paced_up += 1;
                        for r in self.regrets[range].iter_mut() {
                            *r *= back;
                        }
                        return;
                    }
                }
                self.paced_up += 1;
                factor
            }
            _ if crawling && waited && !self.holding && !(sym && flipped && !free) => {
                // crawling: a smaller sum takes longer steps, at most 1 / RATE times as long
                // after one pass, and never a sum smaller than the regrets this pass added
                let size: f64 = self.instant[range.clone()].iter().map(|r| r.abs()).sum();
                let mut factor = (g_hi / low).max(rate).max(size / total);
                if let Some(cap) = self.algo.rule.pace_cap
                    && !free
                {
                    // and never more than CAP all told (where the gain sees self-feedback)
                    factor = factor.max(1.0 / (cap * self.pace_factor[infoset]));
                }
                // and never a product of factors below PACE_MIN: the undo, /pacehold and the
                // refund divide by it (audit finding 6)
                let mut least = self.pace_factor[infoset];
                if sym && !free {
                    least = least.min(self.pace_pending[infoset]);
                }
                factor = factor.max(PACE_MIN / least);
                // with /margin:M, a factor within M of 1 is no shrink (a cap that binds
                // exactly gives 1 give or take an ulp: audit finding 7)
                if factor >= 1.0 - margin {
                    return;
                }
                self.paced_down += 1;
                if sym && !free {
                    self.pace_pending[infoset] *= factor;
                }
                factor
            }
            _ => match grow {
                // flipping again and again where the pace does not shrink: a longer memory
                Some((m, _, f, max))
                    if g >= low
                        && self.algo.rule.pace_grow_from.is_none_or(|n| self.steps >= n)
                        && self.pace_flips[infoset].count_ones() >= m
                        && self.pace_grown[infoset] < max
                        && (!self.algo.rule.pace_grow_off || self.guess_scale(infoset) <= 0.0) =>
                {
                    let factor = f.min(max / self.pace_grown[infoset]);
                    if let Some((_, _, _, pooled, _)) = self.algo.rule.pace_grow_test {
                        // a growth under test: one at a time, not while blocked, and not so
                        // large that the pace would shrink it straight back
                        let test = &self.grow_test[infoset];
                        if test.pending || self.steps < test.blocked_until || g / factor < low {
                            return;
                        }
                        let g_before = if pooled {
                            if test.run_square > 0.0 { (test.run_cross / test.run_square).max(0.0) / total } else { 0.0 }
                        } else {
                            g
                        };
                        if g_before <= 0.0 {
                            return;
                        }
                        let test = &mut self.grow_test[infoset];
                        *test = GrowTest {
                            pending: true,
                            factor,
                            g_before,
                            skip: true,
                            age: 0,
                            moving: 0,
                            sum_k: 0.0,
                            sum_cross: 0.0,
                            sum_square: 0.0,
                            grown: test.grown + 1,
                            ..*test
                        };
                    }
                    self.pace_grown[infoset] *= factor;
                    self.pace_flips[infoset] = 0;
                    self.paced_grown += 1;
                    factor
                }
                _ => return,
            },
        };
        if !self.pace_factor.is_empty() {
            self.pace_factor[infoset] *= factor;
        }
        if !self.undo_taken.is_empty() {
            self.undo_taken[infoset] += (1.0 - factor) * total;
        }
        for r in self.regrets[range].iter_mut() {
            *r *= factor;
        }
    }

    /// With flip detection, after a full pass: whether the support the infoset played
    /// flipped with period two, folded into its running share
    fn flip_update(&mut self, infoset: usize, memory: u32) {
        let range = self.game.actions(infoset);
        let (mut changed, mut back) = (false, true);
        let mut seen = true;
        for a in range {
            let now = self.sigma[a] > 0.0;
            let bits = self.flip_support[a];
            let (last, before) = (bits & 1 == 1, bits & 2 == 2);
            changed |= now != last;
            back &= now == before;
            seen &= bits & 4 == 4;
            // shift: this iteration becomes the last, the last the one before; bit 2 marks
            // that two iterations have been seen
            self.flip_support[a] = (now as u8) | ((last as u8) << 1) | if bits & 8 == 8 { 4 } else { 0 } | 8;
        }
        if !seen {
            return;
        }
        let count = &mut self.flip_count[infoset];
        *count = (*count + 1).min(memory);
        let rate = 1.0 / *count as f64;
        let flipped = if changed && back { 1.0 } else { 0.0 };
        self.flip_share[infoset] += rate * (flipped - self.flip_share[infoset]);
    }

    /// With `weights_literal`: APDCFR+'s weight at iteration `t` as printed, LAMBDA t^BETA /
    /// (KAPPA + t^BETA). The regrets as stored are the printed R(t) over it.
    fn literal_weight(&self, t: u64) -> Option<f64> {
        let rule = &self.algo.rule;
        let (lambda, (kappa, beta)) = (rule.weights_literal?, rule.weights?);
        let x = (t as f64).powf(beta);
        Some(lambda * x / (kappa + x))
    }

    /// What an infoset's guess is multiplied by: the rule's scale (or the switch's), with
    /// an adapted guess its fit, and with a fitted guess the fit (1 until there is one)
    fn guess_scale(&self, infoset: usize) -> f64 {
        let rule = &self.algo.rule;
        let mut scale = match rule.switch {
            Some((other, _, _)) if self.switched => other,
            _ if rule.pull.is_some() => 0.0,
            _ => rule.guess.scale,
        };
        if rule.guess_at
            && let Some(&own) = self.pace_signal.get(infoset)
            && !own.is_nan()
        {
            scale *= own;
        }
        if let Some((_, low)) = rule.adapt {
            scale *= self.adapt_fit[infoset].clamp(low, 1.0);
        }
        if let Some(amax) = rule.apc {
            scale /= 1.0 + self.apc_alpha(infoset, amax);
        }
        if let Some(w) = self.literal_weight(self.next_iteration()) {
            // [w R + m]+ played from the regrets as stored, R / w: the guess over w squared
            scale /= w * w;
        }
        if let Some((_, low)) = rule.flip {
            scale *= 1.0 - (1.0 - low) * (2.0 * self.flip_share[infoset]).min(1.0);
        }
        if let Some((_, c, _)) = rule.gain
            && !rule.gain_noguess
        {
            let g = self.gain(infoset);
            if g > 0.0 {
                if rule.gain_times {
                    scale *= (c / g - 0.5).clamp(0.0, 1.0);
                } else {
                    scale = scale.min((c / g - 0.5).max(0.0));
                }
            }
        }
        if rule.fit {
            let square = self.fit_square[infoset];
            if square > 0.0 {
                scale *= (self.fit_cross[infoset] / square).clamp(0.0, 1.0);
            }
        }
        if let Some(k) = rule.shrink {
            // no guess until two iterations give a variance
            let n = self.shrink_count[infoset];
            if n < 2 {
                return 0.0;
            }
            let correction = n as f64 / (n - 1) as f64;
            let (mut signal, mut noise) = (0.0, 0.0);
            for slot in self.game.actions(infoset) {
                let mean = self.shrink_mean[slot];
                signal += mean * mean;
                noise += correction * (self.shrink_square[slot] - mean * mean).max(0.0);
            }
            scale *= if signal > 0.0 { signal / (signal + k * noise) } else { 0.0 };
        }
        scale
    }

    fn baseline_at(&self, edge: usize) -> f64 {
        if self.baseline.is_empty() { 0.0 } else { self.baseline[edge] }
    }

    /// Teaches an edge's baseline what was sampled below it: `value` under the strategies
    /// the traversal played, `next` under the ones it leaves
    fn learn(&mut self, edge: usize, value: f64, next: f64) {
        match self.algo.baseline {
            Baseline::None | Baseline::Zero => {}
            Baseline::Learned { alpha } => {
                let b = &mut self.baseline[edge];
                *b += alpha * (value - *b);
            }
            Baseline::Mean => {
                self.visits[edge] += 1;
                let b = &mut self.baseline[edge];
                *b += (value - *b) / self.visits[edge] as f64;
            }
            Baseline::Predictive => self.baseline[edge] = next,
        }
    }

    /// A sampled traversal for `player` below `node` that can use a baseline. Chance and,
    /// except under chance sampling, the opponent are sampled; `player` tries every action,
    /// or under outcome sampling one. `ratio` is the probability that the opponent and
    /// chance play to here over the probability that the traversal got here: what a
    /// regret here is weighted by.
    ///
    /// Returns the node's value to P1 under the current strategies, estimated with the
    /// baseline as a control variate, and the same under the strategies this traversal
    /// leaves (which the predictive baseline learns).
    fn walk(&mut self, node: usize, player: u8, t: u64, w: f64, ratio: f64) -> (f64, f64) {
        let g = self.game;
        self.touches += 1;
        let n = &g.nodes[node];
        let first = n.first_edge as usize;
        let count = n.num_edges as usize;
        let infoset = match n.kind {
            Kind::Terminal => return (n.value, n.value),
            Kind::Chance => {
                let k = self.draw_chance(node, player);
                let (v, v_next) = self.walk(g.children[first + k] as usize, player, t, w, ratio);
                let expected: f64 = (first..first + count).map(|e| g.chance[e] * self.baseline_at(e)).sum();
                let b = self.baseline_at(first + k);
                // chance's probability over the sampling's is 1
                self.learn(first + k, v, v_next);
                return (expected + v - b, expected + v_next - b);
            }
            Kind::Decision(_) => n.infoset as usize,
        };
        let Kind::Decision(q) = n.kind else { unreachable!() };
        let start = g.info_offset[infoset] as usize;
        // the strategy, then each action's estimated value now and after the traversal
        let base = self.reserve(3 * count);
        self.strategy_to_scratch(infoset, t, base, count);
        self.top = base + 3 * count;
        if q != player {
            // The opponent's current strategy goes into its average, weighted by its and
            // chance's reach over the sampling's
            let w = self.weight_here(infoset, w);
            for k in 0..count {
                self.strategy_sums[start + k] += w * ratio * self.scratch[base + k];
            }
            if !self.sums_now.is_empty() {
                // with restarts: the average since the last, each iteration alike
                for k in 0..count {
                    self.sums_now[start + k] += ratio * self.scratch[base + k];
                }
            }
            let (value, next) = if self.algo.estimator == Estimator::Chance {
                let (mut value, mut next) = (0.0, 0.0);
                let depth = self.points.depth;
                for k in 0..count {
                    self.points.depth = depth;
                    let s = self.scratch[base + k];
                    let (v, v_next) = self.walk(g.children[first + k] as usize, player, t, w, ratio * s);
                    self.learn(first + k, v, v_next);
                    value += s * v;
                    next += s * v_next;
                }
                (value, next)
            } else {
                let k = self.draw_opponent(node, player, base, count);
                let (v, v_next) = self.walk(g.children[first + k] as usize, player, t, w, ratio);
                let expected: f64 = (0..count).map(|j| self.scratch[base + j] * self.baseline_at(first + j)).sum();
                let b = self.baseline_at(first + k);
                self.learn(first + k, v, v_next);
                // sampled on the strategy: its probability over the sampling's is 1
                (expected + v - b, expected + v_next - b)
            };
            self.top = base;
            return (value, next);
        }
        // the player's own decision: each action's value, now and after
        let (now, after) = (base + count, base + 2 * count);
        if let Estimator::Outcome { epsilon } = self.algo.estimator {
            let a = self.draw_own(node, player, epsilon, base, count);
            let q_a = epsilon / count as f64 + (1.0 - epsilon) * self.scratch[base + a];
            let (v, v_next) = self.walk(g.children[first + a] as usize, player, t, w, ratio / q_a);
            for k in 0..count {
                let b = self.baseline_at(first + k);
                self.scratch[now + k] = b;
                self.scratch[after + k] = b;
            }
            let b = self.baseline_at(first + a);
            self.scratch[now + a] = b + (v - b) / q_a;
            self.scratch[after + a] = b + (v_next - b) / q_a;
            self.learn(first + a, v, v_next);
        } else {
            let depth = self.points.depth;
            for k in 0..count {
                self.points.depth = depth;
                let (v, v_next) = self.walk(g.children[first + k] as usize, player, t, w, ratio);
                self.scratch[now + k] = v;
                self.scratch[after + k] = v_next;
                self.learn(first + k, v, v_next);
            }
        }
        let value: f64 = (0..count).map(|k| self.scratch[base + k] * self.scratch[now + k]).sum();
        let sign = if player == 0 { 1.0 } else { -1.0 };
        if self.algo.rule.mmd.is_some() {
            // MMD's feedback: the actions' values given the infoset was reached, as a
            // reach-weighted mean over the visits of the iteration (`fold` takes the step)
            for k in 0..count {
                self.instant[start + k] += ratio * sign * (self.scratch[now + k] - value);
            }
            self.reach_sum[infoset] += ratio;
        } else {
            self.start_regrets(infoset, t);
            for k in 0..count {
                let regret = ratio * sign * (self.scratch[now + k] - value);
                self.sampled_regret(start + k, regret);
            }
            if self.algo.rule.guess.source == GuessSource::Baseline && !self.pending.is_empty() {
                // the regrets the baselines (as they now stand) imply, without the samples
                let implied: f64 = (0..count).map(|k| self.scratch[base + k] * self.baseline_at(first + k)).sum();
                for k in 0..count {
                    self.pending[start + k] += ratio * sign * (self.baseline_at(first + k) - implied);
                }
            }
        }
        let next = if self.algo.baseline == Baseline::Predictive && self.hold == 1 {
            // the strategy the update leaves, in place of the one played (a hold leaves that)
            let mut scratch = std::mem::take(&mut self.scratch);
            self.strategy_of(infoset, &mut scratch[base..base + count]);
            self.scratch = scratch;
            (0..count).map(|k| self.scratch[base + k] * self.scratch[after + k]).sum()
        } else {
            value
        };
        self.top = base;
        (value, next)
    }

    /// Starts measuring the regrets sampling adds: their mean and variance per traversal
    pub fn start_probe(&mut self) {
        self.probe = Some(Box::new(Probe::new(self.regrets.len())));
    }

    pub fn probe(&self) -> Option<&Probe> {
        self.probe.as_deref()
    }

    /// A pass for P1, then one for P2 against P1's updated strategy; or, with simultaneous
    /// updates, one pass for both
    fn full_iteration(&mut self) {
        let t = self.steps + 1;
        // after a fresh restart the average's clock starts again (`clock_origin` is 0 otherwise)
        let w = self.weight(t - self.clock_origin);
        let passes: &[[bool; 2]] = if self.algo.rule.simultaneous { &[[true, true]] } else { &[[true, false], [false, true]] };
        for &active in passes {
            self.set_strategies(t, active);
            self.full_pass(active, t, w);
            self.touches += self.game.nodes.len() as u64;
        }
        if let Some((eta, false)) = self.algo.rule.mi {
            // one floor for the game: the test over every infoset of both players
            let (df, moved) = std::mem::replace(&mut self.mi_sums, (0.0, 0.0));
            if df > moved {
                self.mi_count += 1.0;
                self.note_growth(t, self.mi_count / eta);
            }
        }
        self.steps += 1;
        if self.renewal.is_some() {
            self.renew();
        }
    }

    /// After an iteration, with restarts: adds its strategies to the average since the
    /// last restart, keeps a snapshot if one is due, and when a check is due restarts
    /// from the best candidate if its NashConv is low enough
    fn renew(&mut self) {
        if self.algo.rule.stable.is_some() || self.support_log.is_some() {
            self.track_support();
        }
        let rule = &self.algo.rule;
        if let Some((_, factor, least)) = rule.switch
            && (self.steps - self.switch_mark) as f64 > factor * self.switch_mark.max(least) as f64
        {
            // restarts have stopped coming: try the other scale
            self.switched = !self.switched;
            self.switch_mark = self.steps;
        }
        if let Some((factor, least)) = self.algo.rule.pace_hold
            && !self.holding
            && (self.steps - self.hold_mark) as f64 > factor * self.hold_mark.max(least) as f64
        {
            // restarts have stopped coming: take back what the pace did since the last one,
            // as a restart would, and shrink nothing more until the next
            self.holding = true;
            self.holds += 1;
            for infoset in 0..self.game.infosets() {
                let back = 1.0 / std::mem::replace(&mut self.pace_factor[infoset], 1.0);
                if !self.pace_pending.is_empty() {
                    self.pace_pending[infoset] = 1.0;
                }
                if back != 1.0 {
                    let range = self.game.actions(infoset);
                    for r in self.regrets[range].iter_mut() {
                        *r *= back;
                    }
                }
            }
        }
        let rule = &self.algo.rule;
        if rule.warmup.is_some_and(|n| self.steps < n) {
            // not yet: the run plays on as if it had no restarts
            return;
        }
        if rule.restart_cap.is_some_and(|cap| self.restarts - self.resets >= cap as u64) {
            // no more restarts, so no more checks for them
            return;
        }
        if rule.free_check.is_some() {
            self.renew_free();
        } else if rule.trigger == Trigger::Exact {
            self.renew_exact();
        } else {
            self.renew_cheap();
        }
    }

    /// Compares the last iterate's support (the sequences it plays with realisation
    /// probability above `SUPPORT_LEVEL`, or the gate's `stable_level`) with the last
    /// iteration's, and notes when it changed (with `stable_share`, per sequence)
    fn track_support(&mut self) {
        let g = self.game;
        if self.support_order.is_empty() {
            // nodes come parents first, so infosets in the order they are first met do too
            let mut seen = vec![false; g.infosets()];
            let mut parents = vec![[u32::MAX; 2]; g.nodes.len()];
            for (i, n) in g.nodes.iter().enumerate() {
                let here = parents[i];
                if let Kind::Decision(p) = n.kind
                    && !std::mem::replace(&mut seen[n.infoset as usize], true)
                {
                    self.support_order.push((n.infoset, here[p as usize]));
                }
                for (k, e) in g.edges(i).enumerate() {
                    let mut next = here;
                    if let Kind::Decision(p) = n.kind {
                        next[p as usize] = g.info_offset[n.infoset as usize] + k as u32;
                    }
                    parents[g.children[e] as usize] = next;
                }
            }
            self.support = vec![false; g.num_actions()];
        }
        let level = self.algo.rule.stable_level.unwrap_or(SUPPORT_LEVEL);
        let window = match (self.algo.rule.stable, self.algo.rule.stable_share) {
            (Some((k, _)), Some(_)) => Some(k),
            _ => None,
        };
        if window.is_some() && self.support_flipped_at.is_empty() {
            self.support_flipped_at = vec![0; g.num_actions()];
        }
        let (mut sigma, mut plans) = std::mem::take(&mut self.support_buffers);
        self.current_strategy(&mut sigma);
        plans.resize(sigma.len(), 0.0);
        let mut flips = 0u64;
        for &(infoset, parent) in &self.support_order {
            let reach = if parent == u32::MAX { 1.0 } else { plans[parent as usize] };
            for a in g.actions(infoset as usize) {
                plans[a] = reach * sigma[a];
                let played = plans[a] > level;
                if played != self.support[a] {
                    self.support[a] = played;
                    flips += 1;
                    if window.is_some() {
                        self.support_flipped_at[a] = self.steps;
                    }
                }
            }
        }
        self.support_buffers = (sigma, plans);
        if let Some(k) = window {
            // sequences whose status changed within the last K iterations, this one included
            let steps = self.steps;
            self.support_recent = self.support_flipped_at.iter().filter(|&&t| t > 0 && steps - t < k).count() as u64;
        }
        if flips > 0 {
            self.support_changed = self.steps;
            if let Some(log) = self.support_log.as_mut() {
                match log.last_mut() {
                    Some(run) if run.1 + 1 == self.steps => {
                        run.1 = self.steps;
                        run.2 += flips;
                    }
                    _ => log.push((self.steps, self.steps, flips)),
                }
            }
        }
    }

    /// `renew` with exact checks
    fn renew_exact(&mut self) {
        let g = self.game;
        let rule = &self.algo.rule;
        let (share, extrapolate) = (rule.average_restart.expect("restarts are on"), rule.extrapolate);
        let (growth, observe, sparse, rollback, rescale) = (rule.check_growth, rule.observe, rule.sparse, rule.rollback, rule.rescale);
        let (mass, mass_ratio) = rule.restart_mass.unwrap_or((1.0, 0.0));
        let trend = rule.trend;
        // with /margin:M, a NashConv within M (relative) of a test's threshold goes the
        // conservative way: no check, no restart, the earlier candidate, the iterate kept
        let margin = rule.margin.unwrap_or(0.0);
        // with the support-stability trigger, checks wait for the support to hold still
        // (with /stableshare, only for fewer than the share of sequences to change)
        let allowed = match (rule.stable, rule.stable_share) {
            (Some((k, once)), None) => (once && self.restarts > self.resets) || self.steps - self.support_changed >= k,
            (Some((k, once)), Some(s)) => {
                (once && self.restarts > self.resets) || (self.steps >= k && (self.support_recent as f64) < s * g.num_actions() as f64)
            }
            (None, _) => true,
        };
        let mut state = self.renewal.take().expect("restarts are on");
        let mut sigma = std::mem::take(&mut state.sigma);
        let mut checks = 0;
        if state.gap.is_nan() {
            self.current_strategy(&mut sigma);
            state.gap = state.nash_conv(&sigma);
            checks += 1;
        }
        for (sum, &now) in state.sums.iter_mut().zip(&self.sums_now) {
            *sum += now;
        }
        state.count += 1;
        if let Some(factor) = rollback
            && state.count as f64 > factor * state.stretch.max(100) as f64
            && let Some((regrets, instant)) = state.saved.take()
        {
            // the restart led nowhere: carry on from where the run was before it
            self.regrets = regrets;
            self.instant = instant;
            state.sums.fill(0.0);
            state.count = 0;
            state.next_check = 1;
            state.snapshots.clear();
            self.rollbacks += 1;
        }
        if let Some((memory, spacing)) = extrapolate
            && state.count % spacing as u64 == 0
        {
            // the plans the iteration played: its sums over each infoset's histories
            let mut plans = self.sums_now.clone();
            for infoset in 0..g.infosets() {
                let histories = g.histories(infoset).len() as f64;
                for x in &mut plans[g.actions(infoset)] {
                    *x /= histories;
                }
            }
            state.snapshots.push(plans, memory as usize);
        }
        let mut drift = None;
        if trend {
            // the plans the iteration played, their midpoint with the last iteration's, and
            // the drift from the mark nearest half the count ago
            let mut plans = self.sums_now.clone();
            for infoset in 0..g.infosets() {
                let histories = g.histories(infoset).len() as f64;
                for x in &mut plans[g.actions(infoset)] {
                    *x /= histories;
                }
            }
            let mid: Vec<f64> = if state.trend_last.is_empty() { plans.clone() } else { plans.iter().zip(&state.trend_last).map(|(a, b)| 0.5 * (a + b)).collect() };
            state.trend_last = plans;
            let count = state.count;
            if count >= state.next_check && state.gap > state.floor * (1.0 + margin)
                && let Some((_, then)) = state.trend_marks.iter().rev().find(|(c, _)| 2 * c <= count)
            {
                drift = crate::extrapolation::trend_point(then, &mid);
            }
            if count.is_power_of_two() {
                state.trend_marks.push((count, mid));
                if state.trend_marks.len() > 2 {
                    state.trend_marks.remove(0);
                }
            }
        }
        if state.count >= state.next_check && state.gap > state.floor * (1.0 + margin) && allowed {
            state.next_check = (state.count + 1).max((state.count as f64 * growth) as u64);
            let mut current = vec![];
            self.current_strategy(&mut current);
            // the best candidate: (its NashConv, what to restart from, the strategy that is,
            // 0 for the average, 1 for the extrapolation or 2 for the trend, and whether it
            // is low enough to restart from), one that is before one that isn't. The trend
            // is a step along the way rather than a guess at the end: like E12's prototype,
            // it restarts when it does no worse than the last restart (and the iterate)
            let mut found: Option<(f64, Vec<f64>, Vec<f64>, usize, bool)> = None;
            let mut gaps = [f64::NAN; 3];
            let mut spread = f64::NAN;
            let extrapolated = if extrapolate.is_some() { state.snapshots.extrapolated_with_spread() } else { None };
            // a fresh run's candidate is its own (weighted) average
            let average = if self.algo.rule.restart_fresh { self.strategy_sums.clone() } else { state.sums.clone() };
            let candidates = [Some(average), extrapolated.map(|(point, s)| {
                spread = s;
                point
            }), drift];
            for (index, target) in candidates.into_iter().enumerate() {
                let Some(mut target) = target else { continue };
                if sparse {
                    for (x, &now) in target.iter_mut().zip(&current) {
                        if now <= 0.0 {
                            *x = 0.0;
                        }
                    }
                }
                self.strategy_from(&target, &current, &mut sigma);
                let gap = state.nash_conv(&sigma);
                gaps[index] = gap;
                checks += 1;
                let passes = gap <= if index == 2 { 1.0 } else { share } * state.gap * (1.0 - margin);
                if found.as_ref().is_none_or(|f| (passes && !f.4) || (passes == f.4 && gap < f.0 * (1.0 - margin))) {
                    found = Some((gap, target, sigma.clone(), index, passes));
                }
            }
            let (anchor, count) = (state.gap, state.count);
            let compared = if self.events.is_some() { found.as_ref().map(|f| f.2.clone()) } else { None };
            let mut kind = EventKind::Check;
            let mut iterate = f64::NAN;
            if let Some((gap, target, strategy, index, true)) = found {
                let now = state.nash_conv(&current);
                iterate = now;
                checks += 1;
                self.switch_mark = self.steps;
                self.hold_mark = self.steps;
                self.holding = false;
                if now < gap * (1.0 + margin) {
                    // the iterate is better than either: only the average starts again
                    kind = EventKind::Reanchor;
                    state.gap = now;
                    state.answer = current.clone();
                    state.saved = None;
                    self.resets += 1;
                } else {
                    kind = [EventKind::Average, EventKind::Extrapolated, EventKind::Trend][index];
                    if self.sums_log.is_some() {
                        let row = self.sums_row(kind);
                        self.sums_log.as_mut().unwrap().push(row);
                    }
                    if !observe {
                        if rollback.is_some() {
                            state.saved = Some((self.regrets.clone(), self.instant.clone()));
                            state.stretch = state.count;
                        }
                        let mass = if now >= mass_ratio * gap { mass } else { 1.0 };
                        self.restart_from(&target, if rescale { (gap / now).min(1.0) } else { 1.0 } * mass);
                    }
                    state.gap = gap;
                    state.answer = strategy;
                }
                if self.algo.rule.restart_fresh {
                    // the average starts again, and so does its clock
                    self.strategy_sums.fill(0.0);
                    self.clock_origin = self.steps;
                }
                state.sums.fill(0.0);
                state.count = 0;
                state.next_check = 1;
                if !observe {
                    // the snapshots are of a run that has been left
                    state.snapshots.clear();
                }
                state.trend_last.clear();
                state.trend_marks.clear();
                self.restarts += 1;
            }
            if self.events.is_some() {
                if iterate.is_nan() {
                    // for the log only: not a check
                    iterate = state.nash_conv(&current);
                }
                let now = g.plans(&current);
                let (mut distance, mut added, mut dropped) = (f64::NAN, f64::NAN, f64::NAN);
                if let Some(strategy) = &compared {
                    let then = g.plans(strategy);
                    (distance, added, dropped) = (0.0, 0.0, 0.0);
                    for (&x, &y) in then.iter().zip(&now) {
                        distance = f64::max(distance, (x - y).abs());
                        if y == 0.0 {
                            added += x;
                        }
                        if x == 0.0 {
                            dropped += y;
                        }
                    }
                }
                let played: Vec<bool> = now.iter().map(|&x| x > 0.0).collect();
                let flips = if state.played.is_empty() { 0 } else { played.iter().zip(&state.played).filter(|(a, b)| a != b).count() as u64 };
                state.played = played;
                let event = RestartEvent {
                    step: self.steps,
                    work: self.steps + self.checks,
                    kind,
                    count,
                    anchor,
                    average: gaps[0],
                    extrapolated: gaps[1],
                    iterate,
                    distance,
                    added,
                    dropped,
                    spread,
                    flips,
                    trend: gaps[2],
                };
                self.events.as_mut().unwrap().push(event);
            }
        }
        state.sigma = sigma;
        self.renewal = Some(state);
        self.checks += checks;
        // a check is a best response for each player: two passes
        self.touches += checks * 2 * g.nodes.len() as u64;
    }

    /// `renew` with free checks (`Rule::free_check`). It differs from `renew_exact` in what it
    /// compares: the average is that of the plays the other player met (P1's after its update,
    /// where `renew_exact` takes those before), and as it stands, since what `sparse` leaves of
    /// it can't be read: `sparse` only cuts what the run goes on from. The iterate is the pair
    /// the last passes played, not the one to come. An extrapolation that can't be read is no
    /// candidate. So the answer's NashConv is always known
    fn renew_free(&mut self) {
        let g = self.game;
        let rule = &self.algo.rule;
        let (share, extrapolate, sparse) = (rule.average_restart.expect("restarts are on"), rule.extrapolate, rule.sparse);
        let (growth, every) = (rule.check_growth, rule.free_check == Some(true));
        let mut state = self.renewal.take().expect("restarts are on");
        if state.regrets.is_empty() {
            state.free.start(g);
            state.regrets = vec![0.0; self.instant.len()];
        }
        // `sigma` still holds what P2's pass met: P1's play after its update, and P2's own
        state.free.meet(g, &self.sigma);
        for (sum, &now) in state.sums.iter_mut().zip(&state.free.met) {
            *sum += now;
        }
        for (sum, &added) in state.regrets.iter_mut().zip(&self.instant) {
            *sum += added;
        }
        state.count += 1;
        if let Some((memory, spacing)) = extrapolate
            && state.count % spacing as u64 == 0
        {
            state.snapshots.push(state.free.met.clone(), memory as usize);
            state.free.snapshots.push_back(self.instant.clone());
            while state.free.snapshots.len() > state.snapshots.steps() {
                state.free.snapshots.pop_front();
            }
        }
        if state.gap.is_nan() {
            state.gap = state.free.nash_conv(g, &self.instant, &self.sigma);
        }
        if (every || state.count >= state.next_check) && state.gap > state.floor {
            state.next_check = (state.count + 1).max((state.count as f64 * growth) as u64);
            // cuts the actions the run has dropped, and says whether there were any. Only a
            // candidate that is good enough is worth it: the coming strategy costs more than
            // the readings
            let cut = |target: &mut [f64]| {
                let mut any = false;
                if sparse {
                    let mut current = vec![];
                    self.current_strategy(&mut current);
                    for (x, &now) in target.iter_mut().zip(&current) {
                        if now <= 0.0 && *x > 0.0 {
                            *x = 0.0;
                            any = true;
                        }
                    }
                }
                any
            };
            let need = share * state.gap;
            // the best candidate that is good enough: its NashConv, what to restart from, the
            // strategy that is, and 0 for the average or 1 for the extrapolation
            let mut found: Option<(f64, Vec<f64>, Vec<f64>, usize)> = None;
            let average = state.free.nash_conv(g, &state.regrets, &state.sums) / state.count as f64;
            if average <= need {
                let mut target = state.sums.clone();
                cut(&mut target);
                found = Some((average, target, self.shares(&state.sums), 0));
            }
            let (mut extrapolated, mut spread) = (f64::NAN, f64::NAN);
            if extrapolate.is_some()
                && let Some((mut target, weights, inside)) = state.snapshots.extrapolated_with_weights()
            {
                spread = weights.iter().map(|c| c.abs()).sum();
                if inside {
                    let mut regrets = vec![0.0; target.len()];
                    for (snapshot, &c) in state.free.snapshots.iter().zip(&weights) {
                        for (sum, &r) in regrets.iter_mut().zip(snapshot) {
                            *sum += c * r;
                        }
                    }
                    extrapolated = state.free.nash_conv(g, &regrets, &target);
                    if extrapolated <= need && found.as_ref().is_none_or(|f| extrapolated < f.0) {
                        if cut(&mut target) {
                            extrapolated = f64::NAN;
                        } else {
                            let answer = self.shares(&target);
                            found = Some((extrapolated, target, answer, 1));
                        }
                    }
                }
            }
            let iterate = state.free.nash_conv(g, &self.instant, &self.sigma);
            let (anchor, count) = (state.gap, state.count);
            let mut kind = EventKind::Check;
            if let Some((gap, target, strategy, index)) = found {
                self.switch_mark = self.steps;
                self.hold_mark = self.steps;
                self.holding = false;
                if iterate < gap {
                    // the iterate is better than either: only the average starts again
                    kind = EventKind::Reanchor;
                    state.gap = iterate;
                    state.answer = self.sigma.clone();
                    self.resets += 1;
                } else {
                    kind = [EventKind::Average, EventKind::Extrapolated][index];
                    if self.sums_log.is_some() {
                        let row = self.sums_row(kind);
                        self.sums_log.as_mut().unwrap().push(row);
                    }
                    self.restart_from(&target, 1.0);
                    state.gap = gap;
                    state.answer = strategy;
                }
                state.sums.fill(0.0);
                state.regrets.fill(0.0);
                state.count = 0;
                state.next_check = 1;
                state.snapshots.clear();
                state.free.snapshots.clear();
                self.restarts += 1;
            }
            if let Some(events) = self.events.as_mut() {
                events.push(RestartEvent {
                    step: self.steps,
                    work: self.steps + self.checks,
                    kind,
                    count,
                    anchor,
                    average,
                    extrapolated,
                    iterate,
                    distance: f64::NAN,
                    added: f64::NAN,
                    dropped: f64::NAN,
                    spread,
                    flips: 0,
                    trend: f64::NAN,
                });
            }
        }
        self.renewal = Some(state);
    }

    /// The strategy with `target`'s shares, and the last passes' where it has none
    fn shares(&self, target: &[f64]) -> Vec<f64> {
        let mut out = self.sigma.clone();
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            let total: f64 = target[range.clone()].iter().sum();
            if total > 0.0 {
                for a in range {
                    out[a] = target[a] / total;
                }
            }
        }
        out
    }

    /// `renew` with a trigger that needs no evaluation: restarts from the average since the
    /// last restart when the regret bound has fallen to the share of its value at the last
    /// restart (checked on the same schedule as exact checks), or when the doubling schedule
    /// says
    fn renew_cheap(&mut self) {
        let g = self.game;
        let rule = &self.algo.rule;
        let (share, growth, sparse, trigger) = (rule.average_restart.expect("restarts are on"), rule.check_growth, rule.sparse, rule.trigger);
        let mass = rule.restart_mass.map_or(1.0, |(k, _)| k);
        let mut state = self.renewal.take().expect("restarts are on");
        for (sum, &now) in state.sums.iter_mut().zip(&self.sums_now) {
            *sum += now;
        }
        state.count += 1;
        let mut due = false;
        let mut bound = f64::NAN;
        match trigger {
            Trigger::Bound => {
                if state.regrets.is_empty() {
                    state.regrets = vec![0.0; self.instant.len()];
                }
                // each player's regrets from its own pass of the iteration
                for (sum, &added) in state.regrets.iter_mut().zip(&self.instant) {
                    *sum += added;
                }
                if state.count >= state.next_check {
                    state.next_check = (state.count + 1).max((state.count as f64 * growth) as u64);
                    let total: f64 = (0..g.infosets()).map(|infoset| state.regrets[g.actions(infoset)].iter().fold(0.0f64, |m, &r| m.max(r))).sum();
                    bound = total / state.count as f64;
                    if state.gap.is_nan() {
                        state.gap = bound;
                    } else {
                        // a stretch of one iteration would restart from where the run is
                        due = state.count >= 2 && state.gap > state.floor && bound <= share * state.gap;
                    }
                }
            }
            Trigger::Step => {
                // the step the regrets took this iteration, and its mean with the last one's
                let step = if state.step_prev.is_empty() { f64::NAN } else { self.regrets.iter().zip(&state.step_prev).map(|(a, b)| (a - b).abs()).sum() };
                let mean = 0.5 * (step + state.step_last);
                state.step_last = step;
                if state.count >= state.next_check {
                    state.next_check = (state.count + 1).max((state.count as f64 * growth) as u64);
                    // NaN until two iterations since the start or the last restart
                    if !mean.is_nan() {
                        bound = mean;
                        if state.gap.is_nan() {
                            state.gap = mean;
                        } else {
                            due = state.gap > state.floor && mean <= share * state.gap;
                        }
                    }
                }
            }
            Trigger::Double(first) => due = state.count >= first.saturating_mul(1u64 << self.restarts.min(40)),
            Trigger::Exact => unreachable!("exact checks are renew_exact's"),
        }
        if due {
            let anchor = if matches!(trigger, Trigger::Bound | Trigger::Step) { state.gap } else { f64::NAN };
            self.log_event(EventKind::Average, state.count, anchor, bound, f64::NAN);
            let mut current = vec![];
            self.current_strategy(&mut current);
            // with /restart-cur, Cai et al.'s restart: the iterate stays, the sums are reset
            let mut target = if self.algo.rule.restart_current { current.clone() } else { state.sums.clone() };
            if sparse {
                for (x, &now) in target.iter_mut().zip(&current) {
                    if now <= 0.0 {
                        *x = 0.0;
                    }
                }
            }
            let mut sigma = std::mem::take(&mut state.sigma);
            self.strategy_from(&target, &current, &mut sigma);
            self.restart_from(&target, mass);
            state.answer = sigma.clone();
            state.sigma = sigma;
            if trigger == Trigger::Bound {
                state.gap = bound;
                state.regrets.fill(0.0);
            }
            if trigger == Trigger::Step {
                state.gap = bound;
                state.step_last = f64::NAN;
            }
            state.sums.fill(0.0);
            state.count = 0;
            state.next_check = 1;
            self.restarts += 1;
        }
        if trigger == Trigger::Step {
            // the regrets as the next iteration starts from them
            state.step_prev.clone_from(&self.regrets);
        }
        self.renewal = Some(state);
    }

    /// After a sampled iteration, with restarts: the same as `renew_exact` without
    /// extrapolation, from the average since the last restart (built in the walks, in
    /// `sums_now`), or `renew_cheap`'s doubling. A restart first brings every infoset's
    /// discounts up to date, and works on unfloored regrets too (`restart_sampled`).
    fn renew_sampled(&mut self) {
        let g = self.game;
        let rule = &self.algo.rule;
        if rule.warmup.is_some_and(|n| self.steps < n) {
            return;
        }
        if rule.restart_cap.is_some_and(|cap| self.restarts - self.resets >= cap as u64) {
            return;
        }
        let (share, growth, trigger) = (rule.average_restart.expect("restarts are on"), rule.check_growth, rule.trigger);
        let margin = rule.margin.unwrap_or(0.0);
        let next = self.traversal().1;
        let mut state = self.renewal.take().expect("restarts are on");
        let mut sigma = std::mem::take(&mut state.sigma);
        let mut checks = 0;
        let mut current = vec![];
        if trigger == Trigger::Exact && state.gap.is_nan() {
            self.current_strategy(&mut current);
            state.gap = state.nash_conv(&current);
            checks += 1;
        }
        state.count += 1;
        let due = match trigger {
            Trigger::Double(first) => state.count >= first.saturating_mul(1u64 << self.restarts.min(40)),
            _ => state.count >= state.next_check && state.gap > state.floor * (1.0 + margin),
        };
        if due {
            state.next_check = (state.count + 1).max((state.count as f64 * growth) as u64);
            self.current_strategy(&mut current);
            let target = self.sums_now.clone();
            self.strategy_from(&target, &current, &mut sigma);
            let mut restart = trigger != Trigger::Exact;
            let (anchor, count) = (state.gap, state.count);
            let (mut seen, mut iterate) = (f64::NAN, f64::NAN);
            let mut kind = EventKind::Average;
            if trigger == Trigger::Exact {
                let gap = state.nash_conv(&sigma);
                checks += 1;
                (seen, kind) = (gap, EventKind::Check);
                if gap <= share * state.gap * (1.0 - margin) {
                    let now = state.nash_conv(&current);
                    checks += 1;
                    iterate = now;
                    let reanchor = now < gap * (1.0 + margin);
                    kind = if reanchor { EventKind::Reanchor } else { EventKind::Average };
                    if reanchor {
                        // the iterate is better: only the average starts again
                        state.gap = now;
                        state.answer = current.clone();
                        self.resets += 1;
                        self.restarts += 1;
                        self.sums_now.fill(0.0);
                        state.count = 0;
                        state.next_check = 1;
                    } else {
                        state.gap = gap;
                        restart = true;
                    }
                }
            }
            self.log_event(kind, count, if trigger == Trigger::Exact { anchor } else { f64::NAN }, seen, iterate);
            if restart {
                self.restart_sampled(&target, next);
                state.answer = sigma.clone();
                self.sums_now.fill(0.0);
                state.count = 0;
                state.next_check = 1;
                self.restarts += 1;
            }
        }
        state.sigma = sigma;
        self.renewal = Some(state);
        self.checks += checks;
        self.touches += checks * 2 * g.nodes.len() as u64;
    }

    /// Logs a check of the cheap triggers or under sampling, when events are on, without the
    /// comparisons `renew_exact` logs
    fn log_event(&mut self, kind: EventKind, count: u64, anchor: f64, average: f64, iterate: f64) {
        let (step, work) = (self.steps, self.steps + self.checks);
        if let Some(events) = self.events.as_mut() {
            events.push(RestartEvent {
                step,
                work,
                kind,
                count,
                anchor,
                average,
                extrapolated: f64::NAN,
                iterate,
                distance: f64::NAN,
                added: f64::NAN,
                dropped: f64::NAN,
                spread: f64::NAN,
                flips: 0,
                trend: f64::NAN,
            });
        }
    }

    /// Under sampling: restarts from `target` before iteration `next`. Each infoset's regrets
    /// are first discounted up to date; where `target` has any weight and the regrets any
    /// positive part, the actions it plays get its shares of that positive part and the
    /// others keep their regret if negative (0 if not), and the guess is dropped.
    fn restart_sampled(&mut self, target: &[f64], next: u64) {
        for infoset in 0..self.game.infosets() {
            self.catch_up(infoset, next);
            let range = self.game.actions(infoset);
            let total: f64 = target[range.clone()].iter().sum();
            let mass: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
            if total > 0.0 && mass > 0.0 {
                for a in range.clone() {
                    self.regrets[a] = if target[a] > 0.0 { target[a] / total * mass } else { self.regrets[a].min(0.0) };
                }
                if !self.instant.is_empty() {
                    self.instant[range.clone()].fill(0.0);
                }
                if !self.pending.is_empty() {
                    self.pending[range].fill(0.0);
                }
            }
        }
    }

    /// The strategy that restarting from `target` would play, into `out`: `target`'s shares
    /// at each infoset where it has any (and there are regrets to set), elsewhere `current`
    fn strategy_from(&self, target: &[f64], current: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend_from_slice(current);
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            let total: f64 = target[range.clone()].iter().sum();
            let mass: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
            if total > 0.0 && mass > 0.0 {
                for a in range {
                    out[a] = target[a] / total;
                }
            }
        }
    }

    /// With `undo_peak`, `undo_add` or `undo_win`, at a restart: what the infoset's regret sum
    /// is multiplied by, where the plain undo would multiply it by `full` (1 over the product).
    /// With the first two never less than 1 nor more than `full`, and 1 for a sum of 0; with a
    /// window, 1 outside it. What `undo_add` counts starts again; `restart_from` sets the peak
    /// once it has set the sum.
    fn limited_undo(&mut self, infoset: usize, full: f64) -> f64 {
        let taken = if self.undo_taken.is_empty() { 0.0 } else { std::mem::replace(&mut self.undo_taken[infoset], 0.0) };
        if self.algo.rule.undo_win.is_some_and(|(from, to)| self.steps < from || self.steps >= to) {
            return 1.0;
        }
        // the sum as `restart_from` takes it (a floored rule's regrets are never negative)
        let sum: f64 = self.regrets[self.game.actions(infoset)].iter().sum();
        let lift = if !self.undo_peaks.is_empty() {
            self.undo_peaks[infoset] / sum
        } else if !self.undo_taken.is_empty() {
            (sum + taken) / sum
        } else {
            return full;
        };
        if sum > 0.0 && sum.is_finite() { lift.min(full).max(1.0) } else { 1.0 }
    }

    /// Restarts from `target` (per action, at least 0): at each infoset where it has any,
    /// the regrets become its shares times their sum as it stood (times `scale`), and the
    /// guess is dropped
    fn restart_from(&mut self, target: &[f64], scale: f64) {
        self.gain_skip.fill(true);
        let limited = self.algo.rule.undo_peak || self.algo.rule.undo_add || self.algo.rule.undo_win.is_some();
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            // with a pace undone at restarts, the sum as it would stand without the pace
            let mut undo = if self.algo.rule.pace_undo { 1.0 / std::mem::replace(&mut self.pace_factor[infoset], 1.0) } else { 1.0 };
            if limited {
                undo = self.limited_undo(infoset, undo);
            }
            if self.algo.rule.pace_undo {
                // what the symmetric control and the growth track since the restart
                if !self.pace_pending.is_empty() {
                    self.pace_pending[infoset] = 1.0;
                }
                if !self.pace_grown.is_empty() {
                    self.pace_grown[infoset] = 1.0;
                    self.pace_flips[infoset] = 0;
                }
            }
            if !self.grow_test.is_empty() {
                // a test in progress ends with the restart (with undo, so does its growth)
                let test = &mut self.grow_test[infoset];
                test.ended += test.pending as u32;
                test.pending = false;
            }
            let total: f64 = target[range.clone()].iter().sum();
            let mass: f64 = match self.algo.rule.unit_mass {
                // K itself, with abs
                Some(k) if self.algo.rule.unit_abs => k,
                // K times what the infoset's last pass added (Cai et al.'s unit size, scaled)
                Some(k) => k * self.instant[range.clone()].iter().map(|r| r.abs()).sum::<f64>(),
                // a fresh run: a trace, enough to play the candidate next
                None if self.algo.rule.restart_fresh => FRESH_TRACE * self.regrets[range.clone()].iter().sum::<f64>(),
                None => self.regrets[range.clone()].iter().sum::<f64>() * scale * undo,
            };
            if total > 0.0 && mass > 0.0 {
                for a in range.clone() {
                    self.regrets[a] = target[a] / total * mass;
                }
                self.instant[range].fill(0.0);
            } else if self.algo.rule.restart_fresh && mass > 0.0 {
                // no candidate here (the player's own reach was 0 since the last restart), so the
                // candidate as checked plays the current strategy: the same trace, spread as that
                let mut current = vec![0.0; range.len()];
                self.strategy_of(infoset, &mut current);
                for (r, &x) in self.regrets[range].iter_mut().zip(&current) {
                    *r = x * mass;
                }
            } else if undo != 1.0 {
                for r in self.regrets[range].iter_mut() {
                    *r *= undo;
                }
            }
            if !self.undo_peaks.is_empty() {
                self.undo_peaks[infoset] = self.regrets[self.game.actions(infoset)].iter().sum();
            }
        }
        if self.algo.rule.restart_fresh {
            // a fresh run has no last pass to guess from
            self.instant.fill(0.0);
        }
    }

    /// Fills `sigma` with every infoset's strategy at iteration `t`, and brings the
    /// `active` players' regrets up to date for the pass
    fn set_strategies(&mut self, t: u64, active: [bool; 2]) {
        let game = self.game;
        // A prediction is added to the regrets after they're discounted, so they are
        // discounted first. Without one, discounting doesn't change the strategy, and the
        // strategies are taken from the regrets as they stand: in that order the
        // arithmetic is `full_width::FullWidth`'s to the last bit.
        let first = self.algo.rule.predict;
        if first {
            for infoset in 0..game.infosets() {
                self.catch_up(infoset, t);
            }
        }
        // Under a pull a player's strategy only changes with the player's own pass, since
        // discounts leave R's shares alone: the one about to pass keeps the one it has
        let kept = self.algo.rule.pull.is_some() && active != [true, true] && (t > 1 || active[1]);
        let mut sigma = std::mem::take(&mut self.sigma);
        for infoset in 0..game.infosets() {
            if kept && active[game.info_player[infoset] as usize] {
                continue;
            }
            self.strategy_of(infoset, &mut sigma[game.actions(infoset)]);
        }
        self.sigma = sigma;
        if self.algo.rule.ir && self.frozen.is_none() {
            // the shift each active infoset's update takes: <m, x> - gamma
            let mut point = vec![];
            for (infoset, &owner) in game.info_player.iter().enumerate() {
                if !active[owner as usize] {
                    continue;
                }
                let range = game.actions(infoset);
                let norm2: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0).powi(2)).sum();
                if !(norm2 > 0.0) {
                    self.ir_shift[infoset] = 0.0;
                    continue;
                }
                let scale = self.guess_scale(infoset);
                point.clear();
                point.extend(self.regrets[range.clone()].iter().zip(&self.instant[range.clone()]).map(|(&r, &m)| r + scale * m));
                let gamma = ir_gamma(&point, norm2);
                let played: f64 = range.clone().map(|a| scale * self.instant[a] * self.sigma[a]).sum();
                self.ir_shift[infoset] = played - gamma;
            }
        }
        if !first {
            for (infoset, &owner) in game.info_player.iter().enumerate() {
                if active[owner as usize] {
                    self.catch_up(infoset, t);
                }
            }
        }
    }

    /// Updates the `active` players' regrets and strategy sums with the strategy in `sigma`
    fn full_pass(&mut self, active: [bool; 2], t: u64, w: f64) {
        let g = self.game;
        // Forward: reach, parents before children
        for player in 0..2 {
            if !active[player] {
                continue;
            }
            let (reach_cf, reach_own) = (&mut self.reach_cf[player], &mut self.reach_own[player]);
            reach_cf[0] = 1.0;
            reach_own[0] = 1.0;
            for (i, n) in g.nodes.iter().enumerate() {
                let (cf, own) = (reach_cf[i], reach_own[i]);
                match n.kind {
                    Kind::Terminal => {}
                    Kind::Chance => {
                        for e in g.edges(i) {
                            let c = g.children[e] as usize;
                            reach_cf[c] = cf * g.chance[e];
                            reach_own[c] = own;
                        }
                    }
                    Kind::Decision(q) => {
                        let start = g.info_offset[n.infoset as usize] as usize;
                        for (k, e) in g.edges(i).enumerate() {
                            let s = self.sigma[start + k];
                            let c = g.children[e] as usize;
                            if q as usize == player {
                                reach_cf[c] = cf;
                                reach_own[c] = own * s;
                            } else {
                                reach_cf[c] = cf * s;
                                reach_own[c] = own;
                            }
                        }
                    }
                }
            }
        }
        // Where the pass's regrets go: straight into the accumulated ones, or set apart
        let apart = !self.instant.is_empty();
        if apart {
            let set_apart = !self.sums_now.is_empty();
            let adapt = !self.adapt_before.is_empty();
            let gain = !self.gain_before.is_empty();
            for (infoset, &owner) in g.info_player.iter().enumerate() {
                if active[owner as usize] {
                    if adapt {
                        // the guess this pass's strategy played
                        let range = g.actions(infoset);
                        self.adapt_before[range.clone()].copy_from_slice(&self.instant[range]);
                    }
                    if gain {
                        // the regrets the last pass added
                        let range = g.actions(infoset);
                        self.gain_before[range.clone()].copy_from_slice(&self.instant[range]);
                    }
                    if !self.apc_prev.is_empty() {
                        let range = g.actions(infoset);
                        self.apc_prev[range.clone()].copy_from_slice(&self.instant[range]);
                    }
                    if !self.mi_prev.is_empty() {
                        let range = g.actions(infoset);
                        self.mi_prev[range.clone()].copy_from_slice(&self.instant[range]);
                    }
                    self.instant[g.actions(infoset)].fill(0.0);
                    if set_apart {
                        self.sums_now[g.actions(infoset)].fill(0.0);
                    }
                    if !self.floor_reach.is_empty() {
                        self.floor_reach[infoset] = 0.0;
                    }
                }
            }
            self.reach_sum.fill(0.0);
        }
        // Backward: values to P1, children before parents; regrets at the active players'
        // decisions
        for i in (0..g.nodes.len()).rev() {
            let n = &g.nodes[i];
            self.values[i] = match n.kind {
                Kind::Terminal => n.value,
                Kind::Chance => g.edges(i).map(|e| g.chance[e] * self.values[g.children[e] as usize]).sum(),
                Kind::Decision(q) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    let mut v = 0.0;
                    for (k, e) in g.edges(i).enumerate() {
                        v += self.sigma[start + k] * self.values[g.children[e] as usize];
                    }
                    if active[q as usize] {
                        let sign = if q == 0 { 1.0 } else { -1.0 };
                        let (cf, own) = (self.reach_cf[q as usize][i], self.reach_own[q as usize][i]);
                        if !self.reach_sum.is_empty() {
                            self.reach_sum[n.infoset as usize] += cf;
                        }
                        if !self.floor_reach.is_empty() {
                            self.floor_reach[n.infoset as usize] += cf;
                        }
                        for (k, e) in g.edges(i).enumerate() {
                            let regret = cf * (sign * (self.values[g.children[e] as usize] - v));
                            if apart {
                                self.instant[start + k] += regret;
                            } else {
                                self.regrets[start + k] += regret;
                            }
                            // Summed over the infoset's histories; with perfect recall every
                            // history has the same own reach, so this only scales the sum.
                            if self.sums_now.is_empty() {
                                self.strategy_sums[start + k] += w * own * self.sigma[start + k];
                            } else {
                                self.sums_now[start + k] += own * self.sigma[start + k];
                            }
                        }
                    }
                    v
                }
            };
        }
        let (floor, mmd) = (self.algo.rule.floor, self.algo.rule.mmd.is_some());
        let (chop_k, restart_k) = (self.algo.rule.chop, self.algo.rule.restart);
        let (chop_abs, restart_abs, ir, mi) = (self.algo.rule.chop_abs, self.algo.rule.restart_abs, self.algo.rule.ir, self.algo.rule.mi);
        // Smooth PRM+ as published (and with the reach-scaled floor) and MI-SPRM+ project the
        // sum itself, unfloored
        let chop_reach = self.algo.rule.chop_reach;
        let projected = chop_abs || chop_reach || mi.is_some();
        let greedy = self.algo.rule.greedy.is_some();
        let weight = if greedy { self.greedy_weight(active) } else { 1.0 };
        // The pull's share this pass, and what its running averages owe in discounts
        let pull = self.algo.rule.pull.map(|c| (c / (t as f64 + 2.0 * c), if t > 1 { self.algo.rule.discount(t - 1, t).0 } else { 1.0 }));
        for (infoset, &owner) in g.info_player.iter().enumerate() {
            if !active[owner as usize] {
                continue;
            }
            let range = g.actions(infoset);
            if mmd {
                self.mmd_step(infoset, t, self.reach_sum[infoset]);
                continue;
            }
            if let Some((p, owed)) = pull {
                for a in range {
                    let (r, u) = (self.regrets[a], owed * self.pulled[a]);
                    self.regrets[a] = (r + self.instant[a] - p * (r - u)).max(0.0);
                    self.pulled[a] = u + p * (self.regrets[a] - u);
                }
                continue;
            }
            if let Some((memory, _)) = self.algo.rule.adapt {
                self.adapt_update(infoset, memory);
            }
            if let Some((memory, _)) = self.algo.rule.flip {
                self.flip_update(infoset, memory);
            }
            if !self.apc_base.is_empty() {
                self.apc_base[range.clone()].copy_from_slice(&self.regrets[range.clone()]);
            }
            // MI-SPRM+: z(t), the point this pass played, from w(t) (the regrets now) and
            // F(t-1); the test's terms; and the floor this update is projected onto
            let mut mi_terms = None;
            if let Some((_, local)) = mi {
                let level = self.chop_level(infoset).expect("MI has a floor");
                let scale = self.guess_scale(infoset);
                let mut z: Vec<f64> = range.clone().map(|a| self.regrets[a] + scale * self.mi_prev[a]).collect();
                chop(&mut z, level);
                let (mut df, mut moved) = (0.0, 0.0);
                for (k, a) in range.clone().enumerate() {
                    df += (self.instant[a] - self.mi_prev[a]).powi(2);
                    moved += (self.regrets[a] - self.mi_point[a]).powi(2) + (self.regrets[a] - z[k]).powi(2);
                }
                self.mi_point[range.clone()].copy_from_slice(&z);
                mi_terms = Some((df, 0.25 * moved, level, local));
            }
            if apart {
                for (r, &added) in self.regrets[range.clone()].iter_mut().zip(&self.instant[range.clone()]) {
                    *r += weight * added;
                }
            }
            if ir {
                let shift = self.ir_shift[infoset];
                for r in self.regrets[range.clone()].iter_mut() {
                    *r += shift;
                }
            }
            if !self.sums_now.is_empty() {
                // greedy weights take the place of the rule's
                let weight = if greedy { weight } else { w };
                for (s, &now) in self.strategy_sums[range.clone()].iter_mut().zip(&self.sums_now[range.clone()]) {
                    *s += weight * now;
                }
            }
            if floor && !projected {
                for r in self.regrets[range.clone()].iter_mut() {
                    *r = r.max(0.0);
                }
            }
            if let Some((df, moved, level, local)) = mi_terms {
                chop(&mut self.regrets[range.clone()], level);
                if local {
                    if df > moved {
                        self.mi_local[infoset] += 1.0;
                        let eta = mi.map_or(1.0, |m| m.0);
                        self.note_growth(t, self.mi_local[infoset] / eta);
                    }
                } else {
                    self.mi_sums.0 += df;
                    self.mi_sums.1 += moved;
                }
                if !self.mi_unit.is_empty() {
                    // the next point played, and the next update, are projected at this
                    // pass's size (with reach, the range times this pass's counterfactual reach)
                    self.mi_unit[infoset] = if self.algo.rule.mi_reach {
                        self.payoff_span * self.floor_reach[infoset]
                    } else {
                        self.instant[range.clone()].iter().map(|r| r.abs()).sum()
                    };
                }
            }
            // with a pace, alpha's |dR|^2 is taken before the pace rescales the sums (as
            // APDCFR+'s is after the discount): the pace's own shrinks are not movement
            let apc_early = !self.apc_base.is_empty() && self.algo.rule.pace.is_some();
            if apc_early {
                self.apc_sums(infoset);
            }
            if let Some((memory, c, mass)) = self.algo.rule.gain {
                self.gain_update(infoset, memory, c, mass);
            }
            if !self.undo_peaks.is_empty() {
                let sum: f64 = self.regrets[range.clone()].iter().sum();
                self.undo_peaks[infoset] = self.undo_peaks[infoset].max(sum);
            }
            if let Some((low, high, rate)) = self.algo.rule.pace
                && self.algo.rule.pace_from.is_none_or(|n| t >= n)
            {
                self.pace_update(infoset, low, high, rate);
            }
            if self.algo.rule.sum_at.is_some_and(|n| t >= n) {
                self.hold_sum(infoset);
            }
            if !self.scale_max.is_empty() {
                let size: f64 = self.instant[range.clone()].iter().map(|r| r.abs()).sum();
                let scale = &mut self.scale_max[infoset];
                *scale = scale.max(size);
                let scale = *scale;
                if let Some(k) = chop_k {
                    // with reach, at this pass's counterfactual reach
                    let level = if chop_abs {
                        k
                    } else if chop_reach {
                        k * self.payoff_span * self.floor_reach[infoset]
                    } else {
                        k * scale
                    };
                    chop(&mut self.regrets[range.clone()], level);
                }
                if let Some(k) = restart_k {
                    let level = if restart_abs { k } else { k * scale };
                    if level > 0.0 && self.regrets[range.clone()].iter().all(|&r| r <= level) {
                        self.regrets[range.clone()].fill(level);
                        // the next guess is dropped too
                        self.instant[range.clone()].fill(0.0);
                    }
                }
            }
            if !self.apc_base.is_empty() && !apc_early {
                self.apc_sums(infoset);
            }
        }
    }

    /// With `apc`, after an infoset's update: |r(t) - r(t-1)|^2 and |R(t+1) - R(t)|^2 added
    /// to its sums
    fn apc_sums(&mut self, infoset: usize) {
        let (mut num, mut den) = (0.0, 0.0);
        for a in self.game.actions(infoset) {
            num += (self.instant[a] - self.apc_prev[a]).powi(2);
            den += (self.regrets[a] - self.apc_base[a]).powi(2);
        }
        if let Some(w) = self.literal_weight(self.steps + 1) {
            // the printed R moves by w times the stored regrets' move
            den *= w * w;
        }
        self.apc_num[infoset] += num;
        self.apc_den[infoset] += den;
    }

    /// With `mi`: notes that a floor grew at iteration `t` to `level`, and logs it when the
    /// growths so far are a power of two
    fn note_growth(&mut self, t: u64, level: f64) {
        self.mi_growths += 1;
        self.mi_last_growth = t;
        if self.mi_growths.is_power_of_two() {
            let (count, checks) = (self.mi_growths, self.checks);
            if let Some(events) = self.events.as_mut() {
                events.push(RestartEvent {
                    step: t,
                    work: t + checks,
                    kind: EventKind::Floor,
                    count,
                    anchor: level,
                    average: f64::NAN,
                    extrapolated: f64::NAN,
                    iterate: f64::NAN,
                    distance: f64::NAN,
                    added: f64::NAN,
                    dropped: f64::NAN,
                    spread: f64::NAN,
                    flips: 0,
                    trend: f64::NAN,
                });
            }
        }
    }

    /// With `mi`: (the iteration of the floor's last growth, its growths all told, the
    /// highest level), for the event log's closing row
    pub fn floor_summary(&self) -> Option<(u64, u64, f64)> {
        let (eta, local) = self.algo.rule.mi?;
        let top = if local { self.mi_local.iter().cloned().fold(0.0, f64::max) } else { self.mi_count };
        Some((self.mi_last_growth, self.mi_growths, top / eta))
    }

    /// Greedy weights: the weight for this pass's regrets and strategies, from the regrets
    /// in `instant`, for the `active` players' infosets (both: greedy weights need `/sim`).
    /// It minimises the sum of the squared positive parts of (R + w r) / (W + w), where W
    /// is the weights so far, and is at least the floor times W's mean. A weight above 1
    /// is applied by scaling the regrets, strategy sums and W down by it instead.
    fn greedy_weight(&mut self, active: [bool; 2]) -> f64 {
        let g = self.game;
        let infosets: Vec<usize> = (0..g.infosets()).filter(|&i| active[g.info_player[i] as usize]).collect();
        let total = self.greedy_sum;
        let mut w = 1.0;
        if total > 0.0 {
            let floor = self.algo.rule.greedy.unwrap_or(1.0) * total / self.greedy_count as f64;
            let low = floor.max(total * 1e-12);
            let potential = |w: f64| -> f64 {
                let mut sum = 0.0;
                for &i in &infosets {
                    for a in g.actions(i) {
                        let r = (self.regrets[a] + w * self.instant[a]).max(0.0);
                        sum += r * r;
                    }
                }
                sum / ((total + w) * (total + w))
            };
            // a coarse grid in log w over 12 decades from the floor, then golden section
            // around the best point
            let at = |k: f64| low * 10f64.powf(k / 4.0);
            let mut best = (0.0, potential(low));
            for k in 1..=48 {
                let value = potential(at(k as f64));
                if value < best.1 {
                    best = (k as f64, value);
                }
            }
            let (mut a, mut b) = ((best.0 - 1.0).max(0.0), (best.0 + 1.0).min(48.0));
            let phi = (5f64.sqrt() - 1.0) / 2.0;
            for _ in 0..30 {
                let (c, d) = (b - phi * (b - a), a + phi * (b - a));
                if potential(at(c)) < potential(at(d)) {
                    b = d;
                } else {
                    a = c;
                }
            }
            let refined = at((a + b) / 2.0);
            w = if potential(refined) < best.1 { refined } else { at(best.0) };
        }
        if w > 1.0 {
            let shrink = 1.0 / w;
            for &i in &infosets {
                for a in g.actions(i) {
                    self.regrets[a] *= shrink;
                    self.strategy_sums[a] *= shrink;
                }
            }
            self.greedy_sum *= shrink;
            w = 1.0;
        }
        self.greedy_sum += w;
        self.greedy_count += 1;
        w
    }

    /// MMD's step at an infoset, from the feedback in `instant` summed over histories with
    /// weights summing to `reach`; `n` is the step's count, which annealing divides by
    fn mmd_step(&mut self, infoset: usize, n: u64, reach: f64) {
        let mmd = self.algo.rule.mmd.clone().expect("an MMD step without MMD");
        let range = self.game.actions(infoset);
        let anneal = if mmd.anneal { (n as f64).sqrt() } else { 1.0 };
        let (eta, alpha) = (mmd.eta / anneal, mmd.alpha / anneal);
        // the regrets over the reach are the actions' values given the infoset
        // was reached, less the strategy's: the constant doesn't matter
        let logits = &mut self.regrets[range.clone()];
        for (k, logit) in logits.iter_mut().enumerate() {
            let q = if reach > 0.0 { self.instant[range.start + k] / reach } else { 0.0 };
            // a uniform magnet only adds a constant
            let pull = if self.magnet.is_empty() { 0.0 } else { alpha * eta * self.magnet[range.start + k] };
            *logit = (*logit + pull + eta * q) / (1.0 + alpha * eta);
        }
        log_normalise(logits);
        if !self.magnet.is_empty() {
            let magnet = &mut self.magnet[range];
            for (m, &logit) in magnet.iter_mut().zip(logits.iter()) {
                *m = (1.0 - mmd.magnet_rate) * *m + mmd.magnet_rate * logit;
            }
            log_normalise(magnet);
        }
    }

    /// Room for `count` values on the scratch stack; returns where they start
    fn reserve(&mut self, count: usize) -> usize {
        let base = self.top;
        if self.scratch.len() < base + count {
            self.scratch.resize(base + count, 0.0);
        }
        base
    }

    /// The outcome a visit to a chance node on `player`'s traversal samples, as an index
    /// into its edges
    #[inline(always)]
    fn draw_chance(&mut self, node: usize, player: u8) -> usize {
        let x = self.draw_number(DrawOf::Chance, node, player);
        let g = self.game;
        pick(x, g.chance[g.edges(node)].iter().copied())
    }

    /// The opponent's action that `player`'s traversal samples at `node`, from the strategy
    /// on the scratch stack at `base`
    #[inline(always)]
    fn draw_opponent(&mut self, node: usize, player: u8, base: usize, count: usize) -> usize {
        let x = self.draw_number(DrawOf::Opponent, node, player);
        pick(x, self.scratch[base..base + count].iter().copied())
    }

    /// The action of its own that `player`'s outcome-sampling traversal takes at `node`: with
    /// probability `epsilon` any, else from the strategy on the scratch stack at `base`
    fn draw_own(&mut self, node: usize, player: u8, epsilon: f64, base: usize, count: usize) -> usize {
        let strategy = &self.scratch[base..base + count];
        if self.algo.chance.covers(DrawOf::Own) {
            // one point, on the mixture of the two
            pick(self.points.next(node, player), strategy.iter().map(|s| epsilon / count as f64 + (1.0 - epsilon) * s))
        } else if self.rng.next_f64() < epsilon {
            self.rng.below(count)
        } else {
            sample(&mut self.rng, strategy)
        }
    }

    /// The number in [0, 1) that makes a draw at `node` on `player`'s traversal
    #[inline(always)]
    fn draw_number(&mut self, draw: DrawOf, node: usize, player: u8) -> f64 {
        if self.algo.chance.covers(draw) { self.points.next(node, player) } else { self.rng.next_f64() }
    }

    /// The child a visit to a chance node on `player`'s traversal goes on to
    fn sample_chance(&mut self, node: usize, player: u8) -> usize {
        let k = self.draw_chance(node, player);
        let g = self.game;
        g.children[g.nodes[node].first_edge as usize + k] as usize
    }

    /// An infoset's strategy at iteration `t` onto the scratch stack at `base`
    fn strategy_to_scratch(&mut self, infoset: usize, t: u64, base: usize, count: usize) {
        let mut scratch = std::mem::take(&mut self.scratch);
        self.strategy_at(infoset, t, &mut scratch[base..base + count]);
        self.scratch = scratch;
    }

    /// An external-sampling traversal below `node` for `player`; returns the sampled value
    /// for `player`
    fn external(&mut self, node: u32, player: u8, t: u64, w: f64) -> f64 {
        let g = self.game;
        let mut node = node as usize;
        // chance and the opponent are followed in this loop, not by recursing
        loop {
            self.touches += 1;
            let n = &g.nodes[node];
            match n.kind {
                Kind::Terminal => return if player == 0 { n.value } else { -n.value },
                Kind::Chance => node = self.sample_chance(node, player),
                Kind::Decision(q) => {
                    let infoset = n.infoset as usize;
                    let start = g.info_offset[infoset] as usize;
                    let count = n.num_edges as usize;
                    let first = n.first_edge as usize;
                    let base = self.reserve(2 * count);
                    self.strategy_to_scratch(infoset, t, base, count);
                    if q == player {
                        self.top = base + 2 * count;
                        let depth = self.points.depth;
                        for k in 0..count {
                            self.points.depth = depth;
                            let v = self.external(g.children[first + k], player, t, w);
                            self.scratch[base + count + k] = v;
                        }
                        self.top = base;
                        let mut expected = 0.0;
                        for k in 0..count {
                            expected += self.scratch[base + k] * self.scratch[base + count + k];
                        }
                        self.start_regrets(infoset, t);
                        for k in 0..count {
                            self.sampled_regret(start + k, self.scratch[base + count + k] - expected);
                        }
                        return expected;
                    }
                    // The opponent's current strategy goes into its average; sampling its
                    // actions already weights this by its reach
                    let w = self.weight_here(infoset, w);
                    for k in 0..count {
                        self.strategy_sums[start + k] += w * self.scratch[base + k];
                    }
                    if !self.sums_now.is_empty() {
                        for k in 0..count {
                            self.sums_now[start + k] += self.scratch[base + k];
                        }
                    }
                    let k = self.draw_opponent(node, player, base, count);
                    node = g.children[first + k] as usize;
                }
            }
        }
    }

    /// An outcome-sampling traversal (Lanctot et al. 2009). `reach` is the probability that
    /// `player`'s sampling chose the path so far. Returns the terminal's value for `player`
    /// and `player`'s tail ratio: its strategy's probability of the rest of the path over
    /// its sampling's.
    fn outcome(&mut self, node: u32, player: u8, t: u64, w: f64, epsilon: f64, reach: f64) -> (f64, f64) {
        let g = self.game;
        let mut node = node as usize;
        loop {
            self.touches += 1;
            let n = &g.nodes[node];
            match n.kind {
                Kind::Terminal => return (if player == 0 { n.value } else { -n.value }, 1.0),
                Kind::Chance => node = self.sample_chance(node, player),
                Kind::Decision(q) => {
                    let infoset = n.infoset as usize;
                    let start = g.info_offset[infoset] as usize;
                    let count = n.num_edges as usize;
                    let first = n.first_edge as usize;
                    let base = self.reserve(count);
                    self.strategy_to_scratch(infoset, t, base, count);
                    if q == player {
                        let a = self.draw_own(node, player, epsilon, base, count);
                        let sigma_a = self.scratch[base + a];
                        let sample_a = epsilon / count as f64 + (1.0 - epsilon) * sigma_a;
                        self.top = base + count;
                        let (u, rho) = self.outcome(g.children[first + a], player, t, w, epsilon, reach * sample_a);
                        self.top = base;
                        // the sampled action's counterfactual value; divided by `reach` so
                        // the expected update is external sampling's
                        let value_a = u * rho / sample_a;
                        self.start_regrets(infoset, t);
                        for k in 0..count {
                            // against the infoset's value, sigma_a * value_a (the other actions' samples are 0)
                            let regret = if k == a { value_a * (1.0 - sigma_a) } else { -sigma_a * value_a };
                            self.sampled_regret(start + k, regret / reach);
                        }
                        return (u, rho * sigma_a / sample_a);
                    }
                    let w = self.weight_here(infoset, w);
                    for k in 0..count {
                        self.strategy_sums[start + k] += w * self.scratch[base + k] / reach;
                    }
                    if !self.sums_now.is_empty() {
                        for k in 0..count {
                            self.sums_now[start + k] += self.scratch[base + k] / reach;
                        }
                    }
                    let k = self.draw_opponent(node, player, base, count);
                    node = g.children[first + k] as usize;
                }
            }
        }
    }

    /// The strategy the next iteration would play, per action
    pub fn current_strategy(&self, out: &mut Vec<f64>) {
        out.resize(self.regrets.len(), 0.0);
        let rule = &self.algo.rule;
        let t = self.next_iteration();
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            if rule.mmd.is_some() {
                softmax(&self.regrets[range.clone()], &mut out[range]);
            } else if rule.predict {
                // the discounts still owed come before the prediction is added
                let last = self.last[infoset];
                let (positive, negative) = if !rule.discounts() || last == 0 || last >= t {
                    (1.0, 1.0)
                } else if rule.local {
                    let n = self.local_count[infoset];
                    rule.discount(n, n + 1)
                } else {
                    rule.discount(last, t)
                };
                self.guess_at(infoset, t, &mut out[range.clone()]);
                let scale = self.guess_scale(infoset);
                let mut norm2 = 0.0;
                for a in range.clone() {
                    let r = self.regrets[a];
                    let base = r * if r > 0.0 { positive } else { negative };
                    norm2 += base.max(0.0).powi(2);
                    out[a] = base + scale * out[a];
                }
                if rule.ir {
                    ir_point(&mut out[range], norm2);
                    continue;
                }
                if let Some(level) = self.chop_level(infoset) {
                    chop(&mut out[range.clone()], level);
                }
                normalise_positive(&mut out[range]);
            } else {
                // discounts still owed scale an infoset's positive regrets alike, so they
                // don't change this
                regret_match(&self.regrets[range.clone()], &mut out[range]);
            }
        }
    }

    /// With restarts, once there has been one: the strategy the last one started from, the
    /// best the run has checked
    /// For diagnosis, with full passes, after a step: per action the strategy the last
    /// passes played (P1's from the second pass), the last pass's instant regrets (with a
    /// guess; zeros without) and the accumulated regrets; per infoset, as
    /// `[cf reach, own reach, k, scale]`, the reach of chance and the other player summed
    /// over its histories and its player's own reach in its player's last pass, the gain's
    /// running k (NaN without `/gain`), and what the guess is multiplied by now
    /// The sizes of the regret sums as they stand (for `sums_log`): per infoset its mass,
    /// the sum of its regrets' positive parts; its counterfactual reach (summed over its
    /// histories, from the last pass); and what its last pass added, the L1 size of `instant`
    fn sums_row(&self, kind: EventKind) -> SumsRow {
        let g = self.game;
        let (mut total, mut per_cf, mut held) = (0.0, vec![], vec![]);
        for i in 0..g.infosets() {
            let range = g.actions(i);
            let mass: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
            total += mass;
            let p = g.info_player[i] as usize;
            let cf: f64 = g.histories(i).iter().map(|&n| self.reach_cf[p][n as usize]).sum();
            if cf > 0.0 {
                per_cf.push(mass / cf);
            }
            let added: f64 = if self.instant.is_empty() { 0.0 } else { self.instant[range].iter().map(|r| r.abs()).sum() };
            if added > 0.0 && mass > 0.0 {
                held.push(mass / added);
            }
        }
        let median = |v: &mut Vec<f64>| -> f64 {
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n = v.len();
            if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
        };
        let gmean = if held.is_empty() { f64::NAN } else { (held.iter().map(|h| h.ln()).sum::<f64>() / held.len() as f64).exp() };
        SumsRow {
            step: self.steps,
            kind,
            infosets: g.infosets() as u64,
            mass_mean: total / g.infosets().max(1) as f64,
            mass_cf_median: median(&mut per_cf),
            held_median: median(&mut held.clone()),
            held_gmean: gmean,
            held_n: held.len() as u64,
        }
    }

    pub fn diagnostics(&self) -> (&[f64], &[f64], &[f64], Vec<[f64; 5]>) {
        let g = self.game;
        let infosets = (0..g.infosets())
            .map(|i| {
                let p = g.info_player[i] as usize;
                let nodes = g.histories(i);
                let cf: f64 = nodes.iter().map(|&n| self.reach_cf[p][n as usize]).sum();
                let own = nodes.first().map_or(0.0, |&n| self.reach_own[p][n as usize]);
                let k = if self.gain_k.is_empty() { f64::NAN } else { self.gain_k[i] };
                let scale = if self.algo.rule.predict { self.guess_scale(i) } else { 0.0 };
                let pace = if self.pace_factor.is_empty() { f64::NAN } else { self.pace_factor[i] };
                [cf, own, k, scale, pace]
            })
            .collect();
        (&self.sigma, &self.instant, &self.regrets, infosets)
    }

    pub fn restart_point(&self) -> Option<&[f64]> {
        self.renewal.as_ref().filter(|state| !state.answer.is_empty()).map(|state| &state.answer[..])
    }

    /// The average strategy, per action: uniform where nothing was ever added
    pub fn average_strategy(&self, out: &mut Vec<f64>) {
        out.resize(self.strategy_sums.len(), 0.0);
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            let total: f64 = self.strategy_sums[range.clone()].iter().sum();
            let count = range.len() as f64;
            for a in range {
                out[a] = if total > 0.0 { self.strategy_sums[a] / total } else { 1.0 / count };
            }
        }
    }
}

/// What restarts from the average keep between iterations
struct Renewal<'g> {
    evaluator: Evaluator<'g>,
    /// Per action: the strategies played since the last restart, summed as the average's
    /// sums are (weighted by the player's own reach), each iteration alike
    sums: Vec<f64>,
    /// Iterations since the last restart, and the count at which to check next
    count: u64,
    next_check: u64,
    /// NashConv at the last restart (NaN before the first iteration ends), and the level
    /// at which it is zero to rounding, where checking stops
    gap: f64,
    floor: f64,
    /// The strategy the last restart started from (empty before the first)
    answer: Vec<f64>,
    /// With rollback: the regrets and guesses as they stood before the last restart, until
    /// the next restart or a rollback, and how many iterations the stretch before it took
    saved: Option<(Vec<f64>, Vec<f64>)>,
    stretch: u64,
    /// For extrapolation: snapshots of the plans played
    snapshots: Snapshots,
    sigma: Vec<f64>,
    /// With the event log: which sequences the current iterate played at the last check
    played: Vec<bool>,
    /// With `Trigger::Bound`: per action, the regrets the iterations since the last restart
    /// added, unfloored and undiscounted
    regrets: Vec<f64>,
    /// With trend restarts: the last iteration's plans, and the midpoints of the last two
    /// at the last two powers of two in iterations since the last restart (count, plans)
    trend_last: Vec<f64>,
    trend_marks: Vec<(u64, Vec<f64>)>,
    /// With `Trigger::Step`: the regrets as the last iteration left them, and the step it
    /// took (NaN for the first iteration after the start or a restart)
    step_prev: Vec<f64>,
    step_last: f64,
    /// With free checks: what they read with
    free: FreeRead,
}

/// What free checks (`Rule::free_check`) read a pair of strategies' NashConv with
#[derive(Default)]
struct FreeRead {
    /// Per infoset, the slot of its player's last action on the way there (`u32::MAX`:
    /// none). An infoset's number is above those of the infosets on the way to it
    parent: Vec<u32>,
    /// The plans of the last iteration's plays, as the other player met them
    met: Vec<f64>,
    /// Each kept snapshot's regrets, but for the oldest, which no extrapolation gives a weight
    snapshots: std::collections::VecDeque<Vec<f64>>,
    /// Per action, from the infosets that follow it: the best plan's regrets, and what the
    /// strategy read gives away against it
    after: Vec<[f64; 2]>,
}

impl FreeRead {
    fn start(&mut self, game: &GameTree) {
        self.parent = vec![u32::MAX; game.infosets()];
        self.met = vec![0.0; game.num_actions()];
        let mut seen = vec![false; game.infosets()];
        let mut last = vec![[u32::MAX; 2]; game.nodes.len()];
        for (i, n) in game.nodes.iter().enumerate() {
            let here = last[i];
            if let Kind::Decision(p) = n.kind
                && !std::mem::replace(&mut seen[n.infoset as usize], true)
            {
                let up = here[p as usize];
                assert!(up == u32::MAX || up < game.info_offset[n.infoset as usize], "infosets are numbered as they are met");
                self.parent[n.infoset as usize] = up;
            }
            for (k, e) in game.edges(i).enumerate() {
                let mut next = here;
                if let Kind::Decision(p) = n.kind {
                    next[p as usize] = game.info_offset[n.infoset as usize] + k as u32;
                }
                last[game.children[e] as usize] = next;
            }
        }
    }

    /// `sigma`'s realisation plans into `met`: `GameTree::plans` without the tree
    fn meet(&mut self, game: &GameTree, sigma: &[f64]) {
        for infoset in 0..game.infosets() {
            let up = self.parent[infoset];
            let reach = if up == u32::MAX { 1.0 } else { self.met[up as usize] };
            for a in game.actions(infoset) {
                self.met[a] = reach * sigma[a];
            }
        }
    }

    /// The NashConv of the pair of strategies with the shares `plays` (per action, on any
    /// scale at an infoset), times the number of passes whose regrets `regrets` sums (or the
    /// weights' sum): P1's against the other player's plays, P2's against P1's, each pass's
    /// regrets taken from whatever it played, and `plays` the plays' average by reach. By
    /// Zinkevich et al. 2007 a plan's gain is its regrets' sum over the infosets, so the best
    /// plan comes out of one walk up the infosets, and what both players' strategies give
    /// away against it is the NashConv. Summing that, action by action, never cancels
    fn nash_conv(&mut self, game: &GameTree, regrets: &[f64], plays: &[f64]) -> f64 {
        self.after.clear();
        self.after.resize(regrets.len(), [0.0; 2]);
        let mut sum = 0.0;
        for infoset in (0..game.infosets()).rev() {
            let range = game.actions(infoset);
            let total: f64 = plays[range.clone()].iter().sum();
            let best = range.clone().map(|a| regrets[a] + self.after[a][0]).fold(f64::NEG_INFINITY, f64::max);
            let mut lost = 0.0;
            if total > 0.0 {
                for a in range {
                    if plays[a] > 0.0 {
                        lost += plays[a] / total * (best - (regrets[a] + self.after[a][0]) + self.after[a][1]);
                    }
                }
            }
            match self.parent[infoset] {
                u32::MAX => sum += lost,
                up => {
                    let after = &mut self.after[up as usize];
                    after[0] += best;
                    after[1] += lost;
                }
            }
        }
        sum
    }
}

/// A restart check, as `Solver::events` logs it. Gaps are NashConv; a candidate's is NaN if
/// it wasn't there to check.
#[derive(Clone, Debug)]
pub struct RestartEvent {
    /// Iterations so far, and iterations plus earlier checks
    pub step: u64,
    pub work: u64,
    pub kind: EventKind,
    /// Iterations since the last restart
    pub count: u64,
    /// NashConv at the last restart (or at the start)
    pub anchor: f64,
    pub average: f64,
    pub extrapolated: f64,
    pub iterate: f64,
    /// Between the best candidate's strategy and the current iterate, in realisation plans
    /// over both players' sequences: the largest gap; the mass the candidate puts where the
    /// iterate plays nothing; the mass the iterate puts where the candidate plays nothing
    pub distance: f64,
    pub added: f64,
    pub dropped: f64,
    /// The extrapolation's weights' absolute sum: 1 inside the snapshots' hull, more the
    /// further it reaches beyond them
    pub spread: f64,
    /// Sequences the current iterate started or stopped playing since the last check
    pub flips: u64,
    /// The trend candidate's NashConv (NaN without one)
    pub trend: f64,
}

/// `Solver::sums_log`'s row: at a restart, before it moves the regrets
#[derive(Clone, Copy, Debug)]
pub struct SumsRow {
    pub step: u64,
    pub kind: EventKind,
    pub infosets: u64,
    /// The mean over infosets of the regret sum's mass (its positive parts' sum)
    pub mass_mean: f64,
    /// The median over infosets with reach of mass / counterfactual reach
    pub mass_cf_median: f64,
    /// Over infosets whose last pass added regret: the median and geometric mean of mass /
    /// the L1 size of what the pass added (passes' worth held), and how many there were
    pub held_median: f64,
    pub held_gmean: f64,
    pub held_n: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventKind {
    /// No candidate was good enough
    Check,
    /// Restarted from the average, the extrapolation or the trend
    Average,
    Extrapolated,
    Trend,
    /// The iterate was better than the candidates: only the average started again
    Reanchor,
    /// With `/mi`: the floor grew (logged when its growths are a power of two; `count` the
    /// growths, `anchor` the new level)
    Floor,
    /// With `/mi`, the run's closing row: `count` the growths all told, `anchor` the
    /// highest level, `step` the iteration of the last growth
    FloorLast,
}

impl EventKind {
    pub fn label(&self) -> &'static str {
        match self {
            EventKind::Check => "check",
            EventKind::Average => "average",
            EventKind::Extrapolated => "extrapolated",
            EventKind::Trend => "trend",
            EventKind::Reanchor => "reanchor",
            EventKind::Floor => "floor",
            EventKind::FloorLast => "floor-last",
        }
    }
}

impl<'g> Renewal<'g> {
    fn new(game: &'g GameTree, precise: bool) -> Renewal<'g> {
        let mut evaluator = Evaluator::new(game);
        evaluator.precise = precise;
        Renewal {
            evaluator,
            sums: vec![0.0; game.num_actions()],
            count: 0,
            next_check: 1,
            gap: f64::NAN,
            floor: {
                let (low, high) = game.payoff_range();
                1e-15 * (high - low)
            },
            answer: vec![],
            saved: None,
            stretch: 0,
            snapshots: Snapshots::new(),
            sigma: vec![],
            played: vec![],
            regrets: vec![],
            trend_last: vec![],
            trend_marks: vec![],
            step_prev: vec![],
            step_last: f64::NAN,
            free: FreeRead::default(),
        }
    }

    fn nash_conv(&mut self, sigma: &[f64]) -> f64 {
        self.evaluator.nash_conv(sigma)
    }
}

/// What sampled traversals added to each regret, traversal by traversal
pub struct Probe {
    /// This traversal's additions so far, and which slots they touched
    now: Vec<f64>,
    marked: Vec<bool>,
    touched: Vec<usize>,
    /// Per slot: the sum and the sum of squares of each traversal's addition
    pub sum: Vec<f64>,
    pub squares: Vec<f64>,
    /// Traversals per player
    pub traversals: [u64; 2],
    /// The count, sum and sum of squares of the game's value as each traversal estimated it
    /// (traversals with baselines only)
    pub root: [f64; 3],
}

impl Probe {
    fn new(slots: usize) -> Probe {
        Probe { now: vec![0.0; slots], marked: vec![false; slots], touched: vec![], sum: vec![0.0; slots], squares: vec![0.0; slots], traversals: [0; 2], root: [0.0; 3] }
    }

    fn add(&mut self, slot: usize, regret: f64) {
        if !self.marked[slot] {
            self.marked[slot] = true;
            self.touched.push(slot);
        }
        self.now[slot] += regret;
    }

    fn flush(&mut self, player: u8) {
        self.traversals[player as usize] += 1;
        for &slot in &self.touched {
            let x = self.now[slot];
            self.sum[slot] += x;
            self.squares[slot] += x * x;
            self.now[slot] = 0.0;
            self.marked[slot] = false;
        }
        self.touched.clear();
    }
}

/// IREG-PRM+'s shift: the gamma with |[y - gamma]+|_2^2 = `norm2` (above 0), the smaller
/// root on the support that holds it
fn ir_gamma(y: &[f64], norm2: f64) -> f64 {
    let mut sorted = y.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let (mut s1, mut s2) = (0.0, 0.0);
    for k in 0..sorted.len() {
        s1 += sorted[k];
        s2 += sorted[k] * sorted[k];
        let n = (k + 1) as f64;
        let disc = s1 * s1 - n * (s2 - norm2);
        if disc < 0.0 {
            continue;
        }
        let gamma = (s1 - disc.sqrt()) / n;
        let next = sorted.get(k + 1).copied().unwrap_or(f64::NEG_INFINITY);
        let slack = 1e-12 * (1.0 + gamma.abs());
        if gamma <= sorted[k] + slack && gamma >= next - slack {
            return gamma;
        }
    }
    // rounding left no support exact: bisect the decreasing sum
    let excess = |g: f64| sorted.iter().map(|&v| (v - g).max(0.0).powi(2)).sum::<f64>() - norm2;
    let (mut lo, mut hi) = (sorted[sorted.len() - 1] - norm2.sqrt(), sorted[0]);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if excess(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// IR-PCFR+'s point: `out` holds R + m (R the regrets, whose squared L2 norm is `norm2`) and
/// becomes the strategy [R + m - gamma]+ normalised; uniform where R is 0
fn ir_point(out: &mut [f64], norm2: f64) {
    if !(norm2 > 0.0) {
        out.fill(1.0 / out.len() as f64);
        return;
    }
    let gamma = ir_gamma(out, norm2);
    for o in out.iter_mut() {
        *o -= gamma;
    }
    normalise_positive(out);
}

/// Positive regrets normalised, or uniform if there are none
fn regret_match(regrets: &[f64], out: &mut [f64]) {
    out.copy_from_slice(regrets);
    normalise_positive(out);
}

/// The positive parts over their sum, in place; uniform if there are none
/// Projects `values` onto {x >= 0, sum x >= `level`}: the positive parts if they reach
/// the level, otherwise the point of the scaled simplex nearest them
fn chop(values: &mut [f64], level: f64) {
    let positive: f64 = values.iter().map(|v| v.max(0.0)).sum();
    if !(level > 0.0) || positive >= level {
        for v in values.iter_mut() {
            *v = v.max(0.0);
        }
        return;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let (mut sum, mut shift) = (0.0, 0.0);
    for (k, &u) in sorted.iter().enumerate() {
        sum += u;
        let candidate = (level - sum) / (k + 1) as f64;
        if u + candidate > 0.0 {
            shift = candidate;
        }
    }
    for v in values.iter_mut() {
        *v = (*v + shift).max(0.0);
    }
}

fn normalise_positive(values: &mut [f64]) {
    let mut total = 0.0;
    for v in values.iter_mut() {
        // max also turns a NaN into 0
        *v = v.max(0.0);
        total += *v;
    }
    if total > 0.0 {
        for v in values.iter_mut() {
            *v /= total;
        }
    } else {
        values.fill(1.0 / values.len() as f64);
    }
}

/// exp of each, over their sum
fn softmax(logits: &[f64], out: &mut [f64]) {
    let top = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for (o, &l) in out.iter_mut().zip(logits) {
        *o = (l - top).exp();
        total += *o;
    }
    for o in out.iter_mut() {
        *o /= total;
    }
}

/// Shifts log-probabilities so their exps sum to 1
fn log_normalise(logits: &mut [f64]) {
    let top = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = logits.iter().map(|l| (l - top).exp()).sum();
    let shift = top + total.ln();
    for l in logits.iter_mut() {
        *l -= shift;
    }
}

/// The fractional part of the golden ratio times 2^64. The multiples of the golden ratio,
/// taken mod 1, fill [0, 1) about as evenly as any sequence can.
const GOLDEN_STEP: u64 = 0x9e37_79b9_7f4a_7c15;

/// The first 64 bits of the fraction of a whole number's square root
fn sqrt_fraction(n: u64) -> u64 {
    let whole = n.isqrt();
    // the largest f with (whole + f / 2^64)^2 <= n, or f^2 <= 2^64 ((n - whole^2) 2^64 - 2 whole f)
    let fits = |f: u64| {
        let f = f as u128;
        let room = (((n - whole * whole) as u128) << 64).checked_sub(2 * whole as u128 * f);
        room.is_some_and(|room| room >> 64 > 0 || f * f <= room << 64)
    };
    (0..64).rev().fold(0, |f, bit| if fits(f | 1 << bit) { f | 1 << bit } else { f })
}

/// By depth, how far each sequence moves on per traversal, times 2^64: the golden ratio's
/// step, then the fractions of the primes' square roots. Whole multiples of these never add
/// up to a whole number, so the draws of a path fill their cube evenly together. The square
/// root of 5 would break that, being twice the golden ratio's step plus 2, so it is left out.
fn depth_steps(count: usize) -> Vec<u64> {
    let primes = (2u64..).filter(|&n| (2..n).take_while(|d| d * d <= n).all(|d| n % d != 0));
    std::iter::once(GOLDEN_STEP).chain(primes.filter(|&p| p != 5).map(sqrt_fraction)).take(count).collect()
}

/// The points in [0, 1) that make the draws `Draws` covers, times 2^64
struct Points {
    /// Where each sequence stands. By node, one per node (unused at terminals and where
    /// nothing is spread); by depth, one per draw on the longest path. `Draws::Each` has
    /// P1's traversals' and then P2's.
    at: Vec<u64>,
    /// From P1's sequences to P2's in `at`: 0 where they share them
    stride: usize,
    by_depth: bool,
    /// By depth: what a sequence moves on by after a traversal; empty for `Draws::Common`,
    /// whose points are drawn again
    steps: Vec<u64>,
    /// By depth: the draws made on the way to where the traversal is
    depth: usize,
    /// The first points' generator, apart from the solver's own so that the draws which
    /// aren't covered stay where they are
    rng: FastRng,
}

impl Points {
    fn new(game: &GameTree, draws: Draws, seed: u64) -> Points {
        let mut rng = FastRng::from_seed(seed ^ 0x6576_656e_6472_6177);
        let nodes = game.nodes.len();
        let depths = || (0..2).map(|player| most_draws(game, draws, 0, player)).max().unwrap_or(0);
        let (by_depth, stride, players) = match draws {
            Draws::Independent => (false, 0, 0),
            Draws::Even => (false, nodes, 1),
            Draws::Each { by_depth: false, .. } => (false, nodes, 2),
            Draws::Each { by_depth: true, .. } => (true, depths(), 2),
            Draws::Common => (true, depths(), 1),
        };
        let mut at = vec![0; players * stride];
        if by_depth {
            at.fill_with(|| rng.next_u64());
        } else {
            // chance's first, so that they don't depend on what else is spread
            for chance in [true, false] {
                for (i, point) in at.iter_mut().enumerate() {
                    if match game.nodes[i % nodes].kind {
                        Kind::Chance => chance,
                        Kind::Decision(_) => !chance && draws.covers(DrawOf::Opponent),
                        Kind::Terminal => false,
                    } {
                        *point = rng.next_u64();
                    }
                }
            }
        }
        let steps = if draws == Draws::Common || !by_depth { vec![] } else { depth_steps(stride) };
        Points { at, stride: if players == 2 { stride } else { 0 }, by_depth, steps, depth: 0, rng }
    }

    /// The point for a draw at `node` on `player`'s traversal
    fn next(&mut self, node: usize, player: u8) -> f64 {
        let first = player as usize * self.stride;
        let point = if self.by_depth {
            self.depth += 1;
            self.at[first + self.depth - 1]
        } else {
            let at = &mut self.at[first + node];
            let point = *at;
            *at = point.wrapping_add(GOLDEN_STEP);
            point
        };
        (point >> 11) as f64 / (1u64 << 53) as f64
    }

    /// After a traversal of `player`'s: by depth, the points of its next one
    fn finish(&mut self, player: u8) {
        if !self.by_depth {
            return;
        }
        self.depth = 0;
        if self.steps.is_empty() {
            let rng = &mut self.rng;
            self.at.fill_with(|| rng.next_u64());
        } else {
            for (point, &step) in self.at[player as usize * self.stride..].iter_mut().zip(&self.steps) {
                *point = point.wrapping_add(step);
            }
        }
    }
}

/// The most draws that `draws` covers on a path from `node` down, on `player`'s traversals
fn most_draws(game: &GameTree, draws: Draws, node: usize, player: u8) -> usize {
    let below = game.edges(node).map(|e| most_draws(game, draws, game.children[e] as usize, player)).max().unwrap_or(0);
    let here = match game.nodes[node].kind {
        Kind::Terminal => return 0,
        Kind::Chance => DrawOf::Chance,
        Kind::Decision(q) if q != player => DrawOf::Opponent,
        Kind::Decision(_) => DrawOf::Own,
    };
    below + draws.covers(here) as usize
}

/// An index drawn with the given probabilities (which sum to 1)
fn sample(rng: &mut FastRng, probs: &[f64]) -> usize {
    pick(rng.next_f64(), probs.iter().copied())
}

/// The index whose slice of the cumulative probabilities holds `x`, in [0, 1)
fn pick(mut x: f64, probs: impl ExactSizeIterator<Item = f64>) -> usize {
    let mut last = probs.len() - 1;
    for (i, p) in probs.enumerate() {
        if p > 0.0 {
            if x < p {
                return i;
            }
            x -= p;
            last = i;
        }
    }
    // rounding left x just past the end: the last action that can be picked
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::full_width::FullWidth;
    use crate::game::{KuhnPoker, Leduc};
    use crate::lab::tree::Evaluator;

    fn tree_of(name: &str) -> GameTree {
        match name {
            "kuhn" => GameTree::from_game(name, &KuhnPoker::new(), 1),
            _ => GameTree::from_game(name, &Leduc::new(), 1),
        }
    }

    fn exploitability(game: &GameTree, solver: &Solver) -> f64 {
        let mut sigma = vec![];
        solver.average_strategy(&mut sigma);
        Evaluator::new(game).exploitability(&sigma).exploitability()
    }

    #[test]
    fn labels_parse_back() {
        for text in [
            "cfr", "linear", "dcfr", "plus", "dcfr:2:0.5:3", "dcfr:-:-:2+", "dcfr:1.5:0:2+",
            "pcfr+", "dcfr+", "pdcfr+", "cfr/sim", "plus/delay:100", "dcfr/predict", "dcfr:2:-:3+/predict/delay:5/sim",
            "hs-dcfr:30", "hs-dcfr:15:1000", "hs-pcfr+:30:500", "hs-dcfr:30:1000/predict/eq3/sim",
            "mmd:1:5", "mmd-fixed:0.1:1", "mmd-moving:0.1:1:0.05",
        ] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        }
        assert_eq!(Rule::parse("cfr+").unwrap(), Rule { floor: true, ..Rule::vanilla() });
        for text in ["full", "es", "os:0.6", "os:0.25"] {
            assert_eq!(Estimator::parse(text).unwrap().label(), text);
        }
        assert!(Rule::parse("dcfr:1:2").is_err());
        assert!(Rule::parse("cfr/eq3").is_err());
        assert!(Rule::parse("mmd/sim").is_err());
        assert_eq!(Rule::parse("pcfr+").unwrap(), Rule::predictive_plus());
        assert_eq!(Rule::parse("dcfr+").unwrap(), Rule::discounted_plus());
        assert_eq!(Rule::parse("plus/predict").unwrap(), Rule { gamma: 1.0, ..Rule::predictive_plus() });
        assert_eq!(Rule::parse("hs-dcfr").unwrap().with_horizon(200).label(), "hs-dcfr:30:200");
        assert_eq!(Rule::parse("mmd").unwrap().label(), "mmd:1:1");
        // what isn't there for sampling yet is refused, as is a schedule without its length
        let sampled = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::External, 1);
        assert!(sampled("pcfr+").check().is_ok());
        assert!(sampled("cfr/sim").check().is_err());
        assert!(sampled("mmd").check().is_ok());
        assert!(sampled("hs-dcfr").check().is_err());
        assert!(sampled("hs-dcfr:30:100").check().is_ok());
        assert!(sampled("plus/delay:10").check().is_ok());
        assert!(Estimator::parse("os:0").is_err());
    }

    /// The same iterations as `full_width::FullWidth`, for each of its schemes
    #[test]
    fn full_passes_match_full_width() {
        for (name, iterations) in [("kuhn", 300), ("leduc", 200)] {
            let game = tree_of(name);
            for rule in [Rule::vanilla(), Rule::linear(), Rule::discounted(), Rule::plus()] {
                // walked on one thread, so both add an infoset's histories up in the same
                // order: discounted CFR magnifies even rounding differences (in Leduc, a
                // different order moves Linear CFR's exploitability by a quarter within
                // 200 iterations)
                let mut reference = match name {
                    "kuhn" => FullWidth::with_threads(&KuhnPoker::new(), rule.to_config(), 1),
                    _ => FullWidth::with_threads(&Leduc::new(), rule.to_config(), 1),
                };
                let algo = Algo::new(rule.clone(), Estimator::Full, 1);
                let mut solver = Solver::new(&game, algo, 0);
                for _ in 0..iterations {
                    reference.iterate();
                    solver.step();
                }
                let want = reference.exploitability().exploitability();
                let got = exploitability(&game, &solver);
                assert!((got - want).abs() <= 1e-9 * want, "{} {}: {} vs {}", name, rule.label(), got, want);
                assert_eq!(solver.touches, 2 * iterations * game.nodes.len() as u64);
            }
        }
    }

    /// NashConv of the average after 100 passes on Leduc, against values from outside: an
    /// independent rewrite in Python (see `full_width`'s test of the same name) has 2.683e-2,
    /// 1.550e-2 and 4.104e-2
    #[test]
    fn leduc_after_100_iterations_as_an_independent_rewrite_has_it() {
        let game = tree_of("leduc");
        for (rule, want) in [("plus", 2.683e-2), ("dcfr", 1.550e-2), ("pdcfr+", 4.104e-2)] {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 0);
            for _ in 0..100 {
                solver.step();
            }
            let got = 2.0 * exploitability(&game, &solver);
            assert!((got / want - 1.0).abs() < 2e-3, "{}: {:e}, not {:e}", rule, got, want);
        }
    }

    /// Topic 09's modifiers parse back, and are refused where they don't apply
    #[test]
    fn topic_09_labels() {
        let base = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for text in [format!("{}/stable:30", base), format!("{}/stable:100:once", base), format!("{}/unit:10", base),
                     String::from("pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step")] {
            let rule = Rule::parse(&text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        }
        assert!(Rule::parse(&format!("{}/stable:0", base)).is_err());
        assert!(Rule::parse(&format!("{}/stable:10:twice", base)).is_err());
        assert!(Rule::parse(&format!("{}/unit:0", base)).is_err());
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        assert!(full("pdcfr+/stable:10").check().is_err());
        assert!(full("pdcfr+/unit:10").check().is_err());
        assert!(full("pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound/stable:10").check().is_err());
        assert!(full(&format!("{}/unit:10/rescale", base)).check().is_err());
        assert!(full("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/trigger:step").check().is_err());
        let sampled = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::External, 1);
        assert!(sampled("dcfr:2:0.5:1/predict/restart-avg:0.5:1.5/trigger:step").check().is_err());
        assert!(sampled("dcfr:2:0.5:1/predict/restart-avg:0.5:1.5/stable:10").check().is_err());
    }

    /// The support log notes exactly the iterations after which the last iterate's support
    /// (realisation plans above the level) changed, and changes nothing about the run; the
    /// support-stability trigger only checks once the support has held still K iterations
    #[test]
    fn support_tracking_and_the_stability_trigger() {
        let game = crate::lab::games::build("duel:seed=11", 1).unwrap();
        let base = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let algo = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let mut logged = Solver::new(&game, algo(base), 0);
        logged.support_log = Some(vec![]);
        let mut plain = Solver::new(&game, algo(base), 0);
        let mut before: Vec<bool> = vec![false; game.num_actions()];
        let mut want: Vec<(u64, u64, u64)> = vec![];
        let mut sigma = vec![];
        for t in 1..=400u64 {
            logged.step();
            plain.step();
            logged.current_strategy(&mut sigma);
            let now: Vec<bool> = game.plans(&sigma).iter().map(|&x| x > SUPPORT_LEVEL).collect();
            let flips = now.iter().zip(&before).filter(|(a, b)| a != b).count() as u64;
            if flips > 0 {
                match want.last_mut() {
                    Some(run) if run.1 + 1 == t => {
                        run.1 = t;
                        run.2 += flips;
                    }
                    _ => want.push((t, t, flips)),
                }
            }
            before = now;
        }
        assert_eq!(logged.support_log.as_ref().unwrap(), &want);
        assert!(want.len() > 1);
        assert_eq!(logged.regrets, plain.regrets);
        assert_eq!((logged.restarts, logged.checks), (plain.restarts, plain.checks));
        // with /stable:K a check comes only after K iterations without a change
        for (k, once) in [(20u64, false), (20, true), (5, false)] {
            let text = format!("{}/stable:{}{}", base, k, if once { ":once" } else { "" });
            let mut solver = Solver::new(&game, algo(&text), 0);
            solver.support_log = Some(vec![]);
            let (mut checks, mut restarted, mut early) = (0, false, 0);
            for t in 1..=600u64 {
                solver.step();
                // the first iteration's evaluation is the NashConv to beat, not a check
                if solver.checks > checks && t > 1 {
                    let last_change = solver.support_log.as_ref().unwrap().last().map_or(0, |run| run.1);
                    if t - last_change < k {
                        early += 1;
                        assert!(once && restarted, "{}: checked at {} with the support changed at {}", text, t, last_change);
                    }
                }
                checks = solver.checks;
                restarted |= solver.restarts > solver.resets;
            }
            assert!(checks > 0 && solver.restarts > 0, "{}", text);
            if once {
                assert!(early > 0, "{}: no check came soon after a change", text);
            }
        }
        // a K longer than the run never checks (beyond evaluating the NashConv to beat)
        let mut solver = Solver::new(&game, algo(&format!("{}/stable:100000", base)), 0);
        for _ in 0..300 {
            solver.step();
        }
        assert_eq!((solver.checks, solver.restarts), (1, 0));
    }

    /// Topic 09's follow-up 2: /stableshare:S lets a check through once fewer than S of the
    /// sequences changed status within the last K iterations (counted here from the plans),
    /// /stablelevel:L moves the level the gate reads; both parse back and need /stable. The
    /// sums log changes nothing about the run, and logs one row per restart.
    #[test]
    fn share_gate_level_and_sums_log() {
        let base = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for text in [format!("{}/stable:30/stableshare:0.01", base), format!("{}/stable:30/stablelevel:0.001", base),
                     format!("{}/stable:30:once/stableshare:0.05/stablelevel:0.001", base)] {
            let rule = Rule::parse(&text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        }
        assert!(Rule::parse(&format!("{}/stable:30/stableshare:0", base)).is_err());
        assert!(Rule::parse(&format!("{}/stable:30/stableshare:1", base)).is_err());
        assert!(Rule::parse(&format!("{}/stable:30/stablelevel:0", base)).is_err());
        let algo = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        assert!(algo(&format!("{}/stableshare:0.01", base)).check().is_err());
        assert!(algo(&format!("{}/stablelevel:0.001", base)).check().is_err());
        assert!(algo(&format!("{}/stable:30/stableshare:0.01", base)).check().is_ok());
        let game = crate::lab::games::build("duel:seed=11", 1).unwrap();
        let n = game.num_actions();
        for (k, share, level) in [(10u64, 0.2, 1e-6), (20, 0.05, 1e-6), (10, 0.2, 1e-3)] {
            let text = format!("{}/stable:{}/stableshare:{}{}", base, k, share,
                               if level == 1e-6 { String::new() } else { format!("/stablelevel:{}", level) });
            let mut solver = Solver::new(&game, algo(&text), 0);
            let mut last_flip = vec![0u64; n];
            let mut before = vec![false; n];
            let (mut checks, mut seen) = (0, 0);
            let mut sigma = vec![];
            for t in 1..=600u64 {
                // the gate as the iteration's renewal sees it: flips up to and including t
                solver.step();
                solver.current_strategy(&mut sigma);
                // (the gate reads the support before the check moves the iterate, so recount
                // from what track_support saw: its own record)
                let now = solver.support.clone();
                for a in 0..n {
                    if now[a] != before[a] {
                        last_flip[a] = t;
                    }
                }
                before = now;
                let recent = last_flip.iter().filter(|&&f| f > 0 && t - f < k).count();
                assert_eq!(recent as u64, solver.support_recent, "{} at {}", text, t);
                if solver.checks > checks && t > 1 {
                    assert!(t >= k && (recent as f64) < share * n as f64, "{}: checked at {} with {} of {} changed", text, t, recent, n);
                    seen += 1;
                }
                checks = solver.checks;
            }
            assert!(seen > 0 && solver.restarts > 0, "{}", text);
        }
        // the level: at 1e-3 the gate's support is the plans above 1e-3
        let mut solver = Solver::new(&game, algo(&format!("{}/stable:10/stablelevel:0.001", base)), 0);
        for _ in 0..200 {
            solver.step();
        }
        let plans = game.plans(&solver.support_buffers.0);
        let want: Vec<bool> = plans.iter().map(|&x| x > 1e-3).collect();
        assert_eq!(solver.support, want);
        // the sums log
        let mut logged = Solver::new(&game, algo(base), 0);
        logged.sums_log = Some(vec![]);
        logged.events = Some(vec![]);
        let mut plain = Solver::new(&game, algo(base), 0);
        for _ in 0..800 {
            logged.step();
            plain.step();
        }
        assert_eq!(logged.regrets, plain.regrets);
        assert_eq!((logged.restarts, logged.checks), (plain.restarts, plain.checks));
        let rows = logged.sums_log.as_ref().unwrap();
        let restarts: Vec<u64> = logged.events.as_ref().unwrap().iter()
            .filter(|e| matches!(e.kind, EventKind::Average | EventKind::Extrapolated | EventKind::Trend)).map(|e| e.step).collect();
        assert_eq!(rows.iter().map(|r| r.step).collect::<Vec<_>>(), restarts);
        assert!(!rows.is_empty() && rows.iter().all(|r| r.mass_mean > 0.0 && r.held_n > 0 && r.held_gmean > 0.0));
    }

    /// A unit mass sets each restarted infoset's regret sum to K times what its last pass
    /// added, spread as the candidate says; with the step trigger, restarts come without checks
    #[test]
    fn unit_mass_and_the_step_trigger() {
        let game = tree_of("leduc");
        let rule = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/unit:3";
        let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 0);
        for _ in 0..50 {
            solver.step();
        }
        let instant = solver.instant.clone();
        let before = solver.regrets.clone();
        let target: Vec<f64> = (0..game.num_actions()).map(|a| 1.0 + (a % 3) as f64).collect();
        solver.restart_from(&target, 1.0);
        let mut moved = 0;
        for infoset in 0..game.infosets() {
            let range = game.actions(infoset);
            let size: f64 = instant[range.clone()].iter().map(|r| r.abs()).sum();
            let total: f64 = target[range.clone()].iter().sum();
            for a in range {
                let want = if size > 0.0 { 3.0 * size * target[a] / total } else { before[a] };
                assert!((solver.regrets[a] - want).abs() <= 1e-12 * want.abs().max(1e-300), "infoset {}: {} vs {}", infoset, solver.regrets[a], want);
            }
            moved += (size > 0.0) as usize;
        }
        assert!(moved > game.infosets() / 2);
        // and the run converges with it, as with the step trigger
        let kuhn = tree_of("kuhn");
        for rule in [rule, "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step", "pcfr+/restart-avg:0.5/trigger:step"] {
            let mut solver = Solver::new(&kuhn, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            while solver.steps + solver.checks < 2000 {
                solver.step();
            }
            let mut sigma = vec![];
            solver.current_strategy(&mut sigma);
            let mut evaluator = Evaluator::new(&kuhn);
            let mut gap = evaluator.exploitability(&sigma).nash_conv();
            if let Some(point) = solver.restart_point() {
                gap = gap.min(evaluator.exploitability(point).nash_conv());
            }
            assert!(gap < 1e-3 && solver.restarts > 0, "{}: {} after {} restarts", rule, gap, solver.restarts);
            if rule.contains("step") {
                assert_eq!(solver.checks, 0);
            }
        }
        // a share so small the step never falls to it: no restarts
        let mut solver = Solver::new(&game, Algo::new(Rule::parse("pdcfr+/restart-avg:0.000000000001:1.5/trigger:step").unwrap(), Estimator::Full, 1), 1);
        for _ in 0..200 {
            solver.step();
        }
        assert_eq!(solver.restarts, 0);
    }

    /// A warm-up of one iteration is no warm-up, one longer than the run is no restarts, and
    /// one in between restarts later
    #[test]
    fn warmup() {
        let base = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("{}/warmup:100", base);
        assert_eq!(Rule::parse(&text).unwrap().label(), text);
        assert!(Rule::parse(&format!("{}/warmup:0", base)).is_err());
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        assert!(full("pdcfr+/warmup:100").check().is_err());
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            let mut first = None;
            for t in 1..=300 {
                solver.step();
                if first.is_none() && solver.checks > 0 {
                    first = Some(t);
                }
            }
            let mut last = vec![0.0; game.num_actions()];
            solver.current_strategy(&mut last);
            (last, solver.restarts, solver.checks, first)
        };
        assert_eq!(run(base), run(&format!("{}/warmup:1", base)));
        let (late, _, checks, first) = run(&format!("{}/warmup:1000", base));
        assert_eq!((checks, first), (0, None));
        assert_eq!(late, run("pdcfr+").0);
        let (_, _, _, first) = run(&format!("{}/warmup:50", base));
        assert_eq!(first, Some(50));
    }

    /// Free checks: what they read is the exact NashConv, of the average of the plays that met
    /// since the last restart, of the last passes' pair and of each answer restarted from,
    /// with restarts from averages and extrapolations, reanchors and paces undone in the run;
    /// and nothing is scored or counted. What is left is rounding: the kept sums round the
    /// same way pass after pass when a strategy hardly moves any more, so the strategy they
    /// give drifts from the one its regrets belong to, by about 1e-17 of the range a pass
    /// since the restart (measured up to 6,000)
    #[test]
    fn free_checks() {
        let base = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for end in ["/freecheck", "/freecheck:every", "/warmup:20/freecheck", "/cap:3/freecheck"] {
            let text = format!("{}{}", base, end);
            assert_eq!(Rule::parse(&text).unwrap().label(), text);
            assert!(full(&text).check().is_ok(), "{}", text);
        }
        for text in ["pdcfr+/freecheck", "pdcfr+/restart-avg:0.5/trigger:bound/freecheck", "pdcfr+/restart-avg:0.5/observe/freecheck", "pdcfr+/restart-avg:0.5/trend/freecheck", "pdcfr+/restart-avg:0.5/precise/freecheck"] {
            assert!(full(text).check().is_err(), "{}", text);
        }
        assert!(Rule::parse("pdcfr+/restart-avg:0.5/freecheck:2").is_err());
        assert!(Algo::new(Rule::parse("plus/restart-avg:0.5/freecheck").unwrap(), Estimator::External, 1).check().is_err());
        let (mut kinds, mut undone, mut small) = ([0; 3], 0, 0);
        for name in ["kuhn", "ocp", "leduc", "leduc:cap=1", "liars-dice:sides=3:dice=1-1", "goofspiel:4", "goofspiel:4:info=winners", "signal:seed=5", "duel:seed=5", "duel:seed=1050928", "duel:seed=1050341"] {
            let game = crate::lab::games::build(name, 1).unwrap();
            assert_eq!(game.name, name);
            let (low, high) = game.payoff_range();
            let range = high - low;
            let mut exact = Evaluator::precise(&game);
            for text in [&format!("{}/freecheck", base)[..], &format!("{}/freecheck:every", base), &format!("{}/warmup:20/freecheck", base), "pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/freecheck", "plus/restart-avg:0.5:1.5/sparse/freecheck", "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/freecheck"] {
                let mut solver = Solver::new(&game, full(text), 0);
                solver.events = Some(vec![]);
                for t in 1..=400u64 {
                    let paced = solver.pace_factor.iter().any(|&f| f != 1.0);
                    solver.step();
                    if t < 20 && text.contains("warmup") {
                        continue;
                    }
                    let state = solver.renewal.as_mut().unwrap();
                    let near = |read: f64, sigma: &[f64], exact: &mut Evaluator, what: &str, count: u64| {
                        let want = exact.nash_conv(sigma);
                        assert!((read - want).abs() <= (4.0 + count as f64 / 16.0) * f64::EPSILON * range, "{} {} {} {}: {:e} vs {:e}", name, text, t, what, read, want);
                        want
                    };
                    let last = state.free.nash_conv(&game, &solver.instant, &solver.sigma);
                    // (a restart drops the last passes' regrets)
                    if state.count > 0 || solver.events.as_ref().unwrap().last().is_some_and(|e| e.kind == EventKind::Reanchor) {
                        let want = near(last, &solver.sigma, &mut exact, "last", 1);
                        small += (want > 0.0 && want < 1e-12 * range) as usize;
                    }
                    if state.count > 0 {
                        let average = state.free.nash_conv(&game, &state.regrets, &state.sums) / state.count as f64;
                        let (sums, state_count) = (state.sums.clone(), state.count);
                        near(average, &solver.shares(&sums), &mut exact, "average", state_count);
                    }
                    let state = solver.renewal.as_ref().unwrap();
                    if state.count == 0 && !state.answer.is_empty() {
                        let event = solver.events.as_ref().unwrap().last().unwrap();
                        let kind = event.kind;
                        near(state.gap, &state.answer, &mut exact, "answer", event.count);
                        kinds[[EventKind::Average, EventKind::Extrapolated, EventKind::Reanchor].iter().position(|&k| k == kind).unwrap()] += 1;
                        undone += (paced && kind != EventKind::Reanchor) as usize;
                    }
                }
                assert_eq!((solver.checks, solver.touches), (0, 400 * 2 * game.nodes.len() as u64), "{} {}", name, text);
            }
        }
        assert!(kinds[0] > 100 && kinds[1] >= 5 && kinds[2] > 10 && undone > 50 && small > 100, "{:?} {} {}", kinds, undone, small);
        // with a cap, no more restarts than that
        let game = tree_of("leduc");
        let mut solver = Solver::new(&game, full(&format!("{}/cap:3/freecheck", base)), 0);
        for _ in 0..200 {
            solver.step();
        }
        assert_eq!(solver.restarts - solver.resets, 3);
    }

    /// An adapted or flip-cut guess held at 1 and a switch that never comes are the rule itself, bit
    /// for bit; labels read back, and what the modifiers don't fit is refused
    #[test]
    fn adapt_and_switch() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in ["pdcfr+/adapt:10", "pdcfr+/flip:50:0.25", "pdcfr+/guess:cur:1:0.5/adapt:100:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse/switch:0.25:3"] {
            assert_eq!(Rule::parse(text).unwrap().label(), text);
            assert!(full(text).check().is_ok(), "{}", text);
        }
        assert!(full("dcfr+/adapt:10").check().is_err());
        assert!(full("dcfr+/flip:10").check().is_err());
        assert!(Algo::new(Rule::parse("pdcfr+/adapt:10").unwrap(), Estimator::External, 1).check().is_err());
        assert!(full("pdcfr+/switch:0.25:3").check().is_err());
        assert_eq!(Rule::parse("pdcfr+/restart-avg:0.5/switch:0.25:3:100").unwrap().label(), "pdcfr+/restart-avg:0.5/switch:0.25:3");
        assert_eq!(Rule::parse("pdcfr+/restart-avg:0.5/switch:0.25:3:1000").unwrap().label(), "pdcfr+/restart-avg:0.5/switch:0.25:3:1000");
        assert!(Rule::parse("pdcfr+/restart-avg:0.5/switch:0.25:3:0").is_err());
        assert!(Rule::parse("pdcfr+/adapt:0").is_err());
        assert!(Rule::parse("pdcfr+/adapt:10:2").is_err());
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            let mut last = vec![0.0; game.num_actions()];
            solver.current_strategy(&mut last);
            (last, solver.restarts, solver.checks)
        };
        assert_eq!(run("pdcfr+"), run("pdcfr+/adapt:10:1"));
        assert_eq!(run("pdcfr+"), run("pdcfr+/flip:10:1"));
        let restarts = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        assert_eq!(run(restarts), run(&format!("{}/switch:0.25:1000000", restarts)));
        assert_ne!(run("pdcfr+").0, run("pdcfr+/adapt:10").0);
    }

    /// The cycle model's gain holds the guess down where E12's cycle is: on the game whose
    /// cycle E12 took apart, PDCFR+ with it is 20 times closer than PDCFR+ alone after
    /// 10,000 iterations; labels read back, and what doesn't fit is refused
    #[test]
    fn gain() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in ["pdcfr+/gain:10", "pdcfr+/gain:10:0.5", "pdcfr+/gain:100:0.8:mass", "pdcfr+/gain:10:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "pdcfr+/gainp:10", "pdcfr+/gainp:10:0.6:mass"] {
            assert_eq!(Rule::parse(text).unwrap().label(), text);
            assert!(full(text).check().is_ok(), "{}", text);
        }
        for text in ["pdcfr+/gain:0", "pdcfr+/gain:10:0", "pdcfr+/gain:10:1.5", "pdcfr+/gain:10:0.5:more", "pdcfr+/gain:10:0.5:mass:1"] {
            assert!(Rule::parse(text).is_err(), "{}", text);
        }
        assert!(full("dcfr+/gain:10").check().is_err());
        assert!(Algo::new(Rule::parse("pdcfr+/gain:10").unwrap(), Estimator::External, 1).check().is_err());
        let game = crate::lab::games::build("leduc+skew:2:883+drop:0.25:838", 1).unwrap();
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..10_000 {
                solver.step();
            }
            let mut last = vec![0.0; game.num_actions()];
            solver.current_strategy(&mut last);
            let mut average = vec![];
            solver.average_strategy(&mut average);
            let mut evaluator = Evaluator::new(&game);
            let mut nash_conv = |sigma: &[f64]| evaluator.best_response(0, sigma) + evaluator.best_response(1, sigma);
            nash_conv(&last).min(nash_conv(&average))
        };
        let (plain, held) = (run("pdcfr+"), run("pdcfr+/gain:10:0.5"));
        assert!(plain > 1e-6 && held < plain / 20.0, "{} {}", plain, held);
        // E16: the projected fit reads E12's rare action's response in full, so the model's
        // own margin is enough there, where the plain fit's isn't
        let (loose, projected) = (run("pdcfr+/gain:10:0.8"), run("pdcfr+/gainp:10:0.8"));
        assert!(loose > plain / 10.0 && projected < plain / 20.0, "{} {} {}", plain, loose, projected);
    }

    /// A pace undone at restarts: the label reads back, it needs restarts, and a restart
    /// divides each infoset's sum by the product of the factors its pace applied since the
    /// last one
    #[test]
    fn pace_undone_at_restarts() {
        let text = "pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let rule = Rule::parse(text).unwrap();
        assert!(rule.pace_undo);
        assert_eq!(rule.label(), text);
        let slow = Rule::parse("pdcfr+/gainp:10/pace:0.1:0:0.9:undo/restart-avg:0.5").unwrap();
        assert!(slow.pace_undo && slow.pace == Some((0.1, None, 0.9)));
        assert_eq!(Rule::parse(&slow.label()).unwrap(), slow);
        assert!(Rule::parse("pdcfr+/gainp:10/pace:undo").is_err());
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        assert!(full("pdcfr+/gainp:10/pace:0.1:undo").check().is_err());
        assert!(full(text).check().is_ok());
        let game = tree_of("leduc");
        let mut solver = Solver::new(&game, full(text), 0);
        for _ in 0..200 {
            solver.step();
        }
        assert!(solver.paced_down > 0 && solver.restarts > 0);
        // by hand: a restart to the current strategy, with one infoset's pace at a quarter
        let i = (0..game.infosets()).find(|&i| solver.regrets[game.actions(i)].iter().sum::<f64>() > 0.0).unwrap();
        let before: f64 = solver.regrets[game.actions(i)].iter().sum();
        solver.pace_factor.fill(1.0);
        solver.pace_factor[i] = 0.25;
        let mut target = vec![];
        solver.current_strategy(&mut target);
        solver.restart_from(&target, 1.0);
        let after: f64 = solver.regrets[game.actions(i)].iter().sum();
        assert!((after - 4.0 * before).abs() <= 1e-12 * after, "{} {}", before, after);
        assert!(solver.pace_factor.iter().all(|&f| f == 1.0));
    }

    /// The pooled gain: labels read back; over a run without restarts each infoset's k is
    /// the clipped ratio of the running means of -dr . dx and |dx|^2, recomputed here from
    /// the strategies and regrets each pass saw; and a restart's pass is left out
    #[test]
    fn gain_pooled() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in ["pdcfr+/gainp:10:0.6:pooled", "pdcfr+/gain:10:0.8:pooled", "pdcfr+/gainp:10:0.6:mass:pooled"] {
            let rule = Rule::parse(text).unwrap();
            assert!(rule.gain_pooled);
            assert_eq!(rule.label(), text);
            assert!(full(text).check().is_ok(), "{}", text);
        }
        assert_eq!(Rule::parse("pdcfr+/gainp:10:0.6:pooled:mass").unwrap().label(), "pdcfr+/gainp:10:0.6:mass:pooled");
        assert!(!Rule::parse("pdcfr+/gainp:10:0.6").unwrap().gain_pooled);
        for spec in ["10:pooled", "10:0.6:pooled:pooled", "10:0.6:mass:mass", "10:0.6:pool"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:{}", spec)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        for (text, projected) in [("pdcfr+/gainp:10:0.6:pooled", true), ("pdcfr+/gain:10:0.8:pooled", false)] {
            let mut solver = Solver::new(&game, full(text), 0);
            let n = game.infosets();
            let (mut cross, mut square, mut count) = (vec![0.0; n], vec![0.0; n], vec![0u32; n]);
            let mut checked = 0;
            for _ in 0..80 {
                let before = solver.gain_sigma.clone();
                solver.step();
                for i in 0..n {
                    let range = game.actions(i);
                    let (mut c, mut q, mut tilt, mut total) = (0.0, 0.0, 0.0, 0.0);
                    for a in range.clone() {
                        let (dr, dx) = (solver.instant[a] - solver.gain_before[a], solver.gain_sigma[a] - before[a]);
                        c += dr * dx;
                        q += dx * dx;
                        tilt += 0.5 * (solver.gain_sigma[a] + before[a]) * dx;
                        total += dr;
                    }
                    if projected {
                        c -= tilt * total;
                    }
                    if count[i] == 0 {
                        count[i] = 1;
                        continue;
                    }
                    if q > 0.0 {
                        let m = count[i].min(10) as f64;
                        count[i] = (count[i] + 1).min(11);
                        cross[i] += (-c - cross[i]) / m;
                        square[i] += (q - square[i]) / m;
                        let k = (cross[i] / square[i]).max(0.0);
                        assert!((solver.gain_k[i] - k).abs() <= 1e-9 * k.max(1e-12), "{} {}: {} {}", text, i, solver.gain_k[i], k);
                        checked += 1;
                    }
                }
            }
            assert!(checked > 1000, "{}", checked);
        }
        // a restart's pass is left out of the sums, once
        let text = "pdcfr+/gainp:10:0.6:pooled/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let mut solver = Solver::new(&game, full(text), 0);
        for _ in 0..100 {
            solver.step();
        }
        let mut target = vec![];
        solver.current_strategy(&mut target);
        solver.restart_from(&target, 1.0);
        assert!(solver.gain_skip.iter().all(|&s| s));
        let (cross, square) = (solver.gain_cross.clone(), solver.gain_square.clone());
        let restarts = solver.restarts;
        solver.step();
        if solver.restarts == restarts {
            assert_eq!(solver.gain_cross, cross);
            assert_eq!(solver.gain_square, square);
            assert!(solver.gain_skip.iter().all(|&s| !s));
        }
        solver.step();
        assert!(solver.gain_cross != cross);
    }

    /// A held pace: the label reads back, it needs a pace undone at restarts, one that never
    /// holds is the rule without it to the last bit, and over a run whose restarts stop it
    /// is taken back when it holds and shrinks nothing while it holds
    #[test]
    fn pace_held() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:1{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_hold, Some((1.0, 100)));
        assert_eq!(rule.label(), "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:1/restart-avg:0.5:1.5/extrapolate:10:10/sparse");
        assert_eq!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:0.25:20{}", t)).unwrap().pace_hold, Some((0.25, 20)));
        assert!(full(&text).check().is_ok());
        for bad in [format!("pdcfr+/gainp:10:0.6/pace:0.1/pacehold:1{}", t), format!("pdcfr+/gainp:10:0.6/pacehold:1{}", t)] {
            assert!(full(&bad).check().is_err(), "{}", bad);
        }
        for spec in ["0", "-1", "x", "inf", "1:0", "1:x", "1:2:3"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        // a hold that never comes changes nothing
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.holds)
        };
        let (plain, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", t));
        let (never, holds) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:1000000{}", t));
        assert_eq!(holds, 0);
        assert!(plain.iter().zip(&never).all(|(a, b)| a.to_bits() == b.to_bits()));
        // one that comes early and often
        let mut solver = Solver::new(&game, full(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacehold:0.05:5{}", t)), 0);
        let mut held_steps = 0;
        for _ in 0..600 {
            let (holding, down, holds) = (solver.holding, solver.paced_down, solver.holds);
            solver.step();
            if holding {
                // nothing shrinks while it holds
                assert_eq!(solver.paced_down, down);
                held_steps += 1;
            }
            if solver.holds > holds {
                // taken back as it starts to hold
                assert!(solver.holding && solver.pace_factor.iter().all(|&f| f == 1.0));
            }
        }
        assert!(solver.holds > 0 && held_steps > 0 && solver.paced_down > 0 && solver.restarts > 0, "{} {} {}", solver.holds, held_steps, solver.paced_down);
    }

    /// A pace that waits: the label reads back, it needs a pace, a wait of one pass is the
    /// rule without it to the last bit, one longer than the run shrinks nothing, and a short
    /// one still shrinks
    #[test]
    fn pace_waited() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:10{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_wait, Some(10));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacewait:10{}", t)).check().is_err());
        for spec in ["0", "-1", "x", "1.5", ""] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.paced_down)
        };
        let (plain, down) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", t));
        let (one, one_down) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:1{}", t));
        assert!(down > 0 && one_down == down);
        assert!(plain.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()));
        let (_, never) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:1000{}", t));
        assert_eq!(never, 0);
        let (_, some) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:5{}", t));
        assert!(some > 0 && some < down, "{} {}", some, down);
    }

    /// The punishability signal (topic 11): the label reads back, it needs a pace and not
    /// /pacesig; with no value at any infoset the pace never acts and the run is the rule
    /// without the pace, to the last bit; with a value it shrinks exactly where C v / S is
    /// below LO, to LO or by RATE or down to the pass's regrets, and leaves infosets without
    /// a value alone
    #[test]
    fn pace_punishability() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacepun:2.5{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_pun, Some(2.5));
        assert_eq!(rule.label(), text);
        assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacepun:2{}", t)).check().is_err());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:2/pacepun:2{}", t)).check().is_err());
        for spec in ["0", "-1", "x", "", "inf"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1/pacepun:{}", spec)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let n = game.infosets();
        // no values: the rule without the pace, bit for bit
        let run = |text: &str, signal: Vec<f64>, steps: usize| {
            let mut solver = Solver::new(&game, full(text), 0);
            solver.pace_signal = signal;
            for _ in 0..steps {
                solver.step();
            }
            solver
        };
        let none = run(&text, vec![f64::NAN; n], 300);
        let plain = run(&format!("pdcfr+/gainp:10:0.6{}", t), vec![], 300);
        assert_eq!(none.paced_down, 0);
        assert!(none.regrets.iter().zip(&plain.regrets).all(|(a, b)| a.to_bits() == b.to_bits()));
        // a value at every other infoset: each pass, where C v / S < LO the sum is raised to
        // LO, or shrunk by RATE, or held at the pass's regrets; elsewhere and where there is
        // no value it is left alone
        let text = "pdcfr+/gainp:10:0.6/pace:0.4/pacepun:2";
        let (low, _, rate) = Rule::parse(text).unwrap().pace.unwrap();
        let signal: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.05 * (1 + i % 5) as f64 } else { f64::NAN }).collect();
        let mut solver = Solver::new(&game, full(text), 0);
        solver.pace_signal = signal.clone();
        let mut seen = [0u32; 4];
        for t in 1..=60 {
            solver.step();
            for i in 0..n {
                if solver.gain_count[i] < 2 {
                    continue;
                }
                let range = game.actions(i);
                let before = solver.pace_before[i];
                let after: f64 = solver.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
                if !(before > 0.0) || signal[i].is_nan() {
                    assert_eq!(after, before, "{} {}", t, i);
                    seen[3] += (before > 0.0) as u32;
                    continue;
                }
                let g = 2.0 * signal[i] / before;
                if g < low {
                    let size: f64 = solver.instant[range].iter().map(|r| r.abs()).sum();
                    let raised = 2.0 * signal[i] / after >= low * (1.0 - 1e-12);
                    let held = (after / before - rate).abs() <= 1e-12;
                    let floored = (after - size).abs() <= 1e-12 * size || (size >= before && after == before);
                    assert!(raised || held || floored, "{} {}: g {}, regrets {} to {}, the pass's {}", t, i, g, before, after, size);
                    seen[if raised { 0 } else if held { 1 } else { 2 }] += 1;
                } else {
                    assert_eq!(after, before, "{} {}", t, i);
                }
            }
        }
        assert!(seen[0] > 0 && seen[1] > 0 && seen[3] > 0, "{:?}", seen);
    }

    /// The pace's gate (topic 11 follow-up 2): the label reads back, it needs a pace and not
    /// /pacepun; with no infoset closed (no value, or values above 0) the run is UCF's to the
    /// last bit; with every infoset closed it is the rule without the pace, to the last bit;
    /// with every other infoset closed, the closed ones never get a factor (their product
    /// stays 1) and the pace still shrinks open ones
    #[test]
    fn pace_gated() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let ucf = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{}", t);
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegate{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert!(rule.pace_gate);
        assert_eq!(rule.label(), text);
        assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacegate{}", t)).check().is_err());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacepun:2/pacegate{}", t)).check().is_err());
        assert!(Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1/pacegate:1").is_err());
        let game = tree_of("leduc");
        let n = game.infosets();
        let run = |text: &str, signal: Vec<f64>| {
            let mut solver = Solver::new(&game, full(text), 0);
            solver.pace_signal = signal;
            for _ in 0..300 {
                solver.step();
            }
            solver
        };
        let same = |a: &Solver, b: &Solver| a.regrets.iter().zip(&b.regrets).all(|(x, y)| x.to_bits() == y.to_bits());
        let reference = run(&ucf, vec![]);
        assert!(reference.paced_down > 0 && reference.restarts > 0);
        // nothing closed: no value, or a value above 0, is paced as UCF paces it
        for signal in [vec![f64::NAN; n], (0..n).map(|i| if i % 2 == 0 { 1.0 } else { f64::NAN }).collect()] {
            let open = run(&text, signal);
            assert_eq!(open.paced_down, reference.paced_down);
            assert!(same(&open, &reference));
        }
        // everything closed: the rule without the pace
        let closed = run(&text, vec![0.0; n]);
        let plain = run(&format!("pdcfr+/gainp:10:0.6{}", t), vec![]);
        assert_eq!(closed.paced_down, 0);
        assert!(same(&closed, &plain));
        // every other infoset closed (0 or below): their products stay 1; the pace still acts
        // on the open ones
        let signal: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { -(i as f64) } else { 1.0 }).collect();
        let mut solver = Solver::new(&game, full(&text), 0);
        solver.pace_signal = signal.clone();
        let mut shrunk = 0;
        for _ in 0..300 {
            solver.step();
            for i in 0..n {
                if signal[i] <= 0.0 {
                    assert_eq!(solver.pace_factor[i], 1.0, "{}", i);
                } else if solver.pace_factor[i] < 1.0 {
                    shrunk += 1;
                }
            }
        }
        assert!(solver.paced_down > 0 && shrunk > 0, "{} {}", solver.paced_down, shrunk);
    }

    /// The pull (theory topic 54): the label reads back; it is refused under sampling, without a
    /// floor or a guess to replace, and with what else moves regrets or guesses; its regrets and
    /// their average are those of the formula; and each player passes with the shares of the
    /// regrets its last pass left
    #[test]
    fn pull_follows_its_formula() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in ["pdcfr+/pull:23", "pcfr+/pull:0.5", "pdcfr+/delay:3/sim/pull:23"] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(text).check().is_ok());
        }
        for text in ["dcfr/pull:23", "dcfr+/pull:23", "dcfr/predict/pull:23", "pdcfr+/guess:cur:1:0.5/pull:23", "pdcfr+/pull:23/restart-avg:0.5:1.5", "pdcfr+/pull:23/local", "pdcfr+/gain:10:0.3/pull:23"] {
            assert!(full(text).check().is_err(), "{}", text);
        }
        assert!(Algo::new(Rule::parse("pdcfr+/pull:23").unwrap(), Estimator::External, 1).check().is_err());
        for text in ["pdcfr+/pull:0", "pdcfr+/pull:-1", "pdcfr+/pull", "pdcfr+/pull:x", "pdcfr+/pull:inf"] {
            assert!(Rule::parse(text).is_err(), "{}", text);
        }
        let (game, c) = (tree_of("leduc"), 23.0);
        for text in ["pdcfr+/pull:23", "pdcfr+/sim/pull:23"] {
            let mut solver = Solver::new(&game, full(text), 0);
            let mut average = vec![0.0f64; game.num_actions()];
            let (mut before, mut after) = (vec![], vec![]);
            for t in 1..=300 {
                let old = solver.regrets.clone();
                solver.current_strategy(&mut before);
                solver.step();
                solver.current_strategy(&mut after);
                let x = (t as f64 - 1.0).powf(2.3);
                let d = if t == 1 { 1.0 } else { x / (x + 1.0) };
                let p = c / (t as f64 + 2.0 * c);
                for i in 0..game.infosets() {
                    // what `sigma` holds after an iteration: with /sim and for P2 the strategy
                    // it passed with, for P1 the one P2 has just passed against
                    let shares = if game.info_player[i] == 1 || solver.algo.rule.simultaneous { &before } else { &after };
                    for a in game.actions(i) {
                        let (r, u) = (d * old[a], d * average[a]);
                        let new = (r + solver.instant[a] - p * (r - u)).max(0.0);
                        average[a] = u + p * (new - u);
                        assert!((solver.regrets[a] - new).abs() <= 1e-12 * (1.0 + new), "{} {} {}", text, t, a);
                        assert!((solver.pulled[a] - average[a]).abs() <= 1e-12 * (1.0 + average[a]), "{} {} {}", text, t, a);
                        assert!((solver.sigma[a] - shares[a]).abs() <= 1e-12, "{} {} {}", text, t, a);
                    }
                }
            }
            // with /sim it is slow, about as slow as without a guess or a pull
            assert!(solver.algo.rule.simultaneous || exploitability(&game, &solver) < 5e-3, "{}", text);
        }
    }

    /// The guess's scale per infoset (topic 19): the label reads back, it needs prediction and
    /// the values to itself; the same value everywhere is `/guess:cur:1:SCALE` to the last bit,
    /// no value anywhere (or 1) the rule without the modifier; with values at every other infoset
    /// those get them and the others 1; and a gain holds the product, never raises it
    #[test]
    fn guess_scale_per_infoset() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for text in [format!("pdcfr+/guessat{}", t), format!("pdcfr+/guess:cur:1:0.5/guessat{}", t), String::from("pdcfr+/guessat")] {
            let rule = Rule::parse(&text).unwrap();
            assert!(rule.guess_at);
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(&text).check().is_ok());
        }
        assert!(full("dcfr/guessat").check().is_err());
        assert!(Algo::new(Rule::parse("pdcfr+/guessat").unwrap(), Estimator::External, 1).check().is_err());
        assert!(full(&format!("pdcfr+/guessat/gainp:10:0.6/pace:0.1:undo/pacegate{}", t)).check().is_err());
        assert!(Rule::parse("pdcfr+/guessat:0.5").is_err());
        let game = tree_of("leduc");
        let n = game.infosets();
        let run = |text: &str, signal: Vec<f64>| {
            let mut solver = Solver::new(&game, full(text), 0);
            solver.pace_signal = signal;
            for _ in 0..300 {
                solver.step();
            }
            solver
        };
        let same = |a: &Solver, b: &Solver| {
            a.restarts == b.restarts
                && a.regrets.iter().zip(&b.regrets).all(|(x, y)| x.to_bits() == y.to_bits())
                && a.strategy_sums.iter().zip(&b.strategy_sums).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        for base in ["pdcfr+", "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"] {
            let (head, tail) = base.split_at("pdcfr+".len());
            let at = format!("{}/guessat{}", head, tail);
            let plain = run(base, vec![]);
            for scale in [0.0, 0.5, 0.7] {
                let global = run(&format!("{}/guess:cur:1:{}{}", head, scale, tail), vec![]);
                assert!(same(&run(&at, vec![scale; n]), &global), "{} {}", base, scale);
                assert!(!same(&global, &plain), "{} {}", base, scale);
            }
            for signal in [vec![], vec![f64::NAN; n], vec![1.0; n]] {
                assert!(same(&run(&at, signal), &plain), "{}", base);
            }
            let signal: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { f64::NAN }).collect();
            let some = run(&at, signal);
            assert!((0..n).all(|i| some.guess_scale(i) == if i % 2 == 0 { 0.5 } else { 1.0 }));
            assert!(!same(&some, &plain));
        }
        // on top of the rule's own scale, and under a gain's hold
        let half = run("pdcfr+/guess:cur:1:0.5/guessat", vec![0.5; n]);
        assert!((0..n).all(|i| half.guess_scale(i) == 0.25));
        let held = run("pdcfr+/guessat/gainp:10:0.6", vec![0.5; n]);
        assert!((0..n).all(|i| held.guess_scale(i) <= 0.5) && (0..n).any(|i| held.guess_scale(i) < 0.5));
    }

    /// Regret sums held from an iteration on (topic 30): the label reads back, what it can't
    /// go with is refused; before its iteration, or with no value for any infoset, the run is
    /// the plain one to the last bit; from then on every named infoset with a positive regret
    /// has its given sum after every iteration, across restarts too, and the others keep
    /// their own; holding moves the sum, not the shares
    #[test]
    fn regret_sums_held() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for text in [format!("pdcfr+/sumat:50/gainp:10:0.6{}", t), String::from("pdcfr+/sumat:1"), String::from("plus/sumat:7")] {
            let rule = Rule::parse(&text).unwrap();
            assert!(rule.sum_at.is_some());
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(&text).check().is_ok());
        }
        for bad in ["cfr/sumat:5", "pdcfr+/sumat:5/gainp:10:0.6/pace:0.1", "pdcfr+/sumat:5/guessat", "pdcfr+/sumat:5/restart-avg:0.5:1.5/mass:2"] {
            assert!(full(bad).check().is_err(), "{}", bad);
        }
        assert!(Algo::new(Rule::parse("pdcfr+/sumat:5").unwrap(), Estimator::External, 1).check().is_err());
        for bad in ["pdcfr+/sumat", "pdcfr+/sumat:0", "pdcfr+/sumat:x"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        let game = tree_of("leduc");
        let n = game.infosets();
        let start = |text: &str, signal: Vec<f64>| {
            let mut solver = Solver::new(&game, full(text), 0);
            solver.pace_signal = signal;
            solver
        };
        let same = |a: &Solver, b: &Solver| {
            a.restarts == b.restarts
                && a.regrets.iter().zip(&b.regrets).all(|(x, y)| x.to_bits() == y.to_bits())
                && a.strategy_sums.iter().zip(&b.strategy_sums).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        let sum = |s: &Solver, i: usize| -> f64 { s.regrets[game.actions(i)].iter().sum() };
        for head in ["pdcfr+", "pdcfr+/gainp:10:0.6"] {
            let base = format!("{}{}", head, t);
            let held = format!("pdcfr+/sumat:100{}{}", &head["pdcfr+".len()..], t);
            let mut plain = start(&base, vec![]);
            for _ in 0..99 {
                plain.step();
            }
            // twice its sum after iteration 99 at every other infoset, nothing at the rest
            let target: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 2.0 * sum(&plain, i) } else { f64::NAN }).collect();
            let mut run = start(&held, target.clone());
            let mut none = start(&held, vec![f64::NAN; n]);
            for _ in 0..99 {
                run.step();
                none.step();
            }
            assert!(same(&run, &plain) && same(&none, &plain), "{}", base);
            let before = run.restarts;
            let mut free = 0;
            for _ in 0..400 {
                let last: Vec<f64> = (1..n).step_by(2).map(|i| sum(&run, i)).collect();
                run.step();
                none.step();
                plain.step();
                for i in (0..n).step_by(2) {
                    let now = sum(&run, i);
                    assert!(now == 0.0 || target[i] == 0.0 || (now / target[i] - 1.0).abs() < 1e-12, "{} {} {}", i, now, target[i]);
                }
                free += (1..n).step_by(2).zip(&last).filter(|&(i, &x)| sum(&run, i) != x).count();
            }
            assert!(run.restarts > before && free > 0);
            assert!(same(&none, &plain) && !same(&run, &plain), "{}", base);
        }
        let mut solver = start("pdcfr+/sumat:1", vec![3.0; n]);
        for _ in 0..20 {
            solver.step();
        }
        let shares: Vec<f64> = solver.regrets[game.actions(0)].iter().map(|r| r / sum(&solver, 0)).collect();
        solver.pace_signal[0] = 7.0;
        solver.hold_sum(0);
        assert!((sum(&solver, 0) - 7.0).abs() < 1e-12);
        assert!(solver.regrets[game.actions(0)].iter().zip(&shares).all(|(r, x)| (r / 7.0 - x).abs() < 1e-12));
    }

    /// A pace that starts late (topic 30): the label reads back and needs a pace; before its
    /// iteration the run is the one without a pace to the last bit, from iteration 1 it is
    /// the paced one, and once started it shrinks
    #[test]
    fn pace_from_an_iteration() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let paced = |from: &str| format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{}{}", from, t);
        let text = paced("/pacefrom:200");
        let rule = Rule::parse(&text).unwrap();
        assert_eq!((rule.pace_from, rule.label()), (Some(200), text.clone()));
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacefrom:200{}", t)).check().is_err());
        assert!(Rule::parse(&paced("/pacefrom:0")).is_err());
        let game = tree_of("leduc");
        let run = |text: &str, steps: usize| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..steps {
                solver.step();
            }
            solver
        };
        let same = |a: &Solver, b: &Solver| a.restarts == b.restarts && a.regrets.iter().zip(&b.regrets).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(&run(&text, 199), &run(&format!("pdcfr+/gainp:10:0.6{}", t), 199)));
        assert!(same(&run(&paced("/pacefrom:1"), 400), &run(&paced(""), 400)));
        let late = run(&text, 600);
        assert!(late.paced_down > 0 && !same(&late, &run(&paced(""), 600)));
    }

    /// The run after an iteration's passes and before its restart check, seen by `between`:
    /// `step`, taken apart
    fn step_apart<'g>(solver: &mut Solver<'g>, between: impl FnOnce(&Solver<'g>)) {
        let state = solver.renewal.take();
        solver.step();
        solver.renewal = state;
        between(solver);
        solver.renew();
    }

    /// Per infoset, the sum of its regrets
    fn regret_sums(solver: &Solver) -> Vec<f64> {
        (0..solver.game.infosets()).map(|i| solver.regrets[solver.game.actions(i)].iter().sum()).collect()
    }

    /// Whether two runs stand at the same state, to the last bit
    fn same_run(a: &Solver, b: &Solver) -> bool {
        let same = |x: &[f64], y: &[f64]| x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits());
        (a.steps, a.checks, a.restarts, a.resets, a.paced_down) == (b.steps, b.checks, b.restarts, b.resets, b.paced_down)
            && same(&a.regrets, &b.regrets)
            && same(&a.strategy_sums, &b.strategy_sums)
            && same(&a.instant, &b.instant)
            && same(&a.gain_k, &b.gain_k)
            && same(&a.pace_factor, &b.pace_factor)
    }

    /// UCF with modifiers after its gain and after its pace
    fn ucf_with(gain: &str, pace: &str) -> String {
        format!("pdcfr+/gainp:10:0.6{}/pace:0.1:undo/pacecap:100:0.001{}/restart-avg:0.5:1.5/extrapolate:10:10/sparse", gain, pace)
    }

    /// What changes the pace's undo (topic 20): the labels read back, and what the modifiers
    /// can't go with is refused, by name
    #[test]
    fn undo_modifiers_parse() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for spec in ["/undopeak", "/undoadd", "/undowin:0:inf", "/undowin:0:0", "/undowin:120:4000", "/undopeak/undowin:7:inf", "/undoadd/undowin:7:9"] {
            for text in [ucf_with("", spec), ucf_with("/fitmin:1e-13/fitskip", spec)] {
                let rule = Rule::parse(&text).unwrap();
                assert_eq!(rule.label(), text);
                assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
                assert!(full(&text).check().is_ok(), "{}", text);
            }
        }
        let rule = Rule::parse(&ucf_with("", "/undopeak/undowin:3:inf")).unwrap();
        assert_eq!((rule.undo_peak, rule.undo_add, rule.undo_win), (true, false, Some((3, u64::MAX))));
        // anywhere in the rule, and the label puts them after the pace
        let last = format!("{}/undoadd", ucf_with("", ""));
        assert_eq!(Rule::parse(&last).unwrap().label(), ucf_with("", "/undoadd"));
        for bad in ["/undopeak:1", "/undoadd:1", "/undowin", "/undowin:5", "/undowin:5:4", "/undowin:a:b", "/undowin:-1:4", "/undowin:inf:inf", "/undowin:1:2:3", "/undowin:0.5:2"] {
            assert!(Rule::parse(&ucf_with("", bad)).is_err(), "{}", bad);
        }
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for spec in ["/undopeak", "/undoadd", "/undowin:0:inf"] {
            // no pace, no undo, no restarts, sampling; then what would leave the undo out
            let mut refused = vec![
                format!("pdcfr+{}{}", spec, t),
                format!("pdcfr+/gainp:10:0.6{}{}", spec, t),
                format!("pdcfr+/gainp:10:0.6/pace:0.1{}{}", spec, t),
                format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", spec),
            ];
            for other in ["/observe", "/unit:1", "/unit:1:abs", "/rollback:2", "/pacehold:1"] {
                refused.push(format!("{}{}", ucf_with("", spec), other));
            }
            let other = if spec == "/undoadd" { "/undopeak" } else { "/undoadd/undopeak" };
            refused.push(ucf_with("", &format!("{}{}", spec, other)));
            let moves_sums = [
                "pdcfr+/gainp:10:0.6/pace:0.1:0.9:undo", "pdcfr+/gainp:10:0.6/pace:0.1:0.9:refund:undo", "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesym",
                "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:2:4:2", "pdcfr+/gainp:10:0.6:mass/pace:0.1:undo", "pdcfr+/gainp:10:0.6/pace:0.1:undo/chop:0.1",
                "pdcfr+/gainp:10:0.6/pace:0.1:undo/restart:0.1", "pdcfr+/gainp:10:0.6/pace:0.1:undo/mi",
            ];
            for head in moves_sums {
                let text = format!("{}{}{}", head, spec, t);
                assert!(full(&format!("{}{}", head, t)).check().is_ok(), "{}", head);
                if spec == "/undowin:0:inf" {
                    assert!(full(&text).check().is_ok(), "{}", text);
                } else {
                    refused.push(text);
                }
            }
            for scale in ["/rescale", "/mass:2"] {
                let text = format!("{}{}", ucf_with("", spec), scale);
                if spec == "/undowin:0:inf" {
                    assert!(full(&text).check().is_ok(), "{}", text);
                } else {
                    refused.push(text);
                }
            }
            for text in refused {
                let message = full(&text).check().unwrap_err();
                let name = spec.split(':').next().unwrap();
                assert!(message.contains(name), "{}: {}", text, message);
            }
            for estimator in [Estimator::External, Estimator::Outcome { epsilon: 0.6 }, Estimator::Chance] {
                assert!(Algo::new(Rule::parse(&ucf_with("", spec)).unwrap(), estimator, 1).check().is_err());
            }
        }
    }

    /// The undo's window (topic 20): open for the whole run it is the rule without it, to the
    /// last bit, for each kind of undo; never open, a restart leaves every sum as it was and
    /// still sets the products to 1; and [A, B) lifts at a restart after iteration A and not
    /// at one after iteration B, both as the event log counts them
    #[test]
    fn undo_window() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let duel = crate::lab::games::build("duel:seed=24", 1).unwrap();
        let leduc = tree_of("leduc");
        for (game, steps) in [(&duel, 5000), (&leduc, 400)] {
            for kind in ["", "/undopeak", "/undoadd"] {
                let mut plain = Solver::new(game, full(&ucf_with("", kind)), 0);
                let mut open = Solver::new(game, full(&ucf_with("", &format!("{}/undowin:0:inf", kind))), 0);
                for _ in 0..steps {
                    plain.step();
                    open.step();
                }
                assert!(plain.restarts > plain.resets && plain.paced_down > 0);
                assert!(same_run(&plain, &open), "{}", kind);
            }
        }
        // each restart that takes back a shrink: (its iteration, whether it lifted any sum)
        let restarts = |text: &str, steps: usize| -> Vec<(u64, bool)> {
            let mut solver = Solver::new(&duel, full(text), 0);
            solver.events = Some(vec![]);
            let mut whole = Solver::new(&duel, full(text), 0);
            let mut seen = vec![];
            for _ in 0..steps {
                let made = solver.restarts - solver.resets;
                let (mut before, mut factors) = (vec![], vec![]);
                step_apart(&mut solver, |s| (before, factors) = (regret_sums(s), s.pace_factor.clone()));
                whole.step();
                let after = regret_sums(&solver);
                if solver.restarts - solver.resets == made {
                    assert_eq!(before, after);
                    continue;
                }
                let event = solver.events.as_ref().unwrap().last().unwrap();
                assert!(matches!(event.kind, EventKind::Average | EventKind::Extrapolated));
                assert_eq!(event.step, solver.steps);
                assert!(solver.pace_factor.iter().all(|&f| f == 1.0));
                if factors.iter().any(|&f| f < 1.0) {
                    let lifted = before.iter().zip(&after).any(|(b, a)| *a > b * (1.0 + 1e-12));
                    if !lifted {
                        assert!(before.iter().zip(&after).all(|(b, a)| (a - b).abs() <= 1e-12 * b), "{} {}", text, event.step);
                    }
                    seen.push((event.step, lifted));
                }
            }
            assert!(same_run(&solver, &whole));
            seen
        };
        for kind in ["", "/undopeak", "/undoadd"] {
            let with = |window: String| ucf_with("", &format!("{}{}", kind, window));
            let never = restarts(&with(String::from("/undowin:0:0")), 5000);
            assert!(never.len() > 3 && never.iter().all(|&(_, lifted)| !lifted), "{:?}", never);
            // the first restart that lifts something once the window opens at it
            let mut found = false;
            for &(a, _) in &never {
                let from = restarts(&with(format!("/undowin:{}:inf", a)), 5000);
                let at = from.iter().position(|&(t, _)| t == a).unwrap();
                assert!(from[..at].iter().all(|&(_, lifted)| !lifted));
                let Some(&(b, true)) = from.get(at + 1) else { continue };
                if !from[at].1 {
                    continue;
                }
                let within = restarts(&with(format!("/undowin:{}:{}", a, b)), 5000);
                assert_eq!(within[..at], from[..at]);
                assert_eq!(within[at..at + 2], [(a, true), (b, false)], "{}", kind);
                assert!(within[at + 1..].iter().all(|&(_, lifted)| !lifted));
                found = true;
                break;
            }
            assert!(found, "{}", kind);
        }
        // by hand: every product at a half, at a restart outside the window
        let mut solver = Solver::new(&duel, full(&ucf_with("", "/undowin:0:0")), 0);
        solver.step();
        solver.pace_factor.fill(0.5);
        let (before, mut target) = (regret_sums(&solver), vec![]);
        solver.current_strategy(&mut target);
        solver.restart_from(&target, 1.0);
        assert!(regret_sums(&solver).iter().zip(&before).all(|(a, b)| (a - b).abs() <= 1e-12 * b));
        assert!(solver.pace_factor.iter().all(|&f| f == 1.0));
    }

    /// The undo to the peak and the undo by what was taken (topic 20), against books kept here
    /// from the regrets alone: before each iteration the regrets, discounted by hand, plus
    /// what the passes added, floored, give the sums before the pace; from these the peaks,
    /// the sums a run without the pace would have (the same increments, discounted alike), and
    /// the products. At every restart each sum ends where the books say, never above the peak
    /// with `/undopeak`
    #[test]
    fn undo_to_the_peak_and_by_the_amount() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let duel = crate::lab::games::build("duel:seed=24", 1).unwrap();
        let leduc = tree_of("leduc");
        for (kind, game, steps) in [("/undopeak", &duel, 5000), ("/undoadd", &duel, 5000), ("/undopeak", &leduc, 600), ("/undoadd", &leduc, 600)] {
            let (peak, big) = (kind == "/undopeak", steps == 600);
            let mut solver = Solver::new(game, full(&ucf_with("", kind)), 0);
            let n = game.infosets();
            let (mut peaks, mut without, mut taken, mut products) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![1.0f64; n]);
            // sums lifted in full, lifted in part, and lifted where the restart point has no
            // weight at the infoset
            let (mut whole, mut part, mut unreached) = (0, 0, 0);
            for t in 1..=steps {
                let old = solver.regrets.clone();
                let x = (t as f64 - 1.0).powf(2.3);
                let d = x / (x + 1.0);
                let made = solver.restarts - solver.resets;
                let (mut sums, mut guesses) = (vec![], vec![]);
                step_apart(&mut solver, |s| {
                    sums = regret_sums(s);
                    guesses = s.instant.clone();
                    for i in 0..n {
                        let (held, mut last) = (sums[i], 0.0);
                        let mut fresh = 0.0;
                        for a in game.actions(i) {
                            last += old[a];
                            fresh += (old[a] * d + s.instant[a]).max(0.0);
                        }
                        peaks[i] = peaks[i].max(fresh);
                        without[i] = without[i] * d + (fresh - last * d);
                        taken[i] = taken[i] * d + (fresh - held);
                        if held != fresh {
                            assert!(held < fresh * (1.0 + 1e-12), "the pace only shrinks");
                            products[i] *= held / fresh;
                        }
                        assert!((s.pace_factor[i] - products[i]).abs() <= 1e-9 * products[i], "{} {} {}", t, s.pace_factor[i], products[i]);
                        let (kept, own) = if peak { (s.undo_peaks[i], peaks[i]) } else { (s.undo_taken[i], taken[i]) };
                        assert!((kept - own).abs() <= 1e-9 * (own + held), "{} {} {}: {} {}", kind, t, i, kept, own);
                    }
                });
                let after = regret_sums(&solver);
                if solver.restarts - solver.resets == made {
                    assert_eq!(after, sums);
                    continue;
                }
                for i in 0..n {
                    let s = sums[i];
                    let most = 1.0 / products[i];
                    let lift = if s > 0.0 { (if peak { peaks[i] } else { without[i] } / s).min(most).max(1.0) } else { 1.0 };
                    assert!((after[i] - lift * s).abs() <= 1e-9 * after[i], "{} {} {}: {} {} {}", kind, t, i, after[i], lift, s);
                    assert!(after[i] >= s * (1.0 - 1e-12) && after[i] <= s * most * (1.0 + 1e-9));
                    if peak {
                        assert!(after[i] <= peaks[i] * (1.0 + 1e-12), "{} {}: {} {}", t, i, after[i], peaks[i]);
                    }
                    if most > 1.0 + 1e-6 && s > 0.0 {
                        if lift >= most * (1.0 - 1e-6) {
                            whole += 1;
                        } else if lift > 1.0 + 1e-6 {
                            part += 1;
                        }
                    }
                    let range = game.actions(i);
                    if lift > 1.0 + 1e-6 && guesses[range.clone()].iter().any(|&r| r != 0.0) && solver.instant[range.clone()] == guesses[range] {
                        // its guess is still there: the restart point had nothing here
                        unreached += 1;
                    }
                }
                (peaks, without) = (after.clone(), after);
                taken.fill(0.0);
                products.fill(1.0);
                assert!(solver.pace_factor.iter().all(|&f| f == 1.0) && solver.undo_taken.iter().all(|&x| x == 0.0));
            }
            // the bound binds on both games, and leduc has the other two
            assert!(solver.restarts - solver.resets > 3 && solver.paced_down > 0 && part > 3, "{}: {}", kind, part);
            assert!(!big || (whole > 0 && unreached > 0), "{}: {} {}", kind, whole, unreached);
        }
    }

    /// The bounded undos by hand (topic 20): one infoset's sum set to 10 with a product of 1/4,
    /// at a restart whose point has weight there and at one whose hasn't; and what was taken
    /// is discounted as the regrets are, over iterations skipped too, on local clocks as well
    #[test]
    fn undo_by_hand() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let game = tree_of("leduc");
        let start = |kind: &str| {
            let mut solver = Solver::new(&game, full(&ucf_with("", kind)), 0);
            for _ in 0..50 {
                solver.step();
            }
            solver
        };
        // (undopeak's peak or undoadd's taken, the sum after the restart)
        let cases = [
            ("/undopeak", 30.0, 30.0), ("/undopeak", 100.0, 40.0), ("/undopeak", 5.0, 10.0), ("/undopeak", 10.0, 10.0),
            ("/undoadd", 15.0, 25.0), ("/undoadd", 90.0, 40.0), ("/undoadd", 0.0, 10.0), ("/undoadd", 30.0, 40.0),
        ];
        for (kind, kept, want) in cases {
            for reached in [true, false] {
                for held in [10.0, 0.0] {
                    let mut solver = start(kind);
                    let mut target = vec![];
                    solver.current_strategy(&mut target);
                    let i = (0..game.infosets()).find(|&i| regret_sums(&solver)[i] > 0.0).unwrap();
                    let range = game.actions(i);
                    let scale = held / regret_sums(&solver)[i];
                    solver.scale_regrets(i, scale);
                    solver.pace_factor[i] = 0.25;
                    if kind == "/undopeak" { solver.undo_peaks[i] = kept } else { solver.undo_taken[i] = kept }
                    if !reached {
                        target[range.clone()].fill(0.0);
                    }
                    let old: Vec<f64> = solver.regrets[range.clone()].to_vec();
                    solver.restart_from(&target, 1.0);
                    let want = if held > 0.0 { want } else { 0.0 };
                    let now = regret_sums(&solver)[i];
                    assert!((now - want).abs() <= 1e-12 * want, "{} {} {}: {} {}", kind, kept, reached, now, want);
                    if !reached {
                        assert!(solver.regrets[range].iter().zip(&old).all(|(r, o)| (r - o * now / 10.0).abs() <= 1e-12 * now));
                    }
                    assert_eq!(solver.pace_factor[i], 1.0);
                    if kind == "/undopeak" {
                        assert_eq!(solver.undo_peaks[i], now);
                    } else {
                        assert_eq!(solver.undo_taken[i], 0.0);
                    }
                }
            }
        }
        for skipped in [1u64, 2, 7] {
            for local in ["", "/local"] {
                let mut solver = Solver::new(&game, full(&format!("{}{}", ucf_with("", "/undoadd"), local)), 0);
                for _ in 0..50 {
                    solver.step();
                }
                // as much taken as one of the regrets, so both stay the same number
                let a = (0..game.num_actions()).find(|&a| solver.regrets[a] > 0.0).unwrap();
                let i = (0..game.infosets()).find(|&i| game.actions(i).contains(&a)).unwrap();
                let was = solver.regrets[a];
                solver.undo_taken[i] = was;
                solver.catch_up(i, 50 + skipped);
                // a local clock counts the visit, not the iterations between
                let last = if local.is_empty() { 50 + skipped } else { 51 };
                let factor: f64 = (50..last).map(|s| (s as f64).powf(2.3)).map(|x| x / (x + 1.0)).product();
                assert_eq!(solver.undo_taken[i].to_bits(), solver.regrets[a].to_bits());
                assert!((solver.undo_taken[i] / was - factor).abs() < 1e-12 && factor < 1.0, "{} {}", skipped, local);
            }
        }
    }

    /// The per-pass fit of k with the books kept here, over `steps` iterations: a pass enters
    /// where the strategy moved by more than `least` and, with `skip`, isn't the first after a
    /// restart. Returns the passes that moved it by more than 1e-13 and at most 1e-9, the last
    /// iteration any k changed at, and the moving passes left out as a restart's
    fn follow_fit(game: &GameTree, text: &str, steps: u64, least: f64, skip: bool) -> (u64, u64, u64) {
        let mut solver = Solver::new(game, Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1), 0);
        solver.algo.check().unwrap();
        let n = game.infosets();
        let (mut fits, mut counts, mut after_restart) = (vec![0.0f64; n], vec![0u32; n], vec![false; n]);
        let (mut small, mut last, mut left_out) = (0, 0, 0);
        for t in 1..=steps {
            let (sigma, instant, k) = (solver.gain_sigma.clone(), solver.instant.clone(), solver.gain_k.clone());
            let made = solver.restarts - solver.resets;
            step_apart(&mut solver, |s| {
                for i in 0..n {
                    let (mut cross, mut square, mut tilt, mut total) = (0.0, 0.0, 0.0, 0.0);
                    for a in game.actions(i) {
                        let (dr, dx) = (s.instant[a] - instant[a], s.gain_sigma[a] - sigma[a]);
                        cross += dr * dx;
                        square += dx * dx;
                        tilt += 0.5 * (s.gain_sigma[a] + sigma[a]) * dx;
                        total += dr;
                    }
                    cross -= tilt * total;
                    small += (counts[i] > 0 && square.sqrt() > 1e-13 && square.sqrt() <= 1e-9) as u64;
                    let first = skip && std::mem::replace(&mut after_restart[i], false);
                    if counts[i] == 0 {
                        counts[i] = 1;
                    } else if square.sqrt() > least && first {
                        left_out += 1;
                        assert_eq!(s.gain_k[i].to_bits(), k[i].to_bits());
                    } else if square.sqrt() > least {
                        let pass = (-cross / square).max(0.0);
                        fits[i] += (pass - fits[i]) / counts[i].min(10) as f64;
                        counts[i] = (counts[i] + 1).min(11);
                    }
                    assert_eq!((s.gain_k[i].to_bits(), s.gain_count[i]), (fits[i].to_bits(), counts[i]), "{} at {}, infoset {}", text, t, i);
                }
            });
            if solver.gain_k.iter().zip(&k).any(|(a, b)| a.to_bits() != b.to_bits()) {
                last = t;
            }
            if solver.restarts - solver.resets > made {
                after_restart.fill(true);
            }
        }
        assert!(solver.restarts > solver.resets);
        (small, last, left_out)
    }

    /// The least move the fit reads (topic 20): the label reads back, it needs an unpooled
    /// gain; 1e-9 is the rule without it to the last bit; and where the plain fit stands still
    /// because the strategy moves less than 1e-9 a pass, a smaller one keeps fitting
    #[test]
    fn fit_least_move() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        // the cut-off on the squares is the plain rule's own number
        assert_eq!((1e-9f64 * 1e-9).to_bits(), 1e-18f64.to_bits());
        for text in ["pdcfr+/gain:10:0.5/fitmin:1e-13", "pdcfr+/gainp:10/fitmin:1e-9", "pdcfr+/gainp:10:0.6:mass/fitmin:2.5e-11", &ucf_with("/fitmin:1e-13", "")] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(text).check().is_ok(), "{}", text);
        }
        assert_eq!(Rule::parse("pdcfr+/gainp:10/fitmin:0.0000000000001").unwrap().fit_min, Some(1e-13));
        for bad in ["", ":0", ":-1e-13", ":2e-9", ":x", ":inf", ":nan", ":1e-13:2"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10/fitmin{}", bad)).is_err(), "{}", bad);
        }
        for spec in ["/fitmin:1e-13", "/fitskip"] {
            let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
            for text in [
                format!("pdcfr+{}{}", spec, t), format!("pdcfr+/gainp:10:0.6:pooled{}{}", spec, t),
                format!("pdcfr+/gainp:10:0.6{}/pace:0.1:undo/pacegrow:2:4:2/pacegrowtest:3:1.5:2{}", spec, t),
            ] {
                let message = full(&text).check().unwrap_err();
                assert!(message.contains(&spec[..7]), "{}: {}", text, message);
            }
            assert!(Algo::new(Rule::parse(&ucf_with(spec, "")).unwrap(), Estimator::External, 1).check().is_err());
        }
        let game = crate::lab::games::build("duel:seed=24", 1).unwrap();
        let (mut plain, mut same) = (Solver::new(&game, full(&ucf_with("", "")), 0), Solver::new(&game, full(&ucf_with("/fitmin:1e-9", "")), 0));
        for _ in 0..5000 {
            plain.step();
            same.step();
        }
        assert!(plain.paced_down > 0 && plain.restarts > 0 && same_run(&plain, &same));
        // kuhn, soon solved, and the duel, whose plain fits all stand still from iteration
        // 6,501 on while strategies still move
        for (game, steps, least, end) in [(&tree_of("kuhn"), 200, 100, 80), (&game, 16000, 1000, 16000)] {
            let (passed_over, still, _) = follow_fit(game, &ucf_with("", ""), steps, 1e-9, false);
            let (read, moving, _) = follow_fit(game, &ucf_with("/fitmin:1e-13", ""), steps, 1e-13, false);
            assert!(passed_over > least && read > least && still < end / 2 + 40 && moving >= end, "{} {} {} {}", passed_over, still, read, moving);
        }
    }

    /// The fit without the restarts' own moves (topic 20): the label reads back, it needs an
    /// unpooled gain and restarts; each infoset's first pass after a restart leaves its k and
    /// count alone, every other moving pass enters as before, and the pass after the skipped
    /// one is compared with it
    #[test]
    fn fit_skips_the_restarts_move() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in [String::from("pdcfr+/gain:10:0.5/fitskip/restart-avg:0.5"), ucf_with("/fitskip", ""), ucf_with("/fitmin:1e-13/fitskip", "/undopeak")] {
            let rule = Rule::parse(&text).unwrap();
            assert!(rule.fit_skip);
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(&text).check().is_ok());
        }
        assert!(Rule::parse("pdcfr+/gainp:10/fitskip:1/restart-avg:0.5").is_err());
        for bad in [String::from("pdcfr+/gainp:10:0.6/fitskip"), format!("{}/observe", ucf_with("/fitskip", ""))] {
            assert!(full(&bad).check().unwrap_err().contains("/fitskip"), "{}", bad);
        }
        let duel = crate::lab::games::build("duel:seed=24", 1).unwrap();
        let leduc = tree_of("leduc");
        for (game, steps) in [(&duel, 5000), (&leduc, 400)] {
            let (_, _, skipped) = follow_fit(game, &ucf_with("/fitskip", ""), steps, 1e-9, true);
            let (_, _, with_undo) = follow_fit(game, &ucf_with("/fitmin:1e-13/fitskip", "/undoadd"), steps, 1e-13, true);
            assert!(skipped > 5 && with_undo > 5, "{} {}", skipped, with_undo);
            // against the plain fit: the same run up to and with the first restart; then the
            // plain fit reads the restart's move and this one doesn't, and both keep the
            // strategy played, so the pass after is compared with this one
            let (mut plain, mut skip) = (Solver::new(game, full(&ucf_with("", "")), 0), Solver::new(game, full(&ucf_with("/fitskip", "")), 0));
            while plain.restarts == plain.resets {
                plain.step();
                skip.step();
                assert!(same_run(&plain, &skip) && plain.steps < steps);
            }
            let k = skip.gain_k.clone();
            let (sigma, count) = (skip.gain_sigma.clone(), skip.gain_count.clone());
            plain.step();
            skip.step();
            assert!(skip.gain_k == k && skip.gain_count == count && plain.gain_k != k);
            assert!(skip.gain_sigma != sigma && skip.gain_sigma == plain.gain_sigma);
            skip.step();
            assert!(skip.gain_k != k);
        }
    }

    /// The significance gate (topic 10): the label reads back and needs a pace with an
    /// unpooled gain; with Z next to 0 it is the pace without it, to the last bit; a large
    /// Z shrinks less often; the running k squared is never below k squared
    #[test]
    fn pace_significant() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:2{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_sig, Some(2.0));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacesig:2{}", t)).check().is_err());
        assert!(full(&format!("pdcfr+/gainp:10:0.6:pooled/pace:0.1:undo/pacesig:2{}", t)).check().is_err());
        for spec in ["0", "-1", "x", ""] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            if !solver.gain_k2.is_empty() {
                for i in 0..solver.gain_k.len() {
                    let k = solver.gain_k[i];
                    assert!(solver.gain_k2[i] >= k * k * (1.0 - 1e-12) - 1e-300, "{} {} {}", i, solver.gain_k2[i], k);
                    assert!(solver.gain_se(i).is_finite());
                }
            }
            (solver.regrets.clone(), solver.paced_down)
        };
        let (plain, down) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", t));
        let (tiny, tiny_down) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:1e-300{}", t));
        assert!(down > 0 && tiny_down == down);
        assert!(plain.iter().zip(&tiny).all(|(a, b)| a.to_bits() == b.to_bits()));
        let (_, two) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:2{}", t));
        let (_, huge) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacesig:1e6{}", t));
        assert!(huge <= two && two < down, "{} {} {}", huge, two, down);
    }

    /// Symmetric control (topic 14): the label reads back, it needs a pace; each pass's flip
    /// is the sign of the dot product of this pass's and the last's regret increments over
    /// the actions either played, recomputed here; after a pass that flipped no provisional
    /// shrink is pending; it never lifts a sum above where it stood without the pace; it
    /// takes shrinks back on this run; and where FREE frees every shrink it is the rule
    /// without it, to the last bit
    #[test]
    fn pace_symmetric() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:0.001/pacesym{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert!(rule.pace_sym);
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacesym{}", t)).check().is_err());
        assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacesym:1{}", t)).is_err());
        let game = tree_of("leduc");
        let n = game.infosets();
        let mut solver = Solver::new(&game, full(&text), 0);
        let (mut flips, mut steady) = (0, 0);
        for _ in 0..300 {
            let before = solver.gain_sigma.clone();
            let counted: Vec<u32> = solver.gain_count.clone();
            let restarts = solver.restarts;
            solver.step();
            for i in 0..n {
                let range = game.actions(i);
                if solver.restarts == restarts {
                    // (a restart drops the guess, and with it the pass's regrets this reads)
                    let dot: f64 = range.clone().filter(|&a| solver.gain_sigma[a] > 1e-9 || before[a] > 1e-9).map(|a| solver.instant[a] * solver.gain_before[a]).sum();
                    assert_eq!(solver.pace_flip[i], counted[i] > 0 && dot < 0.0, "{}", i);
                }
                if solver.pace_flip[i] {
                    flips += 1;
                    assert_eq!(solver.pace_pending[i], 1.0, "{}", i);
                } else {
                    steady += 1;
                }
                assert!(solver.pace_pending[i] > 0.0 && solver.pace_pending[i] <= 1.0);
                assert!(solver.pace_factor[i] <= 1.0 + 1e-12, "{}: {}", i, solver.pace_factor[i]);
            }
        }
        assert!(flips > 0 && steady > 0 && solver.paced_back > 0 && solver.paced_down > 0 && solver.restarts > 0,
                "{} {} {} {}", flips, steady, solver.paced_back, solver.paced_down);
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.paced_down, solver.paced_back)
        };
        let (plain, down, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:1{}", t));
        let (sym, sym_down, back) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:1/pacesym{}", t));
        assert!(down > 0 && sym_down == down && back == 0);
        assert!(plain.iter().zip(&sym).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// The response test for growth (topic 10's follow-up 1): the label reads back, bad specs
    /// are refused, it needs /pacegrow; with Q tiny every test undoes and with Q huge every
    /// test keeps; and `lab cycle --kick` scales one infoset's regrets and nothing else
    #[test]
    fn pace_grow_test() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let base = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:3";
        for (spec, want) in [("10:1.5:10", (10, 1.5, 10.0, false, false)), ("20:1.5:10:pooled", (20, 1.5, 10.0, true, false)),
                             ("20:1.5:10:double", (20, 1.5, 10.0, false, true)), ("20:1.5:0.5:pooled:double", (20, 1.5, 0.5, true, true))] {
            let text = format!("{}/pacegrowtest:{}{}", base, spec, t);
            let rule = Rule::parse(&text).unwrap();
            assert_eq!(rule.pace_grow_test, Some(want), "{}", spec);
            assert_eq!(rule.label(), text);
            assert!(full(&text).check().is_ok());
        }
        for spec in ["0:1.5:10", "10:0:10", "10:1.5:-1", "10:1.5", "10:1.5:10:x", "10:1.5:10:double:pooled", "10:1.5:10:pooled:pooled", "x:1.5:10"] {
            assert!(Rule::parse(&format!("{}/pacegrowtest:{}{}", base, spec, t)).is_err(), "{}", spec);
        }
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrowtest:10:1.5:10{}", t)).check().is_err());
        let game = tree_of("leduc");
        // Q tiny: every test with a moving pass undoes; Q huge: every test keeps
        for (q, pooled, double) in [(1e-9, false, false), (1e-9, true, true), (1e9, false, false), (1e9, true, false)] {
            let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:2:4:2:8/pacegrowtest:3:{}:2{}{}{}",
                q, if pooled { ":pooled" } else { "" }, if double { ":double" } else { "" }, t);
            let mut solver = Solver::new(&game, full(&text), 0);
            for _ in 0..400 {
                solver.step();
                for i in 0..game.infosets() {
                    let grown = solver.pace_grown[i];
                    assert!([1.0, 2.0, 4.0, 8.0].contains(&grown), "{} {}: {}", text, i, grown);
                    let test = &solver.grow_test[i];
                    assert!(!test.pending || test.age <= 12, "{} {}", text, i);
                }
            }
            assert!(solver.paced_grown > 0, "{}", text);
            if q < 1.0 {
                assert!(solver.grow_undone > 0, "{}", text);
            } else {
                assert!(solver.grow_kept > 0 && solver.grow_undone == 0, "{}", text);
            }
            if double {
                assert!(solver.grow_test.iter().any(|x| x.block > 2.0), "{}", text);
            }
        }
        // the kick of `lab cycle`: the sum alone
        let mut solver = Solver::new(&game, full(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", t)), 0);
        for _ in 0..50 {
            solver.step();
        }
        let i = (0..game.infosets()).find(|&i| game.actions(i).any(|a| solver.regrets[a] > 0.0)).unwrap();
        let before = solver.regrets.clone();
        solver.scale_regrets(i, 0.5);
        for a in 0..before.len() {
            let want = if game.actions(i).contains(&a) { before[a] * 0.5 } else { before[a] };
            assert_eq!(solver.regrets[a].to_bits(), want.to_bits());
        }
    }

    /// Experiment B's coin in place of the response test: the label reads back, bad specs are
    /// refused, it needs /pacegrowtest; with P = 1 it is the test that always keeps (Q huge),
    /// to the last bit, and with P = 0 it undoes every growth it decides; the same seed gives
    /// the same run and another seed another; its keep share is near P, and `:own` takes the
    /// infosets' own values; the counts per infoset add up
    #[test]
    fn pace_grow_coin() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let ucf = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001";
        let gt = "/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double";
        for (spec, want) in [("0.7:1", (0.7, 1, false)), ("0.6532:5", (0.6532, 5, false)), ("1:0:own", (1.0, 0, true))] {
            let text = format!("{}{}/pacegrowcoin:{}{}", ucf, gt, spec, t);
            let rule = Rule::parse(&text).unwrap();
            assert_eq!(rule.pace_grow_coin, Some(want), "{}", spec);
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(&text).check().is_ok());
        }
        for spec in ["0.7", "1.1:1", "-0.1:1", "0.7:-1", "0.7:1.5", "0.7:1:x", "0.7:1:own:own", "x:1"] {
            assert!(Rule::parse(&format!("{}{}/pacegrowcoin:{}{}", ucf, gt, spec, t)).is_err(), "{}", spec);
        }
        assert!(full(&format!("{}/pacegrow:8:10:4/pacegrowcoin:0.7:1{}", ucf, t)).check().is_err());
        assert!(full(&format!("{}{}/pacegrowcoin:0.7:1:own/pacegate{}", ucf, gt, t)).check().is_err());
        // the coin: in [0, 1), and close to uniform over infosets and counts
        let draws: Vec<f64> = (0..200).flat_map(|i| (0..50).map(move |n| grow_coin(3, i, n))).collect();
        assert!(draws.iter().all(|u| (0.0..1.0).contains(u)));
        for p in [0.1, 0.5, 0.7] {
            let share = draws.iter().filter(|&&u| u < p).count() as f64 / draws.len() as f64;
            assert!((share - p).abs() < 0.02, "{} {}", p, share);
        }
        let game = tree_of("leduc");
        let base = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:2:4:2:8/pacegrowtest:3:Q:2:pooled{}", t);
        let run = |text: &str, signal: Vec<f64>| {
            let mut solver = Solver::new(&game, full(text), 0);
            solver.pace_signal = signal;
            for _ in 0..600 {
                solver.step();
            }
            let mut sums = [0u64; 5];
            for i in 0..game.infosets() {
                let (n, _) = solver.growth_counts(i);
                let pending = solver.grow_test[i].pending as u32;
                assert_eq!(n[0], n[1] + n[2] + n[4] + pending, "{} {}", text, i);
                assert!(n[3] <= n[1] + n[2]);
                for (s, x) in sums.iter_mut().zip(n) {
                    *s += x as u64;
                }
            }
            assert_eq!([sums[0], sums[1], sums[2]], [solver.paced_grown, solver.grow_kept, solver.grow_undone]);
            (solver.regrets.iter().map(|r| r.to_bits()).collect::<Vec<u64>>(), sums)
        };
        let coin = |spec: &str| base.replace(":Q:", ":1.5:").replace("/restart-avg", &format!("/pacegrowcoin:{}/restart-avg", spec));
        let (keeps, sums) = run(&base.replace(":Q:", ":1e300:"), vec![]);
        assert!(sums[1] > 0 && sums[2] == 0);
        assert!(run(&coin("1:7"), vec![]).0 == keeps);
        assert!(run(&coin("0:7:own"), vec![1.0; game.infosets()]).0 == keeps);
        let (_, none) = run(&coin("0:7"), vec![]);
        assert!(none[1] == 0 && none[2] > 0);
        let (one, sums) = run(&coin("0.6:1"), vec![]);
        assert!(run(&coin("0.6:1"), vec![]).0 == one);
        assert!(run(&coin("0.6:2"), vec![]).0 != one);
        assert!(run(&coin("0.6:1:own"), vec![f64::NAN; game.infosets()]).0 == one);
        let decided = (sums[1] + sums[2]) as f64;
        let share = sums[1] as f64 / decided;
        assert!(decided >= 200.0 && (share - 0.6).abs() < 4.0 * (0.24 / decided).sqrt(), "{} of {}", share, decided);
    }

    /// Growth that starts late (topic 21): the label reads back, bad specs are refused, it
    /// needs /pacegrow; with N beyond the run's length the run is the one without /pacegrow to
    /// the last bit, and with N = 1 the one without /pacegrowfrom; with N in the middle the
    /// first N iterations start no growth and stay the run without /pacegrow to the last bit,
    /// and iteration N + 1 grows
    #[test]
    fn pace_grow_from() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for grow in ["/pacegrow:8:10:4", "/pacegrow:2:4:1.5:3/pacegrowoff", "/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double",
                     "/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double/pacegrowcoin:0.7:1"] {
            for n in [1, 200, u64::MAX] {
                let text = ucf_with("", &format!("{}/pacegrowfrom:{}", grow, n));
                let rule = Rule::parse(&text).unwrap();
                assert_eq!(rule.pace_grow_from, Some(n));
                assert_eq!(rule.label(), text);
                assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
                assert!(full(&text).check().is_ok());
            }
        }
        for bad in ["", ":", ":0", ":-1", ":1.5", ":x", ":inf", ":5:6"] {
            assert!(Rule::parse(&ucf_with("", &format!("/pacegrow:8:10:4/pacegrowfrom{}", bad))).is_err(), "{}", bad);
        }
        let message = full(&ucf_with("", "/pacegrowfrom:200")).check().unwrap_err();
        assert!(message.contains("needs /pacegrow"), "{}", message);
        let game = tree_of("leduc");
        let run = |text: &str, steps: usize| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..steps {
                solver.step();
            }
            solver
        };
        // `same_run`, and what the two answer with
        let same = |a: &Solver, b: &Solver| {
            let (mut x, mut y) = (vec![], vec![]);
            a.average_strategy(&mut x);
            b.average_strategy(&mut y);
            x.extend_from_slice(a.restart_point().unwrap_or_default());
            y.extend_from_slice(b.restart_point().unwrap_or_default());
            same_run(a, b) && x.len() == y.len() && x.iter().zip(&y).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        let (n, end) = (150, 400);
        let plain = run(&ucf_with("", ""), end);
        assert!(plain.restarts > 0 && plain.paced_down > 0);
        for grow in ["/pacegrow:2:4:2:8", "/pacegrow:2:4:2:8/pacegrowtest:3:1.5:2:pooled", "/pacegrow:2:4:2:8/pacegrowtest:3:1.5:2:pooled/pacegrowcoin:1:1"] {
            let always = run(&ucf_with("", grow), end);
            assert!(run(&ucf_with("", grow), n).paced_grown > 0 && !same(&always, &plain), "{}", grow);
            let never = run(&ucf_with("", &format!("{}/pacegrowfrom:{}", grow, end)), end);
            assert!(never.paced_grown == 0 && same(&never, &plain), "{}", grow);
            // no fit yet in iteration 1, so nothing could grow there anyway
            let first = run(&ucf_with("", &format!("{}/pacegrowfrom:1", grow)), end);
            assert!(first.paced_grown == always.paced_grown && same(&first, &always), "{}", grow);
            let mut late = Solver::new(&game, full(&ucf_with("", &format!("{}/pacegrowfrom:{}", grow, n))), 0);
            for _ in 0..n {
                late.step();
                assert_eq!(late.paced_grown, 0, "{} after {}", grow, late.steps);
            }
            assert!(same(&late, &run(&ucf_with("", ""), n)), "{}", grow);
            late.step();
            assert!(late.paced_grown > 0, "{}: the history is there, so iteration N + 1 grows", grow);
            for _ in n + 1..end {
                late.step();
            }
            assert!(!same(&late, &plain) && !same(&late, &always), "{}", grow);
        }
    }

    /// Kesten-style growth (topic 14): the label reads back, bad specs are refused, it needs
    /// a pace; it grows on this run, never past MAX since the last restart, and with MAX = F
    /// at most once between restarts; with M above any run of flips it is the rule without
    /// it, to the last bit
    #[test]
    fn pace_grown() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_grow, Some((8, 10, 1.5, 100.0)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        let capped = Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:2:4:1.5:3{}", t)).unwrap();
        assert_eq!(capped.pace_grow, Some((2, 4, 1.5, 3.0)));
        assert_eq!(Rule::parse(&capped.label()).unwrap(), capped);
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pacegrow:8:10:1.5{}", t)).check().is_err());
        for spec in ["0:10:1.5", "11:10:1.5", "8:65:1.5", "8:10:1", "8:10:0.5", "8:10:1.5:1.2", "8:10", "8:10:1.5:3:3", "x:10:1.5"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        for (spec, max) in [("2:4:1.5:3", 3.0), ("1:1:2:2", 2.0)] {
            let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:{}{}", spec, t);
            let mut solver = Solver::new(&game, full(&text), 0);
            for _ in 0..300 {
                solver.step();
                for i in 0..game.infosets() {
                    let grown = solver.pace_grown[i];
                    assert!(grown >= 1.0 && grown <= max * (1.0 + 1e-12), "{} {}: {}", spec, i, grown);
                    if max == 2.0 {
                        assert!(grown == 1.0 || grown == 2.0, "{} {}: {}", spec, i, grown);
                    }
                }
            }
            assert!(solver.paced_grown > 0 && solver.restarts > 0, "{}", spec);
        }
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.paced_grown)
        };
        let (plain, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo{}", t));
        // 64 flips in a row: no infoset in this run flips every pass for 64 passes after a growth-free start
        let (never, grown) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:64:64:1.5{}", t));
        if grown == 0 {
            assert!(plain.iter().zip(&never).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// FREE from history (topic 14): the label reads back, it needs a cap; a T no k reaches is
    /// the cap alone and a T every k (or, with `:g`, every crawling g) stays below is the
    /// uncapped pace, to the last bit; in between it frees some shrinks the cap would hold
    #[test]
    fn pace_free_from_history() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:0.001:20{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_free_history, Some((0.001, 20, false)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        let on_g = Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:0.001:20:g{}", t)).unwrap();
        assert_eq!(on_g.pace_free_history, Some((0.001, 20, true)));
        assert_eq!(Rule::parse(&on_g.label()).unwrap(), on_g);
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacefreeh:0.001:20{}", t)).check().is_err());
        for spec in ["0:20", "-1:20", "0.001:0", "0.001", "0.001:20:k", "0.001:20:g:g", "x:20"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.pace_factor.clone())
        };
        let (cap, cap_factors) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4{}", t));
        let (open, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo{}", t));
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(!same(&cap, &open));
        assert!(same(&cap, &run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:1e-300:1{}", t)).0));
        assert!(same(&open, &run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:1e300:1{}", t)).0));
        assert!(same(&open, &run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeh:0.4:1:g{}", t)).0));
        assert!(cap_factors.iter().all(|&f| f * 4.0 >= 1.0 - 1e-12));
    }

    /// The hand exemption (topic 14): the label reads back, it needs a cap; a band no g is in
    /// is the cap alone, to the last bit; a band holding every g exempts the infosets the
    /// pass after STEP reaches, and their products may fall below 1/CAP while the others'
    /// may not
    #[test]
    fn pace_exempted() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:0.001/paceexempt:7000:0.1:0.2{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_exempt, Some((7000, 0.1, 0.2)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/paceexempt:7000:0.1:0.2{}", t)).check().is_err());
        for spec in ["7000:0.2:0.1", "7000:0.1", "x:0.1:0.2", "-1:0.1:0.2"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/paceexempt:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            let mut below = [0usize; 2];
            for _ in 0..300 {
                solver.step();
                for i in 0..game.infosets() {
                    if solver.pace_factor[i] * 4.0 < 1.0 - 1e-12 {
                        let exempt = !solver.pace_exempt_state.is_empty() && solver.pace_exempt_state[i] == 1;
                        below[exempt as usize] += 1;
                    }
                }
            }
            (solver.regrets.clone(), solver.pace_exempt_state.clone(), below)
        };
        let (cap, _, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4{}", t));
        let (none, state, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/paceexempt:50:-2:-1{}", t));
        assert!(cap.iter().zip(&none).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(state.iter().all(|&s| s == 2));
        let (_, state, below) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/paceexempt:50:0:1e300{}", t));
        assert!(state.iter().any(|&s| s == 1) && state.iter().all(|&s| s != 0));
        assert_eq!(below[0], 0);
        assert!(below[1] > 0, "{:?}", below);
    }

    /// A capped pace: the label reads back, it needs a pace, and over a run with restarts no
    /// infoset's product of pace factors falls below 1/CAP
    #[test]
    fn pace_capped() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let text = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let rule = Rule::parse(text).unwrap();
        assert_eq!(rule.pace_cap, Some(100.0));
        assert_eq!(rule.label(), text);
        assert!(full(text).check().is_ok());
        assert!(full("pdcfr+/gainp:10:0.6/pacecap:100").check().is_err());
        for spec in ["0.5", "0", "-1", "x", "inf"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10/pace:0.1/pacecap:{}", spec)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        for (text, cap) in [(text, 100.0), ("pdcfr+/gainp:10:0.6/pace:0.4/pacecap:4", 4.0)] {
            let mut solver = Solver::new(&game, full(text), 0);
            let mut held = 0;
            for _ in 0..300 {
                solver.step();
                for i in 0..game.infosets() {
                    let f = solver.pace_factor[i];
                    assert!(f * cap >= 1.0 - 1e-12, "{} {}: {}", text, i, f);
                    held += ((f * cap - 1.0).abs() <= 1e-12) as usize;
                }
            }
            assert!(solver.paced_down > 0, "{}", text);
            if cap == 4.0 {
                // a cap this low binds
                assert!(held > 0, "{}", text);
            }
        }
    }

    /// A cap with FREE: the label reads back, FREE must be above 0, a FREE at LO or above
    /// is the rule without the cap and a FREE no g reaches is the cap alone, to the last bit
    #[test]
    fn pace_capped_free() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:0.001{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!((rule.pace_cap, rule.pace_cap_free), (Some(4.0), Some(0.001)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        for spec in ["4:0", "4:-1", "4:x", "4:inf", "4:", "0.5:0.1", "4:0.1:1"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.paced_down)
        };
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let (plain, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo{}", t));
        let (capped, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4{}", t));
        let (open, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:0.4{}", t));
        let (closed, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:1e-300{}", t));
        // a cap this low binds, so the three runs differ
        assert!(!same(&plain, &capped));
        assert!(same(&plain, &open));
        assert!(same(&capped, &closed));
    }

    /// A refunded pace: labels read back (refund before undo), it needs HI, and over a run
    /// no infoset's product of pace factors goes above 1, while one with g above HI after its
    /// pass has had all of its shrinking given back
    #[test]
    fn pace_refund() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let restarts = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        for text in ["pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund".to_string(), format!("pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund:undo{}", restarts)] {
            let rule = Rule::parse(&text).unwrap();
            assert!(rule.pace_refund);
            assert_eq!(rule.label(), text);
            assert!(full(&text).check().is_ok(), "{}", text);
        }
        let either = Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:0.4:undo:refund{}", restarts)).unwrap();
        assert!(either.pace_refund && either.pace_undo);
        assert!(either.label().contains("/pace:0.1:0.4:refund:undo"));
        for spec in ["0.1:refund", "0.1:0:0.5:refund", "0.1:0.4:refund:refund", "0.1:0.4:undo:undo", "refund"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10/pace:{}", spec)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        for text in ["pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund".to_string(), format!("pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund:undo{}", restarts)] {
            let high = Rule::parse(&text).unwrap().pace.unwrap().1.unwrap();
            let mut solver = Solver::new(&game, full(&text), 0);
            let mut lifted_back = 0;
            for t in 1..=300 {
                solver.step();
                for i in 0..game.infosets() {
                    let factor = solver.pace_factor[i];
                    assert!(factor > 0.0 && factor <= 1.0, "{} {} {}: product {}", text, t, i, factor);
                    let total: f64 = solver.regrets[game.actions(i)].iter().map(|r| r.max(0.0)).sum();
                    if solver.gain_count[i] >= 2 && total > 0.0 && solver.gain_k[i] / total > high * (1.0 + 1e-12) {
                        assert_eq!(factor, 1.0, "{} {} {}", text, t, i);
                        lifted_back += 1;
                    }
                }
            }
            assert!(solver.paced_down > 0 && solver.paced_up > 0, "{}: {} {}", text, solver.paced_down, solver.paced_up);
            assert!(lifted_back > 0, "{}", text);
        }
        // without undo a restart leaves the product alone
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund{}", restarts);
        let mut solver = Solver::new(&game, full(&text), 0);
        for _ in 0..100 {
            solver.step();
        }
        solver.pace_factor.fill(0.5);
        let mut target = vec![];
        solver.current_strategy(&mut target);
        solver.restart_from(&target, 1.0);
        assert!(solver.pace_factor.iter().all(|&f| f == 0.5));
    }

    /// The pace does what it says: after every iteration each infoset with a fitted gain has
    /// g at least LO, unless its last pass shrank its regrets by RATE, the most one pass may,
    /// or down to the regrets the pass added; with HI, g is at most HI; and an infoset in
    /// between is left alone. Labels read back, and what doesn't fit is refused.
    #[test]
    fn pace() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for text in [
            "pdcfr+/gainp:10:0.6/pace:0.4",
            "pdcfr+/gainp:10:0.6/pace:0.4:2",
            "pdcfr+/gain:10:0.3/pace:0.1:1:0.8",
            "pdcfr+/gain:10/pace:0.4:0:0.8",
            "pdcfr+/gainp:10/pace:0:2",
            "pdcfr+/gain:10:0.3:mass/pace:0.1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse",
        ] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(full(text).check().is_ok(), "{}", text);
        }
        // defaults are left out of the label, and it puts the pace after the gain
        assert_eq!(Rule::parse("pdcfr+/gain:10/pace:0.4").unwrap().pace, Some((0.4, None, 0.5)));
        assert_eq!(Rule::parse("pdcfr+/gain:10/pace:0.4:0:0.5").unwrap().label(), "pdcfr+/gain:10/pace:0.4");
        assert_eq!(Rule::parse("pdcfr+/gain:10/pace:0.4:2:0.5").unwrap().label(), "pdcfr+/gain:10/pace:0.4:2");
        assert_eq!(Rule::parse("pdcfr+/pace:0.4/gain:10").unwrap().label(), "pdcfr+/gain:10/pace:0.4");
        for spec in ["0", "0:0", "0:0:0.8", "-0.1", "0.4:0.4", "0.4:0.2", "0.4:-1", "0.4:2:0", "0.4:2:1", "0.4:2:1.5", "0.4:2:0.5:1", "x", "0.4:", "inf", "0.4:inf"] {
            assert!(Rule::parse(&format!("pdcfr+/gain:10/pace:{}", spec)).is_err(), "{}", spec);
        }
        // it needs the gain's g, and goes only where the gain does
        assert!(full("pdcfr+/pace:0.4").check().is_err());
        assert!(full("pdcfr+/restart-avg:0.5/pace:0.4:2").check().is_err());
        assert!(full("dcfr+/gain:10/pace:0.4").check().is_err());
        assert!(Algo::new(Rule::parse("pdcfr+/gain:10/pace:0.4").unwrap(), Estimator::External, 1).check().is_err());
        let game = tree_of("leduc");
        // how often an infoset below LO was raised to it, held to RATE or held at the
        // regrets its pass added, and how often one above HI was brought down to it
        let mut seen = [0u32; 4];
        for text in ["pdcfr+/gainp:10:0.6/pace:0.4:2", "pdcfr+/gain:10:0.3/pace:0.1:1:0.8"] {
            let (low, high, rate) = Rule::parse(text).unwrap().pace.unwrap();
            let mut solver = Solver::new(&game, full(text), 0);
            for t in 1..=60 {
                solver.step();
                for i in 0..game.infosets() {
                    if solver.gain_count[i] < 2 {
                        continue;
                    }
                    let range = game.actions(i);
                    let k = solver.gain_k[i];
                    let before = solver.pace_before[i];
                    let after: f64 = solver.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
                    if !(before > 0.0 && k > 0.0) {
                        // no gain to set a pace by
                        assert_eq!(after, before, "{} {} {}", text, t, i);
                        continue;
                    }
                    let (g, now) = (k / before, k / after);
                    if let Some(high) = high {
                        assert!(now <= high * (1.0 + 1e-12), "{} {} {}: g {} above {}", text, t, i, now, high);
                    }
                    if high.is_some_and(|h| g > h) {
                        seen[3] += 1;
                    } else if g < low {
                        let size: f64 = solver.instant[range].iter().map(|r| r.abs()).sum();
                        let raised = now >= low * (1.0 - 1e-12);
                        let held = (after / before - rate).abs() <= 1e-12;
                        let floored = (after - size).abs() <= 1e-12 * size || (size >= before && after == before);
                        assert!(raised || held || floored, "{} {} {}: g {} to {}, regrets {} to {}, the pass's {}", text, t, i, g, now, before, after, size);
                        seen[if raised { 0 } else if held { 1 } else { 2 }] += 1;
                    } else {
                        assert_eq!(after, before, "{} {} {}", text, t, i);
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n > 0), "{:?}", seen);
    }

    /// E12's trend restart follows `duel:seed=53`'s drift to the floor, where the restart
    /// rule alone sits at 6e-8; labels read back, and it is refused without exact checks
    #[test]
    fn trend() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let text = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/trend";
        assert_eq!(Rule::parse(text).unwrap().label(), text);
        assert!(full(text).check().is_ok());
        assert!(full("pdcfr+/trend").check().is_err());
        assert!(full("pdcfr+/restart-avg:0.5/trend/trigger:bound").check().is_err());
        let game = crate::lab::games::build("duel:seed=53", 1).unwrap();
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..3000 {
                solver.step();
            }
            let mut last = vec![0.0; game.num_actions()];
            solver.current_strategy(&mut last);
            let mut evaluator = Evaluator::new(&game);
            let mut nash_conv = |sigma: &[f64]| evaluator.best_response(0, sigma) + evaluator.best_response(1, sigma);
            let mut average = vec![];
            solver.average_strategy(&mut average);
            let mut best = nash_conv(&last).min(nash_conv(&average));
            if let Some(point) = solver.restart_point() {
                best = best.min(nash_conv(point));
            }
            best
        };
        let (plain, trend) = (run("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"), run(text));
        assert!(plain > 1e-8 && trend < 1e-12, "{} {}", plain, trend);
    }

    /// The crate's full-width solver has prediction (scaled too) and restarts: the same runs
    /// as the lab's rules, check for check, and with a pace shrink for shrink, undone at
    /// restarts too, and capped, with FREE too; and with the gain's lift and pooled fit,
    /// lift for lift
    #[test]
    fn full_width_s_prediction_and_restarts_match() {
        use crate::full_width::Restarts;
        let game = tree_of("leduc");
        let restarts = |sparse| Restarts { share: 0.5, growth: 1.5, snapshots: 10, spacing: 10, sparse };
        let cases = [
            ("pcfr+", RegretConfig::predictive_plus(), None),
            ("pdcfr+", RegretConfig::predictive_discounted_plus(), None),
            ("pcfr+/restart-avg:0.5:1.5", RegretConfig::predictive_plus(), Some(Restarts { snapshots: 0, ..restarts(false) })),
            ("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10", RegretConfig::predictive_discounted_plus(), Some(restarts(false))),
            ("pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_plus(), Some(restarts(true))),
            ("plus/restart-avg:0.5:1.5/extrapolate:10:10", RegretConfig::plus(), Some(restarts(false))),
            ("pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/guess:cur:1:0.5", RegretConfig::predictive_discounted_plus(), None),
            ("pcfr+/guess:cur:1:0.3/restart-avg:0.5:1.5", RegretConfig::predictive_plus(), Some(Restarts { snapshots: 0, ..restarts(false) })),
            ("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/warmup:50", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/switch:0.25:1:10", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/warmup:20/switch:0:2:20", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/trend", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/sparse/trend", RegretConfig::predictive_discounted_plus(), Some(Restarts { snapshots: 0, ..restarts(true) })),
            ("pdcfr+/gain:10:0.3/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gain:3:0.5", RegretConfig::predictive_discounted_plus(), None),
            ("pdcfr+/gainp:10:0.8/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pcfr+/guess:cur:1:0.5/gain:10:0.3/restart-avg:0.5:1.5/extrapolate:10:10/sparse/switch:0.25:1:10", RegretConfig::predictive_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4:2", RegretConfig::predictive_discounted_plus(), None),
            ("pdcfr+/gain:10:0.3/pace:0.1:1:0.8/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            // E17's undo: the two pace cases with restarts again, each restart taking back
            // what the pace did since the last
            ("pdcfr+/gainp:10:0.6/pace:0.4:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gain:10:0.3/pace:0.1:1:0.8:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            // E18's lift and pooled fit: PMU (with its run without the undo), the pooled fit
            // alone without restarts and with them (each restart's pass left out), and the
            // lift alone with the plain fit
            ("pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6:pooled", RegretConfig::predictive_discounted_plus(), None),
            ("pdcfr+/gainp:10:0.8:pooled/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gain:10:0.3:mass/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            // E18's cap on the pace: UC, and its run without the undo (whose restarts keep the
            // products the cap holds); then a cap low enough to bind often, with the undo and
            // without
            ("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.1/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4/pacecap:4/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            // E19's FREE: UCF and its run without the undo (on leduc in 300 iterations no
            // shrink has g below 0.001, so these are the cap's runs again), then the binding
            // cap with a FREE that frees some of its shrinks, with the undo and without
            ("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.1/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4:0.1/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
            ("pdcfr+/gainp:10:0.6/pace:0.4/pacecap:4:0.1/restart-avg:0.5:1.5/extrapolate:10:10/sparse", RegretConfig::predictive_discounted_plus(), Some(restarts(true))),
        ];
        let mut lifted = false;
        // each case's NashConv, to compare a run with the undo with the same run without
        let mut results = vec![];
        for (label, config, options) in cases {
            // `RegretConfig` holds its exponents as f32, and PDCFR+'s 2.3 isn't one: the
            // difference in the last bits is magnified like any other
            let mut rule = Rule::parse(label).unwrap();
            rule.alpha = rule.alpha.map(|a| a as f32 as f64);
            let mut reference = FullWidth::with_threads(&Leduc::new(), config, 1);
            if rule.predict {
                reference = reference.predictive_scaled(rule.guess.scale);
            }
            if let Some(options) = options {
                reference = reference.with_restarts(options);
            }
            if let Some(n) = rule.warmup {
                reference = reference.with_warmup(n);
            }
            if let Some((scale, factor, least)) = rule.switch {
                reference = reference.with_switch(scale, factor, least);
            }
            if rule.trend {
                reference = reference.with_trend();
            }
            if let Some((memory, margin, mass)) = rule.gain {
                reference = if rule.gain_projected { reference.with_projected_gain(memory, margin) } else { reference.with_gain(memory, margin) };
                if mass {
                    reference = reference.with_gain_lift();
                }
                if rule.gain_pooled {
                    reference = reference.with_pooled_gain();
                }
            }
            if let Some((low, high, rate)) = rule.pace {
                reference = reference.with_pace(low, high, rate);
            }
            if rule.pace_undo {
                reference = reference.with_pace_undone_at_restarts();
            }
            if let Some(cap) = rule.pace_cap {
                reference = reference.with_pace_cap(cap);
            }
            if let Some(free) = rule.pace_cap_free {
                reference = reference.with_pace_cap_free(free);
            }
            let mut solver = Solver::new(&game, Algo::new(rule, Estimator::Full, 1), 0);
            // with the undo: restarts (not reanchors) that took back a pace, some infoset
            // having been paced since the last one, before the iteration or in it. (Any pace
            // keeps its products now, for the refund; only the undo resets them.)
            let undo = solver.algo.rule.pace_undo;
            let mut undone = 0;
            // with a cap: the infosets whose product of pace factors it held at 1/CAP, summed
            // over the iterations
            let cap = solver.algo.rule.pace_cap;
            let mut held = 0;
            for _ in 0..300 {
                let (paced, restarted) = (solver.paced_down + solver.paced_up, solver.restarts - solver.resets);
                let pending = solver.pace_factor.iter().any(|&f| f != 1.0);
                reference.iterate();
                solver.step();
                if undo && solver.restarts - solver.resets > restarted && (pending || solver.paced_down + solver.paced_up > paced) {
                    undone += 1;
                }
                if let Some(cap) = cap {
                    held += solver.pace_factor.iter().filter(|&&f| (f * cap - 1.0).abs() <= 1e-12).count();
                }
            }
            assert_eq!((reference.checks, reference.restarts), (solver.checks, solver.restarts), "{}", label);
            assert_eq!((reference.paced_down, reference.paced_up), (solver.paced_down, solver.paced_up), "{}", label);
            assert_eq!(reference.lifts, solver.lifts, "{}", label);
            if label.contains("pace") {
                // every pace case shrinks some infoset, and one with HI lifts some
                assert!(solver.paced_down > 0, "{}", label);
                lifted |= solver.paced_up > 0;
            }
            if cap == Some(4.0) {
                // a cap this low binds
                assert!(held > 0, "{}", label);
            }
            // every case with the gain's lift lifts some infoset
            assert_eq!(solver.lifts > 0, label.contains(":mass"), "{}", label);
            assert_eq!(undone > 0, label.contains("undo"), "{}: {} restarts took back a pace", label, undone);
            let mut evaluator = Evaluator::new(&game);
            let mut nash_conv = |sigma: &[f64]| evaluator.best_response(0, sigma) + evaluator.best_response(1, sigma);
            let mut last = vec![0.0; game.num_actions()];
            solver.current_strategy(&mut last);
            let mut average = vec![];
            solver.average_strategy(&mut average);
            let mut got = nash_conv(&average).min(nash_conv(&last));
            if let Some(point) = solver.restart_point() {
                got = got.min(nash_conv(point));
            }
            let want = reference.best_exploitability().nash_conv();
            assert!((got - want).abs() <= 1e-6 * want, "{}: {} vs {}", label, got, want);
            if label.contains("restart") {
                // restarts proper, not only reanchors: with the pooled fit each one leaves out
                // every infoset's next pass
                assert!(solver.restarts > solver.resets, "{}", label);
            }
            assert_eq!(reference.switches > 0, label.contains("switch"), "{}", label);
            results.push((label, want));
        }
        assert!(lifted, "no pace with HI lifted an infoset");
        // the undo changes the run far more than the two solvers may differ: a solver
        // without it wouldn't match
        for &(label, with) in results.iter().filter(|(label, _)| label.contains(":undo")) {
            let plain = label.replace(":undo", "");
            let &(_, without) = results.iter().find(|(other, _)| *other == plain).expect("each undo case has its run without the undo");
            assert!((with - without).abs() > 1e-3 * without, "{}: {} with the undo and {} without", label, with, without);
        }
        // and so does the cap where it binds
        for &(label, with) in results.iter().filter(|(label, _)| label.contains("/pacecap:4/")) {
            let plain = label.replace("/pacecap:4", "");
            let &(_, without) = results.iter().find(|(other, _)| *other == plain).expect("each binding cap has its run without the cap");
            assert!((with - without).abs() > 1e-3 * without, "{}: {} with the cap and {} without", label, with, without);
        }
        // and FREE where it frees some of the binding cap's shrinks, from the cap alone and
        // from the pace without the cap
        for &(label, with) in results.iter().filter(|(label, _)| label.contains("/pacecap:4:0.1/")) {
            for other in [label.replace("/pacecap:4:0.1", "/pacecap:4"), label.replace("/pacecap:4:0.1", "")] {
                let &(_, without) = results.iter().find(|(label, _)| *label == other).expect("each FREE case has its runs with the cap alone and without it");
                assert!((with - without).abs() > 1e-3 * without, "{}: {} with FREE and {} as {}", label, with, without, other);
            }
        }
    }

    /// With the strategy held fixed, the regrets sampling adds per traversal average out to
    /// the exact counterfactual regrets of a full pass, and what it adds to the average
    /// strategy to the opponent's and chance's reach times the strategy
    #[test]
    fn sampled_updates_are_unbiased() {
        let game = tree_of("kuhn");
        // any fixed strategy that isn't uniform
        let mut frozen = game.uniform();
        for infoset in 0..game.infosets() {
            let range = game.actions(infoset);
            let tilt = 0.1 + 0.05 * (infoset % 7) as f64;
            frozen[range.start] += tilt;
            frozen[range.end - 1] -= tilt;
        }
        let mut exact = Solver::new(&game, Algo::new(Rule::vanilla(), Estimator::Full, 1), 0);
        exact.frozen = Some(frozen.clone());
        exact.step();
        // what sampling adds to an infoset's average: the sum over its histories of
        // chance's reach times the acting player's own
        // per node: chance's reach, then each player's own
        let mut reach = vec![[0.0f64; 3]; game.nodes.len()];
        reach[0] = [1.0; 3];
        let mut sums = vec![0.0; game.num_actions()];
        for (i, n) in game.nodes.iter().enumerate() {
            for (k, e) in game.edges(i).enumerate() {
                let c = game.children[e] as usize;
                reach[c] = reach[i];
                match n.kind {
                    Kind::Chance => reach[c][0] *= game.chance[e],
                    Kind::Decision(q) => {
                        let slot = game.info_offset[n.infoset as usize] as usize + k;
                        reach[c][1 + q as usize] *= frozen[slot];
                        sums[slot] += reach[i][0] * reach[i][1 + q as usize] * frozen[slot];
                    }
                    Kind::Terminal => {}
                }
            }
        }
        let baselines = [Baseline::None, Baseline::Zero, Baseline::Learned { alpha: 0.5 }, Baseline::Mean, Baseline::Predictive];
        let schemes = [
            (Estimator::External, 400_000u64, 0.01),
            (Estimator::Chance, 200_000, 0.01),
            (Estimator::Outcome { epsilon: 0.6 }, 2_000_000, 0.03),
        ];
        for (estimator, traversals, tolerance) in schemes {
          for baseline in baselines {
            if estimator == Estimator::Chance && baseline == Baseline::None {
                continue;
            }
            let estimator = Algo { baseline, ..Algo::new(Rule::vanilla(), estimator, 1) };
            let mut solver = Solver::new(&game, estimator.clone(), 11);
            solver.frozen = Some(frozen.clone());
            for _ in 0..traversals {
                solver.step();
            }
            // each player updates on half the traversals
            let per_player = traversals as f64 / 2.0;
            for slot in 0..game.num_actions() {
                let regret = solver.regrets[slot] / per_player;
                assert!((regret - exact.regrets[slot]).abs() < tolerance,
                    "{:?} regret {}: {} vs {}", estimator, slot, regret, exact.regrets[slot]);
                let sum = solver.strategy_sums[slot] / per_player;
                assert!((sum - sums[slot]).abs() < tolerance,
                    "{:?} strategy sum {}: {} vs {}", estimator, slot, sum, sums[slot]);
            }
          }
        }
    }

    /// The baseline machinery with a zero baseline is plain sampling: external sampling
    /// draws the same samples and adds the same regrets; outcome sampling adds them in a
    /// different order of arithmetic
    #[test]
    fn a_zero_baseline_changes_nothing() {
        let game = tree_of("leduc");
        for (estimator, tolerance) in [(Estimator::External, 0.0), (Estimator::Outcome { epsilon: 0.6 }, 1e-9)] {
            let run = |baseline| {
                let mut solver = Solver::new(&game, Algo { baseline, ..Algo::new(Rule::linear(), estimator, 10) }, 5);
                for _ in 0..20_000 {
                    solver.step();
                }
                (solver.regrets, solver.strategy_sums, solver.touches)
            };
            let (plain, zero) = (run(Baseline::None), run(Baseline::Zero));
            assert_eq!(plain.2, zero.2);
            for (a, b) in plain.0.iter().chain(&plain.1).zip(zero.0.iter().chain(&zero.1)) {
                assert!((a - b).abs() <= tolerance * a.abs().max(1.0), "{:?}: {} vs {}", estimator, a, b);
            }
        }
    }

    /// With the strategy held fixed, the predictive baseline learns every value exactly
    /// once everything below has been sampled, and from then on each traversal's estimate
    /// of the game's value has no variance at all (Davis, Schmid & Bowling 2020); the
    /// learned average only gets close. (Outcome sampling takes far longer to see all of
    /// Leduc, so it is tried on Kuhn.)
    #[test]
    fn the_predictive_baseline_reaches_zero_variance() {
        let schemes = [("leduc", Estimator::External), ("leduc", Estimator::Chance), ("kuhn", Estimator::Outcome { epsilon: 0.6 })];
        for (name, estimator) in schemes {
            let game = tree_of(name);
            let mut frozen = game.uniform();
            for infoset in 0..game.infosets() {
                let range = game.actions(infoset);
                frozen[range.start] += 0.1;
                frozen[range.end - 1] -= 0.1;
            }
            let value = Evaluator::new(&game).profile_value(&frozen);
            for (baseline, bound) in [(Baseline::Predictive, 1e-20), (Baseline::Learned { alpha: 0.5 }, f64::INFINITY)] {
                let mut solver = Solver::new(&game, Algo { baseline, ..Algo::new(Rule::vanilla(), estimator, 1) }, 3);
                solver.frozen = Some(frozen.clone());
                for _ in 0..400_000 {
                    solver.step();
                }
                solver.start_probe();
                for _ in 0..10_000 {
                    solver.step();
                }
                let [n, sum, squares] = solver.probe().unwrap().root;
                let (mean, variance) = (sum / n, squares / n - (sum / n).powi(2));
                assert!((mean - value).abs() < 0.05, "{:?} {:?}: {} vs {}", estimator, baseline, mean, value);
                assert!(variance < bound, "{:?} {:?}: variance {}", estimator, baseline, variance);
                if baseline == Baseline::Predictive {
                    assert!((mean - value).abs() < 1e-9, "{:?}: {} vs {}", estimator, mean, value);
                }
            }
        }
    }

    /// An initial discount scales what iteration 1 left by its factor, and nothing after
    #[test]
    fn an_initial_discount_scales_the_first_iteration() {
        let game = tree_of("kuhn");
        let regrets_after = |rule: &str, iterations: usize| {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            for _ in 0..iterations {
                solver.step();
            }
            // bring every infoset up to the next iteration's discount
            let t = solver.next_iteration();
            for infoset in 0..solver.last.len() {
                solver.catch_up(infoset, t);
            }
            solver.regrets.clone()
        };
        // regret matching ignores a common scale, so with simultaneous updates iteration 2
        // plays the same either way
        let (one, two, discounted) = (regrets_after("cfr/sim", 1), regrets_after("cfr/sim", 2), regrets_after("cfr/sim/initial:0.25", 2));
        for i in 0..one.len() {
            assert!((discounted[i] - (two[i] - 0.75 * one[i])).abs() < 1e-12);
        }
        // the factor is owed once, by whatever was last brought up to date in iteration 1
        let rule = Rule::parse("linear/initial:0.25").unwrap();
        let close = |(a, b): (f64, f64), (c, d): (f64, f64)| assert!((a - c).abs() < 1e-12 && (b - d).abs() < 1e-12);
        close(rule.discount(1, 4), (0.25 * 0.25, 0.25 * 0.25));
        close(rule.discount(2, 4), Rule::linear().discount(2, 4));
        assert_eq!((rule.initial_weight(1), rule.initial_weight(2)), (0.25, 1.0));
        assert_eq!(Rule::parse("linear/initial:0.1").unwrap().label(), "linear/initial:0.1");
        assert!(Rule::parse("cfr/initial:2").is_err() && !Rule::parse("cfr/initial:0.5").unwrap().is_basic());
    }

    /// The discount clock can run on traversals, on nodes visited, and stop
    #[test]
    fn discount_clocks() {
        let game = tree_of("kuhn");
        let iterations = |algo: Algo, steps: u64| {
            let mut solver = Solver::new(&game, algo, 1);
            let mut seen = vec![];
            for _ in 0..steps {
                seen.push(solver.traversal().1);
                solver.step();
            }
            (seen, solver.touches)
        };
        let players = |hold: u64| {
            let mut solver = Solver::new(&game, Algo { hold: Hold::Fixed(hold), ..Algo::new(Rule::linear(), Estimator::External, 4) }, 1);
            let order: Vec<(u8, u64)> = (0..10).map(|_| (solver.traversal(), solver.step()).0).collect();
            order
        };
        let (batched, _) = iterations(Algo::new(Rule::linear(), Estimator::External, 3), 13);
        assert_eq!(batched, vec![1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3]);
        let (stopped, _) = iterations(Algo { stop: 2, ..Algo::new(Rule::linear(), Estimator::External, 3) }, 13);
        assert_eq!(stopped, vec![1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]);
        let (by_nodes, touches) = iterations(Algo { clock_nodes: 20, ..Algo::new(Rule::linear(), Estimator::External, 1) }, 200);
        assert_eq!(*by_nodes.last().unwrap(), 1 + (touches - 1) / 20 - (touches - 1) % 20 / 20);
        assert!(by_nodes.windows(2).all(|w| w[1] >= w[0]) && *by_nodes.last().unwrap() > 40);
        for (text, clock) in [
            ("1000", (1000, 0, 0, Hold::Fixed(1))), ("nodes:500", (1, 500, 0, Hold::Fixed(1))), ("7/stop:30", (7, 0, 30, Hold::Fixed(1))), ("nodes:9/stop:2", (1, 9, 2, Hold::Fixed(1))),
            ("1000/hold:25", (1000, 0, 0, Hold::Fixed(25))), ("8/hold:4/stop:3", (8, 0, 3, Hold::Fixed(4))),
            ("1000/hold:sqrt:0.1", (1000, 0, 0, Hold::Sqrt(0.1))), ("1/hold:sqrt:12/stop:3", (1, 0, 3, Hold::Sqrt(12.0))),
        ] {
            assert_eq!(Algo::parse_clock(text).unwrap(), clock);
            let (batch, clock_nodes, stop, hold) = clock;
            assert_eq!(Algo { batch, clock_nodes, stop, hold, ..Algo::default() }.clock_label(), text);
        }
        for (hold, order) in [(1, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]), (2, [0, 0, 1, 1, 0, 0, 1, 1, 0, 0]), (4, [0, 0, 0, 0, 1, 1, 1, 1, 0, 0])] {
            let clock = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2];
            assert_eq!(players(hold), order.into_iter().zip(clock).collect::<Vec<_>>());
        }
        for text in ["0", "5/stop:0", "nodes:", "hold:5", "5/hold:0", "5/hold:x", "5/hold", "5/hold:1/hold:1", "5/stop:2/stop:2", "5/slow:1",
            "5/hold:sqrt", "5/hold:sqrt:", "5/hold:sqrt:0", "5/hold:sqrt:-1", "5/hold:sqrt:x", "5/hold:sqrt:inf", "5/hold:sqrt:nan", "5/hold:5/hold:sqrt:1", "5/hold:sqrt:1/hold:5"] {
            assert!(Algo::parse_clock(text).is_err(), "{}", text);
        }
        // a hold of 1 is no hold, and the two settings come in either order
        assert_eq!(Algo::parse_clock("6/hold:1").unwrap(), Algo::parse_clock("6").unwrap());
        assert_eq!(Algo::parse_clock("6/stop:9/hold:3").unwrap(), Algo::parse_clock("6/hold:3/stop:9").unwrap());
        assert_eq!(Algo::parse_clock("6/stop:9/hold:sqrt:3").unwrap(), Algo::parse_clock("6/hold:sqrt:3/stop:9").unwrap());
        assert_eq!(Algo::parse_estimator("os:0.6/learned:0.5").unwrap(), (Estimator::Outcome { epsilon: 0.6 }, Baseline::Learned { alpha: 0.5 }));
        assert_eq!(Algo { baseline: Baseline::Predictive, ..Algo::new(Rule::vanilla(), Estimator::Chance, 1) }.estimator_label(), "cs/predict");
    }

    /// Sampled rules with baselines and prediction still get to the equilibrium
    #[test]
    fn sampled_rules_with_baselines_converge_on_kuhn() {
        let game = tree_of("kuhn");
        for (rule, estimator) in [("plus", "es/predict"), ("pcfr+", "es/predict"), ("pcfr+", "es"), ("dcfr", "os/learned"), ("plus", "os/predict"), ("pdcfr+", "cs/predict")] {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            let algo = Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 1) };
            let mut solver = Solver::new(&game, algo, 9);
            for _ in 0..300_000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < 0.02, "{} {:?} {:?}: {}", rule, estimator, baseline, e);
        }
    }

    #[test]
    fn sampling_converges_on_kuhn_and_repeats_with_its_seed() {
        let game = tree_of("kuhn");
        let run = |estimator, traversals: u64, seed| {
            let mut solver = Solver::new(&game, Algo::new(Rule::vanilla(), estimator, 1), seed);
            for _ in 0..traversals {
                solver.step();
            }
            (exploitability(&game, &solver), solver.regrets.clone(), solver.touches)
        };
        let external = run(Estimator::External, 200_000, 7);
        assert!(external.0 < 0.01, "external sampling: {}", external.0);
        let outcome = run(Estimator::Outcome { epsilon: 0.6 }, 1_000_000, 7);
        assert!(outcome.0 < 0.02, "outcome sampling: {}", outcome.0);
        let again = run(Estimator::External, 200_000, 7);
        assert_eq!(external.1, again.1);
        assert_eq!(external.2, again.2);
        assert_ne!(external.1, run(Estimator::External, 200_000, 8).1);
    }

    /// `Algo` with a rule and an estimator as `--est` takes it
    fn sampling(rule: &str, text: &str) -> Algo {
        let (estimator, chance, baseline) = Algo::parse_sampling(text).unwrap();
        Algo { baseline, chance, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 1) }
    }

    #[test]
    fn even_chance_labels_parse_back() {
        for (scheme, baseline) in [("es", ""), ("es", "/predict"), ("os:0.6", ""), ("os:0.25", "/learned:0.5"), ("cs", ""), ("cs", "/mean")] {
            for (suffix, chance) in [("", Draws::Independent), ("+even", Draws::Even), ("+even:each", Draws::Each { upto: DrawOf::Chance, by_depth: false })] {
                let text = format!("{}{}{}", scheme, suffix, baseline);
                let algo = sampling("cfr", &text);
                assert_eq!((algo.estimator_label(), algo.chance), (text, chance));
                assert!(algo.check().is_ok());
            }
        }
        for (scheme, upto) in [("es", DrawOf::Opponent), ("os:0.6", DrawOf::Own), ("cs", DrawOf::Chance)] {
            for chance in Draws::ALL {
                let text = format!("{}{}/mean", scheme, chance.suffix());
                if matches!(chance, Draws::Each { upto: draw, .. } if draw > upto) {
                    assert!(Algo::parse_sampling(&text).is_err(), "{}", text);
                    assert!(Algo { chance, ..sampling("cfr", scheme) }.check().is_err());
                } else {
                    let algo = sampling("cfr", &text);
                    assert_eq!((algo.estimator_label(), algo.chance), (text, chance));
                    assert!(algo.check().is_ok());
                }
            }
        }
        for text in ["cs+even:opp", "cs+even:all", "es+even:all", "es+even:all:depth", "es+even:depth", "es+common:depth", "full+common", "es+even:opp:each"] {
            assert!(Algo::parse_sampling(text).is_err(), "{}", text);
        }
        assert!(Algo::parse_sampling("full").is_ok());
        for text in ["full+even", "full+even:each", "es/predict+even", "es+even+even", "es+even:each+even", "+even", "es+odd", "es+even:x", "es+even:", "es+even:each:each", "es:each"] {
            assert!(Algo::parse_sampling(text).is_err(), "{}", text);
        }
        for chance in &Draws::ALL[1..] {
            assert!(Algo { chance: *chance, ..Algo::new(Rule::vanilla(), Estimator::Full, 1) }.check().is_err());
        }
        // where only the estimator and baseline are read, the option isn't dropped silently
        assert!(Algo::parse_estimator("es+even").is_err() && Algo::parse_estimator("es+even:each").is_err());
    }

    /// Spread evenly, a chance node's outcomes stay within about ln(N) / N of their
    /// probabilities after N visits, where independent draws are off by about 1 / sqrt(N)
    #[test]
    fn even_chance_keeps_outcomes_near_their_probabilities() {
        // Kuhn deals once at the root, Leduc again further down; the duel's draws are uneven
        for name in ["kuhn:3", "leduc", "duel:seed=24"] {
            let game = crate::lab::games::build(name, 1).unwrap();
            let uneven = (0..game.nodes.len()).any(|i| game.nodes[i].kind == Kind::Chance && game.edges(i).any(|e| game.chance[e] != game.chance[game.edges(i).start]));
            assert_eq!(uneven, name.starts_with("duel"));
            // the frequencies' largest distance from the probabilities, over the bound
            let worst = |estimator: &str| {
                let mut solver = Solver::new(&game, sampling("cfr", estimator), 5);
                for _ in 0..200_000 {
                    solver.step();
                }
                let (mut worst, mut nodes) = (0.0f64, 0);
                for (i, n) in game.nodes.iter().enumerate() {
                    // the mean baseline counts the samples below each edge
                    let visits: u32 = solver.visits[game.edges(i)].iter().sum();
                    if n.kind != Kind::Chance || visits == 0 {
                        continue;
                    }
                    nodes += 1;
                    let visits = visits as f64;
                    let bound = (3.0 * visits.ln() + 2.0) / visits;
                    for e in game.edges(i) {
                        let frequency = solver.visits[e] as f64 / visits;
                        assert!(game.chance[e] > 0.0 || frequency == 0.0);
                        worst = worst.max((frequency - game.chance[e]).abs() / bound);
                    }
                }
                assert!(nodes > 0);
                worst
            };
            for estimator in ["es+even/mean", "os:0.6+even/mean", "cs+even/mean", "es+even:each/mean", "os:0.6+even:each/mean", "cs+even:each/mean"] {
                let worst = worst(estimator);
                assert!(worst < 1.0, "{} {}: {}", name, estimator, worst);
            }
            let independent = worst("es/mean");
            assert!(independent > 2.0, "{}: {}", name, independent);
        }
    }

    /// The points stay below 1, and an outcome with probability 0 is never picked
    #[test]
    fn even_chance_at_the_ends_of_the_range() {
        let game = tree_of("kuhn");
        let mut solver = Solver::new(&game, sampling("cfr", "es+even"), 1);
        assert!(game.nodes[0].kind == Kind::Chance);
        solver.points.at[0] = u64::MAX;
        assert_eq!(solver.draw_chance(0, 0), game.edges(0).len() - 1);
        assert_eq!(solver.points.at[0], GOLDEN_STEP - 1);
        solver.points.at[0] = 0;
        assert_eq!(solver.draw_chance(0, 0), 0);
        let last = 1.0 - f64::EPSILON / 2.0;
        assert_eq!(pick(last, [0.0, 0.5, 0.0, 0.5, 0.0].into_iter()), 3);
        assert_eq!(pick(last, [0.0, 0.3, 0.3, 0.3, 0.0].into_iter()), 3);
        assert_eq!(pick(0.0, [0.0, 0.5, 0.0, 0.5, 0.0].into_iter()), 1);
    }

    #[test]
    fn even_chance_converges_on_kuhn_and_repeats_with_its_seed() {
        let game = tree_of("kuhn");
        let run = |rule: &str, estimator: &str, seed| {
            let mut solver = Solver::new(&game, sampling(rule, estimator), seed);
            for _ in 0..300_000 {
                solver.step();
            }
            (exploitability(&game, &solver), solver.regrets, solver.strategy_sums, solver.touches)
        };
        for (rule, estimator, bound) in [
            ("cfr", "es+even", 0.01), ("plus", "es+even/predict", 0.02), ("pcfr+", "es+even/predict", 0.02),
            ("dcfr", "os+even/learned", 0.02), ("pdcfr+", "cs+even/predict", 0.02),
            ("cfr", "es+even:each", 0.01), ("plus", "es+even:each/predict", 0.02), ("dcfr", "os+even:each/learned", 0.02),
            ("pdcfr+", "cs+even:each/predict", 0.02),
            ("cfr", "es+even:opp", 0.01), ("dcfr", "os+even:all/predict", 0.02), ("plus", "es+even:opp:depth/predict", 0.02),
            ("dcfr", "os+even:all:depth/learned", 0.02), ("cfr", "es+common", 0.01),
        ] {
            let e = run(rule, estimator, 9).0;
            assert!(e < bound, "{} {}: {}", rule, estimator, e);
        }
        for (even, other) in [
            ("es+even", "es"), ("es+even:each", "es+even"), ("es+even:opp", "es+even:each"),
            ("es+even:each:depth", "es+even"), ("es+even:opp:depth", "es+even:opp"), ("es+common", "es"),
        ] {
            let first = run("cfr", even, 7);
            assert_eq!(first, run("cfr", even, 7));
            assert_ne!(first.1, run("cfr", even, 8).1);
            assert_ne!(first.1, run("cfr", other, 7).1);
            // the walk that takes baselines draws the same outcomes
            assert_eq!(first, run("cfr", &format!("{}/zero", even), 7));
        }
        // Kuhn's one chance node is also the first draw of every path
        assert_eq!(run("cfr", "es+even:each", 7), run("cfr", "es+even:each:depth", 7));
    }

    /// With a sequence for each traverser, a traversal moves only its own player's on
    #[test]
    fn even_chance_for_each_traverser_has_its_own_sequence() {
        let game = tree_of("kuhn");
        let nodes = game.nodes.len();
        for estimator in ["es+even:each", "os:0.6+even:each", "cs+even:each"] {
            let mut solver = Solver::new(&game, sampling("cfr", estimator), 1);
            let phases = solver.points.at.clone();
            assert_eq!(phases.len(), 2 * nodes);
            assert_ne!(phases[0], phases[nodes]);
            // P1 has the odd traversals, and every traversal passes the root once
            for step in 1..=101u64 {
                solver.step();
                assert_eq!(solver.points.at[0], phases[0].wrapping_add(GOLDEN_STEP.wrapping_mul(step.div_ceil(2))));
                assert_eq!(solver.points.at[nodes], phases[nodes].wrapping_add(GOLDEN_STEP.wrapping_mul(step / 2)));
            }
        }
    }

    /// The squared error of the mean regrets that `traversals` traversals sample at uniform
    /// play, summed over the actions: averaged over runs with `seeds` seeds, and that of the
    /// mean over the runs
    fn regret_errors(game: &GameTree, estimator: &str, traversals: u64, seeds: u64) -> (f64, f64) {
        let mut exact = Solver::new(game, Algo::new(Rule::vanilla(), Estimator::Full, 1), 0);
        exact.frozen = Some(game.uniform());
        exact.step();
        let mut total = vec![0.0; game.num_actions()];
        let mut error = 0.0;
        for seed in 1..=seeds {
            let mut solver = Solver::new(game, sampling("cfr", estimator), seed);
            solver.frozen = Some(game.uniform());
            for _ in 0..traversals {
                solver.step();
            }
            for (slot, sum) in solver.regrets.iter().enumerate() {
                // each player updates on half the traversals
                let gap = sum / (traversals / 2) as f64 - exact.regrets[slot];
                error += gap * gap / seeds as f64;
                total[slot] += gap / seeds as f64;
            }
        }
        (error, total.iter().map(|gap| gap * gap).sum())
    }

    /// Where chance nodes lie below decisions, the two players' traversals come to them in
    /// random order. A sequence they share takes about half of chance's noise out of the
    /// mean regrets, and one for each traverser nearly all of it. The noise of the sampled
    /// actions, most of it on Leduc, goes when they are spread too.
    #[test]
    fn spread_draws_take_their_noise_out_of_the_mean_regrets() {
        let duel = crate::lab::games::build("duel:seed=64", 1).unwrap();
        let leduc = tree_of("leduc");
        // each estimator's error as a share of the plain one's: between the two bounds
        for (game, seeds, plain, spread) in [
            (&duel, 20, "es", vec![("+even", 0.3, 0.8), ("+even:each", 0.0, 0.02), ("+even:opp", 0.0, 0.02)]),
            (&duel, 20, "os:0.6", vec![("+even:each", 0.0, 0.2), ("+even:opp", 0.0, 0.2), ("+even:all", 0.0, 0.02)]),
            (&leduc, 8, "es", vec![("+even:each", 0.5, 1.0), ("+even:opp", 0.0, 0.05)]),
            (&leduc, 8, "os:0.6", vec![("+even:each", 0.7, 1.1), ("+even:opp", 0.4, 0.9), ("+even:all", 0.0, 0.4)]),
        ] {
            let independent = regret_errors(game, plain, 100_000, seeds).0;
            for (suffix, low, high) in spread {
                let error = regret_errors(game, &format!("{}{}", plain, suffix), 100_000, seeds).0;
                let share = error / independent;
                assert!(share >= low && share < high, "{} {}{}: {} of {}", game.name, plain, suffix, share, independent);
            }
        }
    }

    /// Points shared by a traversal's branches leave the mean regrets where they are: the
    /// mean over runs is no further from the exact regrets than plain sampling's noise
    #[test]
    fn draws_by_depth_are_unbiased() {
        let leduc = tree_of("leduc");
        for (plain, suffixes) in [
            ("es", vec!["+even:each:depth", "+even:opp:depth", "+common"]),
            ("os:0.6", vec!["+even:all:depth", "+common"]),
            ("cs", vec!["+even:each:depth", "+common"]),
        ] {
            let noise = regret_errors(&leduc, plain, 200_000, 5).0 / 5.0;
            for suffix in suffixes {
                let error = regret_errors(&leduc, &format!("{}{}", plain, suffix), 200_000, 5).1;
                assert!(error < 1.5 * noise, "{}{}: {} vs {}", plain, suffix, error, noise);
            }
        }
    }

    #[test]
    fn depth_steps_are_square_roots() {
        // SHA-512 starts from the same 64 bits, for the first 8 primes
        let roots = [
            (2, 0x6a09_e667_f3bc_c908), (3, 0xbb67_ae85_84ca_a73b), (5, 0x3c6e_f372_fe94_f82b), (7, 0xa54f_f53a_5f1d_36f1),
            (11, 0x510e_527f_ade6_82d1), (13, 0x9b05_688c_2b3e_6c1f), (17, 0x1f83_d9ab_fb41_bd6b), (19, 0x5be0_cd19_137e_2179),
        ];
        for (n, bits) in roots {
            assert_eq!(sqrt_fraction(n), bits, "{}", n);
        }
        assert_eq!((sqrt_fraction(4), sqrt_fraction(1)), (0, 0));
        // 5's step is twice the golden ratio's, so the two would move together
        assert_eq!(sqrt_fraction(5), GOLDEN_STEP.wrapping_mul(2) + 1);
        let used: Vec<u64> = std::iter::once(GOLDEN_STEP).chain(roots.iter().filter(|r| r.0 != 5).map(|r| r.1)).collect();
        assert_eq!(depth_steps(8), used);
    }

    /// The chance nodes' phases are the same whatever else is spread. By depth, a sequence
    /// for each draw on the longest path moves on once per traversal of its player.
    #[test]
    fn sequences_by_node_and_by_depth() {
        let game = tree_of("leduc");
        let new = |estimator: &str| Solver::new(&game, sampling("cfr", estimator), 6);
        let nodes = game.nodes.len();
        let each = new("os+even:each").points.at;
        for (estimator, spread) in [("os+even:opp", true), ("os+even:all", true), ("os+even:each", false)] {
            let at = new(estimator).points.at;
            assert_eq!(at.len(), 2 * nodes);
            for (i, &point) in at.iter().enumerate() {
                match game.nodes[i % nodes].kind {
                    Kind::Chance => assert_eq!(point, each[i]),
                    Kind::Decision(_) => assert_eq!(point != 0, spread),
                    Kind::Terminal => assert_eq!(point, 0),
                }
            }
        }
        // Leduc deals twice, and a player can act twice in each of the two rounds
        for (estimator, depths) in [("os+even:each:depth", 2), ("cs+even:each:depth", 2), ("es+even:opp:depth", 6), ("os+even:all:depth", 10)] {
            let mut solver = new(estimator);
            let phases = solver.points.at.clone();
            assert_eq!(phases.len(), 2 * depths, "{}", estimator);
            for step in 1..=50u64 {
                solver.step();
                for (i, (&phase, &point)) in phases.iter().zip(&solver.points.at).enumerate() {
                    let own = if i < depths { step.div_ceil(2) } else { step / 2 };
                    assert_eq!(point, phase.wrapping_add(own.wrapping_mul(depth_steps(depths)[i % depths])));
                }
            }
        }
    }

    /// `sampling` with a clock as `--batch` takes it
    fn clocked(rule: &str, estimator: &str, clock: &str) -> Algo {
        let (batch, clock_nodes, stop, hold) = Algo::parse_clock(clock).unwrap();
        Algo { batch, clock_nodes, stop, hold, ..sampling(rule, estimator) }
    }

    #[test]
    fn holds_that_are_refused() {
        for clock in ["1000/hold:25/stop:7", "1000/hold:sqrt:0.1/stop:7", "1/hold:sqrt:5"] {
            assert!(clocked("dcfr/predict", "os+even:all/predict", clock).check().is_ok(), "{}", clock);
        }
        for clock in ["10/hold:3", "5/hold:10", "1/hold:2", "nodes:100/hold:2", "nodes:100/hold:sqrt:1"] {
            assert!(clocked("cfr", "es", clock).check().is_err(), "{}", clock);
        }
        for hold in [Hold::Fixed(0), Hold::Sqrt(0.0), Hold::Sqrt(-1.0), Hold::Sqrt(f64::INFINITY), Hold::Sqrt(f64::NAN)] {
            assert!(Algo { hold, ..Algo::default() }.check().is_err(), "{:?}", hold);
        }
        for hold in [Hold::Fixed(2), Hold::Sqrt(1.0)] {
            assert!(Algo { hold, ..Algo::new(Rule::vanilla(), Estimator::Full, 1) }.check().is_err());
        }
        for rule in ["mmd", "plus/restart-avg:0.5", "pcfr+/fit", "pcfr+/shrink:1", "plus/floor:1"] {
            assert!(clocked(rule, "es", "10").check().is_ok(), "{}", rule);
            assert!(clocked(rule, "es", "10/hold:5").check().is_err(), "{}", rule);
            assert!(clocked(rule, "es", "10/hold:sqrt:1").check().is_err(), "{}", rule);
        }
    }

    /// The hold grows with the square root of the traversals made, through the divisors of
    /// the batch, and changes only between iterations
    #[test]
    fn a_growing_hold() {
        let game = tree_of("kuhn");
        // 6 traversals a player and iteration: before iteration t each has made 6 (t - 1),
        // whose square roots are 0, 2.4, 3.5, 4.2, 4.9, 5.5 and 6
        let holds = [1, 2, 3, 3, 3, 3, 6];
        for clock in ["6/hold:sqrt:1", "6/hold:sqrt:1/stop:3"] {
            let mut solver = Solver::new(&game, clocked("linear", "es", clock), 1);
            for (i, hold) in holds.into_iter().enumerate() {
                let t = i as u64 + 1;
                let clock = if solver.algo.stop > 0 { t.min(3) } else { t };
                let mut order = vec![];
                for _ in 0..12 {
                    let (player, t) = solver.traversal();
                    order.push((player, t, solver.hold));
                    solver.step();
                }
                let players = match hold {
                    1 => [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                    2 => [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
                    3 => [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1],
                    _ => [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                };
                assert_eq!(order, players.map(|p| (p, clock, hold)));
            }
        }
        let run = |rule: &str, estimator: &str, clock: &str, change: &dyn Fn(&mut Solver)| {
            let mut solver = Solver::new(&game, clocked(rule, estimator, clock), 5);
            for _ in 0..20_050 {
                change(&mut solver);
                solver.step();
            }
            (solver.hold, (solver.regrets, solver.strategy_sums, solver.instant, solver.baseline, solver.touches))
        };
        for (rule, estimator) in [("cfr", "es"), ("dcfr:2:0.5:1/predict", "os/predict")] {
            // too small to ever hold: the run without
            let (hold, tiny) = run(rule, estimator, "100/hold:sqrt:0.000001", &|_| ());
            assert_eq!(hold, 1);
            assert_eq!(tiny, run(rule, estimator, "100", &|_| ()).1);
            assert_eq!(run(rule, estimator, "1/hold:sqrt:5", &|_| ()).1, run(rule, estimator, "1", &|_| ()).1);
            // so large that from iteration 2 on it is the batch: that fixed hold, let go in iteration 1
            let (hold, large) = run(rule, estimator, "100/hold:sqrt:1000", &|s| assert_eq!(s.hold, if s.steps < 200 { 1 } else { 100 }));
            assert_eq!(hold, 100);
            assert_eq!(large, run(rule, estimator, "100/hold:100", &|s| s.hold = if s.steps < 200 { 1 } else { 100 }).1);
        }
    }

    /// Each traversal of a hold samples what it would with the hold's first strategies
    /// frozen, and at its end the regrets have moved by the sum. The probe sees them one by one.
    #[test]
    fn a_hold_adds_up_what_its_traversals_sample() {
        for (name, estimator, clock) in [
            ("kuhn", "es", "50/hold:25"), ("kuhn", "os/predict", "50/hold:25"), ("leduc", "es+even:opp", "50/hold:25"),
            ("leduc", "cs/predict", "50/hold:25"), ("leduc", "os+even:all:depth/learned", "50/hold:25"),
            // 1, 10 and 10 in the three iterations
            ("kuhn", "es", "50/hold:sqrt:2"), ("leduc", "os+even:all/learned", "50/hold:sqrt:2"),
        ] {
            let game = tree_of(name);
            let mut holding = Solver::new(&game, clocked("cfr", estimator, clock), 4);
            let mut frozen = Solver::new(&game, clocked("cfr", estimator, "50"), 4);
            holding.start_probe();
            frozen.start_probe();
            let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(1.0));
            let mut hold = 0;
            while holding.steps < 300 {
                let before = holding.regrets.clone();
                let mut strategy = vec![];
                holding.current_strategy(&mut strategy);
                frozen.frozen = Some(strategy);
                for i in 0..holding.hold {
                    assert_eq!(holding.regrets, before, "{} {} hold {} traversal {}", name, estimator, hold, i);
                    let (player, t) = holding.traversal();
                    assert_eq!(player, hold % 2);
                    // the same player's turn in the run without holds
                    frozen.steps = 100 * (t - 1) + player as u64;
                    holding.step();
                    frozen.step();
                }
                if hold == 0 {
                    assert_eq!(holding.regrets, frozen.regrets);
                }
                assert!(holding.regrets != before || clock.contains("sqrt"));
                assert!(close(&holding.regrets, &frozen.regrets), "{} {} hold {}", name, estimator, hold);
                assert!(close(&holding.strategy_sums, &frozen.strategy_sums));
                let (one, other) = (holding.probe().unwrap(), frozen.probe().unwrap());
                assert!(close(&one.sum, &other.sum) && close(&one.squares, &other.squares));
                assert_eq!(one.traversals, other.traversals);
                hold += 1;
            }
        }
    }

    #[test]
    fn strategies_stand_still_within_a_hold() {
        let game = tree_of("kuhn");
        for (rule, estimator) in [
            ("cfr", "es"), ("linear", "cs"), ("plus", "os/learned"), ("dcfr:2:0.5:1", "es/predict"), ("dcfr:2:0.5:1/predict", "es"),
            ("dcfr:2:0.5:1/predict", "os/predict"), ("pcfr+", "cs/mean"), ("pcfr+/guess:prev", "es"), ("pdcfr+/guess:base", "es/predict"), ("dcfr/local", "es"),
        ] {
            // the growing hold is 1, 500 and 500 in the three iterations
            for clock in ["1000/hold:1000", "1000/hold:250/stop:2", "1000/hold:sqrt:20"] {
                let mut solver = Solver::new(&game, clocked(rule, estimator, clock), 2);
                let (mut held, mut now, mut moves) = (vec![], vec![], 0);
                solver.current_strategy(&mut held);
                for step in 1..=3 * 2 * 1000 {
                    let hold = solver.hold;
                    solver.step();
                    solver.current_strategy(&mut now);
                    let gap = now.iter().zip(&held).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    if step % hold == 0 {
                        moves += (gap > 1e-6) as u64;
                        held.clone_from(&now);
                    } else {
                        assert!(gap < 1e-12, "{} {} {}: step {} moved by {}", rule, estimator, clock, step, gap);
                    }
                }
                assert!(moves >= 3, "{} {} {}: {} moves", rule, estimator, clock, moves);
            }
        }
    }

    #[test]
    fn holds_converge_on_kuhn() {
        let game = tree_of("kuhn");
        for (rule, estimator, clock) in [
            ("cfr", "es", "10/hold:10"), ("linear", "cs/learned", "20/hold:10"), ("plus", "es/predict", "50/hold:50"),
            ("dcfr:2:0.5:1/predict", "es+even:opp/predict", "100/hold:100"), ("plus/predict", "os+even:all/predict", "50/hold:25"),
            ("dcfr", "os+even:all:depth/mean", "100/hold:25"), ("dcfr:2:0.5:1", "os+even:all/predict", "100/hold:sqrt:0.5"),
        ] {
            let mut solver = Solver::new(&game, clocked(rule, estimator, clock), 9);
            for _ in 0..300_000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < 0.02, "{} {} {}: {}", rule, estimator, clock, e);
        }
    }

    /// Chance has its own generator: without chance nodes the option changes nothing
    #[test]
    fn even_chance_leaves_the_draws_at_decisions_alone() {
        let game = matrix_tree(&[[0.0, 2.0, -1.0], [-1.0, 0.0, 3.0], [1.0, -2.0, 0.0]]);
        for (plain, even) in [("es", "es+even"), ("os:0.6", "os:0.6+even"), ("es/predict", "es+even/predict"), ("es", "es+even:each"), ("cs", "cs+even:each"), ("es", "es+even:each:depth"), ("os:0.6", "os:0.6+common")] {
            let run = |estimator: &str| {
                let mut solver = Solver::new(&game, sampling("cfr", estimator), 3);
                for _ in 0..10_000 {
                    solver.step();
                }
                (solver.regrets, solver.strategy_sums)
            };
            assert_eq!(run(plain), run(even), "{}", plain);
        }
    }

    /// Discounting and flooring under sampling still converge (batched, as published)
    #[test]
    fn sampled_schemes_converge_on_leduc() {
        let game = tree_of("leduc");
        for rule in [Rule::linear(), Rule::discounted(), Rule::plus()] {
            let algo = Algo::new(rule.clone(), Estimator::External, 1000);
            let mut solver = Solver::new(&game, algo, 3);
            for _ in 0..200_000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < 0.15, "{}: {}", rule.label(), e);
        }
    }

    /// A matrix game as a tree: P1 picks a row, then P2, not knowing it, a column
    fn matrix_tree(payoffs: &[[f64; 3]; 3]) -> GameTree {
        use crate::lab::tree::{NO_INFOSET, Node};
        let mut nodes = vec![Node { kind: Kind::Decision(0), num_edges: 3, first_edge: 0, infoset: 0, value: 0.0 }];
        let mut children = vec![1, 5, 9];
        for (row, values) in payoffs.iter().enumerate() {
            let first_edge = children.len() as u32;
            nodes.push(Node { kind: Kind::Decision(1), num_edges: 3, first_edge, infoset: 1, value: 0.0 });
            for (column, &value) in values.iter().enumerate() {
                children.push((2 + 4 * row + column) as u32);
                nodes.push(Node { kind: Kind::Terminal, num_edges: 0, first_edge: first_edge + 3, infoset: NO_INFOSET, value });
            }
        }
        let chance = vec![0.0; children.len()];
        GameTree::from_parts("matrix", nodes, children, chance, vec![0, 1], vec![1, 2])
    }

    const MATRIX: [[f64; 3]; 3] = [[0.0, -0.4, 0.9], [0.7, 0.0, -0.5], [-1.0, 0.6, 0.2]];

    /// The regret-matching rules written out for a matrix game, as their papers give
    /// them, alternating: returns both players' accumulated regrets and strategy sums
    fn matrix_reference(rule: &Rule, iterations: u64) -> ([[f64; 3]; 2], [[f64; 3]; 2]) {
        let strategy = |regrets: &[f64; 3], guess: &[f64; 3]| {
            let mut s = [0.0; 3];
            for k in 0..3 {
                s[k] = (regrets[k] + if rule.predict { guess[k] } else { 0.0 }).max(0.0);
            }
            let total: f64 = s.iter().sum();
            s.map(|x| if total > 0.0 { x / total } else { 1.0 / 3.0 })
        };
        let mut regrets = [[0.0; 3]; 2];
        let mut guesses = [[0.0; 3]; 2];
        let mut sums = [[0.0; 3]; 2];
        for t in 1..=iterations {
            let weight = (t.saturating_sub(rule.delay) as f64).powf(rule.gamma);
            if t > 1 {
                let s = (t - 1) as f64;
                let factor = |e: Option<f64>| e.map_or(1.0, |e| s.powf(e) / (s.powf(e) + 1.0));
                for r in regrets.iter_mut().flatten() {
                    *r *= if *r > 0.0 { factor(rule.alpha) } else { factor(rule.beta) };
                }
            }
            for player in 0..2 {
                let x = strategy(&regrets[0], &guesses[0]);
                let y = strategy(&regrets[1], &guesses[1]);
                // each action's value against the other's strategy, and the strategy's own
                let mut values = [0.0; 3];
                for (row, payoffs) in MATRIX.iter().enumerate() {
                    for (column, &payoff) in payoffs.iter().enumerate() {
                        if player == 0 {
                            values[row] += y[column] * payoff;
                        } else {
                            values[column] -= x[row] * payoff;
                        }
                    }
                }
                let mine = if player == 0 { x } else { y };
                let expected: f64 = (0..3).map(|k| mine[k] * values[k]).sum();
                for k in 0..3 {
                    let regret = values[k] - expected;
                    regrets[player][k] += regret;
                    if rule.floor {
                        regrets[player][k] = regrets[player][k].max(0.0);
                    }
                    guesses[player][k] = regret;
                    sums[player][k] += weight * mine[k];
                }
            }
        }
        (regrets, sums)
    }

    /// Prediction, discounting, flooring and the averaging delay, each as published
    #[test]
    fn rules_match_their_definitions_on_a_matrix_game() {
        let game = matrix_tree(&MATRIX);
        for text in ["cfr", "linear", "dcfr", "plus", "pcfr+", "dcfr+", "pdcfr+", "plus/delay:7", "dcfr/predict", "cfr/predict"] {
            let rule = Rule::parse(text).unwrap();
            let mut solver = Solver::new(&game, Algo::new(rule.clone(), Estimator::Full, 1), 0);
            for _ in 0..40 {
                solver.step();
            }
            let (regrets, sums) = matrix_reference(&rule, 40);
            for player in 0..2 {
                for k in 0..3 {
                    let (got, want) = (solver.regrets[3 * player + k], regrets[player][k]);
                    assert!((got - want).abs() < 1e-9 * want.abs().max(1.0), "{} regret {} {}: {} vs {}", text, player, k, got, want);
                    // P2's infoset has a history per row, and each adds to its sums
                    let (got, want) = (solver.strategy_sums[3 * player + k], sums[player][k] * if player == 1 { 3.0 } else { 1.0 });
                    assert!((got - want).abs() < 1e-9 * want.abs().max(1.0), "{} sum {} {}: {} vs {}", text, player, k, got, want);
                }
            }
            // and the strategy reported as the next one is the one the next iteration plays
            let mut next = vec![];
            solver.current_strategy(&mut next);
            solver.set_strategies(41, [true, true]);
            for k in 0..6 {
                assert!((next[k] - solver.sigma[k]).abs() < 1e-12, "{} next strategy {}: {} vs {}", text, k, next[k], solver.sigma[k]);
            }
        }
    }

    /// With simultaneous updates both players' regrets come from the strategies the
    /// iteration started with, in one walk of the tree
    #[test]
    fn simultaneous_updates_use_the_same_strategies() {
        let game = tree_of("leduc");
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let mut together = Solver::new(&game, full("cfr/sim"), 0);
        together.step();
        assert_eq!(together.touches, game.nodes.len() as u64);
        // alternating with the strategy held at the starting one sees the same thing
        let mut held = Solver::new(&game, full("cfr"), 0);
        held.frozen = Some(game.uniform());
        held.step();
        // and without holding it, P2 has answered a different P1
        let mut alternating = Solver::new(&game, full("cfr"), 0);
        alternating.step();
        let mut differs = false;
        for (infoset, &owner) in game.info_player.iter().enumerate() {
            for a in game.actions(infoset) {
                assert!((together.regrets[a] - held.regrets[a]).abs() < 1e-12);
                if owner == 0 {
                    assert!((together.regrets[a] - alternating.regrets[a]).abs() < 1e-12);
                } else {
                    differs |= (together.regrets[a] - alternating.regrets[a]).abs() > 1e-6;
                }
            }
        }
        assert!(differs);
    }

    /// At a fixed temperature MMD's iterates settle on the strategies that answer each
    /// other's values with a softmax at that temperature (the regularised equilibrium)
    #[test]
    fn mmd_finds_the_regularised_equilibrium_of_a_matrix_game() {
        let game = matrix_tree(&MATRIX);
        for (text, alpha) in [("mmd-fixed:0.2:0.5", 0.5), ("mmd-fixed:0.1:1", 1.0)] {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1), 0);
            for _ in 0..3000 {
                solver.step();
            }
            let mut sigma = vec![];
            solver.current_strategy(&mut sigma);
            let (x, y) = (&sigma[..3], &sigma[3..]);
            let mut row_values = [0.0; 3];
            let mut column_values = [0.0; 3];
            for (row, payoffs) in MATRIX.iter().enumerate() {
                for (column, &payoff) in payoffs.iter().enumerate() {
                    row_values[row] += y[column] * payoff / alpha;
                    column_values[column] -= x[row] * payoff / alpha;
                }
            }
            let mut answer = [0.0; 3];
            softmax(&row_values, &mut answer);
            for k in 0..3 {
                assert!((x[k] - answer[k]).abs() < 1e-9, "{} row {}: {} vs {}", text, k, x[k], answer[k]);
            }
            softmax(&column_values, &mut answer);
            for k in 0..3 {
                assert!((y[k] - answer[k]).abs() < 1e-9, "{} column {}: {} vs {}", text, k, y[k], answer[k]);
            }
        }
    }

    #[test]
    fn phase_7_modifiers_parse_back() {
        for text in [
            "pcfr+/guess:prev", "pcfr+/guess:prev:0.25", "pdcfr+/guess:base:0.5:0.5", "dcfr:2:0.5:1/predict/guess:cur:1:0.5",
            "dcfr:2:0.5:1/local", "plus/floor:3", "dcfr:2:0.5:1+/predict/guess:base/local/floor:0.5",
            "dcfr:2:0.5:1/predict/fit", "pcfr+/guess:cur:1:0.5/local/fit", "dcfr:2:0.5:1/predict/shrink",
            "pcfr+/shrink:3", "dcfr:2:0.5:1/predict/fit/shrink:0.5", "pcfr+/chop:0.1", "pdcfr+/restart:0.01",
            "cfr/sim/greedy", "plus/sim/greedy:0.5", "dcfr+/chop:1/restart:0.5",
            "pcfr+/restart-avg:0.5", "pdcfr+/restart-avg:0.2/extrapolate:10:10", "plus/chop:1/restart-avg:0.8/extrapolate:2:1",
            "pcfr+/restart-avg:0.5:2/extrapolate:10:10/observe", "pdcfr+/restart-avg:0.5/observe",
            "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "pcfr+/restart-avg:0.5/sparse/rollback:3",
            "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/cap:3", "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound",
            "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/rescale",
            "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3", "pcfr+/restart-avg:0.5/mass:2.5/trigger:double",
            "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100",
            "pcfr+/restart-avg:0.5/trigger:double", "pcfr+/restart-avg:0.5/trigger:double:25", "dcfr:2:0.5:1/predict/restart-avg:0.5:1.5",
        ] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert!(!rule.is_basic());
        }
        assert_eq!(Rule::parse("pcfr+/guess:cur").unwrap(), Rule::predictive_plus());
        for bad in ["pcfr+/guess:cur:0.5", "pcfr+/guess:prev:0", "pcfr+/guess:last", "plus/floor:-1", "pcfr+/guess:prev:1:1:1"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        let algo = |rule: &str, estimator: &str| {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 1) }
        };
        assert!(algo("pcfr+/guess:prev", "es").check().is_ok());
        assert!(algo("pcfr+/guess:prev", "full").check().is_err());
        assert!(algo("plus/guess:prev", "es").check().is_err());
        assert!(algo("pcfr+/guess:base", "es").check().is_err());
        assert!(algo("pcfr+/guess:base", "es/predict").check().is_ok());
        assert!(algo("plus/floor:1", "full").check().is_err());
        assert!(algo("pcfr+/fit", "os/predict").check().is_ok());
        assert!(algo("pcfr+/fit", "full").check().is_err());
        assert!(algo("plus/fit", "es").check().is_err());
        assert!(algo("pcfr+/guess:prev/fit", "es").check().is_err());
        assert!(algo("pcfr+/shrink", "os/predict").check().is_ok());
        assert!(algo("pcfr+/shrink", "full").check().is_err());
        assert!(algo("plus/shrink:2", "es").check().is_err());
        assert!(Rule::parse("pcfr+/shrink:0").is_err());
        assert!(algo("pcfr+/chop:0.1", "full").check().is_ok());
        // restarts under sampling: exact checks or doubling, and nothing else
        assert!(algo("dcfr:2:0.5:1/predict/restart-avg:0.5:1.5", "os/predict").check().is_ok());
        assert!(algo("dcfr:2:0.5:1/restart-avg:0.5/trigger:double", "es").check().is_ok());
        assert!(algo("dcfr:2:0.5:1/restart-avg:0.5/trigger:bound", "es").check().is_err());
        assert!(algo("dcfr:2:0.5:1/restart-avg:0.5/extrapolate:10:10", "es").check().is_err());
        assert!(algo("dcfr:2:0.5:1/restart-avg:0.5", "full").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/extrapolate:10:10/trigger:bound", "full").check().is_err());
        assert!(algo("pdcfr+/trigger:bound", "full").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/rescale", "full").check().is_ok());
        // a sampled iterate's NashConv is mostly its noise, too much to scale by
        assert!(algo("dcfr:2:0.5:1/predict/restart-avg:0.5/rescale", "os/predict").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/rescale/trigger:double", "full").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/rescale/observe", "full").check().is_err());
        assert!(algo("pdcfr+/rescale", "full").check().is_err());
        // a scaled prediction with full passes; nothing else about the guess
        assert!(algo("pdcfr+/guess:cur:1:0.5", "full").check().is_ok());
        assert!(algo("pdcfr+/guess:prev", "full").check().is_err());
        assert!(algo("dcfr+/guess:cur:1:0.5", "full").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/mass:3", "full").check().is_ok());
        assert!(algo("pdcfr+/restart-avg:0.5/sparse/trigger:bound/mass:3", "full").check().is_ok());
        assert!(algo("dcfr:2:0.5:1/predict/restart-avg:0.5/mass:3", "os/predict").check().is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/mass:3/observe", "full").check().is_err());
        assert!(algo("pdcfr+/mass:3", "full").check().is_err());
        assert!(Rule::parse("pdcfr+/restart-avg:0.5/mass:0").is_err());
        assert!(Rule::parse("pdcfr+/restart-avg:0.5/mass:-1").is_err());
        assert!(Rule::parse("pdcfr+/restart-avg:0.5/mass:3:0.5").is_err());
        assert!(algo("pdcfr+/restart-avg:0.5/mass:3:100", "full").check().is_ok());
        assert!(algo("pdcfr+/restart-avg:0.5/mass:3:100/trigger:double", "full").check().is_err());
        assert!(Rule::parse("pcfr+/restart-avg:0.5/trigger:double:0").is_err());
        assert!(Rule::parse("pcfr+/restart-avg:0.5/trigger:sometimes").is_err());
        assert!(algo("cfr/chop:0.1", "full").check().is_err());
        assert!(algo("pcfr+/chop:0.1", "es").check().is_err());
        assert!(algo("pdcfr+/restart:1", "full").check().is_ok());
        assert!(algo("cfr/sim/greedy", "full").check().is_ok());
        assert!(algo("cfr/greedy", "full").check().is_err());
        assert!(algo("cfr/sim/greedy", "es").check().is_err());
        assert!(algo("pcfr+/sim/greedy", "full").check().is_err());
        assert!(algo("linear/sim/greedy", "full").check().is_err());
        assert!(algo("plus/sim/greedy/chop:1", "full").check().is_err());
        assert!(Rule::parse("pcfr+/restart:0").is_err());
        assert!(algo("pcfr+/restart-avg:0.5", "full").check().is_ok());
        assert!(algo("pcfr+/restart-avg:0.5", "es").check().is_ok());
        assert!(algo("cfr/restart-avg:0.5", "full").check().is_err());
        assert!(algo("pcfr+/extrapolate:10:10", "full").check().is_err());
        assert!(algo("pcfr+/observe", "full").check().is_err());
        assert!(algo("pcfr+/sparse", "full").check().is_err());
        assert!(algo("pcfr+/rollback:3", "full").check().is_err());
        assert!(algo("pcfr+/restart-avg:0.5/observe/rollback:3", "full").check().is_err());
        assert!(Rule::parse("pcfr+/restart-avg:0.5/rollback:1").is_err());
        assert_eq!(Rule::parse("pcfr+/restart-avg:0.5:1.2").unwrap().label(), "pcfr+/restart-avg:0.5");
        for bad in ["pcfr+/restart-avg:1", "pcfr+/restart-avg:0", "pcfr+/restart-avg:0.5:0.9", "pcfr+/restart-avg:0.5/extrapolate:1:10", "pcfr+/restart-avg:0.5/extrapolate:10:0", "pcfr+/restart-avg:0.5/extrapolate:10"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        assert!(algo("hs-dcfr:30:100/local", "es").check().is_err());
        assert!(algo("mmd", "os/predict").check().is_ok());
        assert!(algo("cfr/sim", "es").check().is_err());
    }

    /// With full passes every infoset is visited every iteration, so its own clock is the
    /// global one
    #[test]
    fn local_clocks_match_the_global_one_with_full_passes() {
        let game = tree_of("leduc");
        for text in ["linear", "dcfr", "pdcfr+", "plus/delay:5", "dcfr/initial:0.5"] {
            let run = |text: &str| {
                let mut solver = Solver::new(&game, Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1), 0);
                for _ in 0..50 {
                    solver.step();
                }
                (solver.regrets, solver.strategy_sums)
            };
            let (global, local) = (run(text), run(&format!("{}/local", text)));
            for (a, b) in global.0.iter().chain(&global.1).zip(local.0.iter().chain(&local.1)) {
                assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{}: {} vs {}", text, a, b);
            }
        }
    }

    /// A floor at no multiple of the noise is regret matching+'s floor at 0; the original
    /// guess's spelled-out form is the original guess
    #[test]
    fn the_new_modifiers_reduce_to_the_old_rules() {
        let game = tree_of("leduc");
        let run = |rule: &str, estimator: &str| {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            let mut solver = Solver::new(&game, Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 10) }, 4);
            for _ in 0..20_000 {
                solver.step();
            }
            (solver.regrets, solver.strategy_sums)
        };
        for (old, new, estimator) in [
            ("plus", "plus/floor:0", "os/predict"),
            ("dcfr+", "dcfr:1.5:-:4/floor:0", "es"),
            ("pcfr+", "pcfr+/guess:cur:1:1", "es/predict"),
        ] {
            let (a, b) = (run(old, estimator), run(new, estimator));
            assert_eq!(a, b, "{} vs {}", old, new);
        }
        // a guess scaled to nothing is no guess
        let (none, zero) = (run("plus", "es/predict"), run("plus/predict/guess:prev:1:0", "es/predict"));
        assert_eq!(none.0, zero.0);
    }

    /// The new rules still get to an equilibrium under sampling
    #[test]
    fn phase_7_rules_converge_on_kuhn() {
        let game = tree_of("kuhn");
        for (rule, estimator, batch) in [
            ("pcfr+/guess:prev", "es", 10),
            ("pcfr+/guess:prev:0.2", "os/predict", 10),
            ("pdcfr+/guess:base", "es/predict", 10),
            ("pdcfr+/guess:base:0.5", "os/predict", 100),
            ("dcfr:2:0.5:1/predict/guess:cur:1:0.5", "os/predict", 100),
            ("dcfr/local", "es", 1),
            ("dcfr:2:0.5:1/local", "os/predict", 100),
            ("plus/floor:2", "es", 1),
            ("dcfr:2:0.5:1/floor:3", "os/predict", 100),
            ("pcfr+/fit", "es", 10),
            ("dcfr:2:0.5:1/predict/fit", "os/predict", 100),
            ("pcfr+/shrink", "es", 10),
            ("dcfr:2:0.5:1/predict/shrink", "os/predict", 100),
        ] {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            let algo = Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, batch) };
            let mut solver = Solver::new(&game, algo, 9);
            for _ in 0..300_000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < 0.02, "{} {:?} {:?}: {}", rule, estimator, baseline, e);
        }
    }

    /// A fitted guess's scale stays within [0, 1], and the noise of outcome sampling on
    /// Leduc pulls it below 1 somewhere
    #[test]
    fn fitted_scales_stay_in_range() {
        let game = tree_of("leduc");
        let (estimator, baseline) = Algo::parse_estimator("os/predict").unwrap();
        let algo = Algo { baseline, ..Algo::new(Rule::parse("dcfr:2:0.5:1/predict/fit").unwrap(), estimator, 10) };
        let mut solver = Solver::new(&game, algo, 3);
        for _ in 0..200_000 {
            solver.step();
        }
        let scales: Vec<f64> = (0..game.infosets()).map(|i| solver.guess_scale(i)).collect();
        assert!(scales.iter().all(|&s| (0.0..=1.0).contains(&s)));
        assert!(scales.iter().any(|&s| s < 0.5), "{:?}", scales);
    }

    /// A shrunk guess's scale stays within [0, 1], and more weight on the noise shrinks it
    /// further
    #[test]
    fn shrunk_scales_fall_with_the_noise_weight() {
        let game = tree_of("leduc");
        let (estimator, baseline) = Algo::parse_estimator("os/predict").unwrap();
        let mut means = vec![];
        for rule in ["dcfr:2:0.5:1/predict/shrink:0.1", "dcfr:2:0.5:1/predict/shrink:10"] {
            let algo = Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 10) };
            let mut solver = Solver::new(&game, algo, 3);
            for _ in 0..100_000 {
                solver.step();
            }
            let scales: Vec<f64> = (0..game.infosets()).map(|i| solver.guess_scale(i)).collect();
            assert!(scales.iter().all(|&s| (0.0..=1.0).contains(&s)));
            means.push(scales.iter().sum::<f64>() / scales.len() as f64);
        }
        assert!(means[1] < means[0], "{:?}", means);
    }

    /// The chopped orthant's projection: the positive parts when they reach the level,
    /// otherwise a point at exactly the level that keeps the order of the values
    #[test]
    fn chopping_projects_onto_the_chopped_orthant() {
        let mut v = [3.0, -1.0, 0.5];
        chop(&mut v, 2.0);
        assert_eq!(v, [3.0, 0.0, 0.5]);
        let mut v = [0.2, -1.0, 0.1, 0.0];
        chop(&mut v, 1.0);
        assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{:?}", v);
        assert!(v.iter().all(|&x| x >= 0.0));
        assert!(v[0] > v[2] && v[2] > v[3] && v[3] >= v[1], "{:?}", v);
        let mut v = [0.0; 3];
        chop(&mut v, 3.0);
        assert_eq!(v, [1.0; 3]);
    }

    /// With a level of 0 chopping is the floor, so `/chop:0` is the rule it modifies: to
    /// the last bit with prediction, and up to rounding without (the regrets are then
    /// summed over an infoset's histories before they are added)
    #[test]
    fn chopping_at_zero_changes_nothing() {
        let game = tree_of("leduc");
        let run = |rule: &str, steps: usize| {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            for _ in 0..steps {
                solver.step();
            }
            (solver.regrets.clone(), solver.strategy_sums.clone())
        };
        assert_eq!(run("pcfr+", 50), run("pcfr+/chop:0", 50));
        // a few iterations, before the floor's switching can amplify the rounding
        let (a, b) = (run("dcfr+", 5), run("dcfr+/chop:0", 5));
        for (x, y) in a.0.iter().chain(&a.1).zip(b.0.iter().chain(&b.1)) {
            assert!((x - y).abs() <= 1e-12 * (1.0 + x.abs()), "{} {}", x, y);
        }
    }

    #[test]
    fn stabilised_and_greedy_rules_converge_on_kuhn() {
        let game = tree_of("kuhn");
        // greedy weights need simultaneous updates, which on their own are about ten
        // times behind alternating ones here
        for (rule, bound) in [("pcfr+/chop:0.1", 2e-3), ("pdcfr+/chop:1", 2e-3), ("pcfr+/restart:0.01", 2e-3),
                              ("pdcfr+/restart:0.1", 2e-3), ("cfr/sim/greedy", 1e-2), ("plus/sim/greedy:0.5", 1e-2)] {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            for _ in 0..2000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < bound, "{}: {}", rule, e);
        }
    }

    /// Restarts from the average or an extrapolation still converge on Kuhn, and on a
    /// small game with a flat equilibrium, where the rules they modify crawl, they reach
    /// rounding error; the checks they make are counted
    #[test]
    fn restarts_from_the_average_converge() {
        let nash_conv = |game: &GameTree, solver: &Solver| -> f64 {
            let mut evaluator = Evaluator::new(game);
            let mut sigma = vec![];
            solver.current_strategy(&mut sigma);
            let mut best = evaluator.exploitability(&sigma).nash_conv();
            solver.average_strategy(&mut sigma);
            best = best.min(evaluator.exploitability(&sigma).nash_conv());
            if let Some(point) = solver.restart_point() {
                best = best.min(evaluator.exploitability(point).nash_conv());
            }
            best
        };
        let run = |game: &GameTree, rule: &str, work: u64| {
            let mut solver = Solver::new(game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            while solver.steps + solver.checks < work {
                solver.step();
            }
            (nash_conv(game, &solver), solver.checks, solver.restarts)
        };
        let kuhn = tree_of("kuhn");
        for rule in ["pcfr+/restart-avg:0.5", "pcfr+/restart-avg:0.5/extrapolate:10:10", "pdcfr+/restart-avg:0.5/extrapolate:5:3", "plus/restart-avg:0.5",
                     "pcfr+/restart-avg:0.5/extrapolate:10:10/sparse", "pcfr+/restart-avg:0.5/extrapolate:10:10/rollback:1.5",
                     "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/rescale", "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3",
                     "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:2"] {
            let (gap, checks, restarts) = run(&kuhn, rule, 2000);
            assert!(gap < 1e-3, "{}: {}", rule, gap);
            assert!(checks > 0 && restarts > 0, "{}: {} checks, {} restarts", rule, checks, restarts);
        }
        let duel = crate::lab::games::build("duel:seed=11", 1).unwrap();
        let (plain, checks, _) = run(&duel, "pcfr+", 2000);
        assert_eq!(checks, 0);
        let (restarted, ..) = run(&duel, "pcfr+/restart-avg:0.5/extrapolate:10:10", 2000);
        assert!(plain > 1e-5 && restarted < 1e-12, "{} {}", plain, restarted);
        // observing leaves the run as it was: the same regrets as the rule it modifies
        let regrets = |rule: &str| {
            let mut solver = Solver::new(&duel, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.restarts)
        };
        let (plain, observed) = (regrets("pcfr+"), regrets("pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/observe"));
        assert_eq!(plain.0, observed.0);
        assert!(observed.1 > 0);
        // a cap of no restarts is the rule it modifies
        let (plain, capped) = (regrets("pdcfr+"), regrets("pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/cap:0"));
        assert_eq!(plain, capped);
        // a cap stops the restarts, and the checks with them
        let mut solver = Solver::new(&duel, Algo::new(Rule::parse("pcfr+/restart-avg:0.5/extrapolate:10:10/cap:2").unwrap(), Estimator::Full, 1), 1);
        for _ in 0..2000 {
            solver.step();
        }
        let checks = solver.checks;
        assert_eq!(solver.restarts - solver.resets, 2);
        for _ in 0..100 {
            solver.step();
        }
        assert_eq!(solver.checks, checks);
        // the cheap triggers restart without evaluating anything
        for rule in ["pcfr+/restart-avg:0.5/trigger:bound", "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound", "pcfr+/restart-avg:0.5/trigger:double"] {
            let (gap, checks, restarts) = run(&kuhn, rule, 2000);
            assert!(gap < 1e-3, "{}: {}", rule, gap);
            assert!(checks == 0 && restarts > 0, "{}: {} checks, {} restarts", rule, checks, restarts);
        }
    }

    /// With simultaneous updates, the regret bound holds: the average since the last restart
    /// is no further from equilibrium than the bound says
    #[test]
    fn the_regret_bound_bounds_the_average() {
        for name in ["kuhn", "leduc"] {
            let game = tree_of(name);
            // a share so small that it never restarts
            let mut solver = Solver::new(&game, Algo::new(Rule::parse("plus/sim/restart-avg:0.000001:1.5/trigger:bound").unwrap(), Estimator::Full, 1), 1);
            let mut evaluator = Evaluator::new(&game);
            for _ in 0..200 {
                solver.step();
                let state = solver.renewal.as_ref().unwrap();
                let bound: f64 = (0..game.infosets()).map(|i| state.regrets[game.actions(i)].iter().fold(0.0f64, |m, &r| m.max(r))).sum::<f64>() / state.count as f64;
                let mut current = vec![];
                solver.current_strategy(&mut current);
                let mut average = vec![];
                solver.strategy_from(&state.sums, &current, &mut average);
                let gap = evaluator.exploitability(&average).nash_conv();
                assert!(gap <= bound * (1.0 + 1e-9) + 1e-12, "{} after {}: NashConv {} over the bound {}", name, state.count, gap, bound);
            }
            assert_eq!(solver.restarts, 0);
        }
    }

    /// Restarts under sampling: with a cap of none the run is the rule's own, bit for bit;
    /// with exact checks and with doubling they restart, and converge
    #[test]
    fn sampled_restarts() {
        let game = tree_of("leduc");
        let run = |rule: &str, estimator: &str, traversals: u64| {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            let algo = Algo { baseline, ..Algo::new(Rule::parse(rule).unwrap(), estimator, 100) };
            let mut solver = Solver::new(&game, algo, 3);
            for _ in 0..traversals {
                solver.step();
            }
            solver
        };
        for estimator in ["es", "os/predict"] {
            let plain = run("dcfr:2:0.5:1/predict", estimator, 20_000);
            let capped = run("dcfr:2:0.5:1/predict/restart-avg:0.5:1.5/cap:0", estimator, 20_000);
            assert_eq!(plain.regrets, capped.regrets, "{}", estimator);
            assert_eq!(plain.strategy_sums, capped.strategy_sums, "{}", estimator);
            assert_eq!(capped.checks, 0);
            for rule in ["dcfr:2:0.5:1/predict/restart-avg:0.5:1.5", "dcfr:2:0.5:1/restart-avg:0.5/trigger:double", "pcfr+/restart-avg:0.5:1.5"] {
                let solver = run(rule, estimator, 200_000);
                assert!(solver.restarts > 0, "{} {}: no restarts", rule, estimator);
                let mut evaluator = Evaluator::new(&game);
                let mut sigma = vec![];
                solver.average_strategy(&mut sigma);
                let mut gap = evaluator.exploitability(&sigma).nash_conv();
                if let Some(point) = solver.restart_point() {
                    gap = gap.min(evaluator.exploitability(point).nash_conv());
                }
                // (plain `pcfr+` is at about 0.13 here)
                assert!(gap < 0.2, "{} {}: {}", rule, estimator, gap);
            }
        }
    }

    /// Sampled MMD at a fixed temperature, with batches big enough to average the noise
    /// out, settles near the regularised equilibrium full passes find; annealed, its last
    /// iterate heads for Kuhn's equilibrium
    #[test]
    fn sampled_mmd_follows_the_full_one() {
        let game = matrix_tree(&MATRIX);
        let mut full = Solver::new(&game, Algo::new(Rule::parse("mmd-fixed:0.2:0.5").unwrap(), Estimator::Full, 1), 0);
        for _ in 0..3000 {
            full.step();
        }
        let mut want = vec![];
        full.current_strategy(&mut want);
        for estimator in ["es", "os/predict", "cs/predict"] {
            let (estimator, baseline) = Algo::parse_estimator(estimator).unwrap();
            let algo = Algo { baseline, ..Algo::new(Rule::parse("mmd-fixed:0.2:0.5").unwrap(), estimator, 2000) };
            let mut solver = Solver::new(&game, algo, 2);
            for _ in 0..2 * 2000 * 300 {
                solver.step();
            }
            let mut got = vec![];
            solver.current_strategy(&mut got);
            for k in 0..6 {
                assert!((got[k] - want[k]).abs() < 0.03, "{:?} {:?} action {}: {} vs {}", estimator, baseline, k, got[k], want[k]);
            }
        }
        let kuhn = tree_of("kuhn");
        let algo = Algo { baseline: Baseline::Predictive, ..Algo::new(Rule::parse("mmd").unwrap(), Estimator::External, 100) };
        let mut solver = Solver::new(&kuhn, algo, 5);
        for _ in 0..400_000 {
            solver.step();
        }
        let mut sigma = vec![];
        solver.current_strategy(&mut sigma);
        let e = Evaluator::new(&kuhn).exploitability(&sigma).exploitability();
        assert!(e < 0.03, "sampled annealed MMD's last iterate on Kuhn: {}", e);
    }

    /// Every rule gets to an equilibrium of Kuhn poker (value -1/18 to P1) and makes
    /// headway on Leduc; the bounds are loose, to catch a rule that is broken, not slow
    #[test]
    fn every_rule_converges() {
        let kuhn = tree_of("kuhn");
        let leduc = tree_of("leduc");
        // NashConv of the better of the average and the last iterate after 2000 iterations
        let run = |game: &GameTree, text: &str| {
            let rule = Rule::parse(text).unwrap().with_horizon(2000);
            let mut solver = Solver::new(game, Algo::new(rule, Estimator::Full, 1), 0);
            for _ in 0..2000 {
                solver.step();
            }
            let mut evaluator = Evaluator::new(game);
            let mut sigma = vec![];
            solver.average_strategy(&mut sigma);
            let average = evaluator.exploitability(&sigma);
            solver.current_strategy(&mut sigma);
            let last = evaluator.exploitability(&sigma);
            if average.nash_conv() <= last.nash_conv() { average } else { last }
        };
        for (text, kuhn_bound, leduc_bound) in [
            ("cfr/sim", 0.02, 0.1),
            ("plus/delay:500", 1e-3, 1e-3),
            ("pcfr+", 1e-6, 5e-3),
            ("dcfr+", 1e-3, 1e-3),
            ("pdcfr+", 1e-6, 5e-3),
            ("dcfr/predict", 1e-3, 5e-3),
            ("hs-dcfr", 1e-3, 1e-3),
            ("hs-dcfr/eq3", 1e-3, 2e-3),
            ("hs-pcfr+", 1e-6, 5e-3),
            ("mmd", 0.02, 0.2),
            ("mmd:1:5", 0.1, 0.2),
            ("mmd-moving", 0.02, 0.1),
        ] {
            let result = run(&kuhn, text);
            assert!(result.nash_conv() < kuhn_bound, "{} on Kuhn: {}", text, result.nash_conv());
            assert!((result.profile_value + 1.0 / 18.0).abs() < kuhn_bound, "{} on Kuhn: value {}", text, result.profile_value);
            let result = run(&leduc, text);
            assert!(result.nash_conv() < leduc_bound, "{} on Leduc: {}", text, result.nash_conv());
        }
    }
    /// Topic 16's rules and modifiers parse back, are refused where they don't apply, and
    /// reduce to the rules they modify where they should
    #[test]
    fn topic_16_labels() {
        for text in ["pcfr+/apc:5", "wpcfr+/apc:9", "wpcfr+", "pdcfr+/apc:9", "pcfr+/ir", "pdcfr+/ir", "pcfr+/mi", "pcfr+/mi:local",
                     "pcfr+/mi:10", "pcfr+/mi:0.5:local", "pcfr+/chop:1:abs", "pcfr+/restart:0.1:abs",
                     "pcfr+/chop:1:abs/restart-avg:0.5:1/trigger:step/unit:1:abs/restart-cur",
                     "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step/unit:3:abs"] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
            assert!(!rule.is_basic());
        }
        assert_eq!(Rule::parse("wpcfr+").unwrap(), Rule::weighted_predictive_plus());
        for bad in ["pcfr+/apc:-1", "pcfr+/mi:0", "pcfr+/mi:x", "pcfr+/chop:0:abs", "pcfr+/restart:0:abs", "pcfr+/ir:2"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let sampled = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::External, 1);
        assert!(full("plus/apc:5").check().is_err());
        assert!(sampled("pcfr+/apc:5").check().is_err());
        assert!(full("dcfr/predict/ir").check().is_err());
        assert!(full("pcfr+/ir/chop:1").check().is_err());
        assert!(full("pcfr+/mi/restart:1").check().is_err());
        assert!(full("pcfr+/mi/ir").check().is_err());
        assert!(full("plus/mi").check().is_err());
        assert!(sampled("pcfr+/ir").check().is_err());
        assert!(full("pcfr+/restart-cur").check().is_err());
        assert!(full("pcfr+/restart-avg:0.5/restart-cur").check().is_err());
        assert!(full("pcfr+/restart-avg:0.5/trigger:step/restart-cur").check().is_ok());
        // a largest alpha of 0 is PCFR+ to the last bit, and a chop by abs at a level no
        // regret sum ever falls to... is not: it starts at the floor, so compare only apc
        let game = tree_of("leduc");
        let run = |rule: &str| {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            for _ in 0..50 {
                solver.step();
            }
            (solver.regrets.clone(), solver.strategy_sums.clone())
        };
        assert_eq!(run("pcfr+"), run("pcfr+/apc:0"));
        assert_eq!(run("pdcfr+"), run("pdcfr+/apc:0"));
    }

    /// APCFR+'s alpha: its running sums are what a direct computation from the passes gives,
    /// and the scale stays within [1 / (1 + AMAX), 1]
    #[test]
    fn apc_follows_its_sums() {
        let game = tree_of("leduc");
        let mut solver = Solver::new(&game, Algo::new(Rule::parse("pcfr+/apc:5").unwrap(), Estimator::Full, 1), 1);
        let (mut num, mut den) = (vec![0.0; game.infosets()], vec![0.0; game.infosets()]);
        let mut last_instant = vec![0.0; game.num_actions()];
        for _ in 0..40 {
            let before = solver.regrets.clone();
            solver.step();
            for infoset in 0..game.infosets() {
                for a in game.actions(infoset) {
                    num[infoset] += (solver.instant[a] - last_instant[a]).powi(2);
                    den[infoset] += (solver.regrets[a] - before[a]).powi(2);
                }
            }
            last_instant.clone_from(&solver.instant);
        }
        for infoset in 0..game.infosets() {
            assert!((solver.apc_num[infoset] - num[infoset]).abs() <= 1e-9 * (1.0 + num[infoset]), "{}", infoset);
            assert!((solver.apc_den[infoset] - den[infoset]).abs() <= 1e-9 * (1.0 + den[infoset]), "{}", infoset);
            let scale = solver.guess_scale(infoset);
            assert!(scale >= 1.0 / 6.0 - 1e-12 && scale <= 1.0, "{}", scale);
        }
        assert!((0..game.infosets()).any(|i| solver.guess_scale(i) < 0.9));
    }

    /// wpcfr+'s discount is w(from) / w(to) with w(t) = t^1.5 / (500 + t^1.5), so the regrets
    /// as stored are the weighted sum over the latest weight
    #[test]
    fn apdcfr_weights() {
        let rule = Rule::weighted_predictive_plus();
        let w = |t: f64| t.powf(1.5) / (500.0 + t.powf(1.5));
        for (from, to) in [(1, 2), (1, 10), (7, 8), (100, 1000)] {
            let (p, n) = rule.discount(from, to);
            assert!((p - w(from as f64) / w(to as f64)).abs() < 1e-12 && p == n);
        }
        let (a, _) = rule.discount(3, 5);
        let (b, _) = rule.discount(5, 9);
        let (c, _) = rule.discount(3, 9);
        assert!((a * b - c).abs() < 1e-12);
    }

    /// IR-PCFR+: gamma solves its equation, the point played keeps the regrets' L2 norm, and
    /// each infoset's norm never falls from one update to the next
    #[test]
    fn ir_keeps_the_norm() {
        let mut rng = FastRng::from_seed(3);
        for _ in 0..200 {
            let n = 2 + (rng.next_f64() * 5.0) as usize;
            let y: Vec<f64> = (0..n).map(|_| 4.0 * rng.next_f64() - 2.0).collect();
            let norm2 = 0.01 + 3.0 * rng.next_f64();
            let gamma = ir_gamma(&y, norm2);
            let got: f64 = y.iter().map(|&v| (v - gamma).max(0.0).powi(2)).sum();
            assert!((got - norm2).abs() <= 1e-9 * norm2, "{:?} {} {}", y, norm2, got);
        }
        let game = tree_of("leduc");
        let mut solver = Solver::new(&game, Algo::new(Rule::parse("pcfr+/ir").unwrap(), Estimator::Full, 1), 1);
        let norms = |s: &Solver| -> Vec<f64> { (0..game.infosets()).map(|i| s.regrets[game.actions(i)].iter().map(|r| r * r).sum::<f64>().sqrt()).collect() };
        let mut before = norms(&solver);
        let mut shifted = 0;
        for _ in 0..300 {
            solver.step();
            let now = norms(&solver);
            for (i, (&b, &a)) in before.iter().zip(&now).enumerate() {
                assert!(a >= b * (1.0 - 1e-9), "infoset {}: {} after {}", i, a, b);
            }
            shifted += solver.ir_shift.iter().filter(|&&s| s != 0.0).count();
            before = now;
        }
        assert!(shifted > 0);
        // PCFR+'s norm does fall somewhere in the same run
        let mut plain = Solver::new(&game, Algo::new(Rule::predictive_plus(), Estimator::Full, 1), 1);
        let mut before = norms(&plain);
        let mut fell = false;
        for _ in 0..300 {
            plain.step();
            let now = norms(&plain);
            fell |= before.iter().zip(&now).any(|(&b, &a)| a < b * (1.0 - 1e-6));
            before = now;
        }
        assert!(fell);
    }

    /// MI-SPCFR+ and the absolute chop keep every infoset's regret sum at the floor or above,
    /// the floor never falls, and the global floor grows by the test summed over infosets
    #[test]
    fn floors_hold() {
        let game = tree_of("leduc");
        for rule in ["pcfr+/mi", "pcfr+/mi:local", "pcfr+/mi:100", "pcfr+/chop:0.5:abs"] {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
            let mut levels: Vec<f64> = (0..game.infosets()).map(|i| solver.chop_level(i).unwrap()).collect();
            for _ in 0..200 {
                solver.step();
                for infoset in 0..game.infosets() {
                    let level = solver.chop_level(infoset).unwrap();
                    assert!(level >= levels[infoset]);
                    levels[infoset] = level;
                    let range = game.actions(infoset);
                    assert!(solver.regrets[range.clone()].iter().all(|&r| r >= 0.0));
                    // the update was projected at the level before any growth this iteration
                    let sum: f64 = solver.regrets[range].iter().sum();
                    let floor = if rule.contains("mi") { 1.0 / rule.strip_prefix("pcfr+/mi:").and_then(|e| e.parse::<f64>().ok()).unwrap_or(1.0) } else { 0.5 };
                    assert!(sum >= floor * (1.0 - 1e-12), "{}: infoset {} sum {}", rule, infoset, sum);
                }
            }
            if rule.contains("mi") {
                assert!(solver.mi_growths > 0, "{}", rule);
                let (last, growths, top) = solver.floor_summary().unwrap();
                assert!(last >= 1 && last <= 200 && growths == solver.mi_growths && top >= 1.0 / 100.0);
            }
        }
        // the global test by hand on one iteration: grows iff the summed |dF|^2 beats the
        // summed movement
        let mut solver = Solver::new(&game, Algo::new(Rule::parse("pcfr+/mi").unwrap(), Estimator::Full, 1), 1);
        for _ in 0..30 {
            let count = solver.mi_count;
            let (prev, point) = (solver.instant.clone(), solver.mi_point.clone());
            let base = solver.regrets.clone();
            let level = count;
            solver.step();
            let (mut df, mut moved) = (0.0, 0.0);
            for infoset in 0..game.infosets() {
                let range = game.actions(infoset);
                let mut z: Vec<f64> = range.clone().map(|a| base[a] + prev[a]).collect();
                chop(&mut z, level);
                for (k, a) in range.enumerate() {
                    df += (solver.instant[a] - prev[a]).powi(2);
                    moved += 0.25 * ((base[a] - point[a]).powi(2) + (base[a] - z[k]).powi(2));
                }
            }
            assert_eq!(solver.mi_count > count, df > moved, "df {} moved {}", df, moved);
        }
    }

    /// Cai et al.'s restart (`/unit:K:abs/restart-cur`) keeps the current iterate and sets
    /// each infoset's regret sum to K; the absolute Stable restart resets to its level
    #[test]
    fn current_restarts_and_absolute_levels() {
        let game = tree_of("leduc");
        let rule = "pcfr+/chop:1:abs/restart-avg:0.5:1/trigger:step/unit:1:abs/restart-cur";
        let mut solver = Solver::new(&game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
        let mut seen = 0;
        for _ in 0..400 {
            let mut before = vec![];
            solver.current_strategy(&mut before);
            let restarts = solver.restarts;
            solver.step();
            if solver.restarts > restarts {
                seen += 1;
                // the restart kept the strategy the iteration ended with: the answer is it
                let mut after = vec![];
                let answer = solver.restart_point().unwrap().to_vec();
                for infoset in 0..game.infosets() {
                    let range = game.actions(infoset);
                    let sum: f64 = solver.regrets[range.clone()].iter().sum();
                    assert!((sum - 1.0).abs() < 1e-12, "{}", sum);
                    for a in range {
                        assert!((solver.regrets[a] - answer[a]).abs() < 1e-12);
                    }
                }
                solver.current_strategy(&mut after);
                for (x, y) in after.iter().zip(&answer) {
                    // the guess was dropped, so the point played is the regrets' own
                    assert!((x - y).abs() < 1e-12);
                }
            }
        }
        assert!(seen > 0);
        let mut solver = Solver::new(&game, Algo::new(Rule::parse("pcfr+/restart:0.25:abs").unwrap(), Estimator::Full, 1), 1);
        solver.step();
        // every infoset's regrets start below 0.25 after one pass somewhere: reset to it
        assert!((0..game.infosets()).any(|i| solver.regrets[game.actions(i)].iter().all(|&r| r == 0.25)));
    }

    #[test]
    fn topic_16_rules_converge() {
        let kuhn = tree_of("kuhn");
        let leduc = tree_of("leduc");
        for (rule, kuhn_bound, leduc_bound) in [
            ("pcfr+/guess:cur:1:0.3333333333", 1e-6, 2e-3),
            ("pcfr+/apc:5", 1e-6, 2e-3),
            ("wpcfr+/apc:9", 1e-4, 2e-3),
            ("pcfr+/ir", 1e-6, 2e-3),
            ("pcfr+/mi", 1e-4, 5e-3),
            ("pcfr+/chop:1:abs", 1e-5, 2e-3),
            ("pcfr+/restart:1:abs", 1e-5, 5e-3),
            ("pcfr+/chop:1:abs/restart-avg:0.5:1/trigger:step/unit:1:abs/restart-cur", 1e-5, 5e-3),
        ] {
            for (game, bound) in [(&kuhn, kuhn_bound), (&leduc, leduc_bound)] {
                let mut solver = Solver::new(game, Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1), 1);
                while solver.steps + solver.checks < 2000 {
                    solver.step();
                }
                let mut evaluator = Evaluator::new(game);
                let mut sigma = vec![];
                solver.average_strategy(&mut sigma);
                let mut gap = evaluator.exploitability(&sigma).nash_conv();
                solver.current_strategy(&mut sigma);
                gap = gap.min(evaluator.exploitability(&sigma).nash_conv());
                if let Some(point) = solver.restart_point() {
                    gap = gap.min(evaluator.exploitability(point).nash_conv());
                }
                assert!(gap < bound, "{} on {}: {}", rule, game.name, gap);
            }
        }
    }

    /// Audit finding 6: shrinks without a cap drive the product of pace factors down by a
    /// factor each pass; it stops at PACE_MIN, so the undo's inverse stays finite (before,
    /// it fell to 0 after about 1,100 halvings and the undo made regrets inf or NaN)
    #[test]
    fn pace_product_stays_above_its_floor() {
        let game = tree_of("kuhn");
        let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:1e9:0:0.1").unwrap();
        let mut solver = Solver::new(&game, Algo::new(rule, Estimator::Full, 1), 0);
        for _ in 0..3000 {
            solver.step();
        }
        let least = solver.pace_factor.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(least < 1e-150, "the floor was never approached: {}", least);
        assert!(solver.pace_factor.iter().all(|&f| f >= PACE_MIN * (1.0 - 1e-9) && f.is_finite()), "{:?}", solver.pace_factor);
        assert!(solver.regrets.iter().all(|r| r.is_finite()));
        // the undo at a restart multiplies by the inverse: finite
        solver.algo.rule.pace_undo = true;
        let mut target = vec![];
        solver.current_strategy(&mut target);
        solver.restart_from(&target, 1.0);
        assert!(solver.regrets.iter().all(|r| r.is_finite()), "{:?}", solver.regrets);
        assert!(solver.pace_factor.iter().all(|&f| f == 1.0));
    }

    /// `/margin:M`: labels read back, it needs a pace or restarts, M = 0 is the plain rule
    /// bit for bit, and with M every shrink is by a factor below 1 - M (audit finding 7)
    #[test]
    fn margin() {
        let ucf = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("{}/margin:0.000000001", ucf);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.margin, Some(1e-9));
        assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        for bad in ["/margin:-1", "/margin:0.1", "/margin:x", "/margin:nan"] {
            assert!(Rule::parse(&format!("{}{}", ucf, bad)).is_err(), "{}", bad);
        }
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        assert!(full("pdcfr+/margin:0.001").check().is_err());
        assert!(full("pdcfr+/restart-avg:0.5/margin:0.001").check().is_ok());
        let game = tree_of("leduc");
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            while solver.steps + solver.checks < 400 {
                solver.step();
            }
            (solver.regrets.clone(), solver.paced_down, solver.restarts, solver.resets)
        };
        let (plain, zero) = (run(ucf), run(&format!("{}/margin:0", ucf)));
        assert!(plain.0.iter().zip(&zero.0).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!((plain.1, plain.2, plain.3), (zero.1, zero.2, zero.3));
        let m = 1e-3;
        let mut solver = Solver::new(&game, full(&format!("{}/margin:{}", ucf, m)), 0);
        let mut shrinks = 0;
        while solver.steps + solver.checks < 400 {
            let (before, restarts) = (solver.pace_factor.clone(), solver.restarts);
            solver.step();
            if solver.restarts == restarts {
                for (a, b) in before.iter().zip(&solver.pace_factor) {
                    if b < a {
                        assert!(b / a < 1.0 - m * (1.0 - 1e-9), "a shrink by {}", b / a);
                        shrinks += 1;
                    }
                }
            }
        }
        assert!(shrinks > 0 && solver.restarts > 0);
    }

    /// `/precise`: labels read back, it needs restarts, and its restart checks give a run
    /// that solves as well as the plain one
    #[test]
    fn precise_restart_checks() {
        let ucf = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let rule = Rule::parse(&format!("{}/margin:0.001/precise", ucf)).unwrap();
        assert!(rule.precise);
        assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        assert!(Algo::new(Rule::parse("pdcfr+/precise").unwrap(), Estimator::Full, 1).check().is_err());
        let game = tree_of("leduc");
        let mut gaps = vec![];
        for text in [ucf.to_string(), format!("{}/precise", ucf)] {
            let mut solver = Solver::new(&game, Algo::new(Rule::parse(&text).unwrap(), Estimator::Full, 1), 0);
            while solver.steps + solver.checks < 500 {
                solver.step();
            }
            assert!(solver.restarts > 0, "{}", text);
            let mut sigma = vec![];
            solver.average_strategy(&mut sigma);
            let mut gap = Evaluator::new(&game).nash_conv(&sigma);
            if let Some(point) = solver.restart_point() {
                gap = gap.min(Evaluator::new(&game).nash_conv(point));
            }
            gaps.push(gap);
        }
        assert!(gaps[1] < 1e-2 && gaps[0] < 1e-2, "{:?}", gaps);
    }

    /// FREE from flips (topic 14 follow-up 3): the label reads back, bad specs are refused, it
    /// needs a cap; its history is the last W flips, counted by hand; FRAC 1 (more than W
    /// flips in W passes: never) is the cap alone, to the last bit; with FRAC 0 it frees
    /// shrinks, and only infosets freed at some pass fall below 1/CAP
    #[test]
    fn pace_free_from_flips() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeflip:0.2:20{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert_eq!(rule.pace_free_flip, Some((0.2, 20)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacefreeflip:0.2:20{}", t)).check().is_err());
        for spec in ["0.2", "1.5:20", "-0.1:20", "0.2:0", "0.2:65", "x:20", "0.2:20:1"] {
            assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeflip:{}{}", spec, t)).is_err(), "{}", spec);
        }
        let game = tree_of("leduc");
        let n = game.infosets();
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let run = |text: &str| {
            let mut solver = Solver::new(&game, full(text), 0);
            for _ in 0..300 {
                solver.step();
            }
            (solver.regrets.clone(), solver.pace_factor.clone())
        };
        let (cap, _) = run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4{}", t));
        assert!(same(&cap, &run(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeflip:1:20{}", t)).0));
        // by hand: the history, and which infosets were ever free
        let mut solver = Solver::new(&game, full(&format!("pdcfr+/gainp:10:0.6/pace:0.4:undo/pacecap:4/pacefreeflip:0:5{}", t)), 0);
        let mut hist = vec![Vec::<bool>::new(); n];
        let mut ever_free = vec![false; n];
        let mut below = 0;
        for _ in 0..300 {
            solver.step();
            for i in 0..n {
                hist[i].push(solver.pace_flip[i]);
                let last: Vec<bool> = hist[i].iter().rev().take(5).cloned().collect();
                let bits = last.iter().enumerate().fold(0u64, |b, (k, &f)| b | ((f as u64) << k));
                assert_eq!(solver.pace_free_flips[i], bits, "{}", i);
                ever_free[i] |= bits != 0;
                if solver.pace_factor[i] * 4.0 < 1.0 - 1e-12 {
                    below += 1;
                    assert!(ever_free[i], "{}: {}", i, solver.pace_factor[i]);
                }
            }
        }
        assert!(below > 0 && ever_free.iter().any(|&f| f) && ever_free.iter().any(|&f| !f));
    }

    /// Growth only where the guess is off (topic 14 follow-up 4): the label reads back, it
    /// needs /pacegrow; every growth on this run is at an infoset whose g, as the pass left
    /// it, is at least 2C (the gain's hold sets its guess's scale to 0)
    #[test]
    fn pace_grown_where_off() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5/pacegrowoff{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert!(rule.pace_grow_off);
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(full(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrowoff{}", t)).check().is_err());
        assert!(Rule::parse(&format!("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:8:10:1.5/pacegrowoff:1{}", t)).is_err());
        let game = tree_of("leduc");
        for c in [0.6, 0.2] {
            let text = format!("pdcfr+/gainp:10:{}/pace:0.1:undo/pacegrow:1:2:1.5:1000/pacegrowoff{}", c, t);
            let mut solver = Solver::new(&game, full(&text), 0);
            let mut checked = 0;
            for _ in 0..400 {
                let grown = solver.pace_grown.clone();
                let restarts = solver.restarts;
                solver.step();
                if solver.restarts != restarts {
                    continue;
                }
                for i in 0..game.infosets() {
                    if solver.pace_grown[i] > grown[i] {
                        let g = solver.gain_k[i] / solver.pace_before[i];
                        assert!(g >= 2.0 * c * (1.0 - 1e-12), "{} {}: g {}", c, i, g);
                        checked += 1;
                    }
                }
            }
            assert!(checked > 0 || c == 0.6, "{}", c);
            if c == 0.2 {
                assert!(solver.paced_grown > 0);
            }
        }
    }

    /// A gain that holds no guess (topic 14 follow-up 2): the label reads back, it needs a
    /// pace (or mass); the guess keeps the rule's scale while the pace still shrinks; with
    /// /apc the scale is APCFR+'s 1 / (1 + alpha) alone, and alpha's |dR|^2 is taken before
    /// the pace rescales the sums
    #[test]
    fn gain_without_guess() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let text = format!("pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert!(rule.gain_noguess && rule.gain == Some((10, 0.6, false)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        // C 0.8 (the default) is written out when a flag follows
        let short = Rule::parse("pdcfr+/gainp:10:0.8:noguess/pace:0.1").unwrap();
        assert_eq!(short.label(), "pdcfr+/gainp:10:0.8:noguess/pace:0.1");
        assert_eq!(Rule::parse(&short.label()).unwrap(), short);
        assert!(full("pdcfr+/gainp:10:0.6:noguess").check().is_err());
        assert!(full("pdcfr+/gainp:10:0.6:mass:noguess").check().is_ok());
        assert!(Rule::parse("pdcfr+/gainp:10:0.6:noguess:noguess/pace:0.1").is_err());
        let game = tree_of("leduc");
        let mut solver = Solver::new(&game, full(&text), 0);
        for _ in 0..200 {
            solver.step();
            for i in 0..game.infosets() {
                assert_eq!(solver.guess_scale(i), 1.0, "{}", i);
            }
        }
        assert!(solver.paced_down > 0);
        // with apc: the scale is apc's alone; alpha's sums by hand, dR before the pace
        let text = "pcfr+/gainp:10:0.6:noguess/pace:0.4/apc:5";
        assert_eq!(Rule::parse(text).unwrap().label(), text);
        let mut solver = Solver::new(&game, full(text), 1);
        let (mut num, mut den) = (vec![0.0; game.infosets()], vec![0.0; game.infosets()]);
        let mut last_instant = vec![0.0; game.num_actions()];
        let mut shrunk = 0;
        for _ in 0..60 {
            let before = solver.regrets.clone();
            let factors = solver.pace_factor.clone();
            solver.step();
            for i in 0..game.infosets() {
                let f = solver.pace_factor[i] / factors[i];
                shrunk += (f < 1.0) as usize;
                for a in game.actions(i) {
                    num[i] += (solver.instant[a] - last_instant[a]).powi(2);
                    den[i] += (solver.regrets[a] / f - before[a]).powi(2);
                }
            }
            last_instant.clone_from(&solver.instant);
        }
        assert!(shrunk > 0);
        for i in 0..game.infosets() {
            assert!((solver.apc_num[i] - num[i]).abs() <= 1e-9 * (1.0 + num[i]), "{}", i);
            assert!((solver.apc_den[i] - den[i]).abs() <= 1e-9 * (1.0 + den[i]), "{}: {} {}", i, solver.apc_den[i], den[i]);
            let alpha = solver.apc_alpha(i, 5.0);
            assert_eq!(solver.guess_scale(i), 1.0 / (1.0 + alpha), "{}", i);
        }
    }

    /// The gain's hold as a factor (`/gainp:M:C:times`, the next-rule experiment A): labels
    /// read back and `:noguess` with it is refused; with a full guess the run is the same as
    /// without, to the last bit; with `guess:cur:1:0.5` each infoset's scale is 0.5 times the
    /// hold (C/g - 1/2 within [0, 1]), where without `:times` it is the smaller of 0.5 and the
    /// hold, and the two runs part
    #[test]
    fn gain_hold_as_factor() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        let t = "/restart-avg:0.5/extrapolate:10:10";
        let text = format!("pdcfr+/guess:cur:1:0.5/gainp:10:0.6:times/pace:0.1:undo{}", t);
        let rule = Rule::parse(&text).unwrap();
        assert!(rule.gain_times && !rule.gain_noguess && rule.gain == Some((10, 0.6, false)));
        assert_eq!(rule.label(), text);
        assert!(full(&text).check().is_ok());
        assert!(!Rule::parse("pdcfr+/gainp:10:0.6").unwrap().gain_times);
        let short = Rule::parse("pdcfr+/gainp:10:0.8:times").unwrap();
        assert_eq!(short.label(), "pdcfr+/gainp:10:0.8:times");
        assert_eq!(Rule::parse(&short.label()).unwrap(), short);
        assert!(Rule::parse("pdcfr+/gainp:10:0.6:times:times").is_err());
        assert!(full("pdcfr+/gainp:10:0.6:noguess:times/pace:0.1").check().is_err());
        let game = tree_of("leduc");
        let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        // a full guess: :times changes nothing
        let ucf = "/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse";
        let mut a = Solver::new(&game, full(&format!("pdcfr+/gainp:10:0.6{}", ucf)), 0);
        let mut b = Solver::new(&game, full(&format!("pdcfr+/gainp:10:0.6:times{}", ucf)), 0);
        let (mut sa, mut sb) = (vec![], vec![]);
        for _ in 0..300 {
            a.step();
            b.step();
            a.current_strategy(&mut sa);
            b.current_strategy(&mut sb);
            assert!(same(&a.regrets, &b.regrets) && same(&sa, &sb));
        }
        assert!(a.paced_down > 0 && a.restarts > 0);
        // half the guess: 0.5 times the hold with :times, the smaller of the two without
        let min_text = text.replace(":times", "");
        let mut times = Solver::new(&game, full(&text), 0);
        let mut min = Solver::new(&game, full(&min_text), 0);
        let (mut cut, mut parted) = (0, false);
        for _ in 0..300 {
            times.step();
            min.step();
            for i in 0..game.infosets() {
                let g = times.gain(i);
                let want = if g > 0.0 { 0.5 * (0.6 / g - 0.5).clamp(0.0, 1.0) } else { 0.5 };
                assert_eq!(times.guess_scale(i), want, "{}", i);
                cut += (g > 0.0 && 0.6 / g - 0.5 < 1.0) as usize;
                let g = min.gain(i);
                let want = if g > 0.0 { 0.5f64.min((0.6 / g - 0.5).max(0.0)) } else { 0.5 };
                assert_eq!(min.guess_scale(i), want, "{}", i);
            }
            parted |= !same(&times.regrets, &min.regrets);
        }
        assert!(cut > 0 && parted);
    }

    /// MI-SPRM+'s floor in the infoset's own units (topic 14 follow-up 6): labels read back
    /// in any flag order, bad specs are refused; regrets start at 0; each update is projected
    /// at count / ETA times the size of the infoset's last pass; and the rule is scale-free:
    /// the same strategies, to the last bit, on the game with its payoffs doubled, where the
    /// absolute floor is not
    #[test]
    fn mi_relative_floor() {
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for (text, label, eta, local) in [("pcfr+/mi:rel", "pcfr+/mi:rel", 1.0, false), ("pcfr+/mi:local:rel", "pcfr+/mi:local:rel", 1.0, true),
                                          ("pcfr+/mi:rel:local", "pcfr+/mi:local:rel", 1.0, true), ("pcfr+/mi:10:local:rel", "pcfr+/mi:10:local:rel", 10.0, true),
                                          ("pcfr+/mi:10:rel", "pcfr+/mi:10:rel", 10.0, false)] {
            let rule = Rule::parse(text).unwrap();
            assert!(rule.mi_rel && rule.mi == Some((eta, local)), "{}", text);
            assert_eq!(rule.label(), label);
            assert!(full(text).check().is_ok());
        }
        assert!(!Rule::parse("pcfr+/mi:local").unwrap().mi_rel);
        for bad in ["pcfr+/mi:rel:rel", "pcfr+/mi:x:rel", "pcfr+/mi:0:rel", "pcfr+/mi:1:2:rel"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        let game = tree_of("leduc");
        let solver = Solver::new(&game, full("pcfr+/mi:local:rel"), 1);
        assert!(solver.regrets.iter().all(|&r| r == 0.0));
        for text in ["pcfr+/mi:local:rel", "pcfr+/mi:2:rel"] {
            let local = text.contains("local");
            let eta = if text.contains(":2:") { 2.0 } else { 1.0 };
            let mut solver = Solver::new(&game, full(text), 1);
            let mut floored = 0;
            for _ in 0..200 {
                let count: Vec<f64> = (0..game.infosets()).map(|i| if local { solver.mi_local[i] } else { solver.mi_count }).collect();
                let unit = solver.mi_unit.clone();
                solver.step();
                for i in 0..game.infosets() {
                    let range = game.actions(i);
                    let level = count[i] * unit[i] / eta;
                    let sum: f64 = solver.regrets[range.clone()].iter().sum();
                    assert!(solver.regrets[range.clone()].iter().all(|&r| r >= 0.0));
                    assert!(sum >= level * (1.0 - 1e-12), "{} {}: {} < {}", text, i, sum, level);
                    floored += (level > 0.0 && (sum - level).abs() <= 1e-12 * level) as usize;
                    let size: f64 = solver.instant[range].iter().map(|r| r.abs()).sum();
                    assert_eq!(solver.mi_unit[i], size);
                }
            }
            assert!(floored > 0 && solver.mi_growths > 0, "{}: {} {}", text, floored, solver.mi_growths);
        }
        let doubled = crate::lab::games::build("leduc+scale:2", 1).unwrap();
        let plain = crate::lab::games::build("leduc", 1).unwrap();
        let average = |game: &GameTree, text: &str| {
            let mut solver = Solver::new(game, full(text), 1);
            for _ in 0..150 {
                solver.step();
            }
            let mut sigma = vec![];
            solver.average_strategy(&mut sigma);
            sigma
        };
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for text in ["pcfr+/mi:local:rel", "pcfr+/mi:rel", "pdcfr+/mi:local:rel"] {
            assert!(same(&average(&plain, text), &average(&doubled, text)), "{}", text);
        }
        assert!(!same(&average(&plain, "pcfr+/mi:local"), &average(&doubled, "pcfr+/mi:local")));
    }

    /// Topic 16's follow-ups: /chop:K:reach and /mi:...:reach (floors in units of the payoff
    /// range times the counterfactual reach), /fresh (a restart that starts a fresh run from
    /// its own average) and /wlit:LAMBDA (APDCFR+'s weight on R in the prediction step, as
    /// printed)
    #[test]
    fn topic_16_followups() {
        for text in ["pcfr+/chop:0.1:reach", "pcfr+/mi:reach", "pcfr+/mi:100:reach", "pcfr+/mi:10:local:reach", "pcfr+/restart-avg:0.5/fresh",
                     "pcfr+/restart-avg:0.3679:1.5/fresh", "wpcfr+/apc:9/wlit:20", "wpcfr+/wlit:20"] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        }
        assert_eq!(Rule::parse("pcfr+/mi:reach:local").unwrap().label(), "pcfr+/mi:local:reach");
        assert!(Rule::parse("pcfr+/mi:100:reach").unwrap().mi_reach && !Rule::parse("pcfr+/mi:100:rel").unwrap().mi_reach);
        assert!(Rule::parse("pcfr+/chop:0.1:reach").unwrap().chop_reach && !Rule::parse("pcfr+/chop:0.1:abs").unwrap().chop_reach);
        for bad in ["pcfr+/mi:rel:reach", "pcfr+/mi:reach:rel", "pcfr+/mi:reach:reach", "pcfr+/chop:0:reach", "pcfr+/wlit:0", "pcfr+/wlit:x", "pcfr+/fresh:1"] {
            assert!(Rule::parse(bad).is_err(), "{}", bad);
        }
        let full = |text: &str| Algo::new(Rule::parse(text).unwrap(), Estimator::Full, 1);
        for ok in ["pcfr+/chop:0.1:reach", "pcfr+/mi:10:local:reach", "pcfr+/restart-avg:0.5/fresh", "wpcfr+/apc:9/wlit:20"] {
            assert!(full(ok).check().is_ok(), "{}", ok);
        }
        for bad in ["pcfr+/wlit:20", "pcfr+/apc:9/wlit:20", "pcfr+/fresh", "pdcfr+/restart-avg:0.5/fresh", "pcfr+/restart-avg:0.5/extrapolate:10:10/fresh",
                    "pcfr+/restart-avg:0.5/sparse/fresh", "pcfr+/restart-avg:0.5/trigger:step/fresh", "pcfr+/restart-avg:0.5/unit:3/fresh",
                    "pcfr+/delay:10/restart-avg:0.5/fresh", "dcfr/chop:1:reach"] {
            assert!(full(bad).check().is_err(), "{}", bad);
        }
        assert!(Algo::new(Rule::parse("wpcfr+/apc:9/wlit:20").unwrap(), Estimator::External, 1).check().is_err());

        // the reach floors hold, their unit is the range times the pass's counterfactual reach
        let game = tree_of("leduc");
        let (low, high) = game.payoff_range();
        let span = high - low;
        for text in ["pcfr+/mi:local:reach", "pcfr+/mi:3:reach", "pcfr+/chop:0.05:reach"] {
            let mut solver = Solver::new(&game, full(text), 1);
            assert!(solver.regrets.iter().all(|&r| r == 0.0), "{}", text);
            let (mi, local) = (text.contains("/mi"), text.contains("local"));
            let eta = if text.contains(":3:") { 3.0 } else { 1.0 };
            let mut floored = 0;
            for _ in 0..200 {
                let count: Vec<f64> = (0..game.infosets()).map(|i| if !mi { 0.0 } else if local { solver.mi_local[i] } else { solver.mi_count }).collect();
                let unit = solver.mi_unit.clone();
                solver.step();
                let (_, _, _, per) = solver.diagnostics();
                for i in 0..game.infosets() {
                    let range = game.actions(i);
                    // the reach floor's sum is the diagnostics' cf reach, summed in another order
                    assert!((solver.floor_reach[i] - per[i][0]).abs() <= 1e-12 * (1.0 + per[i][0]), "{} {}", text, i);
                    let level = if mi { count[i] * unit[i] / eta } else { 0.05 * span * solver.floor_reach[i] };
                    let sum: f64 = solver.regrets[range.clone()].iter().sum();
                    assert!(solver.regrets[range.clone()].iter().all(|&r| r >= 0.0));
                    assert!(sum >= level * (1.0 - 1e-12), "{} {}: {} < {}", text, i, sum, level);
                    floored += (level > 0.0 && (sum - level).abs() <= 1e-12 * level) as usize;
                    if mi {
                        assert_eq!(solver.mi_unit[i], span * solver.floor_reach[i]);
                    }
                }
            }
            assert!(floored > 0, "{}: {}", text, floored);
        }
        // scale-free: the same play on the game with its payoffs doubled
        let doubled = crate::lab::games::build("leduc+scale:2", 1).unwrap();
        let plain = crate::lab::games::build("leduc", 1).unwrap();
        let average = |game: &GameTree, text: &str| {
            let mut solver = Solver::new(game, full(text), 1);
            for _ in 0..150 {
                solver.step();
            }
            let mut sigma = vec![];
            solver.average_strategy(&mut sigma);
            sigma
        };
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for text in ["pcfr+/mi:local:reach", "pcfr+/mi:reach", "pcfr+/chop:0.05:reach"] {
            assert!(same(&average(&plain, text), &average(&doubled, text)), "{}", text);
        }

        // wlit: alpha's dR in the printed units (w(t) times the stored move), and the guess over
        // w(t) squared on top of 1 / (1 + alpha)
        let text = "wpcfr+/apc:9/wlit:20";
        let mut solver = Solver::new(&game, full(text), 1);
        let w_lab = |t: u64| {
            let x = (t as f64).powf(1.5);
            x / (500.0 + x)
        };
        let w_lit = |t: u64| 20.0 * w_lab(t);
        let (mut num, mut den) = (vec![0.0; game.infosets()], vec![0.0; game.infosets()]);
        let mut last_instant = vec![0.0; game.num_actions()];
        for t in 1..=40u64 {
            let mut before = solver.regrets.clone();
            if t > 1 {
                let f = w_lab(t - 1) / w_lab(t);
                for r in before.iter_mut() {
                    *r *= f;
                }
            }
            solver.step();
            for i in 0..game.infosets() {
                let (mut n, mut d) = (0.0, 0.0);
                for a in game.actions(i) {
                    n += (solver.instant[a] - last_instant[a]).powi(2);
                    d += (solver.regrets[a] - before[a]).powi(2);
                }
                num[i] += n;
                den[i] += d * w_lit(t) * w_lit(t);
            }
            last_instant.clone_from(&solver.instant);
        }
        for i in 0..game.infosets() {
            assert!((solver.apc_num[i] - num[i]).abs() <= 1e-9 * (1.0 + num[i]), "{}", i);
            assert!((solver.apc_den[i] - den[i]).abs() <= 1e-9 * (1.0 + den[i]), "{} {} {}", i, solver.apc_den[i], den[i]);
            let w = w_lit(41);
            let alpha = solver.apc_alpha(i, 9.0);
            assert!((solver.guess_scale(i) - 1.0 / (1.0 + alpha) / (w * w)).abs() <= 1e-15, "{}", i);
        }

        // fresh: at a restart the regrets keep only a trace, the guesses and the average's sums
        // go, its clock starts again, and the candidate is what the next iteration plays
        for text in ["pcfr+/restart-avg:0.5/fresh", "pcfr+/restart-avg:0.9/fresh"] {
            let mut solver = Solver::new(&game, full(text), 1);
            let mut seen = 0;
            for _ in 0..3000 {
                let (restarts, resets) = (solver.restarts, solver.resets);
                let before: Vec<f64> = (0..game.infosets()).map(|i| solver.regrets[game.actions(i)].iter().sum::<f64>()).collect();
                solver.step();
                if solver.restarts == restarts {
                    continue;
                }
                assert!(solver.strategy_sums.iter().all(|&s| s == 0.0), "{}", text);
                assert_eq!(solver.clock_origin, solver.steps);
                if solver.resets > resets {
                    // a reanchor keeps the iterate: the regrets and the guess stay
                    continue;
                }
                assert!(solver.instant.iter().all(|&s| s == 0.0), "{}", text);
                seen += 1;
                let point = solver.restart_point().unwrap().to_vec();
                let mut current = vec![];
                solver.current_strategy(&mut current);
                for i in 0..game.infosets() {
                    let range = game.actions(i);
                    let sum: f64 = solver.regrets[range.clone()].iter().sum();
                    // before holds the sum before the step's own pass: a trace of the order of 1e-12 of it
                    assert!(sum <= 1e-9 * (1.0 + before[i]), "{} {}: {} against {}", text, i, sum, before[i]);
                    if sum > 0.0 {
                        for a in range {
                            assert!((current[a] - point[a]).abs() <= 1e-12, "{} {}", text, a);
                        }
                    }
                }
                // the next iteration weighs 1 in the average
                let mut own = vec![];
                solver.step();
                solver.average_strategy(&mut own);
                assert!(solver.strategy_sums.iter().any(|&s| s > 0.0));
                if seen >= 3 {
                    break;
                }
            }
            assert!(seen > 0, "{}: no restart", text);
        }
    }
}
