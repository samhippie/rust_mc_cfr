//! Full-width CFR: every iteration updates every infoset, walking the whole game tree
//!
//! The tree is walked once into the same flat arrays exact best response uses
//! (`best_response::Tree`), so an iteration is two passes over arrays per player rather than
//! a recursion through the game. Updates alternate between the players. The discounts and
//! averaging come from `RegretConfig`, as in the sampled solver: vanilla CFR, Linear CFR,
//! DCFR and CFR+ (regrets floored at 0, linear averaging).
//!
//! Two additions from the lab's experiments (see docs/experiment-log.md): `predictive` plays regret
//! matching on the regrets plus the last iteration's, which with a floor and discounts
//! gives PCFR+ and PDCFR+; and `with_restarts` restarts the run from its average since the
//! last restart, or from an extrapolation of its latest iterates, whenever one of them has
//! at most half the exploitability the last restart had. Restarts help most where the
//! predictive rules crawl: games whose equilibrium is flat. `predictive_scaled` adds only
//! part of the last iteration's regrets: on some of those games the whole of them makes the
//! last iterate swing back and forth at actions the equilibrium rarely plays, which
//! restarts can't end. With restarts a quarter did best on the lab's small games (E12),
//! but not on every big one.
//!
//! This needs every chance event exposed through `Game::chance_outcomes`, perfect recall,
//! and memory for the whole tree (about 56 bytes per node and 16 per edge while training).

use std::collections::HashMap;

use crate::best_response::{self, Exploitability, Kind, Tree};
use crate::extrapolation::Snapshots;
use crate::game::{Game, Player};
use crate::regret::RegretConfig;

mod reveal;
pub use reveal::{InfosetInformation, Revelation, Shown, When, KINDS};

/// When and from what `FullWidth::with_restarts` restarts
///
/// Every check is an exact exploitability, about an iteration's work; `FullWidth::checks`
/// counts them.
#[derive(Clone, Debug)]
pub struct Restarts {
    /// Restart when a candidate has at most this share of the NashConv at the last restart
    pub share: f64,
    /// The factor from one check to the next, in iterations since the last restart
    pub growth: f64,
    /// Snapshots the extrapolated candidate is taken over (0 for the average alone), and
    /// the iterations between them
    pub snapshots: usize,
    pub spacing: u64,
    /// Give a candidate no weight on an action the current iterate doesn't play
    pub sparse: bool,
}

impl Default for Restarts {
    /// The setting the lab's E10 and E11 chose (`/restart-avg:0.5:1.5/extrapolate:10:10/sparse`)
    fn default() -> Restarts {
        Restarts { share: 0.5, growth: 1.5, snapshots: 10, spacing: 10, sparse: true }
    }
}

/// What restarts keep between iterations
struct Renewal {
    options: Restarts,
    /// Per action: the strategies played since the last restart, weighted by the player's
    /// own reach and summed over the infoset's histories, each iteration alike
    sums: Vec<f64>,
    /// Iterations since the last restart, and the count at which to check next
    count: u64,
    next_check: u64,
    /// NashConv at the last restart (NaN before the first iteration ends), and the level at
    /// which it is zero to rounding, where checking stops
    gap: f64,
    floor: f64,
    /// The strategy the last restart started from (empty before the first)
    answer: Vec<f64>,
    snapshots: Snapshots,
    /// With `with_trend`: the last iteration's plans, and the midpoints of the last two
    /// at the last two powers of two in iterations since the last restart (count, plans)
    trend: bool,
    trend_last: Vec<f64>,
    trend_marks: Vec<(u64, Vec<f64>)>,
}

/// One infoset as `FullWidth` numbers them: what the per-action strategies
/// (`current_strategy`, `average_strategy`, `best_strategy`) hold for it, at `actions`
#[derive(Clone, Debug, PartialEq)]
pub struct InfosetEntry {
    /// The player to act
    pub player: Player,
    /// The game's infoset hash (`Game::get_infoset(player).hash` at its histories); with
    /// `player` it is the infoset's key
    pub key: u64,
    /// Where its actions are, in the order the game lists them at each of its histories
    pub actions: std::ops::Range<usize>,
}

pub struct FullWidth {
    tree: Tree,
    config: RegretConfig,
    /// Each node's infoset (dense index), at decisions
    infoset_of: Vec<u32>,
    /// Each infoset's player, and where its actions start in the per-action arrays
    players: Vec<Player>,
    offsets: Vec<u32>,
    regrets: Vec<f64>,
    strategy_sums: Vec<f64>,
    /// The current strategy, from regret matching
    sigma: Vec<f64>,
    /// Per node, reused each pass: chance's and the opponent's reach, the traverser's own
    /// reach, and the traverser's value
    reach_cf: Vec<f64>,
    reach_own: Vec<f64>,
    values: Vec<f64>,
    /// Play regret matching on the regrets plus `instant` times `predict_scale` (predictive
    /// regret matching)
    predict: bool,
    predict_scale: f64,
    /// With prediction or restarts: the regrets each player's last pass added, per action
    instant: Vec<f64>,
    /// With restarts: the own-reach-weighted strategy each player's last pass played, per
    /// action; and each infoset's number of histories
    played: Vec<f64>,
    histories: Vec<u32>,
    renewal: Option<Box<Renewal>>,
    /// With restarts: no checks before this iteration (`with_warmup`)
    warmup: u64,
    /// With restarts and prediction: the other scale, the factor and the least count of
    /// `with_switch`; whether the run is on the other scale now, and the iteration of the
    /// last restart or switch
    switch: Option<(f64, f64, u64)>,
    switched: bool,
    switch_mark: u64,
    /// With `with_gain`: its memory and margin; per action, the regrets the infoset's pass
    /// before last added and the strategy its last pass played; per infoset, the running
    /// mean of k (with `with_pooled_gain`, the ratio of two) and how many passes it has seen
    /// (at most the memory, plus one)
    gain: Option<(u32, f64)>,
    /// With `with_projected_gain`: k fitted to the regrets' change projected through the
    /// strategy's normalisation (the lab's `/gainp`)
    gain_projected: bool,
    gain_before: Vec<f64>,
    gain_sigma: Vec<f64>,
    gain_k: Vec<f64>,
    gain_count: Vec<u32>,
    /// With `with_pooled_gain`: per infoset, the running means of -dr . dx and of |dx|^2
    /// whose ratio is its k, and whether its next pass follows a restart (and is left out)
    gain_cross: Vec<f64>,
    gain_square: Vec<f64>,
    gain_skip: Vec<bool>,
    /// With `with_gain_lift`: regrets lifted where the gain is above twice the margin
    gain_lift: bool,
    /// With `with_pace`: the gain's low and high bounds and the least factor a pass shrinks
    /// an infoset's regrets by
    pace: Option<(f64, Option<f64>, f64)>,
    /// With `with_pace_undone_at_restarts`: restarts take back what the pace did
    pace_undo: bool,
    /// With `with_pace_cap`: the most the pace may shrink an infoset's regrets, all told
    pace_cap: Option<f64>,
    /// With `with_pace_cap_free`: the gain below which a shrink is free of the cap
    pace_cap_free: Option<f64>,
    /// With `with_pace_undone_at_restarts` or `with_pace_cap`: per infoset, the product of
    /// the factors its pace has applied since the last restart (with the undo) or the start
    /// (empty otherwise)
    pace_factor: Vec<f64>,
    /// With `with_pace`: infosets' regrets shrunk because their gain was below the low
    /// bound, and lifted because it was above the high one, all told
    pub paced_down: u64,
    pub paced_up: u64,
    /// With `with_gain_lift`: infosets' regrets lifted because their gain was above twice
    /// the margin, all told
    pub lifts: u64,
    /// Completed iterations (each one pass per player)
    pub iterations: u64,
    /// Exact exploitability evaluations made to decide restarts
    pub checks: u64,
    /// Restarts made
    pub restarts: u64,
    /// Switches between the prediction's two scales made (`with_switch`)
    pub switches: u64,
}

impl FullWidth {
    pub fn new<G: Game + Clone + Send>(root: &G, config: RegretConfig) -> FullWidth {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        FullWidth::with_threads(root, config, threads)
    }

    /// `new`, walking the tree on `threads` threads. The count decides the order of the
    /// nodes, and so the order sums are added up in: results differ in their last bits
    /// between counts, which discounted schemes can magnify over many iterations.
    pub fn with_threads<G: Game + Clone + Send>(root: &G, config: RegretConfig, threads: usize) -> FullWidth {
        FullWidth::from_tree(Tree::build_parallel(root, threads), config)
    }

    /// `with_threads`, keeping each edge's label (an action's `Debug` text hashed, a chance
    /// outcome's index), which the best responses with revealed information need
    /// (`revealed_best_response`, `information`; see `reveal`). The labels take 8 bytes
    /// per edge; nothing else changes, the node order included.
    pub fn with_threads_labelled<G: Game + Clone + Send>(root: &G, config: RegretConfig, threads: usize) -> FullWidth {
        FullWidth::from_tree(Tree::build_parallel_labelled(root, threads), config)
    }

    fn from_tree(tree: Tree, config: RegretConfig) -> FullWidth {
        let mut ids: HashMap<(bool, u64), u32> = HashMap::new();
        let mut infoset_of = vec![u32::MAX; tree.nodes.len()];
        let mut players = vec![];
        let mut offsets = vec![];
        let mut actions = 0u32;
        for (i, n) in tree.nodes.iter().enumerate() {
            if let Kind::Decision(p) = n.kind {
                let id = *ids.entry((p == Player::P1, n.infoset)).or_insert_with(|| {
                    players.push(p);
                    offsets.push(actions);
                    actions += n.num_edges;
                    players.len() as u32 - 1
                });
                let first = offsets[id as usize];
                let next = offsets.get(id as usize + 1).copied().unwrap_or(actions);
                assert_eq!(next - first, n.num_edges, "Histories in an infoset have different actions");
                infoset_of[i] = id;
            }
        }
        offsets.push(actions);
        let nodes = tree.nodes.len();
        let actions = actions as usize;
        FullWidth {
            tree,
            config,
            infoset_of,
            players,
            offsets,
            regrets: vec![0.0; actions],
            strategy_sums: vec![0.0; actions],
            sigma: vec![0.0; actions],
            reach_cf: vec![0.0; nodes],
            reach_own: vec![0.0; nodes],
            values: vec![0.0; nodes],
            predict: false,
            predict_scale: 1.0,
            instant: vec![],
            played: vec![],
            histories: vec![],
            renewal: None,
            warmup: 0,
            switch: None,
            switched: false,
            switch_mark: 0,
            gain: None,
            gain_projected: false,
            gain_before: vec![],
            gain_sigma: vec![],
            gain_k: vec![],
            gain_count: vec![],
            gain_cross: vec![],
            gain_square: vec![],
            gain_skip: vec![],
            gain_lift: false,
            pace: None,
            pace_undo: false,
            pace_cap: None,
            pace_cap_free: None,
            pace_factor: vec![],
            paced_down: 0,
            paced_up: 0,
            lifts: 0,
            iterations: 0,
            checks: 0,
            restarts: 0,
            switches: 0,
        }
    }

    /// Predictive regret matching (Farina, Kroer & Sandholm 2021): each infoset plays the
    /// regrets plus the ones its last iteration added, as a guess at the next. With
    /// `RegretConfig::predictive_plus` this is PCFR+, with `predictive_discounted_plus`
    /// PDCFR+ (Xu et al. 2024). The last iterate is then usually far closer to equilibrium
    /// than the average: see `best_exploitability`. Set before the first iteration.
    pub fn predictive(self) -> FullWidth {
        self.predictive_scaled(1.0)
    }

    /// `predictive`, with the guess (the regrets the last iteration added) multiplied by
    /// `scale`, at least 0. Where the equilibrium plays an action rarely, PDCFR+'s whole
    /// guess can overshoot there every other iteration (the floor clips the regret and the
    /// guess pushes it back up), a cycle that restarts don't end and smaller steps do. In
    /// the lab's E12, with `with_restarts`, a quarter had about a quarter of the whole
    /// guess's NashConv on small games after 5,000 and 50,000 iterations; but on six big
    /// games it was far ahead on some and far behind on others, so no one scale is best.
    /// Without restarts a half did better than the whole on average on small games, but
    /// was ten times behind it on 9 of 192. Set before the first iteration.
    pub fn predictive_scaled(mut self, scale: f64) -> FullWidth {
        assert_eq!(self.iterations, 0, "Prediction is set before the first iteration");
        assert!(scale >= 0.0 && scale.is_finite(), "The prediction's scale is at least 0");
        self.predict = true;
        self.predict_scale = scale;
        self.instant = vec![0.0; self.regrets.len()];
        self
    }

    /// Restarts from a better strategy when one is found (see `Restarts`): the average
    /// since the last restart, or an extrapolation of the latest iterates. A restart sets
    /// each infoset's regrets to the strategy times their sum as it stood. For floored
    /// rules (`RegretConfig::floor`). Set before the first iteration.
    pub fn with_restarts(mut self, options: Restarts) -> FullWidth {
        assert_eq!(self.iterations, 0, "Restarts are set before the first iteration");
        assert!(self.config.floor, "Restarts are for floored rules");
        assert!(options.share > 0.0 && options.share < 1.0 && options.growth >= 1.0 && options.spacing >= 1);
        let actions = self.regrets.len();
        self.instant = vec![0.0; actions];
        self.played = vec![0.0; actions];
        self.histories = vec![0; self.players.len()];
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, n) in self.tree.nodes.iter().enumerate() {
            match n.kind {
                Kind::Decision(_) => self.histories[self.infoset_of[i] as usize] += 1,
                Kind::Terminal => (low, high) = (low.min(n.value), high.max(n.value)),
                Kind::Chance => {}
            }
        }
        self.renewal = Some(Box::new(Renewal {
            options,
            sums: vec![0.0; actions],
            count: 0,
            next_check: 1,
            gap: f64::NAN,
            floor: 1e-15 * (high - low),
            answer: vec![],
            snapshots: Snapshots::new(),
            trend: false,
            trend_last: vec![],
            trend_marks: vec![],
        }));
        self
    }

    /// With restarts: make no checks, and so no restarts, before iteration `n`; the average
    /// the first check compares starts there, and the NashConv to beat is the iterate's
    /// then. In the lab's E14 (`/warmup:100`) a warm-up of 100 iterations had about 0.7
    /// times the restart rule's NashConv on small games, but moved when big games' cascades
    /// of restarts began, winning on some and losing on others. Set before the first
    /// iteration, after `with_restarts`.
    pub fn with_warmup(mut self, n: u64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The warm-up is set before the first iteration");
        assert!(self.renewal.is_some(), "A warm-up is for restarts: set with_restarts first");
        self.warmup = n;
        self
    }

    /// With prediction and restarts: switch the whole run between the prediction's scale
    /// and `scale` whenever `factor` times as many iterations as the run had at its last
    /// restart (or switch), counted as at least `least`, pass without a restart. In the
    /// lab's E13 (`/switch:0.25:3`, with `least` 100) this switch to a quarter of the
    /// prediction kept most of the quarter's gain on small games and was even with the
    /// full prediction on six big ones where the quarter lost two by orders of magnitude;
    /// on six fresh big games (E14) it stayed on the full scale where the quarter did best,
    /// since restarts kept coming there. Set before the first iteration, after
    /// `predictive_scaled` and `with_restarts`.
    pub fn with_switch(mut self, scale: f64, factor: f64, least: u64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The switch is set before the first iteration");
        assert!(self.predict && self.renewal.is_some(), "The switch is for prediction with restarts: set predictive_scaled and with_restarts first");
        assert!(scale >= 0.0 && scale.is_finite(), "The prediction's scale is at least 0");
        assert!(factor > 0.0 && factor.is_finite() && least >= 1, "The switch's factor is above 0 and its least count at least 1");
        self.switch = Some((scale, factor, least));
        self
    }

    /// With restarts: a third candidate to restart from, E12's trend restart. Where the
    /// run sits on a plateau because its iterate drifts slowly towards where it ends (the
    /// lab's E15 found pokesim's endgame e10 so after the cycle is gone), the iterate's
    /// plans (the mean of the last two iterations', which cancels a cycle of period two)
    /// are extrapolated along their drift since about half the iterations since the last
    /// restart ago, until the first sequence reaches zero; the run restarts there when that
    /// is no worse than the last restart, and the iterate. Set before the first iteration,
    /// after `with_restarts`.
    pub fn with_trend(mut self) -> FullWidth {
        assert_eq!(self.iterations, 0, "The trend is set before the first iteration");
        self.renewal.as_mut().expect("The trend is for restarts: set with_restarts first").trend = true;
        self
    }

    /// With prediction: a scale per infoset from the lab's cycle model (E12), in place of
    /// one for the whole run. Where the equilibrium plays an action rarely, PDCFR+'s guess
    /// overshoots and the iterate cycles with period two; at one infoset that happens when
    /// its gain g = k / S passes 2 / (1 + 2 scale), k being how fast its regrets fall per
    /// unit its strategy moves and S its accumulated positive regret. After each pass the
    /// infoset's k is fitted from how its regrets and strategy changed since its last pass
    /// (a running mean over the last `memory` passes), and its prediction is scaled by at
    /// most `margin` / g - 1/2, zero from g = 2 `margin`. In the lab's E15
    /// (`/gain:10:0.3`, chosen on half its small games) this beat the switch on every set
    /// it ran on with restarts: 0.69 times its NashConv on the other half, 0.30 on the
    /// hard games, 0.45 on the stalled ones and 0.47 on six big games, without the
    /// quarter's losses there. Set before the first iteration, after `predictive_scaled`.
    pub fn with_gain(mut self, memory: u32, margin: f64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The gain is set before the first iteration");
        assert!(self.predict, "The gain scales the prediction: set predictive_scaled first");
        assert!(memory >= 1 && margin > 0.0 && margin <= 1.0, "The gain's memory is at least 1 and its margin in (0, 1]");
        let (actions, infosets) = (self.regrets.len(), self.players.len());
        self.gain = Some((memory, margin));
        self.gain_before = vec![0.0; actions];
        self.gain_sigma = vec![0.0; actions];
        self.gain_k = vec![0.0; infosets];
        self.gain_count = vec![0; infosets];
        self
    }

    /// `with_gain` with k fitted to the change in the regrets projected through the
    /// strategy's normalisation, -(dx . (dr - m (1 . dr))) / |dx|^2 with m the mean of the
    /// two strategies (the lab's `/gainp`, E16). The plain fit reads a rare action's
    /// response as half of it (its regret moves and the others' barely do, while the strategy
    /// moves as much on both sides), which is why `with_gain` needed a margin of 0.3; with
    /// the projected fit the model's own boundary holds, and cycles persist at a margin of 1
    /// and not at 0.9 on E12's cycle.
    pub fn with_projected_gain(self, memory: u32, margin: f64) -> FullWidth {
        let mut solver = self.with_gain(memory, margin);
        solver.gain_projected = true;
        solver
    }

    /// With the gain: k fitted as one ratio of running means, -mean(dr . dx) / mean(|dx|^2)
    /// over about the last `memory` passes, clipped at 0 once, rather than as the running
    /// mean of each pass's ratio clipped at 0 (`:pooled` on the lab's `/gain` and `/gainp`,
    /// E18). A pass whose strategy barely moved has a noisy ratio, and clipping each one reads
    /// that noise as a larger k; pooled, such a pass weighs |dx|^2 and adds no bias. That
    /// bias is why E17's lifts (the pace's, above its high bound) failed: an infoset slowed
    /// down by a larger sum read ever larger gains and was lifted again. Each restart marks
    /// every infoset's next pass to be left out of the fit, its move being the restart's; a
    /// check where only the average starts again is no restart here. With the lift and a
    /// pace undone at restarts (`--restarts --gainp 10:0.6:mass:pooled --pace 0.1:undo`), on
    /// the lab's 192 small mixed games at 5,000 iterations, it had 0.73 and 0.71 times the
    /// NashConv of the same rule without either on the two halves. Set before the first
    /// iteration, after `with_gain` or `with_projected_gain`.
    pub fn with_pooled_gain(mut self) -> FullWidth {
        assert_eq!(self.iterations, 0, "The pooled gain is set before the first iteration");
        assert!(self.gain.is_some(), "The pooled fit is the gain's: set with_gain or with_projected_gain first");
        let infosets = self.players.len();
        self.gain_cross = vec![0.0; infosets];
        self.gain_square = vec![0.0; infosets];
        self.gain_skip = vec![false; infosets];
        self
    }

    /// With the gain: where an infoset's gain g = k / S is above twice the margin after its
    /// pass, its regrets are multiplied by g / (2 margin), which brings g down to twice the
    /// margin (`:mass` on the lab's `/gain` and `/gainp`, E15). There the gain already holds
    /// the prediction at 0, so no scale stops a cycle; a larger sum takes shorter steps
    /// instead. The lift comes before the pace in the pass, and restarts don't take it back;
    /// `lifts` counts the lifts, an infoset's pass each. Only the pace shrinks a lifted sum
    /// again: in the lab's E18 the lift without a pace was 4 to 8 times worse, and with a
    /// pace undone at restarts and the pooled fit (`with_pooled_gain`, which keeps noise from
    /// reading as a large gain) it did best. Set before the first iteration, after `with_gain`
    /// or `with_projected_gain`.
    pub fn with_gain_lift(mut self) -> FullWidth {
        assert_eq!(self.iterations, 0, "The gain's lift is set before the first iteration");
        assert!(self.gain.is_some(), "The lift is set from the gain: set with_gain or with_projected_gain first");
        self.gain_lift = true;
        self
    }

    /// With the gain: a step size per infoset, set from the same gain g = k / S (the lab's
    /// `/pace:LO:HI:RATE`). Under regret matching+ an infoset's step is about 1 / S, and in
    /// the cycle model its error shrinks by |1 - g| a pass: with g far below 1 it crawls (an S
    /// built up early in the run is far too large for the regrets it gets now), and with g
    /// above 2 it cycles. After each pass, where 0 < g < `low` the infoset's regrets are
    /// multiplied by g / `low`, but by no less than `rate` in one pass, and never so far that
    /// the regrets the pass added would outweigh the new sum; with `high`, where g > `high`
    /// they are multiplied by g / `high`. Only the accumulated regrets are scaled, not the
    /// prediction. In the lab's E16, shrinking five crawling infosets' regret sums tenfold on
    /// pokesim's endgame e10 left its iterate at 3.0e-6 where the run left alone was at
    /// 1.0e-5; this does it wherever the gain finds a crawl. `paced_down` and `paced_up` count
    /// the shrinks and lifts, an infoset's pass each. Set before the first iteration, after
    /// `with_gain` or `with_projected_gain`.
    pub fn with_pace(mut self, low: f64, high: Option<f64>, rate: f64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The pace is set before the first iteration");
        assert!(self.gain.is_some(), "The pace is set from the gain: set with_gain or with_projected_gain first");
        assert!(low >= 0.0 && low.is_finite() && rate > 0.0 && rate < 1.0, "The pace's low bound is at least 0 and its rate in (0, 1)");
        assert!(high.is_none_or(|h| h > low && h.is_finite()), "The pace's high bound is above its low one");
        assert!(low > 0.0 || high.is_some(), "A pace with neither bound does nothing");
        self.pace = Some((low, high, rate));
        self
    }

    /// With the pace and restarts: each restart takes back what the pace did since the last
    /// one (the lab's `/pace:...:undo`). A restart sets the iterate to a better point but
    /// keeps each infoset's regret sum, and with the pace's smaller sums the next steps can
    /// carry it straight off that point (the lab's E17); so each infoset keeps the product of
    /// the factors its pace applied since the last restart, and a restart divides its sum by
    /// that product (whether the restart sets the infoset's strategy or not) and starts the
    /// product again at 1. Where the infoset still crawls, the pace then shrinks it again. A
    /// check where the iterate beats the candidates (only the average starts again) is no
    /// restart here: it leaves the regrets and the products alone. Set before the first
    /// iteration, after `with_restarts` and `with_pace`.
    pub fn with_pace_undone_at_restarts(mut self) -> FullWidth {
        assert_eq!(self.iterations, 0, "The pace's undo is set before the first iteration");
        assert!(self.pace.is_some(), "The undo takes back what the pace did: set with_pace first");
        assert!(self.renewal.is_some(), "The pace is undone at restarts: set with_restarts first");
        self.pace_undo = true;
        self.pace_factor = vec![1.0; self.players.len()];
        self
    }

    /// With the pace: the most it may shrink an infoset's regrets, all told (the lab's
    /// `/pacecap:CAP`, E18). Each infoset keeps the product of the factors its pace applied,
    /// lifts included, and a shrink is held to what keeps that product at 1 / `cap` or more.
    /// With `with_pace_undone_at_restarts` the product counts from the last restart, which
    /// starts it again at 1; without it, from the start, and restarts keep it. Once restarts
    /// stop, the pace can keep shrinking an infoset that drifts: in the lab's E18 the
    /// products fell to 1e-11 on `leduc:bets=2-2`, which kept those infosets drifting (and
    /// would make the next undo a lift by as much); a cap of 100 ended that. `cap` is at
    /// least 1 and finite. Set before the first iteration, after `with_pace`.
    pub fn with_pace_cap(mut self, cap: f64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The pace's cap is set before the first iteration");
        assert!(self.pace.is_some(), "The cap bounds what the pace shrinks: set with_pace first");
        assert!(cap >= 1.0 && cap.is_finite(), "The pace's cap is at least 1 and finite");
        self.pace_cap = Some(cap);
        // the products the cap holds, with the undo or without
        self.pace_factor = vec![1.0; self.players.len()];
        self
    }

    /// With the cap: it holds only for shrinks where g is `free` or more, and below that the
    /// pace may shrink without limit (the lab's `/pacecap:CAP:FREE`, E19). There the gain
    /// sees next to no self-feedback (k near 0, as on infosets swinging with the other
    /// player): on the lab's E19 games much of the deep shrinking the big games need happens
    /// there, and the shrinking that harms the sensitive games above it. Shrinks below `free`
    /// still join the product, so after them a shrink where g is `free` or more still may
    /// not take it below 1 / cap. FREE 0.001 with a cap of 100 was E19's UCF. `free` is
    /// above 0 and finite. Set before the first iteration, after `with_pace_cap`.
    pub fn with_pace_cap_free(mut self, free: f64) -> FullWidth {
        assert_eq!(self.iterations, 0, "The cap's FREE is set before the first iteration");
        assert!(self.pace_cap.is_some(), "FREE frees shrinks from the cap: set with_pace_cap first");
        assert!(free > 0.0 && free.is_finite(), "The cap's FREE is above 0 and finite");
        self.pace_cap_free = Some(free);
        self
    }

    /// With `with_gain`, after a pass (its regrets added and floored): the cycle model's k
    /// at the infoset, fitted from the change in the regrets its last two passes added
    /// against the change in the strategies they played, folded into its running mean (with
    /// `with_pooled_gain`, the two sides into theirs, unless the pass follows a restart); with
    /// `with_gain_lift`, its regrets then lifted where g is above twice the margin
    fn gain_update(&mut self, infoset: usize, memory: u32, margin: f64) {
        let range = self.actions(infoset);
        let (mut cross, mut square, mut tilt, mut total) = (0.0, 0.0, 0.0, 0.0);
        for a in range.clone() {
            let (dr, dx) = (self.instant[a] - self.gain_before[a], self.sigma[a] - self.gain_sigma[a]);
            cross += dr * dx;
            square += dx * dx;
            tilt += 0.5 * (self.sigma[a] + self.gain_sigma[a]) * dx;
            total += dr;
        }
        if self.gain_projected {
            // dr projected through the normalisation: dx . (dr - m (1 . dr))
            cross -= tilt * total;
        }
        self.gain_sigma[range.clone()].copy_from_slice(&self.sigma[range.clone()]);
        let seen = self.gain_count[infoset];
        if seen == 0 {
            // the first pass: nothing to compare with
            self.gain_count[infoset] = 1;
            return;
        }
        if !self.gain_skip.is_empty() {
            if std::mem::replace(&mut self.gain_skip[infoset], false) {
                // the move was the restart's
            } else if square > 0.0 {
                let n = seen.min(memory) as f64;
                self.gain_count[infoset] = (seen + 1).min(memory + 1);
                self.gain_cross[infoset] += (-cross - self.gain_cross[infoset]) / n;
                self.gain_square[infoset] += (square - self.gain_square[infoset]) / n;
                self.gain_k[infoset] = (self.gain_cross[infoset] / self.gain_square[infoset]).max(0.0);
            }
        } else if square > 1e-18 {
            // a strategy that didn't move says nothing about k
            let k = (-cross / square).max(0.0);
            let n = seen.min(memory);
            self.gain_count[infoset] = (seen + 1).min(memory + 1);
            self.gain_k[infoset] += (k - self.gain_k[infoset]) / n as f64;
        }
        if self.gain_lift {
            let held: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
            let g = if held > 0.0 { self.gain_k[infoset] / held } else { 0.0 };
            if g > 2.0 * margin {
                // no scale stops this cycle: a larger regret sum takes shorter steps
                let factor = g / (2.0 * margin);
                for r in &mut self.regrets[range] {
                    *r *= factor;
                }
                self.lifts += 1;
            }
        }
    }

    /// With `with_pace`, after the infoset's `gain_update`: its regrets multiplied so that its
    /// gain moves into [low, high]. Below `low` they shrink by g / `low`, but by no less than
    /// `rate` and not below what the pass added (its regrets' L1 norm over their sum); above
    /// `high` they grow by g / `high`. Nothing until the gain has a fit. With
    /// `with_pace_undone_at_restarts` or `with_pace_cap`, the factor joins the infoset's
    /// product; with `with_pace_cap`, a shrink never takes that product below 1 / cap (with
    /// `with_pace_cap_free`, a shrink where g is FREE or more).
    fn pace_update(&mut self, infoset: usize, low: f64, high: Option<f64>, rate: f64) {
        if self.gain_count[infoset] < 2 {
            return;
        }
        let range = self.actions(infoset);
        let held: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
        if held <= 0.0 {
            // no positive regret: no gain to set a pace by
            return;
        }
        let g = self.gain_k[infoset] / held;
        let factor = match high {
            Some(high) if g > high => {
                // a step so long the infoset would cycle: a larger sum takes shorter ones
                self.paced_up += 1;
                g / high
            }
            _ if g > 0.0 && g < low => {
                // crawling: a smaller sum takes longer steps, at most 1 / rate times as long
                // after one pass, and never a sum smaller than the regrets this pass added
                let size: f64 = self.instant[range.clone()].iter().map(|r| r.abs()).sum();
                let mut factor = (g / low).max(rate).max(size / held);
                if let Some(cap) = self.pace_cap
                    && self.pace_cap_free.is_none_or(|free| g >= free)
                {
                    // and never more than `cap` all told (where the gain sees self-feedback)
                    factor = factor.max(1.0 / (cap * self.pace_factor[infoset]));
                }
                if factor >= 1.0 {
                    return;
                }
                self.paced_down += 1;
                factor
            }
            _ => return,
        };
        if !self.pace_factor.is_empty() {
            // for the next restart to take back, or the cap to hold
            self.pace_factor[infoset] *= factor;
        }
        for r in &mut self.regrets[range] {
            *r *= factor;
        }
    }

    /// The prediction's scale now: the switch's, if the run has switched
    fn scale_now(&self) -> f64 {
        match self.switch {
            Some((other, _, _)) if self.switched => other,
            _ => self.predict_scale,
        }
    }

    /// For diagnosis: the accumulated regrets per action (as `current_strategy` lays them
    /// out), and with prediction or restarts the regrets each player's last pass added
    /// (empty otherwise)
    pub fn regrets(&self) -> (&[f64], &[f64]) {
        (&self.regrets, &self.instant)
    }

    /// For diagnosis: per infoset, under `strategy` (laid out as `current_strategy`), the
    /// reach of chance and the other player summed over its histories (what its
    /// counterfactual regrets are weighted by), and its player's own reach (the same at each
    /// of its histories, with perfect recall)
    pub fn reach_of(&self, strategy: &[f64]) -> Vec<[f64; 2]> {
        let tree = &self.tree;
        // per node: chance's reach, P1's own, P2's own; parents come before children
        let mut reach = vec![[0.0f64; 3]; tree.nodes.len()];
        reach[0] = [1.0; 3];
        let mut out = vec![[0.0f64; 2]; self.players.len()];
        for i in 0..tree.nodes.len() {
            let n = tree.nodes[i];
            let r = reach[i];
            let first = n.first_edge as usize;
            let edges = &tree.edges[first..first + n.num_edges as usize];
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in edges {
                        reach[e.child as usize] = [r[0] * e.prob, r[1], r[2]];
                    }
                }
                Kind::Decision(q) => {
                    let infoset = self.infoset_of[i] as usize;
                    let start = self.offsets[infoset] as usize;
                    let (own, other) = if q == Player::P1 { (1, 2) } else { (2, 1) };
                    out[infoset][0] += r[0] * r[other];
                    out[infoset][1] = r[own];
                    for (k, e) in edges.iter().enumerate() {
                        let mut c = r;
                        c[own] *= strategy[start + k];
                        reach[e.child as usize] = c;
                    }
                }
            }
        }
        out
    }

    /// Iterations and restart checks so far: the work done, in iterations
    pub fn work(&self) -> u64 {
        self.iterations + self.checks
    }

    pub fn nodes(&self) -> usize {
        self.tree.nodes.len()
    }

    pub fn infosets(&self) -> usize {
        self.players.len()
    }

    /// Every infoset, in the order the per-action strategies use: a strategy's entry
    /// `entries[i].actions` is infoset i's
    pub fn infoset_entries(&self) -> Vec<InfosetEntry> {
        let mut keys = vec![None; self.players.len()];
        for (i, n) in self.tree.nodes.iter().enumerate() {
            if let Kind::Decision(_) = n.kind {
                keys[self.infoset_of[i] as usize].get_or_insert(n.infoset);
            }
        }
        keys.into_iter()
            .enumerate()
            .map(|(i, key)| InfosetEntry { player: self.players[i], key: key.expect("each infoset has a history"), actions: self.actions(i) })
            .collect()
    }

    fn actions(&self, infoset: usize) -> std::ops::Range<usize> {
        self.offsets[infoset] as usize..self.offsets[infoset + 1] as usize
    }

    /// One iteration: a pass for P1, then one for P2 (against P1's updated strategy)
    pub fn iterate(&mut self) {
        self.iterations += 1;
        if self.predict {
            // a guess is added to the regrets as discounted, so everything is discounted
            // before the first strategy is taken
            self.discount(Player::P1);
            self.discount(Player::P2);
        }
        for p in [Player::P1, Player::P2] {
            self.update_sigma();
            if !self.predict {
                self.discount(p);
            }
            self.pass(p);
            if self.config.floor {
                for i in 0..self.players.len() {
                    if self.players[i] == p {
                        let range = self.actions(i);
                        for r in self.regrets[range].iter_mut() {
                            *r = r.max(0.0);
                        }
                    }
                }
            }
            if let Some((memory, margin)) = self.gain {
                for i in 0..self.players.len() {
                    if self.players[i] == p {
                        self.gain_update(i, memory, margin);
                        if let Some((low, high, rate)) = self.pace {
                            self.pace_update(i, low, high, rate);
                        }
                    }
                }
            }
        }
        if self.renewal.is_some() {
            self.renew();
        }
    }

    /// Regret matching at every infoset, on the regrets plus the guess with prediction
    fn update_sigma(&mut self) {
        let mut sigma = std::mem::take(&mut self.sigma);
        self.strategy_now(1.0, 1.0, &mut sigma);
        self.sigma = sigma;
    }

    /// The strategy the regrets give, with positive and negative ones scaled by these
    /// factors first (for discounts still to come), into `out`
    fn strategy_now(&self, positive: f64, negative: f64, out: &mut [f64]) {
        for i in 0..self.players.len() {
            let range = self.actions(i);
            if self.predict {
                let mut scale = self.scale_now();
                if let Some((_, margin)) = self.gain {
                    // the cycle model's gain: k over the infoset's accumulated regret
                    let held: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
                    let g = if held > 0.0 { self.gain_k[i] / held } else { 0.0 };
                    if g > 0.0 {
                        scale = scale.min((margin / g - 0.5).max(0.0));
                    }
                }
                let mut total = 0.0;
                for a in range.clone() {
                    let r = self.regrets[a];
                    out[a] = (r * if r > 0.0 { positive } else { negative } + scale * self.instant[a]).max(0.0);
                    total += out[a];
                }
                let n = range.len() as f64;
                for a in range {
                    out[a] = if total > 0.0 { out[a] / total } else { 1.0 / n };
                }
            } else {
                // discounts scale an infoset's positive regrets alike
                let total: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
                let n = range.len() as f64;
                for a in range {
                    out[a] = if total > 0.0 { self.regrets[a].max(0.0) / total } else { 1.0 / n };
                }
            }
        }
    }

    /// For experiments: multiplies an infoset's accumulated regrets and the regrets its last
    /// pass added (its prediction) by `factor`, which keeps its strategy and divides the
    /// size of its next steps by `factor` (E16: below 1, an infoset whose large regret sum
    /// keeps it crawling moves faster)
    pub fn scale_infoset(&mut self, infoset: usize, factor: f64) {
        assert!(factor > 0.0, "a regret sum is scaled by a positive factor");
        let range = self.actions(infoset);
        for r in &mut self.regrets[range.clone()] {
            *r *= factor;
        }
        if !self.instant.is_empty() {
            for r in &mut self.instant[range] {
                *r *= factor;
            }
        }
    }

    /// The strategy the next iteration would start with
    pub fn current_strategy(&self) -> Vec<f64> {
        let t = self.iterations as f64;
        let factor = |exponent: Option<f32>| match exponent {
            Some(e) if t >= 1.0 => {
                let w = t.powf(e as f64);
                w / (w + 1.0)
            }
            _ => 1.0,
        };
        let mut out = vec![0.0; self.regrets.len()];
        self.strategy_now(factor(self.config.alpha), factor(self.config.beta), &mut out);
        out
    }

    /// After an iteration, with restarts: adds the strategies it played to the average
    /// since the last restart, keeps a snapshot if one is due, and when a check is due
    /// restarts from the best candidate if its NashConv is low enough
    fn renew(&mut self) {
        if let Some((_, factor, least)) = self.switch
            && (self.iterations - self.switch_mark) as f64 > factor * self.switch_mark.max(least) as f64
        {
            // restarts have stopped coming: try the other scale
            self.switched = !self.switched;
            self.switch_mark = self.iterations;
            self.switches += 1;
        }
        if self.iterations < self.warmup {
            // not yet: the run plays on as if it had no restarts
            return;
        }
        let mut state = self.renewal.take().expect("restarts are on");
        let options = state.options.clone();
        let mut checks = 0;
        if state.gap.is_nan() {
            let current = self.current_strategy();
            state.gap = self.nash_conv_of(&current);
            checks += 1;
        }
        for (sum, &now) in state.sums.iter_mut().zip(&self.played) {
            *sum += now;
        }
        state.count += 1;
        let mut drift = None;
        if state.trend {
            // the plans the iteration played, their midpoint with the last iteration's, and
            // the drift from the mark nearest half the count ago
            let mut plans = self.played.clone();
            for i in 0..self.players.len() {
                let histories = self.histories[i] as f64;
                for x in &mut plans[self.actions(i)] {
                    *x /= histories;
                }
            }
            let mid: Vec<f64> = if state.trend_last.is_empty() { plans.clone() } else { plans.iter().zip(&state.trend_last).map(|(a, b)| 0.5 * (a + b)).collect() };
            state.trend_last = plans;
            let count = state.count;
            if count >= state.next_check && state.gap > state.floor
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
        if options.snapshots > 0 && state.count % options.spacing == 0 {
            // the plans the iteration played: its sums over each infoset's histories
            let mut plans = self.played.clone();
            for i in 0..self.players.len() {
                let histories = self.histories[i] as f64;
                for x in &mut plans[self.actions(i)] {
                    *x /= histories;
                }
            }
            state.snapshots.push(plans, options.snapshots);
        }
        if state.count >= state.next_check && state.gap > state.floor {
            state.next_check = (state.count + 1).max((state.count as f64 * options.growth) as u64);
            let current = self.current_strategy();
            // the best candidate: (its NashConv, what to restart from, the strategy that is,
            // and whether it is low enough to restart from), one that is before one that
            // isn't. The trend is a step along the way rather than a guess at the end, so it
            // restarts when it does no worse than the last restart (and the iterate)
            let mut found: Option<(f64, Vec<f64>, Vec<f64>, bool)> = None;
            let candidates = [Some(state.sums.clone()), if options.snapshots > 0 { state.snapshots.extrapolated() } else { None }, drift];
            for (index, target) in candidates.into_iter().enumerate() {
                let Some(mut target) = target else { continue };
                if options.sparse {
                    for (x, &now) in target.iter_mut().zip(&current) {
                        if now <= 0.0 {
                            *x = 0.0;
                        }
                    }
                }
                let strategy = self.strategy_from(&target, &current);
                let gap = self.nash_conv_of(&strategy);
                checks += 1;
                let passes = gap <= if index == 2 { 1.0 } else { options.share } * state.gap;
                if found.as_ref().is_none_or(|f| (passes && !f.3) || (passes == f.3 && gap < f.0)) {
                    found = Some((gap, target, strategy, passes));
                }
            }
            if let Some((gap, target, strategy, true)) = found {
                let now = self.nash_conv_of(&current);
                checks += 1;
                self.switch_mark = self.iterations;
                if now < gap {
                    // the iterate is better than either: only the average starts again
                    state.gap = now;
                    state.answer = current;
                } else {
                    self.restart_from(&target);
                    state.gap = gap;
                    state.answer = strategy;
                }
                state.sums.fill(0.0);
                state.count = 0;
                state.next_check = 1;
                state.snapshots.clear();
                state.trend_last.clear();
                state.trend_marks.clear();
                self.restarts += 1;
            }
        }
        self.renewal = Some(state);
        self.checks += checks;
    }

    /// Whether restarting from `target` would set this infoset: it has weight there, and
    /// there are regrets to share out
    fn settable(&self, target: &[f64], infoset: usize) -> Option<(f64, f64)> {
        let range = self.actions(infoset);
        let total: f64 = target[range.clone()].iter().sum();
        let mass: f64 = self.regrets[range].iter().sum();
        (total > 0.0 && mass > 0.0).then_some((total, mass))
    }

    /// The strategy that restarting from `target` would play: its shares at each infoset
    /// it would set, elsewhere `current`
    fn strategy_from(&self, target: &[f64], current: &[f64]) -> Vec<f64> {
        let mut out = current.to_vec();
        for i in 0..self.players.len() {
            if let Some((total, _)) = self.settable(target, i) {
                for a in self.actions(i) {
                    out[a] = target[a] / total;
                }
            }
        }
        out
    }

    /// Restarts from `target` (per action, at least 0): at each infoset where it has any
    /// weight, the regrets become its shares times their sum as it stood, and the guess is
    /// dropped. With `with_pace_undone_at_restarts`, every infoset's sum is first divided by
    /// the product of the factors its pace applied since the last restart, and the product
    /// starts again at 1; without it (with only `with_pace_cap`) the products are kept. With
    /// `with_pooled_gain`, every infoset's next pass is left out of its fit of k.
    fn restart_from(&mut self, target: &[f64]) {
        self.gain_skip.fill(true);
        for i in 0..self.players.len() {
            // with the pace undone at restarts: what takes the sum back to where it would
            // stand without the pace (with only the cap, the products carry on)
            let undo = if self.pace_undo { 1.0 / std::mem::replace(&mut self.pace_factor[i], 1.0) } else { 1.0 };
            if let Some((total, mass)) = self.settable(target, i) {
                let mass = mass * undo;
                for a in self.actions(i) {
                    self.regrets[a] = target[a] / total * mass;
                    self.instant[a] = 0.0;
                }
            } else if undo != 1.0 {
                // the restart leaves the infoset's strategy as it is, but not its pace
                let range = self.actions(i);
                for r in &mut self.regrets[range] {
                    *r *= undo;
                }
            }
        }
    }

    /// Before iteration t's update, `p`'s accumulated regrets and strategy sums are
    /// discounted as after iteration t - 1 (DCFR's scheme; Linear CFR is α = β = γ = 1)
    fn discount(&mut self, p: Player) {
        let t = self.iterations as f64;
        if t < 2.0 {
            return;
        }
        let last = t - 1.0;
        let factor = |exponent: Option<f32>| exponent.map(|e| {
            let w = last.powf(e as f64);
            w / (w + 1.0)
        });
        let positive = factor(self.config.alpha);
        let negative = factor(self.config.beta);
        let strategy = if self.config.gamma == 0.0 { None } else { Some((last / t).powf(self.config.gamma as f64)) };
        if positive.is_none() && negative.is_none() && strategy.is_none() {
            return;
        }
        for i in 0..self.players.len() {
            if self.players[i] != p {
                continue;
            }
            for a in self.actions(i) {
                let r = &mut self.regrets[a];
                if *r > 0.0 {
                    if let Some(f) = positive {
                        *r *= f;
                    }
                } else if let Some(f) = negative {
                    *r *= f;
                }
                if let Some(f) = strategy {
                    self.strategy_sums[a] *= f;
                }
            }
        }
    }

    /// Updates `p`'s regrets and strategy sums with the current strategy
    fn pass(&mut self, p: Player) {
        let tree = &self.tree;
        // Forward: reach, parents before children
        self.reach_cf[0] = 1.0;
        self.reach_own[0] = 1.0;
        for i in 0..tree.nodes.len() {
            let n = tree.nodes[i];
            let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
            let first = n.first_edge as usize;
            let edges = &tree.edges[first..first + n.num_edges as usize];
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in edges {
                        self.reach_cf[e.child as usize] = cf * e.prob;
                        self.reach_own[e.child as usize] = own;
                    }
                }
                Kind::Decision(q) => {
                    let start = self.offsets[self.infoset_of[i] as usize] as usize;
                    for (k, e) in edges.iter().enumerate() {
                        let s = self.sigma[start + k];
                        let c = e.child as usize;
                        if q == p {
                            self.reach_cf[c] = cf;
                            self.reach_own[c] = own * s;
                        } else {
                            self.reach_cf[c] = cf * s;
                            self.reach_own[c] = own;
                        }
                    }
                }
            }
        }
        // With prediction or restarts the pass's regrets are set apart, to be the next guess
        let apart = !self.instant.is_empty();
        let keep = !self.played.is_empty();
        let gain = !self.gain_before.is_empty();
        if apart {
            for i in 0..self.players.len() {
                if self.players[i] == p {
                    let range = self.offsets[i] as usize..self.offsets[i + 1] as usize;
                    if gain {
                        // the regrets the last pass added, for the next fit of k
                        self.gain_before[range.clone()].copy_from_slice(&self.instant[range.clone()]);
                    }
                    self.instant[range.clone()].fill(0.0);
                    if keep {
                        self.played[range].fill(0.0);
                    }
                }
            }
        }
        // Backward: values, children before parents; regrets at p's decisions
        let sign = if p == Player::P1 { 1.0 } else { -1.0 };
        for i in (0..tree.nodes.len()).rev() {
            let n = tree.nodes[i];
            let first = n.first_edge as usize;
            let edges = &tree.edges[first..first + n.num_edges as usize];
            self.values[i] = match n.kind {
                Kind::Terminal => sign * n.value,
                Kind::Chance => edges.iter().map(|e| e.prob * self.values[e.child as usize]).sum(),
                Kind::Decision(q) => {
                    let start = self.offsets[self.infoset_of[i] as usize] as usize;
                    let mut v = 0.0;
                    for (k, e) in edges.iter().enumerate() {
                        v += self.sigma[start + k] * self.values[e.child as usize];
                    }
                    if q == p {
                        let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
                        for (k, e) in edges.iter().enumerate() {
                            let regret = cf * (self.values[e.child as usize] - v);
                            if apart {
                                self.instant[start + k] += regret;
                            } else {
                                self.regrets[start + k] += regret;
                            }
                            // Summed over the infoset's histories; with perfect recall every
                            // history has the same own reach, so this only scales the sum.
                            self.strategy_sums[start + k] += own * self.sigma[start + k];
                            if keep {
                                self.played[start + k] += own * self.sigma[start + k];
                            }
                        }
                    }
                    v
                }
            };
        }
        if apart {
            for i in 0..self.players.len() {
                if self.players[i] == p {
                    for a in self.offsets[i] as usize..self.offsets[i + 1] as usize {
                        self.regrets[a] += self.instant[a];
                    }
                }
            }
        }
    }

    /// The average strategy, per action: uniform where nothing was added
    pub fn average_strategy(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.strategy_sums.len()];
        for i in 0..self.players.len() {
            let range = self.actions(i);
            let sum: f64 = self.strategy_sums[range.clone()].iter().sum();
            let count = range.len() as f64;
            for a in range {
                out[a] = if sum > 0.0 { self.strategy_sums[a] / sum } else { 1.0 / count };
            }
        }
        out
    }

    /// The exact exploitability of a strategy given per action, as this solver numbers them
    ///
    /// # Panics
    /// If an infoset's probabilities aren't finite, at least 0 and sum to 1, within what a
    /// strategy saved as `f32`s may be off by
    pub fn exploitability_of(&mut self, strategy: &[f64]) -> Exploitability {
        self.exploitability_within(strategy, best_response::F32_SUM)
    }

    /// `exploitability_of`, with each infoset's probabilities summing to 1 within `tolerance`
    fn exploitability_within(&mut self, strategy: &[f64], tolerance: f64) -> Exploitability {
        for i in 0..self.players.len() {
            if let Some(fault) = best_response::fault(strategy[self.actions(i)].iter().copied(), tolerance) {
                let node = self.infoset_of.iter().position(|&x| x == i as u32).expect("each infoset has a history");
                panic!("Not a strategy at {}'s infoset {} ({:#018x}): {}", self.players[i], i, self.tree.nodes[node].infoset, fault);
            }
        }
        for i in 0..self.tree.nodes.len() {
            let n = self.tree.nodes[i];
            if let Kind::Decision(_) = n.kind {
                let range = self.actions(self.infoset_of[i] as usize);
                let first = n.first_edge as usize;
                for (e, a) in self.tree.edges[first..first + range.len()].iter_mut().zip(range) {
                    e.prob = strategy[a];
                }
            }
        }
        self.tree.exploitability_with_edges()
    }

    fn nash_conv_of(&mut self, strategy: &[f64]) -> f64 {
        self.exploitability_within(strategy, best_response::F64_SUM).nash_conv()
    }

    /// The average strategy's exact exploitability
    pub fn exploitability(&mut self) -> Exploitability {
        let average = self.average_strategy();
        self.exploitability_within(&average, best_response::F64_SUM)
    }

    /// The lowest exact exploitability among the strategies the run can answer with: its
    /// average, the strategy the next iteration would play, and with restarts the one the
    /// last restart started from. Predictive rules and restarts are judged by this: their
    /// averages lag far behind.
    pub fn best_exploitability(&mut self) -> Exploitability {
        self.best_strategy().1
    }

    /// The strategy `best_exploitability` judges by (the average, the current strategy or
    /// the last restart's, whichever has the lowest NashConv; the average on a tie), per
    /// action as `infoset_entries` lays them out, and its exploitability. Each candidate is
    /// evaluated exactly, which costs about an iteration's work apiece.
    pub fn best_strategy(&mut self) -> (Vec<f64>, Exploitability) {
        let mut best = self.average_strategy();
        let mut result = self.exploitability_within(&best, best_response::F64_SUM);
        let mut others = vec![self.current_strategy()];
        if let Some(state) = &self.renewal
            && !state.answer.is_empty()
        {
            others.push(state.answer.clone());
        }
        for strategy in others {
            let other = self.exploitability_within(&strategy, best_response::F64_SUM);
            if other.nash_conv() < result.nash_conv() {
                (best, result) = (strategy, other);
            }
        }
        (best, result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{KuhnPoker, Leduc};

    /// The layout covers every action once, in order, with one entry per (player, key);
    /// the best strategy is a strategy and scores as `best_exploitability` says
    #[test]
    fn layout_and_best_strategy() {
        let mut solver = FullWidth::new(&Leduc::new(), RegretConfig::predictive_discounted_plus()).with_restarts(Restarts::default());
        for _ in 0..200 {
            solver.iterate();
        }
        let entries = solver.infoset_entries();
        assert_eq!(entries.len(), solver.infosets());
        let mut next = 0;
        let mut seen = std::collections::HashSet::new();
        for e in &entries {
            assert_eq!(e.actions.start, next);
            assert!(e.actions.end > e.actions.start);
            next = e.actions.end;
            assert!(seen.insert((e.player == Player::P1, e.key)));
        }
        let (best, result) = solver.best_strategy();
        assert_eq!(next, best.len());
        for e in &entries {
            let sum: f64 = best[e.actions.clone()].iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "{}", sum);
        }
        assert_eq!(solver.best_exploitability().nash_conv(), result.nash_conv());
        assert_eq!(solver.exploitability_of(&best).nash_conv(), result.nash_conv());
        assert!(result.nash_conv() <= solver.exploitability().nash_conv());
    }

    /// A strategy saved as `f32`s is still one; a NaN, a negative probability or a row that
    /// sums to 0.9 is refused, at the infoset it stands at
    #[test]
    fn refuses_what_is_no_strategy() {
        for mut solver in [FullWidth::new(&KuhnPoker::new(), RegretConfig::vanilla()), FullWidth::new(&Leduc::new(), RegretConfig::vanilla())] {
            for _ in 0..20 {
                solver.iterate();
            }
            let average = solver.average_strategy();
            let rounded: Vec<f64> = average.iter().map(|&p| p as f32 as f64).collect();
            let (a, b) = (solver.exploitability().nash_conv(), solver.exploitability_of(&rounded).nash_conv());
            assert!((a - b).abs() < 1e-5, "{} {}", a, b);
        }
        for (row, says) in [([f64::NAN, 1.0], "probability 0 is NaN"), ([1.5, -0.5], "probability 1 is -0.5"), ([0.5, 0.4], "the probabilities sum to 0.9"), ([0.5, 0.500001], "")] {
            let refused = std::panic::catch_unwind(|| {
                let mut solver = FullWidth::new(&KuhnPoker::new(), RegretConfig::vanilla());
                let mut strategy = solver.average_strategy();
                let entry = &solver.infoset_entries()[3];
                strategy[entry.actions.clone()].copy_from_slice(&row);
                solver.exploitability_of(&strategy);
            });
            let message = refused.err().map(|e| e.downcast_ref::<String>().expect("a message").clone()).unwrap_or_default();
            assert!(message.contains(says) && message.contains("infoset 3 ") != says.is_empty(), "{:?}: {}", row, message);
        }
    }

    fn converges(config: RegretConfig, iterations: usize, below: f64) {
        let mut solver = FullWidth::new(&Leduc::new(), config);
        for _ in 0..iterations {
            solver.iterate();
        }
        let e = solver.exploitability().exploitability();
        assert!(e < below, "Leduc exploitability {} after {} iterations", e, iterations);
    }

    #[test]
    fn kuhn_converges_to_the_game_value() {
        let mut solver = FullWidth::new(&KuhnPoker::new(), RegretConfig::plus());
        for _ in 0..1000 {
            solver.iterate();
        }
        let result = solver.exploitability();
        assert!(result.exploitability() < 1e-3, "{}", result.exploitability());
        assert!((result.profile_value + 1.0 / 18.0).abs() < 1e-3);
        assert_eq!(solver.infosets(), 12);
    }

    /// Scaling an infoset's regrets keeps the strategy every infoset plays now, and the scaled
    /// infoset then moves further in a step than it would have
    #[test]
    fn scaling_an_infoset_keeps_its_strategy() {
        let make = || {
            let mut solver = FullWidth::new(&Leduc::new(), RegretConfig::predictive_discounted_plus()).predictive_scaled(0.25);
            for _ in 0..50 {
                solver.iterate();
            }
            solver
        };
        let (mut plain, mut scaled) = (make(), make());
        let before = scaled.current_strategy();
        let entries = scaled.infoset_entries();
        let moved = |a: &[f64], b: &[f64], range: std::ops::Range<usize>| range.map(|x| (a[x] - b[x]).abs()).sum::<f64>();
        // the infoset whose strategy the next pass moves most
        let mut probe = make();
        probe.iterate();
        let after = probe.current_strategy();
        let i = (0..entries.len())
            .max_by(|&x, &y| moved(&before, &after, entries[x].actions.clone()).total_cmp(&moved(&before, &after, entries[y].actions.clone())))
            .unwrap();
        scaled.scale_infoset(i, 0.5);
        let now = scaled.current_strategy();
        assert!(before.iter().zip(&now).all(|(a, b)| (a - b).abs() < 1e-12));
        plain.iterate();
        scaled.iterate();
        let range = entries[i].actions.clone();
        let (p, q) = (moved(&before, &plain.current_strategy(), range.clone()), moved(&before, &scaled.current_strategy(), range));
        assert!(p > 0.0 && q > p, "{} {}", p, q);
    }

    /// PDCFR+ reaches rounding error on Kuhn in its last iterate, and restarts take a game
    /// with a flat equilibrium there where PCFR+ alone crawls
    #[test]
    fn prediction_and_restarts_converge() {
        let mut solver = FullWidth::new(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus()).predictive();
        for _ in 0..1000 {
            solver.iterate();
        }
        assert!(solver.best_exploitability().nash_conv() < 1e-12);
        assert!(solver.exploitability().nash_conv() < 1e-6);
        assert_eq!(solver.checks, 0);

        let mut restarted = FullWidth::new(&Leduc::new(), RegretConfig::predictive_plus()).predictive().with_restarts(Restarts::default());
        let mut plain = FullWidth::new(&Leduc::new(), RegretConfig::predictive_plus()).predictive();
        while restarted.work() < 400 {
            restarted.iterate();
        }
        for _ in 0..400 {
            plain.iterate();
        }
        assert!(restarted.checks > 0 && restarted.restarts > 0);
        let (a, b) = (restarted.best_exploitability().nash_conv(), plain.best_exploitability().nash_conv());
        assert!(a < 0.05 && b < 0.05, "{} {}", a, b);
    }

    /// With the pace undone at restarts, a restart divides each infoset's regrets by the
    /// product of the factors its pace applied since the last one, where it sets the
    /// infoset's strategy (dropping its guess) and where it doesn't, and starts the
    /// products again at 1
    #[test]
    fn pace_undone_at_restarts() {
        let mut solver = FullWidth::with_threads(&Leduc::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_projected_gain(10, 0.6)
            .with_pace(0.1, None, 0.5)
            .with_pace_undone_at_restarts();
        for _ in 0..200 {
            solver.iterate();
        }
        assert!(solver.paced_down > 0 && solver.restarts > 0);
        // by hand: a restart to the current strategy, but with no weight at `kept`, so that
        // it doesn't set that infoset; `set`'s pace at a quarter and `kept`'s at a half, and
        // a guess at both to see which one the restart drops
        let held = |s: &FullWidth, i: usize| s.regrets[s.actions(i)].iter().sum::<f64>();
        let mut found = (0..solver.infosets()).filter(|&i| held(&solver, i) > 0.0);
        let (set, kept) = (found.next().unwrap(), found.next().unwrap());
        let mut target = solver.current_strategy();
        target[solver.actions(kept)].fill(0.0);
        solver.pace_factor.fill(1.0);
        solver.pace_factor[set] = 0.25;
        solver.pace_factor[kept] = 0.5;
        for i in [set, kept] {
            let range = solver.actions(i);
            solver.instant[range].fill(0.5);
        }
        let before = held(&solver, set);
        let doubled: Vec<f64> = solver.regrets[solver.actions(kept)].iter().map(|r| 2.0 * r).collect();
        solver.restart_from(&target);
        let after = held(&solver, set);
        assert!((after - 4.0 * before).abs() <= 1e-12 * after, "{} {}", before, after);
        assert!(solver.instant[solver.actions(set)].iter().all(|&r| r == 0.0));
        assert_eq!(solver.regrets[solver.actions(kept)], doubled[..]);
        assert!(solver.instant[solver.actions(kept)].iter().all(|&r| r == 0.5));
        assert!(solver.pace_factor.iter().all(|&f| f == 1.0));
    }

    #[test]
    #[should_panic(expected = "The pace is undone at restarts: set with_restarts first")]
    fn pace_undone_needs_restarts() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_gain(10, 0.3)
            .with_pace(0.1, None, 0.5)
            .with_pace_undone_at_restarts();
    }

    #[test]
    #[should_panic(expected = "The undo takes back what the pace did: set with_pace first")]
    fn pace_undone_needs_a_pace() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_gain(10, 0.3)
            .with_pace_undone_at_restarts();
    }

    /// A capped pace: over runs with restarts no infoset's product of pace factors falls
    /// below 1 / cap, and a cap of 4 holds some at 1/4. Without the undo a restart keeps the
    /// products (and the sums as the pace left them); with it, set before the cap or after, a
    /// restart still divides each sum by its product and starts the products again at 1.
    #[test]
    fn pace_capped() {
        let paced = || FullWidth::with_threads(&Leduc::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_projected_gain(10, 0.6)
            .with_pace(0.4, None, 0.5);
        // the undo after the cap here, and before it below
        let runs = [
            (4.0, paced().with_pace_cap(4.0)),
            (4.0, paced().with_pace_cap(4.0).with_pace_undone_at_restarts()),
            (100.0, paced().with_pace_cap(100.0)),
        ];
        for (cap, mut solver) in runs {
            let undo = solver.pace_undo;
            let mut held = 0;
            for _ in 0..300 {
                solver.iterate();
                for &f in &solver.pace_factor {
                    assert!(f * cap >= 1.0 - 1e-12, "cap {}, undo {}: {}", cap, undo, f);
                    held += ((f * cap - 1.0).abs() <= 1e-12) as usize;
                }
            }
            assert!(solver.paced_down > 0 && solver.restarts > 0, "cap {}, undo {}", cap, undo);
            if cap == 4.0 {
                // a cap this low binds
                assert!(held > 0, "cap {}, undo {}", cap, undo);
            }
        }
        // by hand: a restart to the current strategy, with every product at a half
        let sum = |s: &FullWidth, i: usize| s.regrets[s.actions(i)].iter().sum::<f64>();
        for undo in [false, true] {
            let mut solver = if undo { paced().with_pace_undone_at_restarts().with_pace_cap(4.0) } else { paced().with_pace_cap(4.0) };
            for _ in 0..100 {
                solver.iterate();
            }
            let i = (0..solver.infosets()).find(|&i| sum(&solver, i) > 0.0).unwrap();
            let before = sum(&solver, i);
            solver.pace_factor.fill(0.5);
            let target = solver.current_strategy();
            solver.restart_from(&target);
            let (after, want) = (sum(&solver, i), if undo { 2.0 * before } else { before });
            assert!((after - want).abs() <= 1e-12 * want, "undo {}: {} then {}", undo, before, after);
            assert!(solver.pace_factor.iter().all(|&f| f == if undo { 1.0 } else { 0.5 }), "undo {}", undo);
        }
    }

    #[test]
    #[should_panic(expected = "The cap bounds what the pace shrinks: set with_pace first")]
    fn pace_cap_needs_a_pace() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_gain(10, 0.3)
            .with_pace_cap(100.0);
    }

    #[test]
    #[should_panic(expected = "The pace's cap is at least 1 and finite")]
    fn pace_cap_is_at_least_one() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_gain(10, 0.3)
            .with_pace(0.1, None, 0.5)
            .with_pace_cap(0.5);
    }

    /// A cap with FREE, with the undo and without: a FREE no g reaches is the cap alone and
    /// a FREE above any g that shrinks is the pace without the cap, to the last bit (the
    /// products the cap keeps change no regret), and a FREE between differs from both
    #[test]
    fn pace_capped_free() {
        let paced = |undo: bool| {
            let solver = FullWidth::with_threads(&Leduc::new(), RegretConfig::predictive_discounted_plus(), 1)
                .predictive()
                .with_restarts(Restarts::default())
                .with_projected_gain(10, 0.6)
                .with_pace(0.4, None, 0.5);
            if undo { solver.with_pace_undone_at_restarts() } else { solver }
        };
        let run = |mut solver: FullWidth| {
            for _ in 0..300 {
                solver.iterate();
            }
            (solver.regrets().0.to_vec(), solver.paced_down)
        };
        let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for undo in [false, true] {
            let (plain, _) = run(paced(undo));
            let (capped, _) = run(paced(undo).with_pace_cap(4.0));
            let (closed, _) = run(paced(undo).with_pace_cap(4.0).with_pace_cap_free(1e-300));
            let (open, _) = run(paced(undo).with_pace_cap(4.0).with_pace_cap_free(1e300));
            let (between, down) = run(paced(undo).with_pace_cap(4.0).with_pace_cap_free(0.1));
            // a cap this low binds, so the pace without it differs
            assert!(!same(&plain, &capped), "undo {}", undo);
            assert!(same(&capped, &closed), "undo {}", undo);
            assert!(same(&plain, &open), "undo {}", undo);
            assert!(down > 0 && !same(&between, &capped) && !same(&between, &plain), "undo {}", undo);
        }
    }

    #[test]
    #[should_panic(expected = "FREE frees shrinks from the cap: set with_pace_cap first")]
    fn pace_cap_free_needs_a_cap() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_gain(10, 0.3)
            .with_pace(0.1, None, 0.5)
            .with_pace_cap_free(0.001);
    }

    #[test]
    #[should_panic(expected = "The cap's FREE is above 0 and finite")]
    fn pace_cap_free_is_above_zero() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_gain(10, 0.3)
            .with_pace(0.1, None, 0.5)
            .with_pace_cap(100.0)
            .with_pace_cap_free(0.0);
    }

    #[test]
    #[should_panic(expected = "The cap's FREE is above 0 and finite")]
    fn pace_cap_free_is_finite() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_gain(10, 0.3)
            .with_pace(0.1, None, 0.5)
            .with_pace_cap(100.0)
            .with_pace_cap_free(f64::INFINITY);
    }

    #[test]
    #[should_panic(expected = "The lift is set from the gain: set with_gain or with_projected_gain first")]
    fn gain_lift_needs_a_gain() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_gain_lift();
    }

    #[test]
    #[should_panic(expected = "The pooled fit is the gain's: set with_gain or with_projected_gain first")]
    fn pooled_gain_needs_a_gain() {
        let _ = FullWidth::with_threads(&KuhnPoker::new(), RegretConfig::predictive_discounted_plus(), 1)
            .predictive()
            .with_restarts(Restarts::default())
            .with_pooled_gain();
    }

    #[test]
    fn leduc_converges_with_each_scheme() {
        converges(RegretConfig::vanilla(), 1000, 0.02);
        converges(RegretConfig::linear(), 1000, 0.01);
        converges(RegretConfig::discounted(), 1000, 0.005);
        converges(RegretConfig::plus(), 1000, 0.005);
    }

    /// NashConv of the average after 100 iterations on Leduc, against values from outside: a
    /// rewrite in Python of the game, the rules and the best response, made by a reviewer who
    /// ran none of this code (2026-12-26), has 2.683e-2, 1.550e-2 and 3.972e-2. The tolerance
    /// leaves room for the order sums are added up in, not for another exponent. The last one
    /// is with PDCFR+'s alpha rounded to f32, as `RegretConfig` holds it; with 2.3 in f64 the
    /// rewrite and the lab have 4.104e-2 (the lab's test of the same name).
    #[test]
    fn leduc_after_100_iterations_as_an_independent_rewrite_has_it() {
        for (config, predict, want) in [
            (RegretConfig::plus(), false, 2.683e-2),
            (RegretConfig::discounted(), false, 1.550e-2),
            (RegretConfig::predictive_discounted_plus(), true, 3.972e-2),
        ] {
            let name = format!("{:?}", config);
            let mut solver = FullWidth::with_threads(&Leduc::new(), config, 1);
            if predict {
                solver = solver.predictive();
            }
            for _ in 0..100 {
                solver.iterate();
            }
            let got = solver.exploitability().nash_conv();
            assert!((got / want - 1.0).abs() < 2e-3, "{}: {:e}, not {:e}", name, got, want);
        }
    }

    /// Liar's dice is OpenSpiel's: its game value there (sequence_form_lp_test.py; also in
    /// Neller & Lanctot 2013) lies between what the two best responses leave the players
    #[test]
    fn liars_dice_has_openspiels_game_value() {
        let mut solver = FullWidth::with_threads(&crate::game::LiarsDice::new(), RegretConfig::discounted(), 1);
        for _ in 0..100 {
            solver.iterate();
        }
        let (p1, p2) = solver.exploitability().best_response_values;
        assert!(-p2 <= -0.027131782945736 && -0.027131782945736 <= p1 && p1 + p2 < 5e-3, "{} {}", -p2, p1);
    }
}
