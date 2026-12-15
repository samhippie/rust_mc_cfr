//! CFR on a `GameTree`: full passes, external sampling and outcome sampling, with the
//! regret-matching family of update rules
//!
//! The update rules and the two sampling schemes are the ones `full_width` and `cfr`
//! implement on `Game`s (the tests hold them to the same answers), restated on arrays.
//! Discounts are exact however long an infoset goes unvisited (see `discount`).

use super::discount::Discount;
use super::tree::{GameTree, Kind};
use crate::regret::RegretConfig;
use crate::rng::FastRng;

/// How an infoset accumulates regret and how the average strategy is weighted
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
}

impl Rule {
    pub fn vanilla() -> Rule {
        Rule { alpha: None, beta: None, gamma: 0.0, floor: false }
    }

    pub fn linear() -> Rule {
        Rule { alpha: Some(1.0), beta: Some(1.0), gamma: 1.0, floor: false }
    }

    pub fn discounted() -> Rule {
        Rule { alpha: Some(1.5), beta: Some(0.0), gamma: 2.0, floor: false }
    }

    pub fn plus() -> Rule {
        Rule { alpha: None, beta: None, gamma: 1.0, floor: true }
    }

    /// `cfr`, `linear`, `dcfr`, `plus`, or `dcfr:ALPHA:BETA:GAMMA` with `-` for an exponent
    /// that never discounts; a trailing `+` floors regrets at 0
    pub fn parse(text: &str) -> Result<Rule, String> {
        let (body, floor) = match text.strip_suffix('+') {
            Some(body) => (body, true),
            None => (text, false),
        };
        let mut rule = match body {
            "cfr" | "vanilla" => Rule::vanilla(),
            "linear" | "lcfr" => Rule::linear(),
            "dcfr" | "discounted" => Rule::discounted(),
            "plus" => Rule::plus(),
            _ => {
                let parts: Vec<&str> = body.split(':').collect();
                if parts.len() != 4 || parts[0] != "dcfr" {
                    return Err(format!("Unknown algorithm: {}", text));
                }
                let exponent = |s: &str| -> Result<Option<f64>, String> {
                    if s == "-" {
                        return Ok(None);
                    }
                    s.parse().map(Some).map_err(|_| format!("Bad exponent in {}: {}", text, s))
                };
                Rule {
                    alpha: exponent(parts[1])?,
                    beta: exponent(parts[2])?,
                    gamma: exponent(parts[3])?.unwrap_or(0.0),
                    floor: false,
                }
            }
        };
        rule.floor |= floor;
        Ok(rule)
    }

    /// The text `parse` reads back
    pub fn label(&self) -> String {
        for name in ["cfr", "linear", "dcfr", "plus"] {
            if Rule::parse(name).as_ref() == Ok(self) {
                return name.to_string();
            }
        }
        let exponent = |e: Option<f64>| e.map(|e| e.to_string()).unwrap_or_else(|| String::from("-"));
        format!("dcfr:{}:{}:{}{}", exponent(self.alpha), exponent(self.beta), self.gamma, if self.floor { "+" } else { "" })
    }

    /// The same rule for the `Game`-walking solvers
    pub fn to_config(&self) -> RegretConfig {
        RegretConfig {
            alpha: self.alpha.map(|a| a as f32),
            beta: self.beta.map(|b| b as f32),
            gamma: self.gamma as f32,
            floor: self.floor,
            is_strategy: false,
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
}

impl Estimator {
    /// `full`, `es`, `os` (epsilon 0.6) or `os:EPSILON`
    pub fn parse(text: &str) -> Result<Estimator, String> {
        match text {
            "full" => Ok(Estimator::Full),
            "es" | "external" => Ok(Estimator::External),
            "os" | "outcome" => Ok(Estimator::Outcome { epsilon: 0.6 }),
            _ => match text.strip_prefix("os:").map(|e| e.parse::<f64>()) {
                Some(Ok(epsilon)) if epsilon > 0.0 && epsilon <= 1.0 => Ok(Estimator::Outcome { epsilon }),
                _ => Err(format!("Unknown estimator: {} (full, es, os or os:EPSILON)", text)),
            },
        }
    }

    pub fn label(&self) -> String {
        match self {
            Estimator::Full => String::from("full"),
            Estimator::External => String::from("es"),
            Estimator::Outcome { epsilon } => format!("os:{}", epsilon),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Algo {
    pub rule: Rule,
    pub estimator: Estimator,
    /// With sampling: traversals per player in one iteration. The discounts and the
    /// average's weights advance once per iteration; players alternate every traversal.
    pub batch: u64,
}

pub struct Solver<'g> {
    game: &'g GameTree,
    algo: Algo,
    /// Accumulated regrets and average-strategy sums, per action (`GameTree::actions`)
    pub regrets: Vec<f64>,
    pub strategy_sums: Vec<f64>,
    /// The iteration each infoset's regrets are discounted up to (0 = never touched)
    last: Vec<u64>,
    positive: Option<Discount>,
    negative: Option<Discount>,
    rng: FastRng,
    /// Nodes visited so far: the measure of work that doesn't depend on the machine
    pub touches: u64,
    /// Full-width iterations (a pass per player each), or sampled traversals
    pub steps: u64,
    /// Play this strategy instead of regret matching, to measure what the updates expect
    pub frozen: Option<Vec<f64>>,
    // a full pass's buffers: the current strategy per action, then per node
    sigma: Vec<f64>,
    reach_cf: Vec<f64>,
    reach_own: Vec<f64>,
    values: Vec<f64>,
    // a traversal's buffers, as a stack
    scratch: Vec<f64>,
    top: usize,
}

impl<'g> Solver<'g> {
    pub fn new(game: &'g GameTree, algo: Algo, seed: u64) -> Solver<'g> {
        assert!(algo.batch >= 1, "batch must be at least 1");
        let actions = game.num_actions();
        let nodes = if algo.estimator == Estimator::Full { game.nodes.len() } else { 0 };
        Solver {
            game,
            regrets: vec![0.0; actions],
            strategy_sums: vec![0.0; actions],
            last: vec![0; game.infosets()],
            positive: algo.rule.alpha.map(Discount::new),
            negative: algo.rule.beta.map(Discount::new),
            rng: FastRng::from_seed(seed),
            touches: 0,
            steps: 0,
            frozen: None,
            sigma: vec![0.0; if nodes > 0 { actions } else { 0 }],
            reach_cf: vec![0.0; nodes],
            reach_own: vec![0.0; nodes],
            values: vec![0.0; nodes],
            scratch: vec![],
            top: 0,
            algo,
        }
    }

    /// One full-width iteration, or one sampled traversal
    pub fn step(&mut self) {
        match self.algo.estimator {
            Estimator::Full => self.full_iteration(),
            Estimator::External => {
                let (player, t) = self.traversal();
                let w = self.weight(t);
                self.external(0, player, t, w);
                self.steps += 1;
            }
            Estimator::Outcome { epsilon } => {
                let (player, t) = self.traversal();
                let w = self.weight(t);
                self.outcome(0, player, t, w, epsilon, 1.0);
                self.steps += 1;
            }
        }
    }

    /// The next traversal's player and iteration (counted from 1)
    fn traversal(&self) -> (u8, u64) {
        ((self.steps % 2) as u8, self.steps / (2 * self.algo.batch) + 1)
    }

    /// Iteration t's weight in the average strategy
    fn weight(&self, t: u64) -> f64 {
        let gamma = self.algo.rule.gamma;
        if gamma == 0.0 { 1.0 } else { (t as f64).powf(gamma) }
    }

    /// Applies the discounts an infoset's regrets owe at iteration `t`
    fn catch_up(&mut self, infoset: usize, t: u64) {
        if self.positive.is_none() && self.negative.is_none() {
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
        let positive = self.positive.as_mut().map_or(1.0, |d| d.product(last, t));
        let negative = self.negative.as_mut().map_or(1.0, |d| d.product(last, t));
        for r in self.regrets[self.game.actions(infoset)].iter_mut() {
            *r *= if *r > 0.0 { positive } else { negative };
        }
    }

    /// The strategy an infoset plays at iteration `t`, into `out`
    fn strategy_at(&mut self, infoset: usize, t: u64, out: &mut [f64]) {
        let range = self.game.actions(infoset);
        if let Some(frozen) = &self.frozen {
            out.copy_from_slice(&frozen[range]);
            return;
        }
        self.catch_up(infoset, t);
        regret_match(&self.regrets[range], out);
    }

    fn add_regret(&mut self, slot: usize, regret: f64) {
        let r = &mut self.regrets[slot];
        *r += regret;
        if self.algo.rule.floor && *r < 0.0 {
            *r = 0.0;
        }
    }

    /// A pass for P1, then one for P2 against P1's updated strategy
    fn full_iteration(&mut self) {
        let t = self.steps + 1;
        let w = self.weight(t);
        let game = self.game;
        for player in 0..2u8 {
            // The strategies come from the regrets as they stand, and only then are the
            // player's own discounted: the same strategies either way, but in this order
            // the arithmetic is `full_width::FullWidth`'s to the last bit.
            for infoset in 0..game.infosets() {
                let range = game.actions(infoset);
                match &self.frozen {
                    Some(frozen) => self.sigma[range.clone()].copy_from_slice(&frozen[range]),
                    None => regret_match(&self.regrets[range.clone()], &mut self.sigma[range]),
                }
            }
            for (infoset, &owner) in game.info_player.iter().enumerate() {
                if owner == player {
                    self.catch_up(infoset, t);
                }
            }
            self.full_pass(player, w);
            self.touches += game.nodes.len() as u64;
        }
        self.steps += 1;
    }

    /// Updates `player`'s regrets and strategy sums with the strategy in `sigma`
    fn full_pass(&mut self, player: u8, w: f64) {
        let g = self.game;
        // Forward: reach, parents before children
        self.reach_cf[0] = 1.0;
        self.reach_own[0] = 1.0;
        for (i, n) in g.nodes.iter().enumerate() {
            let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in g.edges(i) {
                        let c = g.children[e] as usize;
                        self.reach_cf[c] = cf * g.chance[e];
                        self.reach_own[c] = own;
                    }
                }
                Kind::Decision(q) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    for (k, e) in g.edges(i).enumerate() {
                        let s = self.sigma[start + k];
                        let c = g.children[e] as usize;
                        if q == player {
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
        // Backward: values, children before parents; regrets at the player's decisions
        let sign = if player == 0 { 1.0 } else { -1.0 };
        for i in (0..g.nodes.len()).rev() {
            let n = &g.nodes[i];
            self.values[i] = match n.kind {
                Kind::Terminal => sign * n.value,
                Kind::Chance => g.edges(i).map(|e| g.chance[e] * self.values[g.children[e] as usize]).sum(),
                Kind::Decision(q) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    let mut v = 0.0;
                    for (k, e) in g.edges(i).enumerate() {
                        v += self.sigma[start + k] * self.values[g.children[e] as usize];
                    }
                    if q == player {
                        let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
                        for (k, e) in g.edges(i).enumerate() {
                            self.regrets[start + k] += cf * (self.values[g.children[e] as usize] - v);
                            // Summed over the infoset's histories; with perfect recall every
                            // history has the same own reach, so this only scales the sum.
                            self.strategy_sums[start + k] += w * own * self.sigma[start + k];
                        }
                    }
                    v
                }
            };
        }
        if self.algo.rule.floor {
            for infoset in 0..g.infosets() {
                if g.info_player[infoset] == player {
                    for r in self.regrets[g.actions(infoset)].iter_mut() {
                        *r = r.max(0.0);
                    }
                }
            }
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

    fn sample_chance(&mut self, node: usize) -> usize {
        let g = self.game;
        let edges = g.edges(node);
        let k = sample(&mut self.rng, &g.chance[edges.clone()]);
        g.children[edges.start + k] as usize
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
                Kind::Chance => node = self.sample_chance(node),
                Kind::Decision(q) => {
                    let infoset = n.infoset as usize;
                    let start = g.info_offset[infoset] as usize;
                    let count = n.num_edges as usize;
                    let first = n.first_edge as usize;
                    let base = self.reserve(2 * count);
                    self.strategy_to_scratch(infoset, t, base, count);
                    if q == player {
                        self.top = base + 2 * count;
                        for k in 0..count {
                            let v = self.external(g.children[first + k], player, t, w);
                            self.scratch[base + count + k] = v;
                        }
                        self.top = base;
                        let mut expected = 0.0;
                        for k in 0..count {
                            expected += self.scratch[base + k] * self.scratch[base + count + k];
                        }
                        for k in 0..count {
                            self.add_regret(start + k, self.scratch[base + count + k] - expected);
                        }
                        return expected;
                    }
                    // The opponent's current strategy goes into its average; sampling its
                    // actions already weights this by its reach
                    for k in 0..count {
                        self.strategy_sums[start + k] += w * self.scratch[base + k];
                    }
                    let k = sample(&mut self.rng, &self.scratch[base..base + count]);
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
                Kind::Chance => node = self.sample_chance(node),
                Kind::Decision(q) => {
                    let infoset = n.infoset as usize;
                    let start = g.info_offset[infoset] as usize;
                    let count = n.num_edges as usize;
                    let first = n.first_edge as usize;
                    let base = self.reserve(count);
                    self.strategy_to_scratch(infoset, t, base, count);
                    if q == player {
                        let a = if self.rng.next_f64() < epsilon {
                            self.rng.below(count)
                        } else {
                            sample(&mut self.rng, &self.scratch[base..base + count])
                        };
                        let sigma_a = self.scratch[base + a];
                        let sample_a = epsilon / count as f64 + (1.0 - epsilon) * sigma_a;
                        self.top = base + count;
                        let (u, rho) = self.outcome(g.children[first + a], player, t, w, epsilon, reach * sample_a);
                        self.top = base;
                        // the sampled action's counterfactual value; divided by `reach` so
                        // the expected update is external sampling's
                        let value_a = u * rho / sample_a;
                        for k in 0..count {
                            // against the infoset's value, sigma_a * value_a (the other actions' samples are 0)
                            let regret = if k == a { value_a * (1.0 - sigma_a) } else { -sigma_a * value_a };
                            self.add_regret(start + k, regret / reach);
                        }
                        return (u, rho * sigma_a / sample_a);
                    }
                    for k in 0..count {
                        self.strategy_sums[start + k] += w * self.scratch[base + k] / reach;
                    }
                    let k = sample(&mut self.rng, &self.scratch[base..base + count]);
                    node = g.children[first + k] as usize;
                }
            }
        }
    }

    /// The strategy the next iteration would play, per action
    pub fn current_strategy(&self, out: &mut Vec<f64>) {
        out.resize(self.regrets.len(), 0.0);
        for infoset in 0..self.game.infosets() {
            let range = self.game.actions(infoset);
            // discounts still owed scale an infoset's positive regrets alike, so they don't
            // change this
            regret_match(&self.regrets[range.clone()], &mut out[range]);
        }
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

/// Positive regrets normalised, or uniform if there are none
fn regret_match(regrets: &[f64], out: &mut [f64]) {
    let mut total = 0.0;
    for (o, &r) in out.iter_mut().zip(regrets) {
        // max also turns a NaN into 0
        *o = r.max(0.0);
        total += *o;
    }
    if total > 0.0 {
        for o in out.iter_mut() {
            *o /= total;
        }
    } else {
        out.fill(1.0 / regrets.len() as f64);
    }
}

/// An index drawn with the given probabilities (which sum to 1)
fn sample(rng: &mut FastRng, probs: &[f64]) -> usize {
    let mut x = rng.next_f64();
    let mut last = probs.len() - 1;
    for (i, &p) in probs.iter().enumerate() {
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
        for text in ["cfr", "linear", "dcfr", "plus", "dcfr:2:0.5:3", "dcfr:-:-:2+", "dcfr:1.5:0:2+"] {
            let rule = Rule::parse(text).unwrap();
            assert_eq!(rule.label(), text);
            assert_eq!(Rule::parse(&rule.label()).unwrap(), rule);
        }
        assert_eq!(Rule::parse("cfr+").unwrap(), Rule { floor: true, ..Rule::vanilla() });
        for text in ["full", "es", "os:0.6", "os:0.25"] {
            assert_eq!(Estimator::parse(text).unwrap().label(), text);
        }
        assert!(Rule::parse("dcfr:1:2").is_err());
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
                let algo = Algo { rule: rule.clone(), estimator: Estimator::Full, batch: 1 };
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
        let mut exact = Solver::new(&game, Algo { rule: Rule::vanilla(), estimator: Estimator::Full, batch: 1 }, 0);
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
        for (estimator, traversals, tolerance) in [
            (Estimator::External, 400_000u64, 0.01),
            (Estimator::Outcome { epsilon: 0.6 }, 2_000_000, 0.03),
        ] {
            let mut solver = Solver::new(&game, Algo { rule: Rule::vanilla(), estimator, batch: 1 }, 11);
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

    #[test]
    fn sampling_converges_on_kuhn_and_repeats_with_its_seed() {
        let game = tree_of("kuhn");
        let run = |estimator, traversals: u64, seed| {
            let mut solver = Solver::new(&game, Algo { rule: Rule::vanilla(), estimator, batch: 1 }, seed);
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

    /// Discounting and flooring under sampling still converge (batched, as published)
    #[test]
    fn sampled_schemes_converge_on_leduc() {
        let game = tree_of("leduc");
        for rule in [Rule::linear(), Rule::discounted(), Rule::plus()] {
            let algo = Algo { rule: rule.clone(), estimator: Estimator::External, batch: 1000 };
            let mut solver = Solver::new(&game, algo, 3);
            for _ in 0..200_000 {
                solver.step();
            }
            let e = exploitability(&game, &solver);
            assert!(e < 0.15, "{}: {}", rule.label(), e);
        }
    }
}
