//! Best responses with revealed information, on `FullWidth`'s own tree (topic 12)
//!
//! The lab's `refine:PLAYER:WHEN[:WHAT]` transform splits a player's infosets by hidden state
//! in the lab's `GameTree`. Games too big for the lab's trees (pokesim's endgames, 8 to 19
//! million nodes) are walked here instead, in `FullWidth`'s flat tree, built with each
//! edge's label (`FullWidth::with_threads_labelled`). A revelation shows the player some of
//! the hidden state at its decisions from a point on; its best response then maximises per
//! refined infoset: the histories of one of its infosets, grouped by what is shown.
//!
//! The clairvoyance gap of topic 04 is G = `revealed_best_response(σ, r)` minus the plain
//! best response to σ: what the player would gain against the other player's fixed strategy
//! by seeing it. It bounds the value of the revelation Δv from above.
//!
//! **What is shown** (`Shown`), from the root up to a shown decision, as `refine` does:
//! - `team`: the outcome of chance at the root, if the root is a chance node (in pokesim the
//!   deal: which of the possible team pairs is playing, i.e. the opponent's unseen
//!   Pokémon, moves and items). Nothing in a game whose root is not chance.
//! - `chance`: every chance outcome (the deal and every roll since: in pokesim the exact
//!   HP behind the shown percentage, sleep and confusion counters, the damage rolls).
//! - `past`: every action of the other player taken so far.
//! - `current`: the other player's simultaneous moves, the current one included. Two
//!   consecutive moves by different players are simultaneous when the second player can't
//!   see the first's: every child of the first mover's node is a decision of the second
//!   mover in one and the same infoset. If the player moves second, the first mover's
//!   move is in its past and is shown. If it moves first, its node is split: for each
//!   move b of the other player's, it chooses knowing b, i.e. it moves second; its later
//!   decisions remember b. In pokesim (P1 chooses, P2 chooses without seeing it, then
//!   chance resolves the turn) this is each player seeing the other's choice for the turn.
//!   The lab's `refine` has no such split: its `all` shows P1 nothing of P2's current move.
//! - `all` = `chance+past+current`: perfect information, and the player moves second.
//!
//! Chance outcomes are shown by their index at the node and actions by their label (the
//! hash of the action's `Debug` text), so the same move is the same label at every
//! history, whatever the other player's infoset (pokesim's `Choice` is a move slot or a
//! team slot).
//!
//! **Where** (`When`), as `refine`: `After(D)` at the player's decisions after it has made
//! D decisions with more than one action; `End(H)` at its infosets from which it makes at
//! most H more such decisions on any path, this one included. Both are closed downwards,
//! so perfect recall holds in the refined game (checked in the tests).

use std::fmt;

use super::FullWidth;
use crate::best_response::{Kind, Tree};
use crate::game::Player;
use crate::regret::mix64;
use std::collections::HashMap;

const NONE: u32 = u32::MAX;

fn combine(h: u64, tag: u64, x: u64) -> u64 {
    mix64(mix64(h ^ tag.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_add(x))
}

/// What a revelation shows (see the module's notes)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shown {
    pub team: bool,
    pub chance: bool,
    pub past: bool,
    pub current: bool,
}

impl Shown {
    /// `none`, or `+`-separated parts: `team`, `chance`, `past`, `current` (or `move`), `all`
    pub fn parse(spec: &str) -> Result<Shown, String> {
        let mut s = Shown::default();
        for part in spec.split('+') {
            match part {
                "team" => s.team = true,
                "chance" => s.chance = true,
                "past" => s.past = true,
                "current" | "move" => s.current = true,
                "all" => {
                    s.chance = true;
                    s.past = true;
                    s.current = true;
                }
                "none" => {}
                other => return Err(format!("{}: what is shown is none or team, chance, past, current, all joined by +", other)),
            }
        }
        Ok(s)
    }

    pub fn is_none(&self) -> bool {
        *self == Shown::default()
    }
}

impl fmt::Display for Shown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = vec![];
        if self.chance {
            parts.push("chance");
        } else if self.team {
            parts.push("team");
        }
        if self.past {
            parts.push("past");
        }
        if self.current {
            parts.push("current");
        }
        if parts.is_empty() {
            parts.push("none");
        }
        write!(f, "{}", parts.join("+"))
    }
}

/// Where a revelation shows it (see the module's notes)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// At the player's decisions after it has made this many (with more than one action)
    After(u32),
    /// At its infosets with at most this many decisions left on any path, this one included
    End(u32),
}

impl When {
    /// `D` or `eH`
    pub fn parse(spec: &str) -> Result<When, String> {
        let bad = || format!("{}: when is a whole number D or eH (H at least 1)", spec);
        match spec.strip_prefix('e') {
            Some(h) => Ok(When::End(h.parse().ok().filter(|&h| h >= 1).ok_or_else(bad)?)),
            None => Ok(When::After(spec.parse().map_err(|_| bad())?)),
        }
    }
}

impl fmt::Display for When {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            When::After(d) => write!(f, "{}", d),
            When::End(h) => write!(f, "e{}", h),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Revelation {
    pub player: Player,
    pub when: When,
    pub shown: Shown,
}

/// The four kinds `FullWidth::information` measures, by name
pub const KINDS: [(&str, Shown); 4] = [
    ("team", Shown { team: true, chance: false, past: false, current: false }),
    ("chance", Shown { team: false, chance: true, past: false, current: false }),
    ("current", Shown { team: false, chance: false, past: false, current: true }),
    ("all", Shown { team: false, chance: true, past: true, current: true }),
];

/// One infoset's information at a strategy (`FullWidth::information`)
#[derive(Clone, Debug, Default)]
pub struct InfosetInformation {
    pub histories: u32,
    /// Its player's decisions with more than one action before it (`When::After`'s depth)
    pub depth: u32,
    /// Its player's own reach (the same at each history)
    pub own_reach: f64,
    /// Chance's and the other player's reach, summed over its histories
    pub cf_reach: f64,
    /// Entropy (nats) of the belief over its histories (chance's and the other player's
    /// reach, normalised)
    pub entropy_histories: f64,
    /// Per kind of `KINDS`, the entropy of the belief over what the kind shows (for
    /// `current` and `all` at a decision the player makes first, the other player's
    /// coming move counts as part of the world)
    pub entropy: [f64; 4],
    /// Per kind, the local value of information: what showing it here alone would gain
    /// against the strategy, with the strategy played below, per unit of `cf_reach`:
    /// sum over the shown worlds of max over actions, minus max over actions of the sum
    /// (topic 01's EVPI, in game units)
    pub evpi: [f64; 4],
}

impl FullWidth {
    /// Whether the tree has its edges' labels (`with_threads_labelled`)
    pub fn has_labels(&self) -> bool {
        !self.tree.labels.is_empty() || self.tree.edges.is_empty()
    }

    fn set_edges(&mut self, strategy: &[f64]) {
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
    }

    /// Per node, the most decisions with more than one action `player` makes on a path from
    /// it, its own included
    fn ahead(&self, player: Player) -> Vec<u32> {
        let tree = &self.tree;
        let mut ahead = vec![0u32; tree.nodes.len()];
        for i in (0..tree.nodes.len()).rev() {
            let n = tree.nodes[i];
            let below = tree.edges(i).iter().map(|e| ahead[e.child as usize]).max().unwrap_or(0);
            ahead[i] = below + (n.kind == Kind::Decision(player) && n.num_edges > 1) as u32;
        }
        ahead
    }

    /// The least and the greatest payoff to P1 at a terminal
    pub fn payoff_range(&self) -> (f64, f64) {
        let values = self.tree.nodes.iter().filter(|n| n.kind == Kind::Terminal).map(|n| n.value);
        values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)))
    }

    /// The most decisions with more than one action `player` makes on any path: a
    /// revelation `After(D)` with D at least this changes nothing
    pub fn decisions_on_a_path(&self, player: Player) -> u32 {
        self.ahead(player)[0]
    }

    /// The other player's (blind) moves follow: every child of decision `i` is a decision
    /// of the other player, all in one infoset
    fn blind_next(&self, i: usize) -> bool {
        let tree = &self.tree;
        let Kind::Decision(p) = tree.nodes[i].kind else { return false };
        let mut seen: Option<u64> = None;
        for e in tree.edges(i) {
            let c = tree.nodes[e.child as usize];
            match c.kind {
                Kind::Decision(q) if q != p => match seen {
                    None => seen = Some(c.infoset),
                    Some(s) if s == c.infoset => {}
                    Some(_) => return false,
                },
                _ => return false,
            }
        }
        seen.is_some()
    }

    /// Per node: at `r.player`'s decisions the refined key (the infoset's hash, mixed with
    /// what is shown where it is shown), elsewhere anything; and whether the decision is split
    /// by the other player's coming move
    fn refine(&self, r: &Revelation) -> (Vec<u64>, Vec<bool>) {
        let tree = &self.tree;
        let n = tree.nodes.len();
        let (me, s) = (r.player, r.shown);
        assert!(self.has_labels() || !(s.past || s.current), "showing actions needs the edges' labels: build with FullWidth::with_threads_labelled");
        let shown_at: Vec<bool> = match r.when {
            When::After(_) => vec![],
            When::End(h) => {
                let ahead = self.ahead(me);
                let mut most = vec![0u32; self.players.len()];
                for (i, node) in tree.nodes.iter().enumerate() {
                    if node.kind == Kind::Decision(me) {
                        let id = self.infoset_of[i] as usize;
                        most[id] = most[id].max(ahead[i]);
                    }
                }
                most.iter().zip(&self.players).map(|(&m, &p)| p == me && m <= h).collect()
            }
        };
        let mut rev = vec![0u64; n];
        let mut depth = vec![0u32; n];
        let mut lead_child = vec![false; n];
        let mut split = vec![false; n];
        for i in 0..n {
            let node = tree.nodes[i];
            let first = node.first_edge as usize;
            let count = node.num_edges as usize;
            let (r0, d0) = (rev[i], depth[i]);
            match node.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    let show = s.chance || (s.team && i == 0);
                    for k in 0..count {
                        let c = tree.edges[first + k].child as usize;
                        rev[c] = if show { combine(r0, 1, k as u64) } else { r0 };
                        depth[c] = d0;
                    }
                }
                Kind::Decision(p) if p == me => {
                    let shown = match r.when {
                        When::After(d) => d0 >= d,
                        When::End(_) => shown_at[self.infoset_of[i] as usize],
                    };
                    let lead = s.current && self.blind_next(i);
                    for k in 0..count {
                        let c = tree.edges[first + k].child as usize;
                        rev[c] = r0;
                        depth[c] = d0 + (count > 1) as u32;
                        lead_child[c] = lead;
                    }
                    split[i] = shown && lead;
                    rev[i] = if shown { combine(node.infoset, 3, r0) } else { node.infoset };
                }
                Kind::Decision(_) => {
                    let show = s.past || (s.current && (lead_child[i] || self.blind_next(i)));
                    for k in 0..count {
                        let c = tree.edges[first + k].child as usize;
                        rev[c] = if show { combine(r0, 2, tree.labels[first + k]) } else { r0 };
                        depth[c] = d0;
                    }
                }
            }
        }
        (rev, split)
    }

    /// `r.player`'s best response to the other player's part of `strategy` (laid out as
    /// `current_strategy`) when the revelation shows it what `r.shown` says, where `r.when`
    /// says. With nothing shown it is the plain best response.
    pub fn revealed_best_response(&mut self, strategy: &[f64], r: &Revelation) -> f64 {
        self.set_edges(strategy);
        let (keys, split) = self.refine(r);
        revealed_best_response(&self.tree, r.player, &keys, &split)
    }

    /// Per infoset (as `infoset_entries` numbers them), its belief entropy and local value of
    /// information at `strategy`, for each kind of `KINDS`
    pub fn information(&mut self, strategy: &[f64]) -> Vec<InfosetInformation> {
        self.set_edges(strategy);
        let tree = &self.tree;
        let n = tree.nodes.len();
        let profile = tree.profile_values();
        let infosets = self.players.len();
        // each infoset's histories
        let mut start = vec![0u32; infosets + 1];
        for (i, node) in tree.nodes.iter().enumerate() {
            if let Kind::Decision(_) = node.kind {
                start[self.infoset_of[i] as usize + 1] += 1;
            }
        }
        for k in 0..infosets {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut histories = vec![0u32; start[infosets] as usize];
        for (i, node) in tree.nodes.iter().enumerate() {
            if let Kind::Decision(_) = node.kind {
                let id = self.infoset_of[i] as usize;
                histories[fill[id] as usize] = i as u32;
                fill[id] += 1;
            }
        }
        drop(fill);
        let mut out = vec![InfosetInformation::default(); infosets];
        let entropy = |w: &[f64], total: f64| -> f64 {
            w.iter().filter(|&&x| x > 0.0).map(|&x| {
                let p = x / total;
                -p * p.ln()
            }).sum()
        };
        for me in [Player::P1, Player::P2] {
            let sign = if me == Player::P1 { 1.0 } else { -1.0 };
            // chance's and the other player's reach, and the player's own
            let mut cf = vec![0.0f64; n];
            let mut own = vec![0.0f64; n];
            let mut depth = vec![0u32; n];
            cf[0] = 1.0;
            own[0] = 1.0;
            for i in 0..n {
                let node = tree.nodes[i];
                for e in tree.edges(i) {
                    let c = e.child as usize;
                    match node.kind {
                        Kind::Decision(p) if p == me => {
                            cf[c] = cf[i];
                            own[c] = own[i] * e.prob;
                            depth[c] = depth[i] + (node.num_edges > 1) as u32;
                        }
                        _ => {
                            cf[c] = cf[i] * e.prob;
                            own[c] = own[i];
                            depth[c] = depth[i];
                        }
                    }
                }
            }
            for (kind, (_, shown)) in KINDS.iter().enumerate() {
                let (keys, split) = self.refine(&Revelation { player: me, when: When::After(0), shown: *shown });
                // (world, history, the other player's coming move or NONE, weight)
                let mut units: Vec<(u64, u32, u32, f64)> = vec![];
                let mut totals: Vec<f64> = vec![];
                let mut weights: Vec<f64> = vec![];
                for id in 0..infosets {
                    if self.players[id] != me {
                        continue;
                    }
                    let hs = &histories[start[id] as usize..start[id + 1] as usize];
                    let actions = tree.nodes[hs[0] as usize].num_edges as usize;
                    units.clear();
                    for &h in hs {
                        let h = h as usize;
                        if split[h] {
                            let m = tree.nodes[tree.edges[tree.nodes[h].first_edge as usize].child as usize];
                            for b in 0..m.num_edges as usize {
                                let e = tree.edges[m.first_edge as usize + b];
                                let label = combine(keys[h], 4, tree.labels[m.first_edge as usize + b]);
                                units.push((label, h as u32, b as u32, cf[e.child as usize]));
                            }
                        } else {
                            units.push((keys[h], h as u32, NONE, cf[h]));
                        }
                    }
                    let total: f64 = hs.iter().map(|&h| cf[h as usize]).sum();
                    let info = &mut out[id];
                    if kind == 0 {
                        info.histories = hs.len() as u32;
                        info.depth = depth[hs[0] as usize];
                        info.own_reach = own[hs[0] as usize];
                        info.cf_reach = total;
                        let w: Vec<f64> = hs.iter().map(|&h| cf[h as usize]).collect();
                        info.entropy_histories = if total > 0.0 { entropy(&w, total) } else { 0.0 };
                    }
                    if total <= 0.0 {
                        continue;
                    }
                    // what each action is worth to the player at a unit
                    let q = |h: u32, b: u32, a: usize| -> f64 {
                        let c = tree.edges[tree.nodes[h as usize].first_edge as usize + a].child as usize;
                        let v = if b == NONE {
                            profile[c]
                        } else {
                            profile[tree.edges[tree.nodes[c].first_edge as usize + b as usize].child as usize]
                        };
                        sign * v
                    };
                    totals.clear();
                    totals.resize(actions, 0.0);
                    for &(_, h, b, w) in &units {
                        for (a, t) in totals.iter_mut().enumerate() {
                            *t += w * q(h, b, a);
                        }
                    }
                    let base = totals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    units.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
                    let mut informed = 0.0;
                    weights.clear();
                    let mut j = 0;
                    while j < units.len() {
                        let mut k = j;
                        totals.iter_mut().for_each(|t| *t = 0.0);
                        let mut w = 0.0;
                        while k < units.len() && units[k].0 == units[j].0 {
                            let (_, h, b, wk) = units[k];
                            w += wk;
                            for (a, t) in totals.iter_mut().enumerate() {
                                *t += wk * q(h, b, a);
                            }
                            k += 1;
                        }
                        informed += totals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        weights.push(w);
                        j = k;
                    }
                    info.evpi[kind] = ((informed - base) / total).max(0.0);
                    info.entropy[kind] = entropy(&weights, total);
                }
            }
        }
        out
    }
}

/// The refined game's best response, on the tree with the strategy on its edges: per group
/// of (history, the other player's coming move or NONE) with one refined key
fn revealed_best_response(tree: &Tree, me: Player, keys: &[u64], split: &[bool]) -> f64 {
    let n = tree.nodes.len();
    let mut reach = vec![0.0f64; n];
    reach[0] = 1.0;
    let mut entries: Vec<(u64, u32, u32)> = vec![];
    for i in 0..n {
        let node = tree.nodes[i];
        let mine = node.kind == Kind::Decision(me);
        if mine {
            if split[i] {
                let m = tree.nodes[tree.edges[node.first_edge as usize].child as usize];
                for b in 0..m.num_edges {
                    entries.push((group_key(tree, keys, i, b as usize), i as u32, b));
                }
            } else {
                entries.push((keys[i], i as u32, NONE));
            }
        }
        for e in tree.edges(i) {
            reach[e.child as usize] = if mine { reach[i] } else { reach[i] * e.prob };
        }
    }
    entries.sort_unstable();
    let mut index: HashMap<u64, u32> = HashMap::new();
    let mut start: Vec<u32> = vec![];
    for (j, e) in entries.iter().enumerate() {
        if j == 0 || e.0 != entries[j - 1].0 {
            index.insert(e.0, start.len() as u32);
            start.push(j as u32);
        }
    }
    start.push(entries.len() as u32);
    let groups = start.len() - 1;
    let mut solver = Solver { tree, me, keys, split, reach, entries, index, start, best: vec![NONE; groups], values: vec![f64::NAN; n] };
    solver.value(0)
}

/// The key of a split decision's group for the other player's coming move b
fn group_key(tree: &Tree, keys: &[u64], i: usize, b: usize) -> u64 {
    let m = tree.nodes[tree.edges[tree.nodes[i].first_edge as usize].child as usize];
    combine(keys[i], 4, tree.labels[m.first_edge as usize + b])
}

struct Solver<'t> {
    tree: &'t Tree,
    me: Player,
    keys: &'t [u64],
    split: &'t [bool],
    reach: Vec<f64>,
    entries: Vec<(u64, u32, u32)>,
    index: HashMap<u64, u32>,
    start: Vec<u32>,
    best: Vec<u32>,
    values: Vec<f64>,
}

impl Solver<'_> {
    fn child(&self, node: usize, k: usize) -> usize {
        self.tree.edges[self.tree.nodes[node].first_edge as usize + k].child as usize
    }

    fn value(&mut self, i: usize) -> f64 {
        let known = self.values[i];
        if !known.is_nan() {
            return known;
        }
        let tree = self.tree;
        let node = tree.nodes[i];
        let value = match node.kind {
            Kind::Terminal => if self.me == Player::P1 { node.value } else { -node.value },
            Kind::Decision(p) if p == self.me => {
                if self.split[i] {
                    let count = tree.nodes[self.child(i, 0)].num_edges as usize;
                    let mut v = 0.0;
                    for b in 0..count {
                        let g = self.index[&group_key(tree, self.keys, i, b)];
                        let a = self.best_action(g);
                        let m = self.child(i, a);
                        let e = tree.edges[tree.nodes[m].first_edge as usize + b];
                        if e.prob > 0.0 {
                            v += e.prob * self.value(e.child as usize);
                        }
                    }
                    v
                } else {
                    let g = self.index[&self.keys[i]];
                    let a = self.best_action(g);
                    self.value(self.child(i, a))
                }
            }
            _ => {
                let mut v = 0.0;
                for e in tree.edges(i) {
                    if e.prob > 0.0 {
                        v += e.prob * self.value(e.child as usize);
                    }
                }
                v
            }
        };
        self.values[i] = value;
        value
    }

    /// The action that does best over the group's members, weighted by reach
    fn best_action(&mut self, g: u32) -> usize {
        if self.best[g as usize] != NONE {
            return self.best[g as usize] as usize;
        }
        let (from, to) = (self.start[g as usize] as usize, self.start[g as usize + 1] as usize);
        let actions = self.tree.nodes[self.entries[from].1 as usize].num_edges as usize;
        let mut totals = vec![0.0; actions];
        for j in from..to {
            let (_, h, b) = self.entries[j];
            assert_eq!(self.tree.nodes[h as usize].num_edges as usize, actions, "Histories in a refined infoset have different actions");
            for (a, t) in totals.iter_mut().enumerate() {
                let c = self.child(h as usize, a);
                let target = if b == NONE { c } else { self.child(c, b as usize) };
                let w = self.reach[target];
                if w > 0.0 {
                    *t += w * self.value(target);
                }
            }
        }
        let mut best = 0;
        for a in 1..actions {
            if totals[a] > totals[best] {
                best = a;
            }
        }
        self.best[g as usize] = best as u32;
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Game, Infoset};
    use crate::lab::games::build;
    use crate::lab::transform;
    use crate::lab::tree::{mix, Evaluator, GameTree, Kind as LabKind};
    use crate::regret::RegretConfig;
    use std::sync::Arc;

    /// A lab tree as a `Game`, so `FullWidth` can walk any lab game
    #[derive(Clone)]
    struct TreeGame {
        tree: Arc<GameTree>,
        node: usize,
    }

    impl fmt::Display for TreeGame {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "node {}", self.node)
        }
    }

    impl Game for TreeGame {
        type Action = usize;

        fn get_turn(&self) -> (Player, Vec<usize>) {
            match self.tree.nodes[self.node].kind {
                LabKind::Decision(p) => (if p == 0 { Player::P1 } else { Player::P2 }, (0..self.tree.nodes[self.node].num_edges as usize).collect()),
                _ => panic!("not a decision"),
            }
        }

        fn take_turn(&mut self, _: Player, action: &usize) {
            self.node = self.tree.children[self.tree.edges(self.node).start + action] as usize;
        }

        fn get_reward(&self) -> Option<f32> {
            let n = self.tree.nodes[self.node];
            (n.kind == LabKind::Terminal).then_some(n.value as f32)
        }

        fn get_infoset(&self, _: Player) -> Infoset {
            Infoset { hash: self.tree.info_key[self.tree.nodes[self.node].infoset as usize] }
        }

        fn chance_outcomes(&self) -> Option<Vec<(TreeGame, f64)>> {
            (self.tree.nodes[self.node].kind == LabKind::Chance).then(|| {
                self.tree.edges(self.node).map(|e| (TreeGame { tree: self.tree.clone(), node: self.tree.children[e] as usize }, self.tree.chance[e])).collect()
            })
        }
    }

    /// The lab's `lopsided` strategy weights for an infoset's key: 1 + mix(key, k) % 7
    fn weights(key: u64, count: usize) -> Vec<f64> {
        let w: Vec<f64> = (0..count).map(|k| 1.0 + (mix(&[key, k as u64]) % 7) as f64).collect();
        let total: f64 = w.iter().sum();
        w.into_iter().map(|x| x / total).collect()
    }

    fn lab_strategy(tree: &GameTree) -> Vec<f64> {
        let mut sigma = vec![0.0; tree.num_actions()];
        for id in 0..tree.infosets() {
            let range = tree.actions(id);
            sigma[range.clone()].copy_from_slice(&weights(tree.info_key[id], range.len()));
        }
        sigma
    }

    fn solver_strategy(fw: &FullWidth) -> Vec<f64> {
        let mut sigma = vec![0.0; fw.current_strategy().len()];
        for e in fw.infoset_entries() {
            sigma[e.actions.clone()].copy_from_slice(&weights(e.key, e.actions.len()));
        }
        sigma
    }

    /// The solver for a lab game, built from its own copy of the tree
    fn solver_for(game: &str) -> FullWidth {
        let root = TreeGame { tree: Arc::new(build(game, 1).unwrap()), node: 0 };
        FullWidth::with_threads_labelled(&root, RegretConfig::from_name("cfr").unwrap(), 1)
    }

    const GAMES: [&str; 8] = ["kuhn", "leduc", "goofspiel:3:info=winners", "duel:seed=3", "liars-dice:sides=2:dice=1-2:wild=0",
        "liars-dice:sides=2:dice=1-1:wild=0:deal=separate", "kuhn+dup:2:0.5:3", "signal:seed=12"];

    fn player(p: u8) -> Player {
        if p == 1 { Player::P1 } else { Player::P2 }
    }

    /// On the lab's games, team / chance / chance+past give the best responses of the lab's
    /// `refine` with c1 / chance / all, at every WHEN, for both players
    #[test]
    fn matches_the_labs_refine() {
        let mut games_gaining = 0;
        for game in GAMES {
            let original = build(game, 1).unwrap();
            let mut fw = solver_for(game);
            let sigma = solver_strategy(&fw);
            let root_is_chance = original.nodes[0].kind == LabKind::Chance;
            let (lo, hi) = original.payoff_range();
            let tol = 1e-6 * (hi - lo).max(1.0);
            let mut gained = 0;
            for p in [1u8, 2] {
                let plain = Evaluator::new(&original).best_response(p - 1, &lab_strategy(&original));
                let none = Revelation { player: player(p), when: When::After(0), shown: Shown::default() };
                assert!((fw.revealed_best_response(&sigma, &none) - plain).abs() < tol, "{} P{} plain", game, p);
                for when in ["0", "1", "2", "3", "e1", "e2", "99"] {
                    for (what, shown) in [("c1", "team"), ("chance", "chance"), ("all", "chance+past")] {
                        if what == "c1" && !root_is_chance {
                            continue;
                        }
                        let refined = transform::apply(&original, &format!("refine:{}:{}:{}", p, when, what), &|g| build(g, 1)).unwrap();
                        let lab = Evaluator::new(&refined).best_response(p - 1, &lab_strategy(&refined));
                        let r = Revelation { player: player(p), when: When::parse(when).unwrap(), shown: Shown::parse(shown).unwrap() };
                        let ours = fw.revealed_best_response(&sigma, &r);
                        assert!((ours - lab).abs() < tol, "{} P{} {} {}: {} against the lab's {}", game, p, when, what, ours, lab);
                        assert!(ours >= plain - tol);
                        gained += (ours > plain + tol) as u32;
                    }
                }
            }
            games_gaining += (gained > 0) as u32;
        }
        // every game gains from some revelation but the small duel (pure, 4 infosets)
        assert_eq!(games_gaining as usize, GAMES.len() - 1);
    }

    /// In a matrix game, seeing the other player's move is worth sum_b y_b max_a A(a, b)
    /// to P1 (it moves second) and sum_a x_a max_b -A(a, b) to P2
    #[test]
    fn current_move_in_matrix_games() {
        for game in ["rps", "matrix:seed=4", "matrix:seed=9:rows=4:cols=3"] {
            let tree = build(game, 1).unwrap();
            let mut fw = solver_for(game);
            let sigma = solver_strategy(&fw);
            // the payoffs and the two strategies, from the lab tree
            let root = &tree.nodes[0];
            let rows = root.num_edges as usize;
            let x = weights(tree.info_key[root.infoset as usize], rows);
            let first_p2 = tree.nodes[tree.children[tree.edges(0).start] as usize];
            let cols = first_p2.num_edges as usize;
            let y = weights(tree.info_key[first_p2.infoset as usize], cols);
            let a = |r: usize, c: usize| {
                let m = tree.children[tree.edges(0).start + r] as usize;
                tree.nodes[tree.children[tree.edges(m).start + c] as usize].value as f32 as f64
            };
            let p1: f64 = (0..cols).map(|c| y[c] * (0..rows).map(|r| a(r, c)).fold(f64::NEG_INFINITY, f64::max)).sum();
            let p2: f64 = (0..rows).map(|r| x[r] * (0..cols).map(|c| -a(r, c)).fold(f64::NEG_INFINITY, f64::max)).sum();
            for (p, expected) in [(Player::P1, p1), (Player::P2, p2)] {
                for shown in ["current", "all"] {
                    let r = Revelation { player: p, when: When::After(0), shown: Shown::parse(shown).unwrap() };
                    let got = fw.revealed_best_response(&sigma, &r);
                    assert!((got - expected).abs() < 1e-9, "{} {:?} {}: {} against {}", game, p, shown, got, expected);
                }
                // and nothing from chance or the past
                let r = Revelation { player: p, when: When::After(0), shown: Shown::parse("chance+past").unwrap() };
                let plain = Revelation { player: p, when: When::After(0), shown: Shown::default() };
                if p == Player::P1 {
                    assert!((fw.revealed_best_response(&sigma, &r) - fw.revealed_best_response(&sigma, &plain)).abs() < 1e-12);
                }
            }
        }
    }

    /// `all` at the root is the clairvoyant best response: max over actions at each history,
    /// and where the player moves first, max over its actions for each of the other's moves
    #[test]
    fn all_is_perfect_information_moving_second() {
        for game in GAMES {
            let mut fw = solver_for(game);
            let sigma = solver_strategy(&fw);
            fw.set_edges(&sigma);
            for me in [Player::P1, Player::P2] {
                fn direct(fw: &FullWidth, me: Player, i: usize) -> f64 {
                    let tree = &fw.tree;
                    let node = tree.nodes[i];
                    let child = |n: usize, k: usize| tree.edges[tree.nodes[n].first_edge as usize + k].child as usize;
                    match node.kind {
                        Kind::Terminal => if me == Player::P1 { node.value } else { -node.value },
                        Kind::Decision(p) if p == me && fw.blind_next(i) => {
                            let m = child(i, 0);
                            (0..tree.nodes[m].num_edges as usize).map(|b| {
                                let prob = tree.edges[tree.nodes[m].first_edge as usize + b].prob;
                                prob * (0..node.num_edges as usize).map(|a| direct(fw, me, child(child(i, a), b))).fold(f64::NEG_INFINITY, f64::max)
                            }).sum()
                        }
                        Kind::Decision(p) if p == me => (0..node.num_edges as usize).map(|a| direct(fw, me, child(i, a))).fold(f64::NEG_INFINITY, f64::max),
                        _ => tree.edges(i).iter().map(|e| e.prob * direct(fw, me, e.child as usize)).sum(),
                    }
                }
                let expected = direct(&fw, me, 0);
                let r = Revelation { player: me, when: When::After(0), shown: Shown::parse("all").unwrap() };
                let got = fw.revealed_best_response(&sigma, &r);
                assert!((got - expected).abs() < 1e-9, "{} {:?}: {} against {}", game, me, got, expected);
            }
        }
    }

    /// The refined partitions have perfect recall: every member of a refined infoset has the
    /// same last own refined infoset and action above it; and the best responses only fall as
    /// the revelation comes later or shows less
    #[test]
    fn refinements_keep_perfect_recall_and_order() {
        let mut splits = 0;
        for game in GAMES {
            let mut fw = solver_for(game);
            let sigma = solver_strategy(&fw);
            fw.set_edges(&sigma);
            let n = fw.tree.nodes.len();
            let mut parent = vec![(usize::MAX, 0usize); n];
            for i in 0..n {
                for (k, e) in fw.tree.edges(i).iter().enumerate() {
                    parent[e.child as usize] = (i, k);
                }
            }
            for me in [Player::P1, Player::P2] {
                let depth = fw.decisions_on_a_path(me);
                for shown in ["team", "chance", "past", "current", "team+current", "all"] {
                    let mut last = f64::INFINITY;
                    for d in 0..=depth {
                        let r = Revelation { player: me, when: When::After(d), shown: Shown::parse(shown).unwrap() };
                        let (keys, split) = fw.refine(&r);
                        splits += split.iter().filter(|&&x| x).count();
                        let group = |i: usize, b: u32| if b == NONE { keys[i] } else { group_key(&fw.tree, &keys, i, b as usize) };
                        // a member's last own (group, action): up from it to its last own decision
                        let mut seen: HashMap<u64, Option<(u64, usize)>> = HashMap::new();
                        for i in 0..n {
                            if fw.tree.nodes[i].kind != Kind::Decision(me) {
                                continue;
                            }
                            let (mut below, mut at) = (i, parent[i].0);
                            let mut previous = None;
                            while at != usize::MAX {
                                if fw.tree.nodes[at].kind == Kind::Decision(me) {
                                    let a = parent[below].1;
                                    let b = if split[at] {
                                        // the other player's move between: the edge from the child into the path
                                        let m = fw.tree.edges[fw.tree.nodes[at].first_edge as usize + a].child as usize;
                                        let mut x = i;
                                        while parent[x].0 != m {
                                            x = parent[x].0;
                                        }
                                        parent[x].1 as u32
                                    } else {
                                        NONE
                                    };
                                    previous = Some((group(at, b), a));
                                    break;
                                }
                                below = at;
                                at = parent[at].0;
                            }
                            let members: Vec<u32> = if split[i] {
                                (0..fw.tree.nodes[fw.tree.edges[fw.tree.nodes[i].first_edge as usize].child as usize].num_edges).collect()
                            } else {
                                vec![NONE]
                            };
                            for b in members {
                                let prev = seen.entry(group(i, b)).or_insert(previous);
                                assert_eq!(*prev, previous, "{} {:?} {} {}: perfect recall broken at node {}", game, me, shown, d, i);
                            }
                        }
                        let br = fw.revealed_best_response(&sigma, &r);
                        assert!(br <= last + 1e-9, "{} {:?} {} {}", game, me, shown, d);
                        last = br;
                    }
                    let plain = fw.revealed_best_response(&sigma, &Revelation { player: me, when: When::After(0), shown: Shown::default() });
                    assert!((last - plain).abs() < 1e-9, "{} {:?} {}: past the last decision nothing is shown", game, me, shown);
                }
                // showing more is worth more
                let at = |s: &str, fw: &mut FullWidth| fw.revealed_best_response(&sigma, &Revelation { player: me, when: When::After(0), shown: Shown::parse(s).unwrap() });
                let (team, chance, current, both, all) = (at("team", &mut fw), at("chance", &mut fw), at("current", &mut fw), at("team+current", &mut fw), at("all", &mut fw));
                assert!(team <= chance + 1e-9 && chance <= all + 1e-9 && current <= both + 1e-9 && team <= both + 1e-9 && both <= all + 1e-9, "{} {:?}", game, me);
            }
        }
        // the coming move was shown somewhere (goofspiel and the duel are simultaneous)
        assert!(splits > 0);
    }

    /// Local values of information are 0 or more, grow with what is shown, and vanish at
    /// infosets with one history (save for the coming move); entropies likewise
    #[test]
    fn information_is_ordered() {
        for game in GAMES {
            let mut fw = solver_for(game);
            let sigma = solver_strategy(&fw);
            let info = fw.information(&sigma);
            let entries = fw.infoset_entries();
            assert_eq!(info.len(), entries.len());
            for (x, e) in info.iter().zip(&entries) {
                assert!(x.evpi.iter().all(|&v| v >= 0.0) && x.entropy.iter().all(|&h| h >= -1e-12), "{}", game);
                // team <= chance <= all
                assert!(x.evpi[0] <= x.evpi[1] + 1e-9 && x.evpi[1] <= x.evpi[3] + 1e-9 && x.evpi[2] <= x.evpi[3] + 1e-9, "{} {:?}", game, x);
                assert!(x.entropy[0] <= x.entropy[1] + 1e-9 && x.entropy[1] <= x.entropy[3] + 1e-9, "{} {:?}", game, x);
                assert!(x.entropy_histories <= x.entropy[3] + 1e-9);
                if x.histories == 1 {
                    assert!(x.evpi[0] < 1e-12 && x.evpi[1] < 1e-12 && x.entropy_histories.abs() < 1e-12, "{} {:?}", game, e);
                }
            }
        }
        // Kuhn: P1's first decision sees nothing of P2's card; showing the deal (team) is
        // all there is to show (bets are public)
        let mut fw = solver_for("kuhn");
        let sigma = solver_strategy(&fw);
        let info = fw.information(&sigma);
        for (x, e) in info.iter().zip(fw.infoset_entries()) {
            assert!((x.evpi[0] - x.evpi[3]).abs() < 1e-12 && (x.entropy[0] - x.entropy[1]).abs() < 1e-12);
            // P1's first decisions: two equally likely cards for P2
            if e.player == Player::P1 && x.histories == 2 && (x.cf_reach - 1.0 / 3.0).abs() < 1e-12 {
                assert!((x.entropy_histories - 2f64.ln()).abs() < 1e-9, "{:?}", x);
            }
        }
    }
}
