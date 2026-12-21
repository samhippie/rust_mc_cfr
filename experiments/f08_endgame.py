"""Topic 08's follow-up 4: sampling noise of the learner's targets on pokesim's endgames,
computed exactly from the tree

    python experiments/f08_endgame.py export GAME...    the tree and topic 12's saved strategy
    python experiments/f08_endgame.py measure GAME...   the decompositions, per infoset and in total

`export` runs `f08_export` (repos/pokesim-tabular, crates/mccfr/src/bin/f08_export.rs, built
against this worktree into pokesim-tabular's target-f08) to write GAME's tree in the lab's
format and topic 12's best strategy for GAME (D:\\claud-ssd-scratch\\pokesim-strategy\\t12) laid
over its action slots, both to F:\\claude-hdd-scratch\\rust_mc_cfr-lab\\f08 (e10's tree is
about 200 MB).

The learner's scheme (pokesim-learner's PPO-MMD, as the ML session's notes and the "Neural MMD
oscillation remedies" report describe it; its code was not read): self-play episodes sampled
on-policy, both players on the current policy and chance on its own probabilities, with no
exploration beyond the policy; the policy's target at a visited decision is the sampled
advantage, the return G (the player's terminal payoff) minus a baseline b; the loss's
gradient with respect to infoset I's logits, from one episode, is

    X(I, k) = sum_{h in I} 1[h visited] (1[a = k] - pi_k) (G - b)

for the action a sampled at h (a softmax policy's score; at most one history of I is visited
per episode). Its mean is pi_k pi_i(I) r(I, k), with r the counterfactual regret and pi_i(I)
the player's own reach: the same estimator as outcome sampling with epsilon 0 (on-policy),
rescaled by pi_k pi_i(I) per slot. GAE's lambda (0.95 in the learner) is taken as 1 (Monte
Carlo returns), and PPO's ratio as 1 (on-policy).

Var X(I, k) splits exactly, by the law of total variance along the sampled path, into each
node's between-children variance, labelled by the node's kind (chance, opponent, own) and its
place against I (as in topic 08's measure 2):

- above: which history of I is visited, if any; the same for every baseline that depends only
  on the history (it is the whole variance with a perfect all-actions baseline, b = q(h, a));
- at: the action sampled at h:  sum_h pi(h) [sum_a pi_a (1[a=k] - pi_k)^2 (q(h,a) - b_h)^2
  - pi_k^2 (q(h,k) - v(h))^2];
- below: the sampled return given h and a: sum_h pi(h) sum_a pi_a (1[a=k] - pi_k)^2 Var(G | ha),
  split by the kind of node it is decided at.

Baselines: none (b = 0), a perfect infoset critic (b = V(I), the on-policy value of I, which
the learner's value head approximates) and a perfect history critic (b = v(h), which sees
the true state). The totals are summed over every slot of both players (a tabular policy's
gradient variance per episode); per infoset, over its slots.

Also, for comparison with topic 08: outcome sampling's (epsilon 0.6, the lab's `os:0.6`)
decomposition from experiments/t08_noise.py `noise`, unchanged; and the value head's target
G at a visited infoset, Var(G | I) split into above (v(h) - V(I)), at (the own action at h) and
below (by kind).

Profiles: uniform; CFR's 100-iteration average and current iterate (experiments/t08_noise.py
`Tree.cfr`), and `star`, topic 12's saved best strategy (32-bit; NashConv 3.5e-6 on e10).

Writes results/f08-endgame.csv (per game and profile: totals);
F:\\claude-hdd-scratch\\rust_mc_cfr-lab\\f08\\f08-endgame-infosets-full.csv.gz (per game, profile and
infoset with two or more actions, every column; an infoset with one action has a zero score,
so its variance is zero); and results/f08-endgame-infosets.csv.gz, the policy-target columns
of the infosets with nonzero variance.
"""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("t08_experiment", ROOT / "experiments" / "t08_noise.py")
t08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t08)
DATA = Path(os.environ.get("F08_DATA", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f08"))
EXPORT = Path(os.environ.get("F08_EXPORT", r"C:\Users\Sam\repos\pokesim-tabular\target-f08\x86_64-pc-windows-msvc\release\f08_export.exe"))
STRATEGIES = Path(r"D:\claud-ssd-scratch\pokesim-strategy\t12")
KINDS = t08.KINDS
BELOW_NORMAL = 0x00004000


# ---------------------------------------------------------------- the tree, fast


def load_arrays(path):
    data = np.fromfile(path, dtype=np.uint8)
    assert bytes(data[:8]) == b"CFRTREE1"
    name_len, n, E, NI = np.frombuffer(data[8:40].tobytes(), dtype="<u8")
    at = 40 + int(name_len)
    rec = np.dtype([("kind", "u1"), ("edges", "<u4"), ("infoset", "<u4"), ("value", "<f8")])
    nodes = np.frombuffer(data[at:at + 17 * int(n)].tobytes(), dtype=rec)
    at += 17 * int(n)
    children = np.frombuffer(data[at:at + 4 * int(E)].tobytes(), dtype="<u4").astype(np.int64)
    at += 4 * int(E)
    chance = np.frombuffer(data[at:at + 8 * int(E)].tobytes(), dtype="<f8").copy()
    at += 8 * int(E)
    player = data[at:at + int(NI)].astype(np.int64)
    return nodes, children, chance, player


class FastTree(t08.Tree):
    """t08_noise.Tree built from arrays with vectorised set-up, and an O(edges) upward pass"""

    def __init__(self, arrays):
        nodes, children, chance, player = arrays
        self.kind = nodes["kind"].astype(np.int64)
        self.nedges = nodes["edges"].astype(np.int64)
        self.first = np.concatenate([[0], np.cumsum(self.nedges)[:-1]])
        inf = nodes["infoset"].astype(np.int64)
        self.infoset = np.where(inf == 0xFFFFFFFF, -1, inf)
        self.value = nodes["value"].astype(float)
        n = self.n = len(self.kind)
        self.echild = children
        self.cprob = chance
        self.player = player
        E = len(children)
        self.eparent = np.repeat(np.arange(n), self.nedges)
        self.eact = np.arange(E) - self.first[self.eparent]
        pk = self.kind[self.eparent]
        self.eplayer = np.where(pk >= 2, pk - 2, -1)
        self.dec = self.kind >= 2
        NI = self.NI = len(player)
        nact = np.zeros(NI, dtype=np.int64)
        nact[self.infoset[self.dec]] = self.nedges[self.dec]
        self.nact = nact
        self.off = np.concatenate([[0], np.cumsum(nact)[:-1]])
        self.NS = int(nact.sum())
        self.slot = np.full(E, -1, dtype=np.int64)
        de = self.eplayer >= 0
        self.slot[de] = self.off[self.infoset[self.eparent[de]]] + self.eact[de]
        self.slot_inf = np.repeat(np.arange(NI), nact)
        self.slot_player = self.player[self.slot_inf]
        self.parent = np.full(n, -1, dtype=np.int64)
        self.parent[self.echild] = self.eparent
        self.in_edge = np.full(n, -1, dtype=np.int64)
        self.in_edge[self.echild] = np.arange(E)
        assert (self.echild > self.eparent).all(), "children must come after their parents"
        depth = np.zeros(n, dtype=np.int64)
        frontier = np.array([0])
        d = 0
        while len(frontier):
            cnt = self.nedges[frontier]
            starts = np.repeat(self.first[frontier], cnt)
            within = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            frontier = self.echild[starts + within]
            d += 1
            depth[frontier] = d
        self.depth = depth
        ed = depth[self.eparent]
        order = np.argsort(ed, kind="stable")
        bounds = np.searchsorted(ed[order], np.arange(ed.max() + 2))
        self.levels = [order[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]
        # per level, the edges are grouped by parent (stable order): the groups' starts
        self.level_groups = []
        for lv in self.levels:
            p = self.eparent[lv]
            st = np.concatenate([[0], np.nonzero(np.diff(p))[0] + 1])
            self.level_groups.append((st, p[st]))
        rep = np.full(NI, -1, dtype=np.int64)
        dn = np.nonzero(self.dec)[0]
        rep[self.infoset[dn[::-1]]] = dn[::-1]
        self.rep = rep
        self.leaf = np.where(self.kind == 0, self.value, 0.0)
        term = self.value[self.kind == 0]
        self.range = float(term.max() - term.min())

    def up(self, w, src):
        x = src.astype(float).copy()
        for lv, (st, par) in zip(reversed(self.levels), reversed(self.level_groups)):
            x[par] += np.add.reduceat(w[lv] * x[self.echild[lv]], st)
        return x


def load(game):
    tree = FastTree(load_arrays(DATA / f"{game}.tree"))
    star = np.fromfile(DATA / f"{game}.sigma", dtype="<f8")
    assert len(star) == tree.NS
    return tree, star


# ---------------------------------------------------------------- the learner's estimator


def node_kind(tree, i):
    """0 chance, 1 the opponent's decision, 2 player i's own, -1 terminal"""
    return np.where(tree.kind == 1, 0, np.where(tree.kind == 2 + i, 2, np.where(tree.kind >= 2, 1, -1)))


def pg_noise(tree, sigma, chunk=200_000):
    """Per infoset (and so per player): the on-policy score-function estimator's variance
    per episode, summed over the infoset's slots, split into above / at / below by kind,
    for three baselines; its mean (signal) and the value target's decomposition"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    reach = tree.down(pe)
    term = tree.kind == 0
    NI = tree.NI
    cols = {}

    def add(name, values):
        cols[name] = cols.get(name, np.zeros(NI)) + values

    for i in (0, 1):
        sign = 1.0 if i == 0 else -1.0
        vi = sign * v
        mine = tree.eplayer == i
        nk = node_kind(tree, i)
        Bv = np.bincount(tree.eparent, pe * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2
        Bv = np.where(term, 0.0, np.maximum(Bv, 0.0))
        Vk = [tree.up(pe, np.where(nk == k, Bv, 0.0)) for k in range(3)]  # Var(G | n) decided at kind k below n
        eh = np.nonzero(mine)[0]
        par, ch, sl = tree.eparent[eh], tree.echild[eh], tree.slot[eh]
        inf_e = tree.infoset[par]
        pk = sigma[sl]  # pi_k of the edge's own action
        q = vi[ch]
        vh = vi[par]
        rp = reach[par]
        # the infoset critic's value: V(I) = sum_h pi(h) v(h) / sum_h pi(h)
        hs = np.nonzero(tree.kind == 2 + i)[0]
        RI = np.bincount(tree.infoset[hs], reach[hs], minlength=NI)
        VI = np.bincount(tree.infoset[hs], reach[hs] * vi[hs], minlength=NI) / np.where(RI > 0, RI, 1.0)
        mean_slot = np.bincount(sl, rp * pk * (q - vh), minlength=tree.NS)  # E[X(I, k)] = pi_k pi_i(I) r(I, k)
        msq = mean_slot ** 2
        sq_mean_inf = np.bincount(tree.slot_inf, np.where(tree.slot_player == i, msq, 0.0), minlength=NI)
        add("signal", sq_mean_inf)
        # above: sum_h pi(h) M_hk^2 - E[X]^2, M_hk = pi_k (q_hk - v_h)
        M = pk * (q - vh)
        above_tot = np.bincount(inf_e, rp * M ** 2, minlength=NI) - sq_mean_inf
        add("above", above_tot)
        # at, for each baseline: per edge e = (h, k):
        #   pi(h) [pi_k (1 - 2 pi_k) (q_hk - b)^2 + pi_k^2 S_h(b) - pi_k^2 (q_hk - v_h)^2],  S_h(b) = sum_a pi_a (q_ha - b)^2
        for name, b in (("none", np.zeros(len(eh))), ("infoset", VI[inf_e]), ("history", vh)):
            S = np.bincount(par, pk * (q - b) ** 2, minlength=tree.n)[par]
            at = rp * (pk * (1 - 2 * pk) * (q - b) ** 2 + pk ** 2 * S - pk ** 2 * (q - vh) ** 2)
            add(f"at_{name}", np.bincount(inf_e, at, minlength=NI))
        # below, by kind: pi(h) [pi_k (1 - 2 pi_k) V(hk) + pi_k^2 sum_a pi_a V(ha)]
        for k, kname in enumerate(KINDS):
            Ve = Vk[k][ch]
            S = np.bincount(par, pk * Ve, minlength=tree.n)[par]
            below = rp * (pk * (1 - 2 * pk) * Ve + pk ** 2 * S)
            add(f"below_{kname}", np.bincount(inf_e, below, minlength=NI))
        # the value head's target at a visited infoset: Var(G | I) = sum_h p(h | I) [(v_h - V(I))^2 + at_h + below_h]
        hv = vi[hs]
        ih = tree.infoset[hs]
        add("val_reach", RI * (tree.player == i))
        add("val_above", np.bincount(ih, reach[hs] * (hv - VI[ih]) ** 2, minlength=NI))
        S_at = np.bincount(par, pk * q ** 2, minlength=tree.n) - vi ** 2  # own action at h
        add("val_at", np.bincount(ih, reach[hs] * np.maximum(S_at[hs], 0.0), minlength=NI))
        for k, kname in enumerate(KINDS):
            S = np.bincount(par, pk * Vk[k][ch], minlength=tree.n)
            add(f"val_below_{kname}", np.bincount(ih, reach[hs] * S[hs], minlength=NI))
        # the split of "above" by kind: the martingale over the nodes above I's histories,
        # G(n) = sum_{(I,k)} (sum_{h in I under n} pi(n -> h) M_hk)^2, one chunk of infosets at a time
        Mrow = np.zeros((len(hs), int(tree.nedges[hs].max())))
        hpos = np.full(tree.n, -1, dtype=np.int64)
        hpos[hs] = np.arange(len(hs))
        Mrow[hpos[par], tree.eact[eh]] = M
        fin = np.ones(tree.n)
        fin[tree.echild] = pe
        inc_kind = np.zeros((3, NI))
        infs = np.unique(ih)
        for c0 in range(0, len(infs), chunk):
            sel = np.isin(ih, infs[c0:c0 + chunk])
            hsel = hs[sel]
            cur, hid, w = hsel.copy(), np.arange(len(hsel)), np.ones(len(hsel))
            rn, rh, rw = [], [], []
            while len(cur):
                rn.append(cur)
                rh.append(hid)
                rw.append(w)
                w = w * fin[cur]
                cur = tree.parent[cur]
                ok = cur >= 0
                cur, hid, w = cur[ok], hid[ok], w[ok]
            rn, rh, rw = np.concatenate(rn), np.concatenate(rh), np.concatenate(rw)
            hinf = tree.infoset[hsel]
            key = rn * NI + hinf[rh]
            uniq, ginv = np.unique(key, return_inverse=True)
            Mh = Mrow[np.nonzero(sel)[0]]
            # sum over h of rw * M_h per (node, infoset) group, then squares summed over actions
            G_ui = np.zeros((len(uniq), Mh.shape[1]))
            for a in range(Mh.shape[1]):
                G_ui[:, a] = np.bincount(ginv, rw * Mh[rh, a], minlength=len(uniq))
            g = (G_ui ** 2).sum(axis=1)
            un, ui = uniq // NI, uniq % NI
            # per (node n, infoset I) pair: inc = sum_c pe_c G(c, I) - G(n, I), except at n in I (the at term)
            # the children's sum: each pair (c, I) with c != root contributes pe_c G(c, I) to (parent(c), I)
            notroot = un != 0
            pkey = tree.parent[un[notroot]] * NI + ui[notroot]
            contrib = fin[un[notroot]] * g[notroot]
            pos = np.searchsorted(uniq, pkey)
            assert (uniq[pos] == pkey).all()
            inc = np.bincount(pos, contrib, minlength=len(uniq)) - g
            inc[(tree.kind[un] == 2 + i) & (tree.infoset[un] == ui)] = 0.0  # n is a history of I: the at term
            w_n = reach[un] * inc
            knd = nk[un]
            for k in range(3):
                m = knd == k
                inc_kind[k] += np.bincount(ui[m], w_n[m], minlength=NI)
        for k, kname in enumerate(KINDS):
            add(f"above_{kname}", inc_kind[k])
    d = pd.DataFrame(cols)
    d.insert(0, "player", tree.player)
    d.insert(1, "actions", tree.nact)
    d.insert(0, "infoset", np.arange(NI))
    return d


def os_parts(tree, sigma, eps=t08.EPS):
    """Outcome sampling (epsilon 0.6, no baseline): topic 08's totals and its at and below
    terms by kind (t08_noise.noise's formulas, without the memory-hungry split of the above
    term by kind; above = total - at - below, which equals the oracle variance)"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    term = tree.kind == 0
    out = {k: 0.0 for k in ["signal", "var_os", "var_oracle", "var_es", "at"] + [f"below_{k}" for k in KINDS]}
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    for i in (0, 1):
        sign = 1.0 if i == 0 else -1.0
        vi = sign * v
        mine = tree.eplayer == i
        s_e = np.where(mine, s_slot[np.maximum(tree.slot, 0)], 1.0)
        pm = tree.slot_player == i
        po = tree.down(np.where(mine, 1.0, pe))
        Q = tree.down(np.where(mine, s_e, 1.0))
        eh = np.nonzero(mine)[0]
        par, ch, sl = tree.eparent[eh], tree.echild[eh], tree.slot[eh]
        sk = sigma[sl]
        na = tree.nact[tree.infoset[par]]
        cc = (1 - sk) ** 2 + (na - 1) * sk ** 2
        r_e = vi[ch] - vi[par]
        r = np.bincount(sl, po[par] * r_e, minlength=tree.NS)
        r2 = (r[pm] ** 2).sum()
        out["signal"] += r2
        m2o = np.bincount(sl, po[par] * r_e ** 2 / Q[par], minlength=tree.NS)
        out["var_oracle"] += m2o[pm].sum() - r2
        wgt = np.where(mine, pe ** 2 / s_e, pe)
        W = tree.up(wgt, tree.leaf ** 2)
        Te = po[par] * W[ch] / (Q[par] * s_e[eh])
        S2 = np.bincount(par, sk ** 2 * Te, minlength=tree.n)[par]
        m2 = np.bincount(sl, (1 - sk) ** 2 * Te + S2 - sk ** 2 * Te, minlength=tree.NS)
        out["var_os"] += m2[pm].sum() - r2
        Ves = tree.up(np.where(mine, pe ** 2, pe),
                      np.where(term | (tree.kind == 2 + i), 0.0,
                               np.bincount(tree.eparent, pe * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2))
        m2es = np.bincount(sl, po[par] * r_e ** 2, minlength=tree.NS)
        out["var_es"] += (po[par] * cc * Ves[ch]).sum() + m2es[pm].sum() - r2
        nk = node_kind(tree, i)
        B = np.bincount(tree.eparent, wgt * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2
        B = np.where(term, 0.0, B)
        for k, name in enumerate(KINDS):
            Vk = tree.up(wgt, np.where(nk == k, B, 0.0))
            out[f"below_{name}"] += (cc * po[par] / (Q[par] * s_e[eh]) * Vk[ch]).sum()
        out["at"] += (po[par] / Q[par] * (cc * vi[ch] ** 2 / s_e[eh] - r_e ** 2)).sum()
    out["above"] = out["var_os"] - out["at"] - sum(out[f"below_{k}"] for k in KINDS)
    return out


def measure(game, profiles=("uniform", "cfr100", "cfr100_cur", "star")):
    t0 = time.time()
    tree, star = load(game)
    print(f"{game}: {tree.n} nodes, {tree.NI} infosets, {tree.NS} slots, depth {tree.depth.max()}; loaded in {time.time() - t0:.0f}s", flush=True)
    sig = {"uniform": tree.uniform(), "star": star}
    if "cfr100" in profiles or "cfr100_cur" in profiles:
        t1 = time.time()
        sig["cfr100"], sig["cfr100_cur"] = tree.cfr(100)
        print(f"  cfr 100 iterations: {time.time() - t1:.0f}s", flush=True)
    rows, frames = [], []
    for prof in profiles:
        t1 = time.time()
        s = sig[prof]
        nc = tree.nash_conv(s)
        d = pg_noise(tree, s)
        o = os_parts(tree, s)
        lk = t08.luck(tree, s)
        row = {"game": game, "profile": prof, "nodes": tree.n, "infosets": tree.NI, "range": tree.range, "nash_conv": nc,
               "value": lk["value"], "luck_chance": lk["luck_chance"], "mix_p1": lk["mix_p1"], "mix_p2": lk["mix_p2"]}
        for c in d.columns[3:]:
            row["pg_" + c] = d[c].sum()
        row.update({"os_" + k: val for k, val in o.items()})
        row["seconds"] = time.time() - t1
        rows.append(row)
        d.insert(0, "profile", prof)
        d.insert(0, "game", game)
        frames.append(d[d.actions >= 2])  # one-action infosets have a zero score, so nothing to keep
        print(f"  {prof}: NashConv {nc:.3e}, {time.time() - t1:.0f}s", flush=True)
    return rows, pd.concat(frames)


SHORT_COLUMNS = ["game", "profile", "infoset", "signal", "above", "at_none", "at_infoset", "below_chance", "below_opp", "below_own"]


def write_short(full):
    """The committed per-infoset file: the policy-target columns, infosets whose no-baseline
    variance is above zero, four significant digits (the full file, eight digits, with the
    value-target and above-by-kind columns, stays in DATA: it is about 65 MB gzipped)"""
    tot = full.above + full.at_none + full.below_chance + full.below_opp + full.below_own
    full[tot > 0][SHORT_COLUMNS].to_csv(RESULTS / "f08-endgame-infosets.csv.gz", index=False, float_format="%.4g",
                                        compression={"method": "gzip", "mtime": 0})


def main_measure(games):
    out = RESULTS / "f08-endgame.csv"
    inf_out = DATA / "f08-endgame-infosets-full.csv.gz"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    frames = [pd.read_csv(inf_out)] if inf_out.exists() else []
    for game in games:
        rows = [r for r in rows if r["game"] != game]
        frames = [f[f.game != game] for f in frames]
        r, f = measure(game)
        rows += r
        frames.append(f)
        pd.DataFrame(rows).to_csv(out, index=False)
        full = pd.concat(frames)
        full.to_csv(inf_out, index=False, float_format="%.8g", compression={"method": "gzip", "mtime": 0})
        write_short(full)
        print(f"wrote {out.name}, {inf_out} and f08-endgame-infosets.csv.gz", flush=True)


def main_export(games):
    DATA.mkdir(parents=True, exist_ok=True)
    for game in games:
        cmd = [str(EXPORT), game, str(DATA / f"{game}.tree"), "--threads", "4", "--strategy", str(STRATEGIES / f"{game}.strategy"),
               str(DATA / f"{game}.sigma")]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=BELOW_NORMAL)
        print(r.stdout.strip(), flush=True)


def simulate_pg(tree, sigma, episodes, seed):
    """Monte Carlo of the learner's estimator X(I, k) for the three baselines: per slot,
    the variance over episodes, summed over all slots"""
    rng = np.random.default_rng(seed)
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    reach = tree.down(pe)
    VI = np.zeros(tree.NI)
    hs = np.nonzero(tree.dec)[0]
    RI = np.bincount(tree.infoset[hs], reach[hs], minlength=tree.NI)
    VI = np.bincount(tree.infoset[hs], reach[hs] * v[hs], minlength=tree.NI) / np.where(RI > 0, RI, 1.0)
    tot = {b: np.zeros(tree.NS) for b in ("none", "infoset", "history")}
    sq = {b: np.zeros(tree.NS) for b in ("none", "infoset", "history")}
    for _ in range(episodes):
        n, path = 0, []
        while tree.kind[n] != 0:
            f, k = tree.first[n], tree.nedges[n]
            a = rng.choice(k, p=pe[f:f + k] / pe[f:f + k].sum())
            if tree.kind[n] >= 2:
                path.append((n, a))
            n = tree.echild[f + a]
        u = tree.value[n]
        x = {b: np.zeros(tree.NS) for b in tot}
        for h, a in path:
            i = tree.kind[h] - 2
            sign = 1.0 if i == 0 else -1.0
            inf = tree.infoset[h]
            sl = tree.off[inf] + np.arange(tree.nact[inf])
            score = -sigma[sl].copy()
            score[a] += 1.0
            for b, base in (("none", 0.0), ("infoset", VI[inf]), ("history", v[h])):
                x[b][sl] += score * sign * (u - base)
        for b in tot:
            tot[b] += x[b]
            sq[b] += x[b] ** 2
    return {b: float((sq[b] / episodes - (tot[b] / episodes) ** 2).sum()) for b in tot}


def check():
    """FastTree against t08_noise.Tree, and the closed forms against a Monte Carlo of the
    learner's estimator, on small lab games (printed, not saved)"""
    import tempfile
    for name in ["kuhn", "leduc:ranks=3", "liars-dice:sides=3:dice=1-1:wild=1", "duel:seed=11", "goofspiel:3:order=random:info=bids:payoff=points"]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.bin"
            subprocess.run([t08.LAB, "export", name, str(path)], check=True, capture_output=True)
            slow = t08.Tree(t08.equilibria.load(path))
            fast = FastTree(load_arrays(path))
        same = all(np.array_equal(getattr(slow, a), getattr(fast, a)) for a in
                   ("kind", "first", "nedges", "infoset", "echild", "slot", "depth", "rep", "parent"))
        avg_s, cur_s = slow.cfr(100)
        avg_f, cur_f = fast.cfr(100)
        print(f"{name}: arrays equal {same}; cfr100 NashConv slow {slow.nash_conv(avg_s):.6e} fast {fast.nash_conv(avg_f):.6e}")
        for prof, sig in [("uniform", fast.uniform()), ("cfr100", avg_f), ("cfr100_cur", cur_f)]:
            d = pg_noise(fast, sig, chunk=7)
            above_k = sum(d[f"above_{k}"].sum() for k in KINDS)
            below = sum(d[f"below_{k}"].sum() for k in KINDS)
            exact = {b: d.above.sum() + d[f"at_{b}"].sum() + below for b in ("none", "infoset", "history")}
            line = f"   {prof}: above {d.above.sum():.4e} (by kind {above_k:.4e})"
            if fast.n < 3000:
                mc = simulate_pg(fast, sig, 40_000, seed=1)
                line += "; " + ", ".join(f"{b} exact {exact[b]:.4e} MC {mc[b]:.4e}" for b in exact)
            else:
                line += "; " + ", ".join(f"{b} exact {exact[b]:.4e}" for b in exact)
            o = os_parts(fast, sig)
            o2 = t08.noise(fast, sig)
            line += f"; os var {o['var_os']:.4e} (t08 {o2['var_os']:.4e}), above {o['above']:.4e} (oracle {o['var_oracle']:.4e})"
            print(line, flush=True)


if __name__ == "__main__":
    t08.lower_priority()
    what, games = sys.argv[1], sys.argv[2:]
    if what == "export":
        main_export(games)
    elif what == "measure":
        main_measure(games)
    elif what == "check":
        check()
    else:
        sys.exit(__doc__)
