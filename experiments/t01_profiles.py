"""Topic 01: equilibrium traits measured at cheap profiles, against their values at the LP's equilibrium

    python experiments/t01_profiles.py [JOBS]        (default 6 processes)

For each of the 136 LP-solvable mixed games (results/sharpness.csv), exports the tree and
computes seven profiles in Python:

- uniform: every infoset uniform;
- cfr10, cfr100, cfr1000: plain CFR's average (alternating, uniform weights; the same
  rule as `lab run --algos cfr --est full`: its NashConv at 100 matches `lab features`'
  cfr_nc_100 within 1e-4 on 125 of the 136 games; on the other 11, exact ties between
  actions' regrets come out as +-1e-17 in a different summation order and the runs part,
  by 0.6 to 1.85 times in NashConv at 100; zeroing regrets under 1e-14 reproduces the
  lab's value on leduc:rounds=1);
- pdcfr100: `pdcfr+`'s last iterate after 100 iterations (the strategy the next iteration
  would play, as `lab run` reports it; the discount timing follows src/lab/solver.rs, which
  analysis/prototype.py's `Rule(alpha=2.3)` does not: there the discount is applied after
  the prediction, so its last iterate differs from the lab's by up to 2x);
- star: the sequence-form LP's solution (a vertex of the equilibrium set);
- star_int: a relative-interior equilibrium (the mean of LP solutions found by maximising
  the summed probability of the sequences not yet played, until none can be), whose support
  is the union of all equilibria's supports.

At each profile, for each infoset of the acting player with w(h) the reach of history h
by chance and the opponent, b(h | I) = w(h) / sum w, and q(h, a) the value of action a at h:

- action gaps (max_a Q - Q_a over the payoff range, Q_a = sum_h b q(h, a)), as
  `lab features` takes them (every action but one best one, at infosets the profile
  reaches with probability above 1e-9);
- belief entropy H(I) = -sum_h b ln b (nats), and H over ln(histories);
- the local clairvoyance gap EVPI(I) = sum_h b max_a q(h, a) - max_a Q_a over the range;
- the played support (probability above 1e-3) and the would-be support (gap below 1e-3).

Writes results/t01-traits.csv (one row per game and profile), results/t01-actions.csv (one
row per action at the infosets star_int reaches: probabilities and gaps at cfr100, star and
star_int) and results/t01-games.csv (per game: the information label from the tree, and the
equilibrium set's support).
"""

import ctypes
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import equilibria  # noqa: E402
import prototype  # noqa: E402

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
RESULTS = ROOT / "results"
ON_PATH = 1e-9
NEAR = (1e-2, 1e-3)
PLAYED = 1e-3
SUPPORT = 1e-6  # an equilibrium plays an action when its behaviour probability is above this
SLACK = 1e-9    # of the payoff range: how far below the value an "equilibrium" may guarantee
CUT = 1e-6      # an LP solution's sequence probabilities at or below this count as nil
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


# ---------------------------------------------------------------- the tree


class Tree:
    """The exported tree as arrays, grouped by depth and by infoset"""

    def __init__(self, raw):
        nodes, children, chance, player = raw
        n = len(nodes)
        self.kind = np.array([x[0] for x in nodes])
        self.first = np.array([x[1] for x in nodes])
        self.edges = np.array([x[2] for x in nodes])
        self.infoset = np.array([x[3] for x in nodes])
        self.value = np.array([x[4] for x in nodes], dtype=float)
        self.children = np.array(children, dtype=np.int64)
        self.chance = np.array(chance)
        self.player = np.array(player)
        self.n = n
        terminal = self.value[self.kind == 0]
        self.range = float(terminal.max() - terminal.min())
        # edge arrays
        self.eparent = np.repeat(np.arange(n), self.edges)
        self.eslot = np.concatenate([np.arange(k) for k in self.edges]) if len(self.children) else np.array([], int)
        depth = np.zeros(n, dtype=np.int64)
        for i in range(n):  # children come after their parents
            for e in range(self.first[i], self.first[i] + self.edges[i]):
                depth[self.children[e]] = depth[i] + 1
        self.depth = depth
        edepth = depth[self.eparent]
        self.levels = [np.nonzero(edepth == d)[0] for d in range(int(edepth.max()) + 1)] if len(edepth) else []
        # infosets: histories and their children per action
        self.histories = {}
        for i in np.nonzero(self.kind >= 2)[0]:
            self.histories.setdefault(int(self.infoset[i]), []).append(i)
        self.child_matrix = {}
        for inf, hs in self.histories.items():
            hs = np.array(hs)
            self.histories[inf] = hs
            k = self.edges[hs[0]]
            self.child_matrix[inf] = self.children[self.first[hs][:, None] + np.arange(k)[None, :]]

    def edge_probs(self, sigma):
        """Each edge's probability under the behaviour strategy `sigma` (infoset -> array)"""
        pe = np.empty(len(self.children))
        for i in range(self.n):
            f, k = self.first[i], self.edges[i]
            if k == 0:
                continue
            if self.kind[i] == 1:
                pe[f:f + k] = self.chance[f:f + k]
            else:
                pe[f:f + k] = sigma.get(int(self.infoset[i]), np.full(k, 1.0 / k))
        return pe

    def passes(self, sigma):
        """P1's value at every node; reach by everyone, and by chance and the player other
        than p (for p = 0, 1)"""
        pe = self.edge_probs(sigma)
        value = np.where(self.kind == 0, self.value, 0.0)
        for lv in reversed(self.levels):
            np.add.at(value, self.eparent[lv], pe[lv] * value[self.children[lv]])
        full = np.zeros(self.n)
        others = [np.zeros(self.n), np.zeros(self.n)]
        full[0] = others[0][0] = others[1][0] = 1.0
        pk = self.kind[self.eparent]
        for lv in self.levels:
            par, ch, p = self.eparent[lv], self.children[lv], pe[lv]
            full[ch] = full[par] * p
            for q in (0, 1):
                own = pk[lv] == 2 + q  # the edge is q's own action: q's reach doesn't count
                others[q][ch] = others[q][par] * np.where(own, 1.0, p)
        return value, full, others


def info_label(tree):
    """Why the histories of an infoset differ, from the tree. For each history: the acting
    player's opponent's (infoset, action) path. Two histories of one infoset with different
    opponent paths but the same opponent action indices differ only in what the opponent saw
    of chance (the acting player's own path is the same, by perfect recall): play can reveal
    private state. Different opponent action indices: a hidden action. One opponent path for
    all: beliefs are chance's alone."""
    n = tree.n
    path = [None] * n
    path[0] = ((), ())  # per player: tuple of (infoset, action)
    for i in range(n):
        if tree.kind[i] == 0:
            continue
        for k, e in enumerate(range(tree.first[i], tree.first[i] + tree.edges[i])):
            c = tree.children[e]
            if tree.kind[i] >= 2:
                p = tree.kind[i] - 2
                nxt = list(path[i])
                nxt[p] = nxt[p] + ((int(tree.infoset[i]), k),)
                path[c] = tuple(nxt)
            else:
                path[c] = path[i]
    counts = {"revealing": 0, "hidden": 0, "both": 0, "chance": 0}
    classes, groups = {}, {}
    for inf, hs in tree.histories.items():
        if len(hs) < 2:
            continue
        p = tree.player[inf]
        opp = [path[h][1 - p] for h in hs]
        if len(set(opp)) == 1:
            classes[inf] = "chance"
            counts["chance"] += 1
            continue
        # group by action indices: within a group the paths differ only in infosets
        by_actions = {}
        for o in opp:
            by_actions.setdefault(tuple(k for _, k in o), set()).add(o)
        revealing = [sorted(g) for g in by_actions.values() if len(g) > 1]
        hidden = len(by_actions) > 1
        cls = "both" if revealing and hidden else "revealing" if revealing else "hidden"
        classes[inf] = cls
        counts[cls] += 1
        if revealing:
            groups[inf] = revealing
    row = {f"infosets_{k}": v for k, v in counts.items()}
    row["multi_history_infosets"] = len(classes)
    return row, classes, groups


def traits(tree, sigma):
    """The game-level traits at a behaviour profile, and per-infoset records"""
    value, full, others = tree.passes(sigma)
    span = tree.range
    gaps = []
    rows = {}
    agg = {"w": 0.0, "H": 0.0, "Hn": 0.0, "evpi": 0.0, "played": 0.0, "wouldbe": 0.0, "wouldbe2": 0.0}
    evpi_max = 0.0
    mixed = on_path = 0
    for inf, hs in tree.histories.items():
        p = int(tree.player[inf])
        sign = 1.0 if p == 0 else -1.0
        r = full[hs].sum()
        probs = sigma.get(inf, np.full(tree.child_matrix[inf].shape[1], 1.0 / tree.child_matrix[inf].shape[1]))
        w = others[p][hs]
        W = w.sum()
        if W <= 0:
            continue
        q = sign * value[tree.child_matrix[inf]]  # histories x actions
        b = w / W
        Q = b @ q
        best = Q.max()
        g = (best - Q) / span
        bz = b[b > 0]
        H = float(-(bz * np.log(bz)).sum())
        evpi = float((b @ q.max(axis=1) - best) / span)
        rows[inf] = (r, g, H, evpi, probs)
        if r <= ON_PATH:
            continue
        on_path += 1
        if (probs < 0.999).all():
            mixed += 1
        evpi_max = max(evpi_max, evpi)
        na = len(probs)
        agg["w"] += r
        agg["H"] += r * H
        agg["Hn"] += r * (H / np.log(len(hs)) if len(hs) > 1 else 0.0)
        agg["evpi"] += r * evpi
        agg["played"] += r * (probs > PLAYED).sum() / na
        agg["wouldbe"] += r * (g < 1e-3).sum() / na
        agg["wouldbe2"] += r * (g < 1e-2).sum() / na
        if na > 1:
            gaps.extend(np.sort(g)[1:])
    gaps = np.array(gaps)
    out = {"on_path": on_path, "mix_share": mixed / max(on_path, 1)}
    for t in NEAR:
        out[f"gap_near_{t:g}"] = float((gaps < t).mean()) if len(gaps) else np.nan
    out["gap_median"] = float(np.median(gaps)) if len(gaps) else np.nan
    out["gap_mean"] = float(gaps.mean()) if len(gaps) else np.nan
    W = max(agg["w"], 1e-300)
    out.update({"belief_H": agg["H"] / W, "belief_Hn": agg["Hn"] / W, "evpi": agg["evpi"] / W, "evpi_max": evpi_max,
                "support_played": agg["played"] / W, "support_wouldbe": agg["wouldbe"] / W,
                "support_wouldbe_1e-2": agg["wouldbe2"] / W})
    return out, rows


# ---------------------------------------------------------------- profiles


def rmplus(v):
    s = np.maximum(v, 0.0)
    t = s.sum()
    return s / t if t > 0 else np.full(len(s), 1.0 / len(s))


def to_sigma(game, plans):
    sigma = {}
    for p in (0, 1):
        for inf, s in zip(game.tp[p].ids, game.tp[p].behaviour(plans[p])):
            sigma[inf] = s
    return sigma


def cfr_averages(game, checkpoints):
    """Plain CFR (alternating, uniform weights): the average's plans at each checkpoint"""
    tp = game.tp
    R = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]
    sig = [[rmplus(r) for r in R[p]] for p in (0, 1)]
    plans = [tp[p].plan(sig[p]) for p in (0, 1)]
    sums = [np.zeros(t.n) for t in tp]
    out = {}
    for t in range(1, max(checkpoints) + 1):
        for p in (0, 1):
            r, _ = tp[p].regrets(sig[p], game.gradient(p, plans[1 - p]))
            sums[p] += plans[p]
            for i, ri in enumerate(r):
                R[p][i] += ri
            sig[p] = [rmplus(x) for x in R[p]]
            plans[p] = tp[p].plan(sig[p])
        if t in checkpoints:
            out[t] = [s / s[0] for s in sums]
    return out


def pdcfr_last(game, iterations, alpha=2.3):
    """`pdcfr+`'s last iterate as `lab run` reports it: the plans the next iteration plays"""
    tp = game.tp
    R = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]
    m = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]

    def d(t):
        return t ** alpha / (t ** alpha + 1)

    for t in range(1, iterations + 1):
        if t > 1:
            for p in (0, 1):
                R[p] = [r * d(t - 1) for r in R[p]]
        sig = [[rmplus(r + mm) for r, mm in zip(R[p], m[p])] for p in (0, 1)]
        plans = [tp[p].plan(sig[p]) for p in (0, 1)]
        for p in (0, 1):
            r, _ = tp[p].regrets(sig[p], game.gradient(p, plans[1 - p]))
            for i, ri in enumerate(r):
                R[p][i] = np.maximum(R[p][i] + ri, 0.0)
                m[p][i] = ri
            sig[p] = [rmplus(x + mm) for x, mm in zip(R[p], m[p])]
            plans[p] = tp[p].plan(sig[p])
    return [tp[p].plan([rmplus(r * d(iterations) + mm) for r, mm in zip(R[p], m[p])]) for p in (0, 1)]


def interior(sf, p, value, x0, span):
    """A relative-interior equilibrium strategy for p: the mean of LP solutions, adding one
    that maximises the summed probability of the sequences the mean doesn't play yet until
    the most they can get is nil. Returns it, the LPs solved, and how many sequences the
    vertex leaves out that some equilibrium plays."""
    A_ub, b_ub, A_eq, b_eq, bounds, nx, f = sf.lp(p)
    row = csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1))
    A_ub2 = vstack([A_ub, row]).tocsr()
    b_ub2 = np.concatenate([b_ub, [-(value - SLACK * span)]])
    clip = lambda x: np.where(x > CUT, x, 0.0)  # noqa: E731  (the slack lets LPs wander by ~1e-8)
    pool = [clip(x0)]
    lps = 0
    for _ in range(nx):
        mean = np.mean(pool, axis=0)
        zero = mean <= 0.0
        zero[0] = False
        if not zero.any():
            break
        c = np.zeros(A_ub2.shape[1])
        c[:nx][zero] = -1.0
        r = linprog(c, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=HIGHS)
        lps += 1
        if r.status != 0:
            break
        x = clip(r.x[:nx])
        if not (x[zero] > 0).any():
            break
        pool.append(x)
    mean = np.mean(pool, axis=0)
    added = int(((mean > 0) & (pool[0] <= 0)).sum())
    return mean, lps, added


def clean(tp, x, cut):
    """A valid realisation plan from x with sequences at or below `cut` dropped"""
    sigma = []
    for parent, seqs in tp.infosets:
        v = np.where(x[seqs] > cut, x[seqs], 0.0)
        sigma.append(v / v.sum() if v.sum() > 0 else np.full(len(seqs), 1.0 / len(seqs)))
    return tp.plan(sigma)


# ---------------------------------------------------------------- per game


def measure(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
        raw = equilibria.load(path)
    tree = Tree(raw)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    game.range = tree.range
    span = tree.range

    plans = {}
    plans["uniform"] = [game.tp[p].plan([np.full(len(s), 1.0 / len(s)) for _, s in game.tp[p].infosets]) for p in (0, 1)]
    for t, x in cfr_averages(game, {10, 100, 1000}).items():
        plans[f"cfr{t}"] = x
    plans["pdcfr100"] = pdcfr_last(game, 100)
    star, star_int, lps, added = [], [], 0, 0
    for p in (0, 1):
        value, x = game.sf.solve(p)
        x = clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        star.append(x)
        xi, k, a = interior(game.sf, p, value, x, span)
        star_int.append(clean(game.tp[p], xi, 0.0))
        lps += k
        added += a
    plans["star"], plans["star_int"] = star, star_int

    rows, per_infoset = [], {}
    for prof, x in plans.items():
        sigma = to_sigma(game, x)
        row, inf_rows = traits(tree, sigma)
        row.update({"game": name, "profile": prof, "nash_conv": game.nash_conv(x) / span})
        rows.append(row)
        per_infoset[prof] = inf_rows

    # per action, at the infosets the interior equilibrium reaches
    actions = []
    si, sv, c1 = per_infoset["star_int"], per_infoset["star"], per_infoset["cfr100"]
    for inf, (r, g, _, _, probs) in si.items():
        if r <= ON_PATH or inf not in c1 or inf not in sv:
            continue
        for a in range(len(probs)):
            actions.append({"game": name, "infoset": inf, "action": a, "actions": len(probs),
                            "p_star_int": probs[a], "gap_star_int": g[a],
                            "p_star": sv[inf][4][a], "gap_star": sv[inf][1][a],
                            "p_cfr100": c1[inf][4][a], "gap_cfr100": c1[inf][1][a]})

    # belief entropy per infoset, uniform against each equilibrium, where both reach it
    game_row = {"game": name, "range": span, "interior_lps": lps, "sequences_added_by_interior": added}
    label, classes, groups = info_label(tree)
    game_row.update(label)
    u = per_infoset["uniform"]
    for prof in ("star", "star_int"):
        s = per_infoset[prof]
        both = [inf for inf in s if inf in u and s[inf][0] > ON_PATH and u[inf][0] > ON_PATH
                and len(tree.histories[inf]) > 1]
        d = np.array([s[inf][2] - u[inf][2] for inf in both])
        game_row[f"H_infosets_{prof}"] = len(both)
        game_row[f"H_lower_{prof}"] = int((d < -1e-9).sum())
        game_row[f"H_higher_{prof}"] = int((d > 1e-9).sum())
        game_row[f"H_change_max_{prof}"] = float(np.abs(d).max()) if len(d) else 0.0
        for cls in ("revealing", "hidden", "both", "chance"):
            dc = np.array([x for inf, x in zip(both, d) if classes[inf] == cls])
            game_row[f"H_{cls}_n_{prof}"] = len(dc)
            game_row[f"H_{cls}_lower_{prof}"] = int((dc < -1e-9).sum())
            game_row[f"H_{cls}_higher_{prof}"] = int((dc > 1e-9).sum())
    # does the equilibrium's play reveal: at an infoset star_int reaches, do the opponent
    # sequences of one revealing group (same actions, different infosets) get different
    # probabilities from the opponent's equilibrium strategy?
    reveals = 0
    si = per_infoset["star_int"]
    for inf, gs in groups.items():
        if inf not in si or si[inf][0] <= ON_PATH:
            continue
        opp = 1 - int(tree.player[inf])
        x = star_int[opp]
        for g in gs:
            r = np.array([x[game.sf.seqs[opp][o[-1]]] if o else 1.0 for o in g])
            if r.max() - r.min() > 1e-6 * max(r.max(), 1e-300):
                reveals += 1
                break
    game_row["infosets_star_reveals"] = reveals
    return rows, actions, game_row


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    print(f"{len(games)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        out = pool.map(measure, games, chunksize=1)
    pd.DataFrame([r for rows, _, _ in out for r in rows]).to_csv(RESULTS / "t01-traits.csv", index=False)
    pd.DataFrame([a for _, acts, _ in out for a in acts]).to_csv(RESULTS / "t01-actions.csv", index=False)
    pd.DataFrame([g for _, _, g in out]).to_csv(RESULTS / "t01-games.csv", index=False)
    print("wrote results/t01-traits.csv, t01-actions.csv, t01-games.csv")


if __name__ == "__main__":
    main()
