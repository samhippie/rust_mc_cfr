"""Topic 25: the revelation curve v(p), the value of a game in which player i sees the hidden state with probability p. A private coin decides,
tossed before the game; the opponent knows p and never the result. And P4: the loss of determinized play against the opponent's G, on new games

    python experiments/t25_curve.py curves|slack|list|new|old|why        (T25_JOBS processes, default 10, at Idle)

curves  every root case of the 136 LP games, the latest reveal in the last third and the last decision (e1) -> results/t25-curves.csv.gz
slack   where the curve's slope at 0 differs from topic 04's G_min: G_min again with less slack -> results/t25-slack.csv.gz
list    draws P4's new games -> results/t25-games.csv
new     topic 04's G and determinized loss on them -> results/t25-loss.csv.gz
why     the pairs that break the ceiling: at which choices the loss arises -> results/t25-why.csv.gz
old     the same on topic 04's 136 games -> results/t25-old.csv.gz

The curve, from the opponent's side: v(p) = min over its plans y of (1 - p) BR(y) + p BR*(y), one LP whose feasible set does not depend on p. A
plan is a line (BR(y), BR*(y)); the bends are found by solving where the known lines meet until nothing lies lower. BR and BR* are recomputed from y.
The check, from the player's side: the game with the coin as one tree, solved for i's maxmin at 21 values of p.
"""
import ctypes
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

ROOT = Path(__file__).resolve().parent.parent
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t25")
RESULTS = ROOT / "results"
_s = importlib.util.spec_from_file_location("f04_experiment", ROOT / "experiments" / "f04_reveal.py")
f04 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f04)
t04, t01, equilibria = f04.t04, f04.t01, f04.equilibria
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/bin/lab-814bb49+t20.exe"
t04.LAB = t01.LAB = equilibria.LAB = LAB
JOBS = int(os.environ.get("T25_JOBS", "10"))
HIGHS = t04.HIGHS
SEEN = 1e-9                                                                           # of the range: a smaller bend is not seen
GRID = np.linspace(0, 1, 21)


def low():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


# ---- the curve
class Curve:
    def __init__(self, g, r):
        """g: topic 04's Original; r: f04's Refined for player p"""
        self.g, self.r, self.p, self.o = g, r, r.p, r.o
        sf = g.game.sf
        E, e, _ = sf.constraints(self.o)
        F, _, _ = sf.constraints(self.p)
        Fr, _, _ = r.sf.constraints(self.p)
        self.A, self.Ar = g.A[self.p] / g.span, (r.A @ r.P).tocsr() / g.span
        ny, n, nr = E.shape[1], F.shape[0], Fr.shape[0]
        z = lambda a, b: csr_matrix((a, b))
        self.ub = vstack([hstack([self.A, -F.T, z(F.shape[1], nr)]), hstack([self.Ar, z(Fr.shape[1], n), -Fr.T])]).tocsr()
        self.eq, self.e = hstack([E, z(E.shape[0], n + nr)]).tocsr(), e
        self.ny, self.n, self.nr = ny, n, nr
        self.bounds = [(0, None)] * ny + [(None, None)] * (n + nr)
        self.lps, self.gap, self.lines = 0, 0.0, []

    def solve(self, p):
        c = np.zeros(self.ny + self.n + self.nr)
        c[self.ny], c[self.ny + self.n] = 1 - p, p
        for opt in (HIGHS, {**HIGHS, "presolve": False}, {}):
            x = linprog(c, A_ub=self.ub, b_ub=np.zeros(self.ub.shape[0]), A_eq=self.eq, b_eq=self.e, bounds=self.bounds, method="highs", options=opt)
            if x.status == 0:
                break
        assert x.status == 0, x.message
        self.lps += 1
        y = t01.clean(self.g.game.tp[self.o], np.maximum(x.x[:self.ny], 0.0), 1e-12)
        a, b = self.g.game.tp[self.p].best(self.A @ y), self.r.tp.best(self.Ar @ y)
        self.gap = max(self.gap, a + p * (b - a) - x.fun)
        self.lines.append((a, b - a))
        return a, b - a

    def run(self):
        L, R = self.solve(0.0), self.solve(1.0)
        todo = [(L, R)]
        while todo:
            (a, d), (a2, d2) = todo.pop()
            if d - d2 < 1e-11 or a2 - a < 1e-12:
                continue
            p = (a2 - a) / (d - d2)
            if not 0 < p < 1:
                continue
            M = self.solve(p)
            if M[0] + p * M[1] < a + p * d - SEEN / 4:
                todo += [((a, d), M), (M, (a2, d2))]
        self.pieces = envelope(self.lines)
        return self


def envelope(lines):
    """The lower envelope on [0, 1] as [(start, a, d)], without lines whose absence would raise it by at most SEEN"""
    lines = sorted(set(lines), key=lambda x: (-x[1], x[0]))
    out = []
    for a, d in lines:                                                                # slopes fall, so each new line can only be lowest at the right end
        while out:
            s, a0, d0 = out[-1]
            p = (a - a0) / (d0 - d) if d0 > d else (0.0 if a < a0 else 2.0)
            if p <= s:
                out.pop()
                continue
            break
        if not out:
            out.append((0.0, a, d))
        elif p < 1:
            out.append((p, a, d))
    while len(out) > 1:
        rise = []
        for i, (s, a, d) in enumerate(out):
            if i == 0:
                rise.append(out[1][1] - a)                                            # the next line takes over at p = 0
            elif i == len(out) - 1:
                rise.append(out[i - 1][1] + out[i - 1][2] - a - d)
            else:
                (_, a0, d0), (_, a2, d2) = out[i - 1], out[i + 1]
                q = (a2 - a0) / (d0 - d2)
                rise.append(a0 + q * d0 - a - q * d)
        i = int(np.argmin(rise))
        if rise[i] > SEEN:
            break
        k = [x for j, x in enumerate(out) if j != i]
        out = [(0.0 if j == 0 else (a - k[j - 1][1]) / (k[j - 1][2] - d), a, d) for j, (_, a, d) in enumerate(k)]
    return out


def at(pieces, p):
    return min(a + p * d for _, a, d in pieces)


# ---- the game with the coin, from the player's side
def coin_tree(raw, ref, p, chance):
    """One tree: a chance node (1 - chance, chance) above the game and its refinement; the opponent's infosets are shared"""
    (nodes, ch, pr, pl), (nodes2, ch2, pr2, pl2) = raw, ref
    same = {}
    for a, b in zip(nodes, nodes2):
        if a[0] == 3 - p:                                                             # the opponent's node: kind 2 + (1 - p)
            same[b[3]] = a[3]
    n, m, N = len(nodes), len(ch), len(pl)
    out = [(1, 0, 2, 0xFFFFFFFF, 0.0)]
    out += [(k, f + 2, e, i, v) for k, f, e, i, v in nodes]
    out += [(k, f + 2 + m, e, (same[i] if k == 3 - p else i + N if k >= 2 else i), v) for k, f, e, i, v in nodes2]
    return out, [1, 1 + n] + [c + 1 for c in ch] + [c + 1 + n for c in ch2], [1 - chance, chance] + list(pr) + list(pr2), list(pl) + list(pl2)


def player_side(raw, ref, p, span):
    """v(p) on GRID as player p's maxmin in the game with the coin. The payoff matrix is linear in the coin's chance"""
    lo, hi = (equilibria.SequenceForm(*coin_tree(raw, ref, p, c)) for c in (0.25, 0.75))
    assert lo.seqs == hi.seqs
    E, e, _ = lo.constraints(p)
    F, f, _ = lo.constraints(1 - p)
    A0, A1 = lo.matrix(p) / span, hi.matrix(p) / span
    nx, nq = E.shape[1], F.shape[0]
    eq = hstack([E, csr_matrix((E.shape[0], nq))]).tocsr()
    out = []
    for c in GRID:
        A = A0 + (c - 0.25) * 2 * (A1 - A0)
        x = linprog(np.concatenate([np.zeros(nx), -f]), A_ub=hstack([-A.T, F.T]).tocsr(), b_ub=np.zeros(A.shape[1]), A_eq=eq, b_eq=e,
                    bounds=[(0, None)] * nx + [(None, None)] * nq, method="highs", options=HIGHS)
        assert x.status == 0, x.message
        out.append(-x.fun)
    return np.array(out)


def whens(D):
    """The root, the latest reveal in the last third, the last decision"""
    late = [d for d in range(1, D) if d / D >= 2 / 3 - 1e-9]
    return [("root", "0")] + ([("late", str(late[-1]))] if late else []) + ([("e1", "e1")] if D >= 2 else [])


def curves(name, only=None):
    """only: a case's number, for running a large game's cases side by side (stage `split`)"""
    g = t04.Original(name, rough=False)
    rows, k = [], -1
    for p in (0, 1):
        for which, when in whens(g.depths[p]):
            k += 1
            if only is not None and k != only:
                continue
            t = time.time()
            r = f04.Refined(g, p, when)
            c = Curve(g, r).run()
            P = c.pieces
            G, v0, v1 = P[0][2], at(P, 0.0), at(P, 1.0)
            near = min(d for a, d in c.lines if a <= v0 + SEEN)
            row = {"game": name, "player": p + 1, "which": which, "when": when, "D": g.depths[p], "v0": v0, "dv": v1 - v0, "G": G, "G_any": near, "pieces": len(P),
                   "bends": json.dumps([x[0] for x in P[1:]]), "slopes": json.dumps([x[2] for x in P]), "lps": c.lps, "gap": c.gap}
            v = player_side(g.raw, t04.export(f"{name}+refine:{p + 1}:{when}:all"), p, g.span)
            row |= {"grid_off": float(np.abs(v - [at(P, q) for q in GRID]).max()), "grid_convex": float(np.diff(v, 2).max()), "grid_fall": float(-np.diff(v).min()),
                    "v04": g.values[p] / g.span, "seconds": time.time() - t}
            rows.append(row)
    return rows


def far():
    """The cases in which the curve's slope at 0 and topic 04's G_min are over 1e-7 apart"""
    c, o = pd.read_csv(RESULTS / "t25-curves.csv.gz", dtype={"when": str}), pd.read_csv(RESULTS / "t04-reveal.csv.gz", dtype={"when": str})
    c = c.merge(o[o.what == "all"][["game", "player", "when", "G_min"]], on=["game", "player", "when"])
    return c[(c.G - c.G_min).abs() > 1e-7]


def slack(name):
    """Topic 04's G_min with less slack in the opponent's equilibrium set"""
    g, rows = t04.Original(name, rough=False), []
    for r in far().query("game == @name").itertuples():
        x = f04.Refined(g, r.player - 1, r.when)
        row = {"game": name, "player": r.player, "which": r.which, "when": r.when, "slope": r.G}
        for e in (1e-9, 1e-10, 1e-11):
            t04.SLACK = e
            row[f"G_{e:.0e}"] = (g.g_min(r.player - 1, x.sf, x.P) - g.values[r.player - 1]) / g.span
        t04.SLACK = 1e-9
        rows.append(row)
    return rows


# ---- P4
QUOTA = {"kuhn": 80, "leduc": 80, "signal": 70, "duel": 50, "matrix": 30, "goofspiel": 25, "liars-dice": 15, "ocp": 10}


def draw(family, rng):
    """A candidate of a family: a base with none, one or two of E4's transforms"""
    def transform():
        kind, seed = rng.choice(["reveal", "mistake", "noise", "skew", "dup", "drop", "depth"]), rng.randint(1000, 9999)
        return {"reveal": f"reveal:{rng.choice([0.1, 0.3, 0.5, 0.7])}", "mistake": f"mistake:{rng.choice([15, 30, 100])}:{rng.choice([0.25, 0.5, 1])}:{seed}",
                "noise": f"noise:{rng.choice([0.03, 0.1, 0.3])}:{seed}", "skew": f"skew:{rng.choice([0.5, 1, 2])}:{seed}", "dup": f"dup:{rng.choice([1, 2])}:{rng.choice([0.25, 0.5])}:{seed}",
                "drop": f"drop:{rng.choice([0.25, 0.5])}:{seed}", "depth": f"depth:{rng.choice([3, 4, 5, 6])}"}[kind]
    ts = rng.choice([1, 1, 2])
    if family in ("signal", "duel", "matrix"):                                        # these are generated already: most without a transform
        base, ts = f"{family}:seed={rng.randint(1000, 9999)}", rng.choice([0, 0, 0, 1])
    elif family == "kuhn":
        base = f"kuhn:{rng.choice([3, 4, 5, 6, 7, 8, 9, 10])}" + rng.choice(["", ":bets=2", ":ante=2", ":cap=2", f":table={rng.randint(1000, 9999)}"])
    elif family == "leduc":
        base = "leduc" + rng.choice(["", ":cap=1", ":rounds=1", ":bets=2-2", ":suits=3:cap=1", f":table={rng.randint(1000, 9999)}", ":ranks=4:cap=1", ":bets=1-3"])
    elif family == "goofspiel":
        base = rng.choice(["goofspiel:3", "goofspiel:4"]) + rng.choice([":info=winners", ":order=random", ":payoff=points", ":info=winners:payoff=points", ""])
    elif family == "liars-dice":
        base = rng.choice(["liars-dice:sides=2:dice=1-1", "liars-dice:sides=3:dice=1-1", "liars-dice:sides=2:dice=1-2", "liars-dice:sides=4:dice=1-1"]) + rng.choice([":wild=0", ":wild=1"])
    else:
        base = "ocp"
    return base + "".join("+" + transform() for _ in range(ts))


def tree_id(name):
    """Hash of the tree without its name, node count, most sequences of a player"""
    raw = t04.export(name)
    nodes, ch, pr, pl = raw
    h = hashlib.sha256(np.array([x[:4] for x in nodes], np.int64).tobytes() + np.array([x[4] for x in nodes]).tobytes() + np.array(ch, np.int64).tobytes() + np.array(pr).tobytes()).hexdigest()
    seen, seqs = set(), [1, 1]
    for k, _, e, i, _ in nodes:
        if k >= 2 and i not in seen:
            seen.add(i)
            seqs[k - 2] += e
    return h, len(nodes), max(seqs)


def fits(name):
    try:
        return tree_id(name)
    except Exception as e:  # noqa: BLE001
        return repr(e)[:200], 0, 0


def make_list(times=1.0):
    old = [tree_id(n)[0] for n in pd.read_csv(RESULTS / "t04-games.csv.gz").game]
    have, rows, tried = set(old), [], {}
    with ProcessPoolExecutor(JOBS, initializer=low) as pool:
        for family, quota in QUOTA.items():
            rng, k, names, tried[family] = random.Random(f"t25 {family}"), 0, set(), 0
            while k < round(quota * times) and tried[family] < 40 * quota:
                batch = []
                while len(batch) < 40:
                    n = draw(family, rng)
                    tried[family] += 1
                    if n not in names:
                        names.add(n)
                        batch.append(n)
                for n, (h, nodes, seqs) in zip(batch, pool.map(fits, batch)):
                    if k < round(quota * times) and 20 <= nodes <= 60000 and seqs <= 350 and h not in have:
                        have.add(h)
                        rows.append({"game": n, "family": family, "order": k, "nodes": nodes, "seqs": seqs, "tree": h[:16]})
                        k += 1
            print(family, k, "of", quota, "tried", tried[family], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t25-games.csv", index=False, lineterminator="\n")


def terms(g, prof, p, tie, label, where=False):
    """Determinized play written again, and its loss against the opponent's equilibrium strategy taken apart, V the value when both see everything:
    loss = (v - V(root)) + fusion - gift; fusion: what p's one action for several states costs in V, gift: what the opponent's actions give away in V"""
    t, sign = g.tree, 1.0 if p == 0 else -1.0
    V = sign * f04.pi_values(t) / g.span
    sigma = t01.to_sigma(g.game, g.profiles[prof])
    pe = t.edge_probs(sigma)
    par, ch = t.eparent, t.children
    kind = t.kind
    w, u = np.zeros(t.n), np.zeros(t.n)                                               # reach by chance and the opponent, and with the opponent uniform
    w[0] = u[0] = 1.0
    even = np.where(kind[par] == 1, pe, 1.0 / t.edges[par])
    for lv in t.levels:
        a, b, mine = par[lv], ch[lv], kind[par[lv]] == 2 + p
        w[b], u[b] = w[a] * np.where(mine, 1.0, pe[lv]), u[a] * np.where(mine, 1.0, even[lv])
    x = np.where(kind[par] == 2 + p, 0.0, pe)
    for inf in g.game.tp[p].ids:
        hs = np.nonzero((kind == 2 + p) & (t.infoset == inf))[0]
        k = t.edges[hs[0]]
        e = t.first[hs][:, None] + np.arange(k)
        b = w[hs] if w[hs].sum() > 0 else u[hs]
        q = b @ V[ch[e]] / b.sum()
        best = q >= q.max() - tie
        z = best / best.sum() if label != "first" else np.eye(k)[np.argmax(best)]
        x[e] = z
    r = np.zeros(t.n)
    r[0] = 1.0
    for lv in t.levels:
        r[ch[lv]] = r[par[lv]] * x[lv]
    mean = np.bincount(par, x * V[ch], minlength=t.n)
    d = r * (V - mean)
    leaf = kind == 0
    if where:
        return choices(g, p, V, w, r, x, pe)
    return {"loss_again": g.values[p] / g.span - float((r * V)[leaf].sum()), "v_less_V": g.values[p] / g.span - float(V[0]), "fusion": float(d[kind == 2 + p].sum()), "gift": float(-d[kind == 3 - p].sum())}


def choices(g, p, V, w, r, x, pe):
    """Where determinized play loses: per infoset of p that it reaches, the loss of its choice if p then went on as a best response (these add up to the
    whole loss), and for the choice and the best action the value with everything visible and the value p can really get"""
    t = g.tree
    kind, par, ch = t.kind, t.eparent, t.children
    todo, rows, val = {}, [], np.where(kind == 0, V, 0.0)
    for inf in g.game.tp[p].ids:
        todo.setdefault(int(t.depth[t.histories[inf]].max()), []).append(inf)
    for d in range(int(t.depth.max()), -1, -1):                                       # p's infosets here lie at one depth each
        for i in np.nonzero((t.depth == d) & (kind > 0) & (kind != 2 + p))[0]:
            e = np.arange(t.first[i], t.first[i] + t.edges[i])
            val[i] = pe[e] @ val[ch[e]]
        for inf in todo.get(d, []):
            hs = t.histories[inf]
            e = t.first[hs][:, None] + np.arange(t.edges[hs[0]])
            b = w[hs]
            assert (t.depth[hs] == d).all()
            q = b @ val[ch[e]] if b.sum() > 0 else val[ch[e]].mean(0)
            a = int(q.argmax())
            val[hs] = val[ch[e]][:, a]
            if b.sum() > 0 and r[hs].sum() > 0:
                z, v, q = x[e[0]], b @ V[ch[e]] / b.sum(), q / b.sum()
                cost = float(r[hs].sum() * (q.max() - z @ q))
                if cost > 1e-9:
                    late = [float((b[:, None] * (V[ch[e]] - val[ch[e]])).sum(0)[k] / b.sum()) for k in (int(np.argmax(z)), a)]
                    rows.append({"infoset": int(inf), "depth": int(d), "states": int((b > 0).sum()), "reach": float(r[hs].sum()), "cost": cost, "chosen": int(np.argmax(z)), "best": a, "mixes": int((z > 0).sum()),
                                 "seen_chosen": float(v[np.argmax(z)]), "seen_best": float(v[a]), "real_chosen": float(q[np.argmax(z)]), "real_best": float(q[a]), "needs_chosen": late[0], "needs_best": late[1]})
    return rows


def why(name):
    """The pairs that break the ceiling: where the loss arises"""
    d = pd.read_csv(RESULTS / "t25-loss.csv.gz").query("game == @name")
    d = d.loc[d.groupby("player").loss_fixed.idxmax()]
    g, rows = t04.Original(name, rough=False), []
    for r in d[d.loss_fixed - d.G_opp > 1e-7].itertuples():
        x = terms(g, r.profile, r.player - 1, {"uniform_1e-9": 1e-9, "uniform_1e-5": 1e-5}.get(r.ties, f04.TIE), r.ties, where=True)
        rows += [{"game": name, "player": r.player, "profile": r.profile, "ties": r.ties, "loss": r.loss_fixed, "G_opp": r.G_opp, **k} for k in x]
    return rows


def breaking():
    d = pd.read_csv(RESULTS / "t25-loss.csv.gz")
    return sorted(set(d[d.loss_fixed - d.G_opp > 1e-7].game))


def loss(name):
    """Topic 04's determinized losses with their parts, and both players' root G_min"""
    g = t04.Original(name, rough=False)
    G = [g.refine(p, "0", "all") for p in (0, 1)]
    rows = f04.determinized(name)
    assert "error" not in rows[0], rows[0]
    for r in rows:
        o = 2 - r["player"]
        r |= {"G_own": G[1 - o]["G_min"], "G_opp": G[o]["G_min"], "dv_opp": G[o]["dv"], "dv_own": G[1 - o]["dv"], "range": g.span}
        r.pop("seconds")
        r |= terms(g, r["profile"], r["player"] - 1, {"uniform_1e-9": 1e-9, "uniform_1e-5": 1e-5}.get(r["ties"], f04.TIE), r["ties"])
    return rows


# ---- the driver
STAGES = {"why": (why, breaking), "slack": (slack, lambda: sorted(set(far().game))), "curves": (curves, lambda: pd.read_csv(RESULTS / "t04-games.csv.gz").game.tolist()), "new": (loss, lambda: pd.read_csv(RESULTS / "t25-games.csv").game.tolist()), "old": (loss, lambda: pd.read_csv(RESULTS / "t04-games.csv.gz").game.tolist())}


def part(job):
    stage, name = job
    f = HOME / "parts" / f"{stage}-{hashlib.sha256(name.encode()).hexdigest()[:16]}.csv"
    if not f.exists():
        a = time.process_time()
        d = pd.DataFrame(STAGES[stage][0](name))
        d["cpu"] = time.process_time() - a
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        d.to_csv(tmp, index=False)
        os.replace(tmp, f)
    return f


def one(job):
    name, k = job
    a = time.process_time()
    d = pd.DataFrame(curves(name, k))
    d["cpu"] = time.process_time() - a
    d.to_csv(HOME / f"split-{hashlib.sha256(name.encode()).hexdigest()[:16]}-{k}.csv", index=False)
    return d


def split(name):
    """One game's curves with a process per case; writes the game's part of stage `curves`"""
    g = t04.Original(name, rough=False)
    n = sum(len(whens(D)) for D in g.depths)
    with ProcessPoolExecutor(min(n, JOBS), initializer=low) as pool:
        d = pd.concat(list(pool.map(one, [(name, k) for k in range(n)])), ignore_index=True)
    d["cpu"] = d.cpu.sum()
    d.to_csv(HOME / "parts" / f"curves-{hashlib.sha256(name.encode()).hexdigest()[:16]}.csv", index=False)
    print(name, n, "cases", flush=True)


def run(stage):
    names = STAGES[stage][1]()
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    a, bad = time.time(), []
    with ProcessPoolExecutor(JOBS, initializer=low) as pool:
        jobs = {pool.submit(part, (stage, n)): n for n in names}
        for j in as_completed(jobs):
            if j.exception():
                bad.append(jobs[j])
                print("FAILED", jobs[j], repr(j.exception())[:300], flush=True)
    d = [pd.read_csv(part((stage, n))) for n in names if n not in bad]
    cpu = sum(x.cpu.iloc[0] for x in d)
    d = pd.concat(d, ignore_index=True).drop(columns=["cpu"] + (["seconds"] if stage == "curves" else []))
    d.to_csv(RESULTS / f"t25-{'loss' if stage == 'new' else stage}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{stage}: {len(names) - len(bad)} of {len(names)} games, {time.time() - a:.0f} s here, {cpu / 3600:.2f} core-hours", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["split"]:
        split(sys.argv[2])
    for s in [] if sys.argv[1:2] == ["split"] else sys.argv[1:]:
        make_list(float(os.environ.get("T25_TIMES", "1"))) if s == "list" else run(s)
