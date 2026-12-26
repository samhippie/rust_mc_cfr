"""Topic 77, the coordinator's own recount, written before any S3 or S1 score was seen. Reads only the game files and the kept policies, through t72_own.py's Tree; shares no code with t77_read.py.
    python experiments/t77_own.py test       the solutions and what even play loses, no trained play
    python experiments/t77_own.py            every arm that is there, by game, and the lines"""
import itertools, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from t72_own import D, R, Tree, flat, policies
g77 = pd.read_csv(R / "t77-games.csv"); P = D / "t77/parts"; END = {"P": (800, 900, 1000), "PT": (1600, 1800, 2000), "PL": (1600, 1800, 2000)}


def groups(table):
    """Moves added up for each seat, from the table of signs alone: a move is in use if no even mix of moves that solves the table can do without... found by trying every even mix over classes"""
    A = np.array([[1 if c == "+" else -1 for c in r] for r in table.split("/")], float); best = None
    for rows in (s for k in (2, 3) for s in itertools.combinations(range(3), k)):
        for cols in (s for k in (2, 3) for s in itertools.combinations(range(3), k)):
            cr, cc = {}, {}
            for i in rows: cr.setdefault(tuple(A[i, list(cols)]), []).append(i)
            for j in cols: cc.setdefault(tuple(A[list(rows), j]), []).append(j)
            if len(cr) != 2 or len(cc) != 2: continue
            x, y = np.zeros(3), np.zeros(3)
            for m, z in ((cr, x), (cc, y)):
                for c in m.values(): z[c] = .5 / len(c)
            if (A @ y).max() <= 1e-12 and (x @ A).min() >= -1e-12 and (best is None or len(rows) + len(cols) > best[0]): best = (len(rows) + len(cols), list(cr.values()), list(cc.values()), x, y)
    _, a, b, x, y = best; full = lambda c: c + [[i] for i in range(3) if not any(i in k for k in c)]; return (full(a), full(b)), (x, y)


def value(T, a, b):
    r0, r1 = (np.r_[np.where(T.ok, q, 0).ravel(), 1.0] for q in (a, b)); return float((T.c * r0[T.path[0]].prod(1) * r1[T.path[1]].prod(1) * T.v).sum())


def losses(T, q, ref):
    v = value(T, ref, ref); return v - value(T, q, ref), value(T, ref, q) - v


class Game:
    def __init__(s, r):
        s.r, s.T = r, Tree(D / "t77/games" / f"{flat(r.game)}.json"); s.even = s.T.ok / s.T.ok.sum(1, keepdims=True); s.even_error = s.T.errors(s.even)[0]; s.sol = None
        if r.arm != "GL": s.groups, xy = groups(r.table); s.sol = np.array([xy[w] for w in s.T.who]); s.solerr = s.T.errors(s.sol)[0]; s.even_loss = losses(s.T, s.even, s.sol)

    def share(s, q):
        v = s.T.visits(q); top = np.array([max(q[i, c].sum() for c in s.groups[s.T.who[i]]) for i in range(s.T.n)]); return float(v[top >= .8].sum() / v.sum())


G = {r.game: Game(r) for r in g77.itertuples() if r.arm in ("S3", "S1", "GL", "S3L")}
if sys.argv[1:] == ["test"]:
    for g in G.values():
        if g.sol is not None: print(g.r.arm, g.r.kind, g.r.seed, "added", [[[i + 1 for i in c] for c in k] for k in g.groups], "| solution's error %.1e" % g.solerr, "even's error", round(g.even_error, 4), "even loses", np.round(g.even_loss, 4), "| share: solution", g.share(g.sol), "pure", g.share(np.eye(3)[g.sol.argmax(1)]), "pure loses", np.round(losses(g.T, np.eye(3)[g.sol.argmax(1)], g.sol), 6))
        else: print("GL", g.r.seed, "even's error", round(g.even_error, 4), "file", round(g.r.even_error, 4))
    sys.exit()
out = []
for name, g in G.items():
    for f in sorted(P.glob(f"{flat(name)}-*.json")):
        m = re.fullmatch(re.escape(flat(name)) + r"-(net|table)-(P|PT|PL)", f.stem)
        if not m: continue
        q = policies(f.with_suffix(""), g.T.n, g.T.A); seeds = sorted({k[1] for k in q})
        for w in ("avg", "net"):
            for s in seeds:
                x = [q[(w, s, t)] for t in END[m[2]] if (w, s, t) in q]
                if len(x) < 3: continue
                e = np.mean([g.T.errors(p)[0] for p in x]); d = dict(arm=g.r.arm, kind=g.r.kind, seed77=g.r.seed, game=name, who=m[1], how=m[2], w=w, seed=s, err=e / g.even_error, share=np.nan, l1=np.nan, l2=np.nan, moved=np.nan)
                if g.sol is not None:
                    d["share"] = np.mean([g.share(p) for p in x]); L = np.mean([losses(g.T, p, g.sol) for p in x], 0); d["l1"], d["l2"] = (a / b if b > 1e-9 else np.nan for a, b in zip(L, g.even_loss))
                    early = [np.abs(p - g.even).max() for k, p in q.items() if k[1] == s and k[2] <= 200]; d["moved"] = max(early) if early else np.nan
                out.append(d)
        if g.r.arm == "GL" and m[1] == "table" and m[2] == "P": g.ref = np.mean([p for k, p in q.items() if k[0] == "avg" and k[2] in END["P"]], 0); g.q = None
        if g.r.arm == "GL" and m[1] == "net" and m[2] == "P": g.netq = {s: [q[("avg", s, t)] for t in END["P"]] for s in seeds}
o = pd.DataFrame(out); print(o.drop(columns="game").round(4).to_string(index=False))
word = lambda x, hi, lo: "FAULT" if x >= hi else "CLEAN" if x <= lo else "between"
for (arm, who, how, w), z in o[o.arm != "GL"].groupby(["arm", "who", "how", "w"]):
    t = z.groupby("kind")[["share", "err", "l1", "l2", "moved"]].mean(); t["knows"] = [(r.moved >= .1 if k == "C" else all(not v >= .1 for v in (r.l1, r.l2))) for k, r in t.iterrows()]
    if arm == "S3L": t = t.drop(index="C", errors="ignore")
    k = t[t.knows] if who == "net" else t; print(f"\n{arm} {who} {how} {w}: share {k.share.mean():.3f} over {len(k)} of {len(t)} tables ->", word(k.share.mean(), 1 / 3, .1 - 1e-12) if len(k) >= (2 if arm == "S3L" else 3) else "NO VERDICT", "| over the line", int((k.share >= 1 / 3).sum())); print(t.round(4).to_string())
z = o[(o.arm == "GL") & (o.how == "P")]
for w in ("avg", "net"):
    e = z[z.w == w].groupby(["seed77", "who"]).err.mean().unstack()
    if {"net", "table"} <= set(e.columns):
        e["excess"] = e.net - e.table; e = e.dropna(); e["knows"] = np.nan
        for g in G.values():
            if g.r.arm == "GL" and hasattr(g, "ref") and hasattr(g, "netq"): e.loc[g.r.seed, "knows"] = np.sum(np.mean([losses(g.T, p, g.ref) for x in g.netq.values() for p in x], 0)) / sum(losses(g.T, g.even, g.ref))
        print("\nGL", w, "excess %.3f" % e.excess.mean(), word(e.excess.mean(), .3, .1), "| knows the game in", int((e.knows < .1).sum()), "of", len(e)); print(e.round(4).to_string())
print("\nGL by seat: the network's loss over even play's against the table's mean play; the table's own runs against it; each seed alone"); rows = []
for g in G.values():
    if g.r.arm != "GL" or not hasattr(g, "ref") or not hasattr(g, "netq"): continue
    ev = np.array(losses(g.T, g.even, g.ref)); tq = policies(P / f"{flat(g.r.game)}-table-P", g.T.n, g.T.A); L = {s: np.mean([losses(g.T, p, g.ref) for p in x], 0) / ev for s, x in g.netq.items()}
    own = np.mean([losses(g.T, tq[k], g.ref) for k in tq if k[0] == "avg" and k[2] in END["P"]], 0) / ev; m = np.mean(list(L.values()), 0); e = z[(z.w == "avg") & (z.seed77 == g.r.seed)]
    n1 = [e[(e.who == "net") & (e.seed == s)].err.iloc[0] for s in sorted(L)]; t = e[e.who == "table"].err.mean()
    sg = lambda q: float((lambda v, b: v[b & (q.max(1) >= .8)].sum() / v[b].sum())(g.T.visits(q), g.T.ok.sum(1) > 1)); st = {}
    for who, d in (("net", "t72"), ("table", "t72")): pass
    rows.append(dict(game=g.r.seed, excess=np.mean(n1) - t, s1=n1[0] - t, s2=n1[1] - t, table=t, seat1=m[0], seat2=m[1], counts=bool((m < .1).all()), own1=own[0], own2=own[1], pure_net=np.mean([sg(p) for x in g.netq.values() for p in x]), pure_table=np.mean([sg(tq[k]) for k in tq if k[0] == "avg" and k[2] in END["P"]])))
r = pd.DataFrame(rows); print(r.round(3).to_string(index=False)); k = r[r.counts]; print("excess over those that count", round(k.excess.mean(), 3), "of", len(k), "| all", round(r.excess.mean(), 3), "| least game", round(r.excess.min(), 3), "| least run", round(min(r.s1.min(), r.s2.min()), 3)); b = r.excess.values[np.random.default_rng(77).integers(0, len(r), (20000, len(r)))].mean(1); print("band over all", np.quantile(b, [.05, .95]).round(2))
print("\nGL, the loss counted from the best answer to the table's mean play instead of from the table's own payoff"); keep = []
for g in G.values():
    if g.r.arm != "GL" or not hasattr(g, "ref") or not hasattr(g, "netq"): continue
    best = np.array([g.T.answer(g.ref, p, g.T.ok) for p in (0, 1)]); gap = lambda q: np.array([best[0] - value(g.T, q, g.ref), best[1] + value(g.T, g.ref, q)]); ev = gap(g.even); m = np.mean([gap(p) for x in g.netq.values() for p in x], 0) / ev
    e = r[r.game == g.r.seed].excess.iloc[0]; keep.append((g.r.seed, e, (m < .1).all())); print(g.r.seed, "net", m.round(3), "the table's mean play itself", (gap(g.ref) / ev).round(3), "even loses", ev.round(4), "excess", round(e, 3), "counts" if (m < .1).all() else "NO")
print("excess over those that count", round(np.mean([e for _, e, c in keep if c]), 3), "of", sum(c for _, _, c in keep))
