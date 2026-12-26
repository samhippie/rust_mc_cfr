"""Topic 75, the coordinator's own recount: every translated answer scored in the full game's tree by its own best answers (one numpy pass up the tree, no code from t75_*). Also: do players who can't see something really play alike,
do the bound answers' own error give the control, and the lines with bands. Prints only.                        python experiments/t75_own.py"""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd
T = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t75"); R = Path(__file__).resolve().parent.parent / "results"


class Game:
    def __init__(self, f):
        d = f.read_bytes(); assert d[:8] == b"CFRTREE1"; ln, n, E, NI = np.frombuffer(d, "<u8", 4, 8); at = 40 + int(ln); x = np.frombuffer(d, np.dtype([("k", "u1"), ("m", "<u4"), ("i", "<u4"), ("v", "<f8")]), int(n), at); at += 17 * int(n)
        self.ch = np.frombuffer(d, "<u4", int(E), at).astype(int); at += 4 * int(E); self.pc = np.frombuffer(d, "<f8", int(E), at); at += 8 * int(E); self.who = np.frombuffer(d, "u1", int(NI), at).astype(int)
        self.k, self.m, self.v, self.n, self.NI = x["k"].astype(int), x["m"].astype(int), x["v"], int(n), int(NI); self.i = np.where(self.k >= 2, x["i"], 0).astype(int); self.e0 = np.r_[0, np.cumsum(self.m)[:-1]]
        rows = np.zeros(self.NI, int); rows[self.i[self.k >= 2]] = self.m[self.k >= 2]; self.rows, self.r0 = rows, np.r_[0, np.cumsum(rows)[:-1]]; par = np.repeat(np.arange(self.n), self.m); self.par = np.zeros(self.n, int); self.par[self.ch] = par; self.edge = np.zeros(self.n, int); self.edge[self.ch] = np.arange(len(self.ch))
        dep = np.zeros(self.n, int)
        for a in range(1, self.n): dep[a] = dep[self.par[a]] + 1                    # parents come first in the file
        self.levels = [np.where(dep == q)[0] for q in range(dep.max() + 1)]; self.slot = np.where(self.k[par] >= 2, self.r0[self.i[par]] + np.arange(len(self.ch)) - self.e0[par], -1)

    def best(self, q, p):
        """What player p gets with the best answer to q: values of whole places, deepest first"""
        reach = np.ones(self.n)                                              # chance and the other
        for L in self.levels[1:]:
            a, e = self.par[L], self.edge[L]; f = np.where(self.k[a] == 1, self.pc[e], np.where(self.k[a] == 3 - p, q[self.slot[e]], 1.0)); reach[L] = reach[a] * f
        w = np.where(self.k == 0, self.v * (1 if p == 0 else -1) * reach, 0.0)
        for L in self.levels[:0:-1]:
            mine = L[self.k[self.par[L]] == 2 + p]; rest = L[self.k[self.par[L]] != 2 + p]; np.add.at(w, self.par[rest], w[rest])
            if len(mine):
                s = np.zeros(self.rows.sum()); np.add.at(s, self.slot[self.edge[mine]], w[mine]); pi = np.unique(self.i[self.par[mine]]); pick = np.zeros(len(s), bool)
                for z in pi: pick[self.r0[z] + int(s[self.r0[z]:self.r0[z] + self.rows[z]].argmax())] = True
                ok = mine[pick[self.slot[self.edge[mine]]]]; np.add.at(w, self.par[ok], w[ok])
        return w[0]

    def error(self, q): return self.best(q, 0) + self.best(q, 1)


assert abs(sum([0]) - 0) == 0
name = lambda g: g.replace(":", "-"); c = pd.read_csv(R / "t75-cuts.csv"); g = pd.read_csv(R / "t75-games.csv"); worst = dict(cut=0.0, control=0.0, even=0.0, seen=0.0, sums=0.0); G = {}
for full in g.game.unique():
    t = G[full] = Game(T / "trees" / name(full) / "full.tree"); even = np.repeat(1 / t.rows, t.rows); e = t.error(even); worst["even"] = max(worst["even"], *(abs(g[g.game == full].even_error - e)))
    P = pd.read_csv(T / "places" / name(full) / "full.csv", dtype=str).fillna("")
    for r in c[c.game == full].itertuples():
        q = np.fromfile(T / "translated" / name(full) / f"{r.kind}-{r.rule}.f64"); s = np.add.reduceat(q, t.r0); worst["sums"] = max(worst["sums"], abs(s - 1).max()); worst["cut"] = max(worst["cut"], abs(t.error(q) - r.cut_error))
        b = np.fromfile(T / "translated" / name(full) / f"{r.kind}-bound.f64"); worst["control"] = max(worst["control"], abs(t.error(b) - r.control_error))
        if r.kind == "less":                                                    # equal play at places that differ only in what isn't seen
            hide = ["public"] if "public" in P else ["other"]; key = P.drop(columns=["place", "first_row", *hide]).agg("|".join, axis=1)
            for x in (q, b):
                for _, ids in P.groupby(key).groups.items():
                    z = np.array([x[t.r0[j]:t.r0[j] + t.rows[j]] for j in ids]); worst["seen"] = max(worst["seen"], (z.max(0) - z.min(0)).max())
print("largest differences from the tables:", {k: float(f"{v:.2g}") for k, v in worst.items()}, "over", len(c), "answers")
c = c.merge(g[["kind", "game", "even_error"]], on=["kind", "game"]); c["share"] = c.cut_error / c.even_error; c["p"] = c.control_error / c.cut_error; rng = np.random.default_rng(75)
def med(x):
    x = np.asarray(x); b = np.median(x[rng.integers(0, len(x), (20000, len(x)))], axis=1); return f"{np.median(x):.3f} ({np.quantile(b, .05):.3f} to {np.quantile(b, .95):.3f}), {len(x)} games"
for (kind, fam), x in c.groupby(["kind", "family"]):
    for rule in ("UC", "half"):
        y = x[x.rule == rule]; k = y[y.reached == 1]; print(f"{kind} {fam} {rule}: reached", med(k.share) if len(k) else "none", "| all ten", med(y.share), "| by game", " ".join(f"{a:.3f}{'' if b else '*'}" for a, b in sorted(zip(y.share, y.reached))))
        z = y[(y.share >= .02)]; w = z[(z.reached == 1) & (z.control_reached == 1)]; print("   P: reached", med(w.p) if len(w) else "none", "| all over the floor", med(z.p) if len(z) else "none", "| control over even play", med(y.control_error / y.even_error))
print("\nShorter"); h = pd.read_csv(R / "t75-shorter.csv"); ty, bad = {}, 0.0
for full in h.game.unique():
    P = pd.read_csv(T / "places" / name(full) / "full.csv", dtype=str).fillna(""); ty[full] = tuple(P[P.player == p].type.nunique() for p in ("1", "2"))
    for r in h[h.game == full].itertuples(): bad = max(bad, abs(G[full].error(np.fromfile(T / "translated" / name(full) / f"shorter-{r.rule}.f64")) - r.error))
h["share"] = h.error / h.even_error; h["types"] = h.game.map(ty); h["one"] = h.types.map(max) == 1; print("largest difference", bad); print(h[h.rule == "UC"][["game", "types", "share", "reached"]].sort_values("share").round(4).to_string(index=False))
for rule in ("UC", "half"):
    y = h[h.rule == rule]; print(rule, "at 1e-9", med(y[y.reached == 1].share), "| all", med(y.share), "| more than one type", med(y[~y.one].share))
x = c[(c.kind == "less") & (c.family == "duel")].copy(); x["one"] = x.game.map(ty).map(max) == 1
for rule in ("UC", "half"): print("seen less, duels", rule, "one type", med(x[(x.rule == rule) & x.one].share), "| more", med(x[(x.rule == rule) & ~x.one].share), "| control over even play, more than one type", med((x.control_error / x.even_error)[(x.rule == rule) & ~x.one]))
