"""Topic 70, the coordinator's own recount, written before any result of a fresh game was seen. From the raw files alone (F:/.../t70/runs/*/*.csv, time/*.json) and the list of games.
Shares no code with t70_core, t70_runs or t70_count. Prints only.                                          python experiments/t70_own.py [used]

Its own way: work in units of a tree, times in microseconds a tree node. A reading of a sampled way is the first row at or past its work, one of full passes the last row that isn't past it."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t70")
G = pd.read_csv(Path(__file__).resolve().parent.parent / "results/t70-games.csv"); G = G[G.dropped.isna()]
clean = lambda g: re.sub(r"[^A-Za-z0-9.=]+", "-", g)
NODES = {clean(r.game): (int(r.nodes), float(r.range), r.family) for r in G.itertuples()} | {f"chain-{n}": (1 + 4 * (3 * (4 ** n - 1) // 3 + 4 ** n), 2.0, "chain") for n in (2, 4, 6, 8, 9)}
assert NODES["chain-8"][0] == 524285 and NODES["chain-4"][0] == 2045
WAYS = {"one": "one", "every": "every", "control": "control"}
COST = {}


def cost(key, way, t, short=False, low=False):
    """Seconds a node when one path has reached work t; medians over runs"""
    way = "every" if way == "control" else way
    k = (key, way, t, short, low)
    if k not in COST:
        f = H / "time" / f"{key}_{way}_l0.json"
        if f.exists() and not short and (key in ('chain-8', 'chain-9') or NODES[key][0] > 100_000 and key[:5] != 'chain'):            # the program's clock has steps of 0.1 ms, too coarse for the small trees (found when this script first ran)
            v = [r[(3, 10, 30).index(t)] for r in json.loads(f.read_text())]
        else:
            v = [r for p in "01" for r in json.loads((H / "time" / f"{key}_{way}_a{p}.json").read_text())]
        x = np.array([r[2] / r[0] for r in v]); COST[k] = float(x.min() if low else np.median(x))
    return COST[k]


def load(folder):
    out = []
    for f in sorted((H / "runs" / folder).glob("*.csv")):
        key, way = f.stem.rsplit("_", 1); d = pd.read_csv(f, comment="#"); m = re.fullmatch(r"chain-(\d+)-(\d+)", key); tkey = f"chain-{m[2]}" if m else key
        nodes, width, fam = NODES[tkey]; full = way not in WAYS; d["w"] = d.touches / nodes; b = re.search(r"(\d+)/hold:(\d+)", str(d.batch.iloc[0])) if "batch" in d else None
        want = {f"w{w:g}": w for w in (0.3, 1, 3, 10, 30, 100)} | {f"T{t}": t * cost(tkey, "one", t) / cost(tkey, way, t) for t in (3, 10, 30)} | {f"s{t}": t * cost(tkey, "one", t, True) / cost(tkey, way, t, True) for t in (3, 10, 30)}
        for s, x in d.groupby("seed" if not full else "engine"):
            x = x.sort_values("w")
            for mark, w in want.items():
                y = x[x.w <= w + 1e-9] if full else x[x.w >= w - 1e-9]
                if not len(y): continue
                r = y.iloc[-1] if full else y.iloc[0]
                if abs(r.w - w) > (2 if full else max(0.02 * w, 2100 / nodes * 3)): continue            # no reading was made for this mark
                holds = np.inf if full else r.steps / 2 / (int(b[2]) if b else 10)
                out.append(dict(game=key, unit=m[1] if m else key, stages=int(m[2]) if m else 0, fam=fam, nodes=nodes, way="full" if full else way, rule=way, seed=s, mark=mark, want=w, w=r.w, ok=holds >= 10, y=np.log(max(r.nash_conv, 1e-12 * width)), last=np.log(max(r.nash_conv_last, 1e-12 * width))))
    return pd.DataFrame(out)


def gap(d, a, b, marks, col="y"):
    """A row a game: mean log of a over b, seeds first, then marks"""
    d = d[d.mark.isin(marks)]; p = d.assign(v=d[col].where(d.ok)).pivot_table(index=["unit", "game", "mark"], columns="way", values="v", aggfunc=lambda v: v.sum() / len(v) if v.notna().all() else np.nan, dropna=False)
    return (p[a] - p[b]).dropna().groupby(level=[0, 1]).mean()


def say(name, g, rng=np.random.default_rng(7)):
    u = [x.values for _, x in g.groupby(level=0)]; z = [np.concatenate([u[i] for i in rng.integers(len(u), size=len(u))]).mean() for _ in range(4000)]
    print(f"{name:58} {np.exp(g.mean()):.3f} ({np.exp(np.quantile(z, .05)):.2f} to {np.exp(np.quantile(z, .95)):.2f}), first ahead in {(g < 0).sum()} of {len(g)}"); return float(np.exp(g.mean()))


E, T, S = ("w3", "w10", "w30"), ("T3", "T10", "T30"), ("s3", "s10", "s30")
if sys.argv[1:] == ["used"]:
    d = load("used-chains"); d = d[d.rule.isin(["one", "every", "half"])]; print(d.groupby(["way", "mark"]).agg(n=("y", "size"), work=("w", "mean")).unstack("way").to_string())
    for w in ("every", "one"):
        say(f"used chains, {w} over half prediction, short timing", gap(d, w, "full", S)); [say(f"   {m}", gap(d, w, "full", (m,))) for m in S]
    sys.exit()
A, B, C = load("A"), load("B"), load("C"); L = A[A.stages >= 8]
print("games", A.game.nunique(), B.game.nunique(), C.game.nunique(), "| full rule", {k: set(x[x.way == "full"].rule) for k, x in (("A", A), ("B", B), ("C", C))}, "| readings left out on lines", int((~L.ok & L.mark.isin(E)).sum()), int((~B.ok & B.mark.isin(E)).sum()), int((~C.ok & C.mark.isin(E)).sum()))
for col in ("y", "last"):
    print("\n==", "average strategy" if col == "y" else "last strategy (beside the lines)")
    say("P1, B: every over one path, equal work", gap(B, "every", "one", E, col)); say("P1, C", gap(C, "every", "one", E, col)); say("P2, 8 and 9 stages", gap(L, "every", "one", E, col))
    for w in ("one", "every"):
        say(f"P3, {w} over full, equal time", gap(L, w, "full", T, col)); say(f"   C, {w}", gap(C, w, "full", T, col)); say(f"   B, {w}", gap(B, w, "full", T, col))
        say(f"   P3 by the short timing, {w}", gap(L, w, "full", S, col)); say(f"      C, {w}", gap(C, w, "full", S, col))
r = gap(B, "every", "one", ("w100",)) - gap(B, "every", "one", ("w30",)); print("\nrise on B from work 30 to 100:", round(float(r.mean()), 3), "log, up in", int((r > 0).sum()), "of", len(r))
say("control over one path, B, equal work", gap(B, "control", "one", E)); say("control over every, B", gap(B, "control", "every", E))
print("\nby mark and length")
for k, x in [(f"chains {n}", A[A.stages == n]) for n in (2, 4, 6, 8, 9)] + [("B", B), ("C", C)]:
    for a, b, ms in (("every", "one", [f"w{w:g}" for w in (0.3, 1, 3, 10, 30, 100)]), ("one", "full", T), ("every", "full", T)):
        q = {m: gap(x, a, b, (m,)) for m in ms if m in set(x.mark)}; print(f"{k:10} {a:5} over {b:4}", "  ".join(f"{m} {np.exp(v.mean()):.3g} ({len(v)})" for m, v in q.items() if len(v)))
print("\nby the number of full passes (each counts both players) that fit in the time; each game and T is a point")
x = pd.concat([A, B, C]); x = x[x.mark.isin(T)]; p = x.assign(v=x.y.where(x.ok)).pivot_table(index=["fam", "stages", "game", "mark"], columns="way", values="v"); n = x[x.way == "full"].groupby(["fam", "stages", "game", "mark"]).w.mean() / 2
q = pd.DataFrame(dict(passes=n, every=p["every"] - p["full"], one=p["one"] - p["full"])).reset_index(); q["bin"] = pd.cut(q.passes, [0, 5, 15, 50, 1e9], right=False)
print(q.groupby(["fam", "stages", "bin"], observed=True).agg(points=("every", "size"), passes=("passes", "median"), every=("every", lambda v: np.exp(v.mean())), one=("one", lambda v: np.exp(v.mean()))).round(3).to_string())

print("\nbest of the three ways at equal time, games")
for k, x in [(f"chains {n}", A[A.stages == n]) for n in (2, 4, 6, 8, 9)] + [("B", B), ("C", C)]:
    for m in T:
        v = x[x.mark == m].assign(v=lambda z: z.y.where(z.ok)).pivot_table(index="game", columns="way", values="v", aggfunc=lambda v: v.mean() if v.notna().all() else np.nan).reindex(columns=["one", "every", "full"]); print(f"{k:10} {m:4}", v.fillna(99).idxmin(axis=1).value_counts().to_dict(), end=" |" if m != "T30" else "\n")
print("\nevery over full at equal work, and what a node costs"); 
for k, x, keys in (("chains 8, 9", L, ["chain-8", "chain-9"]), ("C", C, sorted(set(C.game))), ("B", B, sorted(set(B.game)))):
    say(k, gap(x, "every", "full", E)); f = {g: x[(x.way == "full") & ((x.game == g) | (x.stages.astype(str) == g[-1:]))].rule.iloc[0] for g in keys}
    print("   ns a node at T10 (one path, every move, full):", "; ".join(f"{cost(g, 'one', 10) * 1e9:.0f} {cost(g, 'every', 10) * 1e9:.0f} {cost(g, f[g], 10) * 1e9:.1f}" for g in keys))

print("\nafterwards: does size explain the chains? log(every over full, equal time) = a + b log(passes) + c log(nodes), fitted on B and C alone, then asked about the chains")
q["nodes"] = [NODES[f"chain-{r.stages}"][0] if r.stages else NODES[r.game][0] for r in q.itertuples()]; z = q.dropna(subset=["every"]); X = lambda t: np.c_[np.ones(len(t)), np.log(t.passes), np.log(t.nodes)]; short = z[z.stages == 0]; long_ = z[z.stages > 0]
c = np.linalg.lstsq(X(short), short.every, rcond=None)[0]; print("coefficients", c.round(2), "points", len(short), "scatter", round(float((short.every - X(short) @ c).std()), 2)); t = long_.assign(told=X(long_) @ c)
print(t.groupby(["stages", "mark"]).agg(nodes=("nodes", "first"), passes=("passes", "median"), measured=("every", lambda v: np.exp(v.mean())), told=("told", lambda v: np.exp(v.mean()))).round(3).to_string())
print("\nC game by game, equal work and equal time: nodes, every over full"); cw, ct = gap(C, "every", "full", E), gap(C, "every", "full", T)
for g in sorted(set(C.game), key=lambda g: NODES[g][0]): print(f"  {g:44} {NODES[g][0]:8} {np.exp(cw.xs(g, level=1).iloc[0]):.3f} {np.exp(ct.xs(g, level=1).iloc[0]):.2f}")
