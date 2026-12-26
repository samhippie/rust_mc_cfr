"""Topic 71, the coordinator's own recount of the two lines, written before any of its results were seen. Reads the raw curves (F:/.../t71/solved) and the list of games only; shares no code with t71_solve, t71_verdict or t71_recount.
    python experiments/t71_own.py"""
import re
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/solved"); G = pd.read_csv(Path(__file__).resolve().parent.parent / "results/t71-games.csv"); G = G[G.dropped.isna()]
flat = lambda s: re.sub(r"[^a-z0-9.]+", "", s.lower()); FILES = {flat(f.stem): f for f in RAW.glob("*.csv")}; LIMIT = 50_000; rows = []
for g in G.itertuples():
    f = FILES[flat(g.game)]; d = pd.read_csv(f, comment="#"); e = d[d.rule == "UC"]; n = []
    for _, x in e.groupby("copy"):
        ok = x[x[["nash_conv", "nash_conv_last"]].min(axis=1) <= 1e-11 * g.range]; n.append(ok.steps.min() if len(ok) else np.inf)
    assert len(n) == 3; s = d[d.rule != "UC"]; y = np.log(np.maximum(s.nash_conv / g.range, 1e-12)).groupby(s.rule).agg(["mean", "size"]); assert (y["size"] == 4).all()
    rows.append(dict(pair=g.pair, mode=g.mode, passes=float(np.median(n)), copies=sum(np.isinf(n)), one=y.loc["one", "mean"], every=y.loc["every", "mean"]))
d = pd.DataFrame(rows).pivot(index="pair", columns="mode"); assert len(d) == 40 and d.notna().all().all()
rng = np.random.default_rng(3); draw = rng.integers(40, size=(20000, 40))
def say(what, v):
    v = np.asarray(v, float); b = np.exp(np.quantile(v[draw].mean(axis=1), (.05, .95))); print(f"{what:66} {np.exp(v.mean()):.3f} ({b[0]:.2f} to {b[1]:.2f}), real dearer in {(v > 0).sum()} of 40, median {np.exp(np.median(v)):.2f}")
for cap in (LIMIT, 3 * LIMIT):
    p = d.passes.replace(np.inf, np.nan); r, b = p.real.fillna(cap), p.blank.fillna(LIMIT); say(f"P1: passes of UC, real over blank, unsolved real at {cap}", np.log(r / b))
print("unsolved at 50,000: real", int(np.isinf(d.passes.real).sum()), "blank", int(np.isinf(d.passes.blank).sum()), "| after 5,000: real", int((d.passes.real > 5000).sum()), "blank", int((d.passes.blank > 5000).sum()), "| median passes", d.passes.real.median(), d.passes.blank.median())
print("mean error in percent of the range:", {w: {m: round(float(100 * np.exp(d[w][m].mean())), 4) for m in ("real", "blank")} for w in ("one", "every")})
better = min(("one", "every"), key=lambda w: d[w].values.mean())
for w in ("one", "every"): say(f"P2: error at 10^7 nodes, {w}{' (the better way)' if w == better else ''}", d[w].real - d[w].blank)
