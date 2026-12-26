"""Topic 74, the coordinator's own count, written before any result was in (2026-12-26, 10:35). Reads only the three result files.
Unsettles (in draws): of the draws settled in `nothing` half or more leave AND at least twice as many leave as come in; no: a fifth or less leave.
Dearer (counted draws: unsettled in all five; error over the version's mean payoff size): >= 1.25 with a band above 1 dear, <= 1.1 free, <= 0.85 with a band below 1 easier."""
import numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent.parent / "results"
g, r, u = (pd.read_csv(H / f"t74-{n}.csv") for n in ("games", "readings", "uc"))
V = ["turn-open", "turn-hidden", "stakes-open", "stakes-hidden"]
g["version"], r["version"], u["version"] = (x.version.str.replace("_", "-").str.replace(", ", "-").str.replace(" ", "-") for x in (g, r, u))
assert not g.duplicated(["draw", "version"]).any() and not r.duplicated(["draw", "version", "seed", "budget"]).any(), "rows twice"
s = g.pivot(index="draw", columns="version", values="settled").astype(bool); size = np.log(g.pivot(index="draw", columns="version", values="mean_size")); rms = np.log(g.pivot(index="draw", columns="version", values="rms"))
print(len(s), "draws, settled:", s.sum().to_dict()); n = s["nothing"]
for v in V:
    out, back = int((n & ~s[v]).sum()), int((~n & s[v]).sum()); share = out / max(1, n.sum())
    print(f"  {v}: {out} of {int(n.sum())} leave ({share:.2f}), {back} come in ->", "UNSETTLES" if share >= .5 and out >= 2 * back and out else "doesn't" if share <= .2 else "sizes only")
rng = np.random.default_rng(74); count = ~s.any(axis=1); print(int(count.sum()), "draws count")
def band(x):
    x = x.dropna().values; b = x[rng.integers(0, len(x), (20000, len(x)))].mean(1); return tuple(np.exp([x.mean(), *np.quantile(b, [.05, .95])])), len(x), int((x < 0).sum())
def word(m, lo, hi): return "DEAR" if m >= 1.25 and lo > 1 else "FREE" if m <= 1.1 and m > .85 else "EASIER" if m <= .85 and hi < 1 else "sizes only"
def show(name, x, line=True):
    (m, lo, hi), k, less = band(x); print(f"    {name}: {m:.3f} ({lo:.2f} to {hi:.2f}), {k} draws, below 1 in {less}" + (f" -> {word(m, lo, hi)}" if line else ""))
for b in ("n1e7", "work30"):
    q = r[r.budget == b]; e = np.log(q.nash_conv.clip(lower=1e-300)).groupby([q.draw, q.version]).mean().unstack(); need = q.groupby(["draw", "version"]).seed.nunique(); print(b, "seeds a cell:", need.min(), "to", need.max(), "| work", round(q.work.min(), 1), "to", round(q.work.max(), 1))
    for unit, z in (("mean size", size), ("root mean square", rms)):
        x = (e - z).sub((e - z)["nothing"], axis=0)
        for who, k in (("counted", count), ("all", count | True)):
            if unit != "mean size" and who == "all": continue
            print("  ", who, "over", unit); line = who == "counted" and unit == "mean size"
            for v in V: show(v, x.loc[k[k].index, v], line)
            y = x.loc[k[k].index]; show("P1 turn over stakes, hidden", y["turn-hidden"] - y["stakes-hidden"], line); show("P2 hidden over open, turn", y["turn-hidden"] - y["turn-open"], line)
p = np.log(u.assign(passes=u.passes.fillna(10000)).pivot(index="draw", columns="version", values="passes")); print("UC, passes; not reached:", u[u.passes.isna()].groupby("version").size().to_dict())
for v in V: show(v, (p[v] - p["nothing"])[count], False)
