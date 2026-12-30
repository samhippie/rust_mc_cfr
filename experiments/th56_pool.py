# T56 revision: both lots together from the raw runs, today's call, with the settled looks counted as misses. My own reader for my lot, the recount's columns (common.py) for theirs
import sys
import numpy as np, pandas as pd
sys.path[:0] = ["C:/Users/Sam/repos/pokemon-cfr-theory/code/rust_mc_cfr-lab/experiments", "C:/Users/Sam/repos/pokemon-cfr-theory/topics/theory/side-3/T56-recount"]
import th56_read as R
import common
a = R.load("test"); a = a[a.group.isin(["small", "large"]) & a.look.isin(R.LOOKS)]
b = common.load("test-main.txt")
keep = ["game", "family", "arm", "look", "error", "told", "settled"]
d = pd.concat([a[keep].assign(lot="mine"), b[keep].assign(lot="recount")])
d["l"] = np.log(np.maximum(d.told / np.maximum(d.error, 1e-300), 1e-3))
d["inside"] = d.l.abs() <= np.log(1.5)
r = d.error / d.told; d["band"] = (r >= .8) & (r <= 1.5)
rng = np.random.default_rng(1_116_051)
def show(x, col):
    g = x.groupby("game")[col].agg(["sum", "size"]).to_numpy()
    v = [(lambda y: y[:, 0].sum() / y[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(4000)]
    return f"{int(g[:,0].sum())} of {int(g[:,1].sum())}: {g[:,0].sum()/g[:,1].sum():.1%} ({np.quantile(v,.025):.1%} to {np.quantile(v,.975):.1%})"
for arm in ("today", "ci"):
    x = d[d.arm == arm]
    print(arm, "all looks, settled ones as misses", show(x, "inside"), "| without them", show(x[~x.settled], "inside"))
    print("   settled:", x[x.settled].groupby("game").agg(n=("error", "size"), e=("error", "max"), lo=("told", "min"), hi=("told", "max")).to_string(header=False), "inside among them", int(x[x.settled].inside.sum()))
    print("   band 0.8 to 1.5, all looks", show(x, "band"), "| without settled", show(x[~x.settled], "band"))
    du = x.family == "duel"
    print("   duels", show(x[du], "inside"), "| others, all", show(x[~du], "inside"), "| others without settled", show(x[~du & ~x.settled], "inside"))
    y = x[~x.settled]
    print("   typical miss by look", [round(float(np.exp(y.l[y.look == k].abs().median())), 2) for k in R.LOOKS], "with settled", [round(float(np.exp(x.l[x.look == k].abs().median())), 2) for k in R.LOOKS])
    print("   mean reading over error by look", [round(float(np.exp(y.l[y.look == k].mean())), 2) for k in R.LOOKS], "without the solved game", [round(float(np.exp(y.l[(y.look == k) & ~y.game.str.startswith('row')].mean())), 2) for k in R.LOOKS])
    print("   within by look, all", [f"{x.inside[x.look == k].mean():.0%}" for k in R.LOOKS])
    print("   kuhn", y[y.family == "kuhn"].groupby("game").inside.agg(["sum", "size"]).to_string())
print()
x = d[(d.arm == "today") & (d.lot == "recount")]
five = {"signal", "duel", "leduc", "liars-dice", "goofspiel"}
for n, y in (("five families", x[x.family.isin(five)]), ("other kinds", x[~x.family.isin(five)])):
    print(n, len(y), "all looks: within", show(y, "inside"), "band", show(y, "band"), "| without settled", show(y[~y.settled], "inside"), show(y[~y.settled], "band"))
s = pd.read_csv(common.HOME / "test-main.txt", sep=" ", header=None)
print("nodes of the recount's games", s[3].min(), s[3].max(), s[2].nunique())
