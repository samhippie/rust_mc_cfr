"""Follow-up F10 of batch 10, the coordinator's own recount, written before any run on a fresh game: from the program's raw curves (b10-f10/**/*.csv) and the list of games alone.
    python experiments/f10_own.py [2]          ratios of each changed call over the full one at 10^6 and 10^7 nodes, averaged strategy and the better of average and last, unsettled and settled games apart; bands t-based on the logs"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student
R = Path(__file__).resolve().parent.parent / "results"; H = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b10-f10"); which = 2 if sys.argv[1:] == ["2"] else 1
g = pd.read_csv(R / "f10-games.csv"); print("columns of the list", list(g.columns))
raw = [pd.read_csv(f, comment="#", dtype={"seed": str, "batch": str}) for f in H.rglob("*.csv") if not {"tests", "time"} & set(f.relative_to(H).parts)]; d = pd.concat([x for x in raw if "nash_conv" in x and len(x)]).drop_duplicates(["game", "rule", "estimator", "batch", "seed", "touches"])
CALL = ("dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10")
rows = []
for (game, rule, est, batch, seed), x in d.groupby(["game", "rule", "estimator", "batch", "seed"]):
    x = x.sort_values("touches")
    for b in (1e6, 1e7):
        y = x[x.touches >= b]
        if len(y): r = y.iloc[0]; rows.append((game, (rule, est, batch), seed, b, r.nash_conv, min(r.nash_conv, r.nash_conv_last), r.steps / 2 / float(str(batch).split("/")[0]), r.touches / b))
o = pd.DataFrame(rows, columns="game arm seed nodes avg best ticks over".split()); o.to_pickle(H / "own.pkl"); print(len(o), "readings,", o.game.nunique(), "games,", o.arm.nunique(), "arms; furthest past the budget", round(o.over.max(), 3))
o["game"] = o.game.map(lambda n: "chain:" + Path(n[5:]).stem if n.startswith("file:") else n); g["game"] = [f"chain:{Path(n.split(':', 1)[-1]).stem}" if f == "chain" else n for n, f in zip(g.game, g.family)]; key = next(c for c in ("file", "program", "name", "game") if c in g and set(o.game) & set(g[c].astype(str))); g = g.drop_duplicates(key).set_index(key); setcol = next((c for c in ("set", "draw", "which") if c in g), None)
state = next(c for c in ("settled", "state") if c in g); rng = g["range"].astype(float) if "range" in g else pd.Series(1.0, index=g.index); o["settled"] = o.game.map(g[state]).map(lambda v: str(v) in ("1", "1.0", "True", "settled")); o["range"] = o.game.map(rng)
if setcol: miss = set(o.game) - set(g.index); assert not miss, sorted(miss)[:3]; o = o[o.game.map(g[setcol]).astype(float) == which]
for m in ("avg", "best"): o[m] = np.log((o[m] / o["range"]).clip(lower=1e-12))
P = o.groupby(["nodes", "settled", "arm", "game"])[["avg", "best"]].mean(); tick = o.groupby(["nodes", "arm"]).ticks.median()


def line(z):
    z = np.asarray(z); m, h = z.mean(), student.ppf(.95, len(z) - 1) * z.std(ddof=1) / len(z) ** .5; return m, m - h, m + h


for nodes in (1e7, 1e6):
    for settled in (False, True):
        try: base = P.loc[(nodes, settled, CALL)]
        except KeyError: continue
        print(f"\n{nodes:.0e} nodes, {'settled' if settled else 'unsettled'}: {len(base)} games, the call's clock ticks {tick[nodes, CALL]:.0f} (median)")
        for arm in sorted({a for n, s, a, _ in P.index if (n, s) == (nodes, settled)} - {CALL}):
            over = [("the call", CALL)] + ([("es+even:each", (CALL[0], "es+even:each/predict", CALL[2]))] if arm[1] == "es/predict" else [])
            for label, b in over:
                x, y = P.loc[(nodes, settled, arm)], P.loc[(nodes, settled, b)]; k = x.index.intersection(y.index)
                if len(k) < 2: continue
                (m, lo, hi), (m2, l2, h2) = line(x.avg[k] - y.avg[k]), line(x.best[k] - y.best[k]); w = "EARNS" if np.exp(m) >= 1.25 and lo > 0 else "BETTER" if np.exp(m) <= .8 and hi < 0 else "NOTHING" if np.exp(lo) >= .9 and np.exp(hi) <= 1.1 else "size"
                print(f"  {' '.join(arm):52s} over {label:13s} {np.exp(m):7.3f} ({np.exp(lo):.3f} to {np.exp(hi):.3f}) {w:8s} better of both {np.exp(m2):7.3f} ({np.exp(l2):.3f} to {np.exp(h2):.3f}) | {len(k)} games, worse in {(x.avg[k] > y.avg[k]).sum()}, ticks {tick[nodes, arm]:.0f}")
