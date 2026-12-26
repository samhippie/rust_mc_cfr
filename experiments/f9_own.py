"""Follow-up F9, the coordinator's own recount from the raw files alone (F:/.../f9/time/*.json, runs/*/*.csv). Written after F9's report was read, so it checks the arithmetic, not the choice of lines. Shares no code with f9_runs.py or
f9_recount.py. Prints only. Beside the counted reading of full passes (the last whole pass that fits) it reads them at the very time, by a straight line in the log error between the two passes round it."""
import glob, json, re
from pathlib import Path
import numpy as np, pandas as pd

F = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f9")
runs = {}
for f in [*F.glob("runs/*/*.csv"), *F.glob("beside/**/*.csv")]:
    key, way = f.stem.rsplit("_", 1); runs.setdefault((re.sub(r"_.*", "", key), way), []).append(pd.read_csv(f, comment="#"))
runs = {k: pd.concat(v).drop_duplicates(["seed", "steps"]).sort_values(["seed", "steps"]) for k, v in runs.items()}


def ns(tree, way, t):
    """Median seconds a node of the long runs at T3 or T10"""
    v = [r[(3, 10).index(t)] for p in (0, 1) for r in json.loads((F / "time" / f"{tree}_{way}_l{p}.json").read_text())]
    return float(np.median([s / n for n, _, s in v]))


rows = []
for key in sorted({k for k, _ in runs}):
    long = key.startswith("hidden"); tree = "hidden-8" if long else key; nodes = 524285 if long else (333063 if "ranks=7" in key else 511203)
    assert abs(runs[key, "half"].touches.iloc[0] / runs[key, "half"].steps.iloc[0] / nodes / 2 - 1) < 1e-4, key
    for t in (3, 10):
        time = t * nodes * ns(tree, "one", t); n = {w: time / ns(tree, w, t) for w in ("one", "every", "half")}; h = runs[key, "half"].set_index("steps").nash_conv; fit = n["half"] / nodes / 2
        r = dict(key=key, long=long, t=t, fit=fit, counted=np.log(h[int(fit)]))
        a, b = h.get(int(fit), np.nan), h.get(int(fit) + 1, np.nan); r["very"] = np.log(a) + (fit - int(fit)) * (np.log(b) - np.log(a))
        for w in ("one", "every"):
            d = runs[key, w]; y = [np.log(x[x.touches >= n[w] - 1e-6].nash_conv.iloc[0]) for _, x in d.groupby("seed")]; assert len(y) == 4; r[w] = np.mean(y)
        rows.append(r)
d = pd.DataFrame(rows); d["over"] = d.every - d.counted; d["over_very"] = d.every - d.very
for name, x in d.groupby("long"):
    g = x.groupby("key").over.mean(); print("long and cheap" if name else "short and dear", f"counted {np.exp(x.over.mean()):.4f}, sampling ahead in {(g < 0).sum()} of {len(g)}; T3 {np.exp(x[x.t == 3].over.mean()):.3f}, T10 {np.exp(x[x.t == 10].over.mean()):.3f}; "
          f"full passes at the very time {np.exp(x.over_very.mean()):.4f} ({x.over_very.notna().sum()} of {len(x)} readings have both passes); passes that fit " + ", ".join(f"T{t}: {v.min():.2f} to {v.max():.2f}" for t, v in x.groupby("t").fit)
          + f"; one path over full {np.exp((x.one - x.counted).mean()):.2f}")
