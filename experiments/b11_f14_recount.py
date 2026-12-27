"""Follow-up F14 of batch 11, the coordinator's reading, written before the first new run. The scorer is t64_recount.Poker, which plays the poker by its rules and takes nothing from the learner's file but the names of the places.
    python experiments/b11_f14_recount.py FOLDER       new parts and games: FOLDER/parts, FOLDER/games; P and S on the old sizes from t64
    python experiments/b11_f14_recount.py try          the same with topic 64's stored runs alone: P over S on the three old sizes (known: 1 / 0.78)
An arm is known by its settings, not by its file's name. Value of a run: error over the payoff range, mean of passes 960, 980 and 1,000, latest weights; of a cell: mean of its two seeds' logs. Band: t over the games, 90%."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
import t64_recount as Q
ROOT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab"); OLD = ("1-1", "1-2", "2-4"); STAGE = (960, 980, 1000); T95 = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015}
ARMS = {(.045, .001, 1, 0, 0): "P", (.1, .001, 1, 0, 0): "S", (.045, .001, 1, .045, 0): "F", (.045, .003, 1, 0, 0): "R", (.1, .003, 1, 0, 0): "RS", (.045, .003, 0, 0, 4): "K", (.1, .003, 0, 0, 4): "KS"}
SAME = dict(kind="net", end=.1, noise=1, games=2000, every=100, share=.05, avg=.99, avg_from=200, width=64, touch=1, ref="own", scale="each", norm=1.0, value="shared", layers="shared", odd=0.0, last_copy=0, fall=0)


def arm_of(s):
    assert all(s.get(k) == v for k, v in SAME.items()), {k: s.get(k) for k, v in SAME.items() if s.get(k) != v}
    return ARMS[s["alpha"], s["rate"], int(s["clip"] > 0), s.get("turned") or 0, s.get("brake") or 0]


def games(folder):
    out = {}
    for f in sorted((folder / "games").glob("thin_*.json")): Q.HOME = folder; b = "-".join(f.stem.split("_")[1:3]); out[b] = Q.Poker("thin", b)
    return out


rows, G = [], {}
for folder in [ROOT / "t64"] + ([] if sys.argv[1] == "try" else [Path(sys.argv[1])]):
    G = games(folder) | G
    for f in sorted((folder / "parts").glob("thin*.json")):
        d = json.loads(f.read_text())
        if d["settings"]["kind"] != "net" or d["passes"] != 1000: continue
        arm, bets = arm_of(d["settings"]), "-".join(d["game"].split("_")[1:3]); x = np.fromfile(f.with_suffix(".f64"), "<f8").reshape(len(d["index"]), d["infosets"], d["actions"])
        assert abs(x.sum(2) - 1).max() < 1e-6 and {(w, s, t) for w in ("net", "avg") for s in (1, 2) for t in STAGE} <= {tuple(k) for k in d["index"]}, f
        for (w, s, t), q in zip(d["index"], x):
            if t in STAGE or w == "net": rows.append(dict(bets=bets, arm=arm, who=w, seed=s, t=t, error=G[bets].error(q)))
d = pd.DataFrame(rows); assert not d.duplicated(["bets", "arm", "who", "seed", "t"]).any(); d.to_csv(f"C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b11/f14-own{'-try' if sys.argv[1] == 'try' else ''}.csv", index=False)


def band(x):
    x = np.asarray(x, float); h = T95[len(x)] * x.std(ddof=1) / len(x) ** .5; m = np.exp([x.mean(), x.mean() - h, x.mean() + h]); return m, f"{m[0]:.2f} ({m[1]:.2f} to {m[2]:.2f})"


for who, name in (("net", "LATEST WEIGHTS (the lines)"), ("avg", "averaged weights, beside")):
    s = d[(d.who == who) & d.t.isin(STAGE)].groupby(["bets", "arm", "seed"]).error.mean(); e = np.log(s).groupby(["bets", "arm"]).mean().unstack("arm"); arms = [a for a in ("P", "S", "F", "R", "RS", "K", "KS") if a in e]
    print(f"\n{name}: error in % of the payoff range"); print((100 * np.exp(e[arms])).round(2).to_string()); full = e.dropna(); r = s.unstack("seed"); print(f"games with every arm: {len(full)}; two seeds of a cell differ by {np.exp(np.abs(np.log(r[1] / r[2]))).max():.2f} times at most, standard deviation of a run's log {(np.log(r[1] / r[2]) / 2 ** .5).std():.2f}")
    old, fresh = [b for b in full.index if b in OLD], [b for b in full.index if b not in OLD]; under, passed = {}, {}
    for a in [a for a in arms if a != "S"]:
        m, text = band(full[a] - full.S); under[a], passed[a] = m[0] < .9, m[0] <= .8 and m[2] < 1; word = "BEFORE the stronger pull" if m[0] <= .8 and m[2] < 1 else "no better than a stronger pull" if m[0] >= .9 else "size only"
        print(f"  {a:2s} over S {text}  {word if who == 'net' and a != 'P' else ''} | by game", (np.exp(full[a] - full.S)).round(2).to_dict(), "| " + ", ".join(f"{n} {band((full[a] - full.S)[g])[1]}" for n, g in (("old", old), ("fresh", fresh)) if len(g) > 1))
    if "K" in arms and "R" in arms: print("  K over R", band(full.K - full.R)[1], "| KS over K", band(full.KS - full.K)[1], "| R over P", band(full.R - full.P)[1])
    if who == "net" and {"KS", "RS"} <= set(arms):                          # amendment 1
        m, text = band(full.KS - full.RS); print("  KS over RS", text, "->", "KS doesn't pass, nothing to share out" if not passed["KS"] else "the RATE goes on the list, not the brake" if passed["RS"] or m[0] >= .9 else "the brake keeps its place")
    if who == "net" and {"K", "KS"} <= set(arms): print("  SAYS:", "F15 runs" if under["K"] or under["KS"] else "the brake leaves the bot's list, no F15")
c = np.log(d[d.who == "net"].set_index(["bets", "arm", "seed", "t"]).error).groupby(["arm", "t"]).mean().unstack("t"); print("\nerror by pass, latest weights, all games and seeds, %"); print((100 * np.exp(c)).round(2).to_string())
