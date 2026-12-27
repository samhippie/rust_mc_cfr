"""Topic 79, amendment 16: which part of B does it? The coordinator's own reading, written before the first run of K or V; readings from t79_recount.py's functions, nothing from the helper's readers.
    python experiments/t79_split_recount.py FOLDER [ARM ...]      FOLDER/GAME-ARM.f64 and .json of the parts (K and V if none are named). P and B from t79/parts, both seeds
    python experiments/t79_split_recount.py try                   the same reading with seed 1 of arms already read, B and F, in the parts' place
Value of a game: mean over its seeds of the log of the whole error (averaged weights, passes 800 to 1,000)."""
import sys
ASKED = sys.argv[1:]; sys.argv = sys.argv[:1]
import json
from pathlib import Path
import numpy as np, pandas as pd
import t79_recount as R
MAIN = R.H / "t79/parts"; TRY = ASKED[:1] == ["try"]; FOLDER = MAIN if TRY else Path(ASKED[0]); ARMS = ["B-0.003-4", "F-0.045"] if TRY else ASKED[1:] or ["K", "V"]
FRESH = ["13341", "42085", "72887", "87218", "15229", "22953", "41059", "61431"]; T95 = {4: 2.353, 8: 1.895}


def runs(folder, game, arm, seeds, pull=.045):
    g, stem = GAMES[game], next(folder.glob(f"*_{game}*-{arm}.f64")).with_suffix(""); s = R.policies(g, str(stem))
    return {r: R.one(g, s, r, pull, FOE[game]["avg", r, 1000] if game in FOE else None) for r in seeds}, s


paths = {k: next(p for d in ("t79/games", "t79/trees", "t61/games", "t69/games") for p in (R.H / d).glob(f"*_{k}*.json")) for k in FRESH}
GAMES = {k: R.T.Game(p) for k, p in paths.items()}; FOE = {}; rows = []
for k in FRESH:
    p, s = runs(MAIN, k, "P", (1, 2)); FOE[k] = s
    for name, folder, arm, seeds in [("P", MAIN, "P", (1, 2)), ("B", MAIN, "B-0.003-4", (1, 2))] + [(a if not TRY else a[0] + ", seed 1", FOLDER, a, (1,)) for a in ARMS]:
        rows += [dict(game=k, family="dice" if k in FRESH[:4] else "cards", arm=name, seed=r, **x) for r, x in runs(folder, k, arm, seeds)[0].items()]
d = pd.DataFrame(rows); d["log"] = np.log(d.error); e = d.groupby(["family", "game", "arm"]).log.mean().unstack("arm")


def band(x):
    x = np.asarray(x, float); h = T95[len(x)] * x.std(ddof=1) / len(x) ** .5; m = np.exp([x.mean(), x.mean() - h, x.mean() + h]); return m[0], f"{m[0]:.2f} ({m[1]:.2f} to {m[2]:.2f})"


parts = [a for a in e.columns if a not in ("P", "B")]; lost = -d.groupby(["family", "arm"]).against_P.mean().unstack("arm").mean(); word = {}
print(d.pivot_table(index=["family", "game"], columns=["arm", "seed"], values="error").round(4).to_string())
for a in ["B", *parts]:
    r, text = band(e[a] - e.P); word[a] = r <= .6
    print(f"{a}: over P {text}, cards {band((e[a] - e.P)['cards'])[1]}, dice {band((e[a] - e.P)['dice'])[1]} | {'DOES IT' if r <= .6 else 'no'} | loses to P's networks {lost[a]:.4f}: {'SOFTER' if lost[a] >= .0005 else 'not softer'}")
if len(parts) == 2:
    a, b = parts; both = np.exp((e[a] - e.P).mean() + (e[b] - e.P).mean()); print(f"{a} over {b} {band(e[a] - e[b])[1]} | the two parts' logs add up to {both:.2f} of P, B is {np.exp((e.B - e.P).mean()):.2f}")
    print("says:", {(1, 0): f"{a} alone does it", (0, 1): f"{b} alone does it", (1, 1): "either is enough", (0, 0): "no part alone"}[word[a], word[b]])
x = d.groupby(["family", "arm"])[["asked", "sunk", "back", "still", "ahead", "poor"]].mean(); print(x.round(4).to_string())
d.to_csv(R.OUT.with_name("t79-split-own" + ("-try" if TRY else "") + ".csv"), index=False)
