"""Follow-up F15 of batch 11, the coordinator's reading by amendment 2, written before the first run. Readings from t79_recount.py's functions; an arm is known by its settings, not by its file's name.
    python experiments/b11_f15_recount.py FOLDER       FOLDER/parts and FOLDER/games
    python experiments/b11_f15_recount.py try          topic 79's stored P, S1 and K, seed 1, on its eight games: K over P (known: 0.26 of both seeds of P) and S over P
Value of a run: whole error, averaged weights, mean of passes 800, 900 and 1,000; of a game: mean of its seeds' logs. Band: 90%, t over the games."""
import sys
ASKED, sys.argv = sys.argv[1:], sys.argv[:1]
import json
from pathlib import Path
import numpy as np, pandas as pd
import t79_recount as R
TRY = ASKED[0] == "try"; T95 = {4: 2.353, 8: 1.895}; ARMS = {(.045, .001, 1, 0): "P", (.045, .003, 1, 0): "R", (.045, .003, 0, 4): "K", (.1, .001, 1, 0): "S", (.1, .003, 1, 0): "RS", (.1, .003, 0, 4): "KS"}
SAME = dict(end=.1, share=.05, games=49880, noise=1, every=100, avg=.99, avg_from=200, table=0); SEEDS = dict(P=1, R=1, K=1, S=2, RS=2, KS=2)
FILES = [f for p in (["t79/parts/*-P.json", "t79/parts/*-S1.json", "t79/split/*-K.json"] if TRY else []) for f in R.H.glob(p)] if TRY else sorted((Path(ASKED[0]) / "parts").glob("*.json"))
where = {f.stem: f for d in ([R.H / "t79/games", R.H / "t79/trees", R.H / "t61/games", R.H / "t69/games"] if TRY else [Path(ASKED[0]) / "games"]) for f in d.glob("*.json")}


def arm_of(s):
    assert all(s[k] == v for k, v in SAME.items()) and not s.get("turned") and not s.get("own") and s.get("tries") is None, s
    return ARMS[s["alpha"], s["rate"], int(bool(s.get("clip", .2))), s.get("brake") or 0]


rows, G, foes, jobs = [], {}, {}, []
for f in FILES:
    m = json.loads(f.read_text()); name = f.stem.rsplit("-", 1)[0]; arm = arm_of(m["settings"]); assert m["passes"] == 1000 and not m.get("stop"), f
    if name not in G: G[name] = R.T.Game(where[name])
    s = R.policies(G[name], str(f.with_suffix(""))); jobs.append((name, arm, s))
    if arm == "P": foes[name] = s["avg", 1, 1000]
for name, arm, s in jobs:
    for seed in sorted({k[1] for k in s}):
        if TRY and seed == 2: continue
        s_ = {k: q for k, q in s.items() if k[2] % 100 == 0}; rows.append(dict(game=name, family="dice" if "dice" in name else "cards", arm=arm, seed=seed, **R.one(G[name], s_, seed, .1 if arm.endswith("S") else .045, foes[name]), last=float(np.mean([R.O.best(G[name], s["last", seed, t]) for t in (800, 900, 1000)]))))
d = pd.DataFrame(rows); d.to_csv(R.OUT.with_name("f15-own" + ("-try" if TRY else "") + ".csv"), index=False)
if not TRY: n = d.groupby(["game", "arm"]).size().unstack("arm"); assert len(n) == 8 and all((n[a] == k).all() for a, k in SEEDS.items()), n


def band(x):
    x = np.asarray(x, float); h = T95[len(x)] * x.std(ddof=1) / len(x) ** .5; return np.exp([x.mean(), x.mean() - h, x.mean() + h])


text = lambda m: f"{m[0]:.3f} ({m[1]:.2f} to {m[2]:.2f})"
for value in ("error", "last"):
    e = np.log(d[value]).groupby([d.family, d.game, d.arm]).mean().unstack("arm"); arms = [a for a in ("P", "R", "K", "S", "RS", "KS") if a in e]; print(f"\n{'AVERAGED WEIGHTS (the lines)' if value == 'error' else 'latest weights, beside'}: whole error"); print(np.exp(e[arms]).round(4).to_string())
    for a, b, low, high, yes, no in (("KS", "RS", .8, .9, "THE BRAKE GOES ON THE LIST", "the brake leaves the list"), ("RS", "S", .8, .9, "THE RATE GOES ON THE LIST, beside a stronger pull", "the rate helps only where practice is thin"), ("K", "R", .75, .9, "old line: the brake does it", "old line: the brake leaves"),
                                     ("R", "P", .6, 9, "old line: the rate does it", ""), ("KS", "S", .75, .9, "old line: worth a branch", "old line: the brake leaves"), ("S", "P", 0, 9, "", ""), ("K", "P", 0, 9, "", "")):
        if a in e and b in e:
            z = e[a] - e[b]; m = band(z); word = yes if m[0] <= low and m[2] < 1 else no if m[0] >= high else "size only"
            both = np.log(d.pivot_table(index=["game", "seed"], columns="arm", values=value))[[a, b]].dropna(); print(f"  {a:2s} over {b:2s} {text(m)}  {word if value == 'error' and low else ''} | cards {text(band(z['cards']))}, dice {text(band(z['dice']))} | lower in {int((z < 0).sum())} of {len(z)} games, {int((both[a] < both[b]).sum())} of {len(both)} runs, same seed")
print("\nbeside, a run:"); print(d.groupby(["family", "arm"])[["asked", "sunk", "back", "still", "ahead", "poor", "against_P"]].mean().round(4).to_string())
s = d.pivot_table(index=["game", "arm"], columns="seed", values="error")
if 2 in s: x = np.log(s[1] / s[2]).dropna(); print("\ntwo seeds, standard deviation of a run's log:", (x.groupby("arm").std() / 2 ** .5).round(2).to_dict())
