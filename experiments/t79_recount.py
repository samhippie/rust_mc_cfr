"""Topic 79, the coordinator's own code, second part: every reading of the plan from the kept policies, and the plan's lines. Written before the first run; readers from t79_own.py and t83_own.py, nothing from t79_core.py or t79_read.py.
    python experiments/t79_recount.py known               the plan's table "Known" from stored runs, to try the code
    python experiments/t79_recount.py parts FOLDER        FOLDER/GAME-ARM.f64 and .json -> C:/.../scratchpad/b11/t79-own.csv (a row a game, arm and seed)
    python experiments/t79_recount.py lines               the words from that file
    python experiments/t79_recount.py gate FOLDER         back / (back + still stuck) after 100 and 200 passes from the stored start"""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import t83_own as O
T = O.T; H = T.H; OUT = Path("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b11/t79-own.csv"); A = sys.argv[:] if len(sys.argv) > 1 and sys.argv[1] else ["", *O.ARGS]


def value(g, a, b):
    """seat 0's payoff a game when it plays a and seat 1 plays b"""
    f = [np.append(x.ravel(), 1.0)[g.path[p]].prod(1) for p, x in enumerate((a, b))]; return (g.c * g.u * f[0] * f[1]).sum()


win = lambda g, a, b: (value(g, a, b) - value(g, b, a)) / 2                  # a against b, mean of both seats


def jump(g, q, lead, bar=.08): l = np.where(g.ok, lead, -np.inf); b = l.argmax(1); go = g.two & (l.max(1) > bar); a = q.copy(); a[go] = 0; a[go, b[go]] = 1; return a


def policies(g, stem):
    m = json.load(open(f"{stem}.json"))["index"]; x = np.fromfile(f"{stem}.f64").reshape(len(m), -1, g.n, g.A)[:, 0]; return {("avg" if "avg" in k else "last", int(k[-2]), int(k[-1])): np.where(g.ok, q, 0) for k, q in zip(m, x)}


def one(g, s, seed, pull, foe=None):
    """all readings of one run. asked: from 0.15 worse to 0.08 better in 100 passes at a place with 10 visits a pass; sunk: under 0.1% then; back: a tenth of its rest 100 passes later, and still not worse"""
    last = {t: q for (w, r, t), q in s.items() if w == "last" and r == seed}; avg = {t: q for (w, r, t), q in s.items() if w == "avg" and r == seed}; end = max(last); two = g.two[:, None]; L = {t: g.look(last[t]) for t in range(100, end + 1, 100)}; asked = sunk = deep = back = still = 0; at = []
    for t in range(200, end + 1, 100):
        n, per, a = L[t]; ask = two & (n >= 10)[:, None] & (L[t - 100][2] <= -.15) & (a >= .08); low = ask & (last[t] < 1e-3); asked += ask.sum(); sunk += low.sum(); deep += (ask & (last[t] < 1e-4)).sum(); at += list(last[t][ask])
        if t < end: per2, c = L[t + 100][1:]; b = low & (last[t + 100] >= T.rest(g, last[t], per2, pull) / 10) & (c > 0); back += b.sum(); still += (low & ~b & (c > .08)).sum()
    use = avg or last; e = [O.best(g, use[t]) for t in (800, 900, 1000)]; q = use[end]; n, per, a = g.look(q); poor = np.where(g.ok, a, 0) < -.1
    out = dict(error=float(np.mean(e)), median_error=float(np.median(e)), asked=int(asked), sunk=int(sunk), sunk4=int(deep), stands=float(np.median(at)) if at else np.nan, back=int(back), still=int(still), ahead=win(g, jump(g, q, a), q), poor=float((n[g.two, None] * np.where(poor, q, 0)[g.two]).sum() / n[g.two].sum()))
    if foe is not None: out["against_P"] = win(g, q, foe)
    return out


def band(x): x = np.asarray(x, float); h = 1.895 * x.std(ddof=1) / len(x) ** .5 if len(x) == 8 else np.nan; return x.mean(), x.mean() - h, x.mean() + h


if A[1:2] == ["known"]:
    for name, files, pull in T.SETS if hasattr(T, "SETS") else []: pass
    dice = [(H / "t72/games" / (Path(f).name[:-9] + ".json"), f[:-5]) for f in sorted(glob.glob(str(H / "t72/parts/liars_dice_4*-net.json")))]; sd = lambda f: Path(f).stem.split("_")[2]
    for name, files, pull, foes in (("dice, PPO", dice, .045, None), ("dice, pull 0.25", [(p, str(H / "f8/parts" / Path(s).name[:-4]) + "-S-net") for p, s in dice], .25, dice), ("dice, table", [(p, s[:-4] + "-table") for p, s in dice], .045, dice)):
        R = []
        for i, (path, stem) in enumerate(files):
            if not Path(stem + ".json").exists(): continue
            g = T.Game(path); s = policies(g, stem); P = policies(g, foes[i][1]) if foes else None
            for seed in sorted({k[1] for k in s}): R.append(one(g, s, seed, pull, None if P is None else P.get(("avg", seed, 1000), P.get(("last", seed, 1000)))))
        print(name, len(R), pd.DataFrame(R).mean().round(4).to_dict(), flush=True)
if A[1:2] == ["parts"]:
    rows = []; games = {Path(f).stem: f for d in ("t79/games", "t79/trees", "t61/games", "t69/games") for f in glob.glob(str(H / d / "*.json"))}
    for f in sorted(glob.glob(A[2] + "/*.f64")):
        game, arm = re.match(r"(.+?)-(t?[A-Z].*)$", Path(f).stem).groups(); g = T.Game(games[game]); s = policies(g, f[:-4]); P = policies(g, f"{A[2]}/{game}-P"); pull = {"S1": .1, "S2": .25}.get(arm.lstrip("t")[:2], .045)
        for seed in sorted({k[1] for k in s}): rows.append(dict(game=game, family="dice" if "dice" in game else "cards", arm=arm, seed=seed, **one(g, s, seed, pull, P.get(("avg", seed, 1000)))))
    pd.DataFrame(rows).to_csv(OUT, index=False); print(len(rows), "runs")
if A[1:2] == ["lines"]:
    d = pd.read_csv(OUT); x = d.groupby(["family", "game", "arm"]).mean(numeric_only=True); print(d.groupby(["family", "arm"]).mean(numeric_only=True).round(4).to_string()); e = np.log(x.error.unstack("arm")); f = e.index.get_level_values("family"); fam = e.groupby("family").mean(); S = {k: min((a for a in ("S1", "S2") if a in fam and np.isfinite(fam.loc[k, a])), key=lambda a: fam.loc[k, a]) for k in fam.index}; better = np.array([e.loc[i, S[i[0]]] for i in e.index]); print("the better S that ran:", S)
    for k in fam.index:                                                     # amendment 10 and its answer: does the family's second pull have to run?
        if "F" in fam: r = np.exp(fam.loc[k, "F"] - fam.loc[k, S[k]]); print(f"  {k}: F over {S[k]} {r:.2f}" + (", at most 0.75: the other pull must run" if r <= .75 else ""))
    for arm in e.columns:
        if arm == "P" or arm.startswith("t") or e[arm].isna().any(): continue
        m = np.exp(band(e[arm] - e.P)); r = np.exp(band(e[arm] - better)); each = d.pivot_table(index=["game", "seed"], columns="arm", values="error"); harm = int((each[arm] > 2 * each.P).sum()); a = x.asked.unstack("arm"); sh = x.sunk.unstack("arm").sum() / a.sum(); ap = x.against_P.unstack("arm").groupby("family").mean(); loss, lossS = -ap[arm].mean(), -np.mean([ap.loc[k, S[k]] for k in ap.index])
        print(f"{arm:12s} over P {m[0]:.2f} ({m[1]:.2f} to {m[2]:.2f}) {'HELPS' if m[0] <= .6 and m[2] < 1 else 'no'} | over the better S {r[0]:.2f} ({r[1]:.2f} to {r[2]:.2f}) {'LEVEL' if r[0] <= 1.33 else 'no'} | loses to P {loss:.4f}, the better S {lossS:.4f}: {'CHEAPER' if lossS >= .0005 and loss <= lossS / 2 else 'nothing to save' if lossS < .0005 else 'no'} | harm {harm} of {len(each)} | asked {a[arm].sum() / a.P.sum():.2f} of P's, less in {int((a[arm] < a.P).sum())} of {len(a)}; sunk when asked {sh[arm]:.2f}, P {sh.P:.2f}")
if A[1:2] == ["gate"]:
    print("see the folder's index first:", [Path(f).name for f in glob.glob(A[2] + "/*")][:20])
