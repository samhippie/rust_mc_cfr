"""Topic 79, the coordinator's own code, second part: every reading of the plan from the kept policies, and the plan's lines. Written before the first run; readers from t79_own.py and t83_own.py, nothing from t79_core.py or t79_read.py.
    python experiments/t79_recount.py known               the plan's table "Known" from stored runs, to try the code
    python experiments/t79_recount.py parts FOLDER [WORD] FOLDER/GAME-ARM.f64 and .json -> C:/.../scratchpad/b11/t79-own.csv (a row a game, arm and seed); with WORD only the files with it in their names, into a file of its own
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
    for f in sorted(x for x in glob.glob(A[2] + "/*.f64") if "noluck" not in x and (len(A) < 4 or A[3] in x)):
        game, arm = re.match(r"(.+?)-(t?[A-Z].*)$", Path(f).stem).groups(); g = T.Game(games[game]); s = policies(g, f[:-4]); P = policies(g, f"{A[2]}/{game}-P"); pull = {"S1": .1, "S2": .25}.get(arm.lstrip("t")[:2], .045)
        for seed in sorted({k[1] for k in s}): rows.append(dict(game=game, family="dice" if "dice" in game else "cards", arm=arm, seed=seed, **one(g, s, seed, pull, P.get(("avg", seed, 1000)))))
    pd.DataFrame(rows).to_csv(OUT if len(A) < 4 else OUT.with_name(f"t79-own-part-{A[3]}.csv"), index=False); print(len(rows), "runs")
if A[1:2] == ["lines"]:
    d = pd.read_csv(OUT); x = d.groupby(["family", "game", "arm"]).mean(numeric_only=True); print(d.groupby(["family", "arm"]).mean(numeric_only=True).round(4).to_string()); e = np.log(x.error.unstack("arm")); f = e.index.get_level_values("family"); fam = e.groupby("family").mean(); S = {k: min((a for a in ("S1", "S2") if a in fam and np.isfinite(fam.loc[k, a])), key=lambda a: fam.loc[k, a]) for k in fam.index}; better = np.array([e.loc[i, S[i[0]]] for i in e.index]); print("the better S that ran:", S)
    for k in fam.index:                                                     # amendment 10 and its answer: does the family's second pull have to run?
        if "F" in fam: r = np.exp(fam.loc[k, "F"] - fam.loc[k, S[k]]); print(f"  {k}: F over {S[k]} {r:.2f}" + (", at most 0.75: the other pull must run" if r <= .75 else ""))
    for arm in e.columns:
        if arm == "P" or arm.startswith("t") or e[arm].isna().any(): continue
        m = np.exp(band(e[arm] - e.P)); r = np.exp(band(e[arm] - better)); each = d.pivot_table(index=["game", "seed"], columns="arm", values="error"); harm = int((each[arm] > 2 * each.P).sum()); a = x.asked.unstack("arm"); sh = x.sunk.unstack("arm").sum() / a.sum(); ap = x.against_P.unstack("arm").groupby("family").mean(); loss, lossS = -ap[arm].mean(), -np.mean([ap.loc[k, S[k]] for k in ap.index])
        print(f"{arm:12s} over P {m[0]:.2f} ({m[1]:.2f} to {m[2]:.2f}) {'HELPS' if m[0] <= .6 else 'no'}{'' if m[2] < 1 else ' (band reaches 1)'} | over the better S {r[0]:.2f} ({r[1]:.2f} to {r[2]:.2f}) {'LEVEL' if r[0] <= 1.33 else 'no'} | loses to P {loss:.4f}, the better S {lossS:.4f}: {'CHEAPER' if lossS >= .0005 and loss <= lossS / 2 else 'nothing to save' if lossS < .0005 else 'no'} | harm {harm} of {len(each)} | asked {a[arm].sum() / a.P.sum():.2f} of P's, less in {int((a[arm] < a.P).sum())} of {len(a)}; sunk when asked {sh[arm]:.2f}, P {sh.P:.2f}")
if A[1:2] == ["back"]:
    # way back "as in the gate", in the main runs: per game (both seeds), mean of the family's games and pooled, against 0.5 and twice P's; dice decide where the families differ. Only the arms named after `back`, if any
    d = pd.read_csv(OUT); d = d[d.arm.isin(A[2:])] if A[2:] else d; x = d.groupby(["family", "arm", "game"])[["asked", "sunk", "back", "still"]].sum(); x["rate"] = x.back / (x.back + x.still); y = x.groupby(["family", "arm"])[["asked", "sunk", "back", "still"]].sum(); y["mean of games"] = x.rate.groupby(["family", "arm"]).mean(); y["pooled"] = y.back / (y.back + y.still)
    y["word"] = [("-" if a == "P" else (lambda v: "way back" if all(v) else "none" if not any(v) else "no verdict")([y.loc[(f, a), c] >= .5 and y.loc[(f, a), c] >= 2 * y.loc[(f, "P"), c] for c in ("mean of games", "pooled")])) for f, a in y.index]; y["sunk when asked"] = y.sunk / y.asked; print(y.round(2).to_string())
if A[1:2] == ["gate"]:
    # a stuck move at the start: ten visits a pass, 0.08 ahead, under a tenth of its rest (at 0.045, from the play itself). Back after 100 more passes: a tenth of its rest (the arm's usual pull, the reference in force) or more, and not worse
    rows = []; games = {Path(f).stem: f for d in ("t79/games", "t79/trees", "t61/games", "t69/games", "t72/games") for f in glob.glob(str(H / d / "*.json"))}
    for f in sorted(x for x in glob.glob(A[2] + "/*.f64") if "noluck" not in x):
        game, arm = re.match(r"(.+?)-(t?[A-Z].*)$", Path(f).stem).groups(); g = T.Game(games[game]); s = policies(g, f[:-4]); pull = {"S1": .1, "S2": .25}.get(arm, .045)
        for seed in (1, 2):
            q0 = s["last", seed, 0]; n, per, l = g.look(q0); stuck = g.two[:, None] & (n >= 10)[:, None] & (l > .08) & (q0 < T.rest(g, q0, per, .045) / 10); r = dict(family="dice" if "dice" in game else "cards", game=game, arm=arm, seed=seed, stuck=int(stuck.sum()), under_floor=int((stuck & (q0 < 1e-12)).sum()))
            for t in (100, 200):
                q = s["last", seed, t]; _, per, l = g.look(q); b = stuck & (q >= T.rest(g, s["last", seed, t - 100], per, pull) / 10) & (l > 0); r |= {f"back{t}": int(b.sum()), f"still{t}": int((stuck & ~b & (l > .08)).sum()), f"error{t}": O.best(g, q)}
            rows.append(r | dict(error0=O.best(g, q0)))
    d = pd.DataFrame(rows); d.to_csv(OUT.with_name("t79-own-gate.csv"), index=False); x = d.groupby(["family", "arm", "game"]).sum(numeric_only=True)
    for t in (100, 200):
        x["rate"] = x[f"back{t}"] / (x[f"back{t}"] + x[f"still{t}"]); m = x.rate.groupby(["family", "arm"]).mean(); y = x.groupby(["family", "arm"])[[f"back{t}", f"still{t}", "stuck"]].sum(); y["pooled"] = y[f"back{t}"] / (y[f"back{t}"] + y[f"still{t}"]); y["mean of games"] = m; y["by game"] = [np.round(x.rate.loc[k].values, 2).tolist() for k in y.index]
        for k in y.index: p = (k[0], "P"); y.loc[k, "word"] = "-" if k[1] == "P" else " / ".join("way back" if y.loc[k, c] >= .5 and y.loc[k, c] >= 2 * y.loc[p, c] else "no" for c in ("mean of games", "pooled"))
        print(f"after {t} passes"); print(y.round(2).to_string())
    e = d.groupby(["family", "arm"])[["error0", "error100", "error200"]].mean(); print(e.round(3).to_string())
