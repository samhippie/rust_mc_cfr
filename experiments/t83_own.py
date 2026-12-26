"""Topic 83, the coordinator's own code: the update written anew from the plan's words on the reader of t79_own.py (worths by differences, ending by ending). No line of t83_core.py is used.
    python experiments/t83_own.py read [FOLDER]      from the plays the runs kept: whole errors and drifts again, then the plan's ratios, words and checks beside the reader's
    python experiments/t83_own.py rerun GAME ...     run 1's six arms of these games (part of the name) from even play once more, own update: the averaged play's whole error beside the stored one"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.argv, ARGS = sys.argv[:1] + [""], sys.argv[1:]
_print = print
if True:                                                                    # t79_own.py does its counting when it is loaded; only its reader is wanted here
    import types; src = open(Path(__file__).with_name("t79_own.py"), encoding="utf-8").read().split("\nJ = lambda")[0]; T = types.ModuleType("reader"); T.__dict__["__file__"] = __file__; exec(compile(src, "t79_own.py", "exec"), T.__dict__)
HOME, R = T.H / "t83", Path(__file__).parent.parent / "results"; PULL = .045; T90 = {8: 1.860, 5: 2.015, 10: 1.812, 2: 2.920}


def best(g, q):
    """the whole error: what both best answers win, added, working back from each seat's last choices"""
    f = np.append(q.ravel(), 1.0); reach = f[g.path].prod(2); total = 0
    for p in (0, 1):
        pay = g.c * reach[1 - p] * (g.u if p == 0 else -g.u); full = g.n * g.A; W = np.zeros(full + 1); D = g.path.shape[2]; n = (g.path[p] < full).sum(1); lastone = np.where(n > 0, g.path[p][np.arange(len(n)), np.maximum(n - 1, 0)], full); np.add.at(W, lastone, pay)
        level, up = np.full(g.n, -1), np.full(g.n, full)
        for d in range(D):
            x = g.path[p, :, d]; on = x < full; level[x[on] // g.A] = d
            if d: up[x[on] // g.A] = g.path[p, on, d - 1]
        for d in range(D - 1, -1, -1):
            here = np.nonzero((level == d) & (g.p == p))[0]; top = np.where(g.ok[here], W[:-1].reshape(g.n, g.A)[here], -np.inf).max(1); np.add.at(W, up[here], top)
        total += W[full]
    return total


def soft(g, z): z = np.where(g.ok, z, -np.inf); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))


def plan(g, q):
    """each place's own reach by its own earlier moves"""
    r = np.ones(g.n); f = np.append(q.ravel(), 1.0)
    for p in (0, 1):
        for d in range(1, g.path.shape[2]): x = g.path[p, :, d]; on = x < g.n * g.A; r[x[on] // g.A] = f[g.path[p, on, :d]].prod(1)
    return r


def teach(g, way, step, hold, passes, start, even=.05):
    """-> averaged play by reach over the passes from `start` on (after that many passes), last play"""
    L = soft(g, np.zeros((g.n, g.A))); ref = np.log(np.where(g.ok, (1 - even) * np.exp(L) + even * g.even, 1)); S, W, held = np.zeros((g.n, g.A)), np.zeros(g.n), []; seat = [(g.p == p)[:, None] for p in (0, 1)]
    for t in range(1, passes + 1):
        for who in ([seat[0], seat[1]] if way == "in turn" else [seat[0] | seat[1]]): per = g.look(np.exp(L))[1]; L = np.where(who, soft(g, (np.where(g.ok, L, 0) + step * PULL * ref + step * per) / (1 + step * PULL)), L)
        held.append(np.where(g.ok, L, 0)); q = np.exp(L)
        if t % hold == 0: m = np.exp(soft(g, np.mean(held, 0))) if way == "mean" else q; ref, held = np.log(np.where(g.ok, (1 - even) * m + even * g.even, 1)), []
        if t > start: r = plan(g, q); S += r[:, None] * q; W += r
    return np.where(W[:, None] > 0, S / np.maximum(W, 1e-300)[:, None], g.even), np.exp(L)


def drift(g, rest, x):
    n, a, _ = g.look(rest); b = g.look(x)[1]; d = b - a; d = d - (d * rest).sum(1, keepdims=True); return np.sqrt((n[:, None] / T.GAMES * rest * d ** 2).sum())


def stored(stem, g):
    m = json.load(open(f"{stem}.json"))["index"]; return dict(zip(map(tuple, m), np.where(g.ok, np.fromfile(f"{stem}.f64").reshape(len(m), g.n, g.A), 0)))


def word(r):
    l = np.log(r); h = T90[len(l) - 1] * l.std(ddof=1) / len(l) ** .5; m, lo, hi = np.exp([l.mean(), l.mean() - h, l.mean() + h]); return f"{m:.3f} ({lo:.2f} to {hi:.2f}) {'much' if m <= .7 and hi < 1 else 'a little' if hi < 1 else 'not shown'}"


name = lambda game: game.replace("liars-dice", "liars_dice")


if ARGS[:1] == ["read"]:
    folder = Path(ARGS[1]) if len(ARGS) > 1 else HOME; csv = (lambda k: folder / f"{k}.csv") if len(ARGS) > 1 else (lambda k: R / f"t83-{k}.csv"); e, d = pd.read_csv(csv("even")), pd.read_csv(csv("drift")); where = {}
    for f in sorted((folder / "runs").glob("*.json")): where[json.load(open(f))["game"], f.stem.rsplit("-", 1)[1]] = str(f)[:-5]
    paths = {json.load(open(p))["game"]: p for p in [*(HOME / "games").glob("*.json"), *(T.H / "t72/games").glob("*.json"), *(T.H / "f5/games").glob("*.json")]}; E, off, offd = {}, 0, 0; out = []
    for (game, run), stem in where.items():
        g = T.Game(paths[game]); s = stored(stem, g)
        if run == "even":
            for k, q in s.items():
                if k[2] == "average":
                    E[game, k[0], float(k[1])] = v = best(g, q); mine = e[(e.game == game) & (e.way == k[0]) & (e.planned == float(k[1]))].average.iloc[0]; off = max(off, abs(v / mine - 1))
        else:
            rest = stored(paths and str(folder / "rest" / Path(stem).name.rsplit("-", 1)[0]), g); point = {k[1]: q for k, q in rest.items() if k[3] == "play"}
            for k, q in s.items():
                if k[5] == "end": r = drift(g, point[k[3]], q) / drift(g, point[k[3]], s[k[:5] + ("start",)]); row = d[(d.run == k[0]) & (d.game == game) & (d.way == k[1]) & (d.planned == float(k[2])) & (d.even == k[3]) & (d.start == k[4])].iloc[0]; offd = max(offd, abs(r / row.ratio - 1)); out.append((k[0], game, k[1], float(k[2]), k[3], r))
    print(f"whole errors against the reader's file: off by {off:.1e} at most, drifts {offd:.1e}")
    games = sorted({k[0] for k in E}); ln = lambda a, b, who=games: np.array([E[(z, *a)] / E[(z, *b)] for z in who]); arms = {"turns 0.4": (("in turn", .4), ("at once", .4)), "turns 4": (("in turn", 4.), ("at once", 4.)), "mean 0.4": (("mean", .4), ("at once", .4)), "once 1.6 over 0.4": (("at once", 1.6), ("at once", .4)), "beside: once 1.6 over turns 0.4": (("at once", 1.6), ("in turn", .4)), "beside: turns 4 over turns 0.4": (("in turn", 4.), ("in turn", .4))}
    for k, (a, b) in arms.items(): r = ln(a, b); print(f"{k:32s} {word(r)} | games {np.round(r, 2)}" + ("" if len(games) < 9 else " | without dice " + word(ln(a, b, [z for z in games if "dice" not in z]))))
    D = pd.DataFrame(out, columns=["run", "game", "way", "f", "even", "r"]); D = D.groupby(["run", "way", "even", "f", "game"]).r.apply(lambda x: np.exp(np.log(x).mean())).unstack(); print(D.round(2).to_string())
    for run, way, even, f, up, line in ((2, "at once", 0, .4, 1, 2), (2, "at once", 0, 1.6, 0, 1), (2, "in turn", 0, .15, 0, 1.1), (2, "in turn", 0, .4, 0, 1.1), (2, "mean", 0, .4, 1, 2), (2, "mean", 0, .8, 0, 1), (3, "at once", 0, .4, 1, 1), (3, "at once", .05, .4, 0, .9)): x = D.loc[(run, way, even, f)].dropna(); print(f"run {run}, {way}, {f} b, even {even}: {'above' if up else 'below'} {line} in {int(((x > line) if up else (x < line)).sum())} of {len(x)}")
if ARGS[:1] == ["rerun"]:
    e = pd.read_csv(R / "t83-even.csv" if not ARGS[1].startswith("rehearsal") else HOME / "rehearsal/even.csv"); paths = {json.load(open(p))["game"]: p for p in [*(HOME / "games").glob("*.json"), *(T.H / "t72/games").glob("*.json"), *(T.H / "f5/games").glob("*.json")]}
    for z in sorted(set(e.game)):
        if any(a in z for a in ARGS[1:]):
            g = T.Game(paths[z])
            for _, r in e[e.game == z].iterrows(): q, last = teach(g, r.way, r.step, int(r.hold), int(r.passes), round(r.N)); print(f"{z} {r.way:8s} {r.planned:g} b, hold {int(r.hold)}, {int(r.passes)} passes: error of the average, own run {best(g, q):.6g}, stored {r.average:.6g}", flush=True)
