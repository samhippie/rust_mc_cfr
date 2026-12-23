"""Topic 36: what still moves in a stuck run from iteration 20,000 on

    python experiments/t36_moves.py            -> results/t36-moves.csv.gz (flips), t36-moves-curve.csv.gz (NashConv), t36-moves.md (the tables)
    python experiments/t36_moves.py stretch    -> results/t36-moves-stretch.csv

Runs (copies 1 to 3 of the folded trees, 50,000 iterations): UCF on the Leduc game with a losing action, R/sparse on the one without it, UCF on
the signal game. As a control plain pdcfr+ on `leduc:cap=1`, copy 1, which topic 03 found cycling until 515,000 at P2's infoset 54.

flips   `lab cycle` records every iteration of a window (WIDTH iterations from each of STARTS on): per action the regret sum after the iteration and
        the strategy played in it. An action flips when its regret sum goes from 0 to positive or back. `every other`: flips in at least 90% of
        the window's iterations, a cycle of period two.
curve   `lab run`: NashConv of the last iterate and of the answer every 97 iterations from 20,000 on (an odd step, so a cycle of period two can't
        hide), with `--support` (iterations after which the last iterate's set of sequences above 1e-6 changed) and `--events` (restarts).
        Over the tree's own payoff range, as in `down`.
stretch 400 iterations from 40,000 on, every one of them scored: how NashConv of the last iterate moves from one to the next, and the shares the
        most flipping action (LOOK) is played with. `lag`: the lag of 1 to 100 with the largest autocorrelation, and `at lag`, `at 2` its values.
Infosets are numbered as in the lab's own tree. `eq`: the action's gap at `wide` (t36_traits), 0 if some equilibrium plays it, nan if its
infoset isn't reached there.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t36_games as G
import t36_runs as R
from t34_runs import LIMIT, training

RUNS = [(R.MISTAKE.format(15, 1), "UCF", k) for k in (1, 2, 3)] + [(R.LEDUC, "R/sparse", k) for k in (1, 2, 3)] + [(R.SIGNAL, "UCF", k) for k in (1, 2, 3)] + [(R.LEDUC, "pdcfr+", 1)]
STARTS, FROM, END = (20_000, 30_000, 40_000, 49_000), 20_000, 50_000
WORK = G.HOME / "moves"
JOBS = int(os.environ.get("JOBS", 6))


def width(game): return 300 if game == R.SIGNAL else 1000


def lab(*a):
    if (now := training() or 0.0) > LIMIT:
        raise SystemExit(f"training at {now:.1f} s an iteration: stopped")
    p = subprocess.run([R.LAB, *map(str, a)], capture_output=True, text=True, creationflags=G.IDLE)
    if p.returncode:
        raise RuntimeError(p.stderr[-400:])


def name(run): return f"{RUNS.index(run)}"


def saved(run):
    """The tree of a run, as a file and as arrays"""
    raw, f = R.tree(R.job(run[0], "moves", run[2])), WORK / f"{name(run)}.tree"
    raw.save(f)
    return raw, f


def gaps(game):
    """{(infoset of the file, action index): gap at `wide`, 0 for a played action}"""
    import t36_traits as T
    f, d = WORK / "gaps.tree", WORK / "gaps"
    d.mkdir(exist_ok=True)
    g = T.Tree(G.base(game).save(f), d, copied=False)
    on, plans, _ = T.settle(g)
    out = {}
    for p in (0, 1):
        a = g.side[p]
        reach, lost = g.reach(p, plans[1 - p])[a.seq_inf[1:]], g.loss(p, plans[1 - p])[1:] / G.base(game).range
        for q in np.flatnonzero(on[p][a.seq_parent[1:]]):
            k = a.seq_inf[q + 1]
            out[int(a.ids[k]), int(q + 1 - a.start[k])] = 0.0 if on[p][q + 1] else float(lost[q] / reach[q]) if reach[q] > 0 else np.nan
    f.unlink()
    return out


def window(job):
    """One window's flips: a row for every action that flips, and one for the window"""
    run, start = job
    raw, tree = G.base(run[0]), WORK / f"{name(run)}.tree"
    out, w = WORK / f"{name(run)}-{start}.csv", width(run[0])
    lab("cycle", "--jobs", 1, "--games", f"file:{tree}", "--algos", R.RULES.get(run[1], run[1]), "--steps", start, "--window", w, "--out", out)
    a = pd.read_csv(out, usecols=["infoset", "action", "sigma", "regret"])
    i = pd.read_csv(out.with_suffix(".infosets.csv"), usecols=["infoset", "cf_reach", "own_reach"])
    out.unlink()
    out.with_suffix(".infosets.csv").unlink()
    n = len(a) // w
    inf, act = a.infoset.values[:n], a.action.values[:n]
    assert (a.infoset.values.reshape(w, n) == inf).all()
    up, sigma = a.regret.values.reshape(w, n) > 0, a.sigma.values.reshape(w, n)
    own, cf = (i[c].values.reshape(w, -1).mean(0) for c in ("own_reach", "cf_reach"))
    flip = up[1:] != up[:-1]
    base = dict(game=run[0], rule=run[1], copy=run[2], start=start, width=w)
    rows = [dict(base, infoset=int(raw.ids[inf[j]]), action=raw.acts[inf[j]][act[j]], where=G.spoken(raw.labels[inf[j]]), flips=int(flip[:, j].sum()), share=flip[:, j].mean(), up=up[:, j].mean(),
                 sigma=sigma[:, j].mean(), own=own[inf[j]], cf=cf[inf[j]], eq=EQ[run[0]].get((int(inf[j]), int(act[j])), np.nan)) for j in np.flatnonzero(flip.any(0))]
    return rows, dict(base, changed=flip.any(1).mean(), actions=int(flip.any(0).sum()), infosets=len(set(inf[flip.any(0)])), every_other=int((flip.mean(0) >= 0.9).sum()), positive=up.sum(1).mean())


def curve(run):
    raw, f = saved(run)
    d = WORK / f"run{name(run)}"
    d.mkdir(exist_ok=True)
    logs = [] if run[1] == "pdcfr+" else ["--support", d / "support.csv", "--events", d / "events.csv"]
    at = [*range(1000, FROM, 1000), *range(FROM, END, 97), END]
    lab("run", "--jobs", 1, "--games", f"file:{f}", "--algos", R.RULES.get(run[1], run[1]), "--est", "full", "--steps", END, "--at", ",".join(map(str, at)), "--out", d / "curve.csv", *logs)
    c = pd.read_csv(d / "curve.csv", comment="#")
    c = pd.DataFrame(dict(game=run[0], rule=run[1], copy=run[2], steps=c.steps, answer=np.log10(np.maximum(c.nash_conv / raw.range, 1e-16)), last=np.log10(np.maximum(c.nash_conv_last / raw.range, 1e-16))))
    late = c[c.steps >= FROM]
    x, out = np.log10(late.steps), dict(game=run[0], rule=run[1], copy=run[2])
    for q in ("answer", "last"):
        y = late[q]
        b = np.polyfit(x, y, 1)
        out |= {f"{q}_{n // 1000}k": y[(late.steps - n).abs().idxmin()] for n in (20_000, 30_000, 40_000, 50_000)}
        out |= {f"{q}_slope": b[0], f"{q}_off": np.std(y - np.polyval(b, x)), f"{q}_min": y.min(), f"{q}_max": y.max(), f"{q}_ups": (np.diff(y) > 0).mean()}
    if logs:
        s, e = pd.read_csv(d / "support.csv"), pd.read_csv(d / "events.csv")
        s = s[s["last"] >= FROM]
        out |= dict(support_changed=(s["last"] - s["first"].clip(lower=FROM) + 1).sum() / (END - FROM), support_last=s["last"].max(), restarts=int(((e.kind != "check") & (e.work >= FROM)).sum()),
                    last_restart=e[e.kind != "check"].work.max())
    for y in d.iterdir():
        y.unlink()
    d.rmdir()
    return c, out


LOOK = {R.LEDUC: (54, "c"), R.MISTAKE.format(15, 1): (54, "c"), R.SIGNAL: (242, "r")}


def lags(y):
    """The lag of the largest autocorrelation, that value, and the one at lag 2"""
    y = y - y.mean()
    c = np.array([(y[k:] * y[:-k]).mean() / (y * y).mean() for k in range(1, 101)])
    return dict(lag=int(c.argmax()) + 1, at_lag=c.max(), at_2=c[1])


def stretch(run):
    raw, f = saved(run)
    c, w = WORK / f"stretch{name(run)}.csv", WORK / f"stretch{name(run)}-w.csv"
    rule = ["--jobs", 1, "--games", f"file:{f}", "--algos", R.RULES.get(run[1], run[1])]
    lab("run", *rule, "--est", "full", "--steps", 40_400, "--at", ",".join(map(str, range(40_001, 40_401))), "--out", c)
    lab("cycle", *rule, "--steps", 40_000, "--window", 400, "--out", w)
    y = np.log10(pd.read_csv(c, comment="#").query("steps > 40000").nash_conv_last.values / raw.range)
    a, (i, x) = pd.read_csv(w, usecols=["infoset", "action", "sigma", "regret"]), LOOK[run[0]]
    j = [int(k) for k in raw.ids].index(i)
    a = a[(a.infoset == j) & (a.action == raw.acts[j].index(x))]
    up = a.regret.values > 0
    runs = np.diff(np.r_[0, np.flatnonzero(up[1:] != up[:-1]) + 1, len(up)])
    out = dict(game=run[0], rule=run[1], copy=run[2], low=y.min(), median=np.median(y), high=y.max(), step=np.abs(np.diff(y)).mean(), ups=(np.diff(y) > 0).mean(), **lags(y),
               action=f"{x} of {G.spoken(raw.labels[j])}", up=up.mean(), longest=int(runs.max()), stays=float(runs.mean()), **{f"action_{k}": v for k, v in lags(a.sigma.values).items()}, sigma_low=a.sigma.min(), sigma_high=a.sigma.max())
    for g in (c, w, w.with_suffix(".infosets.csv"), f):
        g.unlink()
    return out


def md(t): return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns), *("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |" for r in t.itertuples(index=False))])


if __name__ == "__main__":
    G.idle()
    if (now := training() or 0.0) > 24.7:
        sys.exit(f"training at {now:.1f} s an iteration: not started")
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["stretch"]:
        with ThreadPoolExecutor(JOBS) as pool:
            t = pd.DataFrame(pool.map(stretch, RUNS))
        t.to_csv(R.RESULTS / "t36-moves-stretch.csv", index=False)
        sys.exit(print(md(t)))
    EQ = {g: gaps(g) for g in dict.fromkeys(r[0] for r in RUNS)}
    with ThreadPoolExecutor(JOBS) as pool:
        curves = list(pool.map(curve, RUNS))
        found = list(pool.map(window, [(r, s) for r in RUNS for s in STARTS]))
    for f in WORK.glob("*.tree"):
        f.unlink()
    pd.concat(c for c, _ in curves).to_csv(R.RESULTS / "t36-moves-curve.csv.gz", index=False)
    f = pd.DataFrame([r for rows, _ in found for r in rows])
    f.to_csv(R.RESULTS / "t36-moves.csv.gz", index=False)
    text = ["# What still moves from iteration 20,000 on (experiments/t36_moves.py)", "", "## NashConv, log10 over the range", "", md(pd.DataFrame([o for _, o in curves])),
            "", "## Windows", "", md(pd.DataFrame([w for _, w in found])), "", "## The ten actions that flip most, per run and window", ""]
    top = f.sort_values("flips", ascending=False).groupby(["game", "rule", "copy", "start"], sort=False).head(10).sort_values(["game", "rule", "copy", "start", "flips"], ascending=[True, True, True, True, False])
    text += [md(top.drop(columns=["width"])), ""]
    (R.RESULTS / "t36-moves.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text[:-2]))
