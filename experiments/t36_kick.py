"""Topic 36, P9: a kick at the infosets where the needed actions keep switching (amendments 13 to 16)

    python experiments/t36_kick.py check     the script against `lab`, the stored runs and itself, about a minute       -> results/t36-kick-check.txt
    python experiments/t36_kick.py cost      copy 6 with made-up factors: what the whole would cost
    python experiments/t36_kick.py runs      all runs -> results/t36-kick.csv, t36-kick-windows.csv, t36-kick-moves.csv, t36-kick-curve.csv.gz,
                                             t36-kick-restarts.csv, t36-kick-sums.csv.gz
    python experiments/t36_kick.py table     the tables from the stored files

Right after iteration AT every regret at some infosets is multiplied by F, once (examples/t21_run.rs, `--kick`). The game, its equilibria, the prediction, the
average and the counters stay. Copy k is kicked after iteration 10,000 + 501 (k - 1) and runs AFTER = 40,000 iterations more.

VERSIONS. (f)'s infosets and the five sets (c') are those of results/t36-fix-sets.csv for the game and rule. F* is the run's own, from results/t36-kick-factors.csv.
  nothing     (f)'s infosets times 1: the twin
  weak        (f)'s infosets times F*/3, or times the root of F* where F* is below 9 (that file's `weak`)
  strong      (f)'s infosets times 3 F* (its `strong`)
  c1 to c5    the infosets of c'1 to c'5 times 3 F*

READINGS. `before`, `after`: the median NashConv of the last iterate over the range, over the 20 readings 50 iterations apart in the last 1,000 iterations before
the kick (AT - 1,000 to AT - 50: the reading at AT sees the kick already) and in the last 1,000 of the run. The readings of a run all have the parity of AT, and the
swing has a period of two, so `before_all` and `after_all` take every reading there is: 5 apart for pdcfr+ (both parities), 10 for UCF.
UCF's budgets count its restart checks, so its readings are up to 10 iterations late.

SWITCHING. In windows of 1,000 iterations: the last before the kick (`end` 0), the first after it (1,000), and those ending 5,000, 10,000, ... 40,000 after it.
`any`: the share of iterations in which a listed action at one of (f)'s infosets went from 0 to positive or back since the iteration before, in its regret sum
(`sum`) or in the share it was played with (`share`). *Listed*: results/t36-fix-lists.csv, this game and rule. The same infosets are watched in every
version. t36-kick-moves.csv has the changes of every action of the game, so also where else something switches.

RESTARTS (UCF only). `restart_from` (src/lab/solver.rs) gives each infoset the restart point's shares times the sum it has, divided by what the pace has taken from it.
So a restart changes the shares and keeps the kick. It is the pace that can take a kick back: it cuts sums, and a restart returns what it has cut.
t36-kick-restarts.csv: every restart after the kick to within 20 iterations, with the kicked infosets' sums and pace before and after it, and the sums over the
twin's. `lifted`: some infoset's pace rose, so the state did start again; else only the average did (`Reanchor`) or nothing had been cut. t36-kick-sums.csv.gz: the sums and the pace at the watched and the kicked infosets over time.

Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/kick/parts, one a run, with the states of the last 300 passes (`state_*`: the slots in the order of the
lab's infosets and actions; what t36_map.record reads: t, regret, instant, scale). The binary's raw file is deleted once it is condensed. JOBS (4 at most) runs at a
time at idle priority, under t34_runs' guard, up to HOURS core-hours. That is processor time, the binary's and the condensing's (`cpu`): most of a run's
`seconds` are spent waiting for the disk.
"""
import ctypes
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

import numpy as np
import pandas as pd

import t36_fix as F
import t36_games as G
import t36_runs as R
import t36_traits as T
from t34_runs import room, training

RUN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t33/bin/t21_run-e06fd16+t33stop.exe"
HOME, JOBS, HOURS = G.HOME / "kick", min(4, int(os.environ.get("JOBS", 4))), 0.2
AFTER, WIDTH, KEEP = 40_000, 1000, 300
ENDS = [0, 1000, *range(5000, AFTER + 1, 5000)]
VERSIONS = ["nothing", "weak", "strong", "c1", "c2", "c3", "c4", "c5"]
PAIRS = [("pdcfr+", F.PLAIN), ("pdcfr+", F.LOSING), ("UCF", F.LOSING)]
TEST = 6                                                                    # the copy for tests: its F* is made up
MADE_UP = 10.0


def processor(p):
    """The processor time of a finished process, in seconds"""
    a = [wintypes.FILETIME() for _ in range(4)]
    assert ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(p._handle)), *map(ctypes.byref, a))
    return sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in a[2:]) / 1e7


def when(copy):
    return 10_000 + 501 * (copy - 1)


@functools.lru_cache(maxsize=1)
def table_of_factors():
    """results/t36-kick-factors.csv, if its kick times and infosets are the ones here and its doses follow amendment 16"""
    d = pd.read_csv(R.RESULTS / "t36-kick-factors.csv")
    assert sorted(zip(d.rule, d.game, d["copy"])) == sorted((r, g, k) for r, g in PAIRS for k in range(1, 6))
    for x in d.itertuples():
        assert x.at == when(x.copy) and tuple(map(int, x.infosets.split())) == kicked(x.rule, x.game, "strong") and x.star > 1, x
        assert math.isclose(x.strong, 3 * x.star, rel_tol=1e-12) and math.isclose(x.weak, x.star / 3 if x.star >= 9 else math.sqrt(x.star), rel_tol=1e-12), x
    return d.set_index(["rule", "game", "copy"])


def factor(rule, game, version, copy):
    if version == "nothing":
        return 1.0
    if copy == TEST:
        return 3 * MADE_UP if version != "weak" else MADE_UP / 3
    return float(table_of_factors().loc[(rule, game, copy), "weak" if version == "weak" else "strong"])


def kicked(rule, game, version):
    s = F.stored(game, rule)
    return s[f"c'{version[1]}" if version[0] == "c" else "f"][0]


@functools.lru_cache(maxsize=4)
def base(game):
    return F.built(game, (), ())


@functools.lru_cache(maxsize=8)
def watched(rule, game):
    """The slots of the listed actions at (f)'s infosets"""
    s, fix = F.switching(game, rule), F.stored(game, rule)["f"][0]
    want = {(i, a) for i, a in zip(s.infoset, s.action) if i in fix}
    out = [j for j, x in enumerate(F.names(base(game))) if x in want]
    assert len(out) == len(want) and {F.names(base(game))[j][0] for j in out} == set(fix)
    return out


def plan(rule, copy, slack):
    """(budgets, the passes kept before each, --track's offsets from AT - 1,000). The passes of all windows are kept, and the one before each. pdcfr+
    has no restart checks, so its budgets are iterations; UCF's are up to `slack` more than its iterations"""
    at, step = when(copy), 10 if slack else 5
    dense = {b for e in ENDS for b in range(at + e - WIDTH - (0 if slack else step), at + e + slack + 1, step)} | {at + slack}
    wide = {b for b in range(at - WIDTH, at + AFTER + 1, 50)} | set(range(500, at - WIDTH - 50, 500))
    grid = {b for b in F.AT if 50 < b < at + AFTER}
    if slack:                                                               # an iteration with its check takes up to 5 of the budget
        grid = {b for b in grid if b > 500 and min(abs(b - x) for x in dense) > 5}
        wide = {b for b in wide - dense if min(abs(b - x) for x in dense | grid) > 5}
    return sorted(dense | wide | grid), step, range(0, WIDTH + AFTER + 1, 20 if slack else 50)


def load(j):
    with np.load(part(j)) as z:
        return dict(z)


def value(p, name):
    with np.load(p) as z:
        return float(z[name])


def part(j):
    return HOME / "parts" / ("-".join([j[0].replace("+", ""), "plain" if j[1] == F.PLAIN else "losing", j[2], str(j[3])]) + ".npz")


def run(j):
    """One run, condensed; j: rule, game, version, copy"""
    p = part(j)
    if p.exists() and value(p, "f") == factor(*j):
        return True
    if not R.clear(HOURS):
        return False
    rule, game, version, copy = j
    for slack in (600, 3000) if rule == "UCF" else (0,):
        out = one(j, slack)
        if out is not None:
            break
    else:
        raise RuntimeError(f"{j}: windows not covered")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_suffix(".new"), "wb") as f:
        np.savez_compressed(f, **out)
    p.with_suffix(".new").replace(p)
    return True


def one(j, slack):
    rule, game, version, copy = j
    return made(G.nudge(base(game), copy), rule, copy, factor(*j), kicked(rule, game, version), slack, watched(rule, game), HOME / f"{part(j).stem}-{os.getpid()}")


def made(raw, rule, copy, f, where, slack, look, d):
    """The run on the tree raw with the kick f at the infosets `where`, condensed; None if a window isn't covered. look: the watched slots. d: a folder for its
    raw files. t36_kick2 has no list yet when it makes its twins: with look None every change of the windows is kept (`flips`) instead of `switch`"""
    at, start, busy = when(copy), time.time(), time.thread_time()
    d.mkdir(parents=True, exist_ok=True)
    number = {int(i): k for k, i in enumerate(raw.ids)}                      # the binary numbers them as in the file
    (d / "where.txt").write_text(" ".join(str(number[i]) for i in where))
    budgets, window, offsets = plan(rule, copy, slack)
    a = [RUN, f"file:{raw.save(d / 'game.tree')}", R.RULES.get(rule, rule), ",".join(map(str, budgets)), window, d / "x", "--kick", d / "where.txt", at, repr(f), "--track", at - WIDTH, ",".join(map(str, offsets))]
    p = subprocess.Popen(list(map(str, a)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=G.IDLE)
    said = p.communicate()[1]
    if p.returncode:
        raise RuntimeError(f"{d.name}: {said[-400:]}")
    c, k = pd.read_csv(d / "x.csv"), pd.read_csv(d / "x.track.csv")
    x, sums = np.fromfile(d / "x.bin"), np.fromfile(d / "x.track.bin")
    size = (d / "x.bin").stat().st_size
    F.empty(d)
    n, m = int(c.infosets[0]), int(c.slots[0])
    assert n == len(raw.ids) and m == sum(map(len, raw.acts)) and float(c.range[0]) > 0
    long, turn = 3 * n + 3 * m, c.budget.ne(c.budget.shift()).cumsum().values - 1
    first = np.arange(len(c)) * long + (turn + 1) * 3 * m                    # where each recorded pass starts
    assert first[-1] + long == len(x)
    t = c["pass"].values
    assert (np.diff(t) > 0).all()
    col = dict(pace=(0, n), k=(n, n), scale=(2 * n, n), played=(3 * n, m), instant=(3 * n + m, m), regret=(3 * n + 2 * m, m))
    get = lambda name, rows: x[first[rows][:, None] + np.arange(*np.cumsum(col[name]))]                                            # noqa: E731
    has = pd.Series(np.arange(len(t)), index=t)
    moves, rows, flips = [], [], []
    for e in ENDS:
        want = np.arange(at + e - WIDTH, at + e + 1)
        if not np.isin(want, t).all():
            return None
        q = has[want].values
        up, on = get("regret", q) > 0, get("played", q) > 0
        s, u = up[1:] != up[:-1], on[1:] != on[:-1]
        moves.append(np.array([s.sum(0), u.sum(0), (s | u).sum(0)]))
        if look is None:
            flips.append(np.packbits(np.array([s, u])))
        else:
            rows.append([(s | u)[:, look].any(1).mean(), s[:, look].any(1).mean(), u[:, look].any(1).mean()])
    b = c.drop_duplicates("budget", keep="last").reset_index(drop=True)      # one row a budget; `steps` is its last iteration
    last = has[np.arange(at + AFTER - KEEP + 1, at + AFTER + 1)].values
    old = np.flatnonzero(t < at)
    heads = np.flatnonzero(b.steps.values < at)                              # the budgets whose strategies are from before the kick
    head = (np.flatnonzero(np.r_[True, np.diff(turn) > 0]) * long + np.arange(len(b)) * 3 * m)[heads]
    digest = hashlib.sha256(t[old].tobytes())
    for lo in range(0, len(old), 500):
        digest.update(x[first[old[lo:lo + 500]][:, None] + np.arange(long)].tobytes())
    digest.update(x[head[:, None] + np.arange(3 * m)].tobytes())
    now = [has[at]]                                                          # the pass of the kick, recorded after it
    ks = sums.reshape(len(k), 2, n)
    out = dict(f=f, at=at, where=np.array([number[i] for i in where]), range=raw.range, slack=slack, steps=b.steps.values, work=(b.steps + b.checks).values, nc=b.nash_conv.values / raw.range, last=b.nash_conv_last.values / raw.range,
               restarts=b.restarts.values, answer=(b.answer == "restart").values, moves=np.array(moves), **(dict(flips=np.array(flips)) if look is None else dict(switch=np.array(rows))), before=np.array([len(old), len(heads)]), digest=digest.hexdigest(),
               track=k.iteration.values, track_restarts=k.restarts.values, track_checks=k.checks.values, sums=ks[:, 0], pace=ks[:, 1],
               now_regret=get("regret", now)[0], now_instant=get("instant", now)[0], now_played=get("played", now)[0], end_last=x[len(x) - long * int((turn == turn[-1]).sum()) - m:][:m],
               state_t=t[last], **{f"state_{q}": get(q, last) for q in col}, bytes=size, seconds=time.time() - start, cpu=processor(p) + time.thread_time() - busy)
    with R.LOCK:
        R.SEEN["spent"] += out["cpu"]
    return out


def jobs():
    return [(r, g, v, k) for r, g in PAIRS for v in VERSIONS for k in range(1, 6)]


def batch(what, todo):
    """The runs that aren't there yet; False if it had to stop"""
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        return False
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    R.SEEN["spent"] = before = sum(value(p, "cpu") for p in (HOME / "parts").glob("*.npz"))
    start = time.time()
    with ThreadPoolExecutor(min(JOBS, room())) as pool:
        ok = list(pool.map(run, todo))
    print(f"{what}: {sum(ok)} of {len(todo)}, {time.time() - start:.0f} s, {(R.SEEN['spent'] - before) / 3600:.3f} core-hours new, {R.SEEN['spent'] / 3600:.3f} in all; training at {training() or 0:.1f} s", flush=True)
    return all(ok)


def error(z, lo, hi, every=50):
    """The median reading of the last iterate at iterations lo to hi, `every` apart (or the first reading after each, at most 10 later)"""
    if every is None:
        return float(np.median(z["last"][(z["steps"] >= lo) & (z["steps"] <= hi)]))
    q = np.searchsorted(z["steps"], np.arange(lo, hi + 1, every))
    assert len(q) == 20 and (z["steps"][q] - np.arange(lo, hi + 1, every) <= 10).all()
    return float(np.median(z["last"][q]))


def summary(j):
    """One row for t36-kick.csv"""
    z, at, end = load(j), when(j[3]), when(j[3]) + AFTER
    ucf = j[0] == "UCF"
    return dict(rule=j[0], game=j[1], version=j[2], copy=j[3], at=at, factor=float(z["f"]), infosets=" ".join(map(str, kicked(*j[:3]))), before=error(z, at - WIDTH, at - 50), after=error(z, end - WIDTH + 50, end),
                before_all=error(z, at - WIDTH, at - 1, None), after_all=error(z, end - WIDTH + 1, end, None),
                best=float(np.minimum(z["nc"], z["last"])[z["steps"] <= end + (10 if ucf else 0)].min()), restarts=int(z["restarts"][-1] - z["restarts"][z["steps"] <= at][-1]) if ucf else 0, cpu=float(z["cpu"]))


def runs():
    ok = batch("runs", jobs())
    have = [j for j in jobs() if part(j).exists()]
    d = pd.DataFrame([summary(j) for j in have])
    twin = d[d.version == "nothing"].set_index(["rule", "game", "copy"])
    key = list(zip(d.rule, d.game, d["copy"]))
    for name in ("after", "after_all"):
        d[f"twin_{name}"] = [twin[name].get(k, np.nan) for k in key]
    d["fell"], d["below_twin"] = d.before / d.after, d.twin_after / d.after
    w, m, curve, restarts, sums = [], [], [], [], []
    for j in have:
        z, key = load(j), dict(zip(("rule", "game", "version", "copy"), j))
        slots = F.names(base(j[1]))
        for e, x, y in zip(ENDS, z["switch"], z["moves"]):
            w.append(key | dict(end=e, any=x[0], sum=x[1], share=x[2]))
            m += [key | dict(end=e, infoset=slots[q][0], action=slots[q][1], sum=int(y[0, q]), share=int(y[1, q]), any=int(y[2, q]), watched=q in watched(j[0], j[1]), kicked=slots[q][0] in kicked(*j[:3])) for q in np.flatnonzero(y[2])]
        curve.append(pd.DataFrame(key | dict(after=z["steps"] - int(z["at"]), last=z["last"], nc=z["nc"], restarts=z["restarts"])))
        if j[0] == "UCF":
            twins = load((*j[:2], "nothing", j[3])) if part((*j[:2], "nothing", j[3])).exists() else None
            follow(key, z, twins, base(j[1]).ids, restarts, sums)
    for name, x in (("t36-kick.csv", d), ("t36-kick-windows.csv", pd.DataFrame(w)), ("t36-kick-moves.csv", pd.DataFrame(m)), ("t36-kick-curve.csv.gz", pd.concat(curve)), ("t36-kick-restarts.csv", pd.DataFrame(restarts)),
                    ("t36-kick-sums.csv.gz", pd.concat(sums) if sums else pd.DataFrame())):
        x.to_csv(R.RESULTS / name, index=False)
    if not ok:
        print(f"STOPPED EARLY: {len(have)} of {len(jobs())} runs are there")
    return table() or (0 if ok else 1)


def follow(key, z, twin, ids, restarts, sums):
    """UCF: the restarts after the kick, and the watched and kicked infosets' sums beside the twin's"""
    t, at, s, pace, n = z["track"], int(z["at"]), z["sums"], z["pace"], z["track_restarts"]
    f = [int(np.flatnonzero(ids == i)[0]) for i in F.stored(key["game"], key["rule"])["f"][0]]
    own = z["where"].tolist()
    for q in np.flatnonzero(np.diff(n) > 0):
        if t[q + 1] > at:
            for i in own:
                restarts.append(key | dict(after=int(t[q] - at), to=int(t[q + 1] - at), count=int(n[q + 1] - n[q]), lifted=bool((pace[q + 1] > pace[q]).any()), infoset=int(ids[i]), sum=s[q, i], sum_then=s[q + 1, i], pace=pace[q, i], pace_then=pace[q + 1, i],
                                           over_twin=s[q, i] / twin["sums"][q, i] if twin is not None else np.nan, over_twin_then=s[q + 1, i] / twin["sums"][q + 1, i] if twin is not None else np.nan))
    for i in sorted({*own, *f}):
        sums.append(pd.DataFrame(key | dict(infoset=int(ids[i]), kicked=i in own, after=t - at, sum=s[:, i], pace=pace[:, i], over_twin=s[:, i] / twin["sums"][:, i] if twin is not None else np.nan))[::5])


def table():
    """What P9 counts, per rule, game and version (out of the copies): `quiet`, under 1% of the iterations with a switch in each window from 5,000 on; `fell`, the
    error at least tenfold below the one before the kick; `under`, at least tenfold below the twin's; `all`, the three together. *_all: with the errors
    from every reading. Then the medians, and what else switches"""
    d, w, m = (pd.read_csv(R.RESULTS / f"t36-kick{x}.csv") for x in ("", "-windows", "-moves"))
    pd.set_option("display.width", 250)
    key, order = ["rule", "game", "version", "copy"], pd.CategoricalDtype(VERSIONS, ordered=True)
    late = w[w.end >= 5000].groupby(key)["any"]
    d = d.merge(late.max().rename("most"), on=key).merge(late.median().rename("usual"), on=key).merge(w[w.end == 1000].set_index(key)["any"].rename("first"), on=key).merge(w[w.end == 0].set_index(key)["any"].rename("prior"), on=key)
    d["quiet"], d["under"] = d.most < 0.01, d.below_twin >= 10
    d["fell_all"], d["under_all"] = d.before_all / d.after_all >= 10, d.twin_after_all / d.after_all >= 10
    d["ratio"], d["fell"] = d.fell, d.fell >= 10
    d["all"], d["all_all"] = d.quiet & d.fell & d.under, d.quiet & d.fell_all & d.under_all
    d["version"] = d.version.astype(order)
    by = d.groupby(["rule", "game", "version"], observed=True)
    print("out of", sorted(by.size().unique()), "copies\n" + by[["quiet", "fell", "under", "all", "fell_all", "under_all", "all_all"]].sum().to_string())
    print("\nmedians of the copies\n" + by[["factor", "before", "after", "twin_after", "ratio", "below_twin", "before_all", "after_all", "prior", "first", "usual", "most"]].median().to_string(float_format=lambda v: f"{v:.3g}"))
    print("\nwhat switches from 5,000 on at places that aren't watched: the mean changes (sum or share) in a window, and in how many copies; `twin`: the same for the twin")
    x = m[(m.end >= 5000) & ~m.watched]
    mean = x.groupby(["rule", "game", "version", "infoset", "action"])["any"].sum() / (5 * (len(ENDS) - 2))
    many = x.groupby(["rule", "game", "version", "infoset", "action"])["copy"].nunique()
    for (r, g, v), y in mean.groupby(["rule", "game", "version"], sort=False):
        base_ = mean.get((r, g, "nothing"), pd.Series(dtype=float))
        print(f"{r}, {g}, {v}:", "; ".join(f"{i}{a} {n:.3g} ({many[r, g, v, i, a]}, twin {base_.get((i, a), 0):.3g})" for (*_, i, a), n in y.sort_values(ascending=False).items()))
    return 0


# ---------------------------------------------------------------- tests


def check():
    lines, good = [], True

    def say(text, ok=True):
        nonlocal good
        good &= bool(ok)
        lines.append(("ok    " if ok else "WRONG ") + text)
        print(lines[-1], flush=True)
    twins = [("pdcfr+", F.PLAIN, "nothing", 1), ("pdcfr+", F.LOSING, "nothing", 2), ("UCF", F.LOSING, "nothing", 1)]
    tests = [(r, g, v, TEST) for r, g in PAIRS for v in ("nothing", "strong", "c1")]
    if not batch("check", twins + tests):
        return 1
    say("twins beside the runs of t36-fix.csv.gz (`lab run`), where the checkpoints meet")
    for j in twins:
        z, c = load(j), json.loads(F.part((j[1], j[0], "nothing", j[3])).read_text())
        old = pd.DataFrame({q: c[q] for q in ("steps", "answer", "last")}).drop_duplicates("steps").set_index("steps")
        new = pd.DataFrame(dict(steps=z["work"], answer=z["nc"], last=z["last"])).drop_duplicates("steps").set_index("steps")
        both = old.join(new.add_suffix("_new"), how="inner")
        same = (both.answer == both.answer_new) & (both["last"] == both["last_new"])
        say(f"  {j}: {same.sum()} of {len(both)} checkpoints equal in every bit, from {both.index.min():,} to {both.index.max():,}", same.all() and len(both) > 40)
    say(f"copy {TEST}, kicked by {3 * MADE_UP:g}, beside its twin")
    for r, g in PAIRS:
        a = load((r, g, "nothing", TEST))
        for v in ("strong", "c1"):
            b = load((r, g, v, TEST))
            slots, hit = [i for i, _ in F.names(base(g))], set(kicked(r, g, v))
            at = np.array([i in hit for i in slots])
            q = a["steps"][:int(a["before"][1])]
            say(f"  {r}, {g}, {v}: the {int(a['before'][0]):,} recorded passes and {len(q)} readings before the kick are equal in every bit", a["digest"] == b["digest"] and (a["before"] == b["before"]).all() and (a["last"][:len(q)] == b["last"][:len(q)]).all())
            say(f"    after iteration {int(a['at']):,}: the sums of {at.sum()} actions at infosets {sorted(hit)} are {float(b['f']):g} times the twin's, the other {(~at).sum()} the same, and the pass's strategies and regrets too",
                (b["now_regret"][at] == a["now_regret"][at] * float(b["f"])).all() and (a["now_regret"][at] > 0).any() and (b["now_regret"][~at] == a["now_regret"][~at]).all() and (b["now_instant"] == a["now_instant"]).all() and (b["now_played"] == a["now_played"]).all())
    say("the windows beside `lab cycle` (t36_fix.cycle), on the twins of real copies")
    for j in twins:
        raw, d = G.nudge(base(j[1]), j[3]), F.folder()
        n = when(j[3]) + 5000
        up, sigma, s = F.cycle(raw.save(d / "game.tree"), j[0], n, WIDTH + 1, d)
        F.empty(d)
        z = load(j)["moves"][ENDS.index(5000)]
        # sigma: the strategies of the next iteration
        on = sigma > 0
        sums, shares = (up[1:] != up[:-1]).sum(0), (on[1:-1] != on[:-2]).sum(0)
        say(f"  {j}, to iteration {n:,}: the changes of the sums are the same for all {len(sums)} actions ({sums.sum():,} in all); those of the shares differ by at most {np.abs(shares - z[1]).max()} (one iteration fewer is compared; {z[1].sum():,} in all)", (sums == z[0]).all() and np.abs(shares - z[1]).max() <= 1)
        R.SEEN["spent"] += s
    say("the last strategies' NashConv by t36_traits' best replies")
    for j in twins + tests[1::3]:
        raw, d, z = G.nudge(base(j[1]), j[3]), F.folder(), load(j)
        g = T.Tree(raw.save(d / "game.tree"), d)
        F.empty(d)
        lens = np.array([len(x) for x in raw.acts])
        begin = np.cumsum(lens) - lens
        plans = [a.plan(np.r_[1.0, z["end_last"][np.repeat(begin[a.ids] - a.start, a.lens) + np.arange(1, a.n)]]) for a in g.side]
        mine = g.nash_conv(plans) * g.range / raw.range
        say(f"  {j}: {mine:.6e}, the binary's {z['last'][-1]:.6e}", abs(mine - z["last"][-1]) < 1e-15 + 1e-6 * mine)
    (R.RESULTS / "t36-kick-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("all as it should be" if good else "SOMETHING IS WRONG")
    return 0 if good else 1


def cost():
    todo = [(r, g, v, TEST) for r, g in PAIRS for v in ("nothing", "strong", "c1")]
    if not batch("cost", todo):
        return 1
    d = pd.DataFrame([dict(rule=j[0], game=j[1], version=j[2], seconds=float(z["seconds"]), cpu=float(z["cpu"]), raw_mb=int(z["bytes"]) / 1e6, part_mb=part(j).stat().st_size / 1e6) for j in todo for z in [load(j)]])
    print(d.round(1).to_string(index=False))
    each = d.groupby(["rule", "game"]).cpu
    print(f"{len(jobs())} runs: {each.mean().sum() * 40 / 3600:.3f} core-hours at the mean, {each.max().sum() * 40 / 3600:.3f} at the slowest, and {d.seconds.mean() * len(jobs()) / JOBS / 60:.0f} minutes; parts {d.part_mb.mean() * len(jobs()) / 1e3:.2f} GB")
    return 0


if __name__ == "__main__":
    G.idle()
    stages = dict(check=check, cost=cost, runs=runs, table=table)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    sys.exit(stages[sys.argv[1]]())
