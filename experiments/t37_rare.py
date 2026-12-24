"""Topic 37: who can see that a rare event happened, and how long a full-pass solver then waits to play the event well

    python experiments/t37_rare.py check     trees, values, the two parts of NashConv, an imitation, the windows; draw 0  -> results/t37-check.txt
    python experiments/t37_rare.py cost      every run of draw 0, and what draws 1 to 10 would take                       -> results/t37-draw0.csv
    python experiments/t37_rare.py runs      draws 1 to 10                                                              -> results/t37-waits.csv.gz
    python experiments/t37_rare.py tables    from t37-waits.csv.gz: medians, powers, counts, sums, outliers, the control -> results/t37-medians.csv, t37-powers.csv, t37-sums.csv,
                                             and the draws' M, N and K -> t37-draws.csv

t37-draw0.csv was made before draws 1 to 10, with lower caps (2 and 20 million passes) and without the columns first_*, early* and *_ended.

THE GAMES. Player 1 chooses (i, a), player 2 (j, b). The usual case pays M[i, j], with the decided base M[i, j] + K[a, b]; the event, with probability eps, pays
N[a, b]. M, N and K are c (x - p)(y - q), x and y the shares of the first actions, with a range of 1 (`draw`). A player who sees the event has an infoset of its own for
it, with a (b) alone; in the usual case that player chooses i (j) in the undecided base and (i, a) in the decided one. A player who doesn't has one infoset with four
actions, in the order (0, 0), (0, 1), (1, 0), (1, 1). Copy k: every payoff times its own 1 + 1e-13 u (t36_games.nudge).

THE MEASURE. Payoffs and best replies are sums of a part in i, j and a part in a, b, so NashConv is too. `gap` is the (a, b) part of the last strategy's NashConv over
eps (N's range is 1; in the decided base it has K's part too). The wait at a line is the last pass with gap >= line, plus one; passes don't count restart checks. The last
strategy after pass t is made from the recorded state as src/lab/solver.rs, current_strategy, does it: regrets times t^2.3 / (t^2.3 + 1), plus scale times the last
pass's regrets, floored and normalised (`played` won't do: player 1's is the one player 2 met, before that discount). Every run checks this against the binary's
last strategy and NashConv at every budget.

RETURNS. With restarts a run can solve the game down to rounding while its sums are still so small that the equilibrium repels. Then the restarts stop, the rounding
noise grows for hundreds or thousands of passes, and the gap comes back over the line once more. `wait` counts that, `first` doesn't: it is the wait in the part of the
run before the last strategy's NashConv is under SOLVED payoff units for the first time (pass `solved`; none if it never is, and then `first` is `wait`).

A restart can also spoil the event's play before the game is solved, long after the event was first played well. `first` counts that if the run is long enough to see it.
`early` doesn't depend on the length: it is what `first` would be if every run stopped as soon as it may, after twice the wait and LEAST passes. If a run was never solved,
its `first` could still grow in a longer run.

THE LENGTH. A run goes on for twice its wait at the line of 0.3%, at least LEAST passes, up to `cap`. `finished`: twice the wait at 1% and 1,000 passes. Up to DENSE
passes every pass is recorded. A longer run is recorded at about 3,000 places, six passes each, and then once more around its waits: `step` is the distance between recorded
places there, so how coarse the wait is (1: every pass was seen). What lies between two places elsewhere in the run isn't seen.

COLUMNS. wait, wait3, wait03, first, first3, first03, early, early3, early03 (lines 1%, 3%, 0.3%); solved; passes: the length; checks, restarts: until the wait; sum1, sum2: the sum of positive regrets at the end of the wait at
the infoset where the player chooses a (b) in the event, usual1, usual2: at the one in the usual case (the same one for a player who doesn't see the event; in the
undecided base a player who does chooses only i or j there); low_*: the smallest of these from pass 10 to the end of the wait; after: the largest gap after the wait,
late: after twice the wait; cpu: processor seconds of the binary and of the condensing. first_*: the same at the end of `first`. first_ended, wait_ended: `jump` if the gap
falls by more than a factor of 3 (*_drop) in the pass where it goes under 1% for good, or a restart was made in that pass (*_made), else `slide`; `open` if it never does.

One part a game, eps and rule (both copies) in F:/claude-hdd-scratch/rust_mc_cfr-lab/t37/parts, so a stopped stage goes on where it was. JOBS (5; 7 at most) runs at a time at
idle priority; nothing new starts while the ML training is above t34_runs.LIMIT seconds an iteration, or after HOURS core-hours.
"""
import ctypes
import functools
import itertools
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = min(7, int(os.environ.setdefault("JOBS", "5")))                      # before the imports: n16_runs sets it

import t36_games as G
from t17_runs import RULES as LAB_RULES
from t34_runs import LIMIT, RESULTS, room, training

RUN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t33/bin/t21_run-e06fd16+t33stop.exe"
HOME, HOURS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t37"), 1.2
RULES = {"pdcfr+": "pdcfr+", "R/sparse": LAB_RULES["R/sparse"], "average": "pdcfr+/restart-avg:0.5:1.5", "UCF": LAB_RULES["UCF"]}
BASES, AUDIENCES = ["undecided", "decided"], ["both", "one1", "one2", "neither"]
SEES = dict(both=(True, True), one1=(True, False), one2=(False, True), neither=(False, False))
EPS, SHORT, PLAIN = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5], [1e-1, 1e-2, 1e-3, 1e-4], [1e-1, 3e-2, 1e-2, 1e-3]
LINE, LOOSE, STRICT, SOLVED = 0.01, 0.03, 0.003, 1e-11
LEAST, DENSE, PLACES, WIDE = 20_000, 20_000, 2500, 6
G.HOME = HOME                                                               # t36_games' temporary files
SEEN, LOCK = dict(at=0.0, now=0.0, spent=0.0), threading.Lock()


# ---------------------------------------------------------------- games


def share(rng):
    return rng.uniform(0.15, 0.40) if rng.random() < 0.5 else rng.uniform(0.60, 0.85)


def small(rng):
    """(p, q, c) of a 2 x 2 game with a payoff range of 1"""
    p, q, sign = share(rng), share(rng), 1 if rng.random() < 0.5 else -1
    m = table((p, q, 1.0))
    return p, q, sign / (m.max() - m.min())


def table(g):
    """[first action or second of player 1, of player 2]"""
    p, q, c = g
    return c * np.outer([1 - p, -p], [1 - q, -q])


@functools.lru_cache(maxsize=None)
def draw(n):
    """(M, N, K), each (p, q, c)"""
    rng = np.random.default_rng(37000 + n)
    M, N, K = small(rng), small(rng), small(rng)
    while min(abs(K[0] - N[0]), abs(K[1] - N[1])) < 0.1:
        K = small(rng)
    return M, N, K


def cap(base, audience):
    return 50_000_000 if (base, audience) == ("undecided", "neither") else 10_000_000


def tree(n, base, audience, eps):
    M, N, K = map(table, draw(n))
    sees, decided = SEES[audience], base == "decided"
    labels = {}

    def spot(p, event):
        """The player's infoset, and its actions as (first part, second part)"""
        own = sees[p]
        i = 2 * p + (own and event)
        labels[i] = (p, "event" if own and event else "usual" if own else "always")
        return i, [(None, a) for a in (0, 1)] if own and event else [(i_, None) for i_ in (0, 1)] if own and not decided else list(itertools.product((0, 1), (0, 1)))

    def names(acts): return ["ab"[a] if i is None else "ij"[i] if a is None else "wxyz"[2 * i + a] for i, a in acts]

    def case(event):
        one, ones = spot(0, event)
        two, twos = spot(1, event)

        def pay(x, y): return float(N[x[1], y[1]] if event else M[x[0], y[0]] + (K[x[1], y[1]] if decided else 0.0))
        return G.Node(2, one, [G.Node(3, two, [G.Node(0, v=pay(x, y)) for y in twos], names=names(twos)) for x in ones], names=names(ones))
    root = G.Node(1, kids=[case(False), case(True)], p=[1 - eps, eps], names=["usual", "event"])
    return G.flat(root, 1.0, labels)


class Read:
    """Strategies (rows of all action slots) of a tree: shares, and the two parts of NashConv"""

    def __init__(s, n, base, audience, eps):
        s.M, s.N, s.K = map(table, draw(n))
        s.eps, s.decided, s.raw = eps, base == "decided", tree(n, base, audience, eps)
        size = np.array(list(map(len, s.raw.acts)))
        s.ends = np.cumsum(size)
        s.starts, s.size = s.ends - size, size
        s.at = {x: k for k, x in enumerate(s.raw.labels)}
        s.event = [s.at.get((p, "event"), s.at.get((p, "always"))) for p in (0, 1)]        # the infoset where a (b) is chosen in the event
        s.usual = [s.at.get((p, "usual"), s.at.get((p, "always"))) for p in (0, 1)]

    def part(s, x, k, which):
        """The shares (rows x 2) of the first (0) or second (1) part of the choice at infoset k; None if it isn't chosen there"""
        y, names = x[:, s.starts[k]:s.ends[k]], s.raw.acts[k]
        if names in ("ij", "ab"):
            return y if (names == "ab") == bool(which) else None
        y = y.reshape(-1, 2, 2)
        return y.sum(1 if which else 2)

    def parts(s, x):
        """(the part in i and j, the part in a and b) of NashConv, in payoff units"""
        e = s.eps
        i, j = (s.part(x, k, 0) for k in s.usual)
        first = (1 - e) * ((j @ s.M.T).max(1) - (i @ s.M).min(1))
        a, b = (s.part(x, k, 1) for k in s.event)
        worth = [e * (b @ s.N.T), e * (a @ s.N)]                             # what each action of player 1 (player 2) is worth in the event
        if not s.decided:
            return first, worth[0].max(1) - worth[1].min(1)
        a, b = (s.part(x, k, 1) for k in s.usual)
        base = [(1 - e) * (b @ s.K.T), (1 - e) * (a @ s.K)]
        best = [(u + w).max(1) if s.event[p] == s.usual[p] else u.max(1) + w.max(1) for p, u, w in zip((0, 1), (base[0], -base[1]), (worth[0], -worth[1]))]
        return first, best[0] + best[1]

    def last(s, t, regret, instant, scale):
        """The strategy the next pass would play"""
        f = t ** 2.3
        z = np.maximum(regret * (f / (f + 1))[:, None] + np.repeat(scale, s.size, 1) * instant, 0.0)
        total = np.repeat(np.add.reduceat(z, s.starts, 1), s.size, 1)
        return np.divide(z, total, out=np.broadcast_to(1.0 / np.repeat(s.size, s.size), z.shape).copy(), where=total > 0)

    def sums(s, regret):
        return np.add.reduceat(np.maximum(regret, 0.0), s.starts, 1)


# ---------------------------------------------------------------- runs


def processor(p):
    """The processor time of a finished process, in seconds"""
    a = [wintypes.FILETIME() for _ in range(4)]
    assert ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(p._handle)), *map(ctypes.byref, a))
    return sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in a[2:]) / 1e7


def solve(r, raw, rule, budgets, window):
    """A run's recorded passes: t, checks, restarts, gap, and the sums at every infoset; `cpu`"""
    d = HOME / "raw" / f"{os.getpid()}-{threading.get_ident()}"
    d.mkdir(parents=True, exist_ok=True)
    a = [RUN, f"file:{raw.save(d / 'game.tree')}", RULES[rule], ",".join(map(str, budgets)), str(window), str(d / "x")]
    p = subprocess.Popen(a, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=G.IDLE)
    said = p.communicate()[1]
    if p.returncode:
        raise RuntimeError(f"{rule}: {said[-400:]}")
    busy = time.thread_time()
    c, x = pd.read_csv(d / "x.csv"), np.fromfile(d / "x.bin")
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    n, m = len(raw.ids), int(r.ends[-1])
    assert (c.infosets == n).all() and (c.slots == m).all()
    long, turn = 3 * n + 3 * m, c.budget.ne(c.budget.shift()).cumsum().values - 1
    first = np.arange(len(c)) * long + (turn + 1) * 3 * m                    # where each recorded pass starts
    assert first[-1] + long == len(x)
    t = c["pass"].values
    assert (np.diff(t) > 0).all()
    get = lambda at, size: x[first[:, None] + np.arange(at, at + size)]      # noqa: E731
    regret = get(3 * n + 2 * m, m)
    last = r.last(t.astype(float), regret, get(3 * n + m, m), get(2 * n, n))
    first_part, gap = r.parts(last)
    q = np.flatnonzero(np.r_[turn[1:] != turn[:-1], True])                   # each budget's last pass: the binary's own last strategy is there
    theirs = x[(first[q] + long * 1)[:, None] - long * np.bincount(turn)[:, None] - m + np.arange(m)]
    off = np.abs(theirs - last[q]).max()
    apart = np.abs(first_part[q] + gap[q] - c.nash_conv_last.values[q]).max()
    assert off < 1e-9 and apart < 1e-12, (rule, off, apart)
    out = dict(t=t, checks=c.pass_checks.values, restarts=c.pass_restarts.values, gap=gap / r.eps, whole=first_part + gap, sums=r.sums(regret), last=last, off=off, apart=apart, bytes=8 * len(x))
    out["cpu"] = processor(p) + time.thread_time() - busy
    with LOCK:
        SEEN["spent"] += out["cpu"]
    return out


def over(line, *runs):
    """The recorded passes with gap >= line, from one or more recordings of the same run"""
    return np.unique(np.concatenate([z["t"][z["gap"] >= line] for z in runs]))


def wait(line, *runs):
    t = over(line, *runs)
    return int(t[-1]) + 1 if len(t) else 1


def solved(*runs):
    """The first pass with the whole game's NashConv under SOLVED"""
    return min([int(z["t"][q[0]]) for z in runs if len(q := np.flatnonzero(z["whole"] < SOLVED))], default=math.inf)


def first(line, *runs):
    t = over(line, *runs)
    t = t[t < solved(*runs)]
    return int(t[-1]) + 1 if len(t) else 1


def early(line, *runs):
    """What `first` would be if the run had stopped as soon as it may: after twice the wait and LEAST passes"""
    t = over(line, *runs)
    t = t[t < solved(*runs)]
    if not len(t):
        return 1
    after = np.r_[t[1:], np.iinfo(np.int64).max]
    return int(t[np.flatnonzero(after > np.maximum(LEAST, 2 * (t + 1)))[0]]) + 1


def places(end):
    """Budgets for a long run: even over the whole of it and in even ratios, at least WIDE apart"""
    b = np.unique(np.r_[np.geomspace(WIDE, end, 800), np.linspace(0, end, PLACES)[1:]].astype(np.int64))
    keep, at = [], 0
    for x in b.tolist():
        if x - at >= WIDE:
            keep.append(x)
            at = x
    return keep[:-1] + [end] if end - keep[-1] < WIDE else keep


def closer(z, lo, hi, most=DENSE):
    """(budgets, window) for passes lo to hi: every pass if there are at most `most`, else PLACES + 500 places. A budget is a pass plus the checks until then"""
    more = lambda t: int(np.interp(t, z["t"], z["checks"]))                  # noqa: E731
    if hi - lo <= most:
        return [hi + more(hi) + 8], hi - lo + 16
    b = np.linspace(lo, hi, PLACES + 500).astype(np.int64)
    return [int(x) + more(x) for x in b], WIDE


def one(r, raw, rule, limit, least=LEAST):
    """One run, long enough, as a row"""
    end, cpu, size = least, 0.0, 0
    while True:
        dense = end <= DENSE
        z = solve(r, raw, rule, [end] if dense else places(end), end if dense else WIDE)
        cpu, size, length = cpu + z["cpu"], size + z["bytes"], int(z["t"][-1])
        far = wait(STRICT, z)
        if length >= 2 * far or end >= limit:
            break
        more = 5 if end < 5_000_000 else 2.5
        end = min(limit, max(int(more * end) if far > 0.8 * length else int(2.3 * far), 2 * end))
    seen = [z]                                                              # the recordings of this run
    if not dense:
        step = int(np.diff(z["t"]).max())
        spots = {f(line, z) for f in (wait, first, early) for line in (LINE, LOOSE, STRICT)}
        for w in sorted(w for w in spots if w <= length - 2 * step):
            y = solve(r, raw, rule, *closer(z, max(1, w - 2 * step), min(length, int(1.12 * w) + 2 * step)))
            seen.append(y)
            cpu, size = cpu + y["cpu"], size + y["bytes"]
        for f in (first, wait):                                              # both passes of the crossing itself
            w, t = f(LINE, *seen), np.unique(np.concatenate([y["t"] for y in seen]))
            if 1 < w <= length and w not in t:
                y = solve(r, raw, rule, *closer(z, max(1, w - 50), int(t[t > w][0])))
                seen.append(y)
                cpu, size = cpu + y["cpu"], size + y["bytes"]
    row = {f"{f.__name__}{name}": f(line, *seen) for f in (wait, first, early) for name, line in (("", LINE), ("3", LOOSE), ("03", STRICT))}
    w = row["wait"]
    t = np.concatenate([y["t"] for y in seen])
    t, at = np.unique(t, return_index=True)                                  # all recordings together, in order
    checks, restarts, gap, sums = (np.concatenate([y[k] for y in seen])[at] for k in ("checks", "restarts", "gap", "sums"))
    row |= dict(finished=length >= max(1000, 2 * w), finished03=length >= max(1000, 2 * row["wait03"]), passes=length, step=int(np.diff(t[max(0, int(np.searchsorted(t, w)) - 1):][:WIDE + 2]).max(initial=1)), solved=solved(*seen))
    row["finished_first"] = row["finished"] or row["solved"] < math.inf
    for f, name in ((wait, ""), (first, "first_")):
        w = row[f.__name__]
        q = min(int(np.searchsorted(t, w)), len(t) - 1)
        low = sums[(t >= min(10, w)) & (t <= w)].min(0)
        row |= {name + "checks": int(checks[q]), name + "restarts": int(restarts[q])}
        for p in (0, 1):
            for what, k in (("sum", r.event[p]), ("usual", r.usual[p])):
                row[f"{name}{what}{p + 1}"], row[f"{name}low_{what}{p + 1}"] = float(sums[q, k]), float(low[k])
        inside = 1 < w <= length
        assert not inside or t[q] == w and t[q - 1] == w - 1
        drop, made = (float(gap[q - 1] / max(gap[q], 1e-300)), bool(restarts[q] > restarts[q - 1])) if inside else (np.nan, False)
        row |= {f"{f.__name__}_drop": drop, f"{f.__name__}_made": made, f"{f.__name__}_ended": "open" if not inside else "jump" if drop > 3 or made else "slide"}
    w = row["wait"]
    return row | dict(after=float(gap[t >= w].max(initial=0.0)), late=float(gap[t >= 2 * w].max(initial=0.0)), cpu=cpu, mb=size / 1e6)


# ---------------------------------------------------------------- stages


def jobs(draws):
    out = []
    for base, audience, rule in itertools.product(BASES, AUDIENCES, RULES):
        grid = EPS if (base, audience) != ("undecided", "neither") else PLAIN if rule == "pdcfr+" else SHORT
        out += [(n, base, audience, eps, rule) for n in draws for eps in grid]
    return sorted(out, key=lambda j: (j[0], j[3]))


def part(j):
    return HOME / "parts" / ("-".join([str(j[0]), j[1], j[2], f"{j[3]:g}", j[4].replace("/", "").replace("+", "")]) + ".json")


def clear():
    """Whether another run may start"""
    with LOCK:
        if time.time() - SEEN["at"] > 60:
            SEEN.update(at=time.time(), now=training() or 0.0)
        return SEEN["now"] <= LIMIT and SEEN["spent"] < 3600 * HOURS


def run(j):
    p = part(j)
    if p.exists():
        return True
    if not clear():
        return False
    n, base, audience, eps, rule = j
    r, start = Read(n, base, audience, eps), time.time()
    rows = [dict(draw=n, base=base, audience=audience, eps=eps, rule=rule, copy=k) | one(r, G.nudge(r.raw, k), rule, cap(base, audience)) for k in (1, 2)]
    for x in rows:
        x["seconds"] = (time.time() - start) / 2
    p.with_suffix(".new").write_text(json.dumps(rows))
    p.with_suffix(".new").replace(p)
    return True


def batch(what, todo, name):
    """The runs that aren't there yet, then all of them as results/`name`; None if it had to stop"""
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        return None
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    start, before = time.time(), sum(x["cpu"] for j in todo if part(j).exists() for x in json.loads(part(j).read_text()))
    SEEN["spent"] = before                                                   # HOURS is for the whole stage
    with ThreadPoolExecutor(min(JOBS, room())) as pool:
        ok = list(pool.map(run, todo))
    d = pd.DataFrame([x for j in todo if part(j).exists() for x in json.loads(part(j).read_text())])
    d.to_csv(RESULTS / name, index=False, compression=dict(method="gzip", mtime=0) if name.endswith("gz") else None)
    print(f"{what}: {sum(ok)} of {len(todo)}, {time.time() - start:.0f} s, {(SEEN['spent'] - before) / 3600:.3f} core-hours new, {SEEN['spent'] / 3600:.3f} in all; training at {training() or 0:.1f} s", flush=True)
    if not all(ok):
        print(f"STOPPED EARLY: training was at {SEEN['now']:.1f} s an iteration (limit {LIMIT}), {SEEN['spent'] / 3600:.2f} core-hours used (limit {HOURS})")
        return None
    return d


def cost():
    todo = jobs([0])
    d = batch("draw 0", todo, "t37-draw0.csv")
    if d is None:
        return 1
    by = d.groupby(["base", "audience", "rule"], sort=False)
    t = by.agg(runs=("cpu", "size"), cpu=("cpu", "sum"), slowest=("cpu", "max"), longest=("passes", "max"), mb=("mb", "sum"))
    print(t.round(2).to_string())
    print(f"draws 1 to 10: {len(jobs(range(1, 11))) * 2} runs, {d.cpu.sum() * 10 / 3600:.2f} core-hours at draw 0's price, {d.seconds.sum() * 10 / JOBS / 60:.0f} minutes with {JOBS} at a time; {d.mb.sum() / 100:.1f} GB raw in all")
    return 0


def runs():
    return 0 if batch("draws 1 to 10", jobs(range(1, 11)), "t37-waits.csv.gz") is not None else 1


KEY, MEASURES, SEED = ["base", "audience", "rule"], ["first", "wait", "early", "first3", "first03"], 37
DECADES = [(1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 1e-4), (1e-4, 1e-5)]


def pairs(d):
    """One row a draw, with log10 of the geometric mean of the two copies' waits"""
    return d.assign(**{k: np.log10(d[k]) for k in MEASURES}).groupby([*KEY, "eps", "draw"], sort=False).agg(**{k: (k, "mean") for k in MEASURES}, ok=("finished_first", "all")).reset_index()


def powers(each):
    """The slopes: between the medians at a decade's ends, their spread (5% to 95%), the median of the draws' own, and a line through all waits above 100 passes"""
    rows, rng = [], np.random.default_rng(SEED)
    for k, x in each.groupby(KEY, sort=False):
        grid = x.eps.unique()
        fits = {f"{q}_fit": np.polyfit(np.log10(y.eps), y[q], 1)[0] if y.eps.nunique() > 1 else np.nan for q in MEASURES for y in [x[x[q] > 2]]}
        for hi, lo in DECADES:
            if lo not in grid or hi not in grid:
                continue
            a, b = (x[x.eps == e].set_index("draw").sort_index() for e in (lo, hi))
            assert (a.index == b.index).all()
            pick = rng.integers(0, len(a), (10_000, len(a)))
            row = dict(zip(KEY, k)) | dict(decade=f"{hi:g} to {lo:g}", decides=lo == (1e-3 if k[:2] == ("undecided", "neither") else 1e-5), finished=bool(a.ok.all() and b.ok.all()))
            for q in MEASURES:
                u, v = a[q].values, b[q].values
                boot = np.median(v[pick], 1) - np.median(u[pick], 1)
                row |= {q: np.median(v) - np.median(u), f"{q}_low": np.quantile(boot, 0.05), f"{q}_high": np.quantile(boot, 0.95), f"{q}_own": np.median(v - u)}
            rows.append(row | fits)
    return pd.DataFrame(rows)


def laws(d):
    """Per draw (geometric means of the copies), at the end of `first`: the sums S1 and S2 where a and b are chosen in the event, and the ratios that should not depend on eps"""
    u = d[d.audience != "both"].copy()
    u["seer"] = np.select([u.audience == "one1", u.audience == "one2"], [u.first_sum1, u.first_sum2], np.nan)
    u["other"] = np.select([u.audience == "one1", u.audience == "one2"], [u.first_sum2, u.first_sum1], np.sqrt(u.first_sum1 * u.first_sum2))
    u["low"] = np.select([u.audience == "one1", u.audience == "one2"], [u.first_low_sum2, u.first_low_sum1], np.minimum(u.first_low_sum1, u.first_low_sum2))
    u["seer/eps"] = u.seer / u.eps
    u["T eps/S"] = u["first"] * u.eps / u.other
    u["T eps^2/(S1 S2)"] = u["first"] * u.eps ** 2 / (u.first_sum1 * u.first_sum2)
    return u


def show(t, form="{:.3g}"):
    print(t.to_string(float_format=lambda v: form.format(v)))


def tables():
    d = pd.read_csv(RESULTS / "t37-waits.csv.gz")
    pd.set_option("display.width", 250)
    d["rule"] = pd.Categorical(d.rule, list(RULES))
    d = d.sort_values(["base", "audience", "rule"], key=lambda c: c.map({x: i for i, x in enumerate([*BASES, *AUDIENCES])}) if c.name != "rule" else c, kind="stable")
    d["rule"] = d.rule.astype(str)
    each = pairs(d)
    draws = [dict(draw=n, game=name, p=g[0], q=g[1], c=g[2], **{f"pay{x + 1}{y + 1}": table(g)[x, y] for x in (0, 1) for y in (0, 1)}) for n in range(11) for name, g in zip("MNK", draw(n))]
    pd.DataFrame(draws).to_csv(RESULTS / "t37-draws.csv", index=False, float_format="%.17g")

    print("A. MEDIANS over the draws (a draw is the geometric mean of its two copies)")
    long = []
    for q in MEASURES:
        t = each.groupby([*KEY, "eps"], sort=False)[q]
        long.append((10 ** t.agg(["median", "min", "max"])).reset_index().assign(measure=q))
        print(f"\n{q}")
        show((10 ** each.pivot_table(index=KEY, columns="eps", values=q, aggfunc="median", sort=False)).sort_index(axis=1, ascending=False), "{:,.0f}")
    pd.concat(long).to_csv(RESULTS / "t37-medians.csv", index=False)

    w = powers(each)
    w.to_csv(RESULTS / "t37-powers.csv", index=False)
    w["mark"] = np.where((w["first"] - w.wait).abs() > 0.1, "wait!", "") + np.where((w["first"] - w.early).abs() > 0.1, " early!", "")
    print(f"\nB. POWERS. first: between the medians; low, high: 5% and 95% of 10,000 resamplings of the draws (seed {SEED}); own: the median of the draws' own slopes; fit: a line through all waits above 100 passes, all eps.\n"
          "   The others: between the medians with that measure. wait!, early!: more than 0.1 away from `first`")
    cols = [*KEY, "decade", "first", "first_low", "first_high", "first_own", "first_fit", "wait", "wait_low", "wait_high", "wait_own", "wait_fit", "early", "early_low", "early_high", "first3", "first03", "mark", "finished"]
    for name, x in (("the decade that decides", w[w.decides]), ("the other decades", w[~w.decides])):
        print(f"\n{name}")
        print(x[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\nC. RUNS. open: not finished at 1% (open03: at 0.3%); unsolved: NashConv never under 1e-11, so `first` could still grow; return: the gap came back after the solve; spoiled: a wait of `first` above 1.02 times `early`; jump: `first` ended in a jump; made: at a restart; apart: pairs of copies over 20% apart")
    ratio = d.groupby([*KEY, "draw", "eps"], sort=False)["first"].agg(lambda x: x.max() / x.min())
    c = d.assign(open=~d.finished, open_first=~d.finished_first, open03=~d.finished03, unsolved=np.isinf(d.solved), back=d.wait > d["first"], spoiled=d["first"] > 1.02 * d.early, jump=d.first_ended == "jump", made=d.first_made)
    c = c.groupby(KEY, sort=False).agg(runs=("cpu", "size"), **{k: (k, "sum") for k in ("open", "open_first", "open03", "unsolved", "back", "spoiled", "jump", "made")}, longest=("passes", "max"), cpu=("cpu", "sum"))
    c["apart"] = (ratio > 1.2).groupby(level=KEY, sort=False).sum()
    show(c, "{:.0f}")
    print(f"longest distance between recorded passes at a wait: {d.step.max()}, {(d.step[d.step > 1] / d.wait).max():.1e} of the wait; copies at most {ratio.max():.2f} times apart {ratio.idxmax()}")
    for name, x in (("returns by eps", d[d.wait > d["first"]]), ("spoiled by eps", d[d["first"] > 1.02 * d.early]), ("not finished", d[~d.finished])):
        if len(x):
            print(f"\n{name}")
            show(x.pivot_table(index=KEY, columns="eps", values="cpu", aggfunc="size", sort=False).fillna(0).sort_index(axis=1, ascending=False), "{:.0f}")

    print("\nD. SUMS at the end of `first`. low: the smallest sum of a player who doesn't see the event from pass 10 on, over all draws and copies; S: the median sum of that player at the end (neither: the root of S1 S2);\n"
          "   seer/eps: the seeing player's sum over eps. Ratios: T is `first`; a draw is the geometric mean of its copies; median (smallest to largest draw)")
    u = laws(d)
    names = ["T eps/S", "T eps^2/(S1 S2)"]
    v = u.assign(**{k: np.log10(u[k]) for k in names}).groupby([*KEY, "eps", "draw"], sort=False)[names].mean()
    g = (10 ** v.groupby(level=[*KEY, "eps"], sort=False).agg(["median", "min", "max"]))
    s = u.groupby([*KEY, "eps"], sort=False).agg(low=("low", "min"), S=("other", "median"), seer=("seer/eps", "median")).rename(columns={"seer": "seer/eps"})
    for k in names:
        s[k] = [f"{m:.3g} ({lo:.3g} to {hi:.3g})" for m, lo, hi in g[k].values]
    s.join(g.set_axis([f"{x} {y}" for x, y in g.columns], axis=1)).to_csv(RESULTS / "t37-sums.csv")
    show(s.loc[["undecided"]])
    print("decided base: low and S only")
    show(s.loc[["decided"]][["low", "S", "seer/eps"]].groupby(level=KEY, sort=False).agg(dict(low="min", S="median", **{"seer/eps": "median"})))

    print("\nE. EACH DRAW's `first` over the median of the draws, undecided base")
    x = each[(each.base == "undecided") & (each.audience != "both")]
    t = x.assign(rel=x["first"] - x.groupby([*KEY, "eps"])["first"].transform("median")).pivot_table(index=["audience", "rule", "eps"], columns="draw", values="rel", sort=False)
    show(10 ** t, "{:.2f}")
    print("\nthe shares of the draws (p: player 1's first action, q: player 2's)")
    show(pd.DataFrame([{"draw": n, **{f"{a}{b}": v for a, g in zip("MNK", draw(n)) for b, v in zip("pqc", g)}} for n in range(11)]).set_index("draw"), "{:.3f}")
    print("mean of the logs of each draw's factor over the rules and eps, as a factor")
    show((10 ** t.groupby(level="audience", sort=False).mean()), "{:.2f}")

    print("\nF. THE CONTROL against L = log10(1/eps): medians of `first` at L = 1 to 5, what each decade adds, and the line through L = 3, 4, 5 with its largest miss in passes")
    rows = []
    for k, x in each[each.base == "decided"].groupby(KEY, sort=False):
        m = (10 ** x.groupby("eps")["first"].median()).sort_index(ascending=False).values
        slope, at = np.polyfit([3, 4, 5], m[2:], 1)
        rows.append(dict(zip(KEY[1:], k[1:])) | {f"L{i + 1}": v for i, v in enumerate(m)} | {f"+{i + 1}to{i + 2}": v for i, v in enumerate(np.diff(m))} | dict(line=f"{at:.0f} + {slope:.1f} L", miss=np.abs(at + slope * np.arange(3, 6) - m[2:]).max()))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    return 0


# ---------------------------------------------------------------- tests


def imitate(n, base, audience, eps, passes):
    """Alternating PDCFR+ on the tables, without the tree: the last strategies after each pass, in the binary's slots"""
    M, N, K = map(table, draw(n))
    sees, decided = SEES[audience], base == "decided"
    if not decided:
        K = np.zeros((2, 2))
    # per player: its infosets as (weight of the usual case, of the event, whether i is chosen, whether a is)
    kinds = [[(1 - eps, 0.0, True, decided), (0.0, eps, False, True)] if s else [(1 - eps, eps, True, True)] for s in sees]
    size = [[(2 if i else 1) * (2 if a else 1) for _, _, i, a in k] for k in kinds]
    R, m = [[np.zeros(k) for k in x] for x in size], [[np.zeros(k) for k in x] for x in size]

    def play(p):
        out = []
        for r, g in zip(R[p], m[p]):
            z = np.maximum(r + g, 0)
            out.append(z / z.sum() if z.sum() > 0 else np.full(len(z), 1 / len(z)))
        return out

    def shares(p, s):
        """(i's share, a's in the usual case, a's in the event)"""
        def split(x, kind):
            y = x.reshape(2 if kind[2] else 1, 2 if kind[3] else 1)
            return y.sum(1), y.sum(0)
        first = split(s[0], kinds[p][0])
        return first[0], first[1] if len(first[1]) == 2 else np.full(2, 0.5), split(s[-1], kinds[p][-1])[1]

    def update(p, other):
        i, a, e = shares(1 - p, other)
        sign, pick = (1, lambda A, y: A @ y) if p == 0 else (-1, lambda A, y: y @ A)
        s = play(p)
        for k, (u, v, has_i, has_a) in enumerate(kinds[p]):
            left = u * pick(M, i) if has_i else np.zeros(1)
            right = u * pick(K, a) + v * pick(N, e) if has_a else np.zeros(1)
            value = sign * (left[:, None] + right[None, :]).ravel()
            g = value - s[k] @ value
            R[p][k], m[p][k] = np.maximum(R[p][k] + g, 0), g
    out = []
    for t in range(1, passes + 1):
        update(0, play(1))
        update(1, play(0))
        f = t ** 2.3 / (t ** 2.3 + 1)
        for x in R:
            for k in range(len(x)):
                x[k] = x[k] * f
        out.append([x for p in (0, 1) for x in play(p)])
    # the file's order: infosets as they first appear, the usual case first
    order = [0, len(kinds[0])] + ([1] if sees[0] else []) + ([len(kinds[0]) + 1] if sees[1] else [])
    return np.array([np.concatenate([row[k] for k in order]) for row in out])


def answer(n, base, audience, eps):
    """The game's value by hand; for `one`, where eps is small enough for the uninformed player to stay at K's equilibrium"""
    M, N, K = draw(n)
    if base == "undecided" or audience == "both":
        return 0.0
    if audience == "neither":
        A = (1 - eps) * table(K) + eps * table(N)
        return float((A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) / (A[0, 0] + A[1, 1] - A[0, 1] - A[1, 0]))
    if audience == "one1":
        return float(eps * (table(N) @ [K[1], 1 - K[1]]).max())
    return float(eps * ([K[0], 1 - K[0]] @ table(N)).min())


def check():
    lines, good = [], True

    def say(ok, text):
        nonlocal good
        good &= bool(ok)
        lines.append(("ok     " if ok else "WRONG  ") + text)
        print(lines[-1], flush=True)
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        return 1
    for d in range(11):
        M, N, K = draw(d)
        ok = all(0.15 <= min(x, 1 - x) <= 0.40 for g in (M, N, K) for x in g[:2]) and all(abs(np.ptp(table(g)) - 1) < 1e-15 for g in (M, N, K)) and min(abs(K[0] - N[0]), abs(K[1] - N[1])) >= 0.1
        ok &= all(abs(table(g)[0] @ [g[1], 1 - g[1]]) < 1e-16 and abs([g[0], 1 - g[0]] @ table(g)[:, 0]) < 1e-16 for g in (M, N, K))
        say(ok, f"draw {d}: shares in [.15, .40] or [.60, .85], range 1, equilibrium at (p, q), K away from N" + (f"; M, N, K = {[tuple(round(float(v), 3) for v in g) for g in (M, N, K)]}" if d == 0 else ""))
    # trees
    files, folder = [], HOME / "raw" / "check"
    folder.mkdir(parents=True, exist_ok=True)
    want = dict(undecided=dict(both=["ij", "ij", "ab", "ab"], one1=["ij", "wxyz", "ab"], one2=["wxyz", "ij", "ab"], neither=["wxyz", "wxyz"]),
                decided=dict(both=["wxyz", "wxyz", "ab", "ab"], one1=["wxyz", "wxyz", "ab"], one2=["wxyz", "wxyz", "ab"], neither=["wxyz", "wxyz"]))
    worst = 0.0
    for base, audience in itertools.product(BASES, AUDIENCES):
        for eps in EPS:
            r = tree(0, base, audience, eps)
            ok = r.acts == want[base][audience] and r.pr[:2].tolist() == [1 - eps, eps] and abs(sum(r.pr[:2]) - 1) < 1e-16
            files.append(str(r.save(folder / f"{len(files)}.tree")))
            v = G.value(r)
            worst = max(worst, abs(v - answer(0, base, audience, eps)))
            if not ok or abs(v - answer(0, base, audience, eps)) > 1e-12:
                say(False, f"{base}, {audience}, {eps:g}: {r.acts}, value {v:.3e}, by hand {answer(0, base, audience, eps):.3e}")
        say(True, f"{base}, {audience}: {len(r.nd)} nodes, infosets {list(zip(r.labels, r.acts))}")
    say(worst < 1e-12, f"values by t22_solve and by hand differ by at most {worst:.1e} in {len(files)} trees")
    p = subprocess.run([G.LAB, "info", *(f"file:{f}" for f in files)], capture_output=True, text=True, creationflags=G.IDLE)
    say(p.returncode == 0, "the lab's binary reads all of them (preorder, equal actions in an infoset, chance sums, perfect recall)" + p.stderr[:300])
    for f in files:
        os.unlink(f)
    folder.rmdir()
    # the two parts, the last strategy, and an imitation
    for rule in RULES:
        off = apart = 0.0
        for base, audience, eps in itertools.product(BASES, AUDIENCES, (1e-1, 1e-3, 1e-5)):
            r = Read(0, base, audience, eps)
            z = solve(r, G.nudge(r.raw, 1), rule, [*range(6, 601, 6), *range(700, 3001, 100)], 6)
            off, apart = max(off, z["off"]), max(apart, z["apart"])
        say(off < 1e-12 and apart < 1e-13, f"{rule}: in all 8 games at three eps, 124 readings each: my last strategies are the binary's within {off:.1e}, and the two parts of NashConv add up to its own within {apart:.1e}")
    for base, audience in itertools.product(BASES, AUDIENCES):
        far = []
        for eps in (1e-1, 1e-3):
            r = Read(0, base, audience, eps)
            z = solve(r, r.raw, "pdcfr+", [300], 300)
            far.append(np.abs(z["last"] - imitate(0, base, audience, eps, 300)).max())
        say(max(far) < 1e-9, f"{base}, {audience}: the imitation's last strategies over 300 passes are the binary's within {far[0]:.1e} at eps 1e-1 and {far[1]:.1e} at 1e-3")
    # the event play with both seeing it
    for base in BASES:
        def play(eps, copy=0):
            r = Read(0, base, "both", eps)
            z = solve(r, G.nudge(r.raw, copy) if copy else r.raw, "pdcfr+", [3000], 3000)
            return np.hstack([r.part(z["last"], k, 1) for k in r.event]), z
        ref, z0 = play(2.0 ** -4)
        exact = [np.array_equal(ref, play(2.0 ** -k)[0]) for k in (7, 10, 13, 17)]
        tens = [np.abs(ref - play(e)[0]).max() for e in EPS]
        say(all(exact) and max(tens) < 1e-9, f"{base}, both, pdcfr+: the event play of 3,000 passes is the same in every bit at eps = 2^-4, 2^-7, 2^-10, 2^-13 and 2^-17, and within {max(tens):.1e} at the five powers of ten")
        if base == "undecided":
            w = [(wait(LINE, play(e, 1)[1]), wait(LINE, play(e, 2)[1])) for e in EPS]
            say(len({*w}) == 1, f"  waits of copies 1 and 2 at the five eps: {w}")
    # coarse places against every pass
    for rule, audience, eps, end in itertools.chain(((x, a, e, n) for x in RULES for a, e, n in (("one1", 1e-3, 20_000), ("one2", 1e-4, 200_000), ("neither", 1e-2, 200_000)))):
        r = Read(0, "undecided", audience, eps)
        raw = G.nudge(r.raw, 1)
        z = solve(r, raw, rule, [end], end)
        y = solve(r, raw, rule, places(end), WIDE)
        o = one(r, raw, rule, cap("undecided", audience), least=DENSE + 1)   # forced to look at places first
        full = [wait(x, z) for x in (LOOSE, LINE, STRICT)]
        ok = z["t"][-1] >= 1.3 * full[2] and [o["wait3"], o["wait"], o["wait03"]] == full
        say(ok, f"{rule}, {audience}, {eps:g}: waits at 3%, 1%, 0.3% from every pass up to {end:,}: {full}; from {len(places(end)):,} places {[wait(x, y) for x in (LOOSE, LINE, STRICT)]}; places, then a closer look {[o['wait3'], o['wait'], o['wait03']]}, step {o['step']}")
    (RESULTS / "t37-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(("all as it should be" if good else "SOMETHING IS WRONG") + f"; {SEEN['spent']:.0f} s of processor time")
    return 0 if good else 1


if __name__ == "__main__":
    G.idle()
    stages = dict(check=check, cost=cost, runs=runs, tables=tables)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    sys.exit(stages[sys.argv[1]]())
