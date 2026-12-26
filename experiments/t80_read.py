"""Topic 80: the readings of the stored runs, the plan's lines, and what stands beside them            (C:/Users/Sam/.venvs/cfr-lab)

    python t80_read.py test          every line from both sides on plain numbers, then whole made-up sets of runs with known answers, from the files to the verdict
    python t80_read.py floor PULL    what a pull alone leaves of the error on every scoring draw (exact update at rest, eight copies, 5% share) -> t80/floor-PULL.json. One pull a call
    python t80_read.py check         the first two *New* runs: over 0.35 of even play's error or not, its course over the passes, their time, the gauge's size
    python t80_read.py course RUN ...   a look without a line, at runs by their folders' names: the error at every 100th pass, how pure the play is, the error of softened play, direct games against the solution
    python t80_read.py sizes         the same way, from t80-look.csv: the look-ahead's readings of every trunk's averaged weights at the end, no verdict
    python t80_read.py taught        the network of t80_taught.py: its error on the test draws and on 256 it was taught on
    python t80_read.py score         the finished parts -> results/t80-scores.csv, t80-look.csv, t80-gauge.csv
    python t80_read.py verdict       from these three files alone -> results/t80-verdicts.json, and the same in words

THE LINES, written and tested before any run (the plan; its amendments win).
  A run's error     mean over its draws (*Four*: its own four; *New*: the 256 test draws), then the median over the readings named. Ratios by run, on logs: geometric mean and 90% t-band.
  eased / kept      averaged weights, passes 20 to 100 of the held part. Repeats: 1.3 or more and the band over 1. Doesn't: 1.1 or less. What lies between counts as "doesn't", here and in all gate rows
  averaged / last   passes 400 to 800, every 25th. Repeats: 0.75 or less and the band under 1. Doesn't: 0.9 or more
  four / one        averaged weights, passes 360 to 400, every 10th, the same seed. Repeats: 1.3 or more and the band over 1. Doesn't: 1.05 or less
  own / fresh       the gauge's large step, sums over all readings and runs. Repeats: 5 or more, and twice the small step's. Counted as fresh / own (0.2 or less, half the small step's or less), which stays finite; a fresh
                    sum of 0 or less is "over 5". 90% bands from leaving out one run at a time (jackknife). One of the two conditions clearly missed: doesn't. Else, if a band covers its line: "says nothing", and the
                    bold measure stands alone, marked
  an arm            repeats if the bold measure (eased / kept; four / one) does and the other one agrees
  "no harm" on New  eased / kept doesn't repeat there, and easing adds at most half the error it adds on *Four*
  good moves sink   mean over runs of the share of the look-ahead's win that comes from sunk moves. Holds: 0.35 or more, doesn't: 0.2 or less
  while poor        mean over runs of the share (visits x lead) of the final sunk moves that stood under 0.1% at the first reading at which they led by 0.04. Holds: 0.6, doesn't: 0.4
  easier to beat    a perfect answer's win from the look-ahead over that from the network, geometric mean over runs. Holds: 1.5 or more and the band over 1. Doesn't: 1.1 or less
  the bar           0.08; if the look-ahead wins under 0.001 a game there (mean over the runs), 0.04; if under 0.001 there, too: nothing to share out. Asked for each set of draws by itself; *New* decides
  the last round    if jumps in round 3 alone win four fifths or more of the whole win at the deciding bar (both summed over the runs), the three verdicts are said "in the last round"
  the pulls         a run's error: averaged weights, passes 600 to 800, every 25th. Best pull: the lowest point of a parabola through the logs of the four geometric means, at most one step outside the grid; without a lowest point the
                    best of the four. Flat, read first: on *New* 0.010 to 0.05 within 1.3. New over Four: same within a factor of 2, up at 3 or more, down at 1/3 or less, else sizes only. All of it twice, on the error and on the
                    error less the pull's floor. Up on the error alone: "eight copies were too few for the strong pull on Four"
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t80_machine
from t80_machine import C                                                   # first: one thread before numpy is there

import numpy as np
from scipy.stats import t as student

import t80_core as G

HOME, RESULTS = C.HOME, C.RESULTS
GATE_PULL, LEARNED, LITTLE, LAST = 0.01, 0.35, 0.001, 0.8
WIN_LEAST = 1e-4                                                            # a run whose look-ahead wins less has no share worth reading (as in the plan's a80_ahead_noise.py)
LATE, HALVES, MIDDLE, HELD = range(600, 801, 25), range(400, 801, 25), range(360, 401, 10), range(220, 301, 20)
mean = statistics.fmean
flat = lambda p: f"{p:g}"                                                   # noqa: E731      a pull as folders and tables name it


def floor_file(pull):
    return HOME / f"floor-{flat(pull)}.json"


# ---------------------------------------------------------------- the lines, on plain numbers


def ratios(over, under, lines, up=True):
    """Two lists of runs' errors -> geometric mean of over / under with its band, and the word. lines: where it repeats, where it doesn't"""
    x = [math.log(a / b) for a, b in zip(over, under, strict=True)]
    m, n = mean(x), len(x)
    half = student.ppf(0.95, n - 1) * statistics.stdev(x) / n ** 0.5 if n > 1 else math.inf
    r, lo, hi = math.exp(m), math.exp(m - half) if n > 1 else 0.0, math.exp(m + half) if n > 1 else math.inf
    yes = r >= lines[0] and lo > 1 if up else r <= lines[0] and hi < 1
    no = r <= lines[1] if up else r >= lines[1]
    return dict(ratio=r, low=lo, high=hi, runs=n, word="repeats" if yes else "doesn't" if no else "between")


def own_fresh(runs):
    """The gauge. runs: for each run {step: (sum of own, sum of fresh)} -> the word, by leaving out one run at a time"""
    def two(some):
        s = {k: [sum(r[k][i] for r in some) for i in (0, 1)] for k in ("small", "large")}
        a, b = s["large"][1] / s["large"][0], s["small"][1] / s["small"][0]
        return np.array([a - 0.2, 2 * a - b]), a, b
    whole, large, small = two(runs)
    n = len(runs)
    left = np.array([two(runs[:k] + runs[k + 1:])[0] for k in range(n)])
    half = student.ppf(0.95, n - 1) * np.sqrt((n - 1) / n * ((left - left.mean(0)) ** 2).sum(0))
    says = ["yes" if v + h < 0 else "no" if v - h > 0 else "open" for v, h in zip(whole, half)]
    if small <= 0:
        says[1] = "open"                                                    # both steps gain nothing on fresh games: twice of what?
    times = lambda r: 1 / r if r > 0 else math.inf                          # noqa: E731
    word = "doesn't" if "no" in says else "says nothing" if "open" in says else "repeats"
    return dict(word=word, large=times(large), low=times(large + half[0]), high=times(large - half[0]), small=times(small), over_5=says[0], twice_the_small=says[1], runs=n, under_3=bool(times(large) < 3))


CASES = {("repeats", "repeats"): "A stand-in for both. Easing and averaging may be read on New. Part 2 runs", ("repeats", "doesn't"): "A small 2v2, no battle. New says nothing about 6v6. No part 2",
         ("doesn't", "repeats"): "Learns like a battle, but can't test 2v2's lessons. No part 2", ("doesn't", "doesn't"): "No stand-in. No part 2"}


def gate(four, new, new4):
    """four, new: dict(eased, kept, avg, last: lists by run); new also `mid` for the seeds of new4, and gauge; new4: dict(mid)"""
    f = dict(eased=ratios(four["eased"], four["kept"], (1.3, 1.1)), averaged=ratios(four["avg"], four["last"], (0.75, 0.9), up=False))
    n = dict(passes=ratios(new4["mid"], new["mid"], (1.3, 1.05)), gauge=own_fresh(new["gauge"]))
    f["word"] = "repeats" if f["eased"]["word"] == f["averaged"]["word"] == "repeats" else "doesn't"
    n["marked"] = n["gauge"]["word"] == "says nothing"
    n["word"] = "repeats" if n["passes"]["word"] == "repeats" and n["gauge"]["word"] in ("repeats", "says nothing") else "doesn't"
    out = dict(four=f, new=n, case=CASES[f["word"], n["word"]] + (" (New's bold measure stands alone: own over fresh says nothing)" if n["marked"] and n["word"] == "repeats" else ""), stand_in=f["word"] == n["word"] == "repeats")
    added = {k: mean(a - b for a, b in zip(x["eased"], x["kept"])) for k, x in (("four", four), ("new", new))}
    e, a = ratios(new["eased"], new["kept"], (1.3, 1.1)), ratios(new["avg"], new["last"], (0.75, 0.9), up=False)
    e["added_four"], e["added_new"] = added["four"], added["new"]
    if e["word"] == "repeats":
        e["says"] = "Keeping the pull: first sign that it holds where nothing returns"
    elif added["new"] <= added["four"] / 2:
        e["says"] = "Easing does no harm on New: the lesson belongs to games that return, and easing becomes a candidate for a 6v6 branch"
    else:
        e["says"] = "Easing doesn't repeat its harm on New, but adds more than half the error it adds on Four: 'no harm' can't be said"
    a["says"] = "Averaged weights: first sign that they help where nothing returns" if a["word"] == "repeats" else "Averaged weights: the lesson belongs to games that return"
    return out | dict(on_new=dict(eased=e, averaged=a, read="with the gate" if out["stand_in"] else "without the gate: sizes only"))


def ahead(sets, stand_in):
    """sets: {"new": ..., "four": ...} -> {bar: list by run of look()'s rows}"""
    out = {}
    for name, bars in sets.items():
        wins = {b: mean(r["win"] for r in rows) for b, rows in bars.items()}
        bar = next((b for b in G.BARS if wins[b] >= LITTLE), None)
        o = out[name] = dict(bar=bar, wins={str(b): w for b, w in wins.items()})
        if bar is None:
            o.update({k: dict(word="nothing to share out") for k in ("sink", "poor", "beaten")}, in_last_round=False)
            continue
        rows = bars[bar]
        shares, poor = [r["sunk"] / r["win"] for r in rows if r["win"] > WIN_LEAST], [r["poor"] for r in rows if not math.isnan(r["poor"])]
        word = lambda x, yes, no: "none" if not x else "holds" if mean(x) >= yes else "doesn't" if mean(x) <= no else "between"      # noqa: E731
        o["sink"] = dict(value=mean(shares) if shares else None, together=sum(r["sunk"] for r in rows) / sum(r["win"] for r in rows), runs=len(shares), word=word(shares, 0.35, 0.2))
        o["poor"] = dict(value=mean(poor) if poor else None, led_at_the_first=mean(r["led_first"] for r in rows if not math.isnan(r["poor"])) if poor else None, runs=len(poor), word=word(poor, 0.6, 0.4))
        b = ratios([r["error_ahead"] for r in rows], [r["error"] for r in rows], (1.5, 1.1))
        o["beaten"] = b | dict(word={"repeats": "holds"}.get(b["word"], b["word"]))
        o["by_round"] = [sum(r[f"win{k}"] for r in rows) / sum(r["win"] for r in rows) for k in (1, 2, 3)]
        o["in_last_round"] = o["by_round"][2] >= LAST
        o["doubled"] = sum(r["error_ahead"] >= 2 * r["error"] for r in rows)
    names = dict(sink="good moves sink", poor="they sank while poor", beaten="the look-ahead is easier to beat")
    says, n, f = [], out["new"], out["four"]
    for k, text in names.items():
        a, b = n[k]["word"], f[k]["word"]
        if a == "holds":
            s = "holds on New: it doesn't need returning positions"
        elif a == "doesn't" and b == "holds":
            s = "fails on New, holds on Four's own draws: the warning gets the scope 'where positions return'"
        elif a == b == "doesn't":
            s = "fails on both: it's this game"
        else:
            s = f"sizes only (New: {a}, Four's own draws: {b})"
        says.append(f"{text[0].upper() + text[1:]}{' in the last round' if n['in_last_round'] else ''}: {s}")
    if n["sink"]["word"] == "holds" and n["poor"]["word"] == "doesn't":
        says.append("They sink, but not while poor: they were lost while good. Calmer play is the remedy, not a way back")
    return out | dict(says=says, scope="" if stand_in else "Without the gate this describes our game only")


def best_pull(means, pulls=G.PULLS):
    """The lowest point of a parabola through the logs -> the pull, and whether it lies at the grid's edge or outside"""
    x, y = np.log(pulls), np.log(means)
    k = np.polyfit(x, y, 2)
    v = -k[1] / (2 * k[0]) if k[0] > 0 else x[int(np.argmin(y))]
    v = float(np.clip(v, 2 * x[0] - x[1], 2 * x[-1] - x[-2]))
    return math.exp(v), not x[0] < v < x[-1]


def pulls(errors, floors):
    """errors, floors: {arm: {pull: list by run}}"""
    geo = lambda x: math.exp(mean(math.log(v) for v in x))                   # noqa: E731
    out = {}
    for name, less in (("error", False), ("less_floor", True)):
        e = {a: {p: [v - (floors[a][p][k] if less else 0) for k, v in enumerate(errors[a][p])] for p in G.PULLS} for a in errors}
        cut = sum(v <= 0 for a in e for p in e[a] for v in e[a][p])
        e = {a: {p: [max(v, 1e-5) for v in x] for p, x in y.items()} for a, y in e.items()}
        m = {a: [geo(e[a][p]) for p in G.PULLS] for a in e}
        b = {a: best_pull(m[a]) for a in e}
        shift, wide = b["new"][0] / b["four"][0], max(m["new"][1:]) / min(m["new"][1:])
        rng, runs, again = np.random.default_rng(80), len(errors["new"][G.PULLS[0]]), []
        for i in rng.integers(0, runs, (2000, runs)):                       # beside: the runs drawn again, the same seeds at every pull
            q = [best_pull([geo([e[a][p][k] for k in i]) for p in G.PULLS])[0] for a in ("new", "four")]
            again.append(q[0] / q[1])
        near = lambda x, line: x >= line * (1 - 1e-9)                       # noqa: E731
        out[name] = dict(means=m, best={a: b[a][0] for a in b}, at_the_edge={a: b[a][1] for a in b}, shift=shift, band=[float(q) for q in np.quantile(again, (0.05, 0.95))], floor_above_error=cut, wide=wide, flat=near(1.3, wide),
                         word="same" if near(2, max(shift, 1 / shift)) else "up" if near(shift, 3) else "down" if near(1 / shift, 3) else "between")
    a, b = out["error"], out["less_floor"]
    text = dict(same="Tuning on a few fixed positions is fair", up="A stronger pull for the bot returns to the list", down="'Pull harder' holds only 'where positions return'", between="In between: sizes only")
    says = ["Flat on New: from 0.010 to 0.05 the pull hardly matters there"] if a["flat"] else []
    if a["word"] == "up" and b["word"] != "up":
        says.append("Eight copies were too few for the strong pull on Four (up only while the floor is in the error)")
    elif a["word"] == "down" and b["word"] != "down":
        says.append("Down only while the floor is in the error: sizes only")
    else:
        says.append(text[a["word"]])
    says += [f"The best pull on {k} is at the grid's edge: one step further, if time is left" for k, v in a["at_the_edge"].items() if v]
    return out | dict(says=says)


# ---------------------------------------------------------------- the files


class Run:
    """One folder of t80_learn.py. Parts: trunk, and keep and eased with their two halves as passes 1 to 200 and 201 to 300"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.arm, pull, seed = self.folder.name.rsplit("-", 2)
        self.pull, self.seed = float(pull), int(seed)
        self.error, self._where = {}, {}
        for name in ("trunk", "keep", "eased"):
            if not (self.folder / f"{name}.csv").exists():
                continue
            key = lambda part, t: (name, t + (200 if part == "second" else 0))      # noqa: B023, E731
            for r in C.rows_of(self.folder / f"{name}.csv"):
                self.error[*key(r["part"], int(r["t"])), r["who"], r["set"]] = float(r["error"])
            j = json.loads((self.folder / f"{name}.json").read_text())
            for k, (part, t, who) in enumerate(j["index"]):
                self._where[*key(part, t), who] = name, k, j["shape"]
            self.sets = j["sets"]
        assert self._where, f"nothing in {self.folder}"
        self.M = np.array(G.draws(4, "four", self.seed) if self.arm == "table" else G.scored())

    def policy(self, key):
        name, k, shape = self._where[key]
        x = np.fromfile(self.folder / f"{name}.f32", np.float32, math.prod(shape[1:]), offset=4 * k * math.prod(shape[1:])).reshape(shape[1:]).astype(float)
        return x / x.sum(3, keepdims=True)

    @property
    def policies(self):
        return {k: self.policy(k) for k in self._where}

    def gauge(self):
        f = self.folder / "gauge.csv"
        return C.rows_of(f) if f.exists() else []


def runs():
    return [Run(f) for f in sorted((HOME / "parts").glob("*")) if (f / "trunk.csv").exists()]


def look(M, P, history, bar):
    """The look-ahead's readings of play P on these draws, means over them. history: the last weights' play at the readings in their order, for `poor`; empty: that isn't read"""
    x = G.Ahead(M, P, bar)
    out = dict(win=x.wins(x.go).mean(), sunk=x.wins(x.sunk).mean(), error=G.error(M, P).mean(), error_ahead=G.error(M, x.player(x.go)).mean(), jumps=x.share(x.go).mean(), sunk_decisions=x.share(x.sunk).mean())
    for k in range(3):
        out[f"win{k + 1}"], out[f"jumps{k + 1}"] = x.wins(x.round(k)).mean(), x.share(x.round(k)).mean()
    out |= dict(poor=math.nan, led_first=math.nan, never=math.nan)
    if history and x.sunk.any():
        at = np.nonzero(x.sunk)
        weight = x.visits[at[0], at[2]] * x.high[at]
        lead = np.array([G.Ahead(M, h, bar).lead[(*at, x.b[at])] for h in history])
        chance = np.array([h[(*at, x.b[at])] for h in history])
        led = lead > G.LED
        first = led.argmax(0)
        poor = led.any(0) & (chance[first, np.arange(len(first))] < G.SUNK)
        out |= dict(poor=(weight * poor).sum() / weight.sum(), led_first=(weight * led[0]).sum() / weight.sum(), never=(weight * ~led.any(0)).sum() / weight.sum())
    return {k: float(v) for k, v in out.items()}


def score():
    M = np.array(G.scored())
    even, there, scores, looks, gauges = G.error(M, G.even(M)), {(r.arm, flat(r.pull), r.seed): r for r in runs()}, [], [], []
    for (arm, pull, seed), r in there.items():
        base = dict(arm=arm, pull=pull, seed=seed)
        level = G.error(r.M, G.even(r.M))
        worse = {}
        for key in r._where:
            P, (part, t, who) = r.policy(key), key
            e = G.error(r.M, P)
            worse[key] = {k: float((e[a:b] > level[a:b]).mean()) for k, (a, b) in r.sets.items()}
            for k, (a, b) in r.sets.items():
                assert abs(e[a:b].mean() - r.error[*key, k]) < 1e-5, (r.folder.name, key, k)
            last = max(q[1] for q in r._where if q[0] == part)
            history = []
            if who == "avg" and t == last and t >= 100:
                history = [r.policy(q) for q in sorted(q for q in r._where if q[0] == "trunk" and q[2] == "last")] + ([r.policy(q) for q in sorted(q for q in r._where if q[0] == part and q[2] == "last")] if part != "trunk" else [])
            for k in [k for k in ("own", "test") if k in r.sets]:
                a, b = r.sets[k]
                for bar in G.BARS:
                    looks.append(base | dict(part=part, t=t, who=who, set=k, final=int(bool(history)), bar=bar) | look(r.M[a:b], P[a:b], [h[a:b] for h in history], bar))
        for (part, t, who, k), e in r.error.items():
            a, b = r.sets[k]
            scores.append(base | dict(part=part, t=t, who=who, set=k, error=e, over_even=e / level[a:b].mean(), worse_than_even=worse.get((part, t, who), {}).get(k, ""), one_pass_wins=""))
        one = there.get(("new", pull, seed))
        if arm == "new4" and one and ("trunk", 400, "avg") in one._where:   # 6v6's way: what one pass wins from four in direct games
            w = G.win(M[:G.TEST], one.policy(("trunk", 400, "avg"))[:G.TEST], r.policy(("trunk", 400, "avg"))[:G.TEST]).mean()
            next(s for s in scores if (s["arm"], s["pull"], s["seed"], s["part"], s["t"], s["who"], s["set"]) == (arm, pull, seed, "trunk", 400, "avg", "test"))["one_pass_wins"] = float(w)
        gauges += [base | g | dict(exact_over_spread=float(g["exact"]) / float(g["fresh_spread"])) for g in r.gauge()]
        print(f"  {r.folder.name}: {len(r._where)} policies", flush=True)
    for name, rows in (("scores", scores), ("look", looks), ("gauge", gauges)):
        if rows:
            C.table(RESULTS / f"t80-{name}.csv", rows)
    print(f"{len(there)} runs; even play's error {even[:G.TEST].mean():.4f} on the test draws, {even[G.TEST:].mean():.4f} on the forty")


# ---------------------------------------------------------------- from the three files to the verdict


def tables():
    s = {}
    for r in C.rows_of(RESULTS / "t80-scores.csv"):
        s[r["arm"], float(r["pull"]), int(r["seed"]), r["part"], int(r["t"]), r["who"], r["set"]] = r
    return s, C.rows_of(RESULTS / "t80-look.csv"), C.rows_of(RESULTS / "t80-gauge.csv") if (RESULTS / "t80-gauge.csv").exists() else []


def middle(s, arm, pull, seed, part, times, who, set_):
    return statistics.median(float(s[arm, pull, seed, part, t, who, set_]["error"]) for t in times)


def seeds(s, arm, pull, part="trunk"):
    return sorted({k[2] for k in s if k[0] == arm and k[1] == pull and k[3] == part})


def verdict():
    s, looks, gauges = tables()
    M = np.array(G.scored())
    even = G.error(M, G.even(M))
    out, home = dict(even_test=float(even[:G.TEST].mean())), dict(four="own", new="test", table="own")
    late = lambda arm, p, set_=None: [middle(s, arm, p, k, "trunk", LATE, "avg", set_ or home[arm]) for k in seeds(s, arm, p)]      # noqa: E731
    out["learned"] = dict(value=mean(late("new", GATE_PULL)) / out["even_test"], runs=len(seeds(s, "new", GATE_PULL)), on_the_forty=mean(late("new", GATE_PULL, "forty")) / float(even[G.TEST:].mean()))
    out["learned"]["word"] = "learned answers that fit the draw" if out["learned"]["value"] <= LEARNED else "over 0.35: couldn't have shown it"
    four = seeds(s, "four", GATE_PULL)
    if four:
        own = {k: float(even[slice(*G.own_four(k))].mean()) for k in four}
        out["four"] = dict(own=mean(late("four", GATE_PULL)) / mean(own.values()), on_the_test_draws=mean(late("four", GATE_PULL, "test")) / out["even_test"], runs=len(four))
    if seeds(s, "table", GATE_PULL):
        out["table"] = dict(own=mean(late("table", GATE_PULL)) / mean(float(even[slice(*G.own_four(k))].mean()) for k in seeds(s, "table", GATE_PULL)), runs=len(seeds(s, "table", GATE_PULL)))
    x = {}
    for arm in ("four", "new"):
        whole = [k for k in seeds(s, arm, GATE_PULL) if k in seeds(s, arm, GATE_PULL, "keep") and k in seeds(s, arm, GATE_PULL, "eased")]
        y = x[arm] = {n: [middle(s, arm, GATE_PULL, k, "trunk", HALVES, who, home[arm]) for k in whole] for n, who in (("avg", "avg"), ("last", "last"))}
        y |= {n: [middle(s, arm, GATE_PULL, k, part, HELD, "avg", home[arm]) for k in whole] for n, part in (("kept", "keep"), ("eased", "eased"))} | dict(seeds=whole)
    pairs = [k for k in seeds(s, "new4", GATE_PULL) if k in seeds(s, "new", GATE_PULL)]
    for arm in ("new", "new4"):
        x.setdefault(arm, {})["mid"] = [middle(s, arm, GATE_PULL, k, "trunk", MIDDLE, "avg", "test") for k in pairs]
    sums = lambda arm, col, step, k: sum(float(g[col]) for g in gauges if (g["arm"], int(g["seed"]), g["step"]) == (arm, k, step))      # noqa: E731
    for arm in ("four", "new"):
        x[arm]["gauge"] = [{step: (sums(arm, "own", step, k), sums(arm, "fresh", step, k)) for step in ("small", "large")} for k in sorted({int(g["seed"]) for g in gauges if g["arm"] == arm})]
        if len(x[arm]["gauge"]) > 1:
            out[f"gauge_{arm}"] = own_fresh(x[arm]["gauge"]) | {f"{step}_over_exact": sum(sums(arm, "own", step, int(k)) for k in {g["seed"] for g in gauges if g["arm"] == arm}) / sum(sums(arm, "exact_over_spread", step, int(k)) for k in {g["seed"] for g in gauges if g["arm"] == arm}) for step in ("small", "large")}
    if min(len(x["four"]["seeds"]), len(x["new"]["seeds"]), len(pairs)) > 1:
        out["gate"] = gate(x["four"], x["new"], x["new4"])
        out["gate"]["runs"] = {a: {k: v for k, v in y.items() if k != "gauge"} for a, y in x.items()}
        out["one_pass_wins_from_four"] = mean(float(s["new4", GATE_PULL, k, "trunk", 400, "avg", "test"]["one_pass_wins"]) for k in pairs)
        sets = {}
        for arm, set_ in home.items():
            if arm != "table":
                sets[arm] = {b: [{k: float(v) for k, v in r.items() if k not in ("arm", "part", "who", "set")} for r in looks if (r["arm"], float(r["pull"]), r["part"], r["set"], r["final"], float(r["bar"])) == (arm, GATE_PULL, "trunk", set_, "1", b)] for b in G.BARS}
        out["ahead"] = ahead(sets, out["gate"]["stand_in"])
        final = lambda arm, set_: mean(float(s[arm, GATE_PULL, k, "trunk", 800, "avg", set_]["worse_than_even"]) for k in seeds(s, arm, GATE_PULL))      # noqa: E731
        out["bad_cases"] = {f"easing costs 1.5 times or more, {a}": f"{sum(p >= 1.5 * q for p, q in zip(x[a]['eased'], x[a]['kept']))} of {len(x[a]['kept'])} runs" for a in ("four", "new")}
        out["bad_cases"] |= {f"look-ahead doubles a perfect answer's win, {a}, bar {b}": f"{sum(r['error_ahead'] >= 2 * r['error'] for r in sets[a][b])} of {len(sets[a][b])} runs" for a in sets for b in G.BARS}
        out["bad_cases"] |= {"draws with more error than even play, New on the test draws": final("new", "test"), "the same, Four on its own": final("four", "own"), "the same, Four on the test draws": final("four", "test")}
    if all(len(seeds(s, a, p)) >= 4 for a in ("four", "new") for p in G.PULLS):
        e = {a: {p: [middle(s, a, p, k, "trunk", LATE, "avg", home[a]) for k in (1, 2, 3, 4)] for p in G.PULLS} for a in ("four", "new")}
        rest = {p: json.loads(floor_file(p).read_text())["error"][-1] for p in G.PULLS}
        f = {a: {p: [mean(rest[p][slice(*(G.own_four(k) if a == "four" else G.SETS["test"]))]) for k in (1, 2, 3, 4)] for p in G.PULLS} for a in e}
        out["pulls"] = pulls(e, f) | dict(errors=e, floors=f)
    C.write(RESULTS / "t80-verdicts.json", json.dumps(out, indent=1, default=float))
    return out


def tell(out):
    r = lambda x: f"{x['ratio']:.2f} ({x['low']:.2f} to {x['high']:.2f}), {x['runs']} runs: {x['word']}"      # noqa: E731
    print(f"New: {out['learned']['value']:.3f} of even play's error on the test draws ({out['learned']['runs']} runs), {out['learned']['on_the_forty']:.3f} on the forty: {out['learned']['word']}")
    if "four" in out:
        print(f"Four: {out['four']['own']:.3f} on its own draws, {out['four']['on_the_test_draws']:.3f} on the test draws" + (f"; a table {out['table']['own']:.3f}" if "table" in out else ""))
    if "gate" in out:
        g = out["gate"]
        print(f"FOUR {g['four']['word'].upper()}\n  eased over kept      {r(g['four']['eased'])}\n  averaged over last   {r(g['four']['averaged'])}")
        o = g["new"]["gauge"]
        print(f"NEW {g['new']['word'].upper()}\n  four passes over one {r(g['new']['passes'])}\n  own over fresh, large step {o['large']:.1f} ({o['low']:.1f} to {o['high']:.1f}), small step {o['small']:.1f}: {o['word']} (over 5: {o['over_5']}, twice the small step's: {o['twice_the_small']})")
        print(f"  one pass wins {out['one_pass_wins_from_four']:+.5f} a game from four passes\n=> {g['case']}")
        n = g["on_new"]
        print(f"On New, {n['read']}:\n  eased over kept      {r(n['eased'])}. Error added {n['eased']['added_new']:.5f}, on Four {n['eased']['added_four']:.5f}. {n['eased']['says']}\n  averaged over last   {r(n['averaged'])}. {n['averaged']['says']}")
        for a in ("new", "four"):
            x = out["ahead"][a]
            print(f"Look-ahead, {a}: wins {', '.join(f'{v:.5f} at {k}' for k, v in x['wins'].items())}; bar {x['bar']}")
            if x["bar"]:
                show = lambda v: "none" if v is None else f"{v:.2f}"      # noqa: E731
                print(f"  from sunk moves {show(x['sink']['value'])} ({x['sink']['word']}), sank while poor {show(x['poor']['value'])} ({x['poor']['word']}; led at the first reading {show(x['poor']['led_at_the_first'])}), easier to beat {r(x['beaten'])}\n"
                      f"  win by jumps of one round alone, over the whole: {', '.join(f'{v:.2f}' for v in x['by_round'])}{' -> in the last round' if x['in_last_round'] else ''}")
        print("\n".join(f"=> {t}" for t in out["ahead"]["says"]) + (f"\n   {out['ahead']['scope']}" if out["ahead"]["scope"] else ""))
        print("Bad cases: " + "; ".join(f"{k}: {v if isinstance(v, str) else f'{v:.3f}'}" for k, v in out["bad_cases"].items()))
    if "pulls" in out:
        for name in ("error", "less_floor"):
            p = out["pulls"][name]
            print(f"Pulls {', '.join(map(flat, G.PULLS))}, {name}: " + "; ".join(f"{a} {', '.join(f'{v:.4f}' for v in p['means'][a])}, best {p['best'][a]:.4f}" for a in ("four", "new")) + f"; New over Four {p['shift']:.2f} ({p['band'][0]:.2f} to {p['band'][1]:.2f}): {p['word']}; New's upper three within {p['wide']:.2f}")
        print("\n".join(f"=> {t}" for t in out["pulls"]["says"]))


def check():
    """The first two New runs"""
    M = np.array(G.scored())
    even, level, own = G.error(M, G.even(M))[:G.TEST].mean(), [], []
    for k in (1, 2):
        r = Run(HOME / "parts" / f"new-{flat(GATE_PULL)}-{k}")
        level.append(statistics.median(r.error["trunk", t, "avg", "test"] for t in LATE) / even)
        g = {q: {c: sum(float(x[c]) for x in r.gauge() if x["step"] == q) for c in ("own", "fresh")} for q in ("small", "large")}
        own.append(g)
        print(f"New, seed {k}: {level[-1]:.3f} of even play's error (last weights at 800: {r.error['trunk', 800, 'last', 'test'] / even:.3f}); gauge, sums over 8 readings: " + "; ".join(f"{q} step own {v['own']:.4f}, fresh {v['fresh']:.4f}" for q, v in g.items()))
        for who in ("last", "avg"):
            print(f"  {who:4} weights at passes 100, 200, ... 800: " + " ".join(f"{r.error['trunk', t, who, 'test'] / even:.3f}" if ("trunk", t, who, "test") in r.error else "  -  " for t in range(100, 801, 100)))
    print(f"mean {mean(level):.3f}: {'at or under' if mean(level) <= LEARNED else 'OVER'} 0.35")
    for x in map(json.loads, (HOME / "took.jsonl").read_text().splitlines()):
        if x["run"] in ("new-0.01-1", "new-0.01-2") and x["part"] == "trunk":
            print(f"  {x['run']}: {x['all']:.0f} core-seconds, {x['gauge']:.0f} of them the gauge, {x['read']:.0f} the readings; {'OVER' if x['all'] > 100 else 'under'} 100")


def course(*names):
    """The solution here is the exact update at rest after eight copies at the gate's pull (error under 0.01 of even play's)"""
    for name in names:
        r = Run(HOME / "parts" / name)
        end = max(t for part, t, _ in r._where if part == "trunk")
        for set_ in ("own", "test"):
            if set_ not in r.sets:
                continue
            a, b = r.sets[set_]
            M = r.M[a:b]
            level, S = G.error(M, G.even(M)).mean(), G.rest(M, GATE_PULL)[-1]
            print(f"{name}, {'its own four draws' if set_ == 'own' else 'the 256 test draws'} (even play's error {level:.4f}); middle of passes 600 to 800, averaged: {statistics.median(r.error['trunk', t, 'avg', set_] for t in LATE) / level:.3f}")
            for who in ("last", "avg"):
                print(f"  {who:4} weights, error over even play's at passes 100 to {end}: " + " ".join(f"{r.error['trunk', t, who, set_] / level:.3f}" if ("trunk", t, who, set_) in r.error else "  -  " for t in range(100, end + 1, 100)))

            def pure(P):
                v = G.visits(P)[:, None] * (P.max(3) > 0.9)
                return " ".join(f"{v[:, :, x:y].sum() / (2 * len(P)):.2f}" for x, y in G.ROUNDS)
            P = r.policy(("trunk", end, "avg"))[a:b]
            soft = lambda k: (lambda z: z / z.sum(3, keepdims=True))(np.where(P > 0, np.maximum(P, 1e-300) ** k, 0))      # noqa: B023, E731
            print(f"  averaged weights at {end}: over 90% on one move, rounds 1 to 3: {pure(P)} (solution {pure(S)}); error with every chance to the power " + ", ".join(f"{k:g}: {G.error(M, soft(k)).mean() / level:.3f}" for k in (1, 0.5, 0.25, 0.1)) + "; "
                  f"wins a game from the solution {G.win(M, P, S).mean():+.4f}, from even play {G.win(M, P, G.even(M)).mean():+.4f} (the solution from even play {G.win(M, S, G.even(M)).mean():+.4f})", flush=True)


def sizes():
    for r in C.rows_of(RESULTS / "t80-look.csv"):
        if r["final"] == "1" and r["part"] == "trunk":
            v = {k: float(x) for k, x in r.items() if k not in ("arm", "part", "who", "set")}
            parts = [v[f"win{k}"] / v["win"] if v["win"] else math.nan for k in (1, 2, 3)]
            print(f"{r['arm']:5} pull {r['pull']:5} seed {r['seed']} {r['set']:4} bar {r['bar']:4}: jumps at {v['jumps']:.3f} of the decisions, wins {v['win']:.4f} a game ({2 * v['win'] / v['error']:.2f} of half the error); from sunk moves {v['sunk'] / v['win'] if v['win'] else math.nan:.2f}, "
                  f"sank while poor {v['poor']:.2f} (led at the first reading {v['led_first']:.2f}); easier to beat {v['error_ahead'] / v['error']:.2f}; one round's jumps alone {', '.join(f'{x:.2f}' for x in parts)}")


def taught(folder=None):
    folder = Path(folder) if folder else HOME / "taught"
    j, P = json.loads((folder / "teach.json").read_text()), np.fromfile(folder / "plays.f32", np.float32).reshape(2, 256, 2, 53, 4).astype(float)
    P /= P.sum(4, keepdims=True)
    print(f"{j['draws']} draws, {j['steps']} steps of {j['batch']} draws; {j['solving']:.0f} core-seconds of solving, {j['seconds']:.0f} of teaching; loss (KL) by tenths of the steps: " + " ".join(f"{x:.3f}" for x in j["loss"]))
    first = np.fromfile(folder / "aims.f32", np.float32, 256 * 424).reshape(256, 2, 53, 4).astype(float)
    for name, M, q in (("the test draws", np.array(G.draws(256, "test")), P[0]), ("256 it was taught on", np.array(G.draws(256, "taught", 0)), P[1])):
        level, S = G.error(M, G.even(M)).mean(), G.rest(M, GATE_PULL)[-1]
        if name != "the test draws":
            assert abs(S - first).max() < 1e-6                              # the aims are the solutions of these draws
        soft = lambda k: (lambda z: z / z.sum(3, keepdims=True))(np.where(q > 0, np.maximum(q, 1e-300) ** k, 0))      # noqa: B023, E731
        kl = np.where(S > 0, S * (np.log(np.maximum(S, 1e-300)) - np.log(np.maximum(q, 1e-300))), 0).sum(3).mean()
        print(f"  on {name}: error over even play's {G.error(M, q).mean() / level:.3f} (the aim itself {G.error(M, S).mean() / level:.3f}); to the power " + ", ".join(f"{k:g}: {G.error(M, soft(k)).mean() / level:.3f}" for k in (0.5, 0.25, 0.1)) + f"; KL {kl:.3f}; "
              f"wins a game from the solution {G.win(M, q, S).mean():+.4f}, from even play {G.win(M, q, G.even(M)).mean():+.4f}")


def floor(pull):
    M, pull = np.array(G.scored()), float(pull)
    assert pull in G.PULLS
    e = [G.error(M, P).tolist() for P in G.rest(M, pull)]
    C.write(floor_file(pull), json.dumps(dict(pull=pull, share=G.SHARE, error=e)))
    level = G.error(M, G.even(M))[:G.TEST].mean()
    print(f"pull {flat(pull)}: over even play's error after one copy to eight, test draws: " + " ".join(f"{np.mean(x[:G.TEST]) / level:.4f}" for x in e))


# ---------------------------------------------------------------- the test


def test():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + text if text else ''}", flush=True)
    # one line after the other, from both sides
    even = lambda r, n=10, wide=0.02: ([r * math.exp(wide * (-1) ** k) for k in range(n)], [1.0] * n)      # noqa: E731
    w = lambda r, lines, up=True, **k: ratios(*even(r, **k), lines, up)["word"]      # noqa: E731
    say("ratios", [w(1.31, (1.3, 1.1)), w(1.29, (1.3, 1.1)), w(1.11, (1.3, 1.1)), w(1.09, (1.3, 1.1)), w(1.5, (1.3, 1.1), wide=2.0), w(0.74, (0.75, 0.9), False), w(0.76, (0.75, 0.9), False), w(0.91, (0.75, 0.9), False), w(0.6, (0.75, 0.9), False, wide=2.0)]
        == ["repeats", "between", "between", "doesn't", "between", "repeats", "between", "doesn't", "between"], "each line, and a wide band that keeps a large ratio from passing")
    x = ratios([2, 4, 8], [1, 1, 1], (1.3, 1.1))
    say("the band", abs(x["ratio"] - 4) < 1e-12 and abs(math.log(x["high"] / 4) - 2.919986 * math.log(2) / 3 ** 0.5) < 1e-6, "2.92 standard errors for three runs, by hand")
    o = lambda large, small, wide=0.02, n=10: own_fresh([dict(large=(1.0, large + wide * (-1) ** k), small=(1.0, small + wide * (-1) ** k)) for k in range(n)])["word"]      # noqa: E731
    say("own over fresh", [o(0.1, 0.4), o(0.19, 0.6, 0.3), o(0.25, 0.8), o(0.4, 0.5), o(0.1, 0.15), o(-0.05, 0.4), o(0.1, 0.4, 0.5)] == ["repeats", "says nothing", "doesn't", "doesn't", "doesn't", "repeats", "says nothing"], "10 times; on the line with noise; 4 times; 2.5 times; not twice the small step's; nothing gained on fresh games; only noise")
    j = own_fresh([dict(large=(1.0, a), small=(1.0, 1.0)) for a in (0.1, 0.2, 0.3)])
    say("leaving out one run", abs(1 / j["low"] - (0.2 + 2.919986 * 0.1 / 3 ** 0.5)) < 1e-6, "with equal own sums it is the mean's usual band")
    base = dict(win=0.01, sunk=0.004, poor=0.7, led_first=0.1, error=0.1, error_ahead=0.2, win1=0.0, win2=0.004, win3=0.006)
    row = lambda **k: [base | k] * 9 + [base | k | dict(error_ahead=(k.get("error_ahead") or 0.2) * 1.01)]      # noqa: E731
    both = lambda n, f=None: ahead(dict(new={0.08: n, 0.04: n}, four={0.08: f or n, 0.04: f or n}), True)      # noqa: E731
    a = both(row())
    say("look-ahead, all three hold", [a["new"][k]["word"] for k in ("sink", "poor", "beaten")] == ["holds"] * 3 and a["new"]["bar"] == 0.08 and not a["new"]["in_last_round"] and all("holds on New" in t for t in a["says"]) and not a["scope"])
    a = both(row(sunk=0.0019, poor=0.39, error_ahead=0.10), row())
    say("fails on New, holds on Four", [a["new"][k]["word"] for k in ("sink", "poor", "beaten")] == ["doesn't"] * 3 and all("where positions return" in t for t in a["says"]))
    a = both(row(sunk=0.0019, poor=0.39, error_ahead=0.10))
    say("fails on both", all("it's this game" in t for t in a["says"]))
    a = both(row(sunk=0.0034, poor=0.59, error_ahead=0.14))
    say("in between", [a["new"][k]["word"] for k in ("sink", "poor", "beaten")] == ["between"] * 3 and all("sizes only" in t for t in a["says"]))
    a = both(row(poor=0.2))
    say("lost while good", any("lost while good" in t for t in a["says"]))
    a = [both(row(win3=v))["says"] for v in (0.0079, 0.0081)]
    say("in the last round", all("in the last round" not in t for t in a[0]) and sum("in the last round" in t for t in a[1]) == 3, "from four fifths of the win on")
    low = {b: [r | dict(win=v, sunk=v * 0.5) for r in row()] for b, v in ((0.08, 0.0009), (0.04, 0.002))}
    a = ahead(dict(new=low, four={b: row(win=0.0002) for b in G.BARS}), False)
    say("the bars", a["new"]["bar"] == 0.04 and a["four"]["bar"] is None and a["four"]["sink"]["word"] == "nothing to share out" and "our game only" in a["scope"])
    # pulls: errors on a parabola with a known lowest point
    p, curve = np.log(G.PULLS), lambda best, c=0.27: [math.exp(-3 + c * (math.log(q) - math.log(best)) ** 2) for q in G.PULLS]      # noqa: E731
    data = lambda f, n, c=0.27: {"four": {q: [v * (1 + 0.01 * k) for k in range(4)] for q, v in zip(G.PULLS, curve(f))}, "new": {q: [v * (1 + 0.01 * k) for k in range(4)] for q, v in zip(G.PULLS, curve(n, c))}}      # noqa: E731
    none = {a: {q: [0.0] * 4 for q in G.PULLS} for a in ("four", "new")}
    got = [pulls(data(f, n), none)["error"] for f, n in ((0.012, 0.012), (0.012, 0.023), (0.012, 0.03), (0.008, 0.025), (0.03, 0.009))]
    say("best pulls", [g["word"] for g in got] == ["same", "same", "between", "up", "down"] and all(abs(g["best"]["four"] / f - 1) < 1e-6 for g, f in zip(got, (0.012, 0.012, 0.012, 0.008, 0.03))), "the lowest points come back exactly")
    say("flat", pulls(data(0.012, 0.022, 0.3), none)["error"]["flat"] and not pulls(data(0.012, 0.012, 0.3), none)["error"]["flat"] and pulls(data(0.012, 0.022, 0.3), none)["says"][0].startswith("Flat"))
    say("the grid's edge", pulls(data(0.004, 0.012), none)["error"]["at_the_edge"] == dict(four=True, new=False) and abs(best_pull(curve(0.5))[0] / (0.05 ** 2 / 0.022) - 1) < 1e-9 and np.allclose(best_pull([1, 0.9, 0.5, 0.2]), (0.05, True)),
        "flagged; one step outside at most; the best of the four where the curve has no lowest point")
    d, bare = data(0.006, 0.02), data(0.02, 0.02)
    f = {"new": none["new"], "four": {q: [a - b for a, b in zip(d["four"][q], [0.5 * v * min(d["four"][z][0] / bare["four"][z][0] for z in G.PULLS) for v in bare["four"][q]])] for q in G.PULLS}}
    a = pulls(d, f)
    say("up from the floor alone", a["error"]["word"] == "up" and a["less_floor"]["word"] == "same" and any("Eight copies were too few" in t for t in a["says"]))
    made_up(say)
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def made_up(say):
    """Whole sets of runs written as the trainer writes them, read from the files to the verdict"""
    global HOME, RESULTS
    import tempfile
    M, there = np.array(G.scored()), np.array(G.SIDES) > 0
    level, flat_play = G.error(M, G.even(M)), G.even(M)
    best = np.where(there, G.sweep(M, flat_play)[1], -np.inf).argmax(3)[..., None] == np.arange(4)
    good = np.where(best, 1e-4, np.where(there, 1.0, 0.0))
    good /= good.sum(3, keepdims=True)                                       # even play but for the move that is best against even play: that one has all but gone
    soft = np.exp(np.where(there, np.log(np.where(there, flat_play, 1)) + np.where(there, G.sweep(M, flat_play)[1], 0) / 0.4, -np.inf))
    soft /= soft.sum(3, keepdims=True)                                       # gentle play in which nothing is rare
    kept = HOME, RESULTS
    # story: errors by arm, who plays what at the end and before, the gauge -> what has to come out
    stories = {
        "a stand-in, easing harmless on New": (dict(four=(1.7, 0.55), new=(1.02, 0.85), passes=1.7, gauge=(0.1, 0.4)), (good, good), ("stand-in for both", "Easing does no harm on New", "belongs to games that return"), ("holds", "holds")),
        "a small 2v2": (dict(four=(1.7, 0.55), new=(1.7, 0.55), passes=1.02, gauge=(0.1, 0.4)), (good, flat_play), ("A small 2v2", "first sign that it holds", "first sign that they help"), ("holds", "doesn't")),
        "like a battle": (dict(four=(1.2, 0.55), new=(1.2, 0.8), passes=1.7, gauge=(0.1, 0.4)), (soft, soft), ("Learns like a battle", "can't be said", "belongs to games that return"), ("doesn't", "none")),
        "nothing": (dict(four=(1.7, 0.95), new=(1.0, 1.0), passes=1.7, gauge=(0.5, 0.6)), (soft, soft), ("No stand-in", "Easing does no harm on New", "belongs to games that return"), ("doesn't", "none"))}
    scratch = os.environ.get("T80_SCRATCH", "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t80")
    try:
        for name, (plan, (final, before), want, moves) in stories.items():
            with tempfile.TemporaryDirectory(dir=scratch) as folder:
                HOME, RESULTS = Path(folder), Path(folder) / "results"
                rng = np.random.default_rng(1)

                def part(arm, seed, part, error, times, plays, sets):
                    d = HOME / "parts" / f"{arm}-0.01-{seed}"
                    d.mkdir(parents=True, exist_ok=True)
                    e = {k: G.error(M, P) for k, P in plays.items()}
                    rows = [dict(part=p, t=t, who=who, set=k, error=e[p, t, who][a:b].mean() if (p, t, who) in e else error(who, t) * math.exp(0.1 * rng.standard_normal())) for p, t in times for who in ("last", "avg") for k, (a, b) in sets.items()]
                    C.table(d / f"{part}.csv", rows)
                    np.stack(list(plays.values())).astype(np.float32).tofile(d / f"{part}.f32")
                    C.write(d / f"{part}.json", json.dumps(dict(sets=sets, shape=[len(plays), *M.shape[:1], 2, 53, 4], index=[list(k) for k in plays])))
                    return d
                marks = [("trunk", t) for t in range(25, 801, 25)]
                for arm, n in (("four", 10), ("new", 10), ("new4", 5)):
                    for seed in range(1, n + 1):
                        cost, averaged = plan["new" if arm == "new4" else arm]
                        luck = math.exp(0.1 * rng.standard_normal())       # a run's own level
                        sets = {k: list(v) for k, v in G.SETS.items()} | (dict(own=list(G.own_four(seed))) if arm == "four" else {})
                        end = 400 if arm == "new4" else 800
                        plays = {("trunk", 100, "last"): before, ("trunk", end, "last"): final, ("trunk", end, "avg"): final} | ({("trunk", 400, "avg"): soft} if arm == "new" else {})
                        d = part(arm, seed, "trunk", lambda who, t: 0.05 * luck * (averaged if who == "avg" else 1) * (plan["passes"] if arm == "new4" else 1), [m for m in marks if m[1] <= end] + [("trunk", t) for t in (360, 370, 380, 390)], plays, sets)      # noqa: B023
                        if arm == "new4":
                            continue
                        for b, c in (("keep", 1.0), ("eased", cost)):
                            part(arm, seed, b, lambda who, t: 0.05 * luck * c, [("first", 100), ("first", 200)] + [("second", t) for t in (20, 40, 60, 80, 100)], {("second", 100, w): final for w in ("last", "avg")}, sets)      # noqa: B023
                        big, little = plan["gauge"]
                        C.table(d / "gauge.csv", [dict(t=t, step=q, own=1.0, fresh=v + 0.01 * rng.standard_normal(), own_spread=0.2, fresh_spread=0.2, exact=0.2 * v, exact_se=0.0) for t in range(100, 801, 100) for q, v in (("small", little), ("large", big))])
                hush, sys.stdout = sys.stdout, open(os.devnull, "w")
                try:
                    score()
                    v = verdict()
                    tell(v)
                finally:
                    sys.stdout = hush
                g, h = v["gate"], v["ahead"]["new"]
                found = (g["case"], g["on_new"]["eased"]["says"], g["on_new"]["averaged"]["says"])
                x = G.Ahead(M[:256], final[:256], h["bar"] or 0.08)
                share = x.wins(x.sunk).mean() / x.wins(x.go).mean()
                near = abs(g["four"]["eased"]["ratio"] / plan["four"][0] - 1) < 0.12 and abs(g["new"]["passes"]["ratio"] / plan["passes"] - 1) < 0.2 and abs(g["new"]["gauge"]["large"] * plan["gauge"][0] - 1) < 0.1
                say(f"made-up runs, {name}", all(a in b for a, b in zip(want, found)) and (h["sink"]["word"], h["poor"]["word"]) == moves and near and abs(h["sink"]["value"] - share) < 1e-5 and abs(v["one_pass_wins_from_four"] - G.win(M[:256], soft[:256], final[:256]).mean()) < 1e-6 and ("our game only" in v["ahead"]["scope"]) != g["stand_in"],
                    f"{found[0].split('.')[0]}; planted {plan['four']}, {plan['new']}, {plan['passes']}, found {g['four']['eased']['ratio']:.2f}, {g['four']['averaged']['ratio']:.2f}, {g['on_new']['eased']['ratio']:.2f}, {g['on_new']['averaged']['ratio']:.2f}, {g['new']['passes']['ratio']:.2f}; moves {h['sink']['word']}, {h['poor']['word']}; last round {h['by_round'][2]:.2f}")
    finally:
        HOME, RESULTS = kept


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(test=test, floor=floor, check=check, course=course, sizes=sizes, taught=taught, score=score, verdict=lambda: tell(verdict()))
    if what not in stages:
        sys.exit(__doc__)
    t80_machine.begin(f"read {what} {' '.join(rest)}".strip(), tests=what == "test")
    with C.lock(90):
        good = stages[what](*rest)
    sys.exit(good is False)
