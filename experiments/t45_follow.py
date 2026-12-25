"""Topic 45, follow-ups F2 and F4 (follow-ups.md in research_topics_3/review of claude-scratch; the amendments 2, 3, 6 and 9 win over its table)

    python experiments/t45_follow.py rules      the rules on made-up levels
    python experiments/t45_follow.py match      F2: finds the table's learning rate on the six low games. Prints ONLY steps. Again until "all rates fixed"
    python experiments/t45_follow.py run        F2: the matched tables on seeds 1 to 8, then one part once more; F4: the exact update, every pass. Again until "all done"
    python experiments/t45_follow.py tables     results/t45-follow-runs.csv.gz, t45-follow-exact.csv.gz, t45-follow-tables.md
    python experiments/t45_follow.py status     parts and core-seconds

Trainer t45_learn.py, 1,000 passes, as in part 1. Raw parts: F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/follow. One process at a time. Part 1's and part 2's files are
only read.

F2, IS SPEED ENOUGH? A table whose rate makes it move as far in a pass as `own`, the network with one input an infoset. Step: `step_mixed`, geometric mean over seeds.
Matching on seeds 11 to 18: the first rate within 5% of `own`'s step wins; the first try is given, the next ones lie on lines in ln rate and ln step between the
neighbouring points known by then (the tried ones and part 1's two tables); after three tries the nearest. The rates go to follow/rates.json; `run` refuses without all
six. Verdict on seeds 1 to 8 with part 1's stored `own` runs, own over matched table: 0.8 to 1.25 speed is enough, at least 1.5 or at most 0.67 it isn't, else undecided.

F4, DOES THE EXACT UPDATE JUMP? The exact update (reference: the last policy) on part 2's 18 games, NashConv after every pass.
Rule A: a pass from 300 to 1,000 with a level above 3 times the median of the readings in the 50 passes before it. Rule B: amendment 20 of topic 45 (`on_the_way` in
t45_part2.py): a copying period's geometric mean over the multiples of 7 more than twice that of the period before, from pass 300 on. Both go over the exact update and
over the learner's stored runs, whose readings are every 7th and every 100th pass. MERGED: by rule A passes over the line that are at most 50 apart are one jump (the
median's window: until then it still holds readings from before the jump); by rule B periods in a row are one jump.
"""

import subprocess
import sys

if __name__ == "__main__" and sys.argv[1:2] == ["passes"]:                  # runs with PyTorch, started by `run`: OUT.csv GAME.json
    sys.dont_write_bytecode = True
    import os
    import time
    import t45_learn as N                                                   # sets idle priority and one thread
    out, path = sys.argv[2:]
    lev = N.run(N.L.Game(path), passes=1000, keep=range(1, 1001), ref="last")[2]
    sec = time.process_time()
    with open(out, "w") as f:
        f.write("game,t,level,seconds\n")
        for t in range(1, 1001):
            f.write(f"{os.path.basename(path)[:-5]},{t},{lev[t]:.10e},{sec:.2f}\n")
    print(f"cpu {sec:.2f}")
    sys.exit()

import json
import math
import msvcrt
import time

import t45_part2 as T                                                       # its games, levels, bands and rule B; its folders are only read

import numpy as np
import pandas as pd

G, R = T.G, T.R
HOME, RESULTS = G.HOME / "follow", G.RESULTS
MATCHING, PARTS, REPEAT, EXACT, RATES = HOME / "matching-seeds-11-18", HOME / "parts", HOME / "repeat", HOME / "exact", HOME / "rates.json"
MOST = 0.7 * 3600                                                           # core-seconds for both together
LOW = ["40228", "84636", "35482", "92571", "62889", "23030"]
START = dict(zip(LOW, (0.0092, 0.0205, 0.0198, 0.0190, 0.0212, 0.0204)))
KNOWN = {"table": 0.003333, "table03": 0.03}                                # part 1's tables
TRY_SEEDS, SEEDS, NEAR, TRIES = range(11, 19), range(1, 9), 0.05, 3
SEEN = "0.72, by game 0.59 to 0.85"                                         # read off part 1's two tables before this run


class Meter(G.Meter):
    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def held_up(more):
    """Why a part of `more` core-seconds may not start, or None"""
    if now := T.log():
        return f"STOP: the training {now.parent.name} is running"
    if spent() + more > MOST:
        return f"STOP: {spent() / 60:.1f} core-minutes spent, the next part would cross 0.7 core-hours"
    return "45 seconds" if time.time() - G.BEGUN > G.PAUSE else None


def make(out, more, meter, start):
    """One part, unless it is there; returns why not"""
    if out.exists():
        return None
    meter.write()
    if why := held_up(more):
        return why
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    start(tmp)
    tmp.replace(out)
    meter.write()
    return None


def json_of(short):
    return G.HOME / "games" / f"signal_seed_{short}.json"


def train(out, short, spec, seeds, more, meter):
    return make(out, more, meter, lambda tmp: G.torch(tmp, json_of(short), ",".join(map(str, seeds)), 1000, spec))


# ---------------------------------------------------------------- F2: matching, by steps alone


def step(file):
    """Geometric mean over seeds; reads no level"""
    d = pd.read_csv(file, usecols=["seed", "t", "step_mixed"])
    return float(np.exp(np.log(d[d.t == d.t.max()].step_mixed).mean()))


def next_rate(points, target):
    """points: (rate, step). The rate at which the line in ln rate and ln step between the neighbours of the target reaches it"""
    p = sorted((math.log(s), math.log(r)) for r, s in points)
    k = min(max(sum(s <= math.log(target) for s, _ in p), 1), len(p) - 1)
    (a, x), (b, y) = p[k - 1], p[k]
    return float(f"{math.exp(x + (y - x) * (math.log(target) - a) / (b - a)):.3g}")


def table_file(folder, short, rate, seeds):
    return folder / f"signal_seed_{short}-table{rate:g}-{seeds[0]}-{seeds[-1]}.csv"


def own_file(short):
    """`own` on seeds 11 to 18; part 1's blind spread has it for one game"""
    name = f"signal_seed_{short}-own-11-18.csv"
    return R.SPREAD / name if (R.SPREAD / name).exists() else MATCHING / name


def search(short, target, tried):
    """The rate to try next, or None if one fits or the tries are used up; tried: (rate, step) in order"""
    if not tried:
        return START[short]
    if abs(tried[-1][1] / target - 1) <= NEAR or len(tried) == TRIES:
        return None
    old = pd.read_csv(RESULTS / "t45-runs.csv.gz", usecols=["game", "variant", "step_mixed"])
    old = old[old.game == f"signal_seed_{short}"].groupby("variant").step_mixed.apply(lambda x: math.exp(np.log(x).mean()))
    return next_rate(tried + [(r, old[v]) for v, r in KNOWN.items()], target)


def match(meter):
    fixed = {}
    for g in LOW:
        if why := train(own_file(g), g, "own=kind:own", TRY_SEEDS, 95, meter):
            return print(f"{len(fixed)} of 6 rates fixed, {spent() / 60:.1f} core-minutes; stopped: {why}")
        target, tried = step(own_file(g)), []
        while (rate := search(g, target, tried)) is not None:
            out = table_file(MATCHING, g, rate, TRY_SEEDS)
            if why := train(out, g, f"table{rate:g}=kind:table,rate:{rate:g}", TRY_SEEDS, 60, meter):
                return print(f"{len(fixed)} of 6 rates fixed, {spent() / 60:.1f} core-minutes; stopped: {why}")
            tried.append((rate, step(out)))
        best = min(tried, key=lambda x: abs(math.log(x[1] / target)))
        fixed[g] = dict(rate=best[0], step=best[1], own=target, within=abs(best[1] / target - 1) <= NEAR, tried=tried)
        print(f"{g}: own's step {target:.4f}; tried " + ", ".join(f"rate {r:g} step {s:.4f} ({s / target:.3f} of own's)" for r, s in tried) + f"; taken {best[0]:g}" + ("" if fixed[g]["within"] else ", NOT within 5%"))
    if not RATES.exists():
        RATES.write_text(json.dumps(fixed, indent=1))
    print(f"all rates fixed, {spent() / 60:.1f} core-minutes")


# ---------------------------------------------------------------- the runs that count


def rates():
    if not RATES.exists():
        raise SystemExit("not all six rates are fixed yet: `match` first")
    return {g: x["rate"] for g, x in json.loads(RATES.read_text()).items()}


def exact_run(tmp, short):
    p = subprocess.run([G.TORCH, "-W", "ignore", __file__, "passes", str(tmp), str(json_of(short))], capture_output=True, text=True, creationflags=0x40)
    if p.returncode:
        raise RuntimeError(p.stderr[-800:])


def eighteen():
    return [R.short(T.stem(g)) for g in T.games().game]


def run(meter):
    r = rates()
    todo = [(table_file(PARTS, g, r[g], SEEDS), 60, g) for g in LOW] + [(table_file(REPEAT, LOW[-1], r[LOW[-1]], SEEDS), 60, LOW[-1])]
    todo += [(EXACT / f"signal_seed_{g}.csv", 10, g) for g in eighteen()] + [(REPEAT / f"signal_seed_{eighteen()[0]}.csv", 10, eighteen()[0])]
    for k, (out, more, g) in enumerate(todo):
        why = train(out, g, f"table{r[g]:g}=kind:table,rate:{r[g]:g}", SEEDS, more, meter) if "-table" in out.name else make(out, more, meter, lambda tmp: exact_run(tmp, g))
        if why:
            return print(f"{k} of {len(todo)} parts there, {spent() / 60:.1f} core-minutes; stopped: {why}")
    print(f"all done, {spent() / 60:.1f} core-minutes; now `tables`")


# ---------------------------------------------------------------- the rules


def verdict(x):
    return "speed is enough" if 0.8 <= x <= 1.25 else "speed isn't enough" if x >= 1.5 or x <= 0.67 else "undecided"


def over_median(t, level):
    """For every reading from pass 300 on: (pass, level over the median of the readings in the 50 passes before, how many those are)"""
    t, level = np.asarray(t), np.asarray(level, float)
    out = []
    for i in np.flatnonzero(t >= 300):
        before = level[(t >= t[i] - 50) & (t < t[i])]
        out.append((int(t[i]), float(level[i] / np.median(before)), len(before)))
    return out


def merged(passes, apart):
    """Groups of passes in which neighbours are at most `apart` from each other"""
    out = []
    for t in passes:
        if out and t - out[-1][-1] <= apart:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def rule_a(d):
    """(game, variant, seed, first pass, last pass, passes over the line, largest factor, its pass) of every merged jump"""
    out = []
    for (g, v, s), x in d.groupby(["game", "variant", "seed"], sort=False):
        f = {t: y for t, y, _ in over_median(x.t, x.level) if y > 3}
        for j in merged(sorted(f), 50):
            top = max(j, key=f.get)
            out.append((g, v, s, j[0], j[-1], len(j), f[top], top))
    return out


def rule_b(d):
    """(game, variant, seed, first pass after the lower period, periods, largest factor) of every merged jump, and how many there are unmerged"""
    way, out = {}, []
    for g, v, s, t, f in T.on_the_way(d):
        way.setdefault((g, v, s), {})[t] = f
    for k, f in way.items():
        out += [(*k, j[0], len(j), max(f[t] for t in j)) for j in merged(sorted(f), T.PERIOD)]
    return out, sum(map(len, way.values()))


def largest_step(x):
    """Rule B's largest factor between neighbouring periods from pass 300 on, and the pass between them"""
    x = x[x.t % 7 == 0]
    m = np.log(x.level).groupby((x.t - 1) // T.PERIOD).mean()
    return max((math.exp(m[p] - m[p - 1]), int(p) * T.PERIOD) for p in m.index if p >= 3)


def place(t):
    """Which pass of its copying period; the copy is made after the 100th"""
    return (t - 1) % T.PERIOD + 1


def rules():
    ok = [verdict(x) == w for x, w in ((0.8, "speed is enough"), (1.0, "speed is enough"), (1.25, "speed is enough"), (1.5, "speed isn't enough"), (3, "speed isn't enough"), (0.67, "speed isn't enough"), (0.2, "speed isn't enough"),
                                      (0.79, "undecided"), (0.68, "undecided"), (1.26, "undecided"), (1.49, "undecided"))]
    # own / table with a known ratio, through the same functions as the real ones
    d = pd.DataFrame([dict(game=g, variant=v, seed=s, level=f * (k + 1) * (1 + 0.1 * s)) for k, g in enumerate("abcdef") for v, f in (("own", 0.72), ("matched", 1.0)) for s in SEEDS])
    z = R.pairs(d, "own", "matched", list("abcdef"))
    ok += [abs(R.ratio(z)[0] - 0.72) < 1e-12, all(abs(b - 0.72) < 1e-12 for b in R.band(z)), sum(int((x > 0).sum()) for x in z.values()) == 0, all(len(x) == 8 for x in z.values())]
    # rates: on a power law the first line already hits; on a bent curve three tries get within 5%; the neighbours are the right ones
    ok += [abs(next_rate([(0.003333, 2 * 0.003333 ** 0.8), (0.03, 2 * 0.03 ** 0.8)], 2 * 0.01 ** 0.8) / 0.01 - 1) < 0.01, next_rate([(1, 1), (2, 2), (4, 8), (8, 16)], 4) == 2.83]
    # rule A at every pass
    t = np.arange(1, 1001)
    def f(**at):
        x = np.ones(1000)
        for k, y in at.items(): x[t >= int(k[1:])] = y
        return pd.DataFrame(dict(game="g", variant="v", seed=1, t=t, level=x))
    a = rule_a(f(p401=3.01))
    ok += [len(a) == 1 and a[0][3:6] == (401, 425, 25) and abs(a[0][6] - 3.01) < 1e-9, rule_a(f(p401=2.99)) == [], rule_a(f(p401=3.0)) == [], rule_a(f(p200=9)) == []]
    ok += [[x[3] for x in rule_a(f(p351=4, p352=1, p395=4, p396=1, p900=4))] == [351, 900], [x[3] for x in rule_a(f(p351=4, p352=1, p402=4, p403=1))] == [351, 402], rule_a(f(p300=5))[0][3] == 300]
    ok += [all(n == 50 for _, _, n in over_median(t, np.ones(1000))), len(over_median(t, np.ones(1000))) == 701, merged([1, 51, 102], 50) == [[1, 51], [102]]]
    marks = np.array([u for u in t if u % 7 == 0 or u % 100 == 0])
    n = {n for _, _, n in over_median(marks, np.ones(len(marks)))}
    ok += [n == {len([u for u in marks if x - 50 <= u < x]) for x in marks if x >= 300}]
    # rule B with periods in a row, its largest step, the place in the period
    b, all_b = rule_b(f(p401=3, p501=7, p801=15))
    ok += [[x[3:5] for x in b] == [(400, 2), (800, 1)], all_b == 3, abs(largest_step(f(p401=3, p501=7))[0] - 3) < 1e-9 and largest_step(f(p401=3, p501=7))[1] == 400, (place(301), place(400), place(401)) == (1, 100, 1)]
    print(f"{'ok  ' if all(ok) else 'FAIL'} rules of F2 and F4: {sum(map(bool, ok))} of {len(ok)} checks on made-up levels")
    T.rule_tests()


# ---------------------------------------------------------------- tables


def same(a, b):
    """Two files line by line without the last column, the seconds"""
    x, y = ([line.rsplit(",", 1)[0] for line in open(f)] for f in (a, b))
    return x == y and len(x) > 1, len(x) - 1


def f2():
    r, info = rates(), json.loads(RATES.read_text())
    names = [f"signal_seed_{g}" for g in LOW]
    mine = pd.concat([R.read(PARTS).assign(set="verdict, seeds 1 to 8"), R.read(MATCHING).assign(set="matching, seeds 11 to 18")])
    assert set(mine[mine.set.str.startswith("verdict")].variant) == {f"table{x:g}" for x in r.values()}
    old = pd.read_csv(RESULTS / "t45-runs.csv.gz")
    new = mine[mine.set.str.startswith("verdict")].assign(variant="matched")
    runs = pd.concat([new, old[old.game.isin(names) & old.variant.isin(["own", "table", "table03"])]])
    z = R.pairs(runs, "own", "matched", names)
    assert all(len(x) == 8 for x in z.values())
    x, each = R.ratio(z)
    lo, hi = R.band(z)
    gone, rest = R.without_extreme(z)
    steps = np.log(runs.set_index(["variant", "game", "seed"]).step_mixed).groupby(level=[0, 1]).mean()
    levels = np.log(runs.set_index(["variant", "game", "seed"]).level).groupby(level=[0, 1]).mean()
    line = {g: levels["own", g] - np.interp(steps["own", g], [steps["table", g], steps["table03", g]], [levels["table", g], levels["table03", g]]) for g in names}
    out = ["## F2: is speed enough for the lag? `own` over a table with its step", ""]
    out += R.grid(["Ratio", "Value", "90% band, games and seeds", "Standard error of ln over seeds alone", "Games above 1", "Pairs above 1", "Without the most extreme game", "Median over seeds", "Verdict by rule"],
                  [["own / matched table", f"**{x:.3f}**", f"{lo:.2f} to {hi:.2f}", f"{R.seed_error(z):.3f}", f"{int((each > 1).sum())} of 6", f"{sum(int((v > 0).sum()) for v in z.values())} of 48", f"{rest:.3f} ({R.short(gone)})", f"{T.by_median(z):.3f}",
                    f"**{verdict(x)}**" if not runs.bad.any() else "**open**, a bad reading"]])
    out += [f"The whole band is below 1: **{'yes' if hi < 1 else 'no'}**. Seen before the run, read off part 1's two tables: {SEEN} (worked out again here: {math.exp(np.mean(list(line.values()))):.3f}, by game {math.exp(min(line.values())):.2f} to {math.exp(max(line.values())):.2f}).", ""]
    rows = []
    for g in LOW:
        n, i = f"signal_seed_{g}", info[g]
        so, sm = math.exp(steps["own", n]), math.exp(steps["matched", n])
        rows.append([g, f"{i['rate']:g}", len(i["tried"]), f"{i['own']:.4f}", f"{i['step']:.4f}", f"{i['step'] / i['own']:.3f}", f"{so:.4f}", f"{sm:.4f}", f"{sm / so:.3f}", f"{math.exp(z[n].mean()):.3f}", f"{int((z[n] > 0).sum())} of 8", f"{math.exp(line[n]):.2f}"])
    every = math.exp(np.mean([steps["matched", n] - steps["own", n] for n in names]))
    out += R.grid(["Game", "Rate", "Rates tried", "own's step, 11 to 18", "table's", "table / own", "own's step, 1 to 8", "table's", "table / own", "own / matched, level", "Pairs above 1", "Seen before"], rows)
    out += [f"Steps on seeds 1 to 8, table over own, all games: {every:.3f}. Rates within 5% on seeds 11 to 18: {sum(i['within'] for i in info.values())} of 6.", ""]
    out += [f"Runs with a reading that is nan or not positive: {int((runs.bad > 0).sum())}. Seconds a run: {mine.groupby(mine.variant.str.startswith('own').map({True: 'own', False: 'table'})).seconds.mean().round(1).to_dict()}.", ""]
    return out, mine


def f4():
    names = eighteen()
    d = pd.concat([pd.read_csv(EXACT / f"signal_seed_{g}.csv") for g in names]).assign(variant="exact", seed=0)
    match = lines = 0
    for g in names:                                                         # the levels stored in part 1, as text
        x = {(k[1], k[2]) for k in (line.strip().split(",") for line in open(EXACT / f"signal_seed_{g}.csv"))}
        y = [line.strip().split(",") for line in open(G.HOME / "exact" / f"signal_seed_{g}.csv")][1:]
        lines += len(y)
        match += sum((k[4], k[5]) in x for k in y)
    learner = T.raw(T.PARTS, [f"signal_seed_{g}" for g in names], T.VARIANTS)
    learner = learner[(learner.t % 7 == 0) | (learner.t % 100 == 0)].sort_values(["variant", "game", "seed", "t"])
    rows, named = [], []
    for v, x, n in [("exact update, every pass", d, 18), ("exact update, the learner's passes", d[(d.t % 7 == 0) | (d.t % 100 == 0)], 18)] + [(v, learner[learner.variant == v], 72) for v in T.VARIANTS]:
        a, (b, all_b) = rule_a(x), rule_b(x)
        on = lambda y: f"{len({k[0] for k in y})}" + (f" ({', '.join(dict.fromkeys(R.short(k[0]) for k in y))})" if y else "")
        rows.append([v, n, len({k[:3] for k in a}), len(a), on(a), len({k[:3] for k in b}), len(b), all_b, on(b)])
        if v != "exact update, the learner's passes":
            named += [["A", v, R.short(k[0]), k[2] or "", f"{k[3]} to {k[4]}" if k[4] > k[3] else k[3], k[5], f"{k[6]:.2f} at {k[7]}", place(k[7])] for k in a] + [["B", v, R.short(k[0]), k[2] or "", f"after {k[3]}", k[4], f"{k[5]:.2f}", ""] for k in b]
    some = {n for (_, _, _), x in learner[learner.seed == 1].groupby(["game", "variant", "seed"]) for _, _, n in over_median(x.t, x.level)}
    out = ["## F4: does the exact update jump?", "", f"Rule A: from pass 300 on, a level above 3 times the median of the readings in the 50 passes before ({min(some)} to {max(some)} readings for the learner, 50 for the exact update). Rule B: a copying period's mean level more than twice that of the period before. Merged as described in `t45_follow.py`.", ""]
    out += R.grid(["What", "Runs", "A: runs with a jump", "A: jumps", "A: on games", "B: runs with a jump", "B: jumps, merged", "B: unmerged", "B: on games"], rows)
    out += [f"Levels at the passes stored in part 1 (`t45/exact`): {match} of {lines} the same in all printed digits.", "", "### The exact update's largest rise by game, from pass 300 on", ""]
    big = []
    for g in names:
        x = d[d.game == f"signal_seed_{g}"]
        t, f, _ = max(over_median(x.t, x.level), key=lambda k: k[1])
        s, p = largest_step(x)
        big.append([g, f"{f:.2f}", t, place(t), f"{s:.2f}", f"{p - 99} to {p} against {p + 1} to {p + 100}"])
    out += R.grid(["Game", "A: level over the median", "at pass", "which pass of its copying period", "B: period over the one before", "Periods"], big)
    out += ["### The jumps, by name", ""] + (R.grid(["Rule", "Variant", "Game", "Seed", "Passes", "Passes or periods over the line", "Largest factor", "Which pass of its copying period"], named) if named else ["None.", ""])
    return out, d


def tables():
    if any(not x.exists() for x in [table_file(PARTS, g, rates()[g], SEEDS) for g in LOW] + [EXACT / f"signal_seed_{g}.csv" for g in eighteen()]):
        raise SystemExit("not all runs are done")
    one, runs = f2()
    two, exact = f4()
    runs.to_csv(RESULTS / "t45-follow-runs.csv.gz", index=False)
    exact[["game", "t", "level"]].to_csv(RESULTS / "t45-follow-exact.csv.gz", index=False)
    out = ["# Topic 45, follow-ups F2 and F4, tables", "", "Written by `experiments/t45_follow.py tables`; how each number is made is described there.", ""] + one + two + ["## Parts made twice", ""]
    for f in sorted(REPEAT.glob("*.csv")):
        good, n = same(f, (PARTS if "-table" in f.name else EXACT) / f.name)
        out += [f"- `{f.stem}`: {n} lines, {'the same bit for bit' if good else 'NOT the same'} without the seconds."]
    out += ["", f"{spent() / 60:.1f} core-minutes in all."]
    (RESULTS / "t45-follow-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def status():
    print(f"{spent() / 60:.1f} of {MOST / 60:.0f} core-minutes; matching {len(list(MATCHING.glob('*.csv')))} parts, tables {len(list(PARTS.glob('*.csv')))} of 6, exact {len(list(EXACT.glob('*.csv')))} of 18; may something start? {held_up(0) or 'yes'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("rules", "match", "run", "tables", "status"):
        sys.exit(__doc__)
    G.idle()
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    if what == "status":
        sys.exit(status())
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    meter = Meter(what)
    {"match": match, "run": run}[what](meter) if what in ("match", "run") else {"rules": rules, "tables": tables}[what]()
