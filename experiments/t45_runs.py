"""Topic 45: why a small network lags on a game with a very low error

    python experiments/t45_runs.py test       t45_tests.py, the verdict code on made-up levels, the exact levels against topic 29's program         (4 minutes)
    python experiments/t45_runs.py level      stores the seconds an iteration of the ML session's training while nothing of ours runs
    python experiments/t45_runs.py spread     amendment 3: the low game of rank 3, seeds 11 to 18. Prints ONLY how far one seed's ln ratio spreads. Again until "all done"
    python experiments/t45_runs.py run        phase 2, the verdict runs, in the order of amendments 1 and 11; only if GO is True. Again until "all done" or a stop
    python experiments/t45_runs.py tables     results/t45-runs.csv.gz, results/t45-tables.md: verdicts, bands, counts of games
    python experiments/t45_runs.py status     parts, core-seconds, the ML session's pace

Plan and amendments 1 to 11: research_topics_3/45-why-the-network-lags.md in claude-scratch. Games and groups: t45_games.py. Trainer: t45_learn.py (1,000 passes,
50,000 games a pass). One raw part per game, variant and block of seeds in F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/parts; the spread's lie in their own folder,
count for no verdict and are never read by `tables`.

LEVEL of a run: geometric mean of the last policy's NashConv over the readings after pass 800 at multiples of 7. RATIO of two variants: geometric mean over the
seeds both have, then over the group's six games. *Band*: 90%, 20,000 resamplings of the games and, within each, of the seeds. *Standard error over seeds*: of the
ln ratio, for these six games. *Without the most extreme game*: the one whose ln ratio is farthest from the mean of the six. A run with a reading that is nan or
not positive is kept and named, and a verdict that needs it stays open.

VERDICTS on the low group, by LINES and `verdict`: P1 confirmed if table03/table is at least 1.4 and own/table03 between 0.8 and 1.25, against if the first is at
most 1.1 or the second at least 1.5. P2, own/ownmean: at least 1.2 and above 1 on 5 of 6 games; against at most 1.05. P3, netmean/ownmean: at least 1.15 and above 1
on 5 of 6; against at most 1.05. Else undecided. Without a verdict, both groups: net/netmean, net/netema. The ordinary group runs seeds 1 to 4 of all three
variants first, then 5 to 8 game by game, so that running out of time costs seeds and not a variant (amendment 11).

STOPS: the low group's geometric mean exact level above a quarter of the ordinary group's (nothing starts); table03/table at 1.1 or less after the first stage; 2
core-hours, spent or probably crossed by the next part (`guess`); the ML session's training more than 5% slower than its stored level, or a new training without one.
"""

import json
import math
import msvcrt
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import t45_games as G                                                       # first: sets what the lab's modules read

import numpy as np
import pandas as pd

HOME, RESULTS = G.HOME, G.RESULTS
GO = False                                                                  # was True for the verdict runs of 2026-12-24, which ended at the 2 core-hour limit
VARIANTS = {"table": "kind:table", "table03": "kind:table,rate:0.03", "table03mean": "kind:table,rate:0.03,ref:mean", "own": "kind:own", "ownmean": "kind:own,ref:mean",
            "net": "", "netmean": "ref:mean", "netema": "ref:ema,decay:0.99"}
FIRST = [("low", "table"), ("low", "table03")]
REST = [("low", v) for v in ("own", "ownmean", "netmean", "net", "table03mean", "netema")] + [("both", "exact")]
LAST = ("net", "netmean", "netema")                                         # on the ordinary group
FAMILY = {v: "table" if v.startswith("table") else "own" if v.startswith("own") else "net" for v in VARIANTS}
SEEDS, SPREAD_SEEDS, PASSES = range(1, 9), range(11, 19), 1000
PARTS, SPREAD, DELAYED, REPEAT = HOME / "parts", HOME / "spread-counts-for-no-verdict", HOME / "delayed", HOME / "repeat"
AGAIN = (3, "netema")                                                       # the part run twice: this rank of the low group, this variant, its first block
SPREAD_VARIANTS = ["table", "table03", "own", "ownmean", "netmean", "net"]
PAIRS = [("table03", "table"), ("own", "table03"), ("own", "ownmean"), ("netmean", "ownmean"), ("net", "netmean")]
KINDS = ["last", "mean", "logs:0.99", "probs:0.99"]                         # what the exact update copies
LINES = dict(P1=dict(first=(1.4, 1.1), second=(0.8, 1.25, 1.5)), P2=(1.2, 1.05, 5), P3=(1.15, 1.05, 5))
NO_EFFECT, LOCK = 1.1, threading.Lock()


# ---------------------------------------------------------------- runs


def games(group=None):
    """The twelve; stops if there are no groups or they are too alike"""
    d = pd.read_csv(G.TABLE, keep_default_na=False, na_values={"exact": [""], "rank": [""], "infosets": [""]})
    d = d[d.group != ""].sort_values("rank")
    if d.group.value_counts().to_dict() != {"low": 6, "ordinary": 6}:
        raise SystemExit("STOP: t45-games.csv has no two groups of six")
    if (ratio := G.mean(d, "low") / G.mean(d, "ordinary")) > 0.25:
        raise SystemExit(f"STOP: the low group's level is {ratio:.2f} of the ordinary group's, more than a quarter")
    return d if group is None else d[d.group == group]


def blocks(nodes, seeds, most=8):
    """About a minute or two a part"""
    size = min(most, 8 if nodes <= 1500 else 4 if nodes <= 5000 else 2)
    return [list(seeds)[k:k + size] for k in range(0, len(seeds), size)]


def part(folder, game, variant, seeds):
    return folder / f"{G.json_of(game).stem}-{variant}-{seeds[0]}-{seeds[-1]}.csv"


def training(folder, game, variant, seeds, passes=PASSES):
    return part(folder, game, variant, seeds), lambda tmp: G.torch(tmp, G.json_of(game), ",".join(map(str, seeds)), passes, f"{variant}={VARIANTS[variant]}")


def delayed(game):
    return DELAYED / f"{G.json_of(game).stem}.csv", lambda tmp: G.torch("exact", tmp, G.json_of(game), PASSES, *KINDS)


def jobs_of(stage):
    out = []
    for group, v in stage:
        for g in games(None if group == "both" else group).itertuples():
            out += [delayed(g.game)] if v == "exact" else [training(PARTS, g.game, v, b) for b in blocks(g.nodes, SEEDS)]
    return out


def last_jobs():
    """The ordinary group: seeds 1 to 4 by variant, then 5 to 8 by game (amendment 11)"""
    d = games("ordinary")
    return [training(PARTS, g.game, v, b) for v in LAST for g in d.itertuples() for b in blocks(g.nodes, SEEDS[:4], 4)] + \
           [training(PARTS, g.game, v, b) for g in d.itertuples() for b in blocks(g.nodes, SEEDS[4:], 4) for v in LAST]


def again_job():
    g = games("low").iloc[AGAIN[0] - 1]
    return training(REPEAT, g.game, AGAIN[1], blocks(g.nodes, SEEDS)[0])


def same_again():
    """The repeated part against the first one, line by line without the seconds"""
    out = again_job()[0]
    a, b = ([x.rsplit(",", 1)[0] for x in open(f)] for f in (out, PARTS / out.name))
    return out.stem, a == b and len(a) > 1, len(a) - 1


def guess(out):
    """Core-seconds a part will probably take: from the same game's finished runs of the variant, else of its family, else from the game's size"""
    if out.parent == DELAYED:
        return 15.0
    stem, variant, first, last = out.stem.rsplit("-", 3)
    seen = {"same": [], "family": []}
    for f in [*PARTS.glob(f"{stem}-*.csv"), *SPREAD.glob(f"{stem}-*.csv")]:
        v = f.stem.rsplit("-", 3)[1]
        if FAMILY[v] == FAMILY[variant]:
            seen["same" if v == variant else "family"].append(float(pd.read_csv(f, usecols=["seconds"], nrows=1).seconds.iloc[0]))
    if not (each := seen["same"] or seen["family"]):
        g = json.loads((HOME / "games" / f"{stem}.json").read_text())      # a rough fit to runs on topic 29's games
        a, b, c = {"table": (4.4, 0.003, 0.002), "own": (6.4, 0.0045, 0.06), "net": (6.4, 0.0045, 0.018)}[FAMILY[variant]]
        each = [a + b * len(g["value"]) + c * len(g["player"])]
    return (int(last) - int(first) + 1) * float(np.mean(each)) + 4


def crossing(running, more):
    """Core-seconds in the end if this part starts now"""
    return G.spent() + sum(max(0, g - (time.time() - t)) for t, g in running.values()) + more


def together(jobs, meter):
    """Two at a time; finished parts aren't made again; nothing new after 45 seconds or for a reason of G.held_up"""
    said, running = set(), {}

    def go(job):
        out, make = job
        if out.exists():
            return True
        with LOCK:
            meter.write()
            why = G.held_up()
            if not (why or said) and (end := crossing(running, guess(out))) > G.MOST:
                why = f"{out.stem} would probably cross the 2 core-hours ({end / 60:.1f} core-minutes)"
            if not (why or said):
                running[out] = time.time(), guess(out)
        if why or said:
            said.add(why or next(iter(said)))
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        try:
            make(tmp)
        except RuntimeError as e:
            said.add(f"{out.stem} failed: {e}")
            return False
        finally:
            with LOCK:
                running.pop(out)
        tmp.replace(out)
        return True
    with ThreadPoolExecutor(2) as pool:
        done = list(pool.map(go, jobs))
    meter.write()
    print(f"{sum(done)} of {len(done)} parts there, {G.spent() / 60:.1f} core-minutes so far, {time.time() - G.BEGUN:.0f} s" + (": all done" if all(done) else f"; stopped: {'; '.join(said)}"), flush=True)
    return all(done)


def read(folder):
    """One row a run. `bad`: readings that are nan or not positive; if one is in the last fifth, the run has no level"""
    d = pd.concat([pd.read_csv(p) for p in sorted(folder.glob("*.csv"))])
    rows = []
    for (game, v, seed), x in d.groupby(["game", "variant", "seed"], sort=False):
        assert len(x) == len({t for t in range(1, x.passes.iloc[0] + 1) if t % 7 == 0 or t % 100 == 0}), (game, v, seed)
        ok = x.level > 0
        late = ok[(x.t > 0.8 * x.passes) & (x.t % 7 == 0)]
        rows.append(dict(game=game, variant=v, seed=seed, level=G.level(x) if late.all() else math.nan, bad=int((~ok).sum()), step_mixed=x.sort_values("t").step_mixed.iloc[-1], seconds=x.seconds.iloc[0]))
    return pd.DataFrame(rows)


def pairs(runs, a, b, names):
    """ln ratio of two variants: game -> one number for every seed both have"""
    x, out = np.log(runs.set_index(["variant", "game", "seed"]).level.sort_index()), {}
    for g in names:
        both = sorted(set(x[a, g].index) & set(x[b, g].index))
        out[g] = (x[a, g][both] - x[b, g][both]).values
    return out


def stems(group):
    return [G.json_of(g).stem for g in games(group).game]


# ---------------------------------------------------------------- the spread between seeds, blind


def spread(meter):
    g = games("low").iloc[2]
    SPREAD.mkdir(parents=True, exist_ok=True)
    (SPREAD / "NOTE.txt").write_text("Topic 45, amendment 3: these runs only measure how far seeds differ. They count for no verdict, and nobody has looked at their levels.\n")
    if not together([training(SPREAD, g.game, v, b) for v in SPREAD_VARIANTS for b in blocks(g.nodes, SPREAD_SEEDS)], meter):
        return
    d = read(SPREAD)
    print(f"{g.game}, seeds {SPREAD_SEEDS[0]} to {SPREAD_SEEDS[-1]}: standard deviation of one seed's ln ratio (its standard error), and over the root of 48")
    for a, b in PAIRS:
        z = pairs(d, a, b, [G.json_of(g.game).stem])[G.json_of(g.game).stem]
        assert len(z) == 8
        print(f"  {a + '/' + b:18} {z.std(ddof=1):.3f} ({z.std(ddof=1) / math.sqrt(14):.3f})   {z.std(ddof=1) / math.sqrt(48):.3f}")
    print("seconds a run:", d.groupby("variant", sort=False).seconds.mean().round(1).to_dict())


# ---------------------------------------------------------------- phase 2


def verdict(name, x, y=None):
    """By rule. x, y: (ratio, ratios by game)"""
    if name == "P1":
        (sure, no), (low, high, off) = LINES["P1"]["first"], LINES["P1"]["second"]
        return "against" if x[0] <= no or y[0] >= off else "confirmed" if x[0] >= sure and low <= y[0] <= high else "undecided"
    sure, no, count = LINES[name]
    return "against" if x[0] <= no else "confirmed" if x[0] >= sure and (x[1] > 1).sum() >= count else "undecided"


def ratio(z):
    each = np.array([x.mean() for x in z.values()])
    return float(np.exp(each.mean())), np.exp(each)


def band(z, draws=20_000):
    """90%, over games and the seeds within each"""
    r, x = np.random.default_rng(45), list(z.values())
    if not all(np.isfinite(v).all() for v in x):
        return math.nan, math.nan
    g, means = r.integers(len(x), size=(draws, len(x))), np.empty((draws, len(x)))
    for k, v in enumerate(x):
        at = g == k
        means[at] = v[r.integers(len(v), size=(at.sum(), len(v)))].mean(axis=1)
    return tuple(np.exp(np.quantile(means.mean(axis=1), [0.05, 0.95])))


def seed_error(z):
    """Standard error of the ln ratio over seeds alone"""
    return math.sqrt(sum(x.var(ddof=1) / len(x) for x in z.values())) / len(z)


def without_extreme(z):
    """The game farthest from the mean of the ln ratios, and the ratio without it"""
    each = {g: x.mean() for g, x in z.items()}
    middle = np.mean(list(each.values()))
    out = max(each, key=lambda g: abs(each[g] - middle))
    return out, float(np.exp(np.mean([v for g, v in each.items() if g != out])))


def stopped(runs):
    """The stop after `table` and `table03`"""
    x = ratio(pairs(runs, "table03", "table", stems("low")))[0]
    if math.isnan(x):
        return "STOP: a run of table or table03 has no level, so the first stop can't be decided"
    return f"STOP: table03 over table is {x:.3f}, at most {NO_EFFECT}: these games don't show the effect" if x <= NO_EFFECT else None


def run(meter):
    if not GO:
        raise SystemExit("phase 2 waits for the coordinating session: GO is False")
    if not together(jobs_of(FIRST), meter):
        return
    if why := stopped(read(PARTS)):
        raise SystemExit(why)
    for jobs in (jobs_of(REST), [again_job()], last_jobs()):
        if not together(jobs, meter):
            return
    print("phase 2: all done; now `tables`")


def short(stem):
    return stem.replace("signal_seed_", "")


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|", *("| " + " | ".join(map(str, x)) + " |" for x in rows), ""]


def tables():
    runs, every = read(PARTS), games()
    runs.to_csv(RESULTS / "t45-runs.csv.gz", index=False)
    low, ordinary, full = stems("low"), stems("ordinary"), len(SEEDS)
    count = runs.groupby(["variant", "game"]).seed.nunique()
    has = lambda v, names, n: all(count.get((v, g), 0) >= n for g in names)
    bad = runs[runs.bad > 0]
    flawed = lambda names, *vs: bool((bad.game.isin(names) & bad.variant.isin(vs)).any())
    out = ["# Topic 45, tables", "", "Written by `experiments/t45_runs.py tables`; how each number is made is described there. Games by their seed, `signal:seed=`, from the lowest exact level up.", ""]
    out += ["**Runs with a reading that is nan or not positive:** " + ("none." if bad.empty else ", ".join(f"{x.variant} on {short(x.game)}, seed {x.seed} ({x.bad} readings)" for x in bad.itertuples())), ""]
    # the ratios
    found, rows = {}, []
    wanted = [("low", *p) for p in PAIRS] + [("low", "table03", "table03mean"), ("low", "net", "netema"), ("ordinary", "net", "netmean"), ("ordinary", "net", "netema")]
    for group, a, b in wanted:
        names = low if group == "low" else ordinary
        if not all(has(v, names, full if group == "low" else 2) for v in (a, b)):
            rows.append([group, f"{a} / {b}", "not enough runs"] + [""] * 7)
            continue
        z = pairs(runs, a, b, names)
        x, each = found[group, a, b] = ratio(z)
        lo, hi = band(z)
        gone, rest = without_extreme(z)
        rows.append([group, f"{a} / {b}", f"**{x:.3f}**", f"{lo:.2f} to {hi:.2f}", f"{seed_error(z):.3f}", " ".join(f"{v:.2f}" for v in each), f"{int((each > 1).sum())} of {len(each)}", f"{rest:.3f}", short(gone), " ".join(str(len(v)) for v in z.values())])
    out += ["## Ratios of levels", ""] + grid(["Group", "Ratio", "Value", "90% band, games and seeds", "Standard error of ln over seeds alone", "By game", "Above 1", "Without the most extreme game", "Which", "Seeds"], rows)
    out += ["Games, low: " + " ".join(map(short, low)) + ". Ordinary: " + " ".join(map(short, ordinary)) + ".", ""]
    # verdicts
    rows = []
    for name, need in (("P1", PAIRS[:2]), ("P2", PAIRS[2:3]), ("P3", PAIRS[3:4])):
        if all(("low", *p) in found for p in need):
            said = ", ".join(f"{a}/{b} {found['low', a, b][0]:.3f}" for a, b in need)
            rows.append([name, said, "**open**, a run it needs has a bad reading" if flawed(low, *(v for p in need for v in p)) else f"**{verdict(name, *(found['low', a, b] for a, b in need))}**"])
    if ("low", "own", "table03") in found:
        between = int(((found["low", "own", "table03"][1] >= 0.8) & (found["low", "own", "table03"][1] <= 1.25)).sum())
        rows.append(["", "own/table03 by game between 0.8 and 1.25", f"{between} of 6"])
    out += ["## Verdicts by rule", ""] + grid(["Prediction", "Ratio", "Verdict"], rows)
    # what the mean reference does to a fast table, own and net
    if all(("low", *p) in found for p in (("table03", "table03mean"), ("own", "ownmean"), ("net", "netmean"))):
        three = [found["low", *p][1] for p in (("table03", "table03mean"), ("own", "ownmean"), ("net", "netmean"))]
        out += ["## The last policy as reference over the mean policy, by game (low group)", ""] + grid(["Game", "table03 / table03mean", "own / ownmean", "net / netmean"], [[short(g), *(f"{t[k]:.2f}" for t in three)] for k, g in enumerate(low)] + [["*all six*", *(f"{found['low', *p][0]:.3f}" for p in (("table03", "table03mean"), ("own", "ownmean"), ("net", "netmean")))]])
    # steps
    step = runs.groupby(["variant", "game"]).step_mixed.mean()
    cell = lambda v, g: "" if (v, g) not in step.index else "none mixed" if math.isnan(step[v, g]) else f"{step[v, g]:.4f}"
    out += ["## `step_mixed`: how far the policy at the mixed infosets moves in a pass, mean over seeds", ""] + grid(["Game", *VARIANTS], [[short(g), *(cell(v, g) for v in VARIANTS)] for g in low + ordinary])
    if ("low", "own", "table03") in found:
        level, move = found["low", "own", "table03"][1], np.array([step["own", g] / step["table03", g] for g in low])
        out += ["### Does own over table03 go with their steps? (low group)", ""] + grid(["Game", "own / table03, level", "own / table03, `step_mixed`"], [[short(g), f"{x:.2f}", f"{y:.2f}"] for g, x, y in zip(low, level, move)])
        ok = np.isfinite(level) & np.isfinite(move)
        a, b = pd.Series(np.log(level[ok])), pd.Series(np.log(move[ok]))
        out += [f"Over {ok.sum()} games, logarithms: correlation {a.corr(b):.2f}, by rank {a.rank().corr(b.rank()):.2f}.", ""]
    # levels
    level = runs.assign(l=np.log(runs.level)).groupby(["variant", "game"]).l.apply(lambda x: x.mean(skipna=False))
    out += ["## Level over the exact update's, geometric mean of the seeds there are", ""]
    out += grid(["Game", "Group", "Rank", "Exact", *VARIANTS], [[short(G.json_of(g.game).stem), g.group, f"{g.rank:.0f}", f"{g.exact:.3e}", *(f"{math.exp(level[v, s]) / g.exact:.2f}" if (v, s := G.json_of(g.game).stem) in level.index else "" for v in VARIANTS)] for g in every.itertuples()])
    # the exact update
    if all(delayed(g)[0].exists() for g in every.game):
        kinds, rows, lines = ["mean", "logs", "probs"], [], []
        for g in every.itertuples():
            x = pd.read_csv(delayed(g.game)[0])
            lev = {k: G.level(x[x.reference == k]) for k in ["last", *kinds]}
            assert abs(lev["last"] / g.exact - 1) < 1e-9
            rows.append(dict(group=g.group) | {k: lev[k] / lev["last"] for k in kinds})
            lines.append([short(G.json_of(g.game).stem), g.group, *(f"{rows[-1][k]:.3f}" for k in kinds)])
        for group in ("low", "ordinary"):
            lines.append(["*geometric mean*", group, *(f"{np.exp(np.mean([math.log(x[k]) for x in rows if x['group'] == group])):.3f}" for k in kinds)])
        out += ["## The exact update with other references, level over that with the last policy", ""] + grid(["Game", "Group", "Mean of the last 50", "Averaged log-probabilities, 0.99", "Averaged probabilities, 0.99"], lines)
    if again_job()[0].exists():
        name, same, n = same_again()
        out += [f"**Repeated part:** {name}, {n} readings: {'the same bit for bit in every column but the seconds' if same else 'NOT the same'}.", ""]
    out += ["Seconds a run: " + ", ".join(f"{v} {x:.1f}" for v, x in runs.groupby("variant").seconds.mean().items()) + f". {G.spent() / 60:.1f} core-minutes in all."]
    (RESULTS / "t45-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


# ---------------------------------------------------------------- tests, the machine


def rule_tests():
    """Made-up levels with known ratios go through read, logs, ratio, band and verdict"""
    import tempfile
    from pathlib import Path
    truth = dict(table=1.0, table03=1.6, own=1.6, ownmean=1.25, netmean=1.5, net=1.8)
    r, marks = np.random.default_rng(1), [t for t in range(1, 1001) if t % 7 == 0 or t % 100 == 0]
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(6):
            seen = {}
            for v, f in truth.items():
                for block in ((1, 2, 3, 4), (5, 6, 7, 8)):
                    rows = [dict(game=f"g{k}", variant=v, passes=1000, seed=s, t=t, level=(9.0 if t <= 800 or t % 7 else 1.0) * f * 10.0 ** -k * (1 + 0.01 * s) * 1.2 ** (-1) ** t, step_mixed=t, seconds=2.0) for s in block for t in marks]
                    pd.DataFrame(rows).to_csv(Path(tmp) / f"g{k}-{v}-{block[0]}.csv", index=False)
        d = read(Path(tmp))
        whole = pd.read_csv(Path(tmp) / "g0-net-5.csv")
        flaws = []
        for t, value in ((700, math.nan), (994, 0.0), (994, -1e-9), (994, math.nan)):
            x = whole.copy()
            x.loc[(x.seed == 6) & (x.t == t), "level"] = value
            x.to_csv(Path(tmp) / "g0-net-5.csv", index=False)
            y = read(Path(tmp))
            flaws.append((y[y.bad > 0][["game", "variant", "seed", "bad"]].values.tolist() == [["g0", "net", 6, 1]], bool(y.level.isna().any())))
    names = [f"g{k}" for k in range(6)]
    values = {(a, b): ratio(pairs(d, a, b, names)) for a, b in PAIRS}
    ok = [len(d) == 6 * 6 * 8, all(abs(v[0] / (truth[a] / truth[b]) - 1) < 1e-9 and len(v[1]) == 6 for (a, b), v in values.items()), (d.step_mixed == 1000).all(), not d.bad.any(), flaws == [(True, False), (True, True), (True, True), (True, True)]]
    x = lambda v, up=6: (v, np.array([1.1] * up + [0.9] * (6 - up)))
    cases = [("P1", 1.4, 1.0, "confirmed"), ("P1", 1.4, 1.25, "confirmed"), ("P1", 1.4, 0.79, "undecided"), ("P1", 1.39, 1.0, "undecided"), ("P1", 1.1, 1.0, "against"), ("P1", 2.0, 1.5, "against"), ("P1", 1.5, 1.4, "undecided"),
             ("P2", 1.2, 5, "confirmed"), ("P2", 1.2, 4, "undecided"), ("P2", 1.19, 6, "undecided"), ("P2", 1.05, 6, "against"), ("P3", 1.15, 5, "confirmed"), ("P3", 1.14, 6, "undecided"), ("P3", 1.0, 3, "against")]
    ok += [verdict(n, x(a), x(b)) == want if n == "P1" else verdict(n, x(a, b)) == want for n, a, b, want in cases]
    few = d[~((d.variant == "net") & (d.seed > 4) & (d.game == "g2"))]     # a game with fewer seeds
    ok += [[len(v) for v in pairs(few, "net", "netmean", names).values()] == [8, 8, 4, 8, 8, 8]]
    z = {f"g{k}": 0.3 + 0.5 * r.normal() + 0.4 * r.normal(size=8 if k % 2 else 4) for k in range(6)}
    v = list(z.values())
    lo, hi = np.log(band(z))
    slow = np.quantile([np.mean([r.choice(v[g], len(v[g])).mean() for g in r.integers(6, size=6)]) for _ in range(5000)], [0.05, 0.95])
    ok += [bool(abs(lo - slow[0]) < 0.03 and abs(hi - slow[1]) < 0.03)]
    ok += [abs(seed_error(z) / np.std([np.mean([r.choice(x, len(x)).mean() * math.sqrt(len(x) / (len(x) - 1)) for x in v]) for _ in range(5000)]) - 1) < 0.1]
    ok += [without_extreme({"a": np.array([0.0, 0.2]), "b": np.array([0.1, 0.1]), "c": np.array([1.0, 1.0])}) == ("c", float(np.exp(0.1)))]
    print(f"{'ok  ' if all(ok) else 'FAIL'} verdict code: {sum(map(bool, ok))} of {len(ok)} checks on made-up levels (band {lo:.3f} to {hi:.3f}, by a plain loop {slow[0]:.3f} to {slow[1]:.3f})", flush=True)
    return all(ok)


def exact_test():
    """The exact levels of t45_games.py against topic 29's Rust program (its pinned binary)"""
    import io
    import t29_runs
    d = pd.read_csv(G.TABLE, keep_default_na=False)
    d = d[d.dropped == ""]

    def rust(game):
        p = subprocess.run([t29_runs.RUN, game, "1", "0.1", "100", "hold", "turns", "1000", "0", "1", "1000"], check=True, capture_output=True, text=True, creationflags=0x40)
        x = pd.read_csv(io.StringIO(p.stdout))
        return float(x[(x.policy == "last") & (x.budget == 1000)].level.iloc[0])
    with ThreadPoolExecutor(2) as pool:
        off = max(abs(a / float(b) - 1) for a, b in zip(pool.map(rust, d.game), d.exact))
    print(f"{'ok  ' if off < 1e-6 else 'FAIL'} exact levels of {len(d)} games: topic 29's program gives the same within {off:.0e}", flush=True)
    return off < 1e-6


def test():
    p = subprocess.run([G.TORCH, "-B", "-W", "ignore", str(G.ROOT / "experiments/t45_tests.py")], creationflags=0x40)
    good = [p.returncode == 0, rule_tests(), exact_test()]
    print("all tests hold" if all(good) else "A TEST FAILS")


def pace_level():
    """As in topic 44: the median of the last 8 iterations but the first, stored under the run's name"""
    if (now := G.log()) is None:
        return print("no training is running")
    x = [json.loads(v)["iter_s"] for v in now.read_text().splitlines()][1:][-8:]
    print(f"{now.parent.name}: {x}")
    if len(x) >= 4:
        file = HOME / "levels.json"
        file.write_text(json.dumps((json.loads(file.read_text()) if file.exists() else {}) | {now.parent.name: float(np.median(x))}))
        print("stored:", file.read_text())


def status():
    print(f"{G.spent() / 60:.1f} core-minutes; parts: {len(list(PARTS.glob('*.csv')))} for verdicts, {len(list(SPREAD.glob('*.csv')))} for the spread; may something start? {G.held_up() or 'yes'}")
    print("training:", G.log().parent.name if G.log() else "none running")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "level", "spread", "run", "tables", "status"):
        sys.exit(__doc__)
    G.idle()
    if what in ("level", "tables", "status"):
        {"level": pace_level, "tables": tables, "status": status}[what]()
    else:
        HOME.mkdir(exist_ok=True)
        only = open(HOME / "lock", "w")
        try:
            msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)              # one driver at a time; free again when it ends
        except OSError:
            sys.exit("another call of this driver is running")
        meter = G.Meter(what)
        test() if what == "test" else {"spread": spread, "run": run}[what](meter)
