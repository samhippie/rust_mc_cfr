"""Topic 45, part 2: is the network with averaged WEIGHTS as good a reference as the averaged policy, on 18 more games?

    python experiments/t45_part2.py test       t45_part2_tests.py, then the verdict code on made-up levels                                  (3 minutes)
    python experiments/t45_part2.py rules      only the verdict code: made-up levels, and the jumps on part 1's runs of 11336
    python experiments/t45_part2.py level      stores the seconds an iteration of the ML session's training while nothing of ours runs
    python experiments/t45_part2.py spread     amendment 13: `netw50` on part 1's six ordinary games, seeds 1 to 4. Prints ONLY spreads. Again until "all done"
    python experiments/t45_part2.py run        the verdict runs as amendment 19 says, then one part once more; only if GO is True. Again until "all done" or a stop
    python experiments/t45_part2.py tables     results/t45-part2.csv.gz, results/t45-part2-tables.md; opens the spread's runs too, so only after the verdict runs
    python experiments/t45_part2.py status     parts, core-seconds, what the verdict runs will take, the ML session's training

Plan and amendments 12 to 20: "Part 2" of research_topics_3/45-why-the-network-lags.md in claude-scratch. Part 1 is t45_runs.py; this file uses its functions
(runs two at a time, reading, ratios, bands) and leaves its parts and results alone. Trainer: t45_learn.py, 1,000 passes, 50,000 games a pass. Raw parts, one per
game, variant and block of seeds: F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/part2/parts; the spread's in their own folder.

GAMES: the kept games of results/t45-games.csv outside part 1's two groups with at least 100 infosets: 18, ranks 10, 12, 17, 24, 26 and 28 to 40.
VARIANTS: `net` (reference: the last network), `netmean` (the mean of the last 50 policies), `netw50` (the network with the mean weights of the last 50 passes).

LEVEL, RATIO, band, standard error and most extreme game as in t45_runs.py. A game counts with the seeds complete for all three variants. *Median over seeds*: of a
game's ln ratios seed by seed. A run with a reading that is nan or not positive is kept and named, and the verdicts stay open. They also stay open with fewer than
18 games or 2 seeds.

ORDER (amendment 19): all four seeds of a game and variant side by side, costliest games first, game by game with all three variants. Before a game starts the rest
is worked out: the forecast (`forecast`) times what the finished parts of these runs took over their forecast, plus the parts under way, the part to repeat and what is
spent. If that is over 2 core-hours, this game and all after it run with seeds 1 to 3. The choices are kept in part2/plan.json.

JUMPS (amendment 20, no verdict). A run ends high if its level is more than 3 times the median of its game's runs of the three variants. A run jumps on the way if
the geometric mean of its readings (multiples of 7) over one copying period is more than twice that of the period before; the first pair is passes 201 to 300 and
301 to 400.

VERDICTS (`verdict`). P4, net/netw50: confirmed if at least 1.15 and above 1 on at least 13 of 18 games, against if at most 1.02 and above 1 on at most 11 (amendment
18). P5, netw50/netmean: confirmed if
between 0.9 and 1.1, against if 1.2 or more. Else undecided.

GAIN AND LAG (amendment 16): `net` stands in the gain and in the lag (its level over the exact update's), so the lag is taken from the odd seeds and the gain from the
even ones, then the other way round. Rank correlations over games.

STOPS: 2 core-hours of its own, spent or probably crossed by the next part; the ML session's training more than 5% slower than its level, or one without a level.
"""

import functools
import json
import math
import msvcrt
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import t45_games as G                                                       # first: sets what the lab's modules read
import t45_runs as R

import numpy as np
import pandas as pd

HOME, RESULTS = G.HOME / "part2", G.RESULTS
GO = True                                                                   # released by the coordinating session after the spread, amendments 18 and 19
VARIANTS = {"net": "", "netmean": "ref:mean", "netw50": "ref:weights,window:50"}
SEEDS, FEWER = (1, 2, 3, 4), (1, 2, 3)                                       # amendment 19
PARTS, REPEAT, PLAN, SPREAD, SMALLEST, RANKS = HOME / "parts", HOME / "repeat", HOME / "plan.json", HOME / "spread-opened-after-the-verdict", 100, [10, 12, 17, 24, 26, *range(28, 41)]
PAIRS = [("net", "netw50"), ("netw50", "netmean"), ("net", "netmean")]
AGAIN = "netw50"                                                            # the variant to repeat, on the cheapest game
PERIOD = 100                                                                # passes in a copying period
OLD_SEEDS, WILD = (1, 2, 3, 4), "signal_seed_11336"                         # amendment 12: one run in twelve jumped on this game


# ---------------------------------------------------------------- what part 1's functions ask for, with this part's count and folders


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def log():
    """The log of the ML session's training if its last line isn't older than 3 minutes or 4 iterations"""
    logs = sorted(G.RUNS.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime)
    if logs and (lines := logs[-1].read_text().splitlines()):
        return logs[-1] if time.time() - logs[-1].stat().st_mtime < max(180, 4 * json.loads(lines[-1]).get("iter_s", 0)) else None


@functools.cache
def forecast(stem, runs):
    """Core-seconds for `runs` seeds of one variant side by side: 33 for the steps however many there are, a share per run by the game's size (a fit to part 1's
    games), 4 for the start and the exact update"""
    g = json.loads((G.HOME / "games" / f"{stem}.json").read_text())
    return 33 + runs * (2.3 + 0.0016 * len(g["value"]) + 0.032 * len(g["player"])) + 4


def seconds(stem, runs):
    """The same with the share per run from the game's finished parts, if there are any"""
    seen = []
    for f in [*PARTS.glob(f"{stem}-*.csv"), *SPREAD.glob(f"{stem}-*.csv"), *R.PARTS.glob(f"{stem}-net*.csv")]:
        a, b = map(int, f.stem.rsplit("-", 2)[1:])
        seen.append(float(pd.read_csv(f, usecols=["seconds"], nrows=1).seconds.iloc[0]) - 33 / (b - a + 1))
    return 33 + runs * max(1.0, float(np.mean(seen))) + 4 if seen else forecast(stem, runs)


def guess(out):
    stem, _, first, last = out.stem.rsplit("-", 3)
    return seconds(stem, int(last) - int(first) + 1)


G.spent, G.log, R.guess = spent, log, guess                                # R.together asks these


class Meter(G.Meter):
    """Part 1's, with its files in this part's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- games and runs


def games():
    d = pd.read_csv(G.TABLE, keep_default_na=False)
    d = d[(d.dropped == "") & (d.group == "")].astype(dict(rank=float, infosets=float, exact=float)).astype(dict(rank=int, infosets=int))
    d = d[d.infosets >= SMALLEST].sort_values("rank").reset_index(drop=True)
    assert d["rank"].tolist() == RANKS, "not the 18 games of the plan"
    return d


def stem(game):
    return G.json_of(game).stem


def training(folder, game, variant, seeds):
    return R.part(folder, game, variant, seeds), lambda tmp: G.torch(tmp, G.json_of(game), ",".join(map(str, seeds)), R.PASSES, f"{variant}={VARIANTS[variant]}")


@functools.cache
def order():
    """The 18, costliest first"""
    return sorted((stem(g) for g in games().game), key=lambda s: -forecast(s, len(SEEDS)))


def chosen():
    return json.loads(PLAN.read_text()) if PLAN.exists() else {}


def parts_of(s):
    """A game's three parts, once its seeds are chosen"""
    return [R.part(PARTS, s, v, chosen()[s]["seeds"]) for v in VARIANTS]


def scale():
    """What the finished parts took over their forecast"""
    took, said = 0.0, 0.0
    for f in PARTS.glob("*.csv"):
        s, _, a, b = f.stem.rsplit("-", 3)
        n = int(b) - int(a) + 1
        took += float(pd.read_csv(f, usecols=["seconds"], nrows=1).seconds.iloc[0]) * n + 4
        said += forecast(s, n)
    return took / said if said else 1.0


def the_end(running, seeds, x):
    """Core-seconds in the end if every game not begun yet runs with `seeds`; running: file -> (begun, guess)"""
    plan, more = chosen(), 0.0
    for s in order():
        if s not in plan:
            more += len(VARIANTS) * x * forecast(s, len(seeds))
        else:
            more += sum(x * forecast(s, len(plan[s]["seeds"])) for out in parts_of(s) if not out.exists() and out not in running)
    last = order()[-1]
    if not again_part().exists() and again_part() not in running:
        more += x * forecast(last, len(plan[last]["seeds"] if last in plan else seeds))
    return R.crossing(running, more)


def choose(s, running):
    """The seeds of a game that starts now: all four if the rest then fits, else 1 to 3 from here on"""
    plan, x = chosen(), scale()
    four = the_end(running, SEEDS, x)
    seeds = SEEDS if four <= G.MOST and all(len(p["seeds"]) == len(SEEDS) for p in plan.values()) else FEWER
    plan[s] = dict(seeds=seeds, scale=round(x, 3), end_with_four=round(four / 60, 1), end_with_three=round(the_end(running, FEWER, x) / 60, 1), spent=round(spent() / 60, 1))
    PLAN.write_text(json.dumps(plan, indent=1))
    print(f"{R.short(s)}: seeds {seeds[0]} to {seeds[-1]}; finished parts took {x:.3f} of their forecast, the end would be {four / 60:.1f} core-minutes with four", flush=True)


def again_part():
    s = order()[-1]
    return R.part(REPEAT, s, AGAIN, chosen().get(s, dict(seeds=SEEDS))["seeds"])


def next_part(running):
    """The next part to make as (file, game, variant, seeds), or None"""
    for s in order():
        if s not in chosen():
            choose(s, running)
        for v, out in zip(VARIANTS, parts_of(s)):
            if not out.exists() and out not in running:
                return out, s, v, chosen()[s]["seeds"]
    out = again_part()
    return None if out.exists() or out in running else (out, order()[-1], AGAIN, chosen()[order()[-1]]["seeds"])


def same_again():
    """The repeated part against the first one, line by line without the seconds"""
    out = again_part()
    a, b = ([x.rsplit(",", 1)[0] for x in open(f)] for f in (out, PARTS / out.name))
    return out.stem, a == b and len(a) > 1, len(a) - 1


def spread_jobs():
    return [training(SPREAD, g.game, "netw50", b) for g in R.games("ordinary").itertuples() for b in R.blocks(g.nodes, OLD_SEEDS, 4)]


# ---------------------------------------------------------------- the spread, blind


def parts_of_noise(z):
    """z: game -> ln ratios by seed. The spread of one seed by game, the spread between games with the seeds' share taken off, the mean seed variance"""
    each = {g: float(np.std(x, ddof=1)) for g, x in z.items()}
    inside = float(np.mean([s * s for s in each.values()]))
    between = max(0.0, float(np.var([x.mean() for x in z.values()], ddof=1)) - inside / 4)
    return each, math.sqrt(between), inside


def expected(between, inside):
    """Standard error of the ln ratio with 18 games and 4 seeds"""
    return math.sqrt(between ** 2 / 18 + inside / 72)


def spread(meter):
    SPREAD.mkdir(parents=True, exist_ok=True)
    (SPREAD / "NOTE.txt").write_text("Topic 45, part 2, amendment 13: only spreads of these runs have been printed. They are opened after the verdict, as the six games beside the 18.\n")
    if not R.together(spread_jobs(), meter):
        return
    new, old, names = R.read(SPREAD), pd.read_csv(RESULTS / "t45-runs.csv.gz"), R.stems("ordinary")
    runs = pd.concat([new, old[old.variant.isin(["net", "netmean"]) & old.game.isin(names) & old.seed.isin(OLD_SEEDS)]])
    assert len(runs) == 3 * 6 * 4 and not runs.bad.any(), "a run is missing or has a bad reading"
    print("Standard deviations in ln, no ratios. Games: " + " ".join(map(R.short, names)))
    for a, b in PAIRS[:2]:
        z = R.pairs(runs, a, b, names)
        assert all(len(x) == 4 for x in z.values())
        each, between, inside = parts_of_noise(z)
        print(f"{a}/{b}: one seed, by game " + " ".join(f"{s:.2f}" for s in each.values()))
        _, between5, inside5 = parts_of_noise({g: x for g, x in z.items() if g != WILD})
        print(f"    all six:       between games {between:.3f}, one seed (root of the mean variance) {math.sqrt(inside):.3f}, expected standard error with 18 games and 4 seeds {expected(between, inside):.3f}")
        print(f"    without {R.short(WILD)}: between games {between5:.3f}, one seed (root of the mean variance) {math.sqrt(inside5):.3f}, expected standard error with 18 games and 4 seeds {expected(between5, inside5):.3f}")
    print("seconds a run of netw50:", {R.short(g): round(s, 1) for g, s in new.groupby("game", sort=False).seconds.mean().items()})


# ---------------------------------------------------------------- the verdict runs


def verdict(name, x):
    """By rule. x: (ratio, ratios by game)"""
    if name == "P4":
        up = (x[1] > 1).sum()
        return "against" if x[0] <= 1.02 and up <= 11 else "confirmed" if x[0] >= 1.15 and up >= 13 else "undecided"
    return "against" if x[0] >= 1.2 else "confirmed" if 0.9 <= x[0] <= 1.1 else "undecided"


def complete(runs, names):
    """The runs whose seed is there for all three variants on that game"""
    n = runs[runs.game.isin(names)].groupby(["game", "seed"]).variant.nunique()
    good = set(n[n == len(VARIANTS)].index)
    return runs[[k in good for k in zip(runs.game, runs.seed)]]


def ends_high(runs):
    """(game, variant, seed, level over the median of the game's runs) of the runs that end high"""
    x = runs.level / runs.groupby("game")["level"].transform("median")
    return [(r.game, r.variant, r.seed, f) for r, f in zip(runs.itertuples(), x) if f > 3]


def on_the_way(d):
    """(game, variant, seed, last pass of the lower period, factor) of every jump; d: the readings of the runs"""
    d = d[d.t % 7 == 0].assign(period=lambda x: (x.t - 1) // PERIOD, l=lambda x: np.log(x.level.where(x.level > 0)))
    mean = d.groupby(["game", "variant", "seed", "period"], sort=False).l.agg(lambda x: x.mean(skipna=False)).to_dict()
    return [(g, v, s, p * PERIOD, math.exp(y - mean[g, v, s, p - 1])) for (g, v, s, p), y in mean.items() if p >= 3 and y - mean[g, v, s, p - 1] > math.log(2)]


def raw(folder, names, variants, seeds=SEEDS):
    d = pd.concat([pd.read_csv(f) for v in variants for g in names for f in sorted(folder.glob(f"{g}-{v}-*.csv"))])
    return d[d.seed.isin(seeds)]


def jump_rows(what, runs, readings):
    """Counts by variant for one set of games, and the names"""
    high, way, rows, names = ends_high(runs), on_the_way(readings), [], []
    for v in VARIANTS:
        a, b = [x for x in high if x[1] == v], [x for x in way if x[1] == v]
        on = lambda y: f"{len({x[0] for x in y})}" + (f" ({', '.join(dict.fromkeys(R.short(x[0]) for x in y))})" if y else "")
        rows.append([what, v, int((runs.variant == v).sum()), len(a), on(a), len({x[:3] for x in b}), len(b), on(b)])
    names += [[what, "ends high", R.short(g), v, s, f"{f:.1f} times the median"] for g, v, s, f in high]
    names += [[what, "jumps on the way", R.short(g), v, s, f"after pass {t}, {f:.1f} times"] for g, v, s, t, f in way]
    return rows, names


def by_median(z):
    return float(np.exp(np.mean([np.median(x) for x in z.values()])))


def ranks(a, b):
    """Rank correlation"""
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank()))


def split(runs, b, names, exact):
    """Rank correlation over games of net's lag in one half of the seeds with the gain net/b in the other, both ways round"""
    x, out = np.log(runs.set_index(["variant", "game", "seed"]).level.sort_index()), []
    for odd in (1, 0):
        lag, gain = [], []
        for g in names:
            seeds = x["net", g].index
            one, other = [s for s in seeds if s % 2 == odd], [s for s in seeds if s % 2 != odd]
            if one and other:
                lag.append(x["net", g][one].mean() - math.log(exact[g]))
                gain.append((x["net", g][other] - x[b, g][other]).mean())
        out.append((ranks(lag, gain), len(lag)))
    return out


def ratio_row(group, a, b, z):
    x, each = R.ratio(z)
    lo, hi = R.band(z)
    gone, rest = R.without_extreme(z)
    error = f"{R.seed_error(z):.3f}" if all(len(v) > 1 for v in z.values()) else ""
    return [group, f"{a} / {b}", f"**{x:.3f}**", f"{lo:.2f} to {hi:.2f}", error, f"{int((each > 1).sum())} of {len(each)}", f"{rest:.3f} ({R.short(gone)})", f"{by_median(z):.3f}"]


def tables():
    if not GO:
        raise SystemExit("the tables open the spread's runs, so they wait for the verdict runs: GO is False")
    d = games()
    all18 = [stem(g) for g in d.game]
    if missing := [s for s in all18 if s not in chosen() or not all(out.exists() for out in parts_of(s))]:
        raise SystemExit(f"no look before all runs are done: {len(missing)} games aren't complete")
    every = R.read(PARTS)
    runs = complete(every, all18)
    six, old = R.stems("ordinary"), pd.read_csv(RESULTS / "t45-runs.csv.gz")
    beside = complete(pd.concat([R.read(SPREAD), old[old.variant.isin(["net", "netmean"]) & old.game.isin(six)]]), six)
    pd.concat([every.assign(set="verdict"), beside.assign(set="part 1's ordinary games")]).to_csv(RESULTS / "t45-part2.csv.gz", index=False)
    info = pd.concat([d, R.games("ordinary")]).assign(stem=lambda x: x.game.map(stem)).set_index("stem")
    exact, bad = info.exact.astype(float).to_dict(), pd.concat([every, beside]).query("bad > 0")
    count = runs.groupby("game").seed.nunique().reindex(all18, fill_value=0)
    out = ["# Topic 45, part 2, tables", "", "Written by `experiments/t45_part2.py tables`; how each number is made is described there and in `t45_runs.py`. Games by their seed, `signal:seed=`.", ""]
    out += ["**Runs with a reading that is nan or not positive:** " + ("none." if bad.empty else ", ".join(f"{x.variant} on {R.short(x.game)}, seed {x.seed} ({x.bad} readings)" for x in bad.itertuples())), ""]
    out += [f"**Seeds complete for all three variants:** {', '.join(f'{n} on {k} games' for n, k in count.value_counts().sort_index(ascending=False).items())}.", ""]
    z = {p: R.pairs(runs, *p, all18) for p in PAIRS}
    w = {p: R.pairs(beside, *p, six) for p in PAIRS}
    rows = [ratio_row("the 18", *p, z[p]) for p in PAIRS] + [ratio_row("part 1's six", *p, w[p]) for p in PAIRS] + [ratio_row("all 24", *p, z[p] | w[p]) for p in PAIRS]
    out += ["## Ratios of levels", ""] + R.grid(["Games", "Ratio", "Value", "90% band, games and seeds", "Standard error of ln over seeds alone", "Above 1", "Without the most extreme game", "Median over seeds"], rows)
    whole = old[old.variant.isin(["net", "netmean"]) & old.game.isin(six)]
    out += [f"Part 1's six with the seeds `netw50` has, 1 to 4. With all of part 1's seeds net / netmean is {R.ratio(R.pairs(whole, 'net', 'netmean', six))[0]:.3f} there.", ""]
    still = not bad[bad.game.isin(all18)].empty or count.min() < 2
    out += ["## Verdicts by rule", ""] + R.grid(["Prediction", "Ratio", "Verdict"], [[n, f"{a} / {b} {R.ratio(z[a, b])[0]:.3f}, above 1 on {int((R.ratio(z[a, b])[1] > 1).sum())} of 18", "**open**, a bad reading or too few seeds" if still else f"**{verdict(n, R.ratio(z[a, b]))}**"] for n, (a, b) in (("P4", PAIRS[0]), ("P5", PAIRS[1]))])
    one = jump_rows("the 18", every, raw(PARTS, all18, VARIANTS))
    two = jump_rows("part 1's six", beside, pd.concat([raw(R.PARTS, six, ["net", "netmean"]), raw(SPREAD, six, ["netw50"])]))
    out += ["## Jumps (amendment 20, no verdict)", "", "*Ends high:* level more than 3 times the median of the game's runs. *Jumps on the way:* a period's mean level more than twice that of the period before, from pass 300 on.", ""]
    out += R.grid(["Games", "Variant", "Runs", "End high", "On games", "Jump on the way", "Jumps in all", "On games"], one[0] + two[0]) + R.grid(["Games", "What", "Game", "Variant", "Seed", "Size"], one[1] + two[1])
    level = pd.concat([runs, beside]).assign(l=lambda x: np.log(x.level)).groupby(["game", "variant"]).l.apply(lambda x: x.mean(skipna=False))
    step = pd.concat([runs, beside]).groupby(["game", "variant"]).step_mixed.mean()
    rows = []
    for names, y in ((all18, z), (six, w)):
        for g in names:
            i = info.loc[g]
            rows.append([R.short(g), "the 18" if names is all18 else "part 1", f"{float(i['rank']):.0f}", i.nodes, f"{float(i.infosets):.0f}", len(y[PAIRS[0]][g]), *(f"{math.exp(y[p][g].mean()):.2f}" for p in PAIRS), *(f"{math.exp(level[g, v]) / exact[g]:.2f}" for v in VARIANTS), *(f"{step[g, v]:.4f}" for v in VARIANTS)])
    out += ["## By game", "", "Ratios, then each variant's level over the exact update's, then `step_mixed`.", ""] + R.grid(["Game", "Set", "Rank", "Nodes", "Infosets", "Seeds", *(f"{a} / {b}" for a, b in PAIRS), *(f"{v}, level" for v in VARIANTS), *(f"{v}, step" for v in VARIANTS)], rows)
    rows, both = [], pd.concat([runs, beside])
    for what, names, y in (("the 18", all18, z), ("all 24", all18 + six, {p: z[p] | w[p] for p in PAIRS})):
        size = [float(info.infosets[g]) for g in names]
        for a, b in (PAIRS[0], PAIRS[2]):
            (one, n), (two, _) = split(both, b, names, exact)
            rows.append([what, f"{a} / {b}", f"{ranks(size, [y[a, b][g].mean() for g in names]):.2f}", f"{one:.2f}", f"{two:.2f}", f"{(one + two) / 2:.2f}", n])
    out += ["## Does the gain go with the size or with the lag? Rank correlations over games", "", "Chance alone gives about 0.24 either way with 18 games and 0.21 with 24.", ""]
    out += R.grid(["Games", "Gain", "With the number of infosets", "Lag from odd seeds, gain from even ones", "The other way round", "Mean of the two", "Games with both halves"], rows)
    if again_part().exists():
        name, same, n = same_again()
        out += [f"**Repeated part:** `{name}`, {n} lines, {'the same bit for bit' if same else 'NOT the same'} without the seconds.", ""]
    out += ["Seconds a run: " + ", ".join(f"{v} {x:.1f}" for v, x in every.groupby("variant").seconds.mean().items()) + f". {spent() / 60:.1f} core-minutes in all."]
    (RESULTS / "t45-part2-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def run(meter):
    """Two at a time; finished parts aren't made again; nothing new after 45 seconds or for a reason of G.held_up"""
    if not GO:
        raise SystemExit("the verdict runs wait for the coordinating session: GO is False")
    running, said = {}, []

    def work():
        while True:
            with R.LOCK:
                meter.write()
                if said:
                    return
                if why := G.held_up():
                    said.append(why)
                    return
                if (job := next_part(running)) is None:
                    return
                out, s, v, seeds = job
                if (end := R.crossing(running, guess(out))) > G.MOST:
                    said.append(f"{out.stem} would probably cross the 2 core-hours ({end / 60:.1f} core-minutes)")
                    return
                running[out] = time.time(), guess(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            try:
                G.torch(tmp, G.HOME / "games" / f"{s}.json", ",".join(map(str, seeds)), R.PASSES, f"{v}={VARIANTS[v]}")
                tmp.replace(out)
            except RuntimeError as e:
                said.append(f"{out.stem} failed: {e}")
                return
            finally:
                with R.LOCK:
                    running.pop(out)
    with ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(work) for _ in range(2)]:
            f.result()
    meter.write()
    print(f"{len(list(PARTS.glob('*.csv')))} of {len(order()) * len(VARIANTS)} parts and {int(again_part().exists())} of 1 repeated, {spent() / 60:.1f} core-minutes so far, {time.time() - G.BEGUN:.0f} s; " + (f"stopped: {'; '.join(said)}" if said else "all done, now `tables`"), flush=True)


# ---------------------------------------------------------------- tests, the machine


def rule_tests():
    """Made-up levels with known ratios go through pairs, complete, split, the noise's parts and the rules"""
    r, names = np.random.default_rng(2), [f"g{k}" for k in range(18)]
    truth, lag = dict(net=1.8, netmean=1.4, netw50=1.5), np.linspace(0, 2, 18)
    d = pd.DataFrame([dict(game=g, variant=v, seed=s, level=1e-3 * f * math.exp(lag[k] * (1.5 if v == "net" else 1)) * (1 + 0.1 * s), bad=0) for k, g in enumerate(names) for v, f in truth.items() for s in (1, 2, 3, 4)])
    z = R.pairs(d, "net", "netw50", names)
    ok = [abs(R.ratio(z)[0] / (1.8 / 1.5 * math.exp(0.5 * lag.mean())) - 1) < 1e-9, len(z) == 18, abs(by_median({"a": np.array([0.0, 0.1, 0.3, 9.0]), "b": np.array([0.2, 0.2])}) - math.exp(0.2)) < 1e-9]
    exact = dict.fromkeys(names, 1e-3)
    ok += [all(abs(c - 1) < 1e-9 and n == 18 for c, n in split(d, "netw50", names, exact)), all(abs(c + 1) < 1e-9 for c, _ in split(d, "netw50", names, {g: 1e-3 * math.exp(5 * x) for g, x in zip(names, lag)}))]
    # one bad seed of net must not make lag and gain look related: the halves don't share it
    e = d.assign(level=1e-3)
    e.loc[(e.variant == "net") & (e.seed == 2), "level"] *= np.exp(3 * r.random(18))
    x = np.log(e.set_index(["variant", "game", "seed"]).level.sort_index())
    naive = ranks([x["net", g].mean() for g in names], [(x["net", g] - x["netw50", g]).mean() for g in names])
    e.level *= np.exp(0.01 * r.normal(size=len(e)))
    ok += [naive > 0.999, all(abs(c) < 0.6 for c, _ in split(e, "netw50", names, exact))]
    few = d[~((d.game == "g3") & (d.variant == "netmean") & (d.seed > 2)) & ~((d.game == "g5") & (d.variant == "net") & (d.seed == 4))]
    n = complete(few, names).groupby("game").seed.nunique()
    ok += [n["g3"] == 2 and n["g5"] == 3 and n.drop(["g3", "g5"]).eq(4).all(), len(complete(few, names)) == 3 * n.sum()]
    x = lambda v, up=18: (v, np.array([1.1] * up + [0.9] * (18 - up)))
    cases = [("P4", 1.15, 13, "confirmed"), ("P4", 1.15, 12, "undecided"), ("P4", 1.14, 18, "undecided"), ("P4", 1.03, 18, "undecided"), ("P4", 1.02, 11, "against"), ("P4", 1.02, 12, "undecided"),
             ("P4", 1.03, 5, "undecided"), ("P4", 0.8, 18, "undecided"), ("P4", 0.8, 0, "against"),
             ("P5", 1.0, 9, "confirmed"), ("P5", 0.9, 9, "confirmed"), ("P5", 1.1, 18, "confirmed"), ("P5", 1.11, 18, "undecided"), ("P5", 0.89, 0, "undecided"), ("P5", 1.2, 18, "against"), ("P5", 1.5, 18, "against")]
    ok += [verdict(n, x(a, b)) == want for n, a, b, want in cases]
    # jumps: levels by reading, 1 but for a run that steps up at chosen passes; twice exactly isn't a jump, passes 101 to 300 don't count
    t = np.array([t for t in range(1, 1001) if t % 7 == 0 or t % 100 == 0])
    steps = {("a", "net", 1): {301: 2.1}, ("a", "net", 2): {301: 1.99}, ("a", "netmean", 3): {201: 9}, ("b", "netw50", 1): {401: 3, 501: 1, 901: 2.5}, ("b", "net", 4): {900: 5}}
    rows = [pd.DataFrame(dict(game=g, variant=v, seed=s, t=t, level=[max((p, f) for p, f in {1: 1, **steps.get((g, v, s), {})}.items() if p <= u)[1] for u in t])) for g in "ab" for v in VARIANTS for s in SEEDS]
    way = on_the_way(pd.concat(rows))
    want = [("a", "net", 1, 300, 2.1), ("b", "net", 4, 900, 5.0), ("b", "netw50", 1, 400, 3.0), ("b", "netw50", 1, 900, 2.5)]
    ok += [len(way) == 4 and all(x[:4] == y[:4] and abs(x[4] - y[4]) < 1e-9 for x, y in zip(sorted(way), want))]
    e = d.assign(level=1.0)
    for g, v, n, f in (("g4", "net", 2, 3.01), ("g4", "netw50", 1, 3.0), ("g7", "netmean", 3, 9.0)):
        e.loc[(e.game == g) & (e.variant == v) & (e.seed == n), "level"] = f
    ok += [[x[:3] for x in ends_high(e)] == [("g4", "net", 2), ("g7", "netmean", 3)], not ends_high(d.assign(level=1.0))]
    # the noise's parts, by hand on two games and by drawing many
    each, between, inside = parts_of_noise({"a": np.array([0.0, 0.2]), "b": np.array([1.0, 1.4])})
    ok += [abs(inside - (0.02 + 0.08) / 2) < 1e-12, abs(between ** 2 - (1.1 ** 2 / 2 - 0.05 / 4)) < 1e-12, abs(each["b"] - math.sqrt(0.08)) < 1e-12, parts_of_noise({"a": np.array([0.0, 2.0]), "b": np.array([1.0, 1.0])})[1] == 0]
    y = 0.3 * r.normal(size=(20_000, 18, 1)) + 0.4 * r.normal(size=(20_000, 18, 4))
    ok += [abs(expected(0.3, 0.4 ** 2) / y.mean(axis=(1, 2)).std() - 1) < 0.02]
    guessed = np.mean([parts_of_noise(dict(enumerate(v)))[1] ** 2 for v in y[:300]])
    ok += [abs(math.sqrt(guessed) - 0.3) < 0.03]
    print(f"{'ok  ' if all(ok) else 'FAIL'} verdict code: {sum(map(bool, ok))} of {len(ok)} checks on made-up levels", flush=True)
    return all(map(bool, ok))


def test():
    p = subprocess.run([G.TORCH, "-B", "-W", "ignore", str(G.ROOT / "experiments/t45_part2_tests.py")], creationflags=0x40)
    good = [p.returncode == 0, rule_tests(), R.rule_tests(), len(games()) == 18]
    print("all tests hold" if all(good) else "A TEST FAILS")


def rules():
    """The verdict code, and the jumps on part 1's runs of 11336 (`net` and `netmean` only: the runs of `netw50` stay closed)"""
    good = rule_tests()
    old = pd.read_csv(RESULTS / "t45-runs.csv.gz")
    runs, d = old[(old.game == WILD) & old.variant.isin(["net", "netmean"]) & old.seed.isin(OLD_SEEDS)], raw(R.PARTS, [WILD], ["net", "netmean"])
    high = ends_high(runs)
    print(f"part 1's {len(runs)} runs of {R.short(WILD)}: end high", [(v, s, round(f, 1)) for _, v, s, f in high], "| jump on the way (after pass, times)", [(v, s, t, round(f, 1)) for _, v, s, t, f in on_the_way(d)])
    good = good and [x[1:3] for x in high] == [("net", 2), ("netmean", 4)]
    print("the rules hold" if good else "A TEST FAILS")


def status():
    print(f"{spent() / 60:.1f} core-minutes; parts: {len(list(PARTS.glob('*.csv')))} of {len(order()) * len(VARIANTS)} for the verdicts, {len(list(SPREAD.glob('*.csv')))} of {len(spread_jobs())} for the spread; may something start? {G.held_up() or 'yes'}")
    print(f"the end by forecast: {the_end({}, SEEDS, scale()) / 60:.1f} core-minutes with four seeds in every game not begun, {the_end({}, FEWER, scale()) / 60:.1f} with three; finished parts took {scale():.3f} of their forecast")
    print("order:", " ".join(f"{R.short(s)}({forecast(s, 4):.0f}s)" for s in order()))
    print("training:", log().parent.name if log() else "none running")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "rules", "level", "spread", "run", "tables", "status"):
        sys.exit(__doc__)
    G.idle()
    if what in ("level", "status"):
        {"level": R.pace_level, "status": status}[what]()
    else:
        (HOME / "cpu").mkdir(parents=True, exist_ok=True)
        only = open(HOME / "lock", "w")
        try:
            msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)              # one driver at a time; free again when it ends
        except OSError:
            sys.exit("another call of this driver is running")
        meter = Meter(what)
        {"test": test, "rules": rules, "tables": tables}[what]() if what in ("test", "rules", "tables") else {"spread": spread, "run": run}[what](meter)
