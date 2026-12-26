"""Follow-up F5: the verdict from the scored runs, and everything beside it (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f5_tables.py test      the verdict on made-up numbers, on both sides of every line. Opens no result
    python experiments/f5_tables.py all       -> results/f5-tables.md, f5-numbers.json (every number by its name; f5_recount.py counts them again), f5-scores.csv.gz, f5-dropped.csv, f5-course.csv.gz

ERROR: NashConv over the payoff range, of the last policy. STAGE ERROR: a run's mean over passes 960, 980 and 1,000. MEANS are of logarithms: first a game's two seeds, then the ten games.
BAND: 5% to 95% of 10,000 redrawings of the ten games, numpy's default_rng(5); both arms of a comparison get the same games.

  THE LINE: stage error of b (pull 0.1) over a (0.045), networks
      support    at most 0.8, band under 1         first support with a line outside the picked card game
      against    1 and more                        the advice becomes "only where holes are seen"
      between    everything else                   size and band; the advice keeps its limits

Without a line: HOLE FACTOR, after pass 1,000: the error over that with exact play (UC, under 0.0001) at the arm's rare places, those under 1 visit a pass in its own self-play (median over passes 800, 900, 1,000
and both seeds). DROPPED MOVES (dropped_moves.py): places with 10 visits a pass or more where one move is worth at least 0.1 in payoffs (range 2) more than every other while both sides go on as they play now, and
that move has a chance under 0.1%; beside it the places with such a lead at all.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

import numpy as np
import pandas as pd

DRAWN = 10_000
PAIRS = {"b/a": ("b", "a"), "tb/ta": ("tb", "ta"), "a/ta": ("a", "ta"), "b/tb": ("b", "tb")}


def spread(logs):
    """ln by game -> e to the mean, and the band"""
    x = np.asarray(logs, float)
    i = np.random.default_rng(5).integers(len(x), size=(DRAWN, len(x)))
    return math.exp(x.mean()), *(math.exp(q) for q in np.quantile(x[i].mean(1), (0.05, 0.95)))


def stage(scores, arm, column="as_is"):
    """ln of the run's mean error by game and seed"""
    d = scores[(scores.arm == arm) & scores.t.isin(F.STAGE)].groupby(["game", "seed"])[column].agg(["mean", "size"]).sort_index()
    assert len(d) and (d["size"] == len(F.STAGE)).all()
    return np.log(d["mean"])


def by_game(x):
    """The mean of a game's two seeds"""
    n = x.groupby("game").size()
    assert (n == 2).all()
    return x.groupby("game").mean()


def minus(a, b):
    a, b = by_game(a), by_game(b)
    assert list(a.index) == list(b.index)
    return a - b


def judge(value, low, high):
    return "support" if value <= 0.8 and high < 1 else "against" if value >= 1 else "between"


def verdict(scores, one="b", other="a"):
    d = minus(stage(scores, one), stage(scores, other))
    v = spread(d)
    return dict(value=v[0], low=v[1], high=v[2], games=len(d), lower=int((d < 0).sum()), verdict=judge(*v))


# ---------------------------------------------------------------- made-up numbers


def made(rng, effect, swing=0.0, noise=0.0):
    """Scores of ten games, two seeds; effect: ln of b over a; swing: how much it differs from game to game (it sums to 0 over the ten); noise: of each kept policy"""
    base, own, rows = rng.normal(-4, 0.7, 10), rng.normal(size=10), []
    own = swing * (own - own.mean())
    for arm in F.ARMS:
        for g in range(10):
            for s in (1, 2):
                for t in F.KEPT:
                    x = math.exp(base[g] + (arm == "b") * (effect + own[g]) - (arm[0] == "t") * 1.0 + noise * rng.normal())
                    rows.append(dict(arm=arm, game=g, seed=s, t=t, as_is=x, exact=x / 1.1))
    return pd.DataFrame(rows)


def test():
    ok, ln, e, rng = [], math.log, 1e-6, np.random.default_rng(3)
    near = lambda x, y: abs(x - y) < 1e-9                                   # noqa: E731
    # the line by itself, from both sides
    ok += [judge(*x) == w for x, w in (((0.8, 0.6, 0.99), "support"), ((0.8001, 0.6, 0.99), "between"), ((0.8, 0.6, 1.0), "between"), ((0.8, 0.6, 1.2), "between"), ((0.3, 0.2, 0.4), "support"), ((0.9999, 0.9, 1.1), "between"),
                                       ((0.95, 0.92, 0.98), "between"), ((1.0, 0.8, 1.2), "against"), ((1.0, 1.0, 1.0), "against"), ((1.7, 1.3, 2.2), "against"), ((1.05, 0.7, 1.6), "against"))]
    # through the whole analysis
    for effect, word in ((ln(0.8) - e, "support"), (ln(0.8) + e, "between"), (-e, "between"), (e, "against"), (ln(0.3), "support"), (ln(1.6), "against")):
        v = verdict(made(rng, effect))
        ok += [v["verdict"] == word, near(ln(v["value"]), effect), v["games"] == 10, v["lower"] == (10 if effect < 0 else 0), near(v["low"], v["value"]), near(v["high"], v["value"])]
    # the band decides: the same mean, once alike in all games, once swinging
    v = verdict(made(rng, ln(0.7), swing=2.0))
    ok += [near(v["value"], 0.7), v["high"] >= 1, v["verdict"] == "between"]
    v = verdict(made(rng, ln(0.7), swing=0.2))
    ok += [near(v["value"], 0.7), 0.7 < v["high"] < 0.8, 0.6 < v["low"] < 0.7, v["verdict"] == "support"]
    # by hand: one pass of one run four times as large (its stage error doubles, a twentieth of the runs); other passes, the other column, the other arms and the order of the rows count for nothing
    z = made(rng, ln(0.7), swing=0.2)
    y = z.copy()
    y.loc[(y.arm == "b") & (y.game == 3) & (y.seed == 2) & (y.t == 960), "as_is"] *= 4
    ok.append(near(ln(verdict(y)["value"]), ln(0.7) + ln(2) / 20))
    y = z.copy()
    y.loc[~y.t.isin(F.STAGE), "as_is"] *= 7
    y.exact *= 3
    y.loc[y.arm.isin(["ta", "tb"]), "as_is"] *= 5
    ok.append(verdict(y) == verdict(z) and verdict(z.sample(frac=1, random_state=1)) == verdict(z))
    ok.append(near(verdict(z, "a", "ta")["value"], math.e) and verdict(z, "tb", "ta")["value"] == 1)
    # a missing or doubled row or run is refused
    for bad in (z[~((z.arm == "b") & (z.game == 4))], pd.concat([z, z[(z.arm == "a") & (z.t == 1000)].head(1)]), z[~((z.arm == "b") & (z.game == 1) & (z.seed == 1) & (z.t == 980))], z[~((z.arm == "a") & (z.game == 1) & (z.seed == 1))]):
        try:
            verdict(bad)
            ok.append(False)
        except AssertionError:
            ok.append(True)
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers" + ("" if all(ok) else f"; not: {[i for i, x in enumerate(ok) if not x]}"))
    return all(map(bool, ok))


# ---------------------------------------------------------------- the real runs


def read():
    if missing := [f"{s}-{a}" for a in F.ARMS for s in F.draws() if not (F.SCORES / f"{s}-{a}.csv").exists()]:
        raise SystemExit(f"{len(missing)} scores are missing, nothing is opened: {missing[:5]}")
    d = pd.concat([pd.read_csv(F.SCORES / f"{s}-{a}.csv").assign(arm=a, game=s) for a in F.ARMS for s in F.draws()], ignore_index=True)
    d = d[d.who == "net"].drop(columns="who")
    assert (d.groupby(["arm", "game", "seed"]).size() == len(F.KEPT)).all() and len(d) == len(F.ARMS) * F.WANTED * 2 * len(F.KEPT)
    return d


def moves():
    """Dropped moves of every kept policy: arm, game, seed, t, dropped, lead (places with such a lead at all), and the median lead and visits of the dropped ones"""
    import dropped_moves as M
    rows = []
    for s in F.draws():
        g = M.Game(F.json_of(s))
        for a in F.ARMS:
            m = json.load(open(F.PARTS / f"{s}-{a}.json"))
            for (who, seed, t), q in zip(m["index"], np.fromfile(F.PARTS / f"{s}-{a}.f64").reshape(-1, g.n, g.A)):
                if who == "net":
                    gone, there, _, ahead, n = M.dropped(g, q, F.GAMES)
                    rows.append(dict(arm=a, game=s, seed=seed, t=t, dropped=int(gone.sum()), lead=int(there.sum()), often=int((n >= 10).sum()), middle_lead=float(np.median(ahead[gone])) if gone.any() else np.nan,
                                     middle_visits=float(np.median(n[gone])) if gone.any() else np.nan))
    return pd.DataFrame(rows)


def course():
    """The trainer's own readings, every 7th and every 100th pass"""
    return pd.concat([pd.read_csv(F.PARTS / f"{s}-{a}.csv", usecols=["seed", "t", "level"]).assign(arm=a, game=s) for a in F.ARMS for s in F.draws()], ignore_index=True)


def since(readings):
    """The first reading from which on b stays under a by the mean of the logs; None: it isn't under it at the end"""
    x = readings.assign(ln=np.log(readings.level)).groupby(["arm", "t"]).ln.mean()
    d = (x["b"] - x["a"]).sort_index()
    above = np.nonzero(d.to_numpy() >= 0)[0]
    return int(d.index[0]) if not len(above) else None if above[-1] == len(d) - 1 else int(d.index[above[-1] + 1])


def groups(games):
    """name -> seeds of the games with that trait; games: results/f5-games.csv"""
    g = games.assign(hidden=np.where(games.types > 1, "hidden types", "no hidden types"), sees=np.where(games.see, "choices are shown", "choices stay hidden"))
    out = {}
    for c, say in (("hidden", "{}"), ("stages", "{} stages"), ("sees", "{}"), ("actions", "{} moves")):
        out |= {say.format(k): d.seed.tolist() for k, d in g.groupby(c)}
    return out


def numbers(scores, dropped, readings, games):
    """Every number that is reported, by its name"""
    n, good = {}, [s for s in F.draws() if json.loads((F.EXACT / f"{s}.json").read_text())["good"]]
    put = lambda name, x: n.update({name: x[0], f"{name} low": x[1], f"{name} high": x[2]})      # noqa: E731
    err = {a: stage(scores, a) for a in F.ARMS}
    known = scores[scores.game.isin(good)]
    for a in F.ARMS:
        put(f"stage {a}", spread(by_game(err[a])))
        d = known[(known.arm == a) & (known.t == 1000)].set_index(["game", "seed"]).sort_index()
        hole = np.log(d.as_is / d.exact)
        put(f"hole {a}", spread(by_game(hole)))
        n[f"runs with a hole {a}"], n[f"runs counted {a}"] = int((hole >= math.log(1.5)).sum()), len(hole)
        n |= {f"hole {a} {g} {s}": math.exp(x) for (g, s), x in hole.items()}
        n[f"seeds apart {a}"] = math.sqrt(float((err[a].unstack("seed").diff(axis=1).iloc[:, -1] ** 2).mean()))
        n |= {f"stage {a} {g} {s}": math.exp(x) for (g, s), x in err[a].items()}
        n |= {f"rare places {a} {g}": int(x) for g, x in scores[(scores.arm == a) & (scores.t == 1000) & (scores.seed == 1)].set_index("game").rare.items()}
        for t in F.KEPT:
            d = scores[(scores.arm == a) & (scores.t == t)]
            n[f"error {a} {t}"] = math.exp(np.log(d.as_is).mean())
            d = known[(known.arm == a) & (known.t == t)]
            n[f"hole {a} at {t}"] = math.exp(np.log(d.as_is / d.exact).mean())
            d = dropped[(dropped.arm == a) & (dropped.t == t)]
            assert len(d) == 20
            n[f"dropped {a} {t}"], n[f"lead {a} {t}"], n[f"often {a} {t}"], n[f"runs with dropped {a} {t}"] = float(d.dropped.mean()), float(d.lead.mean()), float(d.often.mean()), int((d.dropped > 0).sum())
        n |= {f"dropped {a} {r.game} {r.seed}": int(r.dropped) for r in dropped[(dropped.arm == a) & (dropped.t == 1000)].itertuples()}
        n |= {f"lead {a} {r.game} {r.seed}": int(r.lead) for r in dropped[(dropped.arm == a) & (dropped.t == 1000)].itertuples()}
    for name, (one, other) in PAIRS.items():
        d = minus(err[one], err[other])
        put(name, spread(d))
        n[f"{name} lower in"] = int((d < 0).sum())
        n |= {f"{name} {g}": math.exp(x) for g, x in d.items()} | {f"{name} {g} {s}": math.exp(x) for (g, s), x in (err[one] - err[other]).items()}
        n |= {f"{name} without {g}": math.exp(d.drop(g).mean()) for g in d.index} | {f"{name} seed {s}": math.exp((err[one] - err[other]).xs(s, level="seed").mean()) for s in (1, 2)}
        n |= {f"{name} {k}": math.exp(d[v].mean()) for k, v in groups(games).items()}
        n[f"{name} seeds apart"] = math.sqrt(float(((err[one] - err[other]).unstack("seed").diff(axis=1).iloc[:, -1] ** 2).mean()))
        x = {k: stage(known, k, "exact") for k in (one, other)}
        put(f"{name} exact at rare places", spread(minus(x[one], x[other])))
    n["b under a since pass"] = since(readings)
    n["verdict"] = judge(n["b/a"], n["b/a low"], n["b/a high"])
    return n


def grid(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""]


def everything():
    if not json.loads((F.HOME / "tables-test.json").read_text())["go"]:
        raise SystemExit("f5_tables.py test hasn't passed")
    scores, games = read(), pd.read_csv(F.TABLE)
    dropped, readings = moves(), course()
    n, seeds, arms = numbers(scores, dropped, readings, games), F.draws(), list(F.ARMS)
    v = verdict(scores)
    assert (v["value"], v["low"], v["high"], v["verdict"]) == (n["b/a"], n["b/a low"], n["b/a high"], n["verdict"])
    at = readings[readings.t.isin(F.KEPT)].merge(scores, on=["arm", "game", "seed", "t"])
    assert len(at) and (at.level - at.as_is).abs().max() < 1e-9             # the trainer's reading of a kept pass is the scorer's
    band = lambda k, d=2: f"{n[k]:.{d}f} ({n[k + ' low']:.{d}f} to {n[k + ' high']:.{d}f})"      # noqa: E731
    out = ["# Follow-up F5, the stronger pull in duels: tables", "", "Made by `experiments/f5_tables.py all`. Ten duels, two seeds, 1,000 passes. Means are geometric, bands 5% to 95% of 10,000 redrawings of the games.", "", "## The line", "",
           f"Stage error of b (pull 0.1) over a (0.045), networks: **{band('b/a')}**, lower in {n['b/a lower in']} of 10 games. Verdict: **{n['verdict']}**.", "", "## Beside it", ""]
    out += grid(["Comparison, stage error", "Result", "lower in", "seed 1", "seed 2", "without any one game", "with exact play at each one's rare places"],
                [[k, band(k), f"{n[k + ' lower in']} of 10", f"{n[k + ' seed 1']:.2f}", f"{n[k + ' seed 2']:.2f}", f"{min(n[f'{k} without {g}'] for g in seeds):.2f} to {max(n[f'{k} without {g}'] for g in seeds):.2f}", band(f"{k} exact at rare places")] for k in PAIRS])
    out += grid(["Arm", "Setting", "Stage error", "Hole factor", "Runs with 1.5 or more", "Two seeds apart in ln", "Dropped moves a run at pass 1,000", "of places with such a lead", "of places with 10 visits or more"],
                [[a, F.SAYS[a], band(f"stage {a}", 4), band(f"hole {a}"), f"{n[f'runs with a hole {a}']} of {n[f'runs counted {a}']}", f"{n[f'seeds apart {a}']:.2f}", f"{n[f'dropped {a} 1000']:.2f}", f"{n[f'lead {a} 1000']:.1f}", f"{n[f'often {a} 1000']:.1f}"] for a in arms])
    out += [f"b stays under a from pass {n['b under a since pass'] or 'never'} on (readings every 7 passes, mean of the logs).", "", "## By game", ""]
    g = games.set_index("seed")
    out += grid(["Game", "Place", "Nodes", "Infosets", "Types", "Stages", "Moves", "Levels", "Choices shown", "Spread", "Edge", "Last error of plain CFR", *(f"{a}: stage error" for a in arms), "b/a", "seed 1, seed 2", "tb/ta"],
                [[s, r.place, r.nodes, r.infosets, r.types, r.stages, r.actions, r.levels, "yes" if r.see else "no", f"{r.spread:.2f}", f"{r.edge:.2f}", f"{r.cfr_last:.4f}", *(", ".join(f"{n[f'stage {a} {s} {k}']:.4f}" for k in (1, 2)) for a in arms), f"**{n[f'b/a {s}']:.2f}**",
                  f"{n[f'b/a {s} 1']:.2f}, {n[f'b/a {s} 2']:.2f}", f"{n[f'tb/ta {s}']:.2f}"] for s, r in ((s, g.loc[s]) for s in seeds)])
    out += grid(["Game", *(f"{a}: hole factor (rare places)" for a in arms), *(f"{a}: dropped of places with a lead" for a in arms)],
                [[s, *(", ".join(f"{n[f'hole {a} {s} {k}']:.2f}" if f"hole {a} {s} {k}" in n else "–" for k in (1, 2)) + f" ({n[f'rare places {a} {s}']})" for a in arms), *(", ".join(f"{n[f'dropped {a} {s} {k}']} of {n[f'lead {a} {s} {k}']}" for k in (1, 2)) for a in arms)] for s in seeds])
    out += ["## By trait", ""] + grid(["Games", "How many", *PAIRS], [[k, len(v), *(f"{n[f'{p} {k}']:.2f}" for p in PAIRS)] for k, v in groups(games).items()])
    out += ["## By pass", ""] + grid(["Pass", *(f"{a}: {w}" for w in ("error", "hole factor") for a in arms), *(f"{a}: dropped" for a in arms)],
                                     [[t, *(f"{n[f'error {a} {t}']:.4f}" for a in arms), *(f"{n[f'hole {a} at {t}']:.2f}" for a in arms), *(f"{n[f'dropped {a} {t}']:.2f} of {n[f'lead {a} {t}']:.1f}" for a in arms)] for t in F.KEPT])
    (F.RESULTS / "f5-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    (F.RESULTS / "f5-numbers.json").write_text(json.dumps(n, indent=0), encoding="utf-8", newline="\n")
    scores.to_csv(F.RESULTS / "f5-scores.csv.gz", index=False)
    dropped.to_csv(F.RESULTS / "f5-dropped.csv", index=False)
    readings.to_csv(F.RESULTS / "f5-course.csv.gz", index=False)
    print("\n".join(out))
    return True


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "all"):
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter(f"tables {what}")
    with C.turn(40):
        good = dict(test=test, all=everything)[what]()
    if what == "test":
        (F.HOME / "tables-test.json").write_text(json.dumps(dict(go=bool(good))))
    meter.write()
    sys.exit(not good)
