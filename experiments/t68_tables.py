"""Topic 68: the verdicts on P1 and P2, and the tables beside them            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t68_tables.py test      the verdict code on made-up numbers, every case and both sides of each line
    python experiments/t68_tables.py verdicts  P1 and P2 from results/t68-scores.csv -> results/t68-verdicts.json. Refuses unless `test` holds and every part is there
    python experiments/t68_tables.py tables    everything else -> results/t68-tables.md, results/t68-by-game.csv, results/t68-by-round.csv

Written before any run of the topic was looked at. Plan and amendments 1 to 10: research_topics_8/68-when-nothing-comes-back.md in claude-scratch.

MEASURE. Hidden error of the averaged weights at round 800, in payoffs of range 2 (t68_score.py), mean over the 64 disguises: for `new` the 64 unseen ones, for `64` its own, for `one` that one. A game is the mean of its two
seeds, a setting the plain mean of its twelve games. BANDS: 90%, 10,000 redrawings of the games within each family (numpy's default_rng(68)).
P1, pull 0.045, `new` minus `64`: holds if it is at least 0.02 with the band above 0 AND at least 0.01 by the stricter count; against if it is at most 0.005 by the plain count, whatever the stricter one says; else between.
P2, `new`, pull 0.1 over 0.045 (ratio of the means): no verdict if 0.045 has less than 0.01; holds at 0.25 or less; against at 0.6 or more; else between.
"""

import json
import sys

sys.dont_write_bytecode = True
import t68_core as K

import numpy as np
import pandas as pd

LINES = dict(p1=(0.02, 0.005), strict=0.01, base=0.01, p2=(0.25, 0.6))
LAST, FAULT = K.ROUNDS, 0.02


def by_game(d, wear, pull, column="hidden", who="avg", where="own", t=LAST, only=None):
    """One number a game, the mean of its seeds, signal first. only: these games instead of all twelve (for what stands beside the tables)"""
    x = d[(d.wear == wear) & (d.pull == pull) & (d.who == who) & (d.set == where) & (d.t == t)]
    x = x if only is None else x[x.game.isin(only)]
    n = x.groupby(["family", "game"], sort=False).agg(v=(column, "mean"), seeds=("seed", "nunique"), rows=("seed", "size"))
    assert len(n) == (K.WANTED * 2 if only is None else len(only)) and (n.seeds == 2).all() and (n.rows == 2).all(), (wear, pull, who, where, t, len(n))
    return n.v.sort_index(ascending=False)


def redrawn(*series):
    """The means of 10,000 redrawings of the games within each family, the same games for all the series"""
    fam = series[0].index.get_level_values("family").to_numpy()
    assert all((s.index == series[0].index).all() for s in series)
    rng, pick = np.random.default_rng(68), []
    for f in K.FAMILIES:
        at = np.flatnonzero(fam == f)
        if len(at):
            pick.append(at[rng.integers(len(at), size=(10_000, len(at)))])
    pick = np.concatenate(pick, 1)
    return [s.to_numpy()[pick].mean(1) for s in series]


def band(x):
    return [float(v) for v in np.quantile(x, (0.05, 0.95))]


def judge_p1(plain, low, strict):
    holds, against = LINES["p1"]
    if plain <= against:
        return "against"
    if plain >= holds and low > 0 and strict >= LINES["strict"]:
        return "holds"
    return "between"


def judge_p2(base, ratio):
    if base < LINES["base"]:
        return "no verdict"
    holds, against = LINES["p2"]
    return "holds" if ratio <= holds else "against" if ratio >= against else "between"


def verdicts(d, who="avg"):
    out = {}
    a, b, c, e = (by_game(d, w, "045", col, who) for col in ("hidden", "strict") for w in ("new", "64"))
    x, y = redrawn(a - b, c - e)
    p = dict(new=a.mean(), sixty_four=b.mean(), plain=(a - b).mean(), plain_band=band(x), strict_new=c.mean(), strict_64=e.mean(), strict=(c - e).mean(), strict_band=band(y))
    p["verdict"] = judge_p1(p["plain"], p["plain_band"][0], p["strict"])
    p["why"] = [f"plain {'>=' if p['plain'] >= 0.02 else '<'} 0.02", f"band {'above' if p['plain_band'][0] > 0 else 'reaches'} 0", f"strict {'>=' if p['strict'] >= 0.01 else '<'} 0.01"]
    out["P1"] = p
    f = by_game(d, "new", "100", "hidden", who)
    x, y = redrawn(f, a)
    with np.errstate(all="ignore"):
        q = dict(at_045=a.mean(), at_100=f.mean(), ratio=f.mean() / a.mean(), ratio_band=band(x / y))
    q["verdict"] = judge_p2(q["at_045"], q["ratio"])
    out["P2"] = q
    return {k: {m: v if isinstance(v, (str, list)) else float(v) for m, v in r.items()} for k, r in out.items()}


# ---------------------------------------------------------------- made-up numbers


def made(new, many, strict_new=None, strict_many=None, high=None):
    """A frame like results/t68-scores.csv. The arguments are twelve numbers each, signal first; everything the verdicts mustn't look at is filled with nonsense"""
    rng, rows = np.random.default_rng(1), []
    games = [("signal", f"signal:seed={k}") for k in range(6)] + [("leduc", f"leduc:x{k}") for k in range(6)]
    strict_new, strict_many, high = (x if x is not None else y for x, y in ((strict_new, new), (strict_many, many), (high, new)))
    right = {("new", "045"): (new, strict_new), ("64", "045"): (many, strict_many), ("new", "100"): (high, high)}
    for k, (fam, g) in enumerate(games):
        for wear in K.WEARS:
            for pull in K.PULLS:
                for where in ("own", "unseen") if wear == "64" else ("own",):
                    for who in ("last", "avg"):
                        for t in (700, 800):
                            for seed in (1, 2):
                                h, s = 5 * rng.random(2)
                                if (wear, pull) in right and where == "own" and who == "avg" and t == 800:
                                    h, s = (x[k] + (0.003 if seed == 1 else -0.003) for x in right[wear, pull])      # seeds differ, their mean counts
                                rows.append(dict(family=fam, game=g, wear=wear, pull=pull, set=where, who=who, seed=seed, t=t, hidden=h, strict=s))
    return pd.DataFrame(rows).sample(frac=1, random_state=0)


def test():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}")
    even = lambda x: [x] * 12                                               # noqa: E731
    # P1: every case and both sides of every line. All games alike, so that the band has no width
    for name, new, many, sn, sm, want in (
            ("plain just over 0.02, strict just over 0.01", 0.0501, 0.03, 0.0401, 0.03, "holds"),
            ("plain just under 0.02", 0.0499, 0.03, 0.0499, 0.03, "between"),
            ("plain over, strict just under 0.01: wobble", 0.0501, 0.03, 0.0399, 0.03, "between"),
            ("plain just over 0.005", 0.0351, 0.03, 0.0351, 0.03, "between"),
            ("plain just under 0.005", 0.0349, 0.03, 0.0349, 0.03, "against"),
            ("plain just under 0.005, strict large", 0.0349, 0.03, 0.08, 0.03, "against"),
            ("plain below 0", 0.01, 0.03, 0.01, 0.03, "against"),
            ("large", 0.2, 0.01, 0.19, 0.01, "holds")):
        r = verdicts(made(even(new), even(many), even(sn), even(sm)))["P1"]
        say(f"P1, {name}", r["verdict"] == want and abs(r["plain"] - (new - many)) < 1e-12 and abs(r["strict"] - (sn - sm)) < 1e-12, f"{r['plain']:.4f} ({r['plain_band'][0]:.4f} to {r['plain_band'][1]:.4f}), strict {r['strict']:.4f}: {r['verdict']}")
    # the band: one game carries everything, or five do
    for name, first, want in (("one game of twelve carries it", [0.36] + [0.0] * 5, "between"), ("three games of six carry it", [0.12] * 3 + [0.0] * 3, "holds"), ("two games of six carry it", [0.18] * 2 + [0.0] * 4, "between")):
        r = verdicts(made(first + [0.0] * 6, even(0.0)))["P1"]
        say(f"P1, {name}", r["verdict"] == want and (r["plain_band"][0] > 0) == (want == "holds"), f"{r['plain']:.3f} ({r['plain_band'][0]:.3f} to {r['plain_band'][1]:.3f}): {r['verdict']}")
    say("P1's own rule, on the lines", [judge_p1(*x) for x in ((0.02, 1e-9, 0.01), (0.02, 0.0, 0.01), (0.02, -0.01, 0.01), (0.005, 0.001, 1), (0.5, 0.1, 0.0))] == ["holds", "between", "between", "against", "between"])
    # P2
    for name, base, high, want in (("ratio just under 0.25", 0.08, 0.0199, "holds"), ("just over 0.25", 0.08, 0.0201, "between"), ("just under 0.6", 0.08, 0.0479, "between"), ("just over 0.6", 0.08, 0.0481, "against"), ("0.1 is worse", 0.08, 0.2, "against"),
                                   ("0.045 has just under 0.01", 0.00999, 0.0, "no verdict"), ("0.045 has just over 0.01", 0.01001, 0.001, "holds"), ("nothing hidden at all", 0.0, 0.0, "no verdict")):
        r = verdicts(made(even(base), even(0.0), high=even(high)))["P2"]
        say(f"P2, {name}", r["verdict"] == want and abs(r["at_100"] - high) < 1e-12, f"{r['at_045']:.4f}, {r['at_100']:.4f}: {r['verdict']}")
    r = verdicts(made([0.12] * 6 + [0.0] * 6, even(0), high=[0.012] * 6 + [0.06] * 6))["P2"]
    say("P2 is a ratio of means, not a mean of ratios", abs(r["ratio"] - 0.036 / 0.06) < 1e-12 and r["verdict"] in ("against", "between"))
    # redrawing within families: a difference between the families alone gives no width
    r = verdicts(made([0.1] * 6 + [0.02] * 6, even(0.0)))["P1"]
    say("bands redraw within families", r["plain_band"][1] - r["plain_band"][0] < 1e-12 and abs(r["plain"] - 0.06) < 1e-12)
    d = made(even(0.05), even(0.03))
    try:
        verdicts(d[~((d.wear == "64") & (d.seed == 2) & (d.game == "leduc:x3"))])
        say("a missing run stops it", False)
    except AssertionError:
        say("a missing run stops it", True)
    # the last weights take the same way
    e = d.assign(who=d.who.map({"last": "avg", "avg": "last"}))
    say("`last` reads the last weights", abs(verdicts(e, "last")["P1"]["plain"] - 0.02) < 1e-12)
    print(f"{sum(ok)} of {len(ok)} hold")
    K.say("tables-test", all(ok))
    return all(ok)


# ---------------------------------------------------------------- the real numbers


def scores():
    d = pd.read_csv(K.SCORES, dtype={"pull": str, "wear": str})
    have = set(d[["game", "wear", "pull"]].itertuples(index=False, name=None))
    assert have >= set(K.networks()) and have - set(K.networks()) <= set(K.tables()), "not every network is there"
    return d


def text(r):
    p, q = r["P1"], r["P2"]
    b = lambda x: f"({x[0]:.3f} to {x[1]:.3f})"                             # noqa: E731
    return (f"P1 {p['verdict']}: new {p['new']:.4f} - 64 {p['sixty_four']:.4f} = {p['plain']:.4f} {b(p['plain_band'])}; stricter count {p['strict_new']:.4f} - {p['strict_64']:.4f} = {p['strict']:.4f} {b(p['strict_band'])} [{', '.join(p['why'])}]\n"
            f"P2 {q['verdict']}: new at 0.1 {q['at_100']:.4f} over 0.045 {q['at_045']:.4f} = {q['ratio']:.3f} {b(q['ratio_band'])}")


def show_verdicts():
    assert K.said("tables-test"), "`test` comes first"
    d = scores()
    out = {who: verdicts(d, who) for who in ("avg", "last")}
    K.VERDICTS.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("THE LINES (averaged weights, round 800)\n" + text(out["avg"]) + "\n\nbeside them, last weights\n" + text(out["last"]))


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def tables():
    d, out = scores(), ["# Topic 68: tables", "", "Made by `experiments/t68_tables.py tables`. Errors in payoffs of range 2, both seats together. Only P1 and P2 have lines; everything below them was looked at afterwards.", ""]
    v = json.loads(K.VERDICTS.read_text())
    out += ["## The lines", "", "```", text(v["avg"]), "```", "", "Last weights:", "", "```", text(v["last"]), "```", ""]
    have = set(d[["game", "wear", "pull"]].itertuples(index=False, name=None))
    tabled = [g for g in K.games() if all((g, "table", p) in have for p in K.PULLS)]
    out += [f"**Tables** beside `one`: {len(tabled)} of 12 games ({', '.join(tabled) or 'none'}). Where a table stands, networks and tables are compared on these games only.", ""]
    f, sets = "{:.4f}".format, [("one", "own"), ("64", "own"), ("64", "unseen"), ("new", "own")]
    lines = [(w, s, None) for w, s in sets] + ([("one", "own", tabled), ("table", "own", tabled)] if tabled else [])
    name = lambda w, s: {"one": "one", "new": "new", "table": "table, one"}.get(w, "64, its own" if s == "own" else "64, unseen")      # noqa: E731
    for who in ("avg", "last"):
        rows = []
        for w, s, only in lines:
            for p in K.PULLS:
                x = {c: by_game(d, w, p, c, who, s, only=only) for c in ("err", "open", "hidden", "strict", "always", "nofold", "fold", "folded", "drop", "lead", "drop4", "lead4", "mean_hidden")}
                h = d[(d.wear == w) & (d.pull == p) & (d.set == s) & (d.who == who) & (d.t == LAST) & (d.game.isin(only) if only else True)]
                rows.append([name(w, s) + (f" ({len(only)} games)" if only else ""), K.PULLS[p], f(x["err"].mean()), f(x["open"].mean()), f(x["hidden"].mean()), f(x["strict"].mean()), f"{x['always'].mean() / max(x['hidden'].mean(), 1e-12):.2f}", f(x["mean_hidden"].mean()), f"{(h.hidden > FAULT).sum()} of {len(h)}",
                             f(x["nofold"].mean()), f"{100 * x['fold'].mean():.1f}%", f"{x['folded'].mean():.2f}", f"{x['drop'].mean():.2f} of {x['lead'].mean():.1f}", f"{x['drop4'].mean():.2f} of {x['lead4'].mean():.1f}"])
        out += [f"## Round 800, {'averaged' if who == 'avg' else 'last'} weights, mean of twelve games", ""]
        out += md(["Disguises", "Pull", "Whole error", "Open", "**Hidden**", "Stricter", "Given up under all: share of the hidden error", "Hidden, policy averaged over the disguises", "Runs over 0.02", "Error without folded sure wins", "Chance of folding a sure win", "Such places folded",
                   "Dropped moves of places with a lead (10 visits in 49,880)", "(10 visits in 4,000)"], rows)
    out += ["## Differences by family, hidden error, averaged weights", ""]
    rows = []
    for what, a, b in (("new - 64", ("new", "045"), ("64", "045")), ("new - 64, pull 0.1", ("new", "100"), ("64", "100")), ("64 - one", ("64", "045"), ("one", "045")), ("64 - one, pull 0.1", ("64", "100"), ("one", "100")), ("new, 0.1 - 0.045", ("new", "100"), ("new", "045")),
                       ("64, 0.1 - 0.045", ("64", "100"), ("64", "045")), ("one, 0.1 - 0.045", ("one", "100"), ("one", "045")), *((f"one - table, pull {K.PULLS[p]} ({len(tabled)} games)", ("one", p), ("table", p)) for p in K.PULLS if tabled)):
        only = tabled if "table" in b else None
        for column in ("hidden", "open"):
            x = by_game(d, *a, column, only=only) - by_game(d, *b, column, only=only)
            line = [what, column]
            for fam in (None, *K.FAMILIES):
                y = x if fam is None else x[x.index.get_level_values("family") == fam]
                if not len(y):
                    line.append("-")
                    continue
                lo, hi = band(redrawn(y)[0])
                line.append(f"{y.mean():.4f} ({lo:.4f} to {hi:.4f})")
            top = x.abs().sort_values(ascending=False)
            keep = x.drop(top.index[0])
            rows.append(line + [int((x >= FAULT).sum()), int((x <= -FAULT).sum()), f(keep.mean()) if len(keep) else "-"])
    out += md(["Difference", "Error", "All (90% band)", "signal", "leduc", "Games at +0.02 or more", "at -0.02 or less", "Without the largest game"], rows)
    out += ["## Every game, averaged weights, round 800: hidden error (open error)", ""]
    t, rows, wide = pd.read_csv(K.TABLE).set_index("game"), [], []
    sets += [("table", "own")] if tabled else []
    cells = {(w, p, s): tuple(by_game(d, w, p, c, "avg", s, only=tabled if w == "table" else None).reindex([(K.family(g), g) for g in K.games()]) for c in ("hidden", "open")) for w, s in sets for p in K.PULLS}
    for g in sorted(K.games(), key=lambda g: g.split(":")[0], reverse=True):
        key = (K.family(g), g)
        rows.append([g, t.infosets[g], t.cap[g], t.sure[g], *(f"{cells[w, p, s][0][key]:.3f} ({cells[w, p, s][1][key]:.3f})" for p in K.PULLS for w, s in sets if s == "own")])
        wide.append(dict(game=g) | {f"{w}-{p}-{s}-{n}": cells[w, p, s][k][key] for w, p, s in cells for k, n in enumerate(("hidden", "open"))})
    out += md(["Game", "Places", "Raises", "Sure places", *(f"{w}, {K.PULLS[p]}" for p in K.PULLS for w, s in sets if s == "own")], rows)
    pd.DataFrame(wide).to_csv(K.RESULTS / "t68-by-game.csv", index=False, float_format="%.6g")
    out += ["Seed 1 / seed 2, `new` and `64` at 0.045:", ""]
    x = d[(d.pull == "045") & (d.who == "avg") & (d.set == "own") & (d.t == LAST)].set_index(["game", "wear", "seed"]).hidden
    out += md(["Game", "new", "64", "one"], [[g, *(f"{x[g, w, 1]:.3f} / {x[g, w, 2]:.3f}" for w in ("new", "64", "one"))] for g in K.games()])
    r = d.groupby(["wear", "pull", "set", "who", "t"], sort=False)[["err", "open", "hidden", "strict", "drop", "lead", "drop4", "lead4", "fold", "nofold"]].mean().reset_index()
    r.to_csv(K.RESULTS / "t68-by-round.csv", index=False, float_format="%.6g")
    for column, title in (("drop", "Dropped moves by round (10 visits in 49,880 games)"), ("hidden", "Hidden error by round")):
        out += [f"## {title}, last weights", ""]
        y = r[(r.who == "last") & (r.set == "own")].pivot_table(index=["wear", "pull"], columns="t", values=column, sort=False)
        out += md(["Disguises", "Pull", *map(str, y.columns)], [[w, K.PULLS[p], *(f"{v:.2f}" if column == "drop" else f"{v:.4f}" for v in z)] for (w, p), z in zip(y.index, y.to_numpy())])
    s = []
    for g, w, p in [x for x in K.parts() if x in have]:
        e = pd.read_csv(str(K.stem(g, w, p)) + ".csv")
        s.append(dict(wear=w, pull=p, family=K.family(g), spread=e[(e.what == "spread") & (e.t > LAST - 100)].value.mean(), strength=e[e.what == "spread"].second.unique().tolist()))
    s = pd.DataFrame(s)
    assert all(x == [K.PULLS[p]] for x, p in zip(s.strength, s.pull))
    out += ["## Spread of the advantages, rounds 701 to 800", "", "The pull in payoffs is the setting's in every round of every run. With topic 52's setting it would have been 0.1 times these.", ""]
    y = s.groupby(["wear", "pull", "family"], sort=False).spread.mean().unstack("family")
    out += md(["Disguises", "Pull", *y.columns], [[w, K.PULLS[p], *(f"{v:.3f}" for v in z)] for (w, p), z in zip(y.index, y.to_numpy())])
    (K.RESULTS / "t68-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "verdicts", "tables"):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.C.Meter(f"tables {what}")
    with K.C.turn(20):
        good = dict(test=test, verdicts=show_verdicts, tables=tables)[what]()
    meter.write()
    sys.exit(good is False)
