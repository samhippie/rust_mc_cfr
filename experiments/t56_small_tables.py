"""Topic 56, step 2: do small games predict which recipe is better on large games, and better with few games a round? Verdicts and tables

    python experiments/t56_small_tables.py tables     results/t56-small-readings.csv.gz, t56-small-errors.csv, t56-small-pairs.csv, t56-small-verdicts.json, t56-small-tables.md; refuses unless every
                                                      run is there and t56_small_tables_tests.py has passed with this file and t56_tables.py as they are

Pairs, ratios, what counts, what is right: t56_tables.py, whose functions are used and whose results stay as they are. LARGE: the errors of step 1.
SHARE (amendment 21). In every large game its counting pairs at round 800, each predicted by the sign of the mean log ratio over the eight small games, both seeds. Right pairs over counting pairs, then
the mean over the eight large games.
KINDS. `many`: small games at 4,000 games a round. `few`: as many games as give the large games' visits per node. `early`: `many`, read at the round at which its visits per node equal the large games' at
round 800 (t56_small_games.py).
BAND (amendment 22). 5% to 95% of 10,000 redrawings, small and large games separately, four and four within the families; the same redrawings for all kinds, so differences have bands, too.
FIRST LINE (the plan's table; amendment 23: its rows in this order)
  few at least 0.70 and at least 0.15 above many      small tests use few games a round
  many at least 0.70                                  we go on as before
  both under 0.60                                     we stop choosing recipes on tiny games
  the rest                                            between
SECOND LINE (amendment 26). The same share over the counting pairs whose two recipes have the SAME share of uniform play; `few` less `many`
  at least 0.15 and the band above 0                  small tests use few games a round, even if the first line says `as before`
  -0.05 to 0.05                                       it doesn't matter here, we go on as before
  the rest                                            the number and its band, without advice
FORWARD (asked for before any run; no line). The 28 pairs of recipes sorted by the size of the win in the small games, exp of the absolute mean log ratio over the eight games and both seeds; then in how
many of ALL pairs of the large games, not only counting ones, the sign of the mean log ratio over the two seeds fits. A pair of recipes gives eight pairs, one a large game.
CHANCE. The share after the recipes are shuffled within each of the sixteen games, 1,000 times.
"""

import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t56_tables as T

FIRST = {"few": "small tests use few games a round", "before": "we go on as before", "stop": "we stop choosing recipes on tiny games", "between": "between the lines: the shares and their bands"}
SECOND = {"few": "small tests use few games a round, whatever the first line says", "same": "it doesn't matter here, we go on as before", "open": "the number and its band, without advice"}
SAME = np.array([T.RECIPES[a][3] == T.RECIPES[b][3] for a, b in T.PAIRS])
TINY = 1e-12
WINS = (1.25, 1.5, 2, 3, math.inf)


# ---------------------------------------------------------------- the analysis, from arrays alone


def first_line(many, few):
    if few >= 0.70 - TINY and few - many >= 0.15 - TINY:
        return "few"
    if many >= 0.70 - TINY:
        return "before"
    return "stop" if many < 0.60 - TINY and few < 0.60 - TINY else "between"


def second_line(value, band):
    if value >= 0.15 - TINY and band[0] > 0:
        return "few"
    return "same" if abs(value) <= 0.05 + TINY else "open"


def used(large, pairs=None, ratio=T.RATIO):
    use = T.counting(T.ratios(large), ratio)
    return use if pairs is None else use & pairs


def by_large(small, large, pairs=None, ratio=T.RATIO):
    """Each large game's share of right pairs, predicted from all these small games"""
    return T.by_game(T.hits(T.ratios(small).mean(2).sum(0)[None], T.ratios(large).mean(2)), used(large, pairs, ratio))


def redraws(small, large, times, pairs=None):
    """The share in every redrawing. times: how often each small and each large game is drawn"""
    guess = times[0] @ T.ratios(small).mean(2)
    return T.weighted(T.by_game(T.hits(guess[:, None], T.ratios(large).mean(2)[None]), used(large, pairs)[None]), times[1])


def mean(x):
    return float(np.nanmean(x))


def one_kind(small, large, times, families):
    """All numbers of one reading of the small games against one of the large ones, and the redrawn shares"""
    draws = {"all": redraws(small, large, times), "same": redraws(small, large, times, SAME)}
    a, b = by_large(small, large), by_large(small, large, SAME)
    f = np.asarray(families)
    own, other = (mean(np.concatenate([by_large(small[(f == g) == mine], large[f == g]) for g in dict.fromkeys(families)])) for mine in (True, False))
    hit = T.hits(T.ratios(small).mean(2).sum(0)[None], T.ratios(large).mean(2))
    u = used(large, SAME)
    rng, chance = np.random.default_rng(T.SEED + 3), []
    for _ in range(T.SHUFFLED):
        s, l = (np.stack([x[rng.permutation(8)] for x in E]) for E in (small, large))
        chance.append(mean(by_large(s, l)))
    return dict(share=mean(a), band=T.band(draws["all"]), games=[float(x) for x in a], same_share=mean(b), same_share_band=T.band(draws["same"]), same_share_games=[float(x) for x in b],
                same_share_pooled=float((hit * u).sum() / max(1, u.sum())), own_family=own, other_family=other, chance=mean(chance), chance_band=T.band(np.array(chance)),
                chance_as_high=float(np.mean(np.array(chance) >= mean(a) - TINY)), among_themselves=T.share(small),
                forward=dict(all=forward(small, large), same=forward(small, large, SAME))), draws


def forward(small, large, pairs=None):
    """For each size of the win in the small games: how many pairs of recipes, how many pairs in the large games, and in how many of these the sign fits"""
    guess, use = T.ratios(small).mean(2).mean(0), np.ones(len(T.PAIRS), bool) if pairs is None else pairs
    fit, win = T.hits(guess[None], T.ratios(large).mean(2)), np.exp(np.abs(guess))
    out = []
    for a, b in zip(WINS, WINS[1:]):
        k = use & (win >= a - TINY) & (win < b - TINY)
        out.append(dict(least=a, below=None if b == math.inf else b, recipe_pairs=int(k.sum()), pairs=int(k.sum()) * len(large), fit=float(fit[:, k].sum())))
    return dict(classes=out, below_all=int((use & (win < WINS[0] - TINY)).sum()))


def difference(few, many, draws):
    out = {}
    for k, name in (("all", "share"), ("same", "same_share")):
        out[k] = dict(value=few[name] - many[name], band=T.band(draws["few"][k] - draws["many"][k]))
    return out


def switches(small, large, times):
    """Every switch's effect in both sizes, and in how many large games it has the sign of its mean over the small ones"""
    s, l = T.effects(small), T.effects(large)
    show = lambda e, t, k: dict(effect=float(np.exp(e[:, k].mean())), band=T.band(np.exp(t @ e[:, k] / t.sum(1))), games=np.exp(e[:, k]).tolist())      # noqa: E731
    return [dict(switch=w, right=float(T.hits(s[:, k].sum(), l[:, k]).sum()), small=show(s, times[0], k), large=show(l, times[1], k)) for k, w in enumerate(T.SWITCHES)]


def everything(small, large, families):
    """small: {reading: {kind: errors}}, large: {reading: errors}; readings `decides`, `early` (round 200) and `averaged`, kinds `many` and `few`, and with `decides` also `early`"""
    times = T.redrawn(families, seed=T.SEED + 5), T.redrawn(families, seed=T.SEED + 6)
    out = {}
    for reading, kinds in small.items():
        x = {k: one_kind(E, large[reading], times, families) for k, E in kinds.items()}
        m = {k: a for k, (a, _) in x.items()}
        m["difference"] = difference(m["few"], m["many"], {k: b for k, (_, b) in x.items()})
        m["first"], m["second"] = first_line(m["many"]["share"], m["few"]["share"]), second_line(m["difference"]["same"]["value"], m["difference"]["same"]["band"])
        m["switches"] = {k: switches(E, large[reading], times) for k, E in kinds.items()}
        out[reading] = m
    s, l = small["decides"], large["decides"]
    v = T.ratios(l).mean(2)
    out["large"] = dict(share=T.share(l), same_share=mean(T.by_game(T.hits(T.others(v), v), used(l, SAME))), counting=T.counting(T.ratios(l)).sum(1).tolist(), counting_same=used(l, SAME).sum(1).tolist())
    gap = lambda a, b, big: [mean(by_large(s["few"][a], l[b], SAME)) - mean(by_large(s["many"][a], l[b], SAME)), mean(by_large(s["few"][a], l[b])), mean(by_large(s["many"][a], l[b]))]      # noqa: E731
    rest = lambda g: np.arange(8) != g                                      # noqa: E731
    every = np.ones(8, bool)
    out["without_small"] = [gap(rest(g), every, l) for g in range(8)]
    out["without_large"] = [gap(every, rest(g), l) for g in range(8)]
    out["ratios"] = {str(r): {k: [mean(by_large(s[k], l, None, r)), mean(by_large(s[k], l, SAME, r))] for k in ("many", "few")} for r in (1.2, 1.3)}
    return out


# ---------------------------------------------------------------- the runs


def load():
    import t56_small_runs as R
    out = []
    for g in R.Z.games():
        for kind in R.KINDS:
            for k in range(1, 9):
                f = R.part(g, kind, k).with_suffix(".csv")
                if not f.exists():
                    raise SystemExit(f"{f.name} isn't there yet")
                out.append(pd.read_csv(f).assign(game=g, kind=kind, recipe=k))
    return pd.concat(out, ignore_index=True)


def fingerprint():
    return hashlib.sha256(open(__file__, "rb").read() + open(T.__file__, "rb").read()).hexdigest()


def tables():
    import t56_small_runs as R
    S = R.S
    stamp = S.HOME / "small-analysis-tested.json"
    if not stamp.exists() or json.loads(stamp.read_text()) != fingerprint():
        raise SystemExit("run t56_small_tables_tests.py first: the analysis hasn't been tested as it is")
    t, big = pd.read_csv(R.Z.TABLE), pd.read_csv(S.TABLE)
    kinds, names, d = pd.read_csv(R.Z.KINDS), t.game.tolist(), load()
    assert t.family.tolist() == big.family.tolist()
    rounds = R.table()
    e = pd.read_csv(S.RESULTS / "t56-errors.csv")
    large = {k: e.set_index(["game", "recipe", "seed"])[c].unstack("seed").loc[big.game].to_numpy().reshape(8, 8, 2) for k, c in (("decides", "error"), ("early", "early"), ("averaged", "averaged"))}
    pick = lambda kind, what, at: T.errors(d[d.kind == kind], names, what, (at,))      # noqa: E731
    x = d[(d.kind == "many") & (d.what == "last") & (d.t == d.game.map({g: r["early"] for g, r in rounds.items()}))].groupby(["game", "recipe", "seed"]).value
    assert len(x) == 128 and (x.size() == 1).all()
    early = x.first().unstack("seed").loc[names].to_numpy().reshape(8, 8, 2)
    small = {"decides": dict(many=pick("many", "last", 800), few=pick("few", "last", 800), early=early),
             "early": {k: pick(k, "last", 200) for k in ("many", "few")}, "averaged": {k: pick(k, "avg", 800) for k in ("many", "few")}}
    v = everything(small, large, t.family.tolist())
    uniform = [float(d[(d.game == g) & (d.what == "uniform")].value.iloc[0]) for g in names]
    spread = d[(d.what == "spread") & (d.t > 700)].groupby(["game", "kind", "recipe"]).value.mean()
    d[d.what != "spread"].to_csv(S.RESULTS / "t56-small-readings.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    pd.DataFrame([dict(game=g, family=t.family[i], kind=k, recipe=r + 1, **dict(zip(T.SWITCHES, T.RECIPES[r])), seed=s + 1, error=small["decides"][k][i, r, s], early=early[i, r, s] if k == "many" else None,
                       round_200=small["early"][k][i, r, s], averaged=small["averaged"][k][i, r, s], pull_in_payoffs=T.RECIPES[r][0] * spread[g, k, r + 1]) for i, g in enumerate(names) for k in ("many", "few") for r in range(8) for s in (0, 1)]).to_csv(S.RESULTS / "t56-small-errors.csv", index=False)
    r = T.ratios(large["decides"])
    guess = {k: T.ratios(E).mean(2).mean(0) for k, E in small["decides"].items()}
    pd.DataFrame([dict(large_game=g, first=a + 1, second=b + 1, same_share=bool(SAME[p]), ratio=math.exp(r[i, p].mean()), counts=bool(T.counting(r)[i, p]), **{f"small_{k}": math.exp(y[p]) for k, y in guess.items()},
                       **{f"right_{k}": float(T.hits(y[p], r[i, p].mean())) for k, y in guess.items()}) for i, g in enumerate(big.game) for p, (a, b) in enumerate(T.PAIRS)]).to_csv(S.RESULTS / "t56-small-pairs.csv", index=False)
    (S.RESULTS / "t56-small-verdicts.json").write_text(json.dumps(v, indent=1))
    text = page(t, big, kinds, v, small, uniform)
    (S.RESULTS / "t56-small-tables.md").write_text(text, encoding="utf-8")
    print(text)


def points(x, signed=True):
    return f"{100 * x:+.0f}" if signed else f"{100 * x:.0f}"


def page(t, big, kinds, v, small, uniform):
    pct, of, m, out = T.pct, T.of, v["decides"], []
    add, names, d = out.append, t.game.tolist(), v["decides"]["difference"]
    spans = lambda b, *lines: [f"{100 * x:g}%" for x in lines if b[0] < x <= b[1]]      # noqa: E731
    add("# Topic 56, step 2: do small games predict which recipe is better on large games?\n")
    add("Written by `experiments/t56_small_tables.py`. Plan: `research_topics_6/56-how-many-games-for-a-verdict.md` in claude-scratch, amendments 17 to 26. The eight recipes of step 1 on eight small games. *Right:* the recipe that is better on the mean "
        "of the small games is also better in the large game. Only the large games' counting pairs of step 1. Brackets: 90% band, small and large games redrawn.\n")
    add("*Many:* 4,000 games a round. *Few:* as many as give the large games' visits per node. *Many, read early:* the round at which its visits per node equal the large games' at the end.\n")
    add("## Verdicts\n")
    add("| Small games | Right, all pairs | Right, pairs with the same share of uniform play | Chance, all pairs |\n|---|---|---|---|")
    for k, name in (("many", "**Many**"), ("few", "**Few**"), ("early", "Many, read early")):
        x = m[k]
        add(f"| {name} | {pct(x['share'])} ({of(x['band'])}) | {pct(x['same_share'])} ({of(x['same_share_band'])}) | {pct(x['chance'])} ({of(x['chance_band'])}) |")
    add(f"| *Few* less *many*, points | {points(d['all']['value'])} ({points(d['all']['band'][0])} to {points(d['all']['band'][1])}) | **{points(d['same']['value'])} ({points(d['same']['band'][0])} to {points(d['same']['band'][1])})** | |")
    add(f"| Seven other large games (step 1) | {pct(v['large']['share'])} | {pct(v['large']['same_share'])} | |\n")
    add(f"- **First line, all pairs: {FIRST[m['first']]}.**")
    add(f"- **Second line, pairs with the same share (amendment 26): {SECOND[m['second']]}.**\n")
    add("Lines inside a band: " + "; ".join(f"*{k}* {', '.join(spans(m[k]['band'], 0.6, 0.7)) or 'none of 60% and 70%'}" for k in ("many", "few")) + f"; difference of all pairs {', '.join(spans(d['all']['band'], 0.15)) or 'not 15'}; difference of the pairs with the same share "
        + (", ".join(spans(d["same"]["band"], -0.05, 0, 0.05, 0.15)) or "none of -5, 0, 5 and 15") + ".\n")
    add("## The large games one by one\n")
    add("| Large game | Counting pairs | Many | Few | Many, early | With the same share | Many | Few | Many, early |\n|---|---|---|---|---|---|---|---|---|")
    for i, g in enumerate(big.game):
        add(f"| `{g}` | {v['large']['counting'][i]} | " + " | ".join(pct(m[k]["games"][i]) for k in ("many", "few", "early")) + f" | {v['large']['counting_same'][i]} | " + " | ".join(pct(m[k]["same_share_games"][i]) for k in ("many", "few", "early")) + " |")
    add("\n## Beside the deciding numbers\n")
    add("| Small against large | Many | Few | Same share: many | Same share: few | Few less many, same share | First line | Second line |\n|---|---|---|---|---|---|---|---|")
    for k, name in (("decides", "**Last network, round 800 (decides)**"), ("early", "Round 200 against round 200"), ("averaged", "Averaged weights, round 800")):
        x = v[k]
        b = x["difference"]["same"]
        add(f"| {name} | {pct(x['many']['share'])} ({of(x['many']['band'])}) | {pct(x['few']['share'])} ({of(x['few']['band'])}) | {pct(x['many']['same_share'])} | {pct(x['few']['same_share'])} | {points(b['value'])} ({points(b['band'][0])} to {points(b['band'][1])}) | {x['first']} | {x['second']} |")
    add("\n| Small games | From the same family's four | From the other family's four | Same share, all pairs in one pot | Small games predict each other (seven others) |\n|---|---|---|---|---|")
    for k, name in (("many", "Many"), ("few", "Few"), ("early", "Many, read early")):
        x = m[k]
        add(f"| {name} | {pct(x['own_family'])} | {pct(x['other_family'])} | {pct(x['same_share_pooled'])} | {pct(x['among_themselves'])} |")
    add("\n### How far a win carries over, counted forward (no line)\n")
    add("Sorted by the size of the win in the small games, the mean over all eight. *Fits:* pairs of the large games in which the same recipe is better, out of ALL pairs, not only counting ones. One pair of recipes gives eight pairs, one in each large game, "
        "so these aren't independent.\n")
    add("| Better in the small games | Many | Few | Many, read early | Same share: many | Same share: few | Same share: many, read early |\n|---|---|---|---|---|---|---|")
    cells = [(k, s) for s in ("all", "same") for k in ("many", "few", "early")]
    for i, (a, b) in enumerate(zip(WINS, WINS[1:])):
        row = [m[k]["forward"][s]["classes"][i] for k, s in cells]
        add(f"| {f'{a:g} times or more' if b == math.inf else f'{a:g} to {b:g} times'} | " + " | ".join(f"{pct(c['fit'] / c['pairs'])} ({c['fit']:g} of {c['pairs']})" if c["pairs"] else "no pair" for c in row) + " |")
    add("| *Less than 1.25 times, not counted: pairs of recipes* | " + " | ".join(f"{m[k]['forward'][s]['below_all']} of {28 if s == 'all' else int(SAME.sum())}" for k, s in cells) + " |")
    add("\n### How near the lines\n")
    for r, x in v["ratios"].items():
        add(f"- Pairs that count from {r} times on: many {pct(x['many'][0])}, few {pct(x['few'][0])}; with the same share {pct(x['many'][1])} and {pct(x['few'][1])}.")
    for what, key, who in (("small", "without_small", names), ("large", "without_large", big.game)):
        add(f"- Without one {what} game (few less many with the same share, points; few; many): " + "; ".join(f"`{g}` {points(a)}, {pct(b)}, {pct(c)}" for g, (a, b, c) in zip(who, v[key])) + ".")
    add("\n## The switches, small against large\n")
    add("*Effect:* error with the higher value over error with the lower one, geometric mean. Above 1 the higher value is worse. *Fits:* large games that have the sign of the small games' mean.\n")
    word = dict(pull="Pull, 0.1 to 0.4", passes="Passes, 1 to 4", rate="Rate, 0.001 to 0.003", share="Uniform play in the copy, 0 to 5%")
    show = lambda x: f"{x['effect']:.2f} ({x['band'][0]:.2f} to {x['band'][1]:.2f})"      # noqa: E731
    add("| Switch | Large games | Many | Few | Many, early | Fits: many | Few | Many, early |\n|---|---|---|---|---|---|---|---|")
    for k, w in enumerate(T.SWITCHES):
        x = {n: m["switches"][n][k] for n in ("many", "few", "early")}
        add(f"| {word[w]} | {show(x['many']['large'])} | " + " | ".join(show(x[n]["small"]) for n in x) + " | " + " | ".join(f"{x[n]['right']:g} of 8" for n in x) + " |")
    for n, name in (("many", "Many"), ("few", "Few")):
        add(f"\n| {name}, game by game | " + " | ".join(f"`{g}`" for g in names) + " |\n|" + "---|" * 9)
        for k, w in enumerate(T.SWITCHES):
            add(f"| {word[w]} | " + " | ".join(f"{e:.2f}" for e in m["switches"][n][k]["small"]["games"]) + " |")
    add("\n## The games\n")
    add("| Small game | Nodes | Places | Nodes a game passes | Visits per node and round, many | Few: games a round | Its visits per node | Early round |\n|---|---|---|---|---|---|---|---|")
    for r in kinds[kinds["size"] == "small"].to_dict("records"):
        add(f"| `{r['game']}` | {r['nodes']} | {r['places']} | {r['passed']:.1f} | {r['visits_many']:.0f} | {r['few']:.0f} | {r['visits_few']:.2f} | {r['early']:.0f} |")
    big_ = kinds[kinds["size"] == "large"]
    add(f"\nThe large games have {big_.visits_many.min():.1f} to {big_.visits_many.max():.1f} visits per node and round, geometric mean {big_.goal.iloc[0]:.2f}, counted under uniform play.\n")
    add("## Errors at round 800, % of the payoff range, geometric mean of the two seeds\n")
    for n, name in (("many", "Many"), ("few", "Few")):
        add(f"| {name}: recipe | Pull | Passes | Rate | Uniform play | " + " | ".join(f"`{g}`" for g in names) + " |\n|" + "---|" * 13)
        for k, r in enumerate(T.RECIPES):
            add(f"| {k + 1} | {r[0]:g} | {r[1]} | {r[2]:g} | {r[3]:.0%} | " + " | ".join(f"{100 * x:.2f}" for x in np.exp(np.log(small["decides"][n][:, k]).mean(1))) + " |")
        add("| Uniform play in the whole game | | | | | " + " | ".join(f"{100 * x:.1f}" for x in uniform) + " |\n")
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] != ["tables"]:
        sys.exit(__doc__)
    import t56_small_runs as R
    if rest := R.R.quiet(60):
        sys.exit(f"nothing is started: {rest}")
    R.S.G.idle()
    R.S.pin(R.R.CORES[0])
    meter = R.S.Meter("small tables")
    tables()
    meter.write()
