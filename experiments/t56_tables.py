"""Topic 56: if one training recipe beats another on some games, how often does it do so on the next game? Verdict and tables of step 1

    python experiments/t56_tables.py tables     results/t56-readings.csv.gz, t56-errors.csv, t56-pairs.csv, t56-verdicts.json, t56-tables.md, t56-curve.png; refuses unless every run is there
The analysis on made-up numbers: t56_tables_tests.py. `tables` refuses if that hasn't passed with this very file.

Everything rests on E[game, recipe, seed], an error: NashConv over the payoff range. DECIDES: the last network after round 800.

PAIRS. 28 of the eight recipes. A pair's log ratio in a game is ln E(first) - ln E(second); its value in the game is the mean over both seeds. It COUNTS in a game if that mean is at least ln 1.25
from 0 and both seeds have the same sign.
RIGHT. The pair is predicted from other games: the sign of the plain mean of its values there, whether it counts there or not. It is right in a game if that is its sign in the game (a mean of exactly 0
is half right). A game's share: right pairs over counting pairs. SHARE: the mean of the games' shares, predicted from the other seven. A game without a counting pair drops out, and is named.
LINE. At least 0.75: step 2. Under it: stop.
BAND. 5% to 95% of 10,000 redrawings of the games, four and four within the families, numpy's default_rng(56). A game drawn twice counts twice, both as the predicted one and among the predicting ones,
but it is only predicted from different games.
CURVE. The same from one, two and four other games: for every counting pair the mean over all subsets of the other seven.
CEILING. Pairs whose ratio is at least 1.25 in one seed: how often has the other seed of the same game the same sign? Both directions in one share a game, then the mean over the games. These aren't the
pairs of the share: there both seeds have to agree already, which leaves the clearer ones. So SAME PAIRS stands beside it: the ceiling's pairs, the one seed's sign predicted from the other seven games.
SWITCHES. Pull, passes, rate, share of uniform play. A switch's effect in a game: mean ln E over the four recipes with the higher value less that over the other four. Its share: in how many of the eight
games does it have the sign of its mean over the other seven? In this half fraction a switch's effect can't be told from that of the other three together.
OTHER SHAPES (amendment 16). The eight games have only about five shapes: TWINS are built alike and differ in payoffs. The same share, band and chance level with each game predicted only from games of
other shapes. If it falls on the other side of the line than the share, the verdict says so.
CHANCE. The same share after the eight recipes are shuffled within each game (both seeds alike), 1,000 times.
"""

import hashlib
import itertools
import json
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

LINE, RATIO, DRAWN, SHUFFLED, SEED = 0.75, 1.25, 10_000, 1000, 56
SWITCHES = ("pull", "passes", "rate", "share")
RECIPES = [(0.1, 1, 0.001, 0.0), (0.4, 1, 0.001, 0.05), (0.1, 4, 0.001, 0.05), (0.4, 4, 0.001, 0.0), (0.1, 1, 0.003, 0.05), (0.4, 1, 0.003, 0.0), (0.1, 4, 0.003, 0.0), (0.4, 4, 0.003, 0.05)]
PAIRS = list(itertools.combinations(range(8), 2))
A, B = (np.array(x) for x in zip(*PAIRS))
HIGH = np.array([[r[k] == max(x[k] for x in RECIPES) for k in range(4)] for r in RECIPES])      # recipe x switch
LATE = (760, 770, 780, 790, 800)
TWINS = [("duel:seed=3035", "duel:seed=8941"), ("duel:seed=7036", "duel:seed=1938"), ("signal:seed=9566", "signal:seed=1934")]


# ---------------------------------------------------------------- the analysis, from arrays alone


def ratios(E):
    """Games x pairs x seeds: ln E(first) - ln E(second)"""
    x = np.log(E)
    return x[:, A] - x[:, B]


def counting(d, ratio=RATIO):
    return (np.abs(d.mean(2)) >= math.log(ratio)) & (np.sign(d[..., 0]) == np.sign(d[..., 1])) & (d[..., 0] != 0)


def hits(guess, truth):
    """1 right, 0 wrong, a half if there is no guess"""
    return (np.sign(guess) * np.sign(truth) + 1) / 2


def by_game(h, use):
    """Mean of h over the pairs in use, for every game (the last axis but one); nan without any"""
    n = use.sum(-1)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, (h * use).sum(-1) / np.maximum(n, 1), np.nan)


def others(x):
    """Sum over the other games, for every game"""
    return x.sum(0, keepdims=True) - x


def apart(shapes):
    """Game x game: 1 where the two have different shapes, so also 0 for a game and itself"""
    s = np.asarray(shapes)
    return (s[:, None] != s[None]).astype(float)


def shares(E, ratio=RATIO, may=None):
    """Each game's share of right pairs, predicted from all other games, or from those that MAY (game x game) names; nan without a counting pair"""
    d = ratios(E)
    v = d.mean(2)
    return by_game(hits(others(v) if may is None else may @ v, v), counting(d, ratio))


def share(E, ratio=RATIO, may=None):
    return float(np.nanmean(shares(E, ratio, may)))


def redrawn(families, n=DRAWN, seed=SEED):
    """How often each game is drawn, n x games; each family from itself"""
    rng, families, out = np.random.default_rng(seed), np.asarray(families), np.zeros((n, len(families)), int)
    for f in dict.fromkeys(families.tolist()):
        i = np.nonzero(families == f)[0]
        k = i[rng.integers(len(i), size=(n, len(i)))]
        np.add.at(out, (np.arange(n)[:, None], k), 1)
    return out


def weighted(x, times):
    """Mean over the drawn games, x: redrawings x games or games, nan left out"""
    x = np.broadcast_to(x, times.shape)
    ok = np.isfinite(x)
    with np.errstate(invalid="ignore"):
        return (np.where(ok, x, 0) * times).sum(1) / (ok * times).sum(1)


def shares_redrawn(E, times, may=None):
    """The share in every redrawing; a game is only predicted from different games, or from those that MAY names"""
    d = ratios(E)
    v, use = d.mean(2), counting(d)
    if may is None:
        guess = (times @ v)[:, None] - times[:, :, None] * v[None]         # redrawing x game x pair: all drawn games less the game itself, as often as it was drawn
    else:
        guess = np.einsum("gh,bh,hp->bgp", may, times.astype(float), v, optimize=True)
    return weighted(by_game(hits(guess, v[None]), use[None]), times)


def band(x):
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))]


def curve(E, sizes=(1, 2, 4, 7)):
    d = ratios(E)
    v, use, G, out = d.mean(2), counting(d), len(E), {}
    for k in sizes:
        x = np.full(G, np.nan)
        for g in range(G):
            if use[g].any():
                x[g] = np.mean([hits(v[list(s)].sum(0), v[g])[use[g]].mean() for s in itertools.combinations([i for i in range(G) if i != g], k)])
        out[k] = float(np.nanmean(x))
    return out


def ceiling(E):
    """Each game's share for the other seed, and for the other games on the same pairs"""
    d = ratios(E)
    big = np.abs(d) >= math.log(RATIO)
    use = np.concatenate([big[..., 0], big[..., 1]], 1)
    seed = np.concatenate([hits(d[..., 1], d[..., 0]), hits(d[..., 0], d[..., 1])], 1)
    rest = np.concatenate([hits(others(d.mean(2)), d[..., s]) for s in (0, 1)], 1)
    return by_game(seed, use), by_game(rest, use), use.sum(1)


def effects(E):
    """Games x switches: mean ln E with the higher value less that with the lower one"""
    x = np.log(E).mean(2)
    return (x @ HIGH - x @ ~HIGH) / 4


def switches(E, times):
    e = effects(E)
    right = hits(others(e), e)
    return [dict(switch=s, right=float(right[:, k].sum()), games=len(E), effect=float(np.exp(e[:, k].mean())), band=band(np.exp(times @ e[:, k] / times.sum(1))), each=np.exp(e[:, k]).tolist()) for k, s in enumerate(SWITCHES)]


def shuffled(E, n=SHUFFLED, seed=SEED, may=None):
    rng, out = np.random.default_rng(seed + 1), []
    for _ in range(n):
        out.append(share(np.stack([x[rng.permutation(8)] for x in E]), may=may))
    return np.array(out)


def verdict(x):
    return "step 2" if x >= LINE - 1e-12 else "stop"


def from_other_shapes(E, times, shapes):
    may = apart(shapes)
    x, many, chance = share(E, may=may), shares_redrawn(E, times, may), shuffled(E, may=may)
    b = band(many)
    return dict(share=x, band=b, verdict=verdict(x), band_spans_line=bool(b[0] < LINE <= b[1]), chance=float(np.nanmean(chance)), chance_band=band(chance), chance_as_high=float(np.mean(chance >= x - 1e-12)),
                games=[float(y) for y in shares(E, may=may)])


def everything(E, families, names, shapes):
    """All numbers of one reading of the errors"""
    E, families = np.asarray(E, float), list(families)
    assert E.shape == (len(names), 8, 2) and (E > 0).all() and len(families) == len(names)
    times, d, s = redrawn(families), ratios(E), shares(E)
    use, x, many, chance = counting(d), float(np.nanmean(s)), shares_redrawn(E, times), shuffled(E)
    other, same, pairs = ceiling(E)
    b, fam = band(many), {}
    for f in dict.fromkeys(families):
        i = np.array([k for k, g in enumerate(families) if g == f])
        rest = np.array([k for k, g in enumerate(families) if g != f])
        v = d.mean(2)
        fam[f] = dict(own=share(E[i]), all_others=float(np.nanmean(s[i])), other_family=float(np.nanmean(by_game(hits(np.repeat(v[rest].sum(0)[None], len(i), 0), v[i]), use[i]))) if len(rest) else math.nan)
    far = from_other_shapes(E, times, shapes)
    return dict(share=x, band=b, verdict=verdict(x), band_spans_line=bool(b[0] < LINE <= b[1]), other_shapes=far, other_side=far["verdict"] != verdict(x), games=[dict(game=n, counting=int(u.sum()), share=float(y)) for n, u, y in zip(names, use, s)],
                dropped=[n for n, u in zip(names, use) if not u.any()], curve={str(k): y for k, y in curve(E).items()}, ceiling=float(np.nanmean(other)), ceiling_band=band(weighted(other, times)),
                ceiling_games=[dict(pairs=int(p), other_seed=float(a), other_games=float(c)) for p, a, c in zip(pairs, other, same)], same_pairs=float(np.nanmean(same)), families=fam,
                switches=switches(E, times), chance=float(np.nanmean(chance)), chance_band=band(chance), chance_as_high=float(np.mean(chance >= x - 1e-12)),
                ratio_120=share(E, 1.2), ratio_130=share(E, 1.3), without_a_game=[share(np.delete(E, g, 0)) for g in range(len(E))], disagree=int(((np.abs(d.mean(2)) >= math.log(RATIO)) & ~use).sum()))


# ---------------------------------------------------------------- the runs


def load():
    """Every reading: game, recipe, seed, t, what, value"""
    import t56_runs as R
    out = []
    for g in R.S.games():
        for k in range(1, 9):
            f = R.part(g, k).with_suffix(".csv")
            if not f.exists():
                raise SystemExit(f"{f.name} isn't there yet")
            out.append(pd.read_csv(f).assign(game=g, recipe=k))
    return pd.concat(out, ignore_index=True)


def errors(d, names, what="last", rounds=(800,)):
    """E[game, recipe, seed]: the plain mean of the readings after these rounds"""
    x = d[(d.what == what) & d.t.isin(rounds)].groupby(["game", "recipe", "seed"]).value
    assert (x.size() == len(rounds)).all() and len(x) == len(names) * 16
    return x.mean().unstack("seed").to_numpy().reshape(-1, 8, 2)[[sorted(names).index(n) for n in names]]


def fingerprint():
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.0f}%"


def of(b):
    return f"{pct(b[0])} to {pct(b[1])}"


def tables():
    import t56_games as S
    stamp = S.HOME / "analysis-tested.json"
    if not stamp.exists() or json.loads(stamp.read_text()) != fingerprint():
        raise SystemExit("run t56_tables_tests.py first: the analysis hasn't been tested as it is")
    t = pd.read_csv(S.TABLE)
    names, families, d = t.game.tolist(), t.family.tolist(), load()
    spread = d[(d.what == "spread") & (d.t > 700)].groupby(["game", "recipe", "seed"]).value.agg(["mean", "size"])
    assert (spread["size"] == 100).all()
    readings = {"decides": errors(d, names), "late": errors(d, names, rounds=LATE), "early": errors(d, names, rounds=(200,)), "averaged": errors(d, names, "avg")}
    shapes = [next((k for k, x in enumerate(TWINS) if g in x), g) for g in names]
    shapes = [names.index(TWINS[s][0]) if isinstance(s, int) else names.index(s) for s in shapes]
    assert len(set(shapes)) == 5 and all((shapes[a] == shapes[b]) == (t.infosets[a] == t.infosets[b]) for a in range(8) for b in range(8))
    v = {k: everything(E, families, names, shapes) for k, E in readings.items()}
    pull = np.array([[RECIPES[k - 1][0] * spread["mean"][g, k].mean() for k in range(1, 9)] for g in names])
    uniform = [float(d[(d.game == g) & (d.what == "uniform")].value.iloc[0]) for g in names]

    d[d.what != "spread"].to_csv(S.RESULTS / "t56-readings.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    pd.DataFrame([dict(game=g, family=f, recipe=k + 1, **dict(zip(SWITCHES, RECIPES[k])), seed=s + 1, error=readings["decides"][i, k, s], late=readings["late"][i, k, s], early=readings["early"][i, k, s],
                       averaged=readings["averaged"][i, k, s], pull_in_payoffs=RECIPES[k][0] * spread["mean"][g, k + 1, s + 1]) for i, (g, f) in enumerate(zip(names, families)) for k in range(8) for s in (0, 1)]).to_csv(S.RESULTS / "t56-errors.csv", index=False)
    x = ratios(readings["decides"])
    guess, use = others(x.mean(2)) / 7, counting(x)
    pairs = pd.DataFrame([dict(game=g, first=a + 1, second=b + 1, ratio=math.exp(x[i, p].mean()), seed_1=math.exp(x[i, p, 0]), seed_2=math.exp(x[i, p, 1]), counts=bool(use[i, p]), others=math.exp(guess[i, p]),
                               right=float(hits(guess[i, p], x[i, p].mean()))) for i, g in enumerate(names) for p, (a, b) in enumerate(PAIRS)])
    pairs.to_csv(S.RESULTS / "t56-pairs.csv", index=False)
    (S.RESULTS / "t56-verdicts.json").write_text(json.dumps(v, indent=1))
    picture(v["decides"], S.RESULTS / "t56-curve.png")
    text = page(t, v, readings, pull, uniform, pairs)
    (S.RESULTS / "t56-tables.md").write_text(text, encoding="utf-8")
    print(text)


def page(t, v, readings, pull, uniform, pairs):
    m, out, names = v["decides"], [], t.game.tolist()
    add = out.append
    spans = "**The band spans the line**, so the other verdict isn't ruled out." if m["band_spans_line"] else "The band doesn't span the line."
    add("# Topic 56, step 1: does a verdict on a training recipe hold for the next game?\n")
    add("Written by `experiments/t56_tables.py`. Plan: `research_topics_6/56-how-many-games-for-a-verdict.md` in claude-scratch. Eight recipes for a small network, eight large games, two seeds. "
        "An error is NashConv over the payoff range. *Right:* the recipe that is better on the mean of the other games is also better in this game. Only pairs count that differ by at least 1.25 times in the game, the same way in both seeds.\n")
    add("## Verdict\n")
    add(f"**{pct(m['share'])} right ({of(m['band'])}), predicted from seven other games. Line: 75%. So: {'step 2' if m['verdict'] == 'step 2' else 'stop'}.** {spans} In brackets the 90% band over the games.\n")
    f = m["other_shapes"]
    add(f"Predicted only from games of other shapes (amendment 16): **{pct(f['share'])}** ({of(f['band'])}), chance {pct(f['chance'])} ({of(f['chance_band'])}). "
        + ("**This falls on the other side of the line than the deciding share: the verdict rests on games that are built alike.**" if m["other_side"] else "This falls on the same side of the line.")
        + (" Its band spans the line." if f["band_spans_line"] else "") + "\n")
    if m["dropped"]:
        add(f"Without a counting pair, so left out: {', '.join(m['dropped'])}.\n")
    add("## Right pairs by the number of other games\n")
    add("| Other games | 1 | 2 | 4 | 7 |\n|---|---|---|---|---|")
    add("| Right pairs | " + " | ".join(pct(m["curve"][k]) for k in ("1", "2", "4", "7")) + " |\n")
    add(f"- **Ceiling:** the other seed of the same game has the same sign in {pct(m['ceiling'])} ({of(m['ceiling_band'])}) of the pairs that differ by 1.25 times in one seed.")
    add(f"- **The same pairs, predicted from the other seven games:** {pct(m['same_pairs'])}. This is the number to hold against the ceiling, because the share above leaves out pairs whose seeds disagree.")
    add(f"- **Chance:** {pct(m['chance'])} ({of(m['chance_band'])}) with the recipes shuffled within each game. {100 * m['chance_as_high']:.1f}% of the shufflings are as high as the share found.\n")
    add("![Share of right pairs by the number of other games](t56-curve.png)\n")
    add("## Game by game\n")
    add("| Game | Nodes | Places | Counting pairs of 28 | Right, from seven others | Right, from other shapes | Ceiling's pairs of 56 | Other seed | Other games |\n|---|---|---|---|---|---|---|---|---|")
    for g, n, i, a, c, e in zip(names, t.nodes, t.infosets, m["games"], m["ceiling_games"], f["games"]):
        add(f"| `{g}` | {n:,.0f} | {i:,.0f} | {a['counting']} | {pct(a['share'])} | {pct(e)} | {c['pairs']} | {pct(c['other_seed'])} | {pct(c['other_games'])} |")
    add("\nBuilt alike, with other payoffs: " + ", ".join(f"`{a}` and `{b}`" for a, b in TWINS) + ".")
    add(f"\nPairs that differ by 1.25 times but whose seeds disagree, in all games together: {m['disagree']}.\n")
    add("## Beside the deciding number\n")
    add("| Errors | Share | Band | By the same line | Only from other shapes | Ceiling | Same pairs, other games | Chance | From 1, 2, 4 games |\n|---|---|---|---|---|---|---|---|---|")
    for k, name in (("decides", "**Last network, round 800 (decides)**"), ("late", "Mean of the readings at rounds 760 to 800"), ("early", "Round 200"), ("averaged", "Averaged weights, round 800")):
        x = v[k]
        add(f"| {name} | {pct(x['share'])} | {of(x['band'])} | {x['verdict']}{', band spans the line' if x['band_spans_line'] else ''} | {pct(x['other_shapes']['share'])} ({of(x['other_shapes']['band'])}) | {pct(x['ceiling'])} | {pct(x['same_pairs'])} | {pct(x['chance'])} | {', '.join(pct(x['curve'][c]) for c in '124')} |")
    add("\n| Family | From its own three other games | From all seven others | From the other family's four |\n|---|---|---|---|")
    for f, x in m["families"].items():
        add(f"| `{f}` | {pct(x['own'])} | {pct(x['all_others'])} | {pct(x['other_family'])} |")
    add("\n### How near the line\n")
    add(f"- Pairs that count from 1.2 times on: {pct(m['ratio_120'])}. From 1.3 times on: {pct(m['ratio_130'])}.")
    add("- Without one game: " + ", ".join(f"{pct(x)} (`{n}`)" for n, x in zip(names, m["without_a_game"])) + ".\n")
    add("## Each switch alone\n")
    add("*Effect:* error with the higher value over error with the lower one, geometric mean over the recipes, seeds and games. Above 1 the higher value is worse. A switch can't be told here from the other three together.\n")
    add("| Switch | Low | High | Games whose sign the other seven give | Effect | Band | " + " | ".join(f"`{n}`" for n in names) + " |\n|" + "---|" * (6 + len(names)))
    for k, x in enumerate(m["switches"]):
        low, high = min(r[k] for r in RECIPES), max(r[k] for r in RECIPES)
        add(f"| {dict(pull='Pull', passes='Passes over a batch', rate='Rate', share='Uniform play in the copy')[x['switch']]} | {low:g} | {high:g} | {x['right']:g} of {x['games']} | {x['effect']:.2f} | {x['band'][0]:.2f} to {x['band'][1]:.2f} | " + " | ".join(f"{e:.2f}" for e in x["each"]) + " |")
    add("\n| Games whose sign the other seven give | " + " | ".join(("Pull", "Passes", "Rate", "Uniform play")) + " |\n|---|---|---|---|---|")
    for k, name in (("late", "Rounds 760 to 800"), ("early", "Round 200"), ("averaged", "Averaged weights")):
        add(f"| {name} | " + " | ".join(f"{x['right']:g} of 8, effect {x['effect']:.2f}" for x in v[k]["switches"]) + " |")
    add("\n## Errors at round 800, % of the payoff range, geometric mean of the two seeds\n")
    head = " | ".join(f"`{n}`" for n in names)
    add(f"| Recipe | Pull | Passes | Rate | Uniform play | {head} |\n|" + "---|" * (5 + len(names)))
    for k, r in enumerate(RECIPES):
        add(f"| {k + 1} | {r[0]:g} | {r[1]} | {r[2]:g} | {r[3]:.0%} | " + " | ".join(f"{100 * x:.2f}" for x in np.exp(np.log(readings["decides"][:, k]).mean(1))) + " |")
    add("| Uniform play in the whole game | | | | | " + " | ".join(f"{100 * x:.1f}" for x in uniform) + " |\n")
    add("## The pull in payoffs\n")
    add("The setting times the spread of the advantages, mean over rounds 701 to 800 and both seeds. The payoffs' range is 2.\n")
    add(f"| Recipe | Setting | {head} |\n|" + "---|" * (2 + len(names)))
    for k, r in enumerate(RECIPES):
        add(f"| {k + 1} | {r[0]:g} | " + " | ".join(f"{x:.3f}" for x in pull[:, k]) + " |")
    add("")
    return "\n".join(out)


def picture(m, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    k, y = [1, 2, 4, 7], [100 * m["curve"][str(k)] for k in (1, 2, 4, 7)]
    b = [100 * x for x in m["band"]]
    top, bottom = max(100 * m["ceiling"], b[1], *y), min(100 * m["chance"], b[0], *y)
    ax.axhline(100 * m["ceiling"], color=soft, lw=1.4, ls=(0, (6, 3)), zorder=2)
    ax.axhline(100 * m["chance"], color=soft, lw=1.4, ls=(0, (1.5, 2.5)), zorder=2)
    ax.plot([7, 7], b, color=blue, lw=2, alpha=0.45, solid_capstyle="round", zorder=3)
    ax.plot(k, y, color=blue, lw=2, marker="o", ms=8, mec="#ffffff", mew=2, zorder=4)
    for a, c in zip(k, y):
        ax.annotate(f"{c:.0f}%", (a, c), (9, -4) if a == 7 else (0, 9), textcoords="offset points", ha="left" if a == 7 else "center", color=ink, fontweight="bold")
    ax.annotate(f"Ceiling: the other seed of the same game, {100 * m['ceiling']:.0f}%", (0.55, 100 * m["ceiling"]), (0, 5), textcoords="offset points", color=soft)
    ax.annotate(f"Chance: recipes shuffled, {100 * m['chance']:.0f}%", (0.55, 100 * m["chance"]), (0, 5 if m["chance"] < min(m["curve"].values()) - 0.1 else -14), textcoords="offset points", color=soft)
    ax.annotate(f"90% band\n{b[0]:.0f}% to {b[1]:.0f}%", (7, b[0]), (7, 2), textcoords="offset points", color=soft, fontsize=9, va="bottom")
    ax.set_xlim(0.5, 7.95), ax.set_ylim(min(40, bottom - 6), max(100, top + 3))
    ax.set_xticks(k), ax.set_yticks(range(int(math.ceil(ax.get_ylim()[0] / 10) * 10), 101, 10))
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.set_xlabel("Number of other games the prediction rests on", color=soft), ax.set_ylabel("Pairs of recipes predicted right", color=soft)
    ax.set_title("How often the better of two recipes is also better in the next game", loc="left", color=ink, fontsize=12, pad=12)
    ax.grid(axis="y", color=grid, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0, colors=soft)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(file, dpi=170, facecolor=fig.get_facecolor(), metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] != ["tables"]:
        sys.exit(__doc__)
    import t56_games
    t56_games.G.idle()
    t56_games.pin(int(__import__("os").environ.get("T56_CORES", "22").split(",")[0]))
    meter = t56_games.Meter("tables")
    tables()
    meter.write()
