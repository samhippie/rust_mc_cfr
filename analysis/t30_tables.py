"""Topic 30's tables, from the committed .csv.gz files alone -> results/t30-tables.md

    python analysis/t30_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
PILOT = ["duel:seed=9", "duel:seed=64", "duel:seed=10", "duel:seed=55"]
UNSETTLED = ["goofspiel:4:info=winners+drop:0.25:997", "signal:seed=280+mistake:30:0.5:335+noise:0.03:555"]
COPIES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
MOST = 50_000
ARMS = ["off", "pace", "own", "best", "random", "best_ucf", "own_low", "best_low"]
OUT = []


def get(name):
    return pd.read_csv(RESULTS / f"{name}.csv.gz", dtype={"copy": str, "growth": str})


def say(s=""):
    OUT.append(s)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def f(x, k=2):
    return "–" if x is None or not np.isfinite(x) else f"{x:,.{k}f}"


def g3(x):
    return "–" if not np.isfinite(x) else f"{x:.0e}" if x >= 1e7 else f"{x:,.0f}" if x >= 1000 else f"{x:.3g}"


def pc(a, n):
    return f"{a} of {n} ({100 * a / n:.0f}%)" if n else "–"


def star(g):
    return f"`{g}`" + (" (pilot)" if g in PILOT else " (left out)" if g in UNSETTLED else "")


def family(g):
    return g.split(":")[0].split("+")[0]


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def loglog(x, y):
    """(slope, r2, n)"""
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(x) < 3:
        return np.nan, np.nan, len(x)
    p = np.polyfit(x, y, 1)
    return p[0], np.corrcoef(x, y)[0, 1] ** 2, len(x)


# ---- step 1 -------------------------------------------------------------------------------------------------------------

def bound():
    d = get("t30-kappa")
    d["c"] = d.kappa_own / d.kappa_best
    a, b = (d[d["copy"] == k].set_index("game") for k in COPIES[:2])
    a["mix"] = a.mixing_p1 + a.mixing_p2
    say("## Step 1: how far κ can fall\n")
    say("κ = h_max / h_min of plain `pdcfr+` at the end of topic 18's settled runs, copy 1. Infosets: those that mix and are reached by the opponent, P1 + P2. Certified: the reduced K is square and "
        "invertible, and the column gives the proven lower bound; otherwise the number of starts that end within 1% of the best. c = own / best. Equal norms: the pilot's 300 half steps, then 10 half steps. "
        "Core: c without actions the player's own play gives less than 0.001. In the summaries the four pilot games and the two games that are not settled are left out.\n")
    rows = []
    for g in a.sort_values("c").index:
        r = a.loc[g]
        core = r.core_kappa_own / r.core_kappa_best if r.rare_dropped > 0 else np.nan
        rows.append([star(g), f"{r.mixing_p1:.0f} + {r.mixing_p2:.0f}", f"{r.rank_numerical:.0f}", f"bound {g3(r.bound)}" if r.square else f"{r.starts_within_1pct:.0f} of {r.starts:.0f} starts",
                     g3(r.kappa_own), g3(r.kappa_best), f(r.c), f(b.c[g]), g3(r.kappa_norm), g3(r.kappa_norm10), g3(r.kappa_equal), g3(r.kappa_reach), f(core)])
    table(["Game", "Infosets", "Rank", "Certificate", "κ own", "κ best", "c", "c, copy 2", "Equal norms, 300", "10", "Equal sums", "∝ reach", "c, core"], rows)

    say("### P1 and P2, counted\n")
    rows, rows2, rows3 = [], [], []
    for n, x in enumerate((a, b)):
        x = x.drop(PILOT + UNSETTLED)
        free, small = x.mixing_p1 + x.mixing_p2 > 2, x.kappa_own < 3
        core = (x.core_kappa_own / x.core_kappa_best).fillna(x.c)
        for name, c in (("all test games", x.c), ("with freedom and κ own of 3 or more", x.c[free & ~small]), ("certified games", x.c[x.square]), ("core κ", core)):
            rows.append([n + 1, name, pc((c <= 3).sum(), len(c)), pc((c > 3).sum(), len(c)), f(c.median()), f(c.max())])
        y = x[x.c >= 1.3]
        for name, col in (("equal norms, 300 half steps (the pilot's)", "norm"), ("equal norms, 10 half steps", "norm10"), ("equal norms, converged", "norm_limit"), ("equal sums (null)", "equal"), ("sums ∝ reach (null)", "reach")):
            s = np.log(y.kappa_own / y[f"kappa_{col}"]).fillna(-np.inf) / np.log(y.c)
            rows2.append([n + 1, name, pc((s >= 0.75).sum(), len(y)), f(s.median()), pc((s > 0).sum(), len(y))])
        rows3 += [[n + 1, fam, len(v), f(v.median()), f(v.min()), f(v.max())] for fam, v in x.c.groupby([family(g) for g in x.index])]
    table(["Copy", "Games", "c at most 3 (P1: 80%)", "c above 3 (against: over 40%)", "Median c", "Largest c"], rows)
    table(["Copy", "Recipe, games with c of 1.3 or more", "Gets ¾ of the log gain (P2: 80%, against: under half)", "Median share", "Better than own"], rows2)
    say("By family, test games:\n")
    table(["Copy", "Family", "Games", "Median c", "Least", "Most"], rows3)
    x = d[~d.game.isin(UNSETTLED)]
    say(f"Gate: c is 1.3 or more on {(a.drop(UNSETTLED).c >= 1.3).sum()} of {len(a) - 2} games (copy 1) and {(b.drop(UNSETTLED).c >= 1.3).sum()} (copy 2).\n")
    say(f"P6 (a check): the rank from the game (played actions less played infosets less the moves inside the equilibrium set, for either player) equals the numerical rank on "
        f"{((d.rank_game_p1 == d.rank_numerical) & (d.rank_game_p2 == d.rank_numerical)).sum()} of {len(d)} runs. Largest singular value dropped: {d.sv_first_dropped.max():.1e}, least kept: {d.sv_last_kept.min():.1e}.\n")
    sq = x[x.square]
    say(f"Certified on {sq.game.nunique()} of {x.game.nunique()} settled games; best κ over its proven lower bound at most {(sq.kappa_best / sq.bound).max():.4f}. On the others all starts end within "
        f"{100 * ((x[~x.square].starts_worst / x[~x.square].kappa_best).max() - 1):.2f}% of the best. Flickering actions in the last passes: {int((d.flickering > 0).sum())} of {len(d)} runs.\n")
    say("### How far the best sums are from the run's own\n")
    say("Root mean square change of log(sum), and the largest factor, a common factor per player left out. Best: the optimiser's end. Near: the nearest sums with κ within 5% of the best. Test games, copy 1.\n")
    y = a.drop(PILOT + UNSETTLED)
    y = y[y.c >= 1.3]
    table(["", "Median rms", "Largest rms", "Median largest factor", "Largest factor"],
          [[n, f(y[f"{k}_distance"].median()), f(y[f"{k}_distance"].max()), g3(y[f"{k}_largest_change"].median()), g3(y[f"{k}_largest_change"].max())] for n, k in (("Best", "best"), ("Near", "near"))])
    say("### The infoset that carries h_min\n")
    say("The infoset with the largest weight in the slowest mode at the run's own sums, its weight there (both players' weights add up to 1), its least played share, the opponent's and chance's reach of it, and the "
        "weight at the best sums. Copy 1.\n")
    table(["Game", "Own sums", "Weight", "Least share", "Reach", "Best sums", "Weight"],
          [[star(g), r.own_min_infoset, f(r.own_min_weight), f"{r.own_min_least_share:.3g}", f"{r.own_min_reach:.3g}", r.best_min_infoset, f(r.best_min_weight)] for g, r in a.sort_values("c").iterrows() if g not in UNSETTLED])


# ---- step 2 -------------------------------------------------------------------------------------------------------------

def plain():
    d = get("t30-set")
    say("## Step 2: the sums set once in plain `pdcfr+`\n")
    say("Twelve test games, two copies, copy 1 shown. Every arm but the first has h_max 0.60. Slope: decades of NashConv per 100,000 passes over the last 60% of the passes above 1e-14. Map: the linear map's own curve "
        "over the same passes, from the state at their start. Passes: to 1e-14, cap 300,000.\n")
    a = d[d["copy"] == "1"].set_index(["game", "arm"])
    b = d[d["copy"] == COPIES[1]].set_index(["game", "arm"])
    order = list(dict.fromkeys(d.game))
    rows = []
    for g in order:
        for arm in ("untouched", "uniform", "best", "norm10", "norm300", "random"):
            if (g, arm) in a.index:
                r = a.loc[(g, arm)]
                rows.append([star(g), arm, g3(r.kappa_set), f(r.h_max_set, 3), g3(r.rate_set), g3(r.map_slope), g3(r.slope), f(r.r2), f(r.slowest_share), f(r.h_max_end, 3), f"{r.passes:,.0f}" + (" (cap)" if r.nc_end > 1e-14 else "")])
    table(["Game", "Sums", "κ set", "h_max set", "Slowest mode's rate", "Map", "Slope", "R²", "Slowest mode's share", "h_max at the end", "Passes"], rows)
    rows = []
    for g in order:
        u, v = a.loc[(g, "uniform")], a.loc[(g, "best")]
        u2, v2 = b.loc[(g, "uniform")], b.loc[(g, "best")]
        m, o, o2 = v.map_slope / u.map_slope, v.slope / u.slope, v2.slope / u2.slope
        rows.append([star(g), f(u.kappa_set / v.kappa_set), g3((u.kappa_set / v.kappa_set) ** 2), g3(m), g3(o), g3(o2), f(o / m, 3), f(o2 / (v2.map_slope / u2.map_slope), 3), min(v.r2, u.r2, v2.r2, u2.r2)])
    say("P3: the best sums against the run's own relative sums, both at h_max 0.60.\n")
    within = sum(1 / 1.3 <= float(r[6]) <= 1.3 and 1 / 1.3 <= float(r[7]) <= 1.3 for r in rows)
    table(["Game", "c", "c²", "Map's factor", "Measured", "Measured, copy 2", "Measured / map", "Copy 2", "Lowest R²"], [[*r[:-1], f(r[-1])] for r in rows])
    say(f"Measured within 30% of the map's factor in both copies: {pc(within, len(rows))}.\n")
    x = d.assign(q=d.slope / d.map_slope).groupby("arm").q.agg(["min", "median", "max"])
    table(["Sums", "Slope / map, least", "Median", "Most"], [[k, f(r["min"], 3), f(r["median"], 3), f(r["max"], 3)] for k, r in x.iterrows()])
    say(f"Support unchanged at the fit's start in {int(d.support_same.sum())} of {len(d)} runs; alternation at the end in {int(d.alternates.sum())}; largest change of h_max from the moment the sums were set to the end "
        f"{(d.h_max_end / d.h_max_set - 1).abs().max():.1e}.\n")


# ---- step 3 -------------------------------------------------------------------------------------------------------------

def paced():
    r, m = get("t30-ucf"), get("t30-ucf-marks")
    s = r.assign(s=r.solved.fillna(MOST)).pivot(index=["game", "copy"], columns="rule", values="s")
    first, gain = s.min(axis=1), s.off / s.pace
    m["turn"], m["kappa"] = 2 * np.pi / m.h_min, m.h_max / m.h_min
    m["turn_u"], m["kappa_u"] = 2 * np.pi / m.h_min_ucf, m.h_max_ucf / m.h_min_ucf
    rows = []
    for (g, k), a in m.groupby(["game", "copy"]):
        a = a[(a["mark"] <= first[(g, k)]) & (a["mark"] > first[(g, k)] / 3)]
        x, y = (a[a.rule == n].set_index("mark") for n in ("off", "pace"))
        rows.append({"game": g, "copy": k, "gain": gain[(g, k)], **{q: (x[q] / y[q]).median() for q in ("turn", "kappa", "h_max", "turn_u", "kappa_u")}, **{f"{q}_{n}": z[q].median() for q in ("turn", "kappa", "h_max") for n, z in (("off", x), ("pace", y))}})
    x = pd.DataFrame(rows)
    d = x.groupby("game").median(numeric_only=True)
    q = x.groupby("game").gain
    d["least"], d["most"] = q.min(), q.max()
    for n in ("off", "pace"):
        d[f"solved_{n}"] = s[n].groupby("game").median()
        d[f"never_{n}"] = r[r.rule == n].assign(z=lambda v: v.solved.isna()).groupby("game").z.sum()
    k = get("t30-kappa")
    d["best"] = k[k["copy"] == "1"].set_index("game").kappa_best
    d["got"] = np.log(d.kappa) / np.log(d.kappa_off / d.best)
    return d


def ucf():
    d = paced()
    say("## Step 3: UCF with and without its pace\n")
    say("Five copies, medians. Iterations to 1e-12 of the range (a run that never arrives counts at 50,000; how many copies did not). Gain: pace off over pace on, per copy, then the median, with the least and the most. "
        "Turn = 2π/h_min in passes, κ and h_max at the same iterations, in the last factor of 3 before the first of the two runs is solved, on the support and equilibrium of each run's own end. κ best: step 1.\n")

    def n(r, a):
        return f"{r['solved_' + a]:,.0f}" + (f" ({r['never_' + a]:.0f} never)" if r["never_" + a] else "")
    table(["Game", "Pace off", "Pace on", "Gain", "Least to most", "Turn off", "on", "Ratio", "κ off", "on", "Ratio", "h_max off", "on", "κ best"],
          [[star(g), n(r, "off"), n(r, "pace"), f(r.gain), f"{f(r.least)} to {f(r.most)}", g3(r.turn_off), g3(r.turn_pace), f(r.turn), g3(r.kappa_off), g3(r.kappa_pace), f(r.kappa), f(r.h_max_off), f(r.h_max_pace), g3(r.best)]
           for g, r in d.sort_values("gain", ascending=False).iterrows()])
    t = d.drop(PILOT + UNSETTLED)
    rows = []
    for name, x in (("test games, pace helps by 1.5 or more", t[t.gain >= 1.5]), ("the same with the pilot games", d.drop(UNSETTLED).query("gain >= 1.5")), ("test games, gain 1.5 or more in every copy", t[t.least >= 1.5]), ("all test games", t)):
        rows.append([name, len(x), f(x.gain.median()), f(x.turn.median()), f(x.kappa.median()), f(1 / x.h_max.median()), f(x.turn_u.median()), f(spearman(x.turn, x.gain), 3), f(spearman(x.kappa, x.gain), 3)])
    say("P5, P5a and P8. Ratios are off over on for the turn and κ, on over off for h_max. The turn on UCF's support reads both runs at UCF's end.\n")
    table(["Games", "Count", "Median gain", "Turn ratio (P5a: 1.5)", "κ ratio (P5: at most 1.2, against 1.5)", "h_max ratio", "Turn ratio, UCF's support", "Spearman turn, gain (P8: 0.6, against 0.3)", "Spearman κ, gain"], rows)
    x = t[t.kappa_off / t.best >= 1.3]
    y = x[x.gain >= 1.5]
    k = get("t30-kappa")
    own = k[k["copy"] == "1"].set_index("game").kappa_own
    say(f"Post hoc. κ of UCF with the pace off is {f((x.kappa_off / x.best).median())} times the best at the median of {len(x)} test games where it is 1.3 or more; plain `pdcfr+`'s own κ on the same games "
        f"{f((own.reindex(x.index) / x.best).median())} times. The pace gets a median of {100 * x.got.median():.0f}% of that gain on a log scale, and {100 * y.got.median():.0f}% on the {len(y)} it helps.\n")


# ---- step 4 -------------------------------------------------------------------------------------------------------------

def held(start, growth):
    """Per game: medians over copies of the passes per arm (cap where not solved), ranges, and what the sums were"""
    d = get("t30-hold")
    d = d[(d.start == start) & (d.growth == growth)]
    if d.empty:
        return None
    d["n"] = d.passes.fillna(d.cap)
    out = {}
    for g, a in d.groupby("game"):
        p = a.pivot(index="copy", columns="arm", values="n")
        x = a.pivot(index="copy", columns="arm", values="passes")
        h = a[a.arm == "own"]
        b = a[a.arm == "best"]
        c = (h.h_max_set / h.h_min_set).median() / (b.h_max_set / b.h_min_set).median() if len(b) else np.nan
        out[g] = {"copies": len(p), "passes": p, "solved": x.notna().sum(), "c": c, "h_max": h.h_max_set.median(), "h_max_ucf": a.h_max_ucf.median(), "nc": a.nc_start.median(), "kappa_own": (h.h_max_set / h.h_min_set).median(),
                  "kappa_lowest": a.kappa_lowest.median() if "kappa_lowest" in a else np.nan, "source": "/".join(sorted(set(a.source)))}
    return out


def decided(a, b):
    """Whether two arms' ranges over the copies do not overlap"""
    return a.max() < b.min() or b.max() < a.min()


def hold():
    say("## Step 4: regret sums held inside UCF\n")
    for start, growth in ((5000, "1.5"), (2000, "1.5"), (5000, "1.1")):
        x = held(start, growth)
        if x is None:
            continue
        say(f"### Start {start:,}, restart checks a factor {growth} apart\n")
        say("Passes from the start to 1e-12 of the range, medians over the copies with room. In brackets: copies solved, where not all were; the others count at their cap.\n")

        def cell(v, arm):
            if arm not in v["passes"]:
                return "–"
            n = int(v["solved"].get(arm, 0))
            return f"{v['passes'][arm].median():,.0f}" + (f" [{n}/{v['copies']}]" if n < v["copies"] else "")
        table(["Game", "Copies", "NashConv at the start", "κ own", "c", "h_max own", *[a.replace("_", " at ").replace("at ucf", "at UCF's h_max").replace("at low", "at 0.60") for a in ARMS]],
              [[star(g), v["copies"], f"{v['nc']:.0e}", g3(v["kappa_own"]), f(v["c"]), f(v["h_max"]), *[cell(v, a) for a in ARMS]] for g, v in x.items()])
        rows = []
        test = {g: v for g, v in x.items() if g not in PILOT}
        for name, num, den, use_c in (("P4: own / best, at the own h_max", "own", "best", True), ("own / best, both at 0.60 (added)", "own_low", "best_low", True), ("off / own (does the hold hurt?)", "off", "own", False), ("off / pace", "off", "pace", False), ("off / best", "off", "best", False),
                                      ("off / best at UCF's h_max", "off", "best_ucf", False), ("off / best at 0.60 (P4 as first written)", "off", "best_low", True), ("pace / best at 0.60", "pace", "best_low", False), ("own / own at 0.60", "own", "own_low", False), ("own / random", "own", "random", False)):
            for lab, only in (("c of 1.5 or more", True), ("all", False)):
                if only and not use_c and name != "pace / best at 0.60":
                    continue
                q = {g: v for g, v in test.items() if num in v["passes"] and den in v["passes"] and (not only or v["c"] >= 1.5)}
                if not q:
                    continue
                ratio = np.array([v["passes"][num].median() / v["passes"][den].median() for v in q.values()])
                ex = np.array([np.log(z) / np.log(v["c"]) for z, v in zip(ratio, q.values())]) if use_c and only else np.array([np.nan])
                sep = [decided(v["passes"][num], v["passes"][den]) for v in q.values()]
                rows.append([name, lab, len(q), f(np.median(ratio)), f"{f(ratio.min())} to {f(ratio.max())}", f(np.median(ex)), sum(z > 1 and s for z, s in zip(ratio, sep)), sum(z < 1 and s for z, s in zip(ratio, sep)), len(q) - sum(sep)])
        for lab, low, high in (("c of 1.5 or more, own h_max under 1.6 (post hoc)", 0, 1.6), ("c of 1.5 or more, own h_max of 1.6 or more (post hoc)", 1.6, 9)):
            q = {g: v for g, v in test.items() if "best" in v["passes"] and v["c"] >= 1.5 and low <= v["h_max"] < high}
            ratio = np.array([v["passes"]["own"].median() / v["passes"]["best"].median() for v in q.values()])
            sep = [decided(v["passes"]["own"], v["passes"]["best"]) for v in q.values()]
            ex = np.log(ratio) / np.log([v["c"] for v in q.values()])
            rows.insert(1, ["P4: own / best, at the own h_max", lab, len(q), f(np.median(ratio)), f"{f(ratio.min())} to {f(ratio.max())}", f(np.median(ex)), sum(z > 1 and t for z, t in zip(ratio, sep)), sum(z < 1 and t for z, t in zip(ratio, sep)), len(q) - sum(sep)])
        table(["Comparison, test games", "Games", "Count", "Median ratio of passes", "Range", "Median exponent of c", "Second better in every copy", "First better", "Undecided"], rows)
        if growth == "1.5":
            u = get("t30-ucf")
            u = u[u.rule == "pace"].assign(n=lambda v: v.solved.fillna(MOST)).groupby("game").n.median()
            z = {g: u[g] / (start + v["passes"]["best_low"].median()) for g, v in test.items() if "best_low" in v["passes"]}
            say(f"All iterations from the first: UCF as recommended (step 3) over the run with the pace off and the best sums at 0.60 from {start:,} on: median {f(np.median(list(z.values())))}, {f(min(z.values()))} to {f(max(z.values()))}, on {len(z)} test games; "
                f"the oracle run is the shorter one on {sum(x > 1 for x in z.values())}.\n")
        say("Per game, for the two comparisons of best against own (`≥`: the own sums did not get there in most copies, so the ratio is a lower bound; `≤`: the best ones did not; `cap`: neither):\n")
        rows = []
        for g, v in x.items():
            if "best" not in v["passes"]:
                continue
            p = v["passes"]
            z = [p["own"].median() / p["best"].median(), p["own_low"].median() / p["best_low"].median()]

            def mark(a, b):
                a, b = (v["solved"][q] <= v["copies"] / 2 for q in (a, b))
                return "cap " if a and b else "≥ " if a else "≤ " if b else ""
            m = mark("own", "best"), mark("own_low", "best_low")
            rows.append([star(g), f(v["c"]), m[0] + f(z[0]), f(np.log(z[0]) / np.log(v["c"])), "yes" if decided(p["own"], p["best"]) else "undecided", m[1] + f(z[1]), f(np.log(z[1]) / np.log(v["c"])), "yes" if decided(p["own_low"], p["best_low"]) else "undecided"])
        table(["Game", "c", "Own h_max: ratio", "Exponent", "Copies apart", "h_max 0.60: ratio", "Exponent", "Copies apart"], rows)


def after():
    d, m = get("t30-hold"), get("t30-hold-marks")
    say("### What happens after the sums are set\n")
    say("Start 5,000, checks a factor 1.5 apart, test games: medians over games of the medians over copies and kept states on the way to 1e-12. θ: the prediction weight at the held infosets. Alternating: the share of held infosets whose strategy "
        "returns after two passes. h_max drift: largest change of h_max from the first kept state to any other.\n")
    m = m[(m.start == 5000) & (m.growth == "1.5") & ~m.game.isin(PILOT) & m.before_end]
    first = m.sort_values("mark").groupby(["game", "copy", "arm"]).h_max.transform("first")
    m["drift"] = (m.h_max / first - 1).abs()
    x = m.groupby(["arm", "game"]).agg(h_max=("h_max", "median"), h_min=("h_min", "median"), theta=("theta_mean", "median"), zero=("theta_zero", "median"), alt=("alternating", "median"), same=("same_support", "mean"), drift=("drift", "max"))
    r = d[(d.start == 5000) & (d.growth == "1.5") & ~d.game.isin(PILOT)].groupby(["arm", "game"]).restarts_after.median()
    x["restarts"] = r
    y = x.groupby("arm").median()
    table(["Arm", "h_max", "h_min", "Mean θ", "Share with θ = 0", "Alternating", "States on the end's support", "h_max drift", "Restarts"],
          [[a, f(y.h_max[a]), f(y.h_min[a], 4), f(y.theta[a]), f(y.zero[a]), f(y.alt[a], 3), f(y.same[a]), f"{y.drift[a]:.1e}", f(y.restarts[a], 0)] for a in ARMS if a in y.index])


def level():
    if not (RESULTS / "t30-level.csv.gz").exists():
        return
    d = get("t30-level")
    d["n"] = d.passes.fillna(d.cap)
    say("### The same relative sums at other levels (post hoc)\n")
    say("Passes from 5,000 to 1e-12 with the sums held at a given h_max, medians over the copies (two for the first three games, one for the others). \"cap\": not solved within it. In brackets: the median share of held infosets "
        "with prediction weight 0.\n")
    x = d[d.extrapolate]
    levels = sorted(x.level.unique())
    rows = []
    for (g, arm), a in x.groupby(["game", "arm"], sort=False):
        q = [a[a.level == v] for v in levels]
        rows.append([star(g), arm, f"{a.cap.median():,.0f}", *[(f"{b.n.median():,.0f}" if b.passes.notna().all() else "cap" if b.passes.isna().all() else f"{b.n.min():,.0f} / cap") + f" ({b.theta_zero.median():.2f})" for b in q]])
    table(["Game", "Sums", "Cap", *[f"h_max {v:.1f}" for v in levels]], rows)
    say("Copy 1 at h_max 0.60, with and without `/extrapolate`:\n")
    y = d[(d["copy"] == "1") & (d.level == 0.6)].pivot(index=["game", "arm"], columns="extrapolate", values="passes")
    y = y.reindex([(g, a) for g in dict.fromkeys(d.game) for a in ("own", "best") if (g, a) in y.index])
    table(["Game", "Sums", "With", "Without"], [[star(g), a, f(r[True], 0), "cap" if np.isnan(r[False]) else f(r[False], 0)] for (g, a), r in y.iterrows()])


def turns():
    d, m = get("t30-hold"), get("t30-hold-marks")
    say("### P7: passes per decade against the turn\n")
    key = ["game", "copy", "start", "growth", "arm"]
    m = m[m.before_end].merge(d[key + ["solved", "nc_start"]], on=key)
    late = m[m.iteration >= m.start + 0.1 * (m.solved - m.start)]
    ok = late.groupby(key).same_support.all()
    turn = (2 * np.pi / m.set_index(key).h_min).groupby(level=list(range(5))).median()
    d = d.set_index(key)
    d["turn"], d["settled"] = turn, ok
    d["settled"] = d.settled.fillna(False).astype(bool)
    d["ppd"] = d.passes / np.log10(d.nc_start / 1e-12)
    d = d.reset_index()
    d = d[d.passes.notna() & d.turn.notna() & (d.nc_start >= 1e-9)]
    rows = []
    for name, x in (("settled runs, test games", d[d.settled & ~d.game.isin(PILOT)]), ("settled runs, with the pilot games", d[d.settled]), ("settled, start 5,000", d[d.settled & ~d.game.isin(PILOT) & (d.start == 5000) & (d.growth == "1.5")]),
                    ("settled, start 2,000", d[d.settled & ~d.game.isin(PILOT) & (d.start == 2000)]), ("settled, h_max held at 0.60", d[d.settled & ~d.game.isin(PILOT) & d.arm.isin(["own_low", "best_low"])]),
                    ("settled, the other arms", d[d.settled & ~d.game.isin(PILOT) & ~d.arm.isin(["own_low", "best_low"])]), ("all solved runs, test games", d[~d.game.isin(PILOT)])):
        z = x.groupby(["game", "start", "growth", "arm"])[["turn", "ppd"]].median()
        s, r2, n = loglog(z.turn, z.ppd)
        rows.append([name, len(x), n, z.reset_index().game.nunique(), f(s), f(r2), f((z.ppd / z.turn).median())])
    table(["Runs", "Count", "Points (medians over copies)", "Games", "Log-log slope (P7: 0.7 to 1.3)", "R²", "Median turns per decade"], rows)


def cost():
    say("## Recorded run times\n")
    k, s, u, h = get("t30-kappa"), get("t30-set"), get("t30-ucf"), get("t30-hold")
    a = [("Step 1, κ (Python)", k.seconds.sum()), ("Step 2, plain `pdcfr+` (Python)", s.seconds.sum()), ("Step 3, UCF (lab)", u.seconds.sum()), ("Step 4, held sums (lab)", h.seconds.sum())]
    if (RESULTS / "t30-level.csv.gz").exists():
        a.append(("Step 4, levels (lab)", get("t30-level").seconds.sum()))
    table(["Part", "Core-hours"], [[n, f(v / 3600)] for n, v in a] + [["Sum", f(sum(v for _, v in a) / 3600)]])


def main():
    say("# Topic 30: tables\n")
    say("Built by `analysis/t30_tables.py` from `results/t30-*.csv.gz`. Copy 2 is the game with its payoffs times 1.0000000001, copies 3 to 5 times 0.9999999999, 1.0000000002 and 0.9999999998. "
        "The best sums are an oracle: they are computed from the equilibrium, which no rule knows.\n")
    for part in (bound, plain, ucf, hold, after, level, turns, cost):
        part()
    (RESULTS / "t30-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
