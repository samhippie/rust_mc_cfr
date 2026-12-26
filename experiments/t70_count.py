"""Topic 70: the measure, the three lines, and what an outcome says                                        (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t70_count.py test       the lines and every row of the outcome table on made-up numbers, both sides of each bound
    python experiments/t70_count.py old        amendment 11: topic 44's 6.9, 4.0, 2.4, 1.6, 1.2 and E4's 75 of 75 through this measure
    python experiments/t70_count.py verdict    results/t70-readings.csv -> t70-verdicts.json, t70-tables.md

THE MEASURE. y = log of the average strategy's NashConv, not under 1e-12 of the payoff range. A gap of two ways in a game at a mark: mean y over the random seeds of the one minus that of the other. A game's
gap: the mean over the marks. The number: exp of the mean over the games. A reading that doesn't count (amendment 8) leaves its mark out of that game's mean; a game without a mark left has no gap.
BANDS. 5% to 95% of 10,000 redrawings of the games; for chain games the draws are redrawn, and a draw brings its games of all lengths (amendment 7).
"""

import json
import math
import sys

import t70_core as C

import numpy as np
import pandas as pd

EQUAL, TIMES, SHORT = ("w3", "w10", "w30"), ("T3", "T10", "T30"), ("K3", "K10", "K30")          # SHORT: the same times by the short timing
LINES = {"P1": (0.75, 0.95), "P2": (0.85, 1.15), "P3": (0.8, 1.25)}
REPS = 10_000


# ---------------------------------------------------------------- the measure


def logs(d):
    """Rows game, way, seed, mark, nash_conv, range, counts -> mean y by (game, mark) x way; NaN where a seed's reading doesn't count"""
    y = np.log(np.maximum(d.nash_conv.astype(float), C.FLOOR * d.range.astype(float))).where(d.counts.astype(bool))
    assert not d.duplicated(["game", "way", "seed", "mark"]).any()
    return y.groupby([d.game, d.mark, d.way]).agg(lambda x: x.mean(skipna=False)).unstack("way")


def gaps(d, a, b, marks):
    """{game: gap of a over b}, a log; and the readings left out"""
    t = logs(d[d.way.isin([a, b]) & d.mark.isin(marks)])
    x = (t[a] - t[b]).unstack("mark")[list(marks)]
    return x.mean(axis=1).dropna(), x


def ratio(g):
    return math.exp(g.mean())


def band(g, unit=None, seed=70):
    """`unit`: game -> what is redrawn (a chain game's draw); by default the game itself"""
    u = g.groupby([unit[x] for x in g.index] if unit else list(g.index)).agg(["sum", "size"]).values
    i = np.random.default_rng(seed).integers(len(u), size=(REPS, len(u)))
    m = u[i].sum(axis=1)
    return tuple(np.exp(np.quantile(m[:, 0] / m[:, 1], (0.05, 0.95))))


# ---------------------------------------------------------------- lines


def line(name, x):
    yes, no = LINES[name]
    return "holds" if x <= yes else "against" if x >= no else "between"


def p1(b, c, rise):
    """`rise`: the mean log gap of every move over one path on B at work 100 less that at work 30. No verdict unless it is above 0"""
    if not rise > 0:
        return "no verdict"
    if b >= LINES["P1"][1]:
        return "against"
    return "holds" if b <= LINES["P1"][0] and c <= LINES["P1"][0] else "between"


def p3(better, used):
    """`better`: the number of the way with the lower error on the fresh chains; `used`: that of the way that was better on the used chains (amendment 12)"""
    v = line("P3", better)
    return "between" if v == "holds" and line("P3", used) != "holds" else v


def both(long, short):
    """P3's verdicts by the two timings, each with its own better way (amendment 17)"""
    return long if long == short else "between"


def trait(c):
    """Amendment 1: what P3's number on part C lets us say when P3 holds"""
    return "long games" if c >= 1 else "large trees" if c <= 0.8 else "long or large, not told apart"


def outcome(v1, v2, v3, c, better=None):
    """(row, text) of the plan's table with amendments 1, 2, 12 and 15"""
    if v1 == "no verdict":
        return "6, P1 without a verdict", "Sizes on the page, the call stays"
    if v1 == "against":
        return "5", "Today's draws change the picture of E4. The call stays, the page gives the sizes"
    if v1 == "between":
        return "6", "Sizes on the page, the call stays"
    where, two = trait(c), "The call names both ways for long games"
    if clash(v2, better):                                                   # amendment 15: P2 and P3 name different ways
        none, length = "No way is named for long games", ". Length is the trait" * (v2 == "against" and where == "long games")
        return {"holds": ("1, clash" if v2 == "holds" else "3, clash", f"Sampling pays in {where}{length}. {none}"), "between": ("P3 between, clash", f"No proposal about full passes in long games. {none}"),
                "against": ("2, clash" if v2 == "holds" else "4", f"If the tree fits in memory, take full passes always. Sampling is for the rest. {none}" if v2 == "holds" else
                            "Full passes where the tree fits. Beyond that nothing is known, and the page says so")}[v3]
    if v3 == "holds":
        if v2 == "against":
            return "3", f"One path for {where} with little time, else full passes" + (". Length is the trait" if where == "long games" else "")
        return ("1", f"Sampling pays in {where}, by trying every move. New call") if v2 == "holds" else ("1, P2 between", f"Sampling pays in {where}. {two}")
    if v3 == "against":
        if v2 == "against":
            return "4", "Full passes where the tree fits. Beyond that nothing is known, and the page says so"
        t = "If the tree fits in memory, take full passes always. Sampling is for the rest, "
        return ("2", t + "with every move") if v2 == "holds" else ("2, P2 between", t + "and " + two[0].lower() + two[1:])
    return ("P3 between, P2 holds", "No proposal about full passes in long games. The sampled call is every move") if v2 == "holds" else \
           ("P3 between", "No proposal about full passes in long games. Both ways with their sizes")


def clash(v2, better):
    """P2 is at equal work, the better way of P3 at equal time: rows 1 and 3 name a way, which should be the same"""
    return {("holds", "one"): "P2 names every move, but at equal time one path is better", ("against", "every"): "P2 names one path, but at equal time every move is better"}.get((v2, better))


# ---------------------------------------------------------------- tests


def test():
    e = 1e-9
    for name, (yes, no) in LINES.items():
        assert [line(name, x) for x in (yes, yes + e, no - e, no)] == ["holds", "between", "between", "against"]
    assert [p1(b, c, 0.1) for b, c in ((.75, .75), (.75 + e, .5), (.5, .75 + e), (.95 - e, .5), (.95, .5), (.5, 2))] == ["holds", "between", "between", "between", "against", "between"]
    assert [p1(.5, .5, x) for x in (e, 0, -e, float("nan"))] == ["holds"] + ["no verdict"] * 3 and p1(2, 2, 0) == "no verdict"
    assert [p3(a, u) for a, u in ((.8, .8), (.8, .8 + e), (.8, 1.3), (.8 + e, .8 + e), (1.25 - e, 1.3), (1.25, 1.25), (1.25, 1.4))] == ["holds", "between", "between", "between", "between", "against", "against"]
    assert [trait(c) for c in (1, 1 - e, .8 + e, .8)] == ["long games", "long or large, not told apart", "long or large, not told apart", "large trees"]
    V = ("holds", "between", "against")
    want = {"no verdict": "6, P1 without a verdict", "against": "5", "between": "6"}
    for v1, row in want.items():
        assert {outcome(v1, b, c, x)[0] for b in V for c in V for x in (.5, .9, 1.1)} == {row}
    rows = {(b, c): outcome("holds", b, c, 1.1)[0] for b in V for c in V}
    assert rows == {("holds", "holds"): "1", ("between", "holds"): "1, P2 between", ("against", "holds"): "3", ("holds", "against"): "2", ("between", "against"): "2, P2 between", ("against", "against"): "4",
                    ("holds", "between"): "P3 between, P2 holds", ("between", "between"): "P3 between", ("against", "between"): "P3 between"}
    assert [both(a, b) for a in V for b in V] == ["holds"] + ["between"] * 7 + ["against"]
    named = {(b, c, w): outcome("holds", b, c, 1.1, w) for b in V for c in V for w in C.SAMPLED}
    for (b, c, w), (row, t) in named.items():                               # a clash: P2 holds and one path is better, or P2 is against and every move is
        clashing = (b, w) in (("holds", "one"), ("against", "every"))
        assert (row, t) == outcome("holds", b, c, 1.1) if not clashing or (b, c) == ("against", "against") else "No way is named for long games" in t and "every move" not in t and "One path" not in t, (b, c, w, row, t)
    assert {named["holds", "holds", "one"][0], named["against", "holds", "every"][0], named["holds", "against", "one"][0], named["holds", "between", "one"][0], named["against", "between", "every"][0]} == \
        {"1, clash", "3, clash", "2, clash", "P3 between, clash"}
    for v1 in want:                                                         # P1 decides first, a clash or not
        assert outcome(v1, "holds", "holds", 1, "one") == outcome(v1, "holds", "holds", 1)
    for b in V:                                                             # length is only said if C is 1 or more, and C matters only if P3 holds
        for c, word in ((1.0, "long games"), (.9, "not told apart"), (.8, "large trees")):
            t = outcome("holds", b, "holds", c)[1]
            assert word in t.split(". The call names")[0] and ("Length is the trait" in t) == (b == "against" and c == 1.0), t
        assert all(len({outcome("holds", b, v, c)[1] for c in (.5, .9, 1.1)}) == 1 for v in ("between", "against"))
    # made-up runs with known errors, all the way through: 3 draws at 2 lengths, 2 seeds, one path at 1, every move at f, full passes at 1 / h, times what the draw, the length and the seed do alike to all
    for f, h in ((0.85, 1 / 0.8), (0.86, 1 / 0.81), (1.15, 1 / 1.25), (1.14, 1 / 1.24)):
        r = []
        for d in range(3):
            for n in (8, 9):
                for m in EQUAL + TIMES:
                    for w, x in (("one", 1), ("every", f), ("DCFR", h * min(f, 1))):
                        for s in ((1, 2) if w != "DCFR" else (0,)):
                            r.append(dict(game=f"{d}-{n}", way=w, seed=s, mark=m, range=2, counts=1, nash_conv=x * (1 + d) * n * {1: 3, 2: 1 / 3, 0: 1}[s] * (2 if m[-1] == "3" else 1)))
        d = pd.DataFrame(r)
        a, b = gaps(d, "every", "one", EQUAL)[0], gaps(d, "every" if f < 1 else "one", "DCFR", TIMES)[0]
        assert len(a) == 6 and abs(ratio(a) - f) < 1e-9 and abs(ratio(b) - 1 / h) < 1e-9
        assert (line("P2", round(ratio(a), 9)), line("P3", round(ratio(b), 9))) == {0.85: ("holds", "holds"), 0.86: ("between", "between"), 1.15: ("against", "against"), 1.14: ("between", "between")}[f]
        lo, hi = band(a, {g: g[0] for g in a.index})
        assert abs(lo - f) < 1e-9 and abs(hi - f) < 1e-9
    d.loc[(d.game == "0-8") & (d.way == "every") & (d.mark == "w3") & (d.seed == 1), "counts"] = 0      # a reading that doesn't count leaves its mark out, not its game
    a, x = gaps(d, "every", "one", EQUAL)
    assert len(a) == 6 and int(x.isna().sum().sum()) == 1 and abs(ratio(a) - f) < 1e-9
    d["nash_conv"] = 0.0                                                    # floors
    assert ratio(gaps(d, "every", "one", EQUAL)[0]) == 1
    # the band redraws draws, not games: two lengths of a draw that agree don't make it narrower
    g = pd.Series({f"{d}-{n}": x for d, x in enumerate(np.random.default_rng(1).normal(size=20)) for n in (8, 9)})
    one, two = band(g[[k for k in g.index if k.endswith("8")]]), band(g, {k: k.split("-")[0] for k in g.index})
    wide = lambda b: math.log(b[1] / b[0])                                  # noqa: E731
    assert abs(wide(two) / wide(one) - 1) < 0.03 and wide(band(g)) < 0.8 * wide(one)
    # the marks
    m = C.marks_of("every", 1000, (0.3, 3), (3, 10), {"one": 60, "every": 30})
    assert m == {"w0.3": 300, "w3": 3000, "T3": 6000, "T10": 20000}
    assert C.marks_of("DCFR", 1000, (0.3, 3, 10), (3, 10), {"one": 60, "DCFR": 11}) == {"w0.3": 0, "w3": 1, "w10": 5, "T3": 8, "T10": 27}
    assert C.marks_of("one", 1000, (3,), (3,), {"one": 61}) == {"w3": 3000, "T3": 3000}
    print("lines, all rows of the outcome table, the measure, bands and marks: as they should be")


# ---------------------------------------------------------------- amendment 11


def old():
    d = pd.read_csv(C.RESULTS / "t44-length.csv")
    d = d[(d.family == "chain") & d.arm.isin(["P1", "DCFR"])]
    d = d[((d.arm == "P1") & (d.target == 10)) | ((d.arm == "DCFR") & (d.target == 30))]
    d = d.assign(way=d.arm.map({"P1": "one", "DCFR": "DCFR"}), mark="T10", range=2.0, counts=1)
    got = [ratio(gaps(d[d.stages == n], "one", "DCFR", ("T10",))[0]) for n in (4, 5, 6, 7, 8)]
    print("topic 44, one path at work 10 over DCFR at work 30, 4 to 8 stages, two seeds, 40 draws:", ", ".join(f"{x:.3f}" for x in got))
    assert [round(x, 1) for x in got] == [6.9, 4.0, 2.4, 1.6, 1.2]
    f = pd.read_csv(C.RESULTS / "features.csv").set_index("game")
    f = f[(f.cfr_last_end / f.range > 1e-12) & f.nodes.between(1000, 60000) & f.index.str.match(r"(signal|duel|leduc)\b")]
    s = pd.read_csv(C.RESULTS / "e4-sampled.csv.gz", usecols=["game", "rule", "estimator", "seed", "touches", "nash_conv"])
    s = s[(s.rule == "dcfr:2:0.5:1") & s.estimator.isin(["es/predict", "os:0.6/predict"]) & s.game.isin(f.index)]
    s["off"] = np.log(s.touches / s.game.map(f.nodes) / 10).abs()           # E4 has no reading at work 10 itself: the nearest one within a factor of 1.8, as the recount took it
    s = s[s.off < math.log(1.8)].sort_values("off", kind="stable").drop_duplicates(["game", "estimator", "seed"])
    s = s.assign(way=s.estimator.map({"es/predict": "every", "os:0.6/predict": "one"}), mark="w10", range=s.game.map(f.range), counts=1)
    g, _ = gaps(s, "every", "one", ("w10",))
    print(f"E4, every move over one path at work 10, {len(g)} unsettled games of 1,000 to 60,000 nodes: {ratio(g):.3f}, ahead in {(g < 0).sum()}")
    assert (len(g), int((g < 0).sum()), round(ratio(g), 2)) == (75, 75, 0.43)
    print("both as stored")


# ---------------------------------------------------------------- the verdicts


def load(path=None):
    d = pd.read_csv(path or C.RESULTS / "t70-readings.csv")
    d["way"] = d.way.where(~d.way.isin(list(C.FULL)), "full")               # one full rule a game
    c = d.game.str.extract(r"^chain-(\d+)-(\d+)$")
    d["draw"], d["stages"] = c[0], pd.to_numeric(c[1])
    return d


def judge(d, better_used):
    """Everything the lines need. {name: number}, the verdicts, and {name: its games' gaps}"""
    a, b, c = d[(d.part == "A") & d.stages.isin([8, 9])], d[d.part == "B"], d[d.part == "C"]
    draw = dict(zip(a.game, a.draw))
    g, left = {}, {}
    for k, x, one, two, marks in (("P1 B", b, "every", "one", EQUAL), ("P1 C", c, "every", "one", EQUAL), ("P2", a, "every", "one", EQUAL), *((f"P3 {w}", a, w, "full", TIMES) for w in C.SAMPLED),
                                  *((f"P3 on C, {w}", c, w, "full", TIMES) for w in C.SAMPLED), *((f"P3 {w}, short timing", a, w, "full", SHORT) for w in C.SAMPLED),
                                  *((f"P3 on C, {w}, short timing", c, w, "full", SHORT) for w in C.SAMPLED)):
        g[k], left[k] = gaps(x, one, two, marks)
    rise = (gaps(b, "every", "one", ("w100",))[0] - gaps(b, "every", "one", ("w30",))[0]).dropna()
    v = {k: ratio(x) for k, x in g.items()}
    better, better_c = min(C.SAMPLED, key=lambda w: v[f"P3 {w}"]), min(C.SAMPLED, key=lambda w: v[f"P3 on C, {w}"])
    better_short = min(C.SAMPLED, key=lambda w: v[f"P3 {w}, short timing"])
    by_long, by_short = p3(v[f"P3 {better}"], v[f"P3 {better_used}"]), p3(v[f"P3 {better_short}, short timing"], v[f"P3 {better_used}, short timing"])
    v1, v2, v3 = p1(v["P1 B"], v["P1 C"], rise.mean()), line("P2", v["P2"]), both(by_long, by_short)
    row, says = outcome(v1, v2, v3, v[f"P3 on C, {better_c}"], better)
    return dict(P1=v1, P2=v2, P3=v3, P3_long_timing=by_long, P3_short_timing=by_short, better_short_timing=better_short, row=row, says=says, clash=clash(v2, better), better=better, better_used=better_used, better_on_C=better_c, rise=float(rise.mean()), rise_games=len(rise), numbers=v,
                games={k: len(x) for k, x in g.items()}, left_out={k: int(x.isna().sum().sum()) for k, x in left.items()},
                bands={k: band(x, draw if k == "P2" or k.startswith("P3 ") and " on C" not in k else None) for k, x in g.items()}, ahead={k: int((x < 0).sum()) for k, x in g.items()}), g | {"rise": rise}


BINS = ((0, 5, "under 5"), (5, 15, "5 to 14"), (15, 50, "15 to 49"), (50, 10 ** 9, "50 and more"))


def by_passes(d):
    """{set: {way: {bin: [ratio, readings, ahead]}}}: the gaps to full passes at T1, T3, T10 and T30, sorted by the iterations (a pass for each player) of full passes that fit in that time"""
    its = d[(d.way == "full") & d.mark.isin(["T1", *TIMES])].set_index(["game", "mark"]).steps
    out = {}
    for name, x in [(f"chains, {n} stages", d[(d.part == "A") & (d.stages == n)]) for n in (2, 4, 6, 8, 9)] + [(p, d[d.part == p]) for p in "BC"]:
        for w in ("one", "every", "control"):
            if w in set(x.way):
                g = pd.concat([gaps(x, w, "full", (m,))[0].rename(lambda k, m=m: (k, m)) for m in ("T1", *TIMES) if m in set(x[x.way == "full"].mark)])
                n = np.array([its[k] for k in g.index])
                cut = {label: g[(n >= lo) & (n < hi)] for lo, hi, label in BINS}
                out.setdefault(name, {})[w] = {k: [ratio(y), len(y), int((y < 0).sum())] for k, y in cut.items() if len(y)}
    return out


def cell(d, a, b, mark, unit=None):
    """a over b at one mark: number, band, games ahead"""
    if not {a, b} <= set(d.way) or mark not in set(d.mark):
        return "–"
    g, _ = gaps(d, a, b, (mark,))
    if not len(g):
        return "–"
    lo, hi = band(g, unit) if len(g) > 2 else (float("nan"),) * 2
    return f"{ratio(g):.3g} ({lo:.2g} to {hi:.2g}), {(g < 0).sum()} of {len(g)}"


def verdict():
    d, used = load(), json.loads((C.RESULTS / "t70-rule.json").read_text())
    j, g = judge(d, used["chains"]["better"])
    j["rules"], j["used_chains_over_full"] = {k: v["rule"] for k, v in used.items()}, used["chains"]["over_full"]
    C.write(C.RESULTS / "t70-verdicts.json", json.dumps(j, indent=1))
    j["by_passes"], small = by_passes(d), {}
    for n in (8, 9):                                                        # t70_runs.py jobs: only where median and smallest ns a node are far apart
        x = d[(d.part == "A") & (d.stages == n)]
        if "S3" in set(x.mark):
            small[n] = {w: ratio(gaps(x, w, "full", ("S3", "S10", "S30"))[0]) for w in C.SAMPLED}
    j["beside_by_smallest_ns"] = small
    C.write(C.RESULTS / "t70-verdicts.json", json.dumps(j, indent=1))
    print(json.dumps(j, indent=1))
    works = ("w0.3", "w1", "w3", "w10", "w30", "w100")
    sets = [(f"chains, {n} stages", d[(d.part == "A") & (d.stages == n)]) for n in (2, 4, 6, 8, 9)] + [("B, all", d[d.part == "B"])]
    fam = d.game.str.extract(r"^(signal|duel|leduc)")[0]
    sets += [(f"B, {f}", d[(d.part == "B") & (fam == f)]) for f in ("signal", "duel", "leduc")] + [("C, all", d[d.part == "C"])] + [(f"C, {f}", d[(d.part == "C") & (fam == f)]) for f in ("signal", "duel", "leduc")]
    out = ["# Topic 70: tables", "", "Made by `python experiments/t70_count.py verdict`. Error: the average strategy's NashConv. In each field: ratio of the geometric means over games and seeds, its 90% band from redrawing the games,",
           "and in how many games the first way is ahead. Only the lines in `t70-verdicts.json` were set before the runs. An empty field: no reading there, or fewer than 10 holds a player in every game.", ""]
    for title, a, b, marks in (("Every move over one path, equal work", "every", "one", works), ("One path over full passes, equal time", "one", "full", TIMES), ("Every move over full passes, equal time", "every", "full", TIMES),
                               ("Every move over one path, equal time", "every", "one", TIMES), ("One path over full passes, equal work", "one", "full", works[2:]), ("Every move over full passes, equal work", "every", "full", works[2:]),
                               ("Control (every move with a clock that ticks as often a node as one path's) over one path, equal work", "control", "one", works),
                               ("Control over every move as recommended, equal work", "control", "every", works)):
        out += [f"## {title}", "", "| | " + " | ".join(marks) + " |", "|" + "---|" * (1 + len(marks))]
        for name, x in sets:
            if {a, b} <= set(x.way):
                out.append(f"| {name} | " + " | ".join(cell(x, a, b, m) for m in marks) + " |")
        out.append("")
    out += ["## By the number of full passes that fit in the same time", "", "One is a pass for each player, so work 2. All readings at T1, T3, T10 and T30. In each field: error over full passes' (how many readings, in how many the sampled way is ahead).", "",
            "| | way | " + " | ".join(b[2] for b in BINS) + " |", "|" + "---|" * (2 + len(BINS))]
    for name, x in j["by_passes"].items():
        for w, y in x.items():
            out.append(f"| {name} | {w} | " + " | ".join(f"{y[b[2]][0]:.3g} ({y[b[2]][1]}, {y[b[2]][2]})" if b[2] in y else "" for b in BINS) + " |")
    out += ["", "The same time by time. In each field: median number of full passes that fit, then the error of one path and of every move over full passes'.", "", "| | T1 | T3 | T10 | T30 |", "|" + "---|" * 5]
    for name, x in sets:
        f = []
        for m in ("T1", *TIMES):
            y = x[(x.way == "full") & (x.mark == m)]
            g = [gaps(x, w, "full", (m,))[0] if len(y) else [] for w in C.SAMPLED]
            f.append(f"{y.steps.median():.0f}: {', '.join(f'{ratio(z):.3g}' if len(z) else '–' for z in g)}" if len(y) else "–")
        out.append(f"| {name} | " + " | ".join(f) + " |")
    out += ["", "## Error in percent of the payoff range, geometric mean", "", "| | way | nodes a traversal | " + " | ".join(works + TIMES) + " |", "|" + "---|" * (3 + len(works + TIMES))]
    for name, x in sets:
        for w in ("one", "every", "control", "full"):
            y = x[x.way == w]
            if len(y):
                t = np.log(np.maximum(y.nash_conv, C.FLOOR * y.range) / y.range).where(y.counts == 1).groupby(y.mark).mean()
                v = (y.touches / y.steps).groupby(y.game).median()
                out.append(f"| {name} | {w} | {'' if w == 'full' else f'{v.min():.0f} to {v.max():.0f}' if v.max() > 1.02 * v.min() else f'{v.median():.0f}'} | " + " | ".join(f"{100 * math.exp(t[m]):.3g}" if m in t and t[m] == t[m] else "" for m in works + TIMES) + " |")
    out += ["", "## Game by game: parts B and C", "", "Gaps as in the lines, P1 (every move over one path, equal work) and both sampled ways over full passes at equal time.", "",
            "| game | nodes | nodes a traversal: one path, every move | marks left out of P1 | P1 | one path over full | every move over full |", "|" + "---|" * 7]
    for part in "BC":
        x = d[d.part == part]
        for k, y in x.groupby("game", sort=False):
            v = (y.touches / y.steps).groupby(y.way).median()
            q = {n: math.exp(gaps(y, a, b, m)[0].iloc[0]) if len(gaps(y, a, b, m)[0]) else float("nan") for n, a, b, m in (("P1", "every", "one", EQUAL), ("o", "one", "full", TIMES), ("e", "every", "full", TIMES))}
            out.append(f"| {part} {k} | {y.nodes.iloc[0]:,} | {v['one']:.1f}, {v['every']:.1f} | {int(gaps(y, 'every', 'one', EQUAL)[1].isna().sum().sum())} | {q['P1']:.3g} | {q['o']:.3g} | {q['e']:.3g} |")
    C.write(C.RESULTS / "t70-tables.md", "\n".join(out) + "\n")


if __name__ == "__main__":
    stages = {"test": (test, 10), "old": (old, 20), "verdict": (verdict, 20)}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(f"count {sys.argv[1]}")
    f, seconds = stages[sys.argv[1]]
    with C.lock(seconds):
        f()
