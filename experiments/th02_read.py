"""Topic T2 of the theory branch: reads the runs by the lines of the plan, topics/theory/batch-01/T2.md in the docs repository.

    python experiments/th02_read.py look|test          every line with its answer, then the tables behind it
    python experiments/th02_read.py power [N]          how often each line says yes, no or neither if the truth is as on the look half: for every tree of
                                                       the test a look tree of the same family (and kind) is drawn, N times (2000)

It needs results/th02-told-HALF.csv.gz, results/th02-found-HALF.csv.gz and results/th02-look-between.csv. That one is the look at part B: all 240 look trees, the
plain call, 3 million nodes, 4 seeds. It was made while the formula was being chosen, with th02_games.tell as it is now. LEVEL and the rivals' fits come from it.
*Found* is the geometric mean over sampling seeds. *Miss:* how many times found and foretold differ, whichever is larger, so 1 is perfect. *Typical miss:* the
median over games. Bands: t distribution over base trees, in logarithms, 90% unless it says 98%. In part A each rewriting counts by its error over that of the
tree as it is, and a game's miss is the geometric mean over its rewritings.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import th02_tell as F
import th_pool as P

RIVALS = dict(spread="noise sum", count="plain count", differ="differences")
LEVEL = 1.2                                                      # found over foretold between games on the look half, by which part B multiplies the forecast


def band(x, base, level=0.90):
    """(mean, low, high, base trees) of logarithms, back as factors. Games of one base tree count as one"""
    m = pd.Series(np.asarray(x, float)).groupby(np.asarray(base)).mean()
    if len(m) < 2:
        return float(np.exp(m.mean())) if len(m) else np.nan, 0.0, np.inf, len(m)
    h = stats.t.ppf((1 + level) / 2, len(m) - 1) * m.std(ddof=1) / len(m) ** 0.5
    return *map(float, np.exp([m.mean(), m.mean() - h, m.mean() + h])), len(m)


def text(b):
    return f"{b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f})"


def typical(x):
    return float(np.exp(np.median(np.abs(x))))


def verdict(yes, no):
    return "yes" if yes else "no" if no else "undecided"


def data(half):
    """The foretold table with l0, l1, l2 (logarithm of the error at the end, a tenth and a hundredth of the nodes) and the power of the nodes between the
    first two, family and base"""
    told, runs = (pd.read_csv(F.OUT / f"th02-{what}-{half}.csv.gz") for what in ("told", "found"))
    keys = ["part", "id", "way", "call"]
    runs["l"] = np.log(runs.error.clip(lower=1e-15))
    share = runs.nodes / runs.groupby([*keys, "seed"]).nodes.transform("max")
    for k in (0, 1, 2):
        g = runs[(share * 10 ** k).between(0.5, 2)].groupby(keys)
        told = told.merge(pd.DataFrame({f"l{k}": g.l.mean(), f"n{k}": np.log10(g.nodes.mean())}).reset_index(), on=keys, how="left")
    d = P.table()
    return told.assign(slope=(told.l0 - told.l1) / np.log(10) / (told.n0 - told.n1), family=told.id.map(d.family), base=told.id.map(d.base), large=told.id.map(d.half) == "large")


# ------------------------------------------------------------------------------------------------ a table a part, a row a tree


def table_a(d, call):
    """(logarithms of found and foretold ratios for each rewriting, mean misses for each game). Without presents for the plain call, which can't see them"""
    d = d[(d.part == "A") & (d.call == call) & ((call != "plain") | ~d.way.str.startswith("presents"))]
    old, d = d[d.way == "as it is"].set_index("id"), d[d.way != "as it is"].copy()
    d["r_found"] = d.l0.to_numpy() - old.l0.reindex(d.id).to_numpy()
    for c in ("told", *RIVALS):
        d["r_" + c] = np.log(d[c].to_numpy() / old[c].reindex(d.id).to_numpy())
        d[c + "_miss"] = abs(d.r_found - d["r_" + c])
    return d, d.groupby("id", sort=False).agg(family=("family", "first"), base=("base", "first"), kind=("kind", "first"), ways=("way", "size"), **{c: (c + "_miss", "mean") for c in ("told", *RIVALS)})


def table_b(d, between):
    """miss of the forecast times LEVEL, and of the rivals with constant and power fitted on the look half, both signed logarithms"""
    size, out = P.table().range, d.copy()
    out["miss"] = d.l0 - np.log(LEVEL * d.told)
    share = lambda x, c: np.log(x[c] / x.id.map(size))
    for c in RIVALS:
        (slope, start), y = np.polyfit(share(between, c), np.log(between.found / between.id.map(size)), 1), d.l0 - np.log(d.id.map(size))
        out[c] = y - start - slope * share(d, c)
    return out[["id", "family", "base", "kind", "large", "miss", *RIVALS]]


def table_c(d):
    """(trees as they are, trees with bets): the error's power of the nodes at the end, and found over foretold. today: the recommended call's power there,
    over: the floor's error over the recommended call's (part D ran it on some of these trees)"""
    today, d = d[(d.part == "D") & (d.call == "today")].set_index("id"), d[d.part == "C"]
    d = d.assign(today=d.id.map(today.slope), over=d.l0 - d.id.map(today.l0), ratio=d.l0 - np.log(d.told.where(d.told > 0)), floor=d.told > 0)
    own, bets = d[d.way == "as it is"], d[d.way != "as it is"].pivot(index=["id", "family", "base"], columns="way", values=["slope", "ratio"])
    bets.columns = [f"{a}{b.split()[1]}" for a, b in bets.columns]
    return own[["id", "family", "base", "floor", "slope", "ratio", "today", "over"]], bets.reset_index()


ARMS = dict(b1=("one100", "half100"), clock=("half100", "today"), both=("one100", "today"), slow=("one1000", "today"))


def table_d(d):
    d = d[d.part == "D"]
    x = d.pivot(index=["id", "family", "base", "kind", "large"], columns="call", values=["l0", "l1", "l2"])
    return pd.DataFrame({f"{name}{k}": x[f"l{k}", a] - x[f"l{k}", b] for name, (a, b) in ARMS.items() for k in (0, 1, 2)}).reset_index()


# ------------------------------------------------------------------------------------------------ the lines


def lines_a(g):
    """The main line"""
    miss, both, one, lead = typical(g.told), ((g.told < g.spread) & (g.told < g["count"])).mean(), (g.told < g.spread).mean(), band(g.spread - g.told, g.base, 0.98)
    yield ("MAIN. Inside one game the forecast is closer than the noise sum", verdict(lead[1] > 1 and both >= 2 / 3 and miss <= 1.5, one <= 0.5 or miss > 1.75),
           f"noise sum's miss over the forecast's {text(lead)}, 98% band. Closer than noise sum and count in {both:.0%} of {len(g)} games, than the noise sum in {one:.0%}. Typical miss {miss:.2f}")
    yield "A2. Its typical miss is at most 1.35", verdict(miss <= 1.35, miss > 1.5), f"{miss:.2f}"


def lines_other(g, call):
    miss, lead = typical(g.told), band(g.spread - g.told, g.base)
    yield f"{'A3. It serves the recommended call' if call == 'today' else 'A4. It serves one path'}", verdict(lead[1] > 1 and miss <= 2, lead[0] <= 1), f"noise sum's miss over the forecast's {text(lead)}, typical miss {miss:.2f}, {len(g)} games"


def lines_b(t):
    for name, u in (("B1. Between games, 217 fresh trees", t[~t.large]), ("B2. Between games, 40 larger trees", t[t.large])):
        if len(u):
            middle = {k: float(np.exp(v.miss.median())) for k, v in (u.groupby("kind") if not u.large.any() else [("all", u)])}
            miss, inside = typical(u.miss), lambda low, high: all(low <= m <= high for m in middle.values())
            yield name, verdict(inside(0.85, 1.2) and miss <= 1.4, not inside(0.67, 1.5) or miss > 1.6), f"medians of found over {LEVEL} x foretold " + ", ".join(f"{k} {m:.2f}" for k, m in middle.items()) + f", typical miss {miss:.2f}, within twice {(abs(u.miss) < np.log(2)).mean():.0%}. Fitted rivals miss by " + ", ".join(f"{typical(u[c]):.2f} ({n})" for c, n in RIVALS.items())


def lines_c(own, bets):
    jump, middle = ((bets["slope0.9"] < -1) & (bets["slope4.0"] > -1)).mean(), bets["slope1.5"].median()
    yield "C1. The floor's cost sets in at the foretold size of the bets", verdict(jump >= 0.85 and middle > -1, jump < 0.6 or middle < -1.5), f"in {jump:.0%} of {len(bets)} trees the error falls faster than 1/T at 0.9 of it and slower at 4 times. Median powers " + ", ".join(f"{bets['slope' + x].median():.2f} at {x}" for x in ("0.9", "1.5", "4.0"))
    level, near = band(bets["ratio4.0"], bets.base), (abs(bets["ratio4.0"]) < np.log(1.25)).mean()
    yield "C2. And it is as large as foretold", verdict(level[1] > 0.8 and level[2] < 1.25 and near >= 0.75, not 0.8 <= level[0] <= 1.25 or near < 0.5), f"found over foretold at 4 times the size {text(level)}, {near:.0%} within 1.25 times. At 1.5 times {text(band(bets['ratio1.5'], bets.base))}"
    right = {k: float(((v.slope > -1) == k).mean()) for k, v in own.groupby("floor")}
    with_floor, both = own[own.floor], own[own.floor & own.today.notna()]
    yield "C3. The solution tells the two kinds of natural settled trees apart", verdict(min(right.values()) >= 0.8, min(right.values()) < 0.6), f"right in {right.get(True, np.nan):.0%} of {own.floor.sum()} with a cost and {right.get(False, np.nan):.0%} of {(~own.floor).sum()} without. Found over foretold {text(band(with_floor.ratio, with_floor.base))}, median {np.exp(with_floor.ratio.median()):.2f}"
    if len(both):
        yield "C4. The recommended call, which has no floor, doesn't pay it", verdict((both.today < -1).mean() >= 0.85, (both.today < -1).mean() < 0.6), f"its error falls faster than 1/T in {(both.today < -1).mean():.0%} of {len(both)} trees where a floor costs, median power {both.today.median():.2f}"


def lines_d(t):
    kinds = dict(settled=t[(t.kind == "settles") & ~t.large], mixing=t[(t.kind == "mixes") & ~t.large], larger=t[(t.kind == "mixes") & t.large])
    at = lambda c: {k: band(u[c], u.base) for k, u in kinds.items() if len(u)}
    say = lambda bands: ", ".join(f"{k} {text(b)}" for k, b in bands.items())
    b1, clock, early, late = at("b10"), at("clock0"), at("clock1"), at("b11")
    mix, short = [v for k, v in clock.items() if k != "settled"], [v for k, v in early.items() if k != "settled"]
    yield "D1. b = 1 beats b = 1/2 at clock 100", verdict(b1["settled"][0] <= 0.8 and b1["settled"][2] < 1 and all(v[0] <= 1.1 for k, v in b1.items() if k != "settled"), b1["settled"][0] > 0.8 or any(v[0] > 1.1 for k, v in b1.items() if k != "settled")), say(b1)
    yield "D2. Clock 100 beats 1000 with b = 1/2", verdict(clock["settled"][0] <= 0.5 and all(v[0] <= 1 and v[2] <= 1.1 for v in mix), clock["settled"][0] > 0.8 or any(v[0] > 1.1 for v in mix)), say(clock)
    yield "D3. And in runs a tenth as long", verdict(all(v[0] <= 0.9 and v[2] < 1 for v in short), any(v[0] > 1 for v in short)), say(early)
    loses = [v for k, v in late.items() if k != "settled"]
    yield "D4. Where play mixes b = 1 loses in short runs (clock 100)", verdict(all(v[0] >= 1.05 for v in loses) and any(v[1] > 1 for v in loses), all(v[0] < 1 for v in loses)), say(late)


def all_lines(d):
    between = pd.read_csv(P.RESULTS / "th02-look-between.csv")
    for call in ("plain", "today", "path"):
        w, g = table_a(d, call)
        if len(g):
            yield from lines_a(g) if call == "plain" else lines_other(g, call)
    if (d.part == "B").any():
        yield from lines_b(table_b(d[d.part == "B"], between))
    yield from lines_c(*table_c(d))
    yield from lines_d(table_d(d))


# ------------------------------------------------------------------------------------------------ what stands behind them


def show(d, half):
    mean = lambda v: float(np.exp(v.mean()))
    x = d[(d.part == "A") & (d.call == "plain")].set_index(["id", "way"]).l0.unstack()
    if same := [c for c in x if c.startswith("presents")]:
        print(f"\nPresents, which the plain call can't see: apart from the tree as it is by {np.exp(abs(x[same].sub(x['as it is'], axis=0)).stack().mean()):.2f} on average, by luck alone")
    runs = pd.read_csv(F.OUT / f"th02-found-{half}.csv.gz").query("part == 'A' and way == 'as it is' and call == 'plain'").sort_values("nodes").groupby(["id", "seed"]).error.last().unstack()
    halves = np.log(runs.iloc[:, ::2]).mean(axis=1) - np.log(runs.iloc[:, 1::2]).mean(axis=1)
    print(f"The tree unchanged twice, 8 seeds each: apart by {np.exp(abs(halves).mean()):.2f} on average, typically {typical(halves):.2f}")
    for call in ("plain", "today", "path"):
        w, g = table_a(d, call)
        if not len(g):
            continue
        print(f"\nPart A, call {call}. Ratios to the tree as it is (geometric means), then misses\n" + w.groupby("way", sort=False).agg(games=("id", "size"), found=("r_found", mean), **{c: ("r_" + c, mean) for c in ("told", *RIVALS)},
              **{"miss " + c: (c + "_miss", mean) for c in ("told", *RIVALS)}).round(2).to_string())
        for key in ("family", "kind"):
            print("Typical misses\n" + g.groupby(key, sort=False).agg(games=("ways", "size"), **{c: (c, typical) for c in ("told", *RIVALS)}).round(2).to_string())
        print("Lead over each rival, misses over the forecast's: " + ", ".join(f"{n} {text(band(g[c] - g.told, g.base))}" for c, n in RIVALS.items()))
        print("Lead over the noise sum by family: " + ", ".join(f"{f} {text(band(u.spread - u.told, u.base))}" for f, u in g.groupby("family", sort=False)))
    own, bets = table_c(d)
    print("\nPart C, trees with bets\n" + bets.drop(columns="base").assign(**{c: np.exp(bets[c]) for c in bets if c.startswith("ratio")}).round(3).to_string())
    print("The floor's error over the recommended call's at the end (part D's settled trees): " + ", ".join(f"{'with' if k else 'without'} a cost foretold {text(band(u.over, u.base))}, {len(u)} trees" for k, u in own[own.over.notna()].groupby("floor")))
    print("Trees as they are, with a cost foretold\n" + own[own.floor].assign(ratio=np.exp(own.ratio), over=np.exp(own.over)).drop(columns=["base", "floor"]).round(3).to_string() + "\nwithout, power above -1.6\n" + own[~own.floor & (own.slope > -1.6)][["id", "slope"]].round(2).to_string())
    t = table_d(d)
    print("\nPart D, geometric means of the ratios. 0: at the end, 1: a tenth of the nodes, 2: a hundredth\n" + t.groupby(["large", "kind"])[[f"{a}{k}" for a in ARMS for k in (0, 1, 2)]].agg(mean).round(2).to_string())
    ends = pd.read_csv(F.OUT / f"th02-found-{half}.csv.gz").groupby(["part", "id", "way", "call", "seed"])[["nodes", "seconds"]].max().groupby("call").sum()
    print("Seconds for 10 million nodes: " + ", ".join(f"{c} {1e7 * v.seconds / v.nodes:.2f}" for c, v in ends.iterrows()))
    print("Trees on which an arm at clock 100 has more than twice today's error at the end\n" + np.exp(t.set_index("id")[["clock0", "both0", "slow0"]])[lambda x: (x > 2).any(axis=1)].round(2).to_string())


def power(n):
    """Each line's answers on n made-up tests"""
    look, test, between = data("look"), pd.read_csv(F.OUT / "th02-told-test.csv.gz"), pd.read_csv(F.OUT / "th02-look-between.csv")
    d, rng, counts = P.table(), np.random.default_rng(938_009), {}
    test = test.assign(family=test.id.map(d.family), base=test.id.map(d.base), large=test.id.map(d.half) == "large")
    one = lambda part, more="": test.query(f"part == '{part}' {more}").drop_duplicates("id")[["id", "family", "base", "kind", "large"]].reset_index(drop=True)
    own, bets = table_c(look)
    between = between.assign(part="B", large=False, l0=np.log(between.found), family=between.id.map(d.family), base=between.id.map(d.base), kind=np.where(between.id.map(d.mixes) == 0, "settles", "mixes"))
    seen = dict(A=table_a(look, "plain")[1].reset_index(), B=table_b(between, between), C=own.assign(kind=np.where(own.floor, "floor", "none")), bets=bets, D=table_d(look))
    floors = test[(test.part == "C") & (test.way == "as it is")].set_index("id").told > 0
    want = dict(A=one("A"), B=one("B"), C=one("C").assign(kind=lambda x: np.where(x.id.map(floors), "floor", "none")), bets=one("C", "and way == 'bets 4.0'"), D=one("D"))

    def draw(k, by):
        """For each tree of the test a row of the look half, of the same `by` if there is one, else of any"""
        s, w = seen[k], want[k]
        pick = np.empty(len(w), int)
        for key, at in w.groupby(by).indices.items():
            some = np.flatnonzero((s[by] == (list(key) if isinstance(key, tuple) else [key])).all(axis=1))
            pick[at] = rng.choice(some if len(some) else len(s), len(at))
        return s.iloc[pick].reset_index(drop=True).assign(base=w.base, large=w.large)
    for _ in range(n):
        for name, answer, _ in (*lines_a(draw("A", ["family"])), *lines_b(draw("B", ["family", "kind"])), *lines_c(draw("C", ["kind"]), draw("bets", ["family"])), *lines_d(draw("D", ["kind"]))):
            counts.setdefault(name, []).append(answer)
    for name, v in counts.items():
        print(f"{name}: " + ", ".join(f"{a} {v.count(a) / n:.0%}" for a in ("yes", "no", "undecided")))


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 200)
    if sys.argv[1] == "power":
        power(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    else:
        d = data(sys.argv[1])
        for name, answer, numbers in all_lines(d):
            print(f"{name}: {answer.upper()}\n    {numbers}")
        show(d, sys.argv[1])
