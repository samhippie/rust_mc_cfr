"""Topic 71: the verdicts            (C:/Users/Sam/.venvs/cfr-lab)

    python t71_verdict.py test        every line from both sides, every row of the table of outcomes, on made-up numbers
    python t71_verdict.py run         results/t71-solved.csv, t71-learned.csv -> results/t71-verdicts.json, and the numbers beside the lines

THE LINES (plan and amendments 4 to 8). Real over blank, geometric mean over the pairs that count (both games unsettled). BAND: 90% of 10,000 redrawings of the pairs.
  P1, passes of UC (t71_solve.py; unsolved at the limit of 50,000)      costs: 2 or more, and the band leaves out 1. Doesn't: 1.25 or less, also when unsolved `real` games enter at 150,000, and the band leaves out 2
  P2, sampled error at 10^7 nodes, the better way                       costs: 1.5 or more, and the band leaves out 1. Doesn't: 1.15 or less, and the band leaves out 1.5
      the better way: one for all games of both kinds that count, the one with the lower mean log error
  either      below 0.8, and the band leaves out 1: the turning card makes games EASIER. (The plan asks for no band here; without it a value below 0.8 is read as "doesn't", if that line's own conditions hold.)
  otherwise   `between` if the value lies between the lines, `undecided` if the band or the limit speaks against the value
NO VERDICT for P1 if under 10% of the `real` games that count are unsolved after 5,000 passes (median copy), or if the pairs that count and all 40 pairs lie on different sides (at the line for costs, between, at the line for doesn't; amendment 4).
THE ROW is read from both words. If one is `between`, `undecided` or `no verdict`, only its number is given and the other line is read alone (amendment 6).
Networks have no line. Beside: hidden, open and whole error of network and table, real over blank, averaged weights, mean of passes 800, 900, 1,000 and both seeds.
"""

import json
import math
import random
import statistics
import sys

sys.dont_write_bytecode = True
import t71_core as C

LIMIT, HIGH, DRAWS, EASIER = 50_000, 150_000, 10_000, 0.8
LINES = {"P1": dict(costs=2.0, not_=1.25), "P2": dict(costs=1.5, not_=1.15)}
ROWS = {("costs", "costs"): "A new trait: it matters whether fortunes can turn, not only what is seen", ("costs", "doesn't"): "A trait for exact runs only, like flatness",
        ("doesn't", "costs"): "It acts through noise. Compare the noise sum of both games", ("doesn't", "doesn't"): "Seeing and betting make a second round dear, not the turning"}
ALONE = {("P1", "costs"): "Turning the winner costs exact runs; about sampled ones nothing is said", ("P1", "doesn't"): "Turning the winner doesn't cost exact runs; about sampled ones nothing is said",
         ("P2", "costs"): "Turning the winner costs sampled runs; about exact ones nothing is said", ("P2", "doesn't"): "Turning the winner doesn't cost sampled runs; about exact ones nothing is said"}


def mean(logs):
    return math.exp(sum(logs) / len(logs))


def band(logs, seed=71):
    rng, n = random.Random(seed), len(logs)
    x = sorted(sum(rng.choices(logs, k=n)) / n for _ in range(DRAWS))
    return math.exp(x[int(0.05 * DRAWS)]), math.exp(x[int(0.95 * DRAWS) - 1])


def side(line, value):
    return "costs" if value >= LINES[line]["costs"] else "doesn't" if value <= LINES[line]["not_"] else "between"


def word(line, logs, high=None):
    """high: the logs with unsolved `real` games at 150,000 -> (word, value, band)"""
    value, (lo, hi), own = mean(logs), band(logs), LINES[line]
    if value < EASIER and hi < 1:
        w = "easier"
    elif value >= own["costs"]:
        w = "costs" if lo > 1 else "undecided"
    elif value <= own["not_"]:
        w = "doesn't" if hi < own["costs"] and (high is None or mean(high) <= own["not_"]) else "undecided"
    else:
        w = "between"
    return w, value, (lo, hi)


def judge(pairs, ways=("one", "every")):
    """pairs: dicts with real and blank, each with settled, passes, unsolved, open5000 and the errors of both ways"""
    out, count = {}, [p for p in pairs if not p["real"]["settled"] and not p["blank"]["settled"]]
    logs = lambda q, f: [math.log(f(p["real"]) / f(p["blank"])) for p in q]      # noqa: E731
    passes, high = lambda g: LIMIT if g["unsolved"] else g["passes"], lambda q: [math.log((HIGH if p["real"]["unsolved"] else p["real"]["passes"]) / (LIMIT if p["blank"]["unsolved"] else p["blank"]["passes"])) for p in q]
    w, value, b = word("P1", logs(count, passes), high(count))
    share, all_ = sum(p["real"]["open5000"] for p in count) / len(count), mean(logs(pairs, passes))
    why = ""
    if share < 0.1:
        w, why = "no verdict", f"only {share:.0%} of the real games are unsolved after 5,000 passes: nothing to explain"
    elif side("P1", all_) != side("P1", value):
        w, why = "no verdict", f"the pairs that count and all pairs ({all_:.2f}) lie on different sides"
    out["P1"] = dict(word=w, why=why, value=value, band=b, at_150000=mean(high(count)), all_pairs=all_, pairs=len(count), of=len(pairs), open5000_real=share, open5000_blank=sum(p["blank"]["open5000"] for p in count) / len(count),
                     unsolved_real=sum(p["real"]["unsolved"] for p in count), unsolved_blank=sum(p["blank"]["unsolved"] for p in count))
    level = {x: statistics.fmean(math.log(p[m][x]) for p in count for m in ("real", "blank")) for x in ways}
    better = min(ways, key=level.get)
    w, value, b = word("P2", logs(count, lambda g: g[better]))
    other = next(x for x in ways if x != better)
    out["P2"] = dict(word=w, why="", value=value, band=b, way=better, level={k: math.exp(v) for k, v in level.items()}, other_way=mean(logs(count, lambda g: g[other])), other_band=band(logs(count, lambda g: g[other])), all_pairs=mean(logs(pairs, lambda g: g[better])))
    out["says"] = says(out["P1"]["word"], out["P2"]["word"])
    return out


def says(one, two):
    easy = [x for x, w in (("P1", one), ("P2", two)) if w == "easier"]
    if easy:
        rest = [f"{x}: {w}" for x, w in (("P1", one), ("P2", two)) if w != "easier"]
        return f"The turning card makes games easier (below 0.8 in {' and '.join(easy)}). Look first at how often the players get to a split pot" + (f". The other line: {rest[0]}" if rest else "")
    if (one, two) in ROWS:
        return ROWS[one, two]
    for x, w in (("P1", one), ("P2", two)):
        if (x, w) in ALONE:
            return ALONE[x, w]
    return "Neither line is decided: only the numbers"


# ---------------------------------------------------------------- the real numbers


def pairs():
    d = {}
    games = {(r["seed"], r["mode"]): r for r in C.rows_of(C.RESULTS / "t71-games.csv")}
    for r in C.rows_of(C.RESULTS / "t71-solved.csv"):
        d.setdefault(r["pair"], dict(pair=int(r["pair"]), seed=int(r["seed"])))[r["mode"]] = dict(passes=int(r["passes"]), unsolved=int(r["unsolved"]), open5000=int(r["open5000"]), one=float(r["one"]), every=float(r["every"]),
                                                                                                settled=int(games[r["seed"], r["mode"]]["settled"]))
    return [d[k] for k in sorted(d, key=int)]


def networks():
    d = {}
    for r in C.rows_of(C.RESULTS / "t71-learned.csv"):
        d.setdefault((r["player"], r["who"], r["mode"], int(r["pair"])), []).append(r)
    out = {}
    for player in ("net", "table"):
        for who in ("avg", "net"):
            for c in ("err", "open", "hidden", "moves", "places", "drop", "lead", "rare"):
                x = {m: [statistics.fmean(float(r[c]) for r in d[player, who, m, p]) for p in sorted({k[3] for k in d})] for m in ("real", "blank")}
                out[f"{player} {who} {c}"] = dict(real=statistics.fmean(x["real"]), blank=statistics.fmean(x["blank"]), **(dict(ratio=mean([math.log(a / b) for a, b in zip(x["real"], x["blank"])])) if min(x["real"] + x["blank"]) > 0 else {}),
                                                  higher_in_real=sum(a > b for a, b in zip(x["real"], x["blank"])), pairs=len(x["real"]))
    return out


def run():
    out = judge(pairs())
    out["networks"] = networks()
    C.write(C.RESULTS / "t71-verdicts.json", json.dumps(out, indent=1) + "\n")
    for x in ("P1", "P2"):
        r = out[x]
        print(f"{x}: {r['word']}. {r['value']:.3f}, band {r['band'][0]:.3f} to {r['band'][1]:.3f}. " + ", ".join(f"{k} {v if not isinstance(v, float) else round(v, 4)}" for k, v in r.items() if k not in ("word", "value", "band")))
    print("says:", out["says"])
    for k, r in out["networks"].items():
        print(f"  {k:16}" + "  ".join(f"{a} {b:.4g}" for a, b in r.items()))


# ---------------------------------------------------------------- made-up numbers


def made(ratio, sampled, n=40, noise=0.0, open_=0.3, settled=0, settled_ratio=1.0, base=1000, seed=1):
    """n pairs whose passes and errors stand in these ratios, with noise (in log units) that has mean 0 over the pairs"""
    rng, out = random.Random(seed), []
    z = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(2)]
    z = [[noise * (v - statistics.fmean(x)) for v in x] for x in z]
    for i in range(n):
        real = dict(settled=0, passes=base * ratio * math.exp(z[0][i]), unsolved=0, open5000=int(i < open_ * n), one=2e-3 * sampled * math.exp(z[1][i]), every=1e-3 * sampled * math.exp(z[1][i]))
        out.append(dict(real=real, blank=dict(settled=0, passes=base, unsolved=0, open5000=0, one=2e-3, every=1e-3)))
    for _ in range(settled):
        out.append(dict(real=dict(settled=0, passes=base * settled_ratio, unsolved=0, open5000=0, one=1e-3, every=1e-3), blank=dict(settled=1, passes=base, unsolved=0, open5000=0, one=1e-3, every=1e-3)))
    return out


def test():
    ok = []

    def expect(text, got, want):
        ok.append(got == want)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {text}: {got}{'' if ok[-1] else f', expected {want}'}")
    j = lambda *a, **k: (lambda r: (r["P1"]["word"], r["P2"]["word"], r["says"]))(judge(made(*a, **k)))      # noqa: E731
    first, second = lambda *a, **k: j(*a, **k)[0], lambda *a, **k: j(*a, **k)[1]      # noqa: E731
    expect("P1 at 2.01 and at 1.99", (first(2.01, 1), first(1.99, 1)), ("costs", "between"))
    expect("P1 at 1.24 and at 1.26", (first(1.24, 1), first(1.26, 1)), ("doesn't", "between"))
    expect("P2 at 1.51 and at 1.49", (second(1, 1.51), second(1, 1.49)), ("costs", "between"))
    expect("P2 at 1.14 and at 1.16", (second(1, 1.14), second(1, 1.16)), ("doesn't", "between"))
    expect("easier at 0.79, not at 0.81", (first(0.79, 1), first(0.81, 1), second(1, 0.79), second(1, 0.81)), ("easier", "doesn't", "easier", "doesn't"))
    expect("P1 at 2.1 with a wide band", first(2.1, 1, noise=4.0), "undecided")
    expect("P1 at 1.2 with a band over 2", first(1.2, 1, noise=2.5), "undecided")
    expect("P1 at 0.7 with a band over 1, and over 2", (first(0.7, 1, noise=2.0), first(0.7, 1, noise=5.0)), ("doesn't", "undecided"))
    expect("P2 at 1.6 with a wide band, at 1.1 with one over 1.5", (second(1, 1.6, noise=2.5), second(1, 1.1, noise=1.6)), ("undecided", "undecided"))
    x = made(1.0, 1.0)                                                      # three unsolved of 40; the mean is 1.2 at 50,000 and 1.2 * 3^(3/40) at 150,000
    for p in x[:3]:
        p["real"] |= dict(passes=LIMIT, unsolved=1)
        p["blank"] |= dict(passes=LIMIT / 1.2)
    for p in x[3:]:
        p["real"]["passes"] = 1200
    r = judge(x)["P1"]
    expect("1.2 at the limit, over 1.25 with 150,000", (r["word"], round(r["value"], 3), round(r["at_150000"], 3)), ("undecided", 1.2, 1.303))
    for p in x[1:3]:
        p["real"]["unsolved"] = 0
    r = judge(x)["P1"]
    expect("one unsolved: 1.233 with 150,000", (r["word"], round(r["at_150000"], 3)), ("doesn't", 1.233))
    expect("3 of 40 and 4 of 40 real games unsolved after 5,000", (first(3, 1, open_=0.075), first(3, 1, open_=0.1)), ("no verdict", "costs"))
    expect("settled pairs that move the number to another side, and that don't", (first(2.05, 1, settled=10, settled_ratio=0.5), first(2.5, 1, settled=4, settled_ratio=2.0)), ("no verdict", "costs"))
    x = judge(made(2.5, 1, settled=4))
    expect("settled pairs aren't counted", (x["P1"]["pairs"], x["P1"]["of"], round(x["P1"]["value"], 6)), (40, 44, 2.5))
    expect("the better way", judge(made(1, 1))["P2"]["way"], "every")
    for (a, b), text in ROWS.items():
        expect(f"row {a}, {b}", j(3 if a == "costs" else 1, 2 if b == "costs" else 1)[2], text)
    expect("row easier in P1", j(0.5, 2)[2].split(". ")[0], "The turning card makes games easier (below 0.8 in P1)")
    expect("row easier in P2", j(1, 0.5)[2].split(". ")[0], "The turning card makes games easier (below 0.8 in P2)")
    expect("row easier in both", j(0.5, 0.5)[2].split(". ")[0], "The turning card makes games easier (below 0.8 in P1 and P2)")
    expect("P1 between, P2 read alone", (j(1.5, 2)[2], j(1.5, 1)[2]), (ALONE["P2", "costs"], ALONE["P2", "doesn't"]))
    expect("P2 between, P1 read alone", (j(3, 1.3)[2], j(1, 1.3)[2]), (ALONE["P1", "costs"], ALONE["P1", "doesn't"]))
    expect("no verdict for P1, P2 read alone", j(3, 2, open_=0)[2], ALONE["P2", "costs"])
    expect("both between", j(1.5, 1.3)[2], "Neither line is decided: only the numbers")
    logs = [(-1) ** k * 0.5 for k in range(40)]
    lo, hi = band(logs)
    expect("the band of 40 values +-0.5: about exp(+-1.645 * 0.5 / sqrt(40))", (abs(math.log(hi) - 0.130) < 0.01, abs(math.log(lo) + 0.130) < 0.01), (True, True))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "run"):
        sys.exit(__doc__)
    C.begin(f"verdict {what}")
    with C.lock(20):
        good = dict(test=test, run=run)[what]()
    sys.exit(good is False)
