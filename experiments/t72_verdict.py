"""Topic 72: the verdicts            (C:/Users/Sam/.venvs/cfr-lab)

    python t72_verdict.py test        every line from both sides, every row of both tables of outcomes, on made-up numbers
    python t72_verdict.py first       amendment 8: which trainer, from signal 92502 -> prints the number and the trainer
    python t72_verdict.py run         results/t72-learned.csv, t72-apart.csv, t72-solved.csv -> results/t72-verdicts.json, and the numbers beside the lines

A GAME'S HIDDEN ERROR: averaged weights, mean of passes 800, 900, 1,000 and of both seeds (t71_score.py). It is in payoffs of range 2 for cards and dice and IN GOOFSPIEL'S OWN PAYOFFS (a win is about 1) for G and G1; so are 0.02, 0.005 and the lead
of 0.1 (amendment 10). A game FAILS if its network has 0.02 or more and its table less than 0.005. It is UNCLEAR if the network has 0.02 or
more and the table 0.005 or more (amendment 3).
A KIND of 8 (6) games `has the fault` if 5 (4) or more fail, is `clean` if failed and unclear ones together are at most 1, else `some`.
CLEAN COUNTS only if the game could have shown the fault (amendment 6): in 5 of 8 (4 of 6) games or more the table's play has a place with a choice and under ten visits a pass where one move is worth at least 0.1 more than every other one
(`seldom`, averaged weights, pass 1,000; a game has one if both seeds' tables do). K1 is exempt. On dice and Goofspiel it counts only if K3 has the fault. A clean that doesn't count is `clean, but everything was practised` or, if K3 is what is missing, `clean, but the
test bed doesn't show the fault`; neither is a word for the table of outcomes.
GOOFSPIEL counts as one game, and nothing is said about it, if its draws are nearly alike: the median distance between the tables of two draws (t71_score.py apart: over the places with a choice, weighted by the mean of both tables' visits; amendment 11) is under half of K3's.
THE ROWS. Dice are D4. If D3 has another word, the sentence is about dice `with four sides`, and size is the open reason (amendment 4). Any word but `has the fault` and `clean` on either side: only the counts. For the cards: `some`, or a clean that doesn't count, for K1 or
K3s while K3 has the fault: only the counts, and K3 is the test bed (amendment 5). A clean of K3 that doesn't count gives no row either.
The one Goofspiel with a noise of 0.02 (G1) stands beside and is never counted.
"""

import json
import math
import statistics
import sys

sys.dont_write_bytecode = True
import t71_core as C
import t72_core as K

FAILS, TABLE, FIRST = 0.02, 0.005, 0.05
NEED = {8: dict(fault=5, seldom=5), 6: dict(fault=4, seldom=4)}
FAMILIES = {("fault", "clean"): "Chains of raises are the trait, across families. The warning for the bot gets weaker, as a battle has none", ("fault", "fault"): "Not a matter of cards. Places that become rare are enough. The warning stays as strong as it is",
            ("clean", "clean"): "A fault of card games. Every claim on it gets that scope", ("clean", "fault"): "Not the raises. Look at stages"}
CARDS = {("clean", "clean"): "It needs both: raises, and a card that can't be beaten", ("clean", "fault"): "The raises alone", "fault": "Neither is needed. Contradicts 0 of 17 stored games, so look for the reason"}
BED = "K3 is the test bed"
NOTE = "Sizes of G and G1 are in Goofspiel's own payoffs (a win is about 1), those of cards and dice in payoffs of range 2"


def word(kind, games, k3=None):
    """games: dicts with net, table (hidden errors) and seldom -> (word, failed, unclear, games with a seldom place)"""
    n, need = len(games), NEED[len(games)]
    fails = sum(g["net"] >= FAILS and g["table"] < TABLE for g in games)
    unclear = sum(g["net"] >= FAILS and g["table"] >= TABLE for g in games)
    seldom = sum(bool(g["seldom"]) for g in games)
    if fails >= need["fault"]:
        w = "fault"
    elif fails + unclear > 1:
        w = "some"
    elif kind != "K1" and seldom < need["seldom"]:
        w = "clean, but everything was practised"
    elif kind in ("D3", "D4", "G") and k3 != "fault":
        w = "clean, but the test bed doesn't show the fault"
    else:
        w = "clean"
    return w, fails, unclear, seldom


def judge(kinds, apart):
    """kinds: {kind: games}; apart: {kind: the median distance between its draws}"""
    k3 = word("K3", kinds["K3"])[0]
    out = {k: dict(zip(("word", "fails", "unclear", "seldom"), word(k, g, k3)), games=len(g)) for k, g in kinds.items()}
    alike = apart["G"] < apart["K3"] / 2
    out["G"] |= dict(apart=apart["G"], half_of_K3=apart["K3"] / 2, alike=alike)
    out["cards"] = cards(k3, out["K1"]["word"], out["K3s"]["word"])
    out["families"] = families(out["D4"]["word"], "alike" if alike else out["G"]["word"], out["D3"]["word"])
    return out


def cards(k3, k1, k3s):
    if k3.startswith("clean, but"):
        return "Only the counts: K3's games couldn't have shown the fault"
    if k3 != "fault":
        return "92502 was a lucky draw. The test bed stays with the larger games"
    if k1 == "fault":
        return f"{CARDS['fault']}. {BED}"
    return f"{CARDS.get((k1, k3s), 'Only the counts, no sentence on what is needed')}. {BED}"


def families(d4, g, d3):
    if (d4, g) not in FAMILIES:
        return "No sentence about the families, only the counts" + (". Goofspiel's draws are nearly alike: they count as one game" if g == "alike" else "")
    return FAMILIES[d4, g] + ("" if d3 == d4 else f". About dice with four sides only: with three the word is `{d3}`, and size is the open reason")


# ---------------------------------------------------------------- the real numbers


def learned(path=None):
    """{(kind, seed): {(player, who, seed, t): row}}"""
    d = {}
    for r in C.rows_of(path or C.RESULTS / "t72-learned.csv"):
        d.setdefault((r["kind"], int(r["seed_of"])), {})[r["player"], r["who"], int(r["seed"]), int(r["t"])] = {k: float(v) for k, v in r.items() if k not in ("kind", "seed_of", "game", "player", "who", "seed", "t")}
    assert all(len(x) == 24 for x in d.values())
    return d


def number(rows, player, column, who="avg"):
    x = [r[column] for (p, w, _, _), r in rows.items() if (p, w) == (player, who)]
    assert len(x) == 6
    return statistics.fmean(x)


def one(rows, who="avg"):
    return dict(net=number(rows, "net", "hidden", who), table=number(rows, "table", "hidden", who), seldom=all(rows["table", who, s, 1000]["seldom"] > 0 for s in K.SEEDS), either=any(rows["table", who, s, 1000]["seldom"] > 0 for s in K.SEEDS))


def first():
    x = one(learned(C.HOME / "learned-first.csv")["first", 92502])
    print(f"signal 92502: hidden error of the network {x['net']:.4f}, of the table {x['table']:.4f} (averaged weights, passes 800 to 1,000, both seeds). " +
          (f"At {FIRST} or more: topic 61's trainer for everything" if x["net"] >= FIRST else f"Under {FIRST}: topic 68's trainer on 92502 once more, then for everything"))


def run():
    d = learned()
    kinds = {k: [one(d[k, s]) for _, s, _ in K.chosen(k)] for k in K.KINDS}
    apart = {r["kind"]: float(r["apart"]) for r in C.rows_of(C.RESULTS / "t72-apart.csv")}
    out = judge(kinds, apart)
    print(NOTE)
    print("kind   word        fails unclear of  seldom (either seed)   hidden error of the networks, game by game | largest of the tables")
    for k in K.KINDS:
        r = out[k]
        print(f"{k:4} {r['word']:12} {r['fails']:4} {r['unclear']:6} {r['games']:4} {r['seldom']:4} ({sum(g['either'] for g in kinds[k])})   " + " ".join(f"{g['net']:.4f}" for g in kinds[k]) + f" | {max(g['table'] for g in kinds[k]):.4f}")
    print(f"Goofspiel's draws: {out['G']['apart']:.4f} apart, half of K3's {out['G']['half_of_K3']:.4f}: {'nearly alike' if out['G']['alike'] else 'not nearly alike'}")
    print("cards:   ", out["cards"])
    print("families:", out["families"])
    # beside the lines
    out["note"], out["beside"] = NOTE, {}
    solved = {(r["kind"], int(r["seed"])): r for r in C.rows_of(C.RESULTS / "t72-solved.csv")}
    last = judge({k: [one(d[k, s], "net") for _, s, _ in K.chosen(k)] for k in K.KINDS}, apart)
    for k in [*K.KINDS, *([K.BESIDE] if any(x[0] == K.BESIDE for x in d) else [])]:
        rows = [d[k, s] for _, s, _ in K.chosen(k)]
        b = {f"{p}_{c}": statistics.fmean(number(r, p, c) for r in rows) for p in ("net", "table") for c in ("err", "open", "hidden", "moves", "places", "rare", "drop", "lead", "seldom")}
        for c in ("err", "open"):
            b[f"{c}_over_table"] = math.exp(statistics.fmean(math.log(number(r, "net", c) / number(r, "table", c)) for r in rows))
        s = [{**solved[k, x]} for _, x, _ in K.chosen(k)]
        for x in s:                                                         # t71_solve.py's sampled errors are over the range; here they are in the same payoffs as the others
            x |= {w: float(x[w]) * (float(x["range"]) if k[0] == "G" else 2) for w in C.SAMPLED}
        b |= dict(passes=math.exp(statistics.fmean(math.log(int(x["passes"])) for x in s)), unsolved=sum(int(x["unsolved"]) for x in s), **{w: math.exp(statistics.fmean(math.log(float(x[w])) for x in s)) for w in C.SAMPLED}, last_weights=last[k]["word"] if k in K.KINDS else "", last_fails=last[k]["fails"] if k in K.KINDS else "")
        out["beside"][k] = b
        print(f"{k:4}" + "  ".join(f"{a} {v:.4g}" if isinstance(v, float) else f"{a} {v}" for a, v in b.items()))
    C.write(C.RESULTS / "t72-verdicts.json", json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------- made-up numbers


def made(fails, unclear=0, n=8, seldom=8):
    """n games of which some fail, some are unclear and the rest are clean, `seldom` of them with a seldom place"""
    x = [(0.02, 0.0049)] * fails + [(0.02, 0.005)] * unclear + [(0.0199, 0.0)] * (n - fails - unclear)
    return [dict(net=a, table=b, seldom=i < seldom) for i, (a, b) in enumerate(x)]


def test():
    ok = []

    def expect(text, got, want):
        ok.append(got == want)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {text}: {got}{'' if ok[-1] else f', expected {want}'}")
    w = lambda *a, kind="K3", k3="fault", **k: word(kind, made(*a, **k), k3)[0]      # noqa: E731
    expect("0.02 with a table at 0.0049, 0.005, and 0.0199", [word("K3", [dict(net=a, table=b, seldom=1)] * 8)[1:3] for a, b in ((0.02, 0.0049), (0.02, 0.005), (0.0199, 0.0))], [(8, 0), (0, 8), (0, 0)])
    expect("5, 4, 2, 1 and 0 of 8 fail", [w(k) for k in (5, 4, 2, 1, 0)], ["fault", "some", "some", "clean", "clean"])
    expect("4, 3, 2, 1 of 6 fail", [w(k, n=6, seldom=6) for k in (4, 3, 2, 1)], ["fault", "some", "some", "clean"])
    expect("unclear ones: 1 failed and 1 unclear, 0 and 1, 0 and 2, 5 and 3, 4 and 4", [w(a, b) for a, b in ((1, 1), (0, 1), (0, 2), (5, 3), (4, 4))], ["some", "clean", "some", "fault", "some"])
    expect("5 and 4 of 8 games with a seldom place, 4 and 3 of 6", [w(0, seldom=5), w(0, seldom=4), w(0, n=6, seldom=4), w(0, n=6, seldom=3)], ["clean", "clean, but everything was practised"] * 2)
    expect("K1 is exempt", w(0, seldom=0, kind="K1"), "clean")
    expect("a fault needs no seldom place", w(5, seldom=0), "fault")
    expect("clean dice and Goofspiel need K3's fault, clean cards don't", [w(0, kind=k, k3="some") for k in ("D4", "D3", "G", "K3s", "K1")], ["clean, but the test bed doesn't show the fault"] * 3 + ["clean"] * 2)
    f, c, s = 6, 0, 3
    j = lambda k3=f, k1=c, k3s=c, d3=f, d4=f, g=c, apart=1.0, **k: judge(dict(K3=made(k3), K1=made(k1), K3s=made(k3s), D3=made(d3), D4=made(d4), G=made(g)), dict(K3=1.0, G=apart))      # noqa: E731
    for (d, g), text in FAMILIES.items():
        a, b = (dict(fault=f, clean=c)[x] for x in (d, g))
        expect(f"dice {d}, Goofspiel {g}", j(d3=a, d4=a, g=b)["families"], text)
    no = "No sentence about the families, only the counts"
    expect("some on either side", [j(d4=s)["families"], j(g=s)["families"], j(d4=s, g=s)["families"]], [no] * 3)
    expect("K3 without the fault: clean dice and Goofspiel don't count", [j(k3=s, d3=c, d4=c)["families"], j(k3=c, d4=f, g=f)["families"]], [no, FAMILIES["fault", "fault"]])
    expect("D3 with another word", j(d3=c)["families"], FAMILIES["fault", "clean"] + ". About dice with four sides only: with three the word is `clean`, and size is the open reason")
    expect("Goofspiel's draws at half of K3's distance, and under it", [j(apart=0.5)["families"], j(apart=0.499)["families"]], [FAMILIES["fault", "clean"], no + ". Goofspiel's draws are nearly alike: they count as one game"])
    expect("K3 fault, K1 clean, K3s clean", j()["cards"], f"{CARDS['clean', 'clean']}. {BED}")
    expect("K3 fault, K1 clean, K3s fault", j(k3s=f)["cards"], f"The raises alone. {BED}")
    expect("K3 and K1 fault, K3s any", [j(k1=f, k3s=x)["cards"] for x in (f, c, s)], [f"{CARDS['fault']}. {BED}"] * 3)
    expect("K1 or K3s some", [j(k1=s)["cards"], j(k3s=s)["cards"], j(k1=s, k3s=f)["cards"]], [f"Only the counts, no sentence on what is needed. {BED}"] * 3)
    expect("K3 clean or some", [j(k3=x, k1=y)["cards"] for x in (c, s) for y in (c, f)], ["92502 was a lucky draw. The test bed stays with the larger games"] * 4)
    x = judge(dict(K3=made(c, seldom=4), K1=made(c), K3s=made(c), D3=made(f), D4=made(f), G=made(c)), dict(K3=1.0, G=1.0))
    expect("K3 clean, but everything was practised", [x["cards"], x["families"]], ["Only the counts: K3's games couldn't have shown the fault", no])
    x = judge(dict(K3=made(f), K1=made(c), K3s=made(c, seldom=0), D3=made(f), D4=made(f), G=made(c, seldom=0)), dict(K3=1.0, G=1.0))
    expect("K3s and Goofspiel clean, but everything was practised", [x["cards"], x["families"]], [f"Only the counts, no sentence on what is needed. {BED}", no])
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "first", "run"):
        sys.exit(__doc__)
    C.use("t72")
    C.begin(f"verdict {what}")
    with C.lock(20):
        good = dict(test=test, first=first, run=run)[what]()
    sys.exit(good is False)
