"""Topic 66: traits, measure and lines on made-up numbers, and the traits of two old games against stored ones. Shows nothing about the 223 games

    python experiments/t66_tests.py
"""

import itertools
import math
import re
import sys

import t65_core as C

import numpy as np
import pandas as pd

import dropped_moves
import t60_measure
import t66_measure as M
import t66_traits as T

BAD = []


def check(what, fine, more=""):
    print(f"  {'ok ' if fine else 'NO '} {what}{': ' + str(more) if str(more) else ''}", flush=True)
    if not fine:
        BAD.append(what)


def traits():
    print("traits")
    old = pd.read_csv("C:/Users/Sam/repos/claude-scratch/research_topics_8/candidates/d-scripts/noise_trait.csv").set_index("game")
    for name in ("signal:seed=4161", "duel:seed=2542+noise:0.1:9752"):
        stem = re.sub("[^a-z0-9.]+", "_", name)
        g = dropped_moves.Game(T.STORED / f"games/{stem}.json")
        a = T.from_endings(g, np.fromfile(T.STORED / f"exact/{stem}.f64").reshape(g.n, g.A))
        check(f"{name}, exact policy: the draft's stored noise sum and count", math.isclose(a["S"], old.S[name], rel_tol=1e-9) and math.isclose(a["K"], old.K[name], rel_tol=1e-9), f"{a['S']:.6f} {a['K']:.6f}")
        t = T.tree_of(name)
        x = np.random.default_rng(4).random(t.NS) ** 3
        q = x / np.bincount(t.slot_inf, x, t.NI)[t.slot_inf]
        b, c = T.from_tree(t, q), T.from_endings(g, T.in_slots(g, t, q))
        check("... a random policy: by the tree and by the endings", all(math.isclose(b[k], c[k], rel_tol=1e-9) for k in b), f"S {b['S']:.6f}, K {b['K']:.6f}, {b['choices']} places")
        r = T.rest(t, q)
        check("... the policy's own error by the lab's other scorer", math.isclose(r["cfr"], g.error(T.in_slots(g, t, q)), rel_tol=1e-6), f"{r['cfr']:.6f}")
    # by hand: one place reached with 1/4, two moves; one pays 0 or 1 evenly (variance 1/4), the other always 1; a second place with one move doesn't count
    a = T.add_up(np.array([0.25, 1.0]), np.array([0.25, 9.0]), np.array([2, 1]))
    check("sums by hand", math.isclose(a["S"], 0.5 * math.sqrt(0.125)) and a["K"] == 0.5 and math.isclose(a["Z"], math.sqrt(0.125)) and a["choices"] == 1)


def made(rng, n=223, count=0.0, spread=0.0, size=0.0):
    """Made-up games in the families' proportions; the error follows size, the count and the spread with these weights"""
    family = np.repeat(["signal", "leduc", "duel", "liars-dice"], [89, 69, 56, 9])
    log = rng.normal(7, 1.3, n)
    k, z = rng.standard_normal(n), rng.standard_normal(n)
    K, Z = 0.6 * log + k, 0.5 * z
    return pd.DataFrame(dict(family=family, base=[f"b{i // 2}" for i in range(n)], nodes=np.exp(log), K=K, Z=Z, S=K + Z, infosets=log + rng.normal(0, 0.5, n), G=rng.random(n),
                             sampled=size * log + count * k + spread * z + rng.standard_normal(n) + np.repeat([0, 3, -2, 5], [89, 69, 56, 9])))


def measure():
    print("measure")
    rng = np.random.default_rng(5)
    d = made(rng, count=1, size=1)
    f = M.frame(d)
    three = d[d.family != "liars-dice"].reset_index(drop=True)
    theirs = t60_measure.corr(*(three[c].to_numpy()[None] for c in ("K", "sampled", "nodes")), three.family.to_numpy().astype(str))[0]
    check("size out: the same as topic 60's measure", math.isclose(M.part(M.frame(three), "K", "sampled"), theirs, abs_tol=1e-9), f"{theirs:+.4f}")
    more = ("infosets", "G")
    get = lambda d, a, less: M.part(M.frame(d), a, "sampled", less)          # noqa: E731
    r = {k: np.mean([[get(x, "K", more), get(x, "S", (*more, "K"))] for x in (made(rng, size=1, **kw) for _ in range(20))], 0) for k, kw in dict(none={}, count=dict(count=1), spread=dict(spread=1), both=dict(count=1, spread=1)).items()}
    check("nothing but size: P1 and P2 about 0", abs(r["none"]).max() < 0.06, r["none"].round(2))
    check("only the count: P1 high, P2 about 0", r["count"][0] > 0.4 and abs(r["count"][1]) < 0.08, r["count"].round(2))
    check("only the spread: P1 about 0, P2 high", abs(r["spread"][0]) < 0.08 and r["spread"][1] > 0.4, r["spread"].round(2))
    check("both: both", min(r["both"]) > 0.3, r["both"].round(2))
    check("the curve in the logarithm takes size out, too", abs(np.mean([M.part(M.frame(made(rng, size=1)), "K", "sampled", (), "log") for _ in range(20)])) < 0.06)
    i = M.redrawn(rng, f["family"], f["base"])
    whole = all((np.bincount(i, minlength=len(d))[f["base"] == b] == np.bincount(i, minlength=len(d))[f["base"] == b][0]).all() for b in set(f["base"][:88]))
    drawn = pd.Series(f["family"][i]).value_counts()
    check("redrawing keeps the games of a base together and each family near its size", whole and abs(drawn["signal"] - 89) < 3 and abs(drawn["liars-dice"] - 9) < 6, drawn.to_dict())
    x = M.link(d, "K", "sampled", more, drawn=300)
    check("a band around the value", x["low"] < x["r"] < x["high"] and 0.05 < x["high"] - x["low"] < 0.4 and x["games"] == 223, f"{x['r']:+.2f} ({x['low']:+.2f} to {x['high']:+.2f}), {x['bases']} bases")
    e, n = M.logs([0.1, 0, -1e-18, 1e-6])
    check("errors of 0 or below count as the smallest positive one", n == 2 and np.allclose(np.exp(e), [0.1, 1e-6, 1e-6, 1e-6]))


def lines():
    print("lines")
    values = {"P1": dict(holds=0.30, between=0.2, against=0.10), "P2": dict(holds=0.20, between=0.1, against=0.05)}
    fine, seen = True, set()
    word = dict(holds=" joins the table", against=" doesn't join the table", between=": size and band go on the page as undecided, no place in the table of traits, no further test")
    for a, b in itertools.product(("holds", "between", "against"), repeat=2):
        v = M.verdict((values["P1"][a], 0, 1), (values["P2"][b], 0, 1))
        want = M.THEN[a == "holds", b == "holds"] if "between" not in (a, b) else f"how widely play is spread{word[a]}; luck in the payoffs{word[b]}"
        fine &= v["P1"]["says"] == a and v["P2"]["says"] == b and v["then"] == want and v["undecided"] == [n for n, x in (("P1", a), ("P2", b)) if x == "between"]
        seen.add(v["then"])
    check("all nine cases, at the limits themselves", fine and len(seen) == 9)
    check("just inside the limits", M.judge("P1", 0.2999, 0, 1)["says"] == M.judge("P1", 0.1001, 0, 1)["says"] == M.judge("P2", 0.1999, 0, 1)["says"] == M.judge("P2", 0.0501, 0, 1)["says"] == "between")
    check("limits that the band crosses", M.judge("P1", 0.35, 0.25, 0.45)["crossed"] == [0.30] and M.judge("P1", 0.2, 0.05, 0.35)["crossed"] == [0.30, 0.10] and M.judge("P2", 0.5, 0.4, 0.6)["crossed"] == [])


if __name__ == "__main__":
    with C.job(C.T66, "tests"):
        for part, seconds in ((lines, 5), (traits, 20), (measure, 40)):
            with C.turn(C.T66, seconds):
                part()
        print("ALL HOLD" if not BAD else f"FAILED: {BAD}")
    sys.exit(bool(BAD))
