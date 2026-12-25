"""Topic 63, last step: A1 (old play), A2 (the built games), B1 (forgetting) and the loss dial, amendments 10 to 13

    python experiments/t63_last.py run        every run, resumable
    python experiments/t63_last.py table      results/t63-last.csv (every reading), results/t63-last-table.csv, the verdicts

Written before the runs:
  A1    /delay:N with N = the iterations in 2e7 nodes, rounded up. An iteration is 2,000 traversals in both ways of sampling (t63_delay.py). Iteration t then weighs t - N
        and not t. N comes from the traversals of the runs without a delay at 1e8 nodes, divided by 5.
  A2    the lead is in HOME/built/lead.txt. The built games are read four times per factor of ten from 1e4 nodes, so that one sees when the last strategy settles.
  dial  M = 0 is plain dice, as the forecast 0.4 was plain dice's ratio. `+mistake:0`, taken literally, adds a move that ends the game at 0, which is a good move for
        whoever is behind: it is run beside it.
Not asked for, without a line, with my forecasts from before the runs: lopsided3 (ratio under 3, since the error is noise there), mistake:0 (under 1), "every move" with
alpha = 1 in the two dice games (its error changes by less than 2 times, so with the loss the ratio falls about as much as one path's error).
"""

import csv
import math
import sys

import t63_lib as T
import t63_verdict2 as V
from t63_built import GAMES, name_of

CONTROLS = ["duel:seed=51", "duel:seed=49"]
DICE, LOSS = "liars-dice:4", "liars-dice:4+mistake:100:0.5:258"
DIAL = [(0, DICE), ("0, literal", "liars-dice:4+mistake:0:0.5:258"), (3, "liars-dice:4+mistake:3:0.5:258"), (10, "liars-dice:4+mistake:10:0.5:258"), (30, "liars-dice:4+mistake:30:0.5:258"), (100, LOSS)]
ONE = "dcfr:1:0.5:1"
WAYS = (("one", T.OS), ("every", T.ES))
FIRST = 10**4


def left_out(game, est):
    steps = {int(T.run(game, est, s)[-1]["steps"]) for s in T.SEEDS}
    return math.ceil(max(steps) / 5 / 2000)


def jobs():
    """(part, game, way, rule, seed): the runs without a delay first, since N comes from them"""
    for part, games, rules in (("A1", V.A1_GAMES + CONTROLS, (None, "delay")), ("A2", list(GAMES), (None,)), ("B1", [DICE, LOSS], (None, ONE)), ("dial", [g for _, g in DIAL], (None,))):
        for g in games:
            for rule in rules:
                for way, _ in WAYS:
                    for s in T.SEEDS:
                        yield part, g, way, rule, s


def one(job):
    part, g, way, rule, s = job
    est = dict(WAYS)[way]
    if part == "A2":
        return T.run(name_of(g), est, s, first=FIRST, folder="built-runs", points=4)
    return T.run(g, est, s, rule=T.RULE + f"/delay:{left_out(g, est)}" if rule == "delay" else rule or T.RULE)


def table():
    rows = [dict(part=j[0], way=j[2], change=j[3] or "", **r) for j in jobs() for r in one(j)]
    with open(T.RESULTS / "t63-last.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lines = []

    def at(part, game, way, rule=None, budget=10**8):
        mine = [r for s in T.SEEDS for r in one((part, game, way, rule, s))]
        return T.errors(mine, budget)

    def pair(part, name, game, rule=None):
        for budget in T.BUDGETS:
            a, b = ({s: max(e, 2e-12) for s, e in at(part, game, way, rule, budget).items()} for way, _ in WAYS)      # as in V.level: 1e-12 of the range, 2
            low, high = T.band(a, b)
            lines.append(dict(part=part, name=name, change=rule or "", nodes=int(budget), one_path=T.geo(a.values()), every_move=T.geo(b.values()), ratio=T.ratio(a, b), low=low, high=high))
        x = lines[-3:]
        print(f"  {name:34} {rule or '':13} one path {x[2]['one_path']:9.3g}  every move {x[2]['every_move']:9.3g}  ratio at 1e6 {x[0]['ratio']:6.3g}  1e7 {x[1]['ratio']:6.3g}  1e8 {x[2]['ratio']:6.3g} ({x[2]['low']:.3g} to {x[2]['high']:.3g})")
        return x[2]["ratio"]

    print("A1")
    for g in V.A1_GAMES + CONTROLS:
        for rule in (None, "delay"):
            pair("A1", g, g, rule)
        n = [left_out(g, est) for _, est in WAYS]
        print(f"    iterations left out: one path {n[0]}, every move {n[1]}")
    for way, _ in WAYS:
        before, after = ({g: V.level(at("A1", g, way, rule), 2.0) for g in V.A1_GAMES + CONTROLS} for rule in (None, "delay"))
        for g in before:
            low, high = V.redrawn(lambda a, b: T.geo(a.values()) / T.geo(b.values()), before[g], after[g])
            print(f"    {way:5} {g}: falls {T.geo(before[g].values()) / T.geo(after[g].values()):.3g} times ({low:.3g} to {high:.3g})")
        three = [{g: x[g] for g in V.A1_GAMES} for x in (before, after)]
        low, high = V.redrawn(lambda a, b: V.a1(a, b)[1], *three)
        print(f"    {way} in all: {V.a1(*three)} ({low:.3g} to {high:.3g})" + ("   <- A1" if way == "one" else "   (no line)"))
    print("A2")
    ratios = {g: pair("A2", g, g) for g in GAMES}
    print("   ", V.a2(ratios["settled3"], ratios["unsettled3"]), "<- A2")
    for g in GAMES:
        for way, _ in WAYS:
            e = [T.geo(at("A2", g, way, None, b).values()) for b in T.BUDGETS]
            print(f"    {g:11}{way:6} slope 1e6-1e7 {math.log10(e[1] / e[0]):6.2f}, 1e7-1e8 {math.log10(e[2] / e[1]):6.2f}; last strategy exact from {', '.join(settled(g, way, s) for s in T.SEEDS)}")
    print("B1")
    for g in (DICE, LOSS):
        for rule in (None, ONE):
            pair("B1", g, g, rule)
    for way, _ in WAYS:
        four = [V.level(at("B1", g, way, rule), 2.0) for g in (LOSS, DICE) for rule in (None, ONE)]
        low, high = V.redrawn(lambda *x: V.b1(*x)[1], *four)
        falls = [T.geo(four[k].values()) / T.geo(four[k + 1].values()) for k in (0, 2)]
        print(f"    {way}: with the loss {falls[0]:.3g} times, plain {falls[1]:.3g} times: {V.b1(*four)} ({low:.3g} to {high:.3g})" + ("   <- B1" if way == "one" else "   (no line)"))
    print("dial")
    for m, g in DIAL:
        pair("dial", f"loss {m}", g)
    with open(T.RESULTS / "t63-last-table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lines[0], lineterminator="\n")
        w.writeheader()
        w.writerows(lines)


def settled(game, way, seed):
    """First reading from which the last strategy's NashConv stays under 1e-12 of the range (2)"""
    rows = one(("A2", game, way, None, seed))
    k = len(rows)
    while k and float(rows[k - 1]["nash_conv_last"]) < 2e-12:
        k -= 1
    return "never" if k == len(rows) else f"{int(rows[k]['touches']):.2g}"


if __name__ == "__main__":
    T.settle()
    if sys.argv[1] == "run":
        todo, seen = [], set()
        for j in jobs():
            if j[1:] not in seen:
                seen.add(j[1:])
                todo.append(j)
        T.in_parts(todo, one)
        print("all runs done", len(todo))
    else:
        with T.lock():
            table()
