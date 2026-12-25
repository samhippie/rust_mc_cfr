"""Topic 63: the tables and the verdicts -> printed, and results/t63-step1-table.csv / t63-step2-table.csv

    python experiments/t63_tables.py step1
    python experiments/t63_tables.py step2
"""

import csv
import sys

import t63_lib as T
import t63_verdict as V

RANGE = {r["game"]: float(r["payoff_max"]) - float(r["payoff_min"]) for r in csv.DictReader(open(T.RESULTS / "e4-corpus.csv", newline=""))}


def score(name):
    rows = {}
    for r in csv.DictReader(open(T.RESULTS / name, newline="")):
        rows.setdefault(r["game"], {T.OS: [], T.ES: []})[r["estimator"]].append(r)
    out = {}
    for g, two in rows.items():
        for b in T.BUDGETS:
            one, every = (T.errors(two[e], b) for e in (T.OS, T.ES))
            out[g, b] = dict(one=T.geo(one.values()), every=T.geo(every.values()), ratio=T.ratio(one, every), band=T.band(one, every))
    return out


def lines(s, games, label, spans=RANGE):
    out = []
    for g in games:
        r = {b: s[g, b] for b in T.BUDGETS}
        out.append(dict(kind=label, game=g, **{f"ratio_1e{len(str(b)) - 1}": f"{r[b]['ratio']:.3g}" for b in T.BUDGETS}, low_1e8=f"{r[10**8]['band'][0]:.3g}", high_1e8=f"{r[10**8]['band'][1]:.3g}",
                        one_1e8=f"{r[10**8]['one']:.3g}", every_1e8=f"{r[10**8]['every']:.3g}", one_over_range=f"{r[10**8]['one'] / spans[g]:.3g}", every_over_range=f"{r[10**8]['every'] / spans[g]:.3g}",
                        one_1e6=f"{r[10**6]['one']:.3g}", one_1e7=f"{r[10**7]['one']:.3g}", every_1e6=f"{r[10**6]['every']:.3g}", every_1e7=f"{r[10**7]['every']:.3g}"))
    return out


def show(rows, name):
    with open(T.RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    wide = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    for r in [{k: k for k in rows[0]}, *rows]:
        print("  ".join(str(r[k]).ljust(wide[k]) for k in rows[0]))


def step1():
    s, control = score("t63-step1.csv"), [r["control"] for r in csv.DictReader(open(T.RESULTS / "t63-controls.csv", newline=""))]
    assert {g for g, _ in s} == {*T.EIGHT, *control} and len(control) == 8
    show(lines(s, T.EIGHT, "fails") + lines(s, control, "control"), "t63-step1-table.csv")
    print("P1:", V.p1({g: s[g, 10**8]["ratio"] for g in T.EIGHT}, {g: s[g, 10**8]["ratio"] for g in control}))


def spans(name):
    """The payoff range of a variant (`lab info`, results/t63-variants-info.csv)"""
    rows = csv.DictReader(open(T.RESULTS / "t63-variants-info.csv", newline=""), skipinitialspace=True)
    return next(float(r["payoff_max"]) - float(r["payoff_min"]) for r in rows if r["game"] == name)


def step2():
    s, var = score("t63-step2.csv"), list(csv.DictReader(open(T.RESULTS / "t63-variants.csv", newline="")))
    first = {r["game"]: r for r in csv.DictReader(open(T.RESULTS / "t63-step1-table.csv", newline=""))}
    s1 = score("t63-step1.csv")
    names = list(dict.fromkeys(r["game"] for r in var))
    show(lines(s, names, "variant", {g: spans(g) for g in names}), "t63-step2-table.csv")
    print()
    pairs = {}
    for r in var:
        a, b = s1[r["of"], 10**8]["ratio"], s[r["game"], 10**8]["ratio"]
        print(f"{r['of']:45} without {r['without']:20} {a:6.3g} -> {b:6.3g}   falls {a / b:6.3g} times")
        if r["without"].startswith("mistake"):
            pairs[r["of"]] = (a, b)
    assert all(float(first[g]["ratio_1e8"]) > V.P1_LINE for g in pairs)
    print("P2:", V.p2(pairs), {g: f"{a / b:.3g}" for g, (a, b) in pairs.items()})


if __name__ == "__main__":
    if sys.argv[1:] == ["step1"]:
        step1()
    elif sys.argv[1:] == ["step2"]:
        step2()
    else:
        sys.exit(__doc__)
