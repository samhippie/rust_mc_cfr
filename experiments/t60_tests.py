"""Topic 60, part C: tests of the measure, the band, the control and the lines on made-up numbers. Run by `t60_measure.py test`"""

import math

import numpy as np
import pandas as pd

import t60_core as C
import t60_measure as M

FAMILIES = ("signal", "duel", "leduc")


def made(rng, share, n=20, size=1.0, noise=0.0, shape=None, levels=None):
    """Two errors with a common part (weight SHARE of 1) beside a bent size effect of its own in each family. LEVELS: families whose games come in so many sizes only"""
    rows = []
    for k, f in enumerate(FAMILIES):
        z = rng.uniform(math.log(300), math.log(20_000), n)
        if levels and f in levels:
            z = rng.choice(rng.uniform(math.log(300), math.log(20_000), levels[f]), n)
        u = (z - z.mean()) / 1.2
        bent = size * [u, u ** 2, u ** 3 / 2 - u][k if shape is None else shape]
        w = share if not isinstance(share, dict) else share[f]
        common = rng.normal(size=n)
        a, b = (bent + 2 * k + math.sqrt(w) * common + math.sqrt(1 - w) * rng.normal(size=n) + noise * rng.normal(size=n) for _ in range(2))
        rows += [dict(game=f"{f}:{i}", family=f, nodes=math.exp(z[i]), a=a[i], b=b[i], common=common[i]) for i in range(n)]
    return pd.DataFrame(rows)


def written_out(d, a, b, more=None, power=1, curve=3):
    """The measure as one regression with all columns, by pandas' ranks and lstsq"""
    r = {k: d[k].rank().to_numpy() for k in (a, b, *([more] if more else []))}
    s = np.log(d.nodes).rank().to_numpy() / len(d)
    X = []
    for f in d.family.unique():
        m = (d.family == f).to_numpy().astype(float)
        X += [m * s ** k for k in range(curve + 1)] + ([m * (r[more] / len(d)) ** k for k in range(1, power + 1)] if more else [])
    X = np.column_stack(X)
    e = [r[k] - X @ np.linalg.lstsq(X, r[k], rcond=1e-13)[0] for k in (a, b)]
    return float(np.corrcoef(*e)[0, 1])


def main():
    ok, said = [], []

    def check(name, *what):
        for k, w in enumerate(what):
            ok.append(bool(w))
            if not w:
                said.append(f"  FAIL {name}, part {k + 1}")

    near = lambda x, y, by=1e-8: abs(x - y) < by                            # noqa: E731
    quick = lambda d, a="a", b="b", **k: M.number(d, a, b, n=0, swaps=0, **k)["r"]                        # noqa: E731
    rng = np.random.default_rng(1)
    d = made(rng, 0.5)
    d["tied"], d["third"] = d.b.round(0), d.common + 0.5 * rng.normal(size=60)
    e = made(rng, 0.5, levels=dict(leduc=5))                                # Leduc's sizes come in five steps, as in the real games
    check("written out", near(quick(d), written_out(d, "a", "b")), near(quick(d, "a", "tied"), written_out(d, "a", "tied")), near(quick(e), written_out(e, "a", "b"), 1e-6), near(quick(d, curve=2), written_out(d, "a", "b", curve=2)),
          near(quick(d, more="third"), written_out(d, "a", "b", "third")), near(quick(d, more="third", power=3), written_out(d, "a", "b", "third", 3), 1e-7))
    i = M.redrawn(d.family.to_numpy(), 5)
    c = {k: d[k].to_numpy()[i] for k in ("a", "b", "third")}
    s = np.log(d.nodes.to_numpy())[i]
    for r in range(5):
        x = d.iloc[i[r]].reset_index(drop=True)
        check("a redrawing", near(M.corr(c["a"], c["b"], s, d.family.to_numpy())[r], written_out(x, "a", "b"), 1e-6), near(M.corr(c["a"], c["b"], s, d.family.to_numpy(), c["third"])[r], written_out(x, "a", "b", "third"), 1e-6), (x.family == d.family).all())
    check("anew", M.number(d, "a", "b", n=500, swaps=100) == M.number(d, "a", "b", n=500, swaps=100))
    # only the order counts
    check("order", near(quick(d.assign(same=np.exp(d.a)), "a", "same"), 1), near(quick(d.assign(turned=-d.a), "a", "turned"), -1), near(quick(d.assign(y=np.exp(3 * d.b))), quick(d)), near(quick(d.assign(nodes=d.nodes ** 2)), quick(d)))
    q = d.assign(b=d.b.where(d.index != 7))
    check("a game without a number", M.number(q, "a", "b", n=50, swaps=50)["games"] == 59)
    # size alone makes a strong link, and the curve takes it out where a straight line can't
    many = [made(np.random.default_rng(k), 0.0, size=2.0) for k in range(150)]
    plain, curve, straight = np.mean([x.a.corr(x.b, method="spearman") for x in many]), np.mean([quick(x) for x in many]), np.mean([quick(x, curve=1) for x in many])
    said.append(f"  size alone, 150 topics: plain rank correlation {plain:+.2f}, after a line {straight:+.2f}, after the curve {curve:+.2f}")
    check("size alone", plain > 0.6, straight > 0.2, abs(curve) < 0.12)
    # planted links: the band covers the truth about nine times in ten, and each line is found from its side
    for share, wanted in ((0.0, "against"), (0.3, "between"), (0.75, "holds")):
        truth = quick(made(np.random.default_rng(99), share, 4000, levels=dict(leduc=5)))
        r = [M.number(made(np.random.default_rng(1000 + k), share, levels=dict(leduc=5)), "a", "b", n=400, swaps=100) for k in range(200)]
        hit, v = sum(x["low"] <= truth <= x["high"] for x in r), pd.Series([M.verdict(x) for x in r]).value_counts().to_dict()
        said.append(f"  common part {share}: truth {truth:+.3f}, mean of 200 topics {np.mean([x['r'] for x in r]):+.3f}, spread {np.std([x['r'] for x in r]):.3f}, the band covers it in {hit} of 200, "
                    f"control {np.mean([x['control'] for x in r]):+.3f}; {v}")
        check(f"planted {share}", near(truth, np.mean([x["r"] for x in r]), 0.08), 155 <= hit <= 197, max(v, key=v.get) == wanted or share == 0.3, -0.15 < np.mean([x["control"] for x in r]) < 0.05, v.get("holds", 0) < 20 if share == 0 else True, v.get("against", 0) < 5 if share == 0.75 else True)
    # the lines at their edges
    x = lambda r, low: dict(r=r, low=low)                                   # noqa: E731
    check("lines", M.verdict(x(0.35, 0.001)) == "holds", M.verdict(x(0.35, 0.0)) == "between", M.verdict(x(0.3499, 0.2)) == "between", M.verdict(x(0.9, -0.01)) == "between", M.verdict(x(0.15, 0.01)) == "against", M.verdict(x(0.1501, -0.2)) == "between",
          M.verdict(x(-0.8, -0.9)) == "against")
    # the control: always another game, of the same family and the same five; a size effect that is left in shows
    f, z = d.family.to_numpy(), np.log(d.nodes.to_numpy())
    j, place = M.swapped(z, f, 300), np.empty(60, int)
    for g in FAMILIES:
        i = np.nonzero(f == g)[0]
        place[i[np.argsort(z[i])]] = np.arange(20) // 5
    check("swaps", (np.sort(j, 1) == np.arange(60)).all(), (f[j] == f).all(), (place[j] == place).all(), (j != np.arange(60)).all(), len(np.unique(j, axis=0)) > 250)
    seven = M.swapped(np.arange(7.0), np.array(["x"] * 7), 50)
    check("a small family", (seven != np.arange(7)).all(), (np.sort(seven, 1) == np.arange(7)).all())
    big = made(np.random.default_rng(5), 0.0, 200, size=3.0)
    c0, c3 = M.number(big, "a", "b", curve=0, n=0, swaps=200), M.number(big, "a", "b", n=0, swaps=200)
    said.append(f"  a strong size effect and no link: control without a curve {c0['control']:+.2f}, with it {c3['control']:+.2f}")
    check("control", c0["control"] > 0.5, abs(c3["control"]) < 0.1)
    tie = made(np.random.default_rng(6), 1.0, 200, size=0.0)
    t = M.number(tie, "a", "b", n=0, swaps=400)
    said.append(f"  full link, no size effect, 200 games a family: control {t['control']:+.3f}")
    check("control with a full link", abs(t["control"]) < 0.06)
    # something else taken out: a link that runs through it goes, another one stays
    rng = np.random.default_rng(7)
    w = made(rng, 0.0, 300)
    m, own = rng.normal(size=900), rng.normal(size=900)
    w["m"], w["p"], w["q"], w["q2"] = m, m + rng.normal(size=900), m + rng.normal(size=900), m + own
    w["p2"] = m + own + rng.normal(size=900)
    r = [quick(w, "p", "q"), quick(w, "p", "q", more="m"), quick(w, "p", "q", more="m", power=3), quick(w, "p2", "q2"), quick(w, "p2", "q2", more="m")]
    said.append(f"  a link through a third quantity: {r[0]:+.2f}, with it taken out {r[1]:+.2f} (line), {r[2]:+.2f} (curve); a link beside it: {r[3]:+.2f}, then {r[4]:+.2f}")
    check("taken out", r[0] > 0.4, abs(r[1]) < 0.12, abs(r[2]) < 0.12, r[4] > 0.5)
    # from files to columns
    import t60_tables
    ok_tables = t60_tables.test()
    check("tables", *ok_tables)
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)} checks on made-up numbers")
    print("\n".join(said))
    return all(ok)


if __name__ == "__main__":
    C.settle()
    main()
