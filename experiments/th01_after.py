"""Topic T1, weak holds: what is looked at after the lines have been read. No line hangs on it. Written while the deciding runs were
waiting or going and before any of their numbers was seen, tried on the look half.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 60 -- $PY experiments/th01_after.py test         # or look

WHO CARRIES IT  the lines once more without each family, and for small and large trees apart
OTHER MEASURES  lines 5 and 9 at errors of 1e-5 and 1e-7, and with the better of average and present play, which is what one would take
THE CURVE       a rival that the plan forgot: go on as the error's curve went so far. By a power of the passes or exponentially, from the
                last factor 2, 4 or 10 of passes before T0
MORE TRAITS     a rival with everything that is cheap to know at T0, fitted on the other trees of the very same cases: family, dose, T0, error,
                nodes, free directions, and the curve's two forecasts
THE EDGE        how late a run comes, by the largest h that the forecast sees on its way
WHOM UC HELPS   is it that UC is faster on slow games in general? Restless and calm ones by how long half prediction takes
A TOOL?         total passes of simple rules of thumb, with and without the forecast, and what a forecast costs in passes of the run
THE SLOW ONES   every slow game as it is, with its kind of wait
All on fresh trees. Words as in th01_read.py.
"""

import math
import sys
import warnings

import numpy as np
import pandas as pd

import th01_read as T
import th01_run as R
import th_pool as P

LAST, FAMILIES = T.LAST, ("duel", "goofspiel", "leduc", "liars-dice", "signal")
capped = lambda v: np.minimum(v, 2 * LAST)
mean = lambda v: math.exp(np.log(np.asarray(v, float)).mean()) if len(v) else math.nan


def who(d):
    lines = {"1": T.foretold, "3": T.restless, "5": T.cause, "6": T.natural, "8": T.slow, "9": T.whom_uc_helps}
    parts = {f"without {f}": d[d.family != f] for f in FAMILIES} | {"up to 2,600 nodes": d[d.nodes <= 2600], "over 2,600 nodes": d[d.nodes > 2600]}
    for k, line in lines.items():
        for name, e in parts.items():
            try:
                say, numbers = line(e)
            except (ValueError, ZeroDivisionError, IndexError, np.linalg.LinAlgError) as problem:
                say, numbers = "-", f"too few cases ({problem})"
            print(f"  line {k}, {name}: {say}. {numbers}")


def measures(d, came):
    both = d.copy()
    for r, name in (("RSHALF", "RSHALF6"), ("UC", "UC6"), ("half prediction", "came6")):
        both[name] = [min(T.when(rules[r], 1e-6, 1), T.when(rules[r], 1e-6, 2)) if r in rules else math.nan
                      for rules in (came[f"{q.tree} {q.dose:g}"]["rules"] for q in d.itertuples())]
    other = {f"error 1e-{k}": d.assign(RSHALF6=d[f"RSHALF{k}"], UC6=d[f"UC{k}"], came6=d[f"came{k}"]) for k in (5, 7)}
    for name, e in ({"as planned": d} | other | {"better of average and present play": both}).items():
        print(f"  {name}: noise costs RSHALF, {T.cause(e)[1]}")
        print(f"  {name}: noise costs UC, {T.cause(e, 'UC')[1]}")
        print(f"  {name}: {T.whom_uc_helps(e)[1]}")


def curve(came, r, line, back, form):
    """The pass at which the error gets to the line if it goes on as from pass T0 / back to T0"""
    at, _, e = map(np.array, came[f"{r.tree} {r.dose:g}"]["rules"]["half prediction"])
    if len(at) < 3:
        return float(r.T0)
    k = (at <= max(r.T0, at[1])) & (at >= r.T0 / back)
    k = k if k.sum() > 1 else np.arange(len(at)) < 3
    slope = np.polyfit(np.log(at[k]) if form == "power" else at[k].astype(float), np.log(np.maximum(e[k], 1e-300)), 1)[0]
    need = math.log(max(r.error, 1e-300) / line)
    return math.inf if slope >= 0 else r.T0 * math.exp(min(need / -slope, 50)) if form == "power" else r.T0 + need / -slope


def rivals(d, came):
    names = [(form, back) for form in ("power", "exponential") for back in (2, 4, 10)]
    for form, back in names:
        d[f"{form}{back}"] = [curve(came, r, 1e-6, back, form) for r in d.itertuples()]
    for what, q in (("noise", T.noisy(d, 6)), ("own payoffs", T.own(d))):
        print(f"{what}, {len(q)} asked cases; the forecast's typical miss {T.times(T.band(q, T.miss(q.told6, q.came6), 'median'))}")
        for form, back in names:
            v = f"{form}{back}"
            print(f"  {form}, last factor {back}: typical miss {T.times(T.band(q, T.miss(q[v], q.came6), 'median'))}, the forecast is closer in {T.percent(T.band(q, T.closer(q, 6, lambda q: q[v])))}")
        A = np.c_[tuple(q.family == f for f in FAMILIES if (q.family == f).any()) + (np.log(1 / np.maximum(q.dose, 1e-9)), np.log(q["T0"]), np.log(np.minimum(q.error, 1)),
                  np.log(q.nodes), np.log1p(q.free)) + tuple(np.log(np.minimum(q[v], LAST)) for v in ("power4", "exponential4"))].astype(float)
        y, tree = np.log(np.maximum(np.minimum(q.came6, LAST) - q["T0"], 1)), q.tree.values
        said = np.zeros(len(q))
        for t in np.unique(tree):
            here = tree == t
            said[here] = A[here] @ np.linalg.lstsq(A[~here], y[~here], rcond=None)[0]
        q = q.assign(traits=q["T0"] + np.exp(np.minimum(said, 50)))
        print(f"  all cheap traits, fitted on the other trees: typical miss {T.times(T.band(q, T.miss(q.traits, q.came6), 'median'))}, the forecast is closer in {T.percent(T.band(q, T.closer(q, 6, lambda q: q.traits)))}")


def edge(d):
    q = pd.concat([T.noisy(d, 6), T.own(d)])
    q = q[q.failed == ""]
    ratio = np.minimum(q.came6, LAST) / np.minimum(T.never(q.told6), LAST)
    for low, high in ((-1, 0.5), (0.5, 0.8), (0.8, 1), (1, 1.25), (1.25, 1.6), (1.6, 99)):
        k = (q.high > low) & (q.high <= high)
        if k.any():
            v = ratio[k]
            print(f"  largest h {max(low, 0):g} to {high:g}: {k.sum()} cases, {q[k].tree.nunique()} trees; came over told: quarters {v.quantile(.25):.2f}, {v.median():.2f}, {v.quantile(.75):.2f}; "
                  f"told too early by more than 1.5 times {(v > 1.5).mean():.0%}, too late {(v < 1 / 1.5).mean():.0%}")


def uc(d):
    own = T.own(d)
    for name, q in (("own payoffs", own), ("noise 1e-3 and independent payoffs", d[d.dose.isin((1e-3, R.FRESH)) & (d.error > 1e-6) & (d.failed == "") & d.high.notna()])):
        for kind, k in (("calm", q.high <= 1), ("restless", q.high > 1)):
            for low, high in ((0, 300), (300, 1000), (1000, math.inf)):
                w = q[k & (q.came6 >= low) & (q.came6 < high if high < math.inf else True)]
                if len(w):
                    a, b = (np.log(capped(w[r]) / capped(w.UC6)) for r in ("RSHALF6", "came6"))
                    print(f"  {name}, {kind}, half prediction takes {low} to {high}: {len(w)} games; over UC's passes: RSHALF {math.exp(a.median()):.2f} (quarters {math.exp(a.quantile(.25)):.2f}, "
                          f"{math.exp(a.quantile(.75)):.2f}), half prediction {math.exp(b.median()):.2f}")
    r = np.log(capped(own.RSHALF6) / capped(own.UC6))
    print("  own payoffs, link of `largest h` with RSHALF over UC, without family and the passes of half prediction:", T.plain(T.link_band(own, r, own.high, [capped(own.came6)])))


def tool(d, told, came):
    for name, q in (("own payoffs", T.own(d)), ("noise 1e-3 where somebody is free", d[(d.dose == 1e-3) & (d.free > 0) & (d.error > 1e-6) & (d.failed == "") & d.high.notna()])):
        r, u, h, wild = capped(q.RSHALF6), capped(q.UC6), capped(q.came6), q.high > 1
        rules = {"always RSHALF": r, "always UC": u, "always half prediction": h, "UC if restless, else RSHALF": np.where(wild, u, r), "UC if restless, else half prediction": np.where(wild, u, h),
                 "UC if restless or told over 1,000, else half prediction": np.where(wild | (q.told6 > 1000), u, h), "the best of the three, known afterwards": np.minimum(np.minimum(r, u), h)}
        print(f"  {name}, {len(q)} games, passes to 1e-6 over those of UC (geometric mean), and the sum:")
        for rule, v in rules.items():
            print(f"    {rule}: {mean(v / u):.2f}, {np.sum(v):,.0f}")
    price = []
    for r in d[d.dose.isin((1e-2, 1e-4, 1e-5)) & d.high.notna()].itertuples():
        a, c = told[f"{r.tree} {r.dose:g}"], came[f"{r.tree} {r.dose:g}"]
        passes = c["rules"]["half prediction"][0][-1]
        if passes >= 10_000:                                     # else the program's start is most of its time
            price.append(a["seconds"] * passes / c["seconds"])
    if price:
        print(f"  a forecast (Python, with the passes to T0) takes as long as {np.median(price):,.0f} passes of the lab's program (quarters {np.quantile(price, .25):,.0f}, {np.quantile(price, .75):,.0f}; {len(price)} runs of 10,000 passes or more)")


def slow(d):
    q = T.own(d)
    q = q[q.came6 >= 1000].sort_values("came6")
    q = q.assign(came=q.came6, told=T.never(q.told6))[["tree", "nodes", "kind", "T0", "high", "slowest", "told", "came", "RSHALF6", "UC6", "rotations", "spread", "least_loss", "least_share"]]
    print(q.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def main(half):
    d = T.cases(half)
    told, came = (P.Lines(R.HOME / f"{k}-{half}.jsonl") for k in ("told", "came"))
    d = d[d.fresh].copy()
    for title, f, more in (("WHO CARRIES IT", who, ()), ("OTHER MEASURES", measures, (came,)), ("THE CURVE, MORE TRAITS", rivals, (came,)), ("THE EDGE", edge, ()), ("WHOM UC HELPS", uc, ()), ("A TOOL?", tool, (told, came)), ("THE SLOW ONES", slow, ())):
        print(f"\n{title}")
        f(d, *more)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:] not in (["look"], ["test"]):
        sys.exit(__doc__)
    main(sys.argv[1])
