"""Topic T1, weak holds: what the runs of th01_run.py and th01_orders.py say by the lines of topics/theory/batch-01/T1.md.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 60 -- $PY experiments/th01_read.py test          # or look

It prints each line of the plan with its numbers and its answer, for the fresh trees and beside it for all, then the block without
lines, and writes the cases to results/th01-cases-HALF.csv.gz.

WORDS. Case: a tree at one dose. ASKED: those whose error is still above the line in question at pass T0, when the forecast is made.
Came: the pass at which the error of the current play is first at the line (between two looks of the program, 25 a power of ten: the
middle on a log scale). Never: not by pass 100,000, on either side. MISS: told over came or came over told, whichever is above 1. Told
and came both never: 1. Only one of them never: counted as larger than any other. CALM: the forecast itself says that no rotation gets
over the edge on the way (th_slow.Course.high <= 1); RESTLESS: one does. Shares and medians go tree by tree: each tree weighs the same, however
many doses it is asked at. Bands: 98%, over trees (dice and Goofspiel: over base trees).
FAILED: the forecast's program gave up (th01_run.tell). Such a case is listed and counts as a miss larger than any other in lines 1, 4 and
6, there with the rank farthest from where it came. It is neither calm nor restless, so the other lines leave it out.
RIVALS, with constants from the look half's 119 asked cases with noise (`fit`): `one constant` says that the wait after T0 is WAIT / dose;
`fitted` says ln(wait) = a (one for each family) + b ln(1 / dose) + c ln(T0), by least squares, with a wait of 100,000 for never.
KIND of a wait, told from T0 alone: restless; else last turn, if the slowest rotation at the end at least doubles what the slide takes;
else slide, if it takes at least as long again as the run took to T0; else short.
"""

import math
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import th01_run as R
import th_pool as P

LAST = R.PASSES
WAIT = 0.66
FITTED = dict(a={"duel": 4.03, "goofspiel": 0.94, "leduc": 1.71, "liars-dice": 4.63, "signal": 3.77}, b=0.37, c=0.15)
DRAWS = 2000
rng = np.random.default_rng(929_001)


# ------------------------------------------------------------------------------------------------ the cases


def when(run, line, which=2):
    at, e = np.array(run[0], float), np.array(run[which])
    k = np.flatnonzero(e <= line)
    return math.inf if not len(k) else at[0] if k[0] == 0 else math.sqrt(at[k[0]] * at[k[0] - 1])


def highest(a):
    """th_slow.Course.high from what the forecast wrote down"""
    return max(h for c, h in zip(a["clock"], a["highs"]) if c >= min(10.0, a["clock"][-1])) if "clock" in a else math.nan


def cases(half):
    """One row a case"""
    t, told, came, out = P.table(), P.Lines(R.HOME / f"told-{half}.jsonl"), P.Lines(R.HOME / f"came-{half}.jsonl"), []
    for key, c in came.items():
        tree, dose = key.split()
        a, row, own = told[key], t.loc[tree], c["rules"]["half prediction"]
        out.append(dict(tree=tree, dose=float(dose), family=row.family, base=row.base if row.family in ("liars-dice", "goofspiel") else tree,
                        nodes=row.nodes, free=int(row.free_path0 + row.free_path1), rotations=row.rotations, spread=row.spread, least_loss=row.least_loss, least_share=row.least_share,
                        fresh=bool(pd.isna(row.used_twin) and not (row.family == "signal" and pd.notna(row.pool_twins))),
                        T0=a["T0"], error=a["error"], failed=a.get("failed", ""), high=highest(a), settled=a.get("settled", np.nan),
                        turns=len(a.get("last", [])), slowest=a["last"][-1] if a.get("last") else np.nan,
                        **{f"{w}{k}": a[w][i] if w in a else np.nan for w in ("told", "slide") for i, k in enumerate((5, 6, 7))},
                        **{f"came{k}": when(own, 10.0 ** -k) for k in (5, 6, 7)}, average6=when(own, 1e-6, 1),
                        **{f"{r}{k}": when(c["rules"][r], 10.0 ** -k) if r in c["rules"] else np.nan for r in ("RSHALF", "UC") for k in (5, 6, 7)}))
    d = pd.DataFrame(out)
    d["kind"] = np.where(d.failed != "", "failed", np.where(d.high > 1, "restless", np.where(d.told6 > 2 * d.slide6, "last turn", np.where(d.told6 > 2 * d["T0"], "slide", "short"))))
    return d


# ------------------------------------------------------------------------------------------------ measures


def never(v):
    return np.where(v > LAST, np.inf, v)


def miss(told, came):
    """ln of the miss. inf: one of them never, or nothing told"""
    told, came = never(told), never(came)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(told), np.inf, np.where(np.isinf(told) & np.isinf(came), 0.0, abs(np.log(told) - np.log(came))))


def one_constant(d):
    return d["T0"] + WAIT / d.dose


def fitted(d, by=None):
    by = by or FITTED
    return d["T0"] + np.exp(d.family.map(by["a"]).astype(float) + by["b"] * np.log(1 / d.dose) + by["c"] * np.log(d["T0"]))


def fit(q):
    """(WAIT, FITTED) for the cases q, error 1e-6. The numbers at the top: fit(noisy(cases("look"), 6))"""
    wait, names = np.maximum(np.minimum(q.came6, LAST) - q["T0"], 1), sorted(q.family.unique())
    A = np.c_[np.array([q.family == f for f in names]).T, np.log(1 / q.dose), np.log(q["T0"])].astype(float)
    b = np.linalg.lstsq(A, np.log(wait), rcond=None)[0].round(2).tolist()
    return round(float(np.median(wait * q.dose)), 2), dict(a=dict(zip(names, b)), b=b[-2], c=b[-1])


def closer(d, k, rival):
    """1: the forecast's miss is the smaller one, 0: the rival's, or nothing told, 1/2: the same. Never counts as LAST here"""
    f = lambda told: abs(np.log(np.minimum(told, LAST)) - np.log(np.minimum(d[f"came{k}"], LAST)))
    a, b = f(d[f"told{k}"]), f(rival(d))
    return np.where(abs(a - b) < 1e-9, 0.5, a < b)


def middle(v, w):
    i = np.argsort(v, kind="stable")
    c = np.cumsum(w[i])
    return v[i][np.searchsorted(c, c[-1] / 2)]


def band(d, value, how="share"):
    """(value, low, high): the mean or "median" of `value` over the cases d, each tree with weight 1 in all"""
    if not len(d):
        return math.nan, math.nan, math.nan
    v, w = np.asarray(value, float), 1 / d.groupby("tree").tree.transform("size").values
    names, group = np.unique(d.base.values, return_inverse=True)
    f = (lambda w: (v * w).sum() / w.sum()) if how == "share" else (lambda w: middle(v, w))
    many = [f(w * np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[group] + 1e-300) for _ in range(DRAWS)]
    return f(w), *np.quantile(many, [0.01, 0.99], method="nearest")


def link(y, x, out, family):
    """The correlation of the ranks of y and x once family and the ranks of `out` are taken from both"""
    A = np.c_[tuple([family == f for f in np.unique(family)] + [rankdata(o) for o in out])].astype(float)
    r = [rankdata(v) - A @ np.linalg.lstsq(A, rankdata(v), rcond=None)[0] for v in (y, x)]
    size = math.sqrt((r[0] ** 2).sum() * (r[1] ** 2).sum())
    return (r[0] * r[1]).sum() / size if size > 1e-9 else 0.0


def link_band(d, y, x, out):
    cells = [np.asarray(v, float) for v in (y, x, *out)]
    names, group = np.unique(d.base.values, return_inverse=True)
    members = [np.flatnonzero(group == g) for g in range(len(names))]
    f = lambda j: link(cells[0][j], cells[1][j], [c[j] for c in cells[2:]], d.family.values[j])
    many = [f(np.concatenate([members[g] for g in rng.integers(0, len(names), len(names))])) for _ in range(DRAWS // 4)]
    return f(np.arange(len(d))), *np.quantile(many, [0.01, 0.99])


percent = lambda b: f"{b[0]:.0%} [{b[1]:.0%}, {b[2]:.0%}]"
times = lambda b: "{} [{}, {}]".format(*("never" if np.isinf(v) else f"{math.exp(v):.2f}" for v in b))
plain = lambda b: f"{b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]"


# ------------------------------------------------------------------------------------------------ the lines. Each returns (yes, no or between, numbers)


def answer(yes, no):
    return "YES" if yes else "NO" if no else "BETWEEN"


def noisy(d, k):
    return d[(d.free > 0) & (d.dose > 0) & (d.high.notna() | (d.failed != "")) & (d.error > 10.0 ** -k)]


def foretold(d, k=6):
    q = noisy(d, k)
    m, c, one = band(q, miss(q[f"told{k}"], q[f"came{k}"]), "median"), band(q, closer(q, k, fitted)), band(q, closer(q, k, one_constant))
    r = band(q, miss(fitted(q), q[f"came{k}"]), "median")
    return answer(m[0] <= math.log(1.5) and c[0] >= 2 / 3 and c[1] > 0.5, c[0] < 0.5 or m[0] > math.log(3)), \
        f"typical miss {times(m)}; closer than `fitted` {percent(c)}, than `one constant` {percent(one)}; typical miss of `fitted` {times(r)}; {len(q)} cases, {q.tree.nunique()} trees, never came {np.isinf(q[f'came{k}']).mean():.0%}, never told {(q[f'told{k}'] > LAST).mean():.0%}, failed {(q.failed != '').sum()}"


def calm(d):
    q = noisy(d, 6)
    q = q[q.high <= 1]
    x = miss(q.told6, q.came6)
    m, s = band(q, x, "median"), band(q, x <= math.log(1.5))
    return answer(m[0] <= math.log(1.25) and s[0] >= 0.75 and s[1] > 0.6, s[0] < 0.6), f"typical miss {times(m)}; within 1.5 times {percent(s)}; {len(q)} cases, {q.tree.nunique()} trees"


def restless(d):
    q = noisy(d, 6)
    q = q[q.high > 1]
    early, late = band(q, never(q.told6) < never(q.came6) / 1.5), band(q, never(q.told6) > never(q.came6) * 1.5)
    return answer(early[0] >= 1 / 3 and late[0] <= 0.1, early[0] < 0.2 or late[0] > 0.2), \
        f"told too early by more than 1.5 times {percent(early)}, too late {percent(late)}; typical miss {times(band(q, miss(q.told6, q.came6), 'median'))}; {len(q)} cases, {q.tree.nunique()} trees"


def cause(d, rule="RSHALF"):
    """Noise of 1e-3 over own payoffs"""
    a, b = d[d.dose == 0].set_index("tree"), d[d.dose == 1e-3].set_index("tree")
    j = a.index.intersection(b.index)
    a, b = a.loc[j].reset_index(), b.loc[j].reset_index()
    r = np.log(np.minimum(b[f"{rule}6"], 2 * LAST) / np.minimum(a[f"{rule}6"], 2 * LAST))
    f, o = band(b[b.free > 0], r[b.free > 0], "median"), band(b[b.free == 0], r[b.free == 0], "median")
    return answer(f[0] >= math.log(2) and f[1] > math.log(1.5) and math.log(0.7) <= o[0] <= math.log(1.4), f[0] < math.log(1.4) or o[0] > math.log(2)), \
        f"somebody free {times(f)} times as long ({(b.free > 0).sum()} trees, never {np.isinf(b[f'{rule}6'][b.free > 0]).mean():.0%} with noise, {np.isinf(a[f'{rule}6'][a.free > 0]).mean():.0%} without), nobody free {times(o)} ({(b.free == 0).sum()} trees)"


def own(d, failed=False):
    """Own payoffs, asked, with a rotation in the solution or not"""
    return d[(d.dose == 0) & (d.high.notna() | failed & (d.failed != "")) & (d.error > 1e-6)]


def natural(d):
    q = own(d, failed=True)
    came, told = np.minimum(q.came6, 2 * LAST), np.minimum(never(q.told6), 2 * LAST)
    told = np.where(q.failed != "", np.where(came > np.median(came), 0, 3 * LAST), told)
    a = link_band(q, came, told, [q["T0"], q.spread.fillna(0)])
    m, s = band(q, miss(q.told6, q.came6), "median"), band(q, miss(q.told6, q.came6) <= math.log(1.5))
    return answer(a[0] >= 0.2 and a[1] > 0, a[0] < 0.05), f"link of told and came, without family, T0 and spread: {plain(a)}; typical miss {times(m)}, within 1.5 times {percent(s)}; {len(q)} games, failed {(q.failed != '').sum()}"


def spread(d):
    q = own(d)
    q = q[q.rotations > 0]
    came, told = np.minimum(q.came6, 2 * LAST), np.minimum(never(q.told6), 2 * LAST)
    a, b = link_band(q, came, q.spread, [q["T0"], told]), link_band(q, came, q.spread, [q["T0"]])
    return answer(abs(a[0]) <= 0.2, a[0] >= 0.3), f"link of spread and came, without family and T0 {plain(b)}, without the forecast, too {plain(a)}; {len(q)} games with a rotation"


def slow(d):
    q = own(d)
    q = q[q.came6 >= 1000]
    a = {k: band(q, q.kind == k) for k in ("restless", "last turn", "slide", "short")}
    return answer(a["slide"][0] < 1 / 3 and a["restless"][0] >= 1 / 3 and a["restless"][0] > a["slide"][0], a["slide"][0] >= 1 / 2 or a["restless"][0] < 0.2), \
        ", ".join(f"{k} {percent(v)}" for k, v in a.items()) + f"; {len(q)} games that take 1,000 passes or more"


def whom_uc_helps(d):
    q = own(d)
    r = np.log(np.minimum(q.RSHALF6, 2 * LAST) / np.minimum(q.UC6, 2 * LAST))
    a, b = band(q[q.high > 1], r[q.high > 1], "median"), band(q[q.high <= 1], r[q.high <= 1], "median")
    return answer(a[0] >= math.log(1.3) and a[1] > 0 and abs(b[0]) <= math.log(1.25), a[0] < math.log(1.1)), \
        f"RSHALF over UC, passes to 1e-6: restless {times(a)} ({(q.high > 1).sum()} games), calm {times(b)} ({(q.high <= 1).sum()} games)"


LINES = [("1  MAIN: foretold, noise, error 1e-6", foretold), ("2  calm cases", calm), ("3  restless cases: a lower bound", restless),
         ("4  as 1, error 1e-7", lambda d: foretold(d, 7)), ("5  cause: noise 1e-3 makes RSHALF slower where somebody is free, only there", cause),
         ("6  own payoffs: the forecast says which games are slow", natural), ("7  own payoffs: spread adds nothing to it", spread),
         ("8  own payoffs: what the slow games wait for", slow), ("9  own payoffs: whom UC helps", whom_uc_helps)]


# ------------------------------------------------------------------------------------------------ without lines


def beside(d):
    q = noisy(d, 6)
    print("\nWITHOUT LINES\nkinds of wait by dose, asked cases with noise, one row a dose:")
    print(pd.crosstab(q.dose, q.kind).to_string())
    for dose in R.DOSES[1:]:
        w = q[q.dose == dose]
        print(f"dose {dose:g}: typical miss {times(band(w, miss(w.told6, w.came6), 'median'))}, closer than `fitted` {percent(band(w, closer(w, 6, fitted)))}")
    best = fit(q)[1]
    print(f"against `fitted` with constants from these very cases, its best case: closer {percent(band(q, closer(q, 6, lambda d: fitted(d, best))))}, its typical miss {times(band(q, miss(fitted(q, best), q.came6), 'median'))}")
    for family, w in q.groupby("family"):
        print(f"{family}: typical miss {times(band(w, miss(w.told6, w.came6), 'median'))}, calm {(w.high <= 1).mean():.0%} of {len(w)}")
    w = q[(q.kind == "slide") & (q.dose == 1e-3)]
    print(f"slides at dose 1e-3 ({len(w)}): RSHALF takes {times(band(w, np.log(np.minimum(w.RSHALF6, 2 * LAST) / np.minimum(w.came6, 2 * LAST)), 'median'))} times the passes of half "
          f"prediction without restarts, UC {times(band(w, np.log(np.minimum(w.UC6, 2 * LAST) / np.minimum(w.came6, 2 * LAST)), 'median'))}")
    w = d[(d.free > 0) & (d.dose > 0) & d.high.notna()]
    print(f"noise adds rotations: more at the foretold end than in the tree's own solution in {(w.turns > w.rotations).mean():.0%} of {len(w)} cases")
    for name, rule in (("cause, by UC", "UC"), ("cause, by half prediction", "came")):
        print(f"{name}: {cause(d, rule)[1]}")
    w = d[(d.dose == R.FRESH) & d.high.notna() & (d.error > 1e-6)]
    if len(w):
        c = w[w.high <= 1]
        print(f"independent normal payoffs: {len(w)} asked, calm {len(c)}; typical miss {times(band(w, miss(w.told6, w.came6), 'median'))}, calm {times(band(c, miss(c.told6, c.came6), 'median'))}; slowest wait for " + str(w[w.came6 >= 1000].kind.value_counts().to_dict()))
    w = own(d)
    w = w[(w.kind == "slide") & (w.came6 >= 300)].sort_values("came6")
    print("slides among the games as they are, 300 passes or more: " + "; ".join(f"{r.tree} told {r.told6:.0f}, came {r.came6:.0f}, smallest loss of an unused move {r.least_loss:.1e}, smallest share {r.least_share:.1e}" for r in w.itertuples()))
    w = own(d)
    w = w[(w.rotations > 0) & np.isfinite(w.RSHALF7) & np.isfinite(w.UC7)]
    for rule in ("RSHALF", "UC"):
        v = np.log(np.maximum(w[f"{rule}7"] - w[f"{rule}6"], 1) / (2.3 * w.spread))
        print(f"{rule}: passes from 1e-6 to 1e-7 over 2.3 x spread: median {math.exp(v.median()):.2f}, quarters {math.exp(v.quantile(.25)):.2f} and {math.exp(v.quantile(.75)):.2f}")


def main(half):
    d = cases(half)
    d.to_csv(P.RESULTS / f"th01-cases-{half}.csv.gz", index=False, compression=dict(method="gzip", mtime=0), float_format="%.7g")
    for r in d[d.failed != ""].itertuples():
        print(f"FAILED: {r.tree} at dose {r.dose:g}, T0 {r.T0}, error 1e-6 came at {r.came6:.0f}: {r.failed}")
    for name, e in ((f"FRESH TREES of the {half} half", d[d.fresh]), ("ALL its trees", d)):
        print(f"\n{name}: {e.tree.nunique()} trees, {len(e)} cases; no T0 by pass {R.EARLY} in {(e.high.isna() & (e.failed == '')).sum()}, forecast failed in {(e.failed != '').sum()}")
        for words, line in LINES:
            say, numbers = line(e)
            print(f"{words}: {say}. {numbers}")
    got = P.Lines(R.HOME / f"orders-{half}.jsonl")
    good = [abs(r["came"] / r["told"] - 1) <= 0.1 for r in got.values()]
    share = np.mean(good) if good else math.nan
    print(f"\n10 games to order: {answer(len(good) >= 5 and share >= 5 / 6, share < 0.5)}. {sum(good)} of {len(good)} came within 10%, {12 - len(good)} of 12 not built: "
          + ", ".join(f"{k}: told {r['told']:.0f}, came {r['came']:.0f}" for k, r in got.items()))
    beside(d[d.fresh])


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:] not in (["look"], ["test"]):
        sys.exit(__doc__)
    main(sys.argv[1])
