"""Reads the runs of topic T54 by the lines of topics/theory/side-2/T54.md. python th54_read.py trial|test  -> results/th54-read-KIND.md

Passes to an error: the first look from which on the error stays at or below it, up to pass 10,000 (10,001 if it never does, so a ratio with such a run is only a bound).
Readings: `better` of last strategy and t^5 average (restarts and UC: also their last restart point, which counts as an average), `last` alone, `average` alone, and for the pull `own`: the average
by its own shares p against the others' t^5 averages. Ratios are passes of the other rule over the pull's: above 1 the pull is quicker. Bands of medians: exact, from order
statistics, at least 95%. Bands of shares: Clopper and Pearson, 95%."""
import json
import re
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import beta, binom

import th54_games as X

MARKS = (1e-3, 1e-4, 1e-6, 1e-8)
AT = {m: i for i, m in enumerate(MARKS)}
CAP = 10_000


def stays(at, e, m):
    over = np.flatnonzero(~(np.array(e) <= m))
    k = over[-1] + 1 if len(over) else 0
    return at[k] if k < len(e) else CAP + 1


def first(at, e, m):
    on = np.flatnonzero(np.array(e) <= m)
    return at[on[0]] if len(on) else CAP + 1


def curve(r, arm, how):
    a = r["arms"][arm]
    last, av = np.array(a["last"]), np.array(a["average"])
    if arm == "restart":
        av = np.minimum(av, a["third"])
    if how == "own":
        av = np.array(a["third"]) if arm in ("pull", "c23") else av
        return av
    return {"better": np.minimum(last, av), "last": last, "average": av}[how]


def passes(rows, arm, how="better", rule=stays):
    return np.array([[rule(r["arms"][arm].get("at", r["at"]), curve(r, arm, how), m) for m in MARKS] for r in rows], float)


def middle(v):
    """(median, low, high)"""
    v, n = np.sort(v), len(v)
    k = 0
    while 2 * binom.cdf(k, n, 0.5) <= 0.05:
        k += 1
    return (float(np.median(v)), float(v[k - 1]), float(v[n - k])) if k else (float(np.median(v)) if n else np.nan, 0.0, np.inf)


def share(k, n):
    return (k / n if n else np.nan, beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


b = lambda t, f="{:.2f}": f"{f} [{f}, {f}]".format(*t)
say = []


def tell(*x):
    say.append(" ".join(map(str, x)))
    print(say[-1])


def apart(a, p):
    """(games in which p is over 2 times quicker, over 2 times slower)"""
    return int((a > 2 * p).sum()), int((2 * a < p).sum())


def main_line(rows, arm, title, how="better", rule=stays):
    p, h = passes(rows, arm, how, rule), passes(rows, "half", how, rule)
    q, s = apart(h[:, AT[1e-6]], p[:, AT[1e-6]])
    part, mid = share(q, q + s), middle(h[:, AT[1e-4]] / p[:, AT[1e-4]])
    if q + s < 12:
        out = "UNDECIDED (fewer than 12 games apart)"
    elif part[1] > 0.65 and mid[1] > 0.9:
        out = "YES"
    elif part[2] < 0.5 or mid[2] < 0.9:
        out = "NO"
    else:
        out = "UNDECIDED"
    tell(f"  {title}: apart {q + s} of {len(rows)}, {arm} quicker in {q}: share {b(part)}; median half / {arm} at 1e-4 {b(mid)}: {out}")
    return out


def ratios(rows, other, arm="pull", how="better", rule=stays):
    o, p = passes(rows, other, how, rule), passes(rows, arm, how, rule)
    return "  ".join(f"{m:.0e}: {b(middle(o[:, i] / p[:, i]))} {'/'.join(map(str, apart(o[:, i], p[:, i])))}" for i, m in enumerate(MARKS))


def natural(rows):
    tell(f"{len(rows)} games; nodes {min(r['nodes'] for r in rows)} to {max(r['nodes'] for r in rows)}, median {int(np.median([r['nodes'] for r in rows]))}")
    tell("\nMAIN LINE (1e-6, games in which pull and half prediction differ by over 2 times; and the median at 1e-4)")
    main_line(rows, "pull", "better of two")
    tell("\nThe same line with other readings, and for c = 23")
    for how in ("last", "average", "own"):
        main_line(rows, "pull", how, how)
    main_line(rows, "pull", "better of two, FIRST time below", rule=first)
    main_line(rows, "c23", "c = 23, better of two")
    for f in X.FAMILIES:
        main_line([r for r in rows if r["family"] == f], "pull", f)
    base = np.array([re.sub(r"\+.*", "", r["game"]) for r in rows])
    p, h = passes(rows, "pull")[:, 2], passes(rows, "half")[:, 2]
    one, rng = [], np.random.default_rng(1_049_991)
    of = {x: np.flatnonzero(base == x) for x in np.unique(base)}
    for _ in range(4000):
        i = np.concatenate([of[x] for x in rng.choice(list(of), len(of))])
        q, s = apart(h[i], p[i])
        one.append(q / max(q + s, 1))
    tell(f"  share with whole base games drawn again ({len(of)} bases): 95% of draws in [{np.quantile(one, .025):.2f}, {np.quantile(one, .975):.2f}]")
    tell("\nPASSES OF THE OTHER RULE OVER THE PULL'S: median [band], games in which the pull is over 2 times quicker/slower")
    for how in ("better", "last", "average", "own"):
        for other in ("half", "c23", "restart"):
            tell(f"  {how:8s}{other:8s}", ratios(rows, other, how=how))
    tell("  first   half    ", ratios(rows, "half", rule=first))
    tell("  runs that never get to 1e-6:", {a: int((passes(rows, a)[:, 2] > CAP).sum()) for a in ("pull", "c23", "half", "restart")})
    far = lambda k: (int((h > k * p).sum()), int((k * h < p).sum()))
    tell(f"  half against pull at 1e-6: pull over 3 times quicker/slower {far(3)}, over 10 times {far(10)}")
    slow = np.maximum(p, h) >= 500
    tell(f"  where either needs 500 passes ({slow.sum()}): half / pull at 1e-6 {b(middle(h[slow] / p[slow]))}")

    tell("\nSIDE LINE, RESTARTS (the pull against half prediction with restarts)")
    r = passes(rows, "restart")
    q, s = apart(r[:, 2], p)
    part, end, rough = share(q, q + s), middle(r[:, 2] / p), middle(r[:, 1] / passes(rows, "pull")[:, 1])
    out = "UNDECIDED"
    if part[2] < 0.5 or end[2] < 0.9:
        out = "RESTARTS WIN"
    elif part[1] > 0.5 and rough[1] > 0.9:
        out = "THE PULL HOLDS"
    tell(f"  apart {q + s}, pull quicker in {q}: share {b(part)}; median restarts / pull at 1e-6 {b(end)}, at 1e-4 {b(rough)}: {out}")
    tell("  restarts over half prediction (above 1: restarts are slower):", ratios(rows, "restart", "half"))
    tell("\nSIDE LINE, THE GROWING CONSTANT (c = 23 over the pull)")
    c = passes(rows, "c23") / passes(rows, "pull")
    start, end = middle(c[:, 0]), middle(c[:, 2])
    tell(f"  at 1e-3 {b(start)}: {'pays at the start' if start[1] > 1.1 else 'does not pay at the start' if start[2] < 1.1 else 'undecided'};  at 1e-6 {b(end)}: "
         f"{'costs at the end' if end[2] < 0.9 else 'costs nothing at the end' if end[1] > 0.9 else 'undecided'}")
    both = [r for r in rows if "uc" in r["arms"]]
    u, p = passes(both, "uc")[:, 2], passes(both, "pull")[:, 2]
    slow = np.maximum(u, p) >= 500
    m = middle(u[slow] / p[slow])
    tell(f"\nSIDE LINE, UC ({len(both)} games; either needs 500 passes to 1e-6: {slow.sum()})")
    tell(f"  UC / pull {b(m)}: {'UC STAYS THE EXACT RULE' if m[2] < 0.9 else 'UC IS NOT BETTER' if m[1] > 0.9 else 'UNDECIDED'}; over 2 times apart, pull quicker/slower {apart(u[slow], p[slow])}")
    tell("  all of them:", ratios(both, "uc"))
    if any("lab-half" in r["arms"] for r in rows):
        g = [r for r in rows if "lab-half" in r["arms"]]
        v = passes(g, "lab-half") / passes(g, "half")
        tell("  half prediction in the lab's program over ours, all marks: equal", f"{np.mean(v == 1):.0%}, within 1.1 {np.mean((v < 1.101) & (v > 1 / 1.101)):.0%}, over 2 times apart", int(((v > 2) | (v < .5)).sum()), "of", v.size)


def tables(rows):
    tell("\nBUILT TABLES. Late: last pass with a losing move in play. Medians over the draws of a cell")
    cells = {}
    for r in rows:
        cells.setdefault((r["spread"], r["loss"]), []).append(r)
    for (spread, loss), g in cells.items():
        t = {a: np.median(passes(g, a)[:, 2]) for a in ("pull", "c23", "half", "restart", "none", "uc")}
        late = np.median([r["arms"]["pull"]["late"] / max(r["arms"]["half"]["late"], 1) for r in g])
        early = np.median([r["arms"]["pull"]["early"] / r["arms"]["half"]["early"] for r in g])
        q = passes(g, "half")[:, 2] / passes(g, "pull")[:, 2]
        tell(f"  spread {spread:3d}, loss {loss:5g} ({len(g)}): to 1e-6", " ".join(f"{k} {int(v):5d}" for k, v in t.items()), f"| half / pull {b(middle(q))} | late, pull / half {late:.2f}, sums after 100 passes {early:.2f}")
    alone = [r["slide"]["pull"] / r["slide"]["half"] for r in rows if "slide" in r]
    m = middle(alone)
    tell(f"  SIDE LINE, a slide alone from equal sums ({len(alone)}): pull / half {b(m)}: {'AS PROVED' if m[1] >= 1.6 and m[2] <= 2.1 else 'NOT AS PROVED' if m[2] < 1.6 or m[1] > 2.1 else 'UNDECIDED'};",
         "c = 23", b(middle([r["slide"]["c23"] / r["slide"]["half"] for r in rows if "slide" in r])))
    whole = [r["arms"]["pull"]["late"] / r["arms"]["half"]["late"] for r in rows if r["loss"] < 0.1 and max(r["arms"]["pull"]["late"], r["arms"]["half"]["late"]) < CAP]
    m = middle(whole)
    tell(f"  SIDE LINE, slides in whole runs, losses 0.01 and 0.001 ({len(whole)} done before the cap): pull / half {b(m)}: {'HARDLY LONGER' if m[2] < 1.3 else 'MUCH LONGER' if m[1] > 1.3 else 'UNDECIDED'}")


if __name__ == "__main__":
    kind = sys.argv[1]
    load = lambda what: [json.loads(x) for f in sorted(X.HOME.glob(f"{what}-{kind}-*.jsonl")) for x in open(f, encoding="utf-8")]
    natural(load("runs"))
    if (t := load("easy")):
        tell(f"\nSIDE LINE, GAMES THAT DCFR HAD SOLVED AFTER 100 PASSES ({len(t)}, thrown out above)")
        m = middle(passes(t, "half")[:, 2] / passes(t, "pull")[:, 2])
        tell(f"  half / pull at 1e-6 {b(m)}: {'COSTS NOTHING' if m[1] > 0.9 else 'COSTS' if m[2] < 0.9 else 'UNDECIDED'}")
        for other in ("half", "c23", "restart"):
            tell(f"  {other:8s}", ratios(t, other))
    if (t := load("built")):
        tables(t)
    if (t := load("time")):
        tell("\nSECONDS A PASS over those of half prediction in the same program, median over", len(t), "games [band]")
        for a, of in (("pull", "half"), ("c23", "half"), ("restart", "half"), ("lab-restart", "lab-half"), ("uc", "lab-half")):
            tell(f"  {a} / {of}: {b(middle([r['pass'][a] / r['pass'][of] for r in t]))}")
        tell("  a pass of half prediction, microseconds: ours", f"{1e6 * np.median([r['pass']['half'] for r in t]):.1f}, lab {1e6 * np.median([r['pass']['lab-half'] for r in t]):.1f}")
    (X.RESULTS / f"th54-read-{kind}.md").write_text("\n".join(say) + "\n", encoding="utf-8", newline="\n")
