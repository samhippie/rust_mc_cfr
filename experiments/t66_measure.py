"""Topic 66: rank correlations with size and more taken out, their bands, the lines P1 and P2

    python experiments/t66_measure.py old      topic 53's 60 games: exact policy and plain CFR's side by side -> results/t66-old-links.csv
    python experiments/t66_measure.py new      P1, P2 and what stands beside them on the 223 games -> results/t66-links.csv, t66-verdict.json, t66-tables.md

MEASURE (as in the critic's k3b_ranks.py). Everything is ranked over all games. Taken out by least squares: a curve in the rank of the nodes for each family (powers 0 to 3; `liars-dice` with its nine games 0 and 1),
and the ranks of what else is named, one line over all families. What is left of both is correlated. `log`: the curve in the logarithm of the nodes instead of their rank. One family alone: ranked within it.
BAND. 5% to 95% of redrawing the bases within each family (a base is a game's name up to the first +), all games of a base together, ranks and curves anew.
P1. K with the sampled rule's error; size, places and G out: holds from +0.30, against up to +0.10.    P2. S with it; the same and K out: holds from +0.20, against up to +0.05. The point value decides.
ERROR. NashConv of the averaged policy at 10^7 nodes over the range, `dcfr:2:0.5:1`, `os:0.6+even:all/predict`, 1000/hold:10; mean of the logarithm over the seeds. One of 0 or below counts as the smallest positive one.
"""

import json
import sys

import t65_core as C                                                        # sets one thread before numpy comes

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import t66_traits as T

CONFIG, NODES = "dcfr:2:0.5:1 os:0.6+even:all/predict 1000/hold:10", 10_000_000
DRAWN, SEED = 2000, 66
LINES = {"P1": (0.30, 0.10), "P2": (0.20, 0.05)}
LOW_POWER = {"liars-dice": 1}
OPEN = "{}: size and band go on the page as undecided, no place in the table of traits, no further test"
THEN = {(True, True): "both parts count: the noise sum joins the table of traits, for the sampled rule",
        (True, False): "how widely play is spread joins the table; luck in the payoffs doesn't",
        (False, True): "luck in the payoffs joins the table",
        (False, False): "no trait: this search ends, and the page says that a short sampled run is the best forecast"}


def frame(d):
    """The columns as arrays, families as numbers"""
    return {k: d[k].to_numpy() for k in d.columns}


def part(d, a, b, less=(), size="rank", take=None):
    """d: dict of arrays with `family`, `nodes`; take: which rows, repeats allowed"""
    at = (lambda k: d[k]) if take is None else (lambda k: d[k][take])
    family = at("family")
    rank = lambda k: rankdata(at(k)) / len(family) - 0.5                      # noqa: E731
    z = rank("nodes")
    if size == "log":
        z = np.log(at("nodes").astype(float))
        z = (z - z.mean()) / z.std()
    X = [(family == f) * z ** k for f in np.unique(family) for k in range(LOW_POWER.get(f, 3) + 1)] + [rank(l) for l in less]
    X, Y = np.column_stack(X), np.column_stack([rank(a), rank(b)])
    e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    with np.errstate(all="ignore"):
        return float((e[:, 0] * e[:, 1]).sum() / np.sqrt((e[:, 0] ** 2).sum() * (e[:, 1] ** 2).sum()))


def redrawn(rng, family, base):
    """Rows of one redrawing: in each family as many bases as it has, with replacement, each with all its games"""
    out = []
    for f in np.unique(family):
        rows = [np.flatnonzero((family == f) & (base == b)) for b in np.unique(base[family == f])]
        out += [rows[i] for i in rng.integers(len(rows), size=len(rows))]
    return np.concatenate(out)


def link(d, a, b, less=(), size="rank", drawn=DRAWN):
    d = frame(d)
    rng = np.random.default_rng(SEED)
    many = [part(d, a, b, less, size, redrawn(rng, d["family"], d["base"])) for _ in range(drawn)]
    low, high = np.nanquantile(many, (0.05, 0.95)) if drawn else (np.nan, np.nan)
    return dict(trait=a, error=b, less="+".join(less), size=size, r=part(d, a, b, less, size), low=float(low), high=float(high), games=len(d["family"]), bases=len(set(zip(d["family"], d["base"]))))


def judge(name, r, low, high):
    holds, against = LINES[name]
    return dict(says="holds" if r >= holds else "against" if r <= against else "between", crossed=[x for x in LINES[name] if low < x < high])


def verdict(p1, p2):
    """p1, p2: (value, low, high). A part between its lines is undecided (the row added on 2026-12-25, 21:04); the other part is still judged by its own line"""
    a, b = judge("P1", *p1), judge("P2", *p2)
    parts = (("P1", a, "how widely play is spread"), ("P2", b, "luck in the payoffs"))
    if "between" not in (a["says"], b["says"]):
        then = THEN[a["says"] == "holds", b["says"] == "holds"]
    else:
        then = "; ".join(OPEN.format(what) if x["says"] == "between" else what + (" joins the table" if x["says"] == "holds" else " doesn't join the table") for _, x, what in parts)
    return dict(P1=a, P2=b, then=then, undecided=[n for n, x, _ in parts if x["says"] == "between"])


def logs(error):
    """Logarithms of the errors, one of 0 or below as the smallest positive one; and how many those were"""
    e = np.asarray(error, float)
    return np.log(np.where(e > 0, e, e[e > 0].min())), int((e <= 0).sum())


def sampled(traits):
    """One line a game: the mean logarithm of the stored errors over the range"""
    d = pd.concat([pd.read_csv(C.RESULTS / f) for f in ("t34-short.csv.gz", "t35-new.csv.gz")])
    d = d[(d.config == CONFIG) & (d.budget == NODES) & d.game.isin(traits.game)]
    d["log"], low = logs(d.nash_conv.to_numpy() / d.game.map(traits.set_index("game").range).to_numpy())
    assert not d.duplicated(["game", "seed"]).any() and set(d.game) == set(traits.game)
    n = d.groupby("game").seed.size()
    return d.groupby("game").log.mean().rename("sampled"), dict(errors_of_0_or_below=low, runs=len(d), seeds=sorted({int(x) for x in n}))


def show(rows):
    d = pd.DataFrame(rows)
    d["value (band)"] = [f"{r.r:+.2f} ({r.low:+.2f} to {r.high:+.2f})" for r in d.itertuples()]
    return d


def old():
    """Known with the exact policy: S +0.72 and +0.58, K +0.67 and +0.43, Z +0.02 and 0.00 (sampled rule, network)"""
    d = pd.read_csv(C.RESULTS / "t60-numbers.csv").merge(pd.read_csv(T.OLD).drop(columns=["nodes", "infosets", "range", "cfr", "G"]), on="game")
    d["base"] = d.game.str.split("+").str[0]
    assert len(d) == 60
    rows = []
    with C.turn(C.T66, 60):
        for error in ("sampled", "net_1000", "net_average"):
            for policy in ("exact", "cfr"):
                rows += [link(d, f"{k}_{policy}", error, drawn=500) | dict(policy=policy) for k in "SKZ"]
            rows.append(link(d, "cfr", error, drawn=500) | dict(policy="its own error"))
    t = show(rows)
    t.drop(columns="value (band)").to_csv(C.RESULTS / "t66-old-links.csv", index=False)
    print(t[["trait", "error", "policy", "value (band)"]].to_string(index=False))


def new():
    x = pd.read_csv(T.NEW)
    error, facts = sampled(x)
    d = T.unsettled().merge(x, on="game").merge(error, on="game")
    assert len(d) == 223
    size, more = (), ("infosets", "G")
    jobs = [("P1", "K", more), ("P2", "S", (*more, "K"))]
    jobs += [("size out", k, size) for k in ("K", "S", "Z", "infosets", "G", "cfr")] + [("size, places, G out", k, more) for k in ("S", "Z", "cfr")] + [("... and S out", "K", (*more, "S")), ("... and K out", "Z", (*more, "K")), ("... and cfr out", "K", (*more, "cfr"))]
    rows = []
    for name, trait, less in jobs:
        for s in ("rank", "log"):
            with C.turn(C.T66, 15):
                rows.append(dict(what=name, family="all") | link(d, trait, "sampled", less, s, DRAWN if s == "rank" else 500))
    for f, z in d.groupby("family"):
        for name, trait, less in (("size out", "K", size), ("size out", "S", size), ("size out", "Z", size), ("size out", "cfr", size), ("P1", "K", more), ("P2", "S", (*more, "K"))):
            with C.turn(C.T66, 15):
                rows.append(dict(what=name, family=f) | link(z, trait, "sampled", less, "rank", 500))
    t = show(rows)
    t.drop(columns="value (band)").to_csv(C.RESULTS / "t66-links.csv", index=False)
    at = lambda n: next((r["r"], r["low"], r["high"]) for r in rows if r["what"] == n and r["family"] == "all" and r["size"] == "rank")              # noqa: E731
    v = verdict(at("P1"), at("P2")) | facts | dict(bases={f: int(z.base.nunique()) for f, z in d.groupby("family")}, games={f: len(z) for f, z in d.groupby("family")})
    (C.RESULTS / "t66-verdict.json").write_text(json.dumps(v, indent=1))
    lines = ["# Topic 66: what goes with the sampled rule's error on 223 unsettled games", "", "| Taken out | Trait | Curve in the rank of the nodes | In their logarithm |", "|---|---|---|---|"]
    for name, trait, less in jobs:
        a, b = (next(r for r in t.itertuples() if (r.what, r.trait, r.family, r.size) == (name, trait, "all", s)) for s in ("rank", "log"))
        lines.append(f"| {name}: size{''.join(', ' + l for l in less)} | {trait} | {a.r:+.2f} ({a.low:+.2f} to {a.high:+.2f}) | {b.r:+.2f} ({b.low:+.2f} to {b.high:+.2f}) |")
    lines += ["", "| Family | Games | Bases | Taken out | Trait | Value (band) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.family} | {r.games} | {r.bases} | size{''.join(', ' + l for l in r.less.split('+') if l)} | {r.trait} | {r.r:+.2f} ({r.low:+.2f} to {r.high:+.2f}) |" for r in t[t.family != "all"].itertuples()]
    lines += ["", f"P1 {v['P1']}, P2 {v['P2']}: {v['then']}", "", str(facts)]
    (C.RESULTS / "t66-tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("old", "new"):
        sys.exit(__doc__)
    with C.job(C.T66, f"measure {what}"):
        globals()[what]()
