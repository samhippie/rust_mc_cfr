"""Topic 66: checks of P1 and P2, and what was looked at AFTERWARDS (no line, decides nothing)

    python experiments/t66_after.py         -> results/t66-after.json

Checks: G and CFR's error against topics 38's and 60's stored ones; ranges and sizes against topics 34's and 35's tables; five games' traits once more; the errors read again with csv and gzip; both correlations by the
inverse of a correlation matrix with hand-made ranks instead of least squares.
"""

import csv
import gzip
import json
import math
import sys

import t65_core as C                                                        # sets one thread before numpy comes

import numpy as np
import pandas as pd

import t66_measure as M
import t66_traits as T


def errors():
    """The mean logarithm of the sampled error in payoffs, by game, read without pandas"""
    by = {}
    for f in ("t34-short.csv.gz", "t35-new.csv.gz"):
        for r in csv.DictReader(gzip.open(C.RESULTS / f, "rt")):
            if (r["rule"], r["estimator"], r["batch"], r["budget"]) == ("dcfr:2:0.5:1", "os:0.6+even:all/predict", "1000/hold:10", "10000000"):
                by.setdefault(r["game"], []).append(float(r["nash_conv"]))
    return by


def ranks(x):
    """Mean rank by counting: how many are smaller, and half of the equal ones"""
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def partial(a, b, out):
    """Correlation of a and b with the columns `out` held, from the inverse of the correlation matrix"""
    Z = np.column_stack([a, b, *out])
    Z = Z[:, Z.std(0) > 0]
    p = np.linalg.inv(np.corrcoef(Z.T))
    return -p[0, 1] / math.sqrt(p[0, 0] * p[1, 1])


def second(d, trait, less):
    """The measure again. The first family's 1 is left out, as the correlation matrix takes the mean out"""
    z, out = ranks(d.nodes) / len(d), [ranks(d[l]) for l in less]
    for i, f in enumerate(sorted(set(d.family))):
        m = (d.family == f).to_numpy()
        w = np.where(m, z - z[m].mean(), 0)
        out += ([m.astype(float)] if i else []) + [np.where(m, w ** k, 0) for k in range(1, 2 if f == "liars-dice" else 4)]
    return partial(ranks(d[trait]), ranks(d.sampled), out)


def main():
    x, out = pd.read_csv(T.NEW), {}
    e, facts = M.sampled(x)
    d = T.unsettled().merge(x, on="game").merge(e, on="game")
    print("CHECKS")
    for name, stored in (("topic 38", pd.read_csv(C.RESULTS / "t38-traits.csv").rename(columns={"nash_conv": "cfr"})), ("topic 60", pd.read_csv(C.T65.parent / "t60/traits.csv"))):
        o = pd.read_csv(T.OLD) if name == "topic 60" else d
        m = o.merge(stored, on="game", suffixes=("", "_s"))
        print(f"  {name}'s stored G and CFR's error, {len(m)} games: largest difference {(m.G - m.G_s).abs().max():.1e} and {(m.cfr - m.cfr_s).abs().max():.1e}; nodes the same: {bool((m.nodes == m.nodes_s).all())}")
    a = pd.concat([pd.read_csv(C.RESULTS / "t34-kinds.csv")[["game", "range"]], pd.read_csv(C.RESULTS / "t35-games.csv")[["game", "range"]]])
    m = d.merge(a, on="game", suffixes=("", "_s"))
    print(f"  payoff range against topics 34 and 35, {len(m)} games: largest ratio off 1 by {(m.range / m.range_s - 1).abs().max():.1e}")
    by = errors()
    mine = np.array([np.mean([math.log(v / r) for v in by[g]]) for g, r in zip(d.game, d.range)])
    print(f"  errors read again: {sum(len(by[g]) for g in d.game)} runs of {len(d)} games, largest difference of a game's mean logarithm {np.abs(mine - d.sampled).max():.1e}; seeds a game {sorted({len(by[g]) for g in d.game})}")
    worst = 0
    for g in d.game.iloc[[5, 60, 110, 150, 215]]:
        new, old = T.one_new(g), x[x.game == g].iloc[0]
        worst = max(worst, max(abs(new[k] - old[k]) for k in new if k != "game"))
    print(f"  five games' traits once more: largest difference {worst:.1e}")
    more = ("infosets", "G")
    for name, trait, less in (("P1", "K", more), ("P2", "S", (*more, "K"))):
        r, s = M.part(M.frame(d), trait, "sampled", less), second(d, trait, less)
        out[name] = r
        print(f"  {name}: {r:+.4f}, by the second way {s:+.4f}")

    print("AFTERWARDS")
    def pair(z, places="infosets"):
        f = M.frame(z)
        return [M.part(f, "K", "sampled", (places, "G")), M.part(f, "S", "sampled", (places, "G", "K"))]
    looks = {f"without {f}": pair(d[d.family != f].reset_index(drop=True)) for f in sorted(set(d.family))}
    looks |= {f"{t}'s games ({(d.origin == t).sum()})": pair(d[d.origin == t].reset_index(drop=True)) for t in ("t34", "t35")}
    looks["places with a choice instead of all places"] = pair(d, "choices")
    f = M.frame(d)
    looks["CFR's own error out as well"] = [M.part(f, "K", "sampled", (*more, "cfr")), M.part(f, "S", "sampled", (*more, "K", "cfr"))]
    for k, v in looks.items():
        print(f"  {k}: P1 {v[0]:+.2f}, P2 {v[1]:+.2f}")
    rng = np.random.default_rng(M.SEED)
    many = np.array([[M.part(f, "K", "sampled", more, "rank", i), M.part(f, "S", "sampled", (*more, "K"), "rank", i)] for i in (M.redrawn(rng, f["family"], f["base"]) for _ in range(500))])
    share = dict(P1_holds=float((many[:, 0] >= 0.3).mean()), P1_against=float((many[:, 0] <= 0.1).mean()), P2_holds=float((many[:, 1] >= 0.2).mean()), P2_against=float((many[:, 1] <= 0.05).mean()), P2_larger=float((many[:, 1] > many[:, 0]).mean()))
    print("  share of 500 redrawings:", {k: f"{v:.0%}" for k, v in share.items()})
    (C.RESULTS / "t66-after.json").write_text(json.dumps(dict(values=out, looks=looks, redrawings=share), indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    with C.job(C.T66, "after"):
        with C.turn(C.T66, 60):
            main()
