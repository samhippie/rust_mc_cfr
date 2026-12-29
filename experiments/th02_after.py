"""Topic T2 of the theory branch: what was looked at after the lines had been read. No line rests on it. Written while the deciding runs were going, tried on the
look half.

    python experiments/th02_after.py look|test

It reads what th02_read.py reads. Bands: t over base trees, 90%.
"""
import sys

import numpy as np
import pandas as pd

import th02_read as Q
import th02_tell as F
import th_pool as P

KINDS = {"luck and bets": ("luck", "bets"), "signals": ("a signal", "two signals"), "words and copies": ("a word", "a move thrice"), "presents": ("presents",)}


def a(d):
    """Where the lead inside one game comes from, and which way the forecast misses"""
    for call in ("plain", "today", "path"):
        w, _ = Q.table_a(d, call)
        if not len(w):
            continue
        print(f"\nA, {call}. By kind of rewriting: games, our typical miss, the rivals', and their misses over ours")
        for name, starts in KINDS.items():
            u = w[w.way.str.startswith(starts)]
            if len(u):
                g = u.groupby("id").agg(base=("base", "first"), **{c: (c + "_miss", "mean") for c in ("told", *Q.RIVALS)})
                print(f"  {name}: {len(g)}, {Q.typical(g.told):.2f}, " + ", ".join(f"{n} {Q.typical(g[c]):.2f} ({Q.text(Q.band(g[c] - g.told, g.base))})" for c, n in Q.RIVALS.items()))
        w = w.assign(off=w.r_found - w.r_told)
        print("  found over foretold: " + ", ".join(f"{way} {np.exp(v.mean()):.2f}" for way, v in w.groupby("way", sort=False).off))


def b(d):
    """Found over foretold (without the factor 1.2) by size, and by how often a node was visited"""
    d = d[d.part == "B"] if (d.part == "B").any() else pd.read_csv(P.RESULTS / "th02-look-between.csv").assign(l0=lambda x: np.log(x.found), nodes=3e6)
    t = P.table()
    d = d.assign(r=d.l0 - np.log(d.told), base=d.id.map(t.base), size=d.id.map(t.nodes), free=(d.id.map(t.free_path0).fillna(0) + d.id.map(t.free_path1).fillna(0)) > 0, mixes=d.id.map(t.mixes) > 0)
    for name, by in (("nodes of the tree", pd.cut(d["size"], [0, 300, 1000, 3000, 5000, 10000, 20000])), ("the same, only trees that mix with nobody free on the path", pd.cut(d["size"].where(d.mixes & ~d.free), [0, 1000, 5000, 20000])),
                     ("the same, only with somebody free there", pd.cut(d["size"].where(d.mixes & d.free), [0, 1000, 5000, 20000])), ("share of the forecast that is the worse moves' price", pd.cut(d.price / d.told, [-1, 0.1, 0.5, 0.9, 1.1])),
                     ("family", d.id.map(t.family))):
        print(f"\nB, found over foretold by {name}: " + ", ".join(f"{k} {Q.text(Q.band(u.r, u.base))} ({len(u)}, typical miss from 1.2 {Q.typical(u.r - np.log(1.2)):.2f})" for k, u in d.groupby(by, observed=True)))


def c(d):
    """Where the level of the floor is missed"""
    own, bets = Q.table_c(d)
    for x in ("1.5", "4.0"):
        print(f"\nC, bets of {x} times the size: within 1.25 times {(abs(bets['ratio' + x]) < np.log(1.25)).mean():.0%}, above it {(bets['ratio' + x] > np.log(1.25)).mean():.0%}, below {(bets['ratio' + x] < -np.log(1.25)).mean():.0%}, by base trees {Q.text(Q.band(bets['ratio' + x], bets.base))}")
    wrong = own[(own.slope > -1) != own.floor]
    print("C, natural trees on the wrong side: " + ", ".join(f"{r.id} (cost foretold: {r.floor}, power {r.slope:.2f})" for r in wrong.itertuples()))


def runs_d(d):
    """The clocks once more: without trees whose runs settle, by ticks, in seconds, and the worst cases"""
    t, e = Q.table_d(d), d[(d.part == "D")].pivot(index="id", columns="call", values=["l0", "l1", "slope", "T"])
    t["slope"], t["T"], t["error"] = t.id.map(e["slope", "today"]), t.id.map(e["T", "today"]), np.exp(t.id.map(e["l0", "today"]))
    kind = np.where(t.kind == "settles", "settled", np.where(t.slope < -1.5, "mixing, run settles", np.where(t.large, "larger, mixing", "mixing")))
    print("\nD by what the run does (today's error falls faster than T^-1.5: it settles)")
    for k, u in t.groupby(kind):
        print(f"  {k}: {len(u)} trees, " + ", ".join(f"{name} {Q.text(Q.band(u[c], u.base))}" for name, c in (("clock 100 over 1000", "clock0"), ("after a tenth", "clock1"), ("after a hundredth", "clock2"), ("b = 1 over 1/2 at clock 100", "b10"), ("after a tenth", "b11"), ("both over today", "both0"))))
    ticks = pd.concat([pd.DataFrame(dict(base=t.base, ticks=t["T"] / 10 ** k / 1000, gain=t[f"clock{k}"], b=t[f"b1{k}"]))[(kind == "mixing") | (kind == "larger, mixing")] for k in (0, 1, 2)])
    print("D, runs that mix, by how often the clock of 1000 has ticked: " + ", ".join(f"{k} times: clock 100 over 1000 {Q.text(Q.band(u.gain, u.base))}, b = 1 over 1/2 {Q.text(Q.band(u.b, u.base))} ({len(u)})" for k, u in ticks.groupby(pd.cut(ticks.ticks, [0, 3, 10, 30, 100, 300, 1e6]), observed=True)))
    worst = t[t.clock0 > np.log(1.5)].sort_values("clock0", ascending=False)
    print(f"D, clock 100 more than 1.5 times worse at the end in {len(worst)} of {len(t)}: " + ", ".join(f"{r.id} {np.exp(r.clock0):.1f} (error {r.error:.0e}, b = 1 {np.exp(r.both0):.1f})" for r in worst.itertuples()))
    better = [(name, (t.clock0 < 0)[kind == name].mean(), int((kind == name).sum())) for name in ("settled", "mixing", "larger, mixing")]
    print("D, clock 100 is better at the end in " + ", ".join(f"{x:.0%} of {n} {name}" for name, x, n in better if n))


if __name__ == "__main__":
    data = Q.data(sys.argv[1])
    for look in (a, b, c, runs_d):
        look(data)
