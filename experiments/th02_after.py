"""Topic T2 of the theory branch: what was looked at after the lines had been read. No line rests on it.

    python experiments/th02_after.py look|test
    python experiments/th02_after.py constant                  # a small run of its own (37 core-seconds), kept in results/th02-constant.csv

It reads what th02_read.py reads. Bands: t over base trees, 90%. a, b, c and runs_d were written while the deciding runs were going, and tried on the look half.
The others came after the numbers had been seen.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import th02_games as W
import th02_read as Q
import th02_tell as F
import th_games as G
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
    print("D, largest ratio of clock 100 over 1000 at the end, after a tenth, after a hundredth: " + ", ".join(f"{np.exp(t['clock' + k].max()):.2f}" for k in "012") + ", the same with b = 1, too: " + ", ".join(f"{np.exp(t['both' + k].max()):.2f}" for k in "012"))
    print("D, clock 100 is better at the end in " + ", ".join(f"{x:.0%} of {n} {name}" for name, x, n in better if n))


def where_runs_end(d, passes=600):
    """Natural settled trees have many solutions, and the floor's cost (kappa) isn't the same at all of them. Here it is taken at the one where CFR+ with full
    passes stands after 600 of them (its last strategies), in place of the solution with the largest support"""
    rows = []
    for r in d[(d.part == "C") & (d.way == "as it is")].itertuples():
        game, _ = P.load(r.id)
        last = G.run(game, G.RULES["plus"], passes).current()
        rows.append((r.id, r.base, r.slope, np.exp(r.l0), r.told, 2 / 3 * np.sqrt(np.maximum(W.floor_price(game, last), 0) / r.T).sum(), game.nash_conv(game.plans(last)) / game.range))
    t = pd.DataFrame(rows, columns=["id", "base", "power", "found", "told", "at the end", "error there"])
    t["cost"] = t["at the end"] > 1e-6 * t.found.max()
    pays, both = t.power > -1, t[(t.power > -1) & (t["at the end"] > 0) & (t.told > 0)]
    print(f"\nC, natural trees, kappa where CFR+ with full passes ends (error there at most {t['error there'].max():.0e}): kind right in {(pays == t.cost).mean():.0%} of {len(t)}, with a cost {(pays & t.cost).sum()} of {t.cost.sum()}, "
          f"without {(~pays & ~t.cost).sum()} of {(~t.cost).sum()}. With kappa at the solution of the largest support: {(pays == (t.told > 0)).mean():.0%}")
    for name in ("told", "at the end"):
        x = np.log(both.found / both[name])
        print(f"  level on the {len(both)} trees that pay it, found over foretold, {'solution of the largest support' if name == 'told' else 'where the full passes end'}: {Q.text(Q.band(x, both.base))}, typical miss {Q.typical(x):.2f}, within 1.25 times {(abs(x) < np.log(1.25)).mean():.0%}")
    t = t.assign(**{"found/told": t.found / t.told.where(t.told > 0), "found/end": t.found / t["at the end"].where(t.cost)})
    print(t[t.cost | (t.told > 0) | pays].drop(columns=["base", "error there"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def fitted_rivals(d):
    """Part A, plain: each rival to the power that serves the look half best, and all three together, with powers fitted there by least squares"""
    look, here = Q.table_a(Q.data("look"), "plain")[0], Q.table_a(d, "plain")[0]
    miss = lambda w, x: pd.DataFrame(dict(id=w.id, base=w.base, m=abs(w.r_found - x))).groupby("id").agg(base=("base", "first"), m=("m", "mean"))
    ours, sums = miss(here, here.r_told), lambda w: w[["r_" + c for c in Q.RIVALS]].to_numpy()
    print("\nA, plain, rivals with powers fitted on the look half: their typical miss, and their misses over ours (98% band)")
    for c, n in Q.RIVALS.items():
        power = min(np.arange(0.4, 2.01, 0.05), key=lambda p: miss(look, p * look["r_" + c]).m.mean())
        r = miss(here, power * here["r_" + c])
        print(f"  {n} to the power {power:.2f}: {Q.typical(r.m):.2f}, {Q.text(Q.band(r.m - ours.m, r.base, 0.98))}, ours is closer in {(ours.m < r.m).mean():.0%}")
    powers = np.linalg.lstsq(sums(look), look.r_found, rcond=None)[0]
    r = miss(here, sums(here) @ powers)
    print(f"  all three, powers {powers.round(2)}: {Q.typical(r.m):.2f}, {Q.text(Q.band(r.m - ours.m, r.base, 0.98))}, ours is closer in {(ours.m < r.m).mean():.0%}")


def first_visits(d):
    """Ratios to the unchanged tree with learned baselines, trees that settle and trees that mix apart"""
    d = d[(d.part == "A") & (d.call != "plain")]
    old = d[d.way == "as it is"].set_index(["id", "call"])
    if not len(d):
        return
    at = pd.MultiIndex.from_frame(d[["id", "call"]])
    d = d.assign(end=d.l0.to_numpy() - old.l0.reindex(at).to_numpy(), tenth=d.l1.to_numpy() - old.l1.reindex(at).to_numpy(), foretold=np.log(d.told.to_numpy() / old.told.reindex(at).to_numpy()))
    t = d[d.way != "as it is"].groupby(["call", "way", "kind"], sort=False)[["end", "tenth", "foretold"]].agg(lambda v: np.exp(v.mean())).unstack()
    print("\nA with learned baselines: errors over the unchanged tree's at the end, after a tenth of the nodes, and foretold with perfect baselines\n" + t.round(2).to_string())


def clock_by_time(d):
    """The lines compare at equal nodes. A tick of the clock goes through every infoset, so more ticks take more time. Seconds a node from the runs' last looks
    (measured with other programs running beside them), and errors at equal time, about: along each tree's own power of the nodes near the end"""
    if not (d.part == "D").any():
        return
    runs = pd.read_csv(P.RESULTS / f"th02-found-{sys.argv[1]}.csv.gz").query("part == 'D'")
    last = runs[runs.nodes >= 0.5 * runs.groupby(["id", "call", "seed"]).nodes.transform("max")]
    g = last.assign(per=np.log(last.seconds / last.nodes), size=np.log(last.nodes / last["T"])).groupby(["id", "call"])[["per", "size"]].mean().unstack()
    longer = ((g.per.half100 - g.per.today) + (g.per.one100 - g.per.one1000)) / 2
    sweep = P.table().places.reindex(longer.index) / np.exp(g["size"].today) / 100
    print("\nD, seconds a node, clock 100 over 1000, median, by infosets per node of a hundred traversals: " + ", ".join(
        f"{at} {np.exp(v.median()):.2f} ({len(v)} trees)" for at, v in longer.groupby(pd.cut(sweep, [0, 0.01, 0.03, 0.1, 0.3, 1]), observed=True)))
    t, power = Q.table_d(d), d[(d.part == "D") & (d.call == "today")].set_index("id").slope
    t = t.assign(power=t.id.map(power), longer=t.id.map(longer))
    for large, u in t[(t.kind == "mixes") & (t.power > -1.5)].groupby("large"):
        print(f"  runs that mix, {'larger' if large else 'smaller'} ({len(u)}): at equal nodes and at equal time " + "; ".join(
            f"{when} {Q.text(Q.band(u['clock' + k], u.base))} and {Q.text(Q.band(u['clock' + k] - u.power * u.longer, u.base))}" for k, when in (("0", "the end"), ("1", "a tenth"), ("2", "a hundredth"))))

    mix = t[(t.kind == "mixes") & (t.power > -1.5)]
    size = mix.id.map(d[(d.part == "D") & (d.call == "today")].set_index("id")["T"]) / 1000
    cells = pd.concat([pd.DataFrame(dict(base=mix.base, few=size / 10 ** k < 30, nodes=mix[f"clock{k}"], time=mix[f"clock{k}"] - mix.power * mix.longer)) for k in (0, 1, 2)])
    for few, u in cells.groupby("few"):  # 30 is the wiki's cut, from other games (rules/sampled-rule.md, weak spots)
        print(f"  runs that mix, clock of 1000 has ticked {'under' if few else 'over'} 30 times ({len(u)} tree and look): at equal nodes {Q.text(Q.band(u.nodes, u.base))}, at equal time {Q.text(Q.band(u.time, u.base))}")


def small_print(d):
    """Weak points of three answers, and the three calls beside each other"""
    x = d[(d.part == "A") & (d.way == "as it is")].pivot(index=["id", "base", "kind"], columns="call", values="l0").dropna().reset_index()
    if len(x) and "path" in x:
        print("\nA, trees as they are, one path over today's call at equal nodes: " + ", ".join(f"{k} {Q.text(Q.band(u.path - u.today, u.base))} ({len(u)})" for k, u in [("all", x), *x.groupby("kind")]))
        same = {call: Q.table_a(d[d.id.isin(x.id)], call)[0].groupby("way", sort=False).r_found.mean() for call in ("plain", "today", "path")}
        print("A, error over the unchanged tree's on the trees that all three calls had\n" + np.exp(pd.DataFrame(same)).round(2).to_string())
    t = P.table()
    u = d[d.part == "B"].assign(r=lambda v: v.l0 - np.log(v.told), free=lambda v: np.where((v.id.map(t.free_path0).fillna(0) + v.id.map(t.free_path1).fillna(0)) > 0, "somebody free", "nobody free"))
    if len(u):
        g = u[(u.kind == "mixes") & ~u.large].groupby(["family", "free", "base"]).r.mean().groupby(["family", "free"]).agg(["size", "mean"]).unstack()
        print("\nB3 inside each family, found over foretold (base trees): " + ", ".join(f"{k} {np.exp(v['mean', 'somebody free']):.2f} ({v['size', 'somebody free']:.0f}) and {np.exp(v['mean', 'nobody free']):.2f} ({v['size', 'nobody free']:.0f})" for k, v in g.iterrows()))
        print("B2, median of found over 1.2 x foretold by family: " + ", ".join(f"{k} {np.exp(v.median()) / 1.2:.2f} ({len(v)})" for k, v in u[u.large].groupby("family").r))


def constant():
    """Why do presents cost something with learned baselines? If it is the baselines' start at 0, then one and the same number added to every payoff, which is no
    luck at all, costs as much as presents of its size (root mean square at the solution). Centred: the game's value taken off every payoff. Part A's 30 trees,
    nodes and seeds"""
    d, kept = Q.data("test"), P.RESULTS / "th02-constant.csv"
    d = d[(d.part == "A") & (d.call != "plain")]
    if not kept.exists():
        run_constant(d[d.way == "as it is"], kept)
    x = pd.read_csv(kept)
    x = x[x.nodes >= 0.5 * x.groupby(["id", "way", "call"]).nodes.transform("max")]
    x = x.assign(l=np.log(x.error.clip(lower=1e-15))).groupby(["id", "base", "kind", "way", "call"], as_index=False).l.mean()
    old = pd.concat([d[d.way == w].set_index(["id", "call"]).l0.rename(w) for w in ("as it is", "presents 30")], axis=1)
    x = x.join(old, on=["id", "call"])
    x["presents too"] = x["presents 30"] - x["as it is"]
    for (way, call, kind), v in x.groupby(["way", "call", "kind"]):
        print(f"{way}, {call}, {kind} ({len(v)}): error over the tree's as it is {Q.text(Q.band(v.l - v['as it is'], v.base))}" + (f", presents of that size on the same trees {Q.text(Q.band(v['presents too'], v.base))}" if way == "constant" else ""))


def run_constant(d, kept):
    out, path = [], f"{F.HOME}/now-constant.tree"
    for i, u in d.groupby("id", sort=False):
        game, s = P.load(i)
        ends, chance = game.nodes["kind"] == 0, W.edges(game, s.sigma)
        there = np.where(ends, W.down(game, chance), 0.0)
        new = {"centred": -float(there @ game.nodes["value"])}
        loud = W.ways(game, s.sigma, F.lot(i), sizes=(30,)).get("presents 30")
        if loud:
            new["constant"] = float(np.sqrt(there @ (loud[0].nodes["value"] - game.nodes["value"]) ** 2))
        for way, add in new.items():
            W.shifted(game, np.where(ends, add, 0.0), way).save(path)
            for r in u.itertuples():
                rule, est, batch = F.CALLS[r.call]
                text = G.lab("run", "--games", f"file:{path}", "--algos", rule, "--est", est, "--batch", batch, "--touches", r.nodes, "--first", r.nodes, "--points", 1, "--seeds", "938501-938504", "--jobs", 1)
                out += [[i, r.base, r.kind, way, add / game.range, r.call, x.seed, x.touches, x.nash_conv] for x in pd.read_csv(io.StringIO(text), comment="#").itertuples()]
    Path(path).unlink()
    P.write(kept, pd.DataFrame(out, columns=["id", "base", "kind", "way", "added in ranges", "call", "seed", "nodes", "error"]))


if __name__ == "__main__":
    if sys.argv[1] == "constant":
        sys.exit(constant())
    data = Q.data(sys.argv[1])
    for look in (a, b, c, runs_d, clock_by_time, fitted_rivals, first_visits, small_print, where_runs_end):
        look(data)
