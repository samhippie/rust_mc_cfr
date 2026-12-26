"""Follow-up F7: P3 and the reading, and what stands beside them            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f7_verdict.py test       made-up numbers: both sides of every line, every row of the table of readings, points 8 and 9
    python experiments/f7_verdict.py verdict    results/f7-verdicts.json, f7-seeds.csv, f7-by-pass.csv.gz, f7-tables.md

Written before any run. Files, errors, bands and P3's line are topic 67's (t67_verdict.py). A run's error: the whole game's NashConv OVER THE RANGE, mean of the last policies after passes 520 to 1,000; a network's: the mean of 20 seeds.
Share of the common question: its part of the error, over the error.

READINGS (low, alike: the errors; ratio: low / alike)
  ratio >= 2, low >= 0.03     common question a third of low's error or less    holds
                              more                                              no verdict
  ratio >= 2, low < 0.03                                                        no verdict, the damage is too small to matter      (P3's own word in topic 67 is `between`)
  ratio <= 1.2, alike < 0.03                                                    against, the game is dropped
  ratio <= 1.2, alike >= 0.03 common question a third of alike's error or less  against for the opposite neighbour, the game is kept: networks fail there for another reason
                              more                                              against for the opposite neighbour; general unrest, the game is dropped   (point 8)
  between, both >= 0.03       the same condition on alike                       undecided for the neighbour, the game is kept   (point 9)
                              more                                              undecided for the neighbour; general unrest, the game is dropped   (point 12)
  between                                                                       undecided
Beside it, asked for with the word to start and before any run: the same numbers over passes 100 to 300, to see whether an answer goes or was never there.
"""

import json
import sys

sys.dont_write_bytecode = True
import f7_core as Q
import numpy as np
import pandas as pd
import t67_verdict as W

C, G, HOME = Q.C, W.G, Q.C.HOME
assert W.PARTS == HOME / "parts"
HOLDS, NONE, SMALL, DROPPED, KEPT, UNREST, OPEN_KEPT, OPEN_UNREST, OPEN = ("holds", "no verdict", "no verdict, the damage is too small to matter", "against, the game is dropped", "against for the opposite neighbour, the game is kept: networks fail there for another reason",
                                                                          "against for the opposite neighbour; general unrest, the game is dropped", "undecided for the neighbour, the game is kept", "undecided for the neighbour; general unrest, the game is dropped", "undecided")
PLACES = ("bluff_common", "call_common", "bluff", "call")


def reading(low, alike, low_share, alike_share):
    own = alike_share <= 1 / 3
    if low >= 2 * alike:
        return SMALL if low < 0.03 else HOLDS if low_share <= 1 / 3 else NONE
    if low <= 1.2 * alike:
        return DROPPED if alike < 0.03 else KEPT if own else UNREST
    return (OPEN_KEPT if own else OPEN_UNREST) if min(low, alike) >= 0.03 else OPEN


def early(p, q, games, first=100, last=300):
    """The columns of seeds_of over early passes, last policies"""
    q, played = q[:, first - 1:last], games[:, first - 1:last]
    whole, common, seldom = W.errors(p["cell"], p["common"], q)
    k, half = [x for x, *_ in G.questions(p["cell"], p["common"])], G.exact(p["cell"], p["common"])[3] / 2
    return pd.DataFrame(dict(player=p["player"], cell=p["cell"], common=p["common"], seed=p["seeds"], error=whole.mean(1), common_part=k[0] * common.mean(1), seldom_part=k[1] * seldom.mean(1), **{c: q[..., i].mean(1) for i, c in enumerate(PLACES)}, low=(q[..., 3] < half).mean(1),
                             strong_seen=played[..., list(G.STRONG_LEAVES)].sum(2).mean(1), bluffs_seen=played[..., list(G.BLUFF_LEAVES)].sum(2).mean(1)))


def judge(seeds, who="last"):
    x, share = {}, {}
    for common in ("low", "alike"):
        e, part = (W.pick(seeds, "net", "A", common, who, c) for c in ("error", "common_part"))
        share[common] = float(part.mean() / e.mean())
        x[common] = dict(error=float(e.mean()), band=W.band(e), seeds=[float(e.min()), float(e.max())], common_share=share[common])
    r, band = W.ratio(W.pick(seeds, "net", "A", "low", who), W.pick(seeds, "net", "A", "alike", who))
    low, alike = x["low"]["error"], x["alike"]["error"]
    return dict(reading=reading(low, alike, share["low"], share["alike"]), P3=W.judge_3(low / alike, low), ratio=r, band=band, **x)


def test():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    e = 1e-9
    # low, its common question's part, alike, its part
    for name, low, part, alike, other, want, p3 in (
            ("twice, a third", 0.06 + e, 0.02 - e, 0.03, 0.03, HOLDS, "holds"), ("twice, more than a third", 0.06 + e, 0.02 + e, 0.03, 0.0, NONE, "holds"), ("just under twice", 0.06 - e, 0.0, 0.03 + e, 0.01 - e, OPEN_KEPT, "between"),
            ("low just at 0.03", 0.03 + e, 0.001, 0.01, 0.001, HOLDS, "holds"), ("low just under 0.03", 0.03 - e, 0.001, 0.01, 0.001, SMALL, "between"), ("the same, common question everything", 0.03 - e, 0.0299, 0.01, 0.001, SMALL, "between"),
            ("1.2, alike just under 0.03", 1.2 * (0.03 - e) - e, 0.0, 0.03 - e, 0.0, DROPPED, "against"), ("1.2, alike just over 0.03, a third", 1.2 * (0.03 + e) - e, 0.036, 0.03 + e, 0.01 - e, KEPT, "against"), ("point 8: more than a third", 1.2 * (0.03 + e) - e, 0.0, 0.03 + e, 0.01 + e, UNREST, "against"),
            ("low far better than alike", 0.001, 0.0, 0.05, 0.001, KEPT, "against"), ("both small", 0.002, 0.001, 0.002, 0.001, DROPPED, "against"), ("just over 1.2, alike under 0.03", 1.2 * 0.029 + e, 0.0, 0.029, 0.0, OPEN, "between"),
            ("point 9: just over 1.2, both over 0.03, a third", 1.2 * 0.03 + 2e-6, 0.036, 0.03 + 1e-6, 0.01, OPEN_KEPT, "between"), ("point 9: more than a third", 0.05, 0.0, 0.03 + e, 0.01 + e, OPEN_UNREST, "between"), ("point 9: alike just under 0.03", 0.05, 0.0, 0.03 - e, 0.0, OPEN, "between"), ("both under 0.03, 1.5", 0.015, 0.0, 0.01, 0.0, OPEN, "between")):
        r = judge(W.made_seeds({("net", "A", "low"): (low, part), ("net", "A", "alike"): (alike, other), ("table", "A", "low"): (9.0, 9.0)}))
        say(name, r["reading"] == want and r["P3"] == p3 and abs(r["ratio"] - low / alike) < 1e-9, f"{r['ratio']:.3f}: {r['reading']} (P3: {r['P3']})")
    say("the lines' own numbers count as reached", [reading(*x) for x in ((0.06, 0.03, 1 / 3, 1), (0.0, 0.03, 0, 1 / 3), (0.0, 0.03, 0, 0.34), (0.03, 0.02, 0, 0))] == [HOLDS, KEPT, UNREST, OPEN])
    x = judge(W.made_seeds({("net", "A", "low"): (0.08, 0.01), ("net", "A", "alike"): (0.02, 0.001)}), "avg")
    say("averaged weights go their own way", abs(x["low"]["error"] - 0.56) < 1e-9 and abs(x["low"]["common_share"] - 0.125) < 1e-9 and x["reading"] == HOLDS, f"{x['low']['error']:.2f}, share {x['low']['common_share']:.3f}")
    try:
        judge(W.made_seeds({("net", "A", "low"): (0.08, 0.01), ("net", "A", "alike"): (0.02, 0.001)}).query("not (common == 'low' and seed == 3)"))
        say("a missing seed", False)
    except AssertionError:
        say("a missing seed", True, "is refused")
    q = np.full((20, 1000, 4), 0.9)                                         # when does an answer go? seed 1 at pass 300 for good, seed 2 from 600 to 699, seed 3 at the last pass
    q[0, 299:, 3], q[1, 599:699, 3], q[2, 999, 3] = 0.1, 0.1, 0.1
    y = goes(q, 0.375)
    z, right = np.tile(np.array(G.exact("A", "low")), (20, 1000, 1)), G.exact("A", "low")
    z[:, :99, 3], z[:, 300:, 3], z[4, 99:300, 3] = 0, 0, 0                  # only passes 100 to 300 play exactly, and seed 5 never calls there
    n = np.zeros((20, 1000, 10), int)
    n[:, 99:300, 5], n[:, 98, 5], n[:, 300, 5], n[:, 99:300, 9] = 3, 500, 500, 2
    x = early(dict(player="net", cell="A", common="low", seeds=list(range(1, 21))), z, n)
    never = 0.5 * (1 - 4.8e-5) * (0.6 + 0.6 * (1 - 2 * right[2])) / 2       # by hand, as in t67_verdict.py
    say("passes 100 to 300", x.error.drop(4).abs().max() < 1e-15 and abs(x.error[4] - never) < 1e-12 and abs(x.seldom_part[4] - never) < 1e-12 and x.low.tolist() == [0.0] * 4 + [1.0] + [0.0] * 15 and (x.strong_seen == 3).all() and (x.bluffs_seen == 2).all(), f"exact play has no error there, never calling {x.error[4]:.4f}; the passes before and after don't count")
    say("when the answer goes", [y[k][:4] for k in ("first", "since", "late")] == [[300, 600, 1000, None], [300, None, 1000, None], [481, 100, 1, 0]], str({k: v[:4] for k, v in y.items()}))
    print(f"{sum(ok)} of {len(ok)} hold")
    C.write(HOME / "verdict-tested.json", json.dumps(all(ok)))
    return all(ok)


def goes(q, half):
    """For each seed: the first pass after which the seldom call is under half of right, the pass since when it has been so without a break up to pass 1,000, and how many of passes 520 to 1,000 it is"""
    under = q[..., 3] < half
    out = dict(first=[], since=[], late=[])
    for u in under:
        over = np.flatnonzero(~u)
        out["first"].append(int(np.argmax(u)) + 1 if u.any() else None)
        out["since"].append(None if not u[-1] else 1 if not len(over) else int(over[-1]) + 2)
        out["late"].append(int(u[W.FIRST - 1:].sum()))
    return out


def verdict():
    assert json.loads((HOME / "verdict-tested.json").read_text())
    d = [W.load(s) for s in ("net-A-low", "net-A-alike")]
    assert all(p["seeds"] == list(range(1, 21)) and p["passes"] == 1000 and p["all_settings"]["kind"] == "net" for p, *_ in d)
    seeds, passes = pd.DataFrame([r for x in d for r in W.seeds_of(*x)]), pd.concat([W.passes_of(*x) for x in d], ignore_index=True)
    W.save(seeds, "f7-seeds.csv")
    W.save(passes, "f7-by-pass.csv.gz")
    first = pd.concat([early(p, pol["last"][1], games) for p, pol, games in [*d, *(W.load(s, Q.OLD / "parts") for s in ("table-A-low", "table-A-alike"))]], ignore_index=True)
    first.to_csv(C.RESULTS / "f7-early.csv", index=False, float_format="%.10g", lineterminator="\n")
    half = G.exact("A", "low")[3] / 2
    when = {p["common"]: goes(pol["last"][1], half) for p, pol, _ in d}
    v = dict(last=judge(seeds), avg=judge(seeds, "avg"), when=when)
    C.write(C.RESULTS / "f7-verdicts.json", json.dumps(v, indent=1) + "\n")
    num, span = W.num, lambda b: f"{W.num(b[0])} to {W.num(b[1])}"
    out = ["# Follow-up F7: networks in the game that a table solves", "", "Written by `f7_verdict.py`. Errors over the range, passes 520 to 1,000, 20 seeds. Bands: 5 to 95% of redrawn seeds. The last policy decides; everything else stands beside it.", ""]
    rows = []
    for who, title in (("last", "**last**"), ("avg", "averaged")):
        x = v[who]
        rows.append([title, f"{num(x['ratio'])} ({span(x['band'])})", *(f"{num(x[c]['error'])} ({span(x[c]['band'])}; seeds {span(x[c]['seeds'])})" for c in ("low", "alike")), *(f"{100 * x[c]['common_share']:.0f}%" for c in ("low", "alike")), x["P3"], f"**{x['reading']}**"])
    out += W.grid(["Weights", "Low over alike", "Low", "Alike", "Common question's share, low", "alike", "P3", "Reading"], rows)
    old = pd.read_csv(C.RESULTS / "t67-seeds.csv")
    m = pd.concat([seeds, old[(old.cell == "A") & (old.player == "table")]])
    rows = []
    for (player, common, who), x in m.groupby(["player", "common", "who"], sort=False):
        right = G.exact("A", common)
        rows.append([player + (" (topic 67)" if player == "table" else ""), common, who, num(x.error.mean()), num(x.common_part.mean()), num(x.seldom_part.mean()), *(f"{x[c].mean():.4g} ({r:.4g})" for c, r in zip(PLACES, right)), num(x.strong_seen.mean()), num(x.bluffs_seen.mean()), int((x.low > 0).sum()), int((x.call < right[3] / 2).sum()), int((x.error >= 0.03).sum())])
    out += ["## Error by question, and what is played (right)", "", "*Under half:* seeds whose call in the seldom question is under half of right, at any of these passes / on their mean. *Seen* a pass, in the seldom question, by the last policies' games.", "",
            *W.grid(["Player", "Common", "Weights", "Error", "Common part", "Seldom part", "Bluff, common", "Call, common", "Bluff, seldom", "Call, seldom", "Strong hands seen", "Bluffs seen", "Under half: any pass", "on the mean", "Seeds at 0.03 or more"], rows)]
    rows = []
    for (player, common), x in first.groupby(["player", "common"], sort=False):
        right = G.exact("A", common)
        rows.append([player + (" (topic 67)" if player == "table" else ""), common, num(x.error.mean()), num(x.common_part.mean()), num(x.seldom_part.mean()), *(f"{x[c].mean():.4g} ({r:.4g})" for c, r in zip(PLACES, right)), num(x.strong_seen.mean()), num(x.bluffs_seen.mean()), int((x.low > 0).sum()), int((x.call < right[3] / 2).sum())])
    out += ["## The same over passes 100 to 300, last policy", "", *W.grid(["Player", "Common", "Error", "Common part", "Seldom part", "Bluff, common", "Call, common", "Bluff, seldom", "Call, seldom", "Strong hands seen", "Bluffs seen", "Under half: any pass", "on the mean"], rows)]
    for who, title in (("last", "last policy"), ("avg", "averaged weights")):
        x = passes[passes.who == who]
        block, rows = (x.t - 1) // 100, []
        for col, name, how in (("error", "Error", num), ("common_part", "Common part", num), ("seldom_part", "Seldom part", num), ("call", "Call, seldom", lambda z: f"{z:.2f}"), ("bluff", "Bluff, seldom", num), ("call_common", "Call, common", lambda z: f"{z:.2f}"), ("bluff_common", "Bluff, common", lambda z: f"{z:.2f}"),
                               ("low_seeds", "Seeds with a call under half of right", lambda z: f"{z:.1f}"), *([("strong_seen", "Strong hands seen", num), ("bluffs_seen", "Bluffs seen", num)] if who == "last" else [])):
            w = x.groupby(["common", block], sort=False)[col].mean().unstack()
            rows += [[name, c, *("–" if z != z else how(z) for z in w.loc[c].reindex(range(10)))] for c in ("low", "alike")]
        out += [f"## The course, {title}: means over seeds and blocks of 100 passes", "", *W.grid(["", "Common", *(f"{100 * b + 1}–{100 * b + 100}" for b in range(10))], rows)]
    x = seeds[seeds["who"] == "last"].set_index(["common", "seed"])
    out += ["## Every seed, last policy", "", "*First:* the first pass after which the seldom call is under half of right. *Since:* the pass since when it has been so up to pass 1,000. *Late:* how many of passes 520 to 1,000.", ""]
    for c in ("low", "alike"):
        out += W.grid([f"Seed, {c}", "Error", "Common part", "Seldom part", "Call", "Bluff", "First", "Since", "Late"], [[s, num(z.error), num(z.common_part), num(z.seldom_part), f"{z.call:.2f}", num(z.bluff), *("–" if when[c][k][s - 1] is None else when[c][k][s - 1] for k in ("first", "since", "late"))] for s in range(1, 21) for z in [x.loc[(c, s)]]])
    C.write(C.RESULTS / "f7-tables.md", "\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("test", "verdict"):
        sys.exit(__doc__)
    C.begin(f"verdict {sys.argv[1]}")
    with C.lock(20):
        good = dict(test=test, verdict=verdict)[sys.argv[1]]()
    sys.exit(good is False)
