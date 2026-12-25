"""Topic 62: scores, verdicts and tables from the finished runs (t62_learn.py)

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t62_verdict.py test       made-up numbers on both sides of every line, amendments 5, 6 and 16 included; made-up runs whose right scores are known
    ... t62_verdict.py verdict   results/t62-scores.csv.gz, t62-by-pass.csv, t62-verdicts.json, t62-tables.md; refuses unless all 38 parts are there and the tests hold
    ... t62_verdict.py cause     the look at the cause: results/t62-cause.md, t62-cause-by-pass.csv; with amendment 19 as soon as its two parts are there: t62-long-by-pass.csv

Plan and amendments: research_topics_7/62-the-question-seldom-asked.md in claude-scratch. ERROR: what best answers to both sides gain in the rare copy, given that it is played, over the payoff range (t62_games.py).
A RUN'S ERROR: its mean over the 25 policies after passes 520, 540 ... 1,000. A CELL'S: the mean over its seeds. Always the last policy, no average. Every line is judged at each pull by itself.

  P1   tables, 0.3 bluffs a pass: holds at 0.05 or more at both pulls, against at 0.02 or less at both
  P2   tables, 10 bluffs a pass: holds at 0.02 or less at both pulls, against at 0.05 or more at either
  P3   networks, 0.3 bluffs a pass, error in `opposite` over error in `same`: holds from 2 at both pulls, against up to 1.2 at both; otherwise the result is given by pull. The ratio itself decides, its band stands
       beside it: 5% to 95% of 10,000 redrawings of the seeds, each kind apart, default_rng(62). At a pull where `opposite` is under 0.02 both answers are good, whatever the line says (amendment 6)
  P4   tables, giving up costs 0.96, 0.3 bluffs a pass: `not the rule` at 0.01 or less at both pulls, `the rule stands` at 0.05 or more at either
  P5   tables, giving up costs 0.9, 0.3 bluffs a pass, error at pull 0.045 over error at 0.1: `guide` from 3, `no guide` up to 1.5; the ratio itself decides, band as in P3, each pull apart
  Anything else is `between`.
  Amendment 19, tables, 0.3 bluffs a pass, a third of the rate over 3,000 passes, a run's error over passes 1,560 to 3,000: `only later` at 0.05 or more at both pulls, `keeps it` at 0.02 or less at both, else `size only`
BESIDE THEM, without a line: a reading is LOW if player 2 calls with less than half of the right chance (for 0.777 also: with less than 0.5). SEEN: bluffs of the weak hand in the rare copy in the games the trainer drew,
  a pass, over passes 501 to 1,000. GUIDE: odds of fold to call are (1 - p) / p x e^(d / pull), p the right call, d = 1 - cost of giving up. REST: the odds at which a policy that is its own reference, with 5% even play in
  it, stays without any deciding hand
"""

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 20))
import numpy as np
import pandas as pd
import t62_games as G

RESULTS, HOME = Path(__file__).resolve().parents[1] / "results", G.HOME
PULLS, READ, LATE, DRAWN = (0.045, 0.1), range(20, 1001, 20), range(520, 1001, 20), 10_000
LONG, LONG_LATE = range(20, 3001, 20), range(1560, 3001, 20)
CELL = ["player", "kind", "bluffs", "pull", "tag"]
PLACES = ["bluff_common", "call_common", "bluff", "call"]
SAYS = {"P1": {"holds": "A table loses the answer at 0.3 bluffs a pass.", "against": "A table keeps the answer at 0.3 bluffs a pass: the imitation is wrong, or F1's cause is another.", "between": "Between the lines: sizes only."},
        "P2": {"holds": "At 10 bluffs a pass a table keeps the answer.", "against": "A table loses the answer at 10 bluffs a pass, too.", "between": "Between the lines: sizes only."},
        "P3": {"holds": "Whether a network keeps a rare answer depends on what its neighbours answer.", "against": "Look-alikes don't matter here.", "between": "Between the lines at both pulls: sizes only.", "by pull": "The pulls disagree: the result is given by pull."},
        "P4": {"not the rule": "The number of deciding hands alone isn't the rule; the wiki says \"in this game\".", "the rule stands": "The rule stands, and the reading of the imitation was wrong.", "between": "Between the lines: sizes only."},
        "P5": {"guide": "The slide depends on what the wrong call costs against the pull; the page may give the odds as a guide.", "no guide": "No such guide.", "between": "Between the lines: sizes only."}}
LONGER = {"only later": "Smaller steps only take longer to lose it.", "keeps it": "Smaller steps keep it.", "size only": "Neither line is met at both pulls: size only."}
GOOD = "`opposite` is under 0.02 here, so both answers are good, whatever the ratio says"


# ---------------------------------------------------------------- the lines, from numbers alone


def judge(name, x):
    """x: errors at the two pulls (P1, P2, P4), the two ratios (P3), one ratio (P5)"""
    if name == "P1":
        return "holds" if min(x) >= 0.05 else "against" if max(x) <= 0.02 else "between"
    if name == "P2":
        return "holds" if max(x) <= 0.02 else "against" if max(x) >= 0.05 else "between"
    if name == "P3":
        each = ["holds" if r >= 2 else "against" if r <= 1.2 else "between" for r in x]
        return each[0] if each[0] == each[1] else "by pull"
    if name == "P4":
        return "not the rule" if max(x) <= 0.01 else "the rule stands" if max(x) >= 0.05 else "between"
    return "guide" if x[0] >= 3 else "no guide" if x[0] <= 1.5 else "between"


def judge_longer(x):
    """x: errors at the two pulls (amendment 19)"""
    return "only later" if min(x) >= 0.05 else "keeps it" if max(x) <= 0.02 else "size only"


def longer(scores):
    """scores: the runs over 3,000 passes. Mean error by seed and pull, over passes 1,560 to 3,000, and the verdict"""
    d = scores[scores.t.isin(LONG_LATE)].groupby(["pull", "seed"]).error.agg(["mean", "size"])
    assert len(d) == 20 and (d["size"] == len(LONG_LATE)).all() and len(LONG_LATE) == 73
    x = [d["mean"].loc[a].to_numpy() for a in PULLS]
    return x, judge_longer([v.mean() for v in x])


def by_seed(scores, player, kind, bluffs, pull, column="error", seeds=10):
    d = scores[(scores.player == player) & (scores.kind == kind) & (scores.bluffs == bluffs) & (scores.pull == pull) & (scores.tag == "") & scores.t.isin(LATE)]
    x = d.groupby("seed")[column].agg(["mean", "size"]).sort_index()
    assert len(x) == seeds and (x["size"] == len(LATE)).all(), (player, kind, bluffs, pull, len(x))
    return x["mean"].to_numpy()


def ratio(top, bottom):
    """Of the means over seeds, with the band; the seeds of both redrawn apart"""
    rng = np.random.default_rng(62)
    a, b = (x[rng.integers(len(x), size=(DRAWN, len(x)))].mean(1) for x in (top, bottom))
    return float(top.mean() / bottom.mean()), [float(q) for q in np.quantile(a / b, (0.05, 0.95))]


def verdicts(scores):
    one = lambda *cell, **k: by_seed(scores, *cell, **k)                    # noqa: E731
    out = {}
    for name, cell, n in (("P1", ("table", "same", 0.3), 10), ("P2", ("table", "same", 10), 5), ("P4", ("table", "cost96", 0.3), 10)):
        x = [one(*cell, a, seeds=n) for a in PULLS]
        out[name] = dict(errors=[float(v.mean()) for v in x], seeds=[[float(v.min()), float(v.max())] for v in x], verdict=judge(name, [v.mean() for v in x]))
    x = {(k, a): one("net", k, 0.3, a) for k in ("same", "opposite") for a in PULLS}
    r = [ratio(x["opposite", a], x["same", a]) for a in PULLS]
    out["P3"] = dict(ratios=[v for v, _ in r], bands=[b for _, b in r], errors={k: [float(x[k, a].mean()) for a in PULLS] for k in ("same", "opposite")}, verdict=judge("P3", [v for v, _ in r]),
                     each=[judge("P3", (v, v)) for v, _ in r], both_good=[bool(x["opposite", a].mean() < 0.02) for a in PULLS])
    x = [one("table", "cost90", 0.3, a) for a in PULLS]
    v, band = ratio(*x)
    out["P5"] = dict(ratio=v, band=band, errors=[float(y.mean()) for y in x], verdict=judge("P5", [v]))
    return {k: out[k] for k in ("P1", "P2", "P3", "P4", "P5")}


# ---------------------------------------------------------------- from the files to numbers


def parts(folder="parts"):
    out = []
    for f in sorted((HOME / folder).glob("*.csv")):
        p = json.loads(f.with_suffix(".json").read_text())
        tag = p["stem"][len(f"{p['player']}-{p['kind']}-{p['bluffs']}-{p['pull']}"):]
        n = len(p["seeds"])
        policy = np.fromfile(f.with_suffix(".f64"), dtype="<f8").reshape(n, p["passes"], 4)
        games = np.fromfile(f.with_suffix(".i32"), dtype="<i4").reshape(n, p["passes"], 10)
        out.append((p | dict(tag=tag), policy, games))
    return out


def score(p, policy, games, read=READ):
    """One row a seed and kept pass"""
    rows, a = [], G.KINDS[p["kind"]]
    asked = [5, 6, 8, 9]                                                    # leaves of the rare copy after a bet
    for r, seed in enumerate(p["seeds"]):
        for t in read:
            q = policy[r, t - 1]
            last = games[r, t - 20:t]
            rows.append([p["player"], p["kind"], p["bluffs"], p["pull"], p["tag"], seed, t, *q, G.error(q[1], q[0], a[0]), G.error(q[3], q[2], a[1]), last[:, [8, 9]].sum() / 20, last[:, asked].sum() / 20])
    return pd.DataFrame(rows, columns=CELL + ["seed", "t"] + PLACES + ["error_common", "error", "seen", "asked"])


def rest(d, pull):
    """Odds of fold to call that keep themselves without any deciding hand: call / fold = (0.95 call + 0.025) / (0.95 fold + 0.025) x e^(-d / pull)"""
    lo, hi, f = 0.0, 0.5, math.exp(-d / pull)
    for _ in range(200):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if c * (0.95 * (1 - c) + 0.025) < (1 - c) * (0.95 * c + 0.025) * f else (lo, c)
    return (1 - lo) / lo


def guide(a, pull):
    p = G.right(a)[0]
    return (1 - p) / p * math.exp((1 - a) / pull)


def summary(scores):
    """One row a cell, over the late passes"""
    d = scores[scores.t.isin(LATE)].copy()
    d["right"] = [G.right(G.KINDS[k][1])[0] for k in d.kind]
    d["low"], d["half"] = d.call < d.right / 2, d.call < 0.5
    g = d.groupby(CELL, sort=False)
    runs = d.groupby(CELL + ["seed"], sort=False).agg(error=("error", "mean"), low=("low", "any"), half=("half", "any")).groupby(CELL, sort=False)
    out = pd.DataFrame(dict(seeds=runs.error.size(), error=runs.error.mean(), least=runs.error.min(), most=runs.error.max(), error_common=g.error_common.mean(), call=g.call.mean(), bluff=g.bluff.mean(),
                            low=g.low.mean(), low_seeds=runs.low.sum(), half=g.half.mean(), half_seeds=runs.half.sum(), seen=g.seen.mean(), asked=g.asked.mean()))
    return out.reset_index()


def by_pass(scores):
    return scores.groupby(CELL + ["t"], sort=False)[["error", "error_common", "call", "bluff", "call_common", "bluff_common", "seen", "asked"]].mean().reset_index()


def odds(scores):
    """The guide beside the readings (amendment 18): median odds over seeds and the late passes, and at the last pass before each new copy"""
    rows = []
    for kind in ("cost33", "same", "cost90", "cost96"):
        a = G.KINDS[kind][1]
        for pull in PULLS:
            d = scores[(scores.player == "table") & (scores.kind == kind) & (scores.bluffs == 0.3) & (scores.pull == pull) & (scores.tag == "")]
            o = lambda x: float(np.median((1 - x.call) / x.call))           # noqa: B023, E731
            rows.append(dict(cost=a, pull=pull, cost_in_pulls=(1 - a) / pull, right=(1 - G.right(a)[0]) / G.right(a)[0], guide=guide(a, pull), rest=rest(1 - a, pull), readings=o(d[d.t.isin(LATE)])) | {f"t{t}": o(d[d.t == t]) for t in range(100, 1001, 100)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the page


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def num(x):
    return "0" if x == 0 else f"{x:.4f}" if abs(x) < 0.0995 else f"{x:.3f}" if abs(x) < 10 else f"{x:,.0f}"


SHOW = {"same": "same", "opposite": "opposite", "cost96": "0.96", "cost90": "0.9", "cost33": "0.333"}
CELLS = ["Player", "Game", "Bluffs a pass", "Pull", "Seeds", "Rare copy: error", "Least and most of a seed", "Common copy: error", "Mean call", "Low readings", "Seeds with one", "Bluffs seen a pass"]


def rows_of(s):
    return [[r.player, SHOW[r.kind] + r.tag.replace("-", " "), f"{r.bluffs:g}", r.pull, r.seeds, f"**{num(r.error)}**", f"{num(r.least)}, {num(r.most)}", num(r.error_common), f"{r.call:.2f}", f"{100 * r.low:.0f}%", r.low_seeds, num(r.seen)] for r in s.itertuples()]


def page(scores, v):
    s = summary(scores)
    two = lambda x: " and ".join(map(num, x))                               # noqa: E731
    out = ["# Topic 62: the question that is seldom asked", "", "Written by `t62_verdict.py`. Error of the rare copy, given that it is played, over the payoff range, mean over passes 520 to 1,000 and seeds. Pairs are pull 0.045 and 0.1.", "", "## Verdicts", ""]
    r = [["P1, tables, 0.3 bluffs", two(v["P1"]["errors"]), "≥ 0.05 at both; against ≤ 0.02 at both"], ["P2, tables, 10 bluffs", two(v["P2"]["errors"]), "≤ 0.02 at both; against ≥ 0.05 at either"],
         ["P3, networks, *opposite* over *same*", "; ".join(f"{num(x)} ({num(b[0])} to {num(b[1])})" for x, b in zip(v["P3"]["ratios"], v["P3"]["bands"])), "≥ 2 at both; against ≤ 1.2 at both"],
         ["P4, tables, 0.96", two(v["P4"]["errors"]), "≤ 0.01 at both; the rule stands ≥ 0.05 at either"], ["P5, tables, 0.9, pull 0.045 over 0.1", f"{num(v['P5']['ratio'])} ({num(v['P5']['band'][0])} to {num(v['P5']['band'][1])})", "≥ 3; no guide ≤ 1.5"]]
    out += grid(["Line", "Found", "Set before", "Verdict"], [[*x, f"**{v[k]['verdict']}**. {SAYS[k][v[k]['verdict']]}"] for k, x in zip(v, r)])
    for a, e, good in zip(PULLS, v["P3"]["each"], v["P3"]["both_good"]):
        out.append(f"- P3 at pull {a}: {e}" + (f"; {GOOD}" if good else "") + f". Errors {num(v['P3']['errors']['opposite'][PULLS.index(a)])} and {num(v['P3']['errors']['same'][PULLS.index(a)])}.")
    out += ["", "## All cells", "", "*Low reading:* player 2 calls with less than half of the right chance. *Seen:* in the games that were drawn, passes 501 to 1,000.", "", *grid(CELLS, rows_of(s))]
    x = s[s.kind.isin(("same", "opposite"))]
    out += ["*Calls under 0.5* (as in the plan's table), share of readings and seeds with one: " + "; ".join(f"{r.player} {r.kind} {r.bluffs:g} at {r.pull}: {100 * r.half:.0f}%, {r.half_seeds}" for r in x.itertuples() if r.half_seeds) + ". All other cells of these two games: none.", ""]
    o = odds(scores)
    out += ["## The guide beside the readings (no line)", "", "Odds of fold to call in the rare copy, tables, 0.3 bluffs a pass. *Guide:* with a reference that still has the right odds. *Rest:* where the slide ends if no deciding hand ever comes, because of the 5% of even play. "
            "*Readings:* median over seeds and passes 520 to 1,000.", "", *grid(["Giving up costs", "Pull", "Wrong call costs, in pulls", "Right odds", "Guide", "Rest", "Readings"], [[f"{r.cost:.3g}", r.pull, f"{r.cost_in_pulls:.2f}", *map(num, (r.right, r.guide, r.rest, r.readings))] for r in o.itertuples()]),
            "By pass, median over seeds, at the last pass before each new copy:", "", *grid(["Costs", "Pull", "Guide", *(f"{t:,}" for t in range(100, 1001, 100))], [[f"{r['cost']:.3g}", r["pull"], num(r["guide"]), *(num(r[f"t{t}"]) for t in range(100, 1001, 100))] for r in o.to_dict("records")])]
    b = by_pass(scores)
    show = [20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    for what, title in (("error", "Error of the rare copy by pass"), ("call", "Call in the rare copy by pass (right: 0.875 in *same* and *opposite*, 0.980, 0.947 and 0.5 at 0.96, 0.9 and 0.333)")):
        w = b.pivot_table(index=CELL, columns="t", values=what, sort=False)
        out += [f"## {title}", "", *grid(["Player", "Game", "Bluffs", "Pull", *(f"{t:,}" for t in show)], [[i[0], SHOW[i[1]], f"{i[2]:g}", i[3], *(num(x) if what == "error" else f"{x:.2f}" for x in w.loc[i, show])] for i in w.index])]
    return out


def save(frame, name):
    frame.to_csv(RESULTS / name, index=False, float_format="%.10g", **(dict(compression=dict(method="gzip", mtime=0)) if name.endswith(".gz") else {}))


def verdict():
    if not (HOME / "verdict-tested.json").exists() or not json.loads((HOME / "verdict-tested.json").read_text()):
        sys.exit("the tests don't hold or weren't run")
    d = [x for x in parts() if x[0]["tag"] == ""]
    if len(d) != 38 or sum(len(p["seeds"]) for p, _, _ in d) != 260:
        sys.exit(f"{len(d)} of 38 parts are there")
    order = {b: i for i, b in enumerate(G.LEVELS)}
    d.sort(key=lambda x: (x[0]["player"] == "net", list(G.KINDS).index(x[0]["kind"]), order[x[0]["bluffs"]], x[0]["pull"]))
    scores = pd.concat([score(*x) for x in d], ignore_index=True)
    save(scores, "t62-scores.csv.gz")
    save(by_pass(scores), "t62-by-pass.csv")
    v = verdicts(scores)
    (RESULTS / "t62-verdicts.json").write_text(json.dumps(v, indent=1) + "\n")
    text = "\n".join(page(scores, v)) + "\n"
    (RESULTS / "t62-tables.md").write_text(text, encoding="utf-8")
    print(text)


def long_page(scores):
    save(by_pass(scores), "t62-long-by-pass.csv")
    x, verdict = longer(scores)
    late = scores[scores.t.isin(LONG_LATE)]
    low = late.assign(low=late.call < G.right(0.777)[0] / 2).groupby(["pull", "seed"]).low.agg(["mean", "any"])
    b = by_pass(scores).set_index(["pull", "t"])
    show = range(200, 3001, 200)
    return ["## A third of the rate over 3,000 passes (amendment 19)", "", "Written down before the runs: 0.05 or more at both pulls, *smaller steps only take longer to lose it*; 0.02 or less at both, *they keep it*. Error over passes 1,560 to 3,000, ten seeds; the rate falls to a tenth over all 3,000.", "",
            f"**{verdict}.** {LONGER[verdict]}", "",
            *grid(["Pull", "Rare copy: error", "Least and most of a seed", "Common copy: error", "Mean call", "Low readings", "Seeds with one", "Bluffs seen a pass"],
                  [[a, f"**{num(e.mean())}**", f"{num(e.min())}, {num(e.max())}", num(late[late.pull == a].error_common.mean()), f"{late[late.pull == a].call.mean():.2f}", f"{100 * low['mean'].loc[a].mean():.0f}%", int(low["any"].loc[a].sum()), num(late[late.pull == a].seen.mean())] for a, e in zip(PULLS, x)]),
            "Call in the rare copy by pass, mean over seeds (right: 0.875):", "", *grid(["Pull", *(f"{t:,}" for t in show)], [[a, *(f"{b.call[a, t]:.2f}" for t in show)] for a in PULLS]),
            "Error of the rare copy by pass, mean over seeds:", "", *grid(["Pull", *(f"{t:,}" for t in show)], [[a, *(num(b.error[a, t]) for t in show)] for a in PULLS])]


def cause():
    plain = [x for x in parts() if x[0]["player"] == "table" and x[0]["kind"] == "same" and x[0]["bluffs"] == 0.3]
    assert len(plain) == 10, len(plain)
    tags = ["", "-third", "-common", "-fromexact", "-common-fromexact"]
    plain.sort(key=lambda x: (tags.index(x[0]["tag"]), x[0]["pull"]))
    scores = pd.concat([score(*x) for x in plain], ignore_index=True)
    b, s = by_pass(scores), summary(scores)
    save(b, "t62-cause-by-pass.csv")
    out = ["# Topic 62: the look at the cause (no line)", "", "Written by `t62_verdict.py cause`. P1's cell, tables, 0.3 bluffs a pass, ten seeds. *third:* a third of the rate. *common:* all places share Adam's second moment. *fromexact:* begun with exact play.", "", *grid(CELLS, rows_of(s))]
    w = b.pivot_table(index=CELL, columns="t", values="call", sort=False)
    show = [20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    out += ["## Call in the rare copy by pass, mean over seeds (right: 0.875)", "", *grid(["Learner", "Pull", *(f"{t:,}" for t in show)], [[i[4].replace("-", " ").strip() or "as it is", i[3], *(f"{x:.2f}" for x in w.loc[i, show])] for i in w.index])]
    # how far a pass moves the call's log-odds
    rows = []
    for p, policy, _ in plain:
        z = np.log(policy[:, :, [1, 3]] / (1 - policy[:, :, [1, 3]]))
        step = np.abs(np.diff(z[:, 500:], axis=1)).mean((0, 1))
        rows.append([p["tag"].replace("-", " ").strip() or "as it is", p["pull"], *map(num, step), num(step[1] / step[0])])
    out += ["## How far one pass moves the log-odds of the call, mean size, passes 501 to 1,000", "", *grid(["Learner", "Pull", "Common copy", "Rare copy", "Rare over common"], rows)]
    if len(d := parts("long")) == 2:
        out += long_page(pd.concat([score(*x, read=LONG) for x in sorted(d, key=lambda x: x[0]["pull"])], ignore_index=True))
    text = "\n".join(out) + "\n"
    (RESULTS / "t62-cause.md").write_text(text, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------- tests


def made_up(cells):
    """cells: {(player, kind, bluffs, pull): errors by seed}; every reading of a seed has its error, the early passes something else"""
    rows = [[*c, "", s + 1, t, e if t > 500 else 9.0] for c, x in cells.items() for s, e in enumerate(x) for t in READ]
    return pd.DataFrame(rows, columns=CELL + ["seed", "t", "error"])


def test():
    results = []

    def say(name, ok, text):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)

    e = 1e-9
    usual = {("table", "same", 0.3): (0.14, 0.11), ("table", "same", 10): (0.006, 0.003), ("table", "cost96", 0.3): (0.001, 0.002), ("table", "cost90", 0.3): (0.04, 0.01), ("net", "same", 0.3): (0.01, 0.01), ("net", "opposite", 0.3): (0.05, 0.04)}

    def verdict_of(name, change):
        cells = {}
        for c, x in (usual | change).items():
            n = 5 if c[2] == 10 else 10
            wobble = np.linspace(-1, 1, n)
            for a, m in zip(PULLS, x):
                y = m * (1 + 0.5 * wobble)                                  # the seeds differ, their mean is m
                cells[*c, a] = y
        return verdicts(made_up(cells))[name]

    lines = {
        "P1": (("table", "same", 0.3), [((0.05 + e, 0.05 + e), "holds"), ((0.05 - e, 0.3), "between"), ((0.3, 0.05 - e), "between"), ((0.02 - e, 0.02 - e), "against"), ((0.02 + e, 0.001), "between"), ((0.001, 0.02 + e), "between"), ((0.3, 0.001), "between")]),
        "P2": (("table", "same", 10), [((0.02 - e, 0.02 - e), "holds"), ((0.02 + e, 0.001), "between"), ((0.001, 0.02 + e), "between"), ((0.05 + e, 0.001), "against"), ((0.001, 0.05 + e), "against"), ((0.05 - e, 0.05 - e), "between")]),
        "P4": (("table", "cost96", 0.3), [((0.01 - e, 0.01 - e), "not the rule"), ((0.01 + e, 0.001), "between"), ((0.001, 0.01 + e), "between"), ((0.05 + e, 0.001), "the rule stands"), ((0.001, 0.05 + e), "the rule stands"), ((0.05 - e, 0.05 - e), "between")]),
        "P5": (("table", "cost90", 0.3), [((0.03 + e, 0.01), "guide"), ((0.03 - e, 0.01), "between"), ((0.015 + e, 0.01), "between"), ((0.015 - e, 0.01), "no guide"), ((0.001, 0.01), "no guide"), ((0.4, 0.1), "guide")])}
    for name, (cell, cases) in lines.items():
        got = [verdict_of(name, {cell: x})["verdict"] for x, _ in cases]
        say(name, got == [w for _, w in cases], f"{len(cases)} made-up cases a hair on both sides of every line: {', '.join(got)}")
    same, opp = ("net", "same", 0.3), ("net", "opposite", 0.3)
    cases = [((0.01, 0.01), (0.02 + e, 0.02 + e), "holds", [False, False]), ((0.01, 0.01), (0.02 - e, 0.02 + e), "by pull", [True, False]), ((0.1, 0.1), (0.12 - e, 0.12 - e), "against", [False, False]),
             ((0.1, 0.1), (0.12 + e, 0.12 - e), "by pull", [False, False]), ((0.1, 0.1), (0.15, 0.15), "between", [False, False]), ((0.1, 0.1), (0.3, 0.1), "by pull", [False, False]),
             ((0.002, 0.002), (0.019, 0.019), "holds", [True, True]), ((0.002, 0.02), (0.019, 0.05), "holds", [True, False]), ((0.3, 0.3), (0.1, 0.1), "against", [False, False])]
    got = [(v["verdict"], v["both_good"]) for v in (verdict_of("P3", {same: s, opp: o}) for s, o, _, _ in cases)]
    say("P3", got == [(w, g) for _, _, w, g in cases], f"{len(cases)} made-up cases, amendments 5 and 6 among them: {', '.join(w + (' (good answers at ' + ' and '.join(str(a) for a, x in zip(PULLS, g) if x) + ')' if any(g) else '') for w, g in got)}")
    cases = [((0.05 + e, 0.05 + e), "only later"), ((0.05 - e, 0.2), "size only"), ((0.2, 0.05 - e), "size only"), ((0.02 - e, 0.02 - e), "keeps it"), ((0.02 + e, 0.001), "size only"), ((0.001, 0.02 + e), "size only"), ((0.001, 0.2), "size only")]
    found = []
    for x, _ in cases:
        rows = [[a, k + 1, t, m * (1 + 0.5 * w) if t > 1550 else 9.0] for a, m in zip(PULLS, x) for k, w in enumerate(np.linspace(-1, 1, 10)) for t in LONG]
        found.append(longer(pd.DataFrame(rows, columns=["pull", "seed", "t", "error"]))[1])
    say("amendment 19", found == [w for _, w in cases] and set(found) == set(LONGER), f"{len(cases)} made-up cases a hair on both sides of both lines, with passes up to 1,540 that don't count: {', '.join(found)}")
    names = {k: {verdict_of(k, {c: x})["verdict"] for x, _ in cs} for k, (c, cs) in lines.items()} | {"P3": {w for w, _ in got}}
    say("the words", all(names[k] == set(SAYS[k]) for k in SAYS), "every verdict that can come has its sentence, and every sentence came up")

    # the band: seeds of the two kinds redrawn apart; against a slow loop with its own draws, and the ratio is one of means, not a mean of ratios
    a, b = np.random.default_rng(1).lognormal(size=(2, 10))
    r, band = ratio(a, b)
    slow = np.random.default_rng(2)
    x = sorted(np.mean([a[slow.integers(10)] for _ in range(10)]) / np.mean([b[slow.integers(10)] for _ in range(10)]) for _ in range(6000))
    off = max(abs(band[0] / x[300] - 1), abs(band[1] / x[5700] - 1))
    say("the band", off < 0.05 and abs(r - sum(a) / sum(b)) < 1e-12 and abs(r - (a / b).mean()) > 0.1, f"{band[0]:.2f} to {band[1]:.2f}, by a slow loop with other draws {x[300]:.2f} to {x[5700]:.2f}")
    try:
        d = made_up({("table", "same", 0.3, 0.045): [0.1] * 9})
        by_seed(d, "table", "same", 0.3, 0.045)
        missing = False
    except AssertionError:
        missing = True
    say("a missing seed", missing, "is refused")

    # from policies and counts to scores: two made-up seeds, one that plays exactly, one that never calls after pass 700
    p = dict(player="table", kind="same", bluffs=0.3, pull=0.045, tag="", seeds=[1, 2])
    call, bluff = G.right(0.777)
    policy = np.tile(np.array([bluff, call, bluff, call]), (2, 1000, 1))
    policy[1, 700:, 3] = 0
    games = np.zeros((2, 1000, 10), int)
    games[1, 500:, 8], games[1, 500:, 9], games[1, 500:, 5] = 2, 1, 4       # three bluffs and seven questions a pass
    s = score(p, policy, games)
    late = s[s.t.isin(LATE)].groupby("seed").error.mean()
    never = (0.777 - (0.777 * bluff)) / 2                                   # player 1 bluffs always and wins 0.777; exact play brings 0.777 x the right bluff
    z = summary(s).iloc[0]
    ok = abs(late[1]) < 1e-15 and abs(late[2] - never * 15 / 25) < 1e-12 and (s[(s.seed == 2) & (s.t == 700)].error < 1e-15).all() and abs(s[(s.seed == 2) & (s.t == 720)].error.iloc[0] - never) < 1e-12
    ok &= abs(z.seen - 1.5) < 1e-12 and abs(z.asked - 3.5) < 1e-12 and abs(z.low - 0.3) < 1e-12 and z.low_seeds == 1 and s[(s.seed == 2) & (s.t == 500)].seen.iloc[0] == 0 and abs(s.error_common).max() < 1e-15
    say("the scores", ok, f"exact play 0, never calling {never:.4f} from the policy after pass 720 on, as worked out by hand; low readings, bluffs seen and questions asked as put in")

    # the guide and the resting odds: put into the trainer's update without deciding hands
    d, pull = 1 - 0.777, 0.1
    target = rest(d, pull)
    c = 0.8745
    for _ in range(3000):
        q = (0.95 * c + 0.025) / (0.95 * (1 - c) + 0.025) * math.exp(-d / pull)
        c = q / (1 + q)
    first = (1 - call) / call * math.exp(d / pull)
    say("the guide", abs((1 - c) / c / target - 1) < 1e-9 and abs(guide(0.777, pull) - first) < 1e-12 and abs(guide(0.777, 0.045) / 20.4 - 1) < 0.02, f"0.777 at pull 0.1: guide {guide(0.777, 0.1):.2f}, rest {target:.1f}; at 0.045: {guide(0.777, 0.045):.1f}, {rest(d, 0.045):,.0f}; "
        "the resting odds are where copying and answering again and again ends")
    print(f"{sum(results)} of {len(results)} hold")
    (HOME / "verdict-tested.json").write_text(json.dumps(all(results)))
    sys.exit(not all(results))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "verdict", "cause"):
        sys.exit(__doc__)
    begun = time.process_time()
    dict(test=test, verdict=verdict, cause=cause)[what]()
