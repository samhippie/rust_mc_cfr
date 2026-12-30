"""T56: reads the runs by the plan's lines (topics/theory/side-3/T56.md), once.
    th56_read.py factors      from the trial: what the rivals `size` and `bound` are multiplied by at each look -> results/th56-factors.csv
    th56_read.py trial|test   the lines
    th56_read.py check        the reader itself on made-up runs with planted misses
Reading over error, in logarithms. A reading: one run at one look. Bands (95%): games redrawn 4,000 times. Main games: small and large, looks 0.1 to 30 visits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path("F:/claude-hdd-scratch/theory/T56")
RESULTS = Path(__file__).resolve().parent.parent / "results"
COLUMNS = "group family game nodes arm seed look traversals visited g1 g2 t1 t2 h1 h2 c1 c2 size bound met places o1 o2 f1 f2 k1 k2 fresh_nodes sec_run sec_read sec_score sec_fresh".split()
LOOKS = (0.1, 0.3, 1, 3, 10, 30)
LOW, HIGH = 0.8, 1.5                                      # the error lies between LOW and HIGH times the reading: set on the trial
NAMES = {"told": "the reading", "size": "size of the sums x factor", "bound": "usual bound x factor", "online": "online gap (known)", "fresh": "fresh samples, as told", "between": "fresh samples, mean of told and crosswise", "half": "halves doubled"}


def load(kind):
    d = pd.read_csv(HOME / f"runs-{kind}.txt", sep=" ", names=COLUMNS)
    d["error"] = d.g1 + d.g2
    for name, c in (("told", "t"), ("half", "h"), ("online", "o"), ("fresh", "f"), ("cross", "k")):
        d[name] = d[c + "1"] + d[c + "2"]
    d["between"] = (d.fresh + d.cross) / 2
    first = d.groupby(["game", "arm", "seed"]).error.transform("first")
    d["settled"] = d.error <= 1e-9 * first
    return d


def logs(d, name):
    """log of reading over error. A reading of nothing counts as a thousandth"""
    return np.log(np.maximum(d[name] / d.error, 1e-3))


def factors():
    d = load("trial")
    d = d[(d.group != "rare") & ~d.settled]
    rows = [dict(arm=a, look=k, size=np.exp(-logs(x, "size").median()), bound=np.exp(-logs(x, "bound").median())) for (a, k), x in d.groupby(["arm", "look"])]
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "th56-factors.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


def redraw(table, what, rng, many=4000):
    """table: one row a game. what: rows -> number"""
    v = [what(table.iloc[rng.integers(0, len(table), len(table))]) for _ in range(many)]
    return what(table), np.quantile(v, .025), np.quantile(v, .975)


def show(x):
    return f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"


def verdicts(d, factor, rng, out=print):
    """All lines. Returns {line: yes|no|undecided}"""
    answer = {}
    d = d[~d.settled].copy()
    d = d.merge(factor.rename(columns={"size": "size_f", "bound": "bound_f"}), on=["arm", "look"], how="left")
    d["size"], d["bound"] = d["size"] * d.size_f, d.bound * d.bound_f
    main = d[d.group.isin(["small", "large"]) & d.look.isin(LOOKS)]
    mean = lambda x: float(np.exp(x.mean()))
    for arm in ("today", "ci", "es"):
        x = main[main.arm == arm]
        l = logs(x, "told")
        out(f"\n{arm}: {x.game.nunique()} games, {len(x)} readings")
        misses = []
        for k in LOOKS:
            v = l[x.look == k]
            by = v.groupby(x.game[x.look == k]).mean().to_frame()
            misses.append(np.exp(v.abs().median()))
            out(f"  {k:4} visits: miss {misses[-1]:.2f}, within 1.5 {(v.abs() <= np.log(1.5)).mean():4.0%}, reading over error {show(redraw(by, lambda t: mean(t.iloc[:, 0]), rng))}, furthest {np.exp(v.min()):.2f} and {np.exp(v.max()):.2f}, error {mean(np.log(x.error[x.look == k])):.1e}")
        near = (l.abs() <= np.log(1.5)).mean()
        gaps = {}
        for r in ("size", "bound", "online", "half") + (("fresh", "between") if arm == "today" else ()):
            g = (logs(x, r).abs() - l.abs()).groupby(x.game).mean().to_frame()
            gaps[r] = redraw(g, lambda t: mean(t.iloc[:, 0]), rng)
            m = [np.exp(logs(x[x.look == k], r).abs().median()) for k in LOOKS]
            out(f"  {NAMES[r]:42}: misses by {show(gaps[r])} times as much as the reading. Its miss by look {' '.join(f'{v:.2f}' for v in m)}")
        yes = max(misses) <= 1.25 and near >= .9 and gaps["size"][1] > 1
        no = max(misses) > 1.5 or gaps["size"][1] <= 1
        answer[f"reads its error, {arm}"] = "yes" if yes else "no" if no else "undecided"
        out(f"  within 1.5 times: {near:.1%} of all. LINE: {answer[f'reads its error, {arm}']}")
    x = main[main.arm == "today"]
    r = x.error / x.told
    inside = (r >= LOW) & (r <= HIGH)
    by = [inside[x.look == k].mean() for k in LOOKS]
    answer["band"] = "yes" if inside.mean() >= .9 and min(by) >= .8 else "no" if inside.mean() < .8 else "undecided"
    out(f"\nBand, today: the error lies between {LOW:.2f} and {HIGH} times the reading in {inside.mean():.1%} (below {(r < LOW).mean():.1%}, above {(r > HIGH).mean():.1%}), by look {' '.join(f'{v:.0%}' for v in by)}. LINE: {answer['band']}")
    for arm in ("today", "ci", "es"):
        x = d[(d.group == "rare") & (d.arm == arm) & d.look.isin(LOOKS)]
        l = logs(x, "told")
        m = [np.exp(l[x.look == k].abs().median()) for k in LOOKS]
        near = (l.abs() <= np.log(2)).mean()
        a = "no" if np.exp(l.min()) < 1 / 3 else "yes" if max(m) <= 1.5 and near >= .9 else "undecided"
        out(f"Rare huge losses, {arm}: {x.game.nunique()} games, miss by look {' '.join(f'{v:.2f}' for v in m)}, within 2 times {near:.0%}, lowest {np.exp(l.min()):.2f}, highest {np.exp(l.max()):.2f}" + (f". LINE: {a}" if arm == "today" else ""))
        if arm == "today":
            answer["rare"] = a
    # the sign
    table = pd.DataFrame({(arm, k): logs(main[(main.arm == arm) & (main.look == k)], "told").groupby(main.game).mean() for arm in ("today", "ci") for k in LOOKS})
    late = redraw(table[[("ci", k) for k in (3, 10, 30)]].dropna(), lambda t: mean(t.to_numpy()), rng)
    answer["too low once the learner answers"] = "yes" if late[2] < 1 else "no"
    out(f"\nThe sign. Independent draws, 3 to 30 visits, reading over error {show(late)}. LINE: {answer['too low once the learner answers']}")
    x = main[main.arm == "today"]
    f = redraw(logs(x, "fresh").groupby(x.game).mean().to_frame(), lambda t: mean(t.iloc[:, 0]), rng)
    answer["too high where nobody learns"] = "yes" if f[1] > 1 else "no"
    out(f"Fresh samples of plays that stand still, over error {show(f)}. LINE: {answer['too high where nobody learns']}")
    x = main[(main.arm == "ci") & main.look.isin((3, 10, 30))]
    h = redraw(logs(x, "half").groupby(x.game).mean().to_frame(), lambda t: mean(t.iloc[:, 0]), rng)
    answer["half the draws, doubled, read right"] = "yes" if h[1] >= .9 and h[2] <= 1.15 else "no" if h[1] > 1.15 or h[2] < .9 else "undecided"
    out(f"Halves doubled, independent draws, 3 to 30 visits, over error {show(h)}. LINE: {answer['half the draws, doubled, read right']}")
    two = table[[("today", 30), ("ci", 30)]].dropna()
    e = redraw(two, lambda t: mean(t.iloc[:, 0] - t.iloc[:, 1]), rng)
    answer["even draws read better late"] = "yes" if e[1] > 1 else "no" if e[2] < 1 else "undecided"
    out(f"At 30 visits, today's reading over error over that of independent draws {show(e)}. LINE: {answer['even draws read better late']}")
    return answer


def rest(d, out=print):
    out("\nWithout a line: large and huge trees below a tenth of a visit, and the huge ones, today's call")
    for (group, k), x in d[(d.arm == "today") & d.group.isin(["large", "huge"]) & ~d.settled].groupby(["group", "look"]):
        if group == "huge" or k < .1:
            l = logs(x, "told")
            out(f"  {group:5} {k:5} visits: reading over error " + " ".join(f"{v:.2f}" for v in np.exp(l.groupby(x.game).mean())) + f", error {np.exp(np.log(x.error).mean()):.1e}")
    x = d[d.group.isin(["small", "large"]) & ~d.settled]
    for arm in ("today", "ci"):
        for what, looks in (("0.1 visits", (.1,)), ("3 to 30 visits", (3, 10, 30))):
            y = x[(x.arm == arm) & x.look.isin(looks)]
            out(f"  {arm}, {what}, reading over error by family: " + ", ".join(f"{f} {np.exp(v.mean()):.2f}" for f, v in logs(y, "told").groupby(y.family)))
    out("Seconds, today, at 30 visits (medians over runs): the run so far, one reading, one exact scoring, fresh samples")
    for g, x in d[(d.arm == "today") & (d.look == 30) & d.group.isin(["large", "huge"])].groupby("game", sort=False):
        out(f"  {g:62} {x.nodes.iloc[0]:8} nodes {x.places.iloc[0]:7} places  {x.sec_run.median():8.3f} {x.sec_read.median():.6f} {x.sec_score.median():.5f} {x.sec_fresh.median():.3f}")
    out(f"left out, as the error had fallen below 1e-9 of its first value: {int(d.settled.sum())} of {len(d)} readings")


def check():
    """Made-up runs: 32 main games and 6 rare ones. The reading misses by a normal log with a planted size, so typical miss and shares are known"""
    rng = np.random.default_rng(1_116_060)
    for low, size, want in ((0.05, 0.12, "yes"), (0.05, 0.30, "undecided"), (0.05, 0.9, "no")):
        rows = []
        for i in range(38):
            for arm in ("today", "ci", "es"):
                for seed in range(3):
                    for k in LOOKS:
                        e = 1 / k * np.exp(rng.normal() * .1)
                        told = e * np.exp(-low + size * rng.normal())
                        rows.append(dict(group="rare" if i >= 32 else "large" if i >= 24 else "small", family="x", game=f"g{i}", nodes=1000, arm=arm, seed=seed, look=k, error=e, told=told, half=e, size=e * np.exp(.5 * rng.normal()), bound=e, online=e * 1.2, fresh=e * 1.1, cross=e, between=e, settled=False))
        d = pd.DataFrame(rows)
        a = verdicts(d, pd.DataFrame([dict(arm=a, look=k, size=1.0, bound=1.0) for a in ("today", "ci", "es") for k in LOOKS]), rng, out=lambda *_: None)
        l = logs(d[d.arm == "today"], "told")
        print(f"planted: low by {low}, spread {size}: typical miss {np.exp(l.abs().median()):.3f} (for a normal log about {np.exp(.6745 * size):.3f}), line {a['reads its error, today']} (wanted {want}); all: {a}")
        assert a["reads its error, today"] == want


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("factors", "check"):
        {"factors": factors, "check": check}[what]()
    else:
        d = load(what)
        for line, a in verdicts(d, pd.read_csv(RESULTS / "th56-factors.csv"), np.random.default_rng(1_116_050)).items():
            print(f"  {line}: {a}")
        rest(d)
