"""Topic 21's tables: results/t21-*.csv -> results/t21-tables.md

    python analysis/t21_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
NAMES = {"signal9": "signal:seed=9", "leduc+noise": "leduc+noise:0.1:953+skew:2:122"}
SPAN = {"signal9": 20.0}
out = []


def say(*lines):
    out.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *["| " + " | ".join(str(x) for x in r) + " |" for r in rows], "")


def level(d, col="nash_conv"):
    return np.log10(d[col])


def levels(d, rules, group="rule"):
    """A row per game and rule: the five copies and the median"""
    for g in NAMES:
        x = d[d.game == g]
        seeds = sorted(x.seed.unique())
        rows = []
        for r in rules:
            v = [level(x[(x[group] == r) & (x.seed == s)]).tolist() for s in seeds]
            rows.append([r, *[f"{a[0]:.2f}" if a else "" for a in v], f"**{np.median([a[0] for a in v if a]):.2f}**" if any(v) else ""])
        say(f"`{NAMES[g]}`", "")
        table(["", *[f"copy {s}" for s in seeds], "median"], rows)


say("# Topic 21: the two games no rule reliably solves", "", "Levels are log10 of NashConv: raw in the tables of runs by `lab run` (copies, P3, P4), over the payoff range in P1, P2 and the motion.", "")

runs = pd.concat([pd.read_csv(R / "t21-copies.csv"), pd.read_csv(R / "t21-parts.csv")])
end = runs[runs.steps == 50000]
say("## Copies and P3: five tie-breaking copies at 50,000 (raw)", "")
levels(end, ["UCF", "GTPOOL", "KEEP", "KEEP factor 2", "KEEP wait 10"])
rows = []
p = end.assign(l=level(end)).pivot_table(index=["game", "seed"], columns="rule", values="l")
for g in NAMES:
    x = p.loc[g]
    k = x.UCF.median() - x.KEEP.median()
    for r in ("GTPOOL", "KEEP", "KEEP factor 2", "KEEP wait 10"):
        a = x.UCF.median() - x[r].median()
        rows.append([f"`{NAMES[g]}`", r, f"{a:.2f}", f"{100 * (1 - a / k):.0f}%", f"{(x[r] < x.UCF).sum()} of 5", f"{(x[r] < x.KEEP).sum()} of 5" if r != "KEEP" else ""])
table(["Game", "Rule", "Lead over UCF, orders", "Of KEEP's lead lost", "Below UCF", "Below KEEP"], rows)

m = pd.read_csv(R / "t21-map.csv")
say("## P1: where the error is (NashConv over the range; the run's answer)", "")
say(f"LPs solved again on their basis: {m.exact.mean():.0%}. Swapping everything removes at least {m[m.nash_conv > 1e-12].share_all.min():.4%} where NashConv is above 1e-12.", "")
rows = []
for (g, rule, b, ref), x in m.groupby(["game", "rule", "budget", "reference"], sort=False):
    if rule == "GTPOOL" and ref == "interior":
        continue
    y = x[x.nash_conv > 1e-12]
    if not len(y):
        rows.append([f"`{NAMES[g]}`", rule, f"{b:,}", ref, "solved in every copy", *[""] * 7])
        continue
    rows.append([f"`{NAMES[g]}`", rule, f"{b:,}", ref + (f", {len(y)} copies unsolved" if len(y) < 5 else ""), ", ".join(f"{v:.2f}" for v in y.share), f"**{y.share.median():.2f}**", f"{y['share_0.5'].median():.2f}", f"{y.random_count_95.median():.2f}",
                 f"{y.random_reach_95.median():.2f}", f"{y.forward_share.median():.2f}", f"{y.backward.median():.0f} of {y.infosets.iloc[0]}", f"{y.changed.median():.0f}"])
table(["Game", "Rule", "Iterations", "Reference", "Share removed by the worst 10%, per copy", "median", "by the worst 50%", "random, same number: 95th percentile", "random, same reach: 95th percentile", "forward", "backward set for 80%", "infosets that differ at all"], rows)

q = pd.read_csv(R / "t21-motion.csv")
say("## How the strategies still move (medians over five copies)", "")
rows = []
for (g, rule, b), x in q.groupby(["game", "rule", "budget"], sort=False):
    rows.append([f"`{NAMES[g]}`", rule, f"{b:,}", f"{x.moving.median():.0f}", f"{x.step.median():.1e}", f"{x.nash_conv_last.median():.1e}", f"{x.nash_conv.median():.1e}", f"{x.restarts.median():.0f}", f"{x.alternating.median():.0f}", f"{x.flipping.median():.0f}",
                 f"{x.pace_1.median():.0%}" if x.pace_1.notna().any() else ""])
table(["Game", "Rule", "Iterations", "Infosets still moving", "their step per pass", "Last iterate", "Answer", "Restarts", "Alternating", "Flipping (growth's trigger)", "Not touched by the pace"], rows)

k = pd.read_csv(R / "t21-kicks.csv")
n = pd.read_csv(R / "t21-kicked.csv")
say("## P2: the sums multiplied by 10 once, after 10,000 iterations (over the range, at 50,000)", "")
say("Infosets in the target (worst 10% and alternating): " + "; ".join(f"`{NAMES[g]}` {', '.join(map(str, x.target))}" for g, x in n.groupby("game", sort=False)) + ".", "")
arms = ["none", "target", "moving", "fault", "joint", "all"]
allk = k
if (R / "t21-more.csv").exists():
    e = pd.read_csv(R / "t21-more.csv")
    allk = pd.concat([k, e[e.arm != "none"]])
    arms += ["shuffled", "rest", "still", "all x0.3", "all x3", "all x30"]
levels(allk[allk.budget == 50000], arms, "arm")
say("GTPOOL's and KEEP's medians there over the range: " + "; ".join(f"`{NAMES[g]}` " + ", ".join(f"{r} {p.loc[g][r].median() - np.log10(s):.2f}" for r in ("GTPOOL", "KEEP")) for g, s in {g: 10 ** np.median(level(end[(end.game == g) & (end.rule == 'UCF')]) - np.sort(level(k[(k.game == g) & (k.arm == 'none') & (k.budget == 50000)]).to_numpy())[2]) for g in NAMES}.items()) + ".", "")
rows = []
for g in NAMES:
    for a in arms:
        x = allk[(allk.game == g) & (allk.arm == a)]
        if len(x):
            z = x[x.budget == 50000]
            rows.append([f"`{NAMES[g]}`", a, f"{z.kicked.median():.0f}", f"{level(x[x.budget == 20000]).median():.2f}", f"{level(z).median():.2f}", f"{z.nash_conv_last.median():.1e}", f"{z.restarts.median():.0f}"])
table(["Game", "Kick", "Infosets", "Level at 20,000", "at 50,000", "Last iterate at 50,000", "Restarts"], rows)
t = pd.read_csv(R / "t21-tracks.csv")
if (R / "t21-more-tracks.csv").exists():
    t = pd.concat([t, pd.read_csv(R / "t21-more-tracks.csv")])
say("The kicked infosets' sums over the same run's sums without the kick (medians over copies of the median infoset; in brackets the share at least 2):", "")
rows = []
for (g, a), x in t.groupby(["game", "arm"], sort=False):
    z = x.groupby("offset")[["median", "at_least_2"]].median()
    rows.append([f"`{NAMES[g]}`", a, *[f"{v['median']:.1f} ({v.at_least_2:.0%})" for _, v in z.iterrows()]])
table(["Game", "Kick", "at once", "100 later", "1,000 later", "10,000 later"], rows)

late = pd.read_csv(R / "t21-late.csv")
z = late[late.steps == 50000]
say("## P4, stage 1: five new copies at 50,000 (raw)", "")
levels(z, ["UCF", "KEEP", "late GTPOOL", "late KEEP"])

f = R / "t21-half.csv.gz"
if f.exists():
    d = pd.read_csv(f)
    say("## P4, stage 2: half B, two tie-breaking copies", "", "Score: the better of the answer and the last iterate, over the range, not below 2e-15. Ratio of geometric means over the 96 games, 5 to 95% band over draws of one copy per game and rule.", "")
    d["score"] = np.log10(np.maximum(np.minimum(d.nash_conv, d.nash_conv_last) / d.range, 2e-15))
    rng, rows = np.random.default_rng(0), []

    def compare(x, a, b):
        A, B = (x[x.rule == r].pivot_table(index="game", columns="seed", values="score") for r in (a, b))
        B = B.loc[A.index]
        gap = (A.mean(axis=1) - B.mean(axis=1))
        a1, b1 = A.to_numpy(), B.to_numpy()
        pick = lambda v: v[np.arange(len(v)), rng.integers(0, v.shape[1], (4000, len(v)))].mean(1)  # noqa: E731
        lo, hi = 10 ** np.quantile(pick(a1) - pick(b1), [.05, .95])
        games = [10 ** gap.sample(frac=1, replace=True, random_state=k).mean() for k in range(2000)]
        return gap, 10 ** gap.mean(), lo, hi, np.quantile(games, [.025, .975]), int((A.max(axis=1) < B.min(axis=1) - .01).sum()), int((A.min(axis=1) > B.max(axis=1) + .01).sum())

    at = {s: x for s, x in ((s, d[(d.steps >= .97 * s) & (d.steps <= 1.001 * s)].sort_values("steps").drop_duplicates(["game", "seed", "rule"], keep="last")) for s in (5000, 10000, 20000))}
    for s, x in at.items():
        for a, b in (("late GTPOOL", "UCF"), ("late KEEP", "UCF"), ("KEEP", "UCF"), ("late KEEP", "KEEP")):
            gap, ratio, lo, hi, over, w, l = compare(x, a, b)
            rows.append([f"{s:,}", f"{a} / {b}", len(gap), f"**{ratio:.2f}** ({lo:.2f} to {hi:.2f})", f"{over[0]:.2f} to {over[1]:.2f}", w, l, f"{(gap > 1).sum()}, {(gap < -1).sum()}"])
    table(["Iterations", "Rules", "Games", "Ratio of NashConv", "95% with the games drawn again", "First better in both copies", "worse in both", "Games over 10x worse, better (means)"], rows)
    x = at[20000]
    solved = x.assign(done=x.score <= -11).groupby("rule").done.mean()
    say("Runs at 1e-11 of the range or below at 20,000: " + ", ".join(f"{r} {v:.0%}" for r, v in solved.items()) + ".", "")
    for a in ("late GTPOOL", "late KEEP", "KEEP"):
        gap, *_ = compare(x, a, "UCF")
        g = gap.sort_values()
        say(f"{a} against UCF at 20,000, largest gaps in orders: worse on " + ", ".join(f"`{i}` {v:+.1f}" for i, v in g.tail(6)[::-1].items()) + "; better on " + ", ".join(f"`{i}` {v:+.1f}" for i, v in g.head(6).items()) + ".", "")
        fam = gap.groupby(gap.index.str.extract(r"^([a-z\-]+)", expand=False)).agg(["size", "mean"])
        say("By family: " + ", ".join(f"{i} ({int(v['size'])}) {10 ** v['mean']:.2f}" for i, v in fam.iterrows()) + ".", "")

    say("Games where late KEEP and UCF differ by more than an order at 20,000, run on to 50,000 (level over the range, copies 1 and 2):", "")
    e = pd.read_csv(R / "t21-half-long.csv")
    e = e.sort_values("steps").groupby(["game", "seed", "rule"]).tail(1).pivot_table(index="game", columns=["rule", "seed"], values="score")
    y = x.pivot_table(index="game", columns=["rule", "seed"], values="score")
    pair = lambda z, i, q: f"{z.loc[i, (q, 1)]:.1f}, {z.loc[i, (q, 2)]:.1f}"  # noqa: E731
    table(["Game", "UCF at 20,000", "late KEEP at 20,000", "UCF at 50,000", "late KEEP at 50,000"], [[f"`{i}`", pair(y, i, "UCF"), pair(y, i, "late KEEP"), pair(e, i, "UCF"), pair(e, i, "late KEEP")] for i in e.index])

(R / "t21-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
