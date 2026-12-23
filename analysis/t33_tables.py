"""Topic 33's tables: results/t33-*.csv.gz -> results/t33-tables.md

    python analysis/t33_tables.py [null]     null: only UCF against itself and the stuck games (before the kicks are run)

Score: the better of the answer and the last iterate, over the range, not below 1e-13 (1e-11 and 2e-15 beside it). Ratio: geometric mean
over games of NashConv, a game's level being the mean of copies 3 and 4; the interval (95%) draws the games again.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t33_runs as T  # noqa: E402

R, CUTS = ROOT / "results", (1e-13, 1e-11, 2e-15)
out = []


def say(*lines):
    out.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *["| " + " | ".join(str(x) for x in r) + " |" for r in rows], "")


def levels(d, budget, cut=1e-13):
    """Level per game (rows) and rule, copy (columns)"""
    x = T.at(d, budget)
    return x.assign(level=T.level(x, cut)).pivot_table(index="game", columns=["rule", "seed"], values="level")


def ratio(gap, draws=4000):
    g, rng = gap.to_numpy(), np.random.default_rng(33)
    lo, hi = np.quantile(g[rng.integers(0, len(g), (draws, len(g)))].mean(1), [.025, .975])
    return 10 ** g.mean(), 10 ** lo, 10 ** hi


def cell(gap):
    return "{:.2f} ({:.2f} to {:.2f})".format(*ratio(gap))


def read(name):
    f = R / f"t33-{name}.csv.gz"
    return pd.read_csv(f) if f.exists() else None


ucf, kicks, rest, more, two = (read(x) for x in ("ucf", "kicks", "rest", "stuck", "two"))
info = T.games().set_index("game")
main = info.index[info.set == "main"]
other = info.index[info.set == "other"]
only = sys.argv[1:] == ["null"]
ARMS = ["kick", "kick 1000", "late KEEP"]


def pairs(budget, cut):
    """UCF's copies 1, 2 against 3, 4, then every arm against UCF, on copies 3 and 4: gap per game"""
    u = levels(ucf, budget, cut)["UCF"]
    base = u[[3, 4]].mean(axis=1)
    yield "UCF, copies 1 and 2", u[[1, 2]].mean(axis=1) - base, u[[1, 2]], u[[3, 4]]
    if kicks is not None and not only:
        k = levels(kicks, budget, cut)
        for a in ARMS:
            yield a, k[a].mean(axis=1) - base, k[a], u[[3, 4]]


say("# Topic 33: one kick on ordinary games", "")
x = T.at(ucf, 50000)
say(f"{x.game.nunique()} games, UCF on {x.seed.nunique()} copies. Ranges from {x.range.min():.3g} to {x.range.max():.3g}.", "")
early = levels(ucf, 5000)["UCF"][[1, 2]].min(axis=1)
unsolved = early.index[early > -11]
for budget in (20000, 50000):
    say(f"## The new games at {budget:,}: against UCF on copies 3 and 4", "")
    rows = []
    for name, games in (("main (194)", main), (f"main, not solved by UCF at 5,000 ({len(main.intersection(unsolved))})", main.intersection(unsolved)), (f"other families ({len(other)})", other)):
        cuts = {c: list(pairs(budget, c)) for c in CUTS}
        for i, (a, gap, A, B) in enumerate(cuts[1e-13]):
            g, A, B = gap[games], A.loc[games], B.loc[games]
            rows.append([name, a, f"**{cell(g)}**", *[cell(cuts[c][i][1][games]) for c in CUTS[1:]], f"{(A <= -11).to_numpy().mean():.1%}, {(B <= -11).to_numpy().mean():.1%}",
                         f"{(g < -1).sum()} / {(g > 1).sum()}", f"{(A.max(axis=1) < B.min(axis=1) - .01).sum()} / {(A.min(axis=1) > B.max(axis=1) + .01).sum()}"])
    table(["Games", "Rule", "Ratio, cut at 1e-13", "at 1e-11", "at 2e-15", "Runs solved: it, UCF", "Over 10x better / worse", "Better / worse in both copies"], rows)
    rows = []
    for f in ("duel", "signal", "liars-dice", "leduc"):
        g = main[info.family[main] == f]
        rows.append([f"{f} ({len(g)})", *[cell(p[1][g]) for p in pairs(budget, 1e-13)]])
    table(["Family", *[p[0] for p in pairs(budget, 1e-13)]], rows)
    if kicks is not None and not only:
        for a, gap, *_ in pairs(budget, 1e-13):
            g = gap[main].sort_values()
            say(f"{a}: worse on " + ", ".join(f"`{i}` {v:+.1f}" for i, v in g.tail(6)[::-1].items() if v > .3) + "; better on " + ", ".join(f"`{i}` {v:+.1f}" for i, v in g.head(6).items() if v < -.3) + ".", "")

if kicks is not None and not only:
    say("## On the way: ratio to UCF on the 194 games, cut at 1e-13", "", "Every arm is UCF itself until its kick or first growth. In brackets the interval over games, then the share of runs solved.", "")
    rows = []
    for b in (1000, 2000, 3000, 5000, 7000, 10000, 14000, 20000, 35000, 50000):
        ps = list(pairs(b, 1e-13))
        rows.append([f"{b:,}", f"{(ps[0][3].loc[main] <= -11).to_numpy().mean():.1%}", *[f"{cell(g[main])}, {(A.loc[main] <= -11).to_numpy().mean():.1%}" for _, g, A, _ in ps]])
    table(["Iterations", "UCF solved", *[p[0] for p in ps]], rows)

say("## P4: games where UCF is stuck (above 1e-8 on copies 1 and 2 at 50,000)", "")
found = [(ucf[ucf.game.isin(main)], kicks), *([(rest, more)] if rest is not None else [])]
rows, gaps = [], []
for u, k in found:
    ids = T.stuck(u)
    lv = levels(u, 50000)
    if k is not None and not only and len(ids):
        lk = levels(k, 50000)
        base = lk["UCF"] if "UCF" in lk.columns.get_level_values(0) else lv["UCF"][[3, 4]]
    for g in ids:
        row = [f"`{g}`", ", ".join(f"{lv.loc[g, ('UCF', s)]:.1f}" for s in (1, 2))]
        if k is not None and not only:
            row += [", ".join(f"{v:.1f}" for v in base.loc[g]), *[", ".join(f"{v:.1f}" for v in lk.loc[g][a]) if a in lk.columns.get_level_values(0) else "" for a in ARMS]]
            gaps.append({a: base.loc[g].mean() - lk.loc[g][a].mean() for a in ARMS if a in lk.columns.get_level_values(0)})
        rows.append(row)
say(f"{len(rows)} games.", "")
table(["Game", "UCF, copies 1 and 2", "UCF, copies 3 and 4", *ARMS][:len(rows[0]) if rows else 2], rows)
if gaps:
    q = pd.DataFrame(gaps)
    say("Orders gained on UCF, median over these games: " + ", ".join(f"{a} {q[a].median():.2f} (above 0.3 on {(q[a] > .3).sum()} of {len(q)})" for a in q) + ".", "")

if two is not None and not only:
    say("## P1 and P3: the two unsolved games, copies 6 to 10, at 50,000", "")
    lv = levels(two, 50000, 2e-15)
    for g in dict.fromkeys(two.game):
        table([f"{g}", *[f"copy {s}" for s in (6, 7, 8, 9, 10)], "median", "solved"], [[a, *[f"{v:.1f}" for v in lv.loc[g, a]], f"**{lv.loc[g, a].median():.1f}**", f"{(lv.loc[g, a] <= -11).sum()} of 5"] for a in dict.fromkeys(two.rule)])
    t = pd.read_csv(R / "t33-track.csv.gz")
    say("The infosets' sums over those of the run without a kick (medians over copies): median infoset, [10% to 90%], share below half.", "")
    q = t[t.rule != "none"].groupby(["game", "rule", "offset"], sort=False)[["low", "median", "high", "below_half"]].median().reset_index()
    rows = []
    for (g, a), z in q.groupby(["game", "rule"], sort=False):
        z = z.sort_values("offset")
        rows.append([g, a, *[f"{10 ** v['median']:.2g} [{10 ** v.low:.2g} to {10 ** v.high:.2g}], {v.below_half:.0%}" for _, v in z.iterrows()]])
    table(["Game", "Rule", "At 5,000 (after a kick there)", "6,000", "6,001", "7,000", "10,000"], rows)

text = "\n".join(out) + "\n"
if only:
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
else:
    (R / "t33-tables.md").write_text(text, encoding="utf-8", newline="\n")
