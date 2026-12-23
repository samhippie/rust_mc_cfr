"""Topic 34's tables, from results/t34-*.csv(.gz) -> results/t34-tables.md

    python analysis/t34_tables.py

A gain is the geometric mean over seeds and games of one configuration's NashConv over another's, on the seeds both have; its band
(5% to 95%) draws the games again.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import t34_runs as runs

OUT, RNG = ["# Topic 34: every draw spread, and the strategy held still", ""], np.random.default_rng(34)
OLD, REC, OS = runs.OLD, runs.REC, runs.OS
SHARES = pd.read_csv(RESULTS / "t34-shares.csv").set_index("game")


def say(*lines):
    OUT.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def read(what):
    d = pd.read_csv(RESULTS / f"t34-{what}.csv.gz")
    d["log"] = np.log(d.nash_conv.clip(1e-15))
    return d


def gains(d, worse, better):
    """Per game, the mean log ratio of `worse` over `better` on common seeds, and its standard error"""
    a, b = (d[d.config == " ".join(c)].set_index(["game", "seed"]).log for c in (worse, better))
    x = (a - b).dropna().groupby("game")
    return x.mean(), x.sem()


def text(x):
    q = np.quantile(x.to_numpy()[RNG.integers(len(x), size=(10000, len(x)))].mean(axis=1), [.05, .95])
    return f"{np.exp(x.mean()):.2f} ({np.exp(q[0]):.2f} to {np.exp(q[1]):.2f})"


def line(name, d, worse, better):
    x, se = gains(d, worse, better)
    sure = (x < 0) & (-x > 3 * se)
    return [name, f"**{text(x)}**", f"{np.exp(x.median()):.2f}", f"{(x < 0).sum()} of {len(x)}", sure.sum(), f"{np.exp(-x.min()):.2f}x, `{x.idxmin()}`"]


HEAD = ["Gain", "Mean (90% band over games)", "Median game", "Games that lose", "by 3 standard errors", "Worst loss"]


def family(g):
    return g.split(":")[0]


if (RESULTS / "t34-tune.csv.gz").exists():
    d = read("tune")
    say("## Choosing H on half B", "", f"{d.game.nunique()} games, 10^7 nodes, 8 seeds. Gains over the same rule with independent draws.", "")
    rows = []
    for rule in (REC, OLD):
        base = (rule, OS.format(""), "1000")
        rows.append(line(f"`{rule}` `+even:each`", d, base, (rule, OS.format("+even:each"), "1000")))
        level = {}
        for h in runs.HOLDS:
            c = (rule, OS.format("+even:all"), runs.held(h))
            rows.append(line(f"`{rule}` `+even:all`, H = {h}", d, base, c))
            level[h] = gains(d, base, c)[0].mean()
        say(f"- `{rule}`: best H is **{max(level, key=level.get)}**.")
    say("")
    table(HEAD, rows)

if (RESULTS / "t34-fresh.csv.gz").exists():
    d = read("fresh")
    say("## Fresh games", "", f"{d.game.nunique()} games, 10^7 nodes.", "")
    es, each, opp = ("cfr", "es", "1"), ("cfr", "es+even:each", "1"), ("cfr", "es+even:opp", "30/hold:30")
    now = (REC, OS.format(""), "1000")
    pairs = [("**P1** `cfr`: everything over `+even:each`", each, opp), ("`cfr`: `+even:each` over independent", es, each), ("`cfr`: everything over independent", es, opp)]
    for name, rule in (("P2r", REC), ("P2", OLD)):
        h = runs.held(runs.CHOSEN[rule])
        base, even, full, hold = (rule, OS.format(""), "1000"), (rule, OS.format("+even:each"), "1000"), (rule, OS.format("+even:all"), h), (rule, OS.format(""), h)
        pairs += [(f"**{name}** `{rule}`: everything over `+even:each`", even, full), (f"**{name}** `{rule}`: everything over independent", base, full),
                  (f"`{rule}`: `+even:each` over independent", base, even), (f"{'**P3** ' if rule == OLD else ''}`{rule}`: the hold alone, independent draws", base, hold)]
    pairs += [("the old default with `+even:each` over the recommended rule as it is", now, (OLD, OS.format("+even:each"), "1000")),
              ("the old default with everything over the recommended rule as it is", now, (OLD, OS.format("+even:all"), runs.held(runs.CHOSEN[OLD]))),
              ("the old default with everything over the recommended rule with everything", (REC, OS.format("+even:all"), runs.held(runs.CHOSEN[REC])), (OLD, OS.format("+even:all"), runs.held(runs.CHOSEN[OLD]))),
              ("`cfr`, external, with everything over the recommended rule as it is", now, opp)]
    kind = pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game").pure
    pure = d.game.map(kind).astype(bool)
    table(HEAD, [line(n, d, a, b) for n, a, b in pairs])
    say("### By kind of game", "", f"E4's test (plain CFR's last iterate after 5,000 full passes under 10^-12 of the range) finds a pure equilibrium in {kind.sum()} of the "
        f"{len(kind)} games. Half B, where H was chosen, has none of these. The split was made after seeing the table above.", "")
    for name, x in (("mixed", d[~pure]), ("pure", d[pure])):
        say(f"**{x.game.nunique()} {name} games**", "")
        table(HEAD, [line(n, x, a, b) for n, a, b in pairs])
    kinds = pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game")
    d["rel"], d["rel_last"] = d.nash_conv / d.game.map(kinds.range), d.nash_conv_last / d.game.map(kinds.range)
    say("NashConv over the payoff range (geometric means, cut at 10^-15), and the share of the pure games' runs whose last iterate is under 10^-12:", "")
    rows = []
    for c, x in d.groupby("config"):
        cells = [np.exp(np.log(x[k][pure[x.index] == p].clip(1e-15)).mean()) for p in (False, True) for k in ("rel", "rel_last")]
        rows.append([f"`{c}`", *(f"{v:.1e}" for v in cells), f"{(x.rel_last[pure[x.index]] < 1e-12).mean():.0%}"])
    table(["Configuration", "Mixed: average", "last iterate", "Pure: average", "last iterate", "Pure: runs solved by the last iterate"], rows)
    say("Everything over independent draws, by family, mixed games only (the recommended rule, the old default, `cfr` with external sampling):", "")
    d = d[~pure]
    cols = [gains(d, (r, OS.format(""), "1000"), (r, OS.format("+even:all"), runs.held(runs.CHOSEN[r])))[0] for r in (REC, OLD)] + [gains(d, es, opp)[0]]
    fam = cols[0].index.map(family)
    table(["Family", "Games", "Recommended", "Old default", "`cfr`, external"], [[f, (fam == f).sum(), *(f"{np.exp(c[c.index.map(family) == f].mean()):.2f}" for c in cols)] for f in sorted(set(fam))])
    speed = d.assign(rate=d.touches / d.seconds / 1e6).groupby("config").rate.median()
    say("Median million nodes a second (runs side by side):", "")
    table(["Configuration", "Speed"], [[f"`{c}`", f"{v:.1f}"] for c, v in speed.items()])

if (RESULTS / "t34-short.csv.gz").exists():
    f, x = read("fresh"), read("short")
    d = pd.concat([f, x])
    pure = d.game.map(pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game").pure).astype(bool)
    say("## Little or no hold (added after seeing the fresh games' results; no verdict)", "", "Every draw spread. Gains over the same rule with independent draws, 8 seeds.", "")
    rows = []
    for rule, h in ((REC, 1), (REC, runs.CHOSEN[REC]), (OLD, 1), (OLD, 10), (OLD, runs.CHOSEN[OLD])):
        base, c = (rule, OS.format(""), "1000"), (rule, OS.format("+even:all"), runs.held(h))
        for name, y in (("mixed", d[~pure]), ("pure", d[pure]), ("all", d)):
            rows.append(line(f"`{rule}`, H = {h}, {name}", y, base, c))
    for h in (1, 10, runs.CHOSEN[OLD]):
        for name, y in (("mixed", d[~pure]), ("pure", d[pure]), ("all", d)):
            rows.append(line(f"`{OLD}`, H = {h}, over the recommended rule as it is, {name}", y, (REC, OS.format(""), "1000"), (OLD, OS.format("+even:all"), runs.held(h))))
    table(HEAD, rows)

if (RESULTS / "t34-rare.csv.gz").exists():
    d = read("rare")
    say("## P4: rarely visited chance nodes", "", f"{d.game.nunique()} games, 10^6 nodes, 32 seeds.", "")
    rows = []
    for rule, base, others in (("cfr", ("cfr", "es", "1"), ["es+common", "es+even:each", "es+even:each:depth", "es+even:opp:depth"]),
                               (REC, (REC, OS.format(""), "1000"), [OS.format(e) for e in ("+common", "+even:each", "+even:each:depth", "+even:all:depth")])):
        for e in others:
            rows.append(line(f"{'**P4** ' if e == 'es+even:each:depth' else ''}`{rule}` `{e}` over independent", d, base, (rule, e, base[2])))
        a, b = (("es+common", "es+even:each:depth") if rule == "cfr" else (OS.format("+common"), OS.format("+even:each:depth")))
        rows.append(line(f"`{rule}`: streams per depth over `+common`", d, (rule, a, base[2]), (rule, b, base[2])))
    table(HEAD, rows)

if (RESULTS / "t34-budgets.csv.gz").exists():
    d, f = read("budgets"), read("fresh")
    d = pd.concat([d, f[f.game.isin(d.game.unique()) & f.config.isin(d.config.unique())]])
    say("## Other budgets", "", f"{d.game.nunique()} of the fresh games. Gains over independent draws.", "")
    rows = []
    kind = pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game").pure
    say(f"Pure among them: {', '.join(f'`{g}`' for g in sorted(d.game.unique()) if kind[g])}.", "")
    for rule, base, others in ((REC, (REC, OS.format(""), "1000"), [(REC, OS.format("+even:each"), "1000"), (REC, OS.format("+even:all"), runs.held(runs.CHOSEN[REC]))]),
                               ("cfr", ("cfr", "es", "1"), [("cfr", "es+even:each", "1"), ("cfr", "es+even:opp", "30/hold:30")])):
        for c in others:
            for name, y in (("mixed", d[~d.game.map(kind)]), ("pure", d[d.game.map(kind)])):
                rows.append([f"`{' '.join(c)}`", f"{name} ({y.game.nunique()})", *(text(gains(y[y.budget == n], base, c)[0]) for n in (10**6, 10**7, 10**8))])
    table(["Configuration", "Games", "10^6 nodes", "10^7", "10^8"], rows)

if (RESULTS / "t34-short.csv.gz").exists():
    now, choices = (REC, OS.format(""), "1000"), [(REC, OS.format("+even:each"), "1000"), (REC, OS.format("+even:all"), "1000"), (REC, OS.format("+even:all"), runs.held(1000)),
                                                   (OLD, OS.format("+even:each"), "1000"), (OLD, OS.format("+even:all"), "1000"), (OLD, OS.format("+even:all"), runs.held(10)), (OLD, OS.format("+even:all"), runs.held(250))]
    kinds = pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game")
    f = pd.concat([read("fresh"), read("short")])
    best = f.assign(log=np.log((np.minimum(f.nash_conv, f.nash_conv_last) / f.game.map(kinds.range)).clip(1e-12)))
    pure = f.game.map(kinds.pure).astype(bool)
    say("## Every choice over the recommended rule as it is", "", "The last three columns score a run by the better of its average and last iterate, as E5 did, cut at 10^-12 of the range.", "")
    b = read("tune")
    table(["Configuration", "Half B, average", "Fresh, mixed, average", "Fresh, pure, average", "Fresh, mixed, better of the two", "Fresh, pure, better", "Games that lose by 3 standard errors, better"],
          [[f"`{' '.join(c)}`", text(gains(b, now, c)[0]), text(gains(f[~pure], now, c)[0]), text(gains(f[pure], now, c)[0]), text(gains(best[~pure], now, c)[0]), text(gains(best[pure], now, c)[0]),
            int((lambda x, se: ((x < 0) & (-x > 3 * se)).sum())(*gains(best, now, c)))] for c in choices])

if (RESULTS / "t34-rare.csv.gz").exists():
    d = read("rare")
    e4 = pd.read_csv(RESULTS / "e4-targets.csv").drop_duplicates("game").set_index("game").degenerate.astype(bool)
    pure = d.game.map(pd.concat([e4, pd.read_csv(RESULTS / "t34-kinds.csv").set_index("game").pure]).groupby(level=0).first()).astype(bool)
    say("## P4 by kind of game", "")
    base = ("cfr", "es", "1")
    parts = [("mixed duels", d[~pure & d.game.str.startswith("duel")]), ("pure duels", d[pure & d.game.str.startswith("duel")]), ("Goofspiel", d[d.game.str.startswith("goof")])]
    table(["`cfr` over `es`", *(f"{n} ({x.game.nunique()})" for n, x in parts)],
          [[f"`{e}`", *(text(gains(x, base, ("cfr", e, "1"))[0]) for _, x in parts)] for e in ("es+common", "es+even:each", "es+even:each:depth", "es+even:opp:depth")])

(RESULTS / "t34-tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("wrote results/t34-tables.md")
