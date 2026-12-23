"""Topic 35's tables, from results/t35-*.csv(.gz) -> results/t35-tables.md

    python analysis/t35_tables.py

Gains and bands as in analysis/t34_tables.py: the geometric mean over seeds and games of one configuration's NashConv over another's.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "analysis")]
import t34_tables as t34  # noqa: E402  (writes topic 34's tables again, unchanged)
import t35_runs as runs  # noqa: E402

RESULTS, OUT = ROOT / "results", ["# Topic 35: the new sampled rule on unused games", ""]
t34.OUT = OUT                                                              # its `say` and `table` write here from now on
say, table, gains, text, line, HEAD = t34.say, t34.table, t34.gains, t34.text, t34.line, t34.HEAD
NOW, A = runs.NOW, runs.A


def read(name):
    d = pd.read_csv(RESULTS / name)
    return d.assign(log=np.log(d.nash_conv.clip(1e-15)))


if (RESULTS / "t35-tune.csv.gz").exists():
    old = pd.concat([read(f"t34-{w}.csv.gz") for w in ("tune", "fresh", "short")]).drop_duplicates(["game", "config", "seed"])
    d = read("t35-tune.csv.gz")
    d = pd.concat([d, old[old.game.isin(d.game.unique())]])
    settled = d.game.isin(runs.old_settled())
    say("## Choosing C", "", "Half B (80 unsettled games) and topic 34's 90 settled ones, 8 seeds, 10^7 nodes. Gains over the recommended rule.", "")
    rows, level = [], {}
    for name, c in [("A (hold 10)", A), *((f"C = {c}", runs.growing(c)) for c in runs.CS)]:
        u, s = gains(d[~settled], NOW, c)[0], gains(d[settled], NOW, c)[0]
        level[name] = (u.mean() + s.mean()) / 2
        rows.append([name, text(u), text(s), f"{np.exp(level[name]):.2f}"])
    table(["Hold", "Unsettled", "Settled", "Both kinds equally"], rows)
    say(f"Best C: **{max((k for k in level if k[0] == 'C'), key=level.get)}**.", "")

if (RESULTS / "t35-new.csv.gz").exists():
    d, g = read("t35-new.csv.gz"), pd.read_csv(RESULTS / "t35-games.csv").set_index("game")
    B = runs.growing(runs.CHOSEN)
    kinds = d.game.map(g.settled).astype(bool)
    say("## New games", "", f"{(~g[g['set'] == 'new'].settled).sum()} unsettled and {g[g['set'] == 'new'].settled.sum()} settled games, 16 seeds, 10^7 nodes.", "")
    pairs = [("**P1** A over the recommended rule", NOW, A), ("**P2** B over A", A, B), ("B over the recommended rule", NOW, B)]
    best = d.assign(log=np.log((np.minimum(d.nash_conv, d.nash_conv_last) / d.game.map(g.range)).clip(1e-12)))
    for title, x in (("Average strategy", d), ("Better of average and last strategy, cut at 10^-12 of the range", best)):
        say(f"**{title}**", "")
        table(HEAD, [line(f"{n}, {k}", y, a, b) for n, a, b in pairs for k, y in (("unsettled", x[~kinds]), ("settled", x[kinds]), ("all", x))])
    x, se = gains(d, NOW, A)
    bad = x.index[(x < 0) & (-x > 3 * se)]
    say("Worse by 3 standard errors under A: " + (", ".join(f"`{n}` ({np.exp(-x[n]):.2f}x)" for n in bad) or "none") + ".", "")
    say("By family (A and B over the recommended rule):", "")
    xs = {k: gains(d, NOW, c)[0] for k, c in (("A", A), ("B", B))}
    rows = [[f, "settled" if s else "unsettled", len(i), *(f"{np.exp(xs[k][i].mean()):.2f}" for k in xs)] for (f, s), i in g[g["set"] == "new"].groupby(["family", "settled"]).groups.items()]
    table(["Family", "Kind", "Games", "A", "B"], rows)
    say("## Size or visits", "", "Unsettled games. Visits: of the median chance node in the run's budget, expected.", "")
    parts = [(d[~kinds], 1.0, "new, 10^7")]
    if (RESULTS / "t35-large.csv.gz").exists():
        big = read("t35-large.csv.gz")
        parts += [(big[big.budget == n], n / 1e7, f"larger, 10^{e}") for n, e in ((10**7, 7), (10**8, 8))]
    pts = pd.concat([pd.DataFrame({"A": gains(y, NOW, A)[0], "B": gains(y, NOW, B)[0]}).assign(nodes=lambda t: g.nodes[t.index], visits=lambda t, k=k: g.visits[t.index] * k, chance=lambda t: g.chance[t.index],
                                                                                          family=lambda t: g.family[t.index], part=name, budget=1e7 * k) for y, k, name in parts])
    pts["per_node"] = pts.budget / pts.nodes
    for key, cuts, label in (("nodes", [0, 100, 500, 3000, 10000, 1e9], "Tree nodes"), ("visits", [0, 30, 300, 3000, 30000, 300000, 1e12], "Visits of the median chance node")):
        rows = []
        for lo, hi in zip(cuts, cuts[1:]):
            y = pts[(pts[key] > lo) & (pts[key] <= hi)]
            if len(y):
                rows.append([f"{lo:,.0f} to {hi:,.0f}" if hi < 1e9 else f"above {lo:,.0f}", len(y), *(text(y[k]) for k in ("A", "B"))])
        table([label, "Games and budgets", "A", "B"], rows)
    n = pts[pts.part == "new, 10^7"]
    rows = [[k, *(f"{spearmanr(n[v], n[k])[0]:.2f}" for v in ("nodes", "visits", "chance"))] for k in ("A", "B")]
    say("Rank correlation of the gain on the new unsettled games with:", "")
    table(["", "tree nodes", "visits of the median chance node", "chance's share of the variance"], rows)
    def partial(x, y, z):
        x, y, z = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
        rest = [v - np.polyval(np.polyfit(z, v, 1), z) for v in (x, y)]
        return np.corrcoef(*rest)[0, 1]
    say("The same with the other of the two held fixed (partial rank correlation): " + "; ".join(
        f"{k}: size {partial(n[k], n.nodes, n.visits):.2f}, visits {partial(n[k], n.visits, n.nodes):.2f}" for k in ("A", "B")) + ".", "")
    if len(parts) == 3:
        x, y = (pts[pts.part == p] for p in ("larger, 10^7", "larger, 10^8"))
        say(f"The larger games with ten times the budget: A gains more in {(y.A > x.A.reindex(y.index)).sum()} of {len(y)}, B in {(y.B > x.B.reindex(y.index)).sum()}.", "")

if (RESULTS / "t35-large.csv.gz").exists():
    say("## Larger games", "", "4 seeds.", "")
    pairs = [("A over the recommended rule", NOW, A), ("B over the recommended rule", NOW, B), ("B over A", A, B)]
    table(HEAD, [line(f"{n}, 10^{e} nodes", big[big.budget == m], a, b) for n, a, b in pairs for m, e in ((10**7, 7), (10**8, 8))])
    x = {(k, m): gains(big[big.budget == m], NOW, c)[0] for k, c in (("A", A), ("B", B)) for m in (10**7, 10**8)}
    level = np.exp(big[big.config == " ".join(NOW)].groupby(["game", "budget"]).log.mean().unstack())
    table(["Game", "Tree nodes", "Visits at 10^8", "Recommended rule's NashConv at 10^8", "A at 10^7", "A at 10^8", "B at 10^7", "B at 10^8"],
          [[f"`{n}`", f"{g.nodes[n]:,}", f"{g.visits[n] * 10:,.0f}", f"{level[10**8][n]:.1e}", *(f"{np.exp(x[k][n]):.2f}" for k in x)] for n in g[g["set"] == "large"].index])

if (RESULTS / "t35-refs.csv.gz").exists():
    refs = read("t35-refs.csv.gz")
    PLAIN, NOISY = runs.PLAIN, runs.NOISY
    f = pd.concat([d, refs[refs.game.isin(d.game.unique())]])
    kinds, dice = f.game.map(g.settled).astype(bool), f.game.str.startswith("liars")
    say("## Where the gain comes from (added after seeing the above; no verdict)", "", "The variant for noisy games is `/predict/guess:base:0.3`, the plain old default `dcfr:2:0.5:1`, both with ordinary draws.", "",
        "**New games**, 8 seeds for the two references", "")
    table(HEAD, [line(f"{n}, {k}", y, a, b) for n, a, b in (("The noisy variant over the recommended rule", NOW, NOISY), ("A over the noisy variant", NOISY, A), ("B over the noisy variant", NOISY, B)) for k, y in
                 (("unsettled", f[~kinds]), ("settled", f[kinds]), ("dice", f[dice]), ("all but dice", f[~dice]))])
    b = pd.DataFrame({"NOW": gains(f, NOW, A)[0], "NOISY": gains(f, NOISY, A)[0]})
    worst = b.min(axis=1)
    say(f"A over the better of the two rules in each game: unsettled {text(worst[~g.settled[worst.index].astype(bool)])}, settled {text(worst[g.settled[worst.index].astype(bool)])}, "
        f"behind in {(worst < 0).sum()} of {len(worst)}.", "")
    say(f"A over the recommended rule without the dice games: unsettled {text(b.NOW[~g.settled[b.index].astype(bool) & ~b.index.str.startswith('liars')])}, settled {text(b.NOW[g.settled[b.index].astype(bool) & ~b.index.str.startswith('liars')])}.", "")
    y = f[dice]
    table(["New dice games", "Gain"], [[n, text(gains(y, a, c)[0])] for n, a, c in (("the plain old default over the recommended rule", NOW, PLAIN), ("A over the plain old default", PLAIN, A))])
    big = pd.concat([big, refs[refs.game.isin(big.game.unique())]])
    say("**Larger games**, gains over each game's best rule with ordinary draws (of the recommended one, the noisy variant and the plain old default), 4 seeds", "")
    rows, tot = [], {}
    for n in g[g["set"] == "large"].index:
        row = [f"`{n}`"]
        for m in (10**7, 10**8):
            lv = big[(big.game == n) & (big.budget == m)].groupby("config").log.mean()
            base = {k: lv[" ".join(c)] for k, c in (("recommended", NOW), ("noisy", NOISY), ("plain", PLAIN))}
            k = min(base, key=base.get)
            for c, name in ((A, "A"), (B, "B")):
                tot.setdefault((m, name), {})[n] = base[k] - lv[" ".join(c)]
            tot.setdefault((m, "plain"), {})[n] = base["plain"] - lv[" ".join(A)]
            row += [k, f"{np.exp(tot[m, 'A'][n]):.2f}", f"{np.exp(tot[m, 'B'][n]):.2f}", f"{np.exp(tot[m, 'plain'][n]):.2f}"]
        rows.append(row)
    table(["Game", "Best ordinary rule, 10^7", "A", "B", "A over the plain old default", "Best ordinary rule, 10^8", "A", "B", "A over the plain old default"], rows)
    rows = []
    for what, name in (("A over the best ordinary rule", "A"), ("B over the best ordinary rule", "B"), ("A over the plain old default (the draws and the hold alone)", "plain")):
        t = [pd.Series(tot[m, name]) for m in (10**7, 10**8)]
        rows.append([what, *(text(x) for x in t), *(text(x[~x.index.str.startswith("liars")]) for x in t)])
    x = {m: gains(big[big.budget == m], NOW, A)[0] for m in (10**7, 10**8)}
    rows.append(["A over the recommended rule", *(text(v) for v in x.values()), *(text(v[~v.index.str.startswith("liars")]) for v in x.values())])
    table(["Mean", "10^7 nodes", "10^8", "10^7, without dice", "10^8, without dice"], rows)

(RESULTS / "t35-tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("wrote results/t35-tables.md")
