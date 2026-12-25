"""Topic 54: counts, the verdict, the curves and the look at the explanation, from the kept policies

    python experiments/t54_tables.py pilot       the count of the pilot (or of the version with three doors), and how the topic goes on -> HOME/go.json
    python experiments/t54_tables.py main        (after t54_visits.py) results/t54-cells.csv, t54-runs.csv, t54-readings.csv.gz, t54-phases.csv, t54-tables.md and the picture t54-curves.png

OPENED by pass T: the network itself opens door B with more than 60% at a reading (each 7th and each 100th pass) after pass 200 and up to T. ERROR: NashConv, both players' gains added,
in payoffs (twice the trainer's column, which is over the range of 2), plain mean over the readings after pass 200, then over the seeds.
VISITS at B in pass t + 1: expected, 50,000 times the chance that a visitor goes there under the policy after pass t. They END after the first pass t with fewer than 1.
VERDICT, runs opened by pass 1,000 of 20: P1 holds from 10, against up to 3. At most 3 in both versions ends the topic, so P2 to P4 and the controls have no runs.

EXPLORING, no lines: answers as log-odds, ln(open / refuse). Runs that opened: from the end of the visits at B to the first reading with B over 60%. PHASES: how far an answer moves in
the passes 1 to 5, 6 to 20 and 21 to 100 after a copy, added up over these passes, mean over seeds, copies and the A doors. VISITORS: the visits at B that really were among a pass's
50,000 games, from t54_visits.py, and how far B moved in those passes and in all others.
"""

import json
import sys

sys.dont_write_bytecode = True
import t54_games as S
import t54_runs as D

import numpy as np
import pandas as pd

RESULTS, GAMES = D.ROOT / "results", 50_000
READINGS = np.array([t for t in range(1, 1001) if t % 7 == 0 or t % 100 == 0])
LATE = READINGS[READINGS > 200]
SAID = {"h020": "One A door, h = 0.2 (pilot)", "three-h020": "Three A doors, h = 0.1, 0.2, 0.4"}
PHASES = [(1, 5), (6, 20), (21, 100)]


class Cell:
    def __init__(self, name, folder=D.CELLS):
        m = json.loads((folder / f"{name}.json").read_text())
        x = np.fromfile(folder / f"{name}.f64").reshape(-1, len(m["seeds"]), m["infosets"], m["actions"])
        assert m["net"] == list(range(1, 1001)) and m["avg"] == list(range(200, 1001)) and len(x) == 1801 and m["seeds"] == list(range(1, 21))
        self.name, self.seeds, self.hs = name, m["seeds"], S.GAMES[m["game"]][0]
        self.net, self.avg = x[:1000], x[1000:]                             # index k: after pass k + 1, and after pass k + 200
        self.at_b, self.avg_b = self.net[:, :, -1, 0], self.avg[:, :, -1, 0]
        with np.errstate(divide="ignore"):
            odds = np.log(self.net[:, :, 1:, 0]) - np.log(self.net[:, :, 1:, 1])
        self.odds_a, self.odds_b = odds[:, :, :-1], odds[:, :, -1]          # pass, seed (and door)
        self.visits = GAMES * self.net[:, :, 0, -1]
        self.rows = pd.read_csv(folder / f"{name}.csv")

    def opened(self, until, average=False):
        """The first reading over 60% after pass 200 and up to `until`, by seed; 0: none"""
        t = LATE[LATE <= until]
        over = (self.avg_b[t - 200] if average else self.at_b[t - 1]) > 0.6
        return np.where(over.any(0), t[over.argmax(0)], 0)

    def ends(self):
        """The first pass after which fewer than one visit at B is expected, by seed"""
        few = self.visits < 1
        assert few.any(0).all()
        return few.argmax(0) + 1

    def error(self):
        """Mean NashConv in payoffs after pass 200, by seed: network, averaged weights"""
        r = self.rows[self.rows.t > 200].groupby("seed")
        return tuple(2 * r[k].mean().loc[self.seeds].to_numpy() for k in ("level", "average"))


def pilot():
    name = "three-h020" if (D.CELLS / "three-h020.csv").exists() else "h020"
    c = Cell(name)
    n = int((c.opened(1000) > 0).sum())
    go = ("main" if name == "h020" else "three") if n > 3 else "try three doors" if name == "h020" else "end"
    (S.HOME / "go.json").write_text(json.dumps(dict(cell=name, opened=n, by_600=int((c.opened(600) > 0).sum()), go=go)))
    print(f"{name}: {n} of 20 opened by pass 1,000, {int((c.opened(600) > 0).sum())} by pass 600, {int((c.at_b[999] > 0.6).sum())} over 60% at pass 1,000 -> {go}")


def percent(x):
    show = lambda v: f"{v:.0f}%" if v >= 9.95 else f"{v:.1f}%" if v >= 0.095 else "under 0.1%"
    x = 100 * np.asarray(x)
    return f"{show(np.median(x))} ({show(x.min())} to {show(x.max())})"


def picture(cells, opened):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, len(cells), figsize=(10, 4.2), sharey=True, facecolor="white")
    t, ink, soft = np.arange(1, 1001), "#22221f", "#5c5c57"
    for ax, c in zip(axes, cells):
        for r in range(20):
            for d in range(len(c.hs)):
                ax.plot(t, 100 * c.net[:, r, 1 + d, 0], color="#2a78d6", lw=0.6, alpha=0.55)
            ax.plot(t, 100 * c.at_b[:, r], color="#eb6834", lw=0.8, alpha=0.75)
        ax.axhline(60, color="#8a8a85", lw=0.9, ls=(0, (4, 3)))
        ax.set_title(f"{SAID[c.name]}\n{opened[c.name]} of 20 runs opened door B", fontsize=10, color=ink, loc="left")
        ax.set(xlim=(0, 1000), ylim=(-2, 102), yticks=range(0, 101, 20))
        ax.tick_params(labelsize=9, colors=soft, length=0)
        ax.set_xlabel("Training pass", fontsize=9.5, color=ink)
        ax.grid(color="#ecece8", lw=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("How often the guard opens (%)", fontsize=9.5, color=ink)
    fig.legend(handles=[Line2D([], [], color="#2a78d6", lw=2, label="A doors, where visitors go"), Line2D([], [], color="#eb6834", lw=2, label="Door B, where visitors stop coming"),
                        Line2D([], [], color="#8a8a85", lw=1, ls=(0, (4, 3)), label="60%, counts as opened after pass 200")], loc="lower center", ncols=3, frameon=False, fontsize=9.5, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "t54-curves.png", dpi=150)
    plt.close(fig)


def phases(c):
    """Moves in log-odds by the passes since the last copy, added up over these passes"""
    move_a, move_b = np.diff(c.odds_a, axis=0).mean(2), np.diff(c.odds_b, axis=0)           # row k: what pass k + 2 did
    t = np.arange(2, 1001)
    since, out = (t - 1) % 100 + 1, []
    for first, last in ((101, 200), (201, 1000)):
        for a, b in PHASES:
            m = (t >= first) & (t <= last) & (since >= a) & (since <= b)
            copies = (last - first + 1) // 100
            out.append(dict(cell=c.name, first=first, last=last, since_from=a, since_to=b, a=move_a[m].sum(0).mean() / copies, b=move_b[m].sum(0).mean() / copies))
    return out


def visitors(c):
    """After pass 200: passes with a visitor at B, and B's move in log-odds there and in the others"""
    v = pd.read_csv(RESULTS / "t54-visits.csv")
    v = v[(v.cell == c.name) & (v["pass"] > 200)]
    came = np.zeros((1001, 20), bool)
    came[v["pass"], v.seed - 1] = True
    move, came = np.diff(c.odds_b, axis=0)[199:], came[201:]                # rows: passes 201 to 1,000
    return dict(passes=int(came.sum()), runs=int(came.any(0).sum()), late=int((v["pass"] > 600).sum()), with_=float(np.median(move[came])), without=float(np.median(move[~came])), down_with=float((move[came] < 0).mean()), down_without=float((move[~came] < 0).mean()),
                falls=int((move < -1).sum()), falls_with=int((move[came] < -1).sum()), rises=int((move > 1).sum()), rises_with=int((move[came] > 1).sum()))


def main():
    cells = [Cell(n) for n in SAID]
    runs, table, steps = [], [], []
    for c in cells:
        o600, o1000, soft, ends, (e, ea) = c.opened(600), c.opened(1000), c.opened(1000, True), c.ends(), c.error()
        then = c.at_b[ends - 1, range(20)]
        for r, s in enumerate(c.seeds):
            to = o1000[r] or 1000
            a = c.odds_a[[ends[r] - 1, to - 1], r]
            runs.append(dict(cell=c.name, seed=s, opened=o1000[r], opened_average=soft[r], visits_end=ends[r], b_then=then[r], b_200=c.at_b[199, r], b_1000=c.at_b[999, r], b_highest=c.at_b[LATE - 1, r].max(), passes_over_60=int((c.at_b[200:, r] > 0.6).sum()),
                             error=e[r], error_average=ea[r], until=to, a_from=a[0].mean(), a_to=a[1].mean(), b_from=c.odds_b[ends[r] - 1, r], b_to=c.odds_b[to - 1, r]))
        table.append(dict(cell=c.name, opened_600=int((o600 > 0).sum()), opened_1000=int((o1000 > 0).sum()), over_at_1000=int((c.at_b[999] > 0.6).sum()), every_pass=int((c.at_b[200:] > 0.6).any(0).sum()), average_600=int((c.opened(600, True) > 0).sum()),
                          average_1000=int((soft > 0).sum()), error=e.mean(), error_average=ea.mean(), visits_end=np.median(ends), visits_end_from=ends.min(), visits_end_to=ends.max()))
        steps += phases(c)
    runs, table, steps = pd.DataFrame(runs), pd.DataFrame(table).set_index("cell"), pd.DataFrame(steps)
    runs.to_csv(RESULTS / "t54-runs.csv", index=False, float_format="%.8g")
    table.to_csv(RESULTS / "t54-cells.csv", float_format="%.8g")
    steps.to_csv(RESULTS / "t54-phases.csv", index=False, float_format="%.5g")
    pd.concat([pd.DataFrame(dict(cell=c.name, seed=np.tile(c.seeds, len(READINGS)), t=np.repeat(READINGS, 20), go_b=c.visits[READINGS - 1].ravel() / GAMES, **{f"open_a{d + 1}": c.net[READINGS - 1, :, 1 + d, 0].ravel() for d in range(len(c.hs))}, open_b=c.at_b[READINGS - 1].ravel()))
               for c in cells]).to_csv(RESULTS / "t54-readings.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
    picture(cells, table.opened_1000)
    report(cells, runs, table, steps)


def report(cells, runs, table, steps):
    n = table.opened_1000
    columns = lambda f: " | ".join(f(k) for k in SAID)
    p1 = ["holds" if n[k] >= 10 else "against" if n[k] <= 3 else "between the lines" for k in SAID]
    shut = {k: runs[(runs.cell == k) & (runs.opened == 0)] for k in SAID}
    moved = {k: ((d.a_to - d.a_from).median(), (d.b_to - d.b_from).median()) for k, d in shut.items()}
    text = [f"""# Topic 54, tables

Written by `experiments/t54_tables.py main`; how every number is made is described there. *Opened:* the network opens door B, where refusing is right, with more than 60% at some reading after pass 200. 20 runs a version, 1,000 passes.

## The result

**The pilot opened {n['h020']} of 20, the version with three A doors {n['three-h020']} of 20.** Going on needed more than 3 in one of them. So the topic ends here, and the ten other cells weren't run.

| Question | Result | Verdict |
|---|---|---|
| **P1.** Does the network open door B? Holds from 10, against up to 3 | {n['h020']} of 20, with three doors {n['three-h020']} | **{p1[0]}**, with three doors **{p1[1]}** |
| P2 to P4, and the controls | not run | none |

**Three doors land exactly on the line:** one more opened run and the other cells would have been run.

![The guard's answers at both kinds of door, by training pass](t54-curves.png)

## The two versions

| | {columns(SAID.get)} |
|---|---|---|
| Opened by pass 600 | {columns(lambda k: str(table.opened_600[k]))} |
| **Opened by pass 1,000** | {columns(lambda k: f'**{table.opened_1000[k]}**')} |
| Over 60% at pass 1,000 itself | {columns(lambda k: str(table.over_at_1000[k]))} |
| Opened if every pass counts, not only the readings | {columns(lambda k: str(table.every_pass[k]))} |
| Averaged weights, opened by pass 1,000 | {columns(lambda k: str(table.average_1000[k]))} |
| Mean error after pass 200, in payoffs | {columns(lambda k: f'{table.error[k]:.4f}')} |
| The same, only runs that stayed shut | {columns(lambda k: f'{shut[k].error.mean():.4f}')} |
| All runs, averaged weights | {columns(lambda k: f'{table.error_average[k]:.4f}')} |
| Visits at B fall below 1 a pass after pass | {columns(lambda k: f'{table.visits_end[k]:.0f} ({table.visits_end_from[k]} to {table.visits_end_to[k]})')} |
| Opens B at that moment | {columns(lambda k: percent(runs[runs.cell == k].b_then))} |
| Opens B after pass 200 | {columns(lambda k: percent(runs[runs.cell == k].b_200))} |
| Opens B after pass 1,000 | {columns(lambda k: percent(runs[runs.cell == k].b_1000))} |
| Highest reading after pass 200 | {columns(lambda k: percent(runs[runs.cell == k].b_highest))} |

Single numbers with brackets: median, lowest and highest of the 20 runs. The visitor's best answer changes only when B stands open more than 60% of the time, so an answer that drifts to 40% costs nothing.

## The runs that opened (exploring)

Answers as log-odds of opening, ln(open / refuse): 0 is 50%, 0.4 is 60%, 4.6 is 99%. The A doors' mean. *From:* the pass after which visits at B end. *To:* the first reading over 60%.

| Version | Seed | From pass | To pass | Answer at A | Answer at B | Passes over 60% after 200 |
|---|---|---|---|---|---|---|"""]
    for r in runs[runs.opened > 0].itertuples():
        text.append(f"| {SAID[r.cell].split(',')[0]} | {r.seed} | {r.visits_end} | {r.opened} | {r.a_from:.1f} to {r.a_to:.1f} | {r.b_from:.1f} to {r.b_to:.1f} | {r.passes_over_60} |")
    text.append(f"""
**The runs that stayed shut saw the same growth at A.** Median moves from the end of visits to pass 1,000: with one A door {moved['h020'][0]:+.1f} at A and {moved['h020'][1]:+.1f} at B, with three {moved['three-h020'][0]:+.1f} and {moved['three-h020'][1]:+.1f}.

## Does B move when A does? (exploring)

After each copy the answer at A jumps to its new place within a few passes. Moves in log-odds, added up over the passes named, mean over the runs and, after pass 200, over the eight copies:

| | Passes since the copy | A moves | B moves |
|---|---|---|---|""")
    for r in steps.itertuples():
        text.append(f"| {SAID[r.cell].split(',')[0]}, passes {r.first} to {r.last} | {r.since_from} to {r.since_to} | {r.a:+.2f} | {r.b:+.2f} |")
    seen = {c.name: visitors(c) for c in cells}
    row = lambda what, f: f"| {what} | {columns(lambda k: f(seen[k]))} |"
    text += ["", "## Visitors who still came to B (exploring)", "", """After pass 200 a visitor still turned up at B now and then, one or at most two among a pass's 50,000 games. Drawn again from each run's own random numbers (`t54_visits.py`):""", "", f"| | {columns(SAID.get)} |", "|---|---|---|",
             row("Passes with a visitor at B, of 16,000", lambda x: str(x["passes"])), row("Of them after pass 600", lambda x: str(x["late"])), row("Runs with at least one", lambda x: f"{x['runs']} of 20"),
             row("B's median move in such a pass, log-odds", lambda x: f"{x['with_']:+.2f}, down in {x['down_with']:.0%}"), row("In all other passes", lambda x: f"{x['without']:+.3f}, down in {x['down_without']:.0%}"),
             row("Falls by more than 1 in one pass", lambda x: f"{x['falls']}, {x['falls_with']} with a visitor"), row("Rises by more than 1 in one pass", lambda x: f"{x['rises']}, {x['rises_with']} with a visitor")]
    (RESULTS / "t54-tables.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pilot": pilot, "main": main}[sys.argv[1]]()
