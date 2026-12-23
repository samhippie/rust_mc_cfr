"""Topic 20, first step: results/t20-tables.md from the committed results/t20-*.csv.gz alone.

    python analysis/t20_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = []
NAMES = {
    "UCF": "UCF", "nopace": "No pace", "noundo": "Pace and cap, no undo", "nolift": "Undo without its lift", "peak": "Bounded undo: peak",
    "add": "Bounded undo: added back", "fit": "UCF, fit keeps reading and skips the restart's move", "fitmin": "UCF, fit keeps reading",
    "fitskip": "UCF, fit skips the restart's move", "noundo-nocap": "Pace, no cap, no undo", "undo-nocap": "Undo, no cap",
    "undo-cap100": "Undo, cap 100 without FREE", "undo-cap10": "Undo, cap 10 without FREE",
}


def say(text=""):
    OUT.append(text)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(v) for v in r) + " |")
    say()


def read(name):
    return pd.read_csv(ROOT / f"results/t20-{name}.csv.gz")


def auc(x, y):
    a, b = np.asarray(x)[np.asarray(y)], np.asarray(x)[~np.asarray(y)]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in a for q in b])) if len(a) and len(b) else float("nan")


def boot(x, y, n=4_000):
    rng, x, y, v = np.random.default_rng(20), np.asarray(x), np.asarray(y), []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        v.append(auc(x[i], y[i]))
    return np.nanquantile(v, [0.025, 0.975])


def lg(x):
    return np.log10(np.maximum(x, 1e-16))


def solves(d):
    """Per game: the first checkpoint at 1e-12 or below (inf without one)"""
    best = d[["nash_conv", "nash_conv_last"]].min(axis=1)
    first = d[best <= 1e-12].groupby("game").steps.min().astype(float)
    return first.reindex(sorted(d.game.unique()), fill_value=np.inf)


runs, lifts, ends = read("runs"), read("lifts"), read("ends")
say("# Topic 20, first step: `duel:seed=24` and the undo at restarts")
say()
say("Written by `analysis/t20_tables.py`. Solved: 1e-12 in raw NashConv for the better of the answer and the last iterate, at a checkpoint.")
say()

say("## Copies solved on `duel:seed=24`")
say()
rows = []
for arm, name in NAMES.items():
    row = [name]
    for s in ("old", "new"):
        d = runs[(runs.set == s) & (runs.arm == arm)]
        if d.empty:
            row += ["", "", ""]
            continue
        f = solves(d)
        e = d.sort_values("steps").groupby("game").nash_conv.last()
        row += [f"{(f <= 10_000).sum()}", f"{np.isfinite(f).sum()} of {len(f)}", f"{np.median(lg(e)):.1f}"]
    if any(row[1:]):
        rows.append(row)
table(["Rule", "−20..20: by 10,000", "by 50,000", "median answer (log10)", "101..141: by 10,000", "by 50,000", "median answer (log10)"], rows)

say("## F1: the lift against being solved")
say()
rows = []
lifts["over"] = lifts.after / lifts.nopace_sum
for s in ("old", "new"):
    copies = lifts[lifts.set == s].groupby("copy").solved_at.first()
    for upto in (15_000, 5_000):
        d = lifts[(lifts.set == s) & (lifts.iteration < upto) & ((lifts.solved_at == 0) | (lifts.iteration <= lifts.solved_at))]
        x = d.groupby("copy").over.max().reindex(copies.index)
        keep = (copies == 0) | (copies > 5_000) if upto == 5_000 else copies >= 0
        x, bad = x[keep & x.notna()], (copies == 0)[keep & x.notna()]
        lo, hi = boot(np.log10(x), bad)
        rows.append([s, f"{upto:,}", len(x), int((~bad).sum()), f"{x[~bad].median():.0f}", f"{x[bad].median():.0f}", f"{auc(x, bad):.3f}", f"{lo:.2f} to {hi:.2f}"])
table(["Copies", "Restarts before", "n", "solved", "largest lifted sum / no-pace sum: solved", "unsolved", "AUC", "95%"], rows)

say("## Question 2: the fit at the end of the unsolved copies")
say()
rows = []
for s in ("old", "new"):
    d = ends[(ends.set == s) & (ends.solved_at == 0)]
    still = d.end - d.k_last_changed
    after = d.k_last_changed - d.last_restart
    rows.append([s, d["copy"].nunique(), len(d), f"{(still > 1_000).mean():.2f}", f"{(still > 10_000).mean():.2f}", f"{(d.move < 1e-9).mean():.2f}",
                 f"{d.move.median():.0e}", f"{(after[still > 1_000] == 1).mean():.2f}", f"{(d.k / d['sum'] < 0.1).mean():.2f}", f"{(d.nopace_k / d['sum'] < 0.1).mean():.2f}"])
table(["Copies", "unsolved", "fits", "unchanged for over 1,000 passes", "over 10,000", "moving under 1e-9 a pass", "median move", "last reading on the pass after the last restart",
       "g < 0.1 as read", "g < 0.1 with the no-pace k"], rows)

win = ROOT / "results/t20-windows.csv.gz"
if win.exists():
    say("## Question 1: cancelling and imposing the lift (copies 101 to 141)")
    say()
    rows = []
    for arm, name in (("cancel", "Cancel: UCF's unsolved copies, no lift from their largest on"), ("impose", "Impose: no lifts but one")):
        d = runs[(runs.set == "win") & (runs.arm == arm)]
        f = solves(d)
        rows.append([name, len(f), int((f <= 10_000).sum()), int(np.isfinite(f).sum()), f"{np.median(lg(d.sort_values('steps').groupby('game').nash_conv.last())):.1f}"])
    table(["Run", "copies", "solved by 10,000", "by 50,000", "median answer (log10)"], rows)

say("## After a lift of over 5 times (copies 101 to 141)")
say()
b, lv = read("takeback"), read("levels")
rows = []
for a in ("UCF", "fitskip", "peak", "nolift"):
    d, v = b[b.arm == a], lv[lv.arm == a]
    back = d[d.taken_back >= 0]
    share = lambda x: f"{(x < 0.1).mean():.2f}" if len(x) else ""
    rows.append([NAMES[a], len(d), share(d.g_at), share(d.g_next), f"{len(back) / len(d):.2f}" if len(d) else "", f"{back.taken_back.median():.0f}" if len(back) else "",
                 f"{v.restarts.median():.0f}", f"{v.largest_over_nopace.median():.1f}"])
table(["Rule", "lifts", "g < 0.1 at the lift", "one pass later", "taken back to within 2 times before the next restart", "after passes (median)", "restarts that undo a shrink (median)",
       "largest sum / no-pace sum (median over time, then copies)"], rows)

say("## Question 3: after a restart on the signal game (two copies, restarts from below 1e-4)")
say()
kick = read("kicks")
rows = []
for a in ("UCF", "nopace", "noundo", "peak", "fitskip"):
    d = kick[(kick.arm == a) & (kick.start < 1e-4) & kick.next.notna()]
    rows.append([NAMES[a], int((kick.arm == a).sum()), len(d), f"{lg(d.next / d.start * 1e0).median():.2f}", f"{lg(d.worst / d.start).median():.2f}", f"{lg(d.start).min():.1f}"])
table(["Rule", "restarts", "from below 1e-4", "orders above the restart point at the next check (median)", "at worst before the next restart (median)", "best restart point (log10)"], rows)

say("## Shrinks that compound over restarts: `leduc:bets=2-2`, five copies at iteration 6,000 (or solved)")
say()
acc = read("account")
rows = []
for a in ("UCF", "noundo", "nolift", "peak", "add"):
    for k in (0, 1, -1, 2, -2):
        d = acc[(acc.arm == a) & (acc["copy"] == k)]
        end = runs[(runs.set == "bets") & (runs.arm == a) & (runs.game == ("leduc:bets=2-2" if k == 0 else f"leduc:bets=2-2+scale:{1 + k * 1e-10:.10f}"))]
        rows.append([NAMES[a], k, d.end.iloc[0], d.restarts.iloc[0], len(d), int((d.net < 0.0099).sum()), int((d.net < 0.00099).sum()), f"{d.net.min():.1e}",
                     int((d.over_nopace < 0.0099).sum()), f"{d.over_nopace.min():.1e}", f"{lg(end.sort_values('steps').nash_conv.iloc[-1]):.1f}"])
table(["Rule", "copy", "iteration", "restarts that undo a shrink", "infosets", "net shrink below 1/100", "below 1/1,000", "least", "sum below 1/100 of the no-pace sum", "least", "answer at 50,000 (log10)"], rows)

say("## F3: the games E17's undo was chosen on, and one where it earned its place")
say()
say("log10 of the answer's NashConv at the last checkpoint. `duel:seed=24` on copies 101 to 141, the others on copies 0, ±1, ±2 (0, ±1 for the last).")
say()
rows = []
GAME = {"new": "`duel:seed=24`", "bets": "`leduc:bets=2-2`", "signal": "`signal:seed=554+...`", "suits": "`leduc:ranks=6:suits=4`"}
for s in ("new", "bets", "signal", "suits"):
    base = None
    for arm in ("UCF", "nopace", "noundo", "nolift", "peak", "add", "fit", "fitskip"):
        d = runs[(runs.set == s) & (runs.arm == arm)]
        if d.empty:
            continue
        e = lg(d.sort_values("steps").groupby("game").nash_conv.last().to_numpy())
        b = lg(d.assign(b=d[["nash_conv", "nash_conv_last"]].min(axis=1)).groupby("game").b.min().to_numpy())
        base = np.median(e) if arm == "UCF" else base
        rows.append([GAME[s], NAMES[arm], len(e), f"{np.median(e):.2f}", f"{e.min():.1f} to {e.max():.1f}", f"{np.median(e) - base:+.2f}", f"{np.median(b):.2f}"])
table(["Game", "Rule", "copies", "median", "range", "orders behind UCF", "median of the best seen"], rows)

text = "\n".join(OUT)
(ROOT / "results/t20-tables.md").write_text(text, encoding="utf-8", newline="\n")
