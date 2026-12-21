"""Topic 09 follow-up 2: support gates that can work on big games

    python analysis/f09_gate.py           (results/f09-gate.md, results/f09-gate-scores.csv)

Rules (experiments/f09_runs.py; all R/sparse plus a gate on its exact checks):
  /stable:30                         t09's strict gate: no change of the 1e-6 support for 30 iterations
  /stable:30/stableshare:0.01        share gate: fewer than 1% of the sequences changed status (1e-6)
                                     within the last 30 iterations
  /stable:30/stablelevel:0.001       coarse gate: the strict gate on the support at 1e-3
  (/stable:30/stableshare:0.01/stablelevel:0.001, both, exists but was not run: budget)
  /warmup:100, and R/sparse itself

Half B of the 192 (plus E12's three early-restart losses, wherever they fall) at 5,000, two copies
(the game and the game scaled by 1.0000000001), and the seven big games of t09's P3 at their budgets
(one copy each; the second copy where GATEBIG_SCALE runs exist). Scores: log10 of the lower of the
answer's and the last iterate's NashConv at the last checkpoint, over the payoff range, floored at
2e-15 (rel2), with the 1e-15 (abs, payoff units) floor alongside. Comparisons as
analysis/rep2_tables.py: geometric mean of NashConv ratios over games, its 5-95% band over 20,000
draws of one copy per game and rule, and per-game wins that hold in every copy.

The big games' R/sparse, /warmup:100 and /stable:30 numbers are t09's recorded single runs (E12, E14,
E15, t09-fresh), scored plain; the new gates are scored precise (the default since 1442c82). Both are
floored the same way, and on these non-duel games the recorded runs are the fixed binary's.

Prediction: the share gate restarts on leduc:ranks=9:bets=3-3 and reaches -13.6 or better there,
stays within 1.1x of /stable:30 on half B, and keeps goofspiel:6:order=fixed at -14.9 or better.
Against: any threshold loose enough to restart on that Leduc game brings back the early restart on
liars-dice:sides=5:dice=1-1:wild=1 (-5.56 under R/sparse).
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("rep2_tables_m", HERE / "rep2_tables.py")
rep2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rep2)
_spec = importlib.util.spec_from_file_location("f09_runs", ROOT / "experiments" / "f09_runs.py")
f09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f09)
_spec = importlib.util.spec_from_file_location("t09_analysis", HERE / "t09_cascades.py")
t09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t09)

R = f09.R
NAMES = {R: "R/sparse", f09.WARMUP: "/warmup:100", f09.STABLE: "/stable:30", f09.SHARE: "share gate (1%, 1e-6)",
         f09.COARSE: "coarse gate (strict, 1e-3)", f09.SHARE_COARSE: "share + coarse (1%, 1e-3)"}
rep2.NAMES.update(NAMES)


def ranges(games):
    out = {}
    for g in games:
        text = subprocess.run([f09.BIN, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
        cells = [c.strip() for c in text[1].split(",")]
        out[g] = float(cells[-2]) - float(cells[-3])
    return out


def last_rows(d, budgets):
    d = d[d.steps <= d.game.map(budgets) + 5]
    return d.loc[d.groupby(["game", "rule", "copy"]).steps.idxmax()]


def score(last, rng):
    last = last.copy()
    last["range"] = last.game.map(rng) * last["copy"].astype(float)
    nc = np.minimum(last.nash_conv, last.nash_conv_last)
    last["rel2"] = np.log10(np.maximum(nc / last["range"], 2e-15))
    last["abs"] = np.log10(np.maximum(nc, 1e-15))
    last["copy"] = last["copy"].astype(str)
    return last


def half_b_part(out):
    frames = []
    for k in f09.SCALES[:2]:
        p = RESULTS / f"f09-gateB-run-{k}.csv"
        if p.exists():
            d = pd.read_csv(p)
            frames.append(d.assign(copy=k, game=d.game.str.replace(f"+scale:{k}", "", regex=False)))
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    games = sorted(d.game.unique())
    last = score(last_rows(d, {g: 5000 for g in games}), ranges(games))
    hb = set(f09.half_b())
    b = [g for g in games if g in hb]
    rng = np.random.default_rng(2)
    out += ["## Half B at 5,000 (two copies)", "", rep2.HEAD[0].replace("Recorded (one run) | ", ""), "|---" * 13 + "|"]
    pairs = [(f09.SHARE, f09.STABLE), (f09.COARSE, f09.STABLE), (f09.STABLE, f09.WARMUP),
             (f09.SHARE, f09.WARMUP), (f09.COARSE, f09.WARMUP), (f09.SHARE, R), (f09.COARSE, R), (f09.STABLE, R), (f09.WARMUP, R)]
    for a, bb in pairs:
        for f in ("rel2", "abs"):
            c = rep2.compare(last, b, a, bb, f, rng)
            out.append(f"| {NAMES[a]} / {NAMES[bb]} | {f} | {c['n']} | {10 ** c['base']:.3g} | {10 ** c['allmean']:.3g} | {10 ** c['lo']:.3g}-{10 ** c['hi']:.3g} | "
                       f"{c['p']:.0%} | {c['win']} | {c['lose']} | {c['tie']} | {c['dep']} | {c['ten_a']} | {c['ten_b']} |")
    out.append("")
    # the special games
    out += ["**E12's three early-restart losses** (log10 NashConv over the range at 5,000, floored at 2e-15; the two copies)", "",
            "| Rule | " + " | ".join(f"`{g}`" for g in f09.SPECIAL) + " |", "|---|" + "---|" * len(f09.SPECIAL)]
    for rule in [R, f09.WARMUP, f09.STABLE, f09.SHARE, f09.COARSE]:
        cells = []
        for g in f09.SPECIAL:
            x = last[(last.game == g) & (last.rule == rule)].sort_values("copy", key=lambda s: s != "1")
            cells.append(", ".join(f"{v:.2f}" for v in x.rel2))
        out.append(f"| {NAMES[rule]} | " + " | ".join(cells) + " |")
    out.append("")
    # first restart on the special games
    frames = []
    for k in f09.SCALES[:2]:
        p = RESULTS / f"f09-gateB-events-{k}.csv"
        if p.exists():
            e = pd.read_csv(p)
            frames.append(e.assign(copy=k, game=e.game.str.replace(f"+scale:{k}", "", regex=False)))
    if frames:
        e = pd.concat(frames, ignore_index=True)
        e = e[e.game.isin(f09.SPECIAL) & e.kind.isin(["average", "extrapolated"])]
        out += ["First restart iteration on those games (copies 1, 1.0000000001):", "", "| Rule | " + " | ".join(f"`{g}`" for g in f09.SPECIAL) + " |",
                "|---|" + "---|" * len(f09.SPECIAL)]
        for rule in [R, f09.WARMUP, f09.STABLE, f09.SHARE, f09.COARSE]:
            cells = []
            for g in f09.SPECIAL:
                vals = []
                for k in f09.SCALES[:2]:
                    x = e[(e.game == g) & (e.rule == rule) & (e["copy"] == k)]
                    vals.append(str(int(x.step.min())) if len(x) else "none")
                cells.append(", ".join(vals))
            out.append(f"| {NAMES[rule]} | " + " | ".join(cells) + " |")
        out.append("")
    out.append(f"Half B: {len(b)} games; E12's three: " + ", ".join(f"`{g}` in half {'B' if g in hb else 'A'}" for g in f09.SPECIAL) + ".")
    out.append("")
    return last


def big_part(out):
    budgets = f09.BIG7
    rng = ranges(list(budgets) + [f"{g}+scale:1.0000000001" for g in budgets])
    frames, evs = [], []
    for p in sorted(RESULTS.glob("f09-gatebig-run-*.csv")):
        d = pd.read_csv(p)
        if not len(d):
            continue
        k = p.stem.split("-run-")[1].split("-")[0]
        frames.append(d.assign(copy=k, game=d.game.str.replace(f"+scale:{k}", "", regex=False)))
        ep = Path(str(p).replace("-run-", "-events-"))
        if ep.exists():
            e = pd.read_csv(ep)
            evs.append(e.assign(copy=k, game=e.game.str.replace(f"+scale:{k}", "", regex=False)))
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    last = last_rows(d, budgets).copy()
    last["range"] = last.game.map(lambda g: rng[g]) * last["copy"].astype(float)
    nc = np.minimum(last.nash_conv.astype(float), last.nash_conv_last.astype(float))
    last["rel2"] = np.log10(np.maximum(nc / last["range"].astype(float), 2e-15))
    last["abs"] = np.log10(np.maximum(nc, 1e-15))
    e = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame(columns=["game", "rule", "copy", "kind", "step"])
    e = e[e.kind.isin(["average", "extrapolated"])]
    out += ["## The seven big games (t09's P3 set) at their budgets", "",
            "log10 NashConv in payoff units floored at 1e-15, as t09's P3 table and the follow-up's thresholds (in square brackets: over the "
            "range, floored at 2e-15). Recorded single runs for the first three rules (as t09's table); new gates: copy 1 (and 1.0000000001 "
            "where run), with the number of restarts and the first restart's iteration in round brackets.", "",
            "| Game | Budget | R/sparse | /warmup:100 | /stable:30 | share gate | coarse gate |", "|---|---|---|---|---|---|---|"]
    raw = pd.concat([t09.csv(f) for f in ("e12-big.csv", "e14-big.csv", "e14-fresh.csv", "e15-fresh2.csv", "t09-fresh.csv") if t09.csv(f) is not None],
                    ignore_index=True)
    rows = []
    for g, b in budgets.items():
        cells = []
        for rule in (R, f09.WARMUP, f09.STABLE):
            x = raw[(raw.game == g) & (raw.rule == rule) & (raw.steps <= b + 5)]
            if len(x):
                lx = x.loc[x.steps.idxmax()]
                nc = min(lx.nash_conv, lx.nash_conv_last)
                v, va = np.log10(max(nc / rng[g], 2e-15)), np.log10(max(nc, 1e-15))
                cells.append(f"{va:.2f} [{v:.2f}]")
                rows.append(dict(game=g, rule=rule, copy="recorded", rel2=v, abs=va))
            else:
                cells.append("")
        for rule in (f09.SHARE, f09.COARSE):
            x = last[(last.game == g) & (last.rule == rule)].sort_values("copy", key=lambda s: s != "1")
            parts = []
            for _, r in x.iterrows():
                ee = e[(e.game == g) & (e.rule == rule) & (e["copy"] == r["copy"])]
                first = int(ee.step.min()) if len(ee) else None
                parts.append(f"{r['abs']:.2f} [{r.rel2:.2f}] ({len(ee)}, {first if first is not None else 'none'})")
                rows.append(dict(game=g, rule=rule, copy=r["copy"], rel2=r.rel2, abs=r["abs"], restarts=len(ee), first_restart=first))
            cells.append("; ".join(parts))
        out.append(f"| `{g}` | {b:,} | " + " | ".join(cells) + " |")
    out.append("")
    big = pd.DataFrame(rows)
    for rule in (f09.SHARE, f09.COARSE):
        for f in ("abs", "rel2"):
            y = big[(big.rule == rule) & (big["copy"] == "1")].set_index("game")[f]
            for base in (R, f09.WARMUP, f09.STABLE):
                x = big[(big.rule == base) & (big["copy"] == "recorded")].set_index("game")[f]
                cg = x.index.intersection(y.index)
                if len(cg):
                    out.append(f"- {NAMES[rule]} (copy 1) against {NAMES[base]} (recorded), {f}, the {len(cg)} games: geometric mean ratio "
                               f"{10 ** (y[cg] - x[cg]).mean():.3g}.")
    out.append("")
    return big


def main():
    out = ["# Topic 09 follow-up 2: support gates for big games", "", "Written by analysis/f09_gate.py (definitions in its docstring).", ""]
    hb = half_b_part(out)
    big = big_part(out)
    frames = []
    if hb is not None:
        frames.append(hb[["game", "rule", "copy", "rel2", "abs"]].assign(set="half B + E12's three"))
    if big is not None:
        frames.append(big.assign(set="big seven"))
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(RESULTS / "f09-gate-scores.csv", index=False)
    (RESULTS / "f09-gate.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
