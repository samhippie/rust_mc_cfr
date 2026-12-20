"""Topic 14, P1: does a sign-flip count separate E19's three shrinking regimes?

    python analysis/t14_flips.py [CACHE_DIR]

Reads E19's 13 cycle records (lab cycle windows of 50 or 100 passes under gainp and UNDO,
F:/claude-hdd-scratch/rust_mc_cfr-lab/e19/, or $T14_CYCLES), keeps UNDO's rows, and caches
them (CACHE_DIR, default $T14_CACHE or results/t14-cache/, git-ignored) since the records
are slow to read.

Labels (E19's, per window, given to the infosets UNDO shrank inside the window, as
results/e19-shrinks.csv lists them):
  floor crawl     r9m-1000, r9m-4000
  near-LO crawl   d51-3000, d51-6000
  dips            bets-1500, bets-10000, d24-3000, r9m-7000
d51-16000's one shrunk infoset has no label in E19 and is reported apart.

The signal, fixed before looking (P1 as written):
  * A pass t flips at an infoset when the regret increment (the instantaneous regret
    vector r, what the pass adds) points against the last pass's: the dot product of r(t)
    and r(t-1) over the support (actions with sigma above 1e-9 at t or t-1) is below 0.
  * Per infoset, the flip fraction is the median, over every 20-pass stretch of the window,
    of the share of its passes that flip.
  * Classes: above 0.4 floor crawl, below 0.1 near-LO crawl, between them dips.
  * Misassigned: the class differs from E19's label. P1 holds at 10% or less of the 51
    labelled infosets and fails above 25%.
Secondary signals, for comparison only: per action (the share of support actions whose
increment changes sign, averaged), Kesten's on the iterate (the dot product of successive
changes in sigma below 0), and the fitted gain g itself (median over the window), with the
best thresholds found on these same infosets (an upper bound for g, not a test).

Writes results/t14-flips.csv (per labelled infoset: label, flip fractions, g, k) and
results/t14-p1.md.
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CYCLES = Path(os.environ.get("T14_CYCLES", "F:/claude-hdd-scratch/rust_mc_cfr-lab/e19"))
UNDO = "pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
LABELS = {"r9m-1000": "floor", "r9m-4000": "floor", "d51-3000": "near-LO", "d51-6000": "near-LO",
          "bets-1500": "dips", "bets-10000": "dips", "d24-3000": "dips", "r9m-7000": "dips", "d51-16000": "unlabelled"}
RECORDS = ["bets-1500", "bets-3000", "bets-10000", "d24-3000", "d24-12000", "d24-20000", "d51-3000", "d51-6000", "d51-12000",
           "d51-16000", "r9m-1000", "r9m-4000", "r9m-7000"]
STRETCH = 20
SUPPORT = 1e-9


def cached(name, cache):
    """UNDO's rows of one record: (actions, infosets)"""
    a_path, i_path = cache / f"{name}.actions.pkl.gz", cache / f"{name}.infosets.pkl.gz"
    if a_path.exists() and i_path.exists():
        return pd.read_pickle(a_path), pd.read_pickle(i_path)
    parts = []
    for chunk in pd.read_csv(CYCLES / f"cycle-{name}.csv", chunksize=2_000_000,
                             usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"]):
        parts.append(chunk[chunk.rule == UNDO].drop(columns="rule"))
    a = pd.concat(parts, ignore_index=True)
    parts = []
    for chunk in pd.read_csv(CYCLES / f"cycle-{name}.infosets.csv", chunksize=2_000_000,
                             usecols=["game", "rule", "step", "infoset", "k", "pace"]):
        parts.append(chunk[chunk.rule == UNDO].drop(columns="rule"))
    i = pd.concat(parts, ignore_index=True)
    cache.mkdir(parents=True, exist_ok=True)
    a.to_pickle(a_path)
    i.to_pickle(i_path)
    return a, i


def stretch_median(flags):
    """median over every STRETCH-pass stretch of the share of flags set (all of them if
    fewer passes)"""
    flags = np.asarray(flags, dtype=float)
    if len(flags) <= STRETCH:
        return flags.mean() if len(flags) else np.nan
    c = np.concatenate([[0.0], np.cumsum(flags)])
    shares = (c[STRETCH:] - c[:-STRETCH]) / STRETCH
    return float(np.median(shares))


def signals(a, i, infoset):
    x = a[a.infoset == infoset].sort_values(["step", "action"])
    steps = np.sort(x.step.unique())
    actions = np.sort(x.action.unique())
    r = x.pivot(index="step", columns="action", values="instant").reindex(index=steps, columns=actions).to_numpy()
    s = x.pivot(index="step", columns="action", values="sigma").reindex(index=steps, columns=actions).to_numpy()
    R = x.pivot(index="step", columns="action", values="regret").reindex(index=steps, columns=actions).to_numpy()
    support = (s[1:] > SUPPORT) | (s[:-1] > SUPPORT)
    dot = np.where(support, r[1:] * r[:-1], 0.0).sum(axis=1)
    flip_dot = dot < 0
    per_action = np.where(support, np.sign(r[1:]) * np.sign(r[:-1]) < 0, False).sum(axis=1) / np.maximum(support.sum(axis=1), 1)
    ds = np.diff(s, axis=0)
    kesten = (ds[1:] * ds[:-1]).sum(axis=1) < 0
    y = i[i.infoset == infoset].set_index("step").reindex(steps)
    S = np.clip(R, 0, None).sum(axis=1)
    g = np.where(S > 0, y.k.to_numpy() / np.where(S > 0, S, 1), np.nan)
    return dict(flip=stretch_median(flip_dot), flip_mean=flip_dot.mean(), per_action=stretch_median(per_action),
                kesten=stretch_median(kesten), g=np.nanmedian(g), low=float(np.mean(g < 0.1)), k=float(np.nanmedian(y.k)),
                actions=len(actions), move=float(np.abs(ds).sum(axis=1).mean()))


def classify(f, hi=0.4, lo=0.1):
    return np.where(f > hi, "floor", np.where(f < lo, "near-LO", "dips"))


def best_thresholds(values, labels, order):
    """the two thresholds on one signal that misassign fewest of the labelled infosets, with
    the classes in the given order from low to high values"""
    v = np.asarray(values)
    cuts = np.unique(np.concatenate([v, [-np.inf, np.inf]]))
    best = (len(v) + 1, None, None)
    for a in cuts:
        for b in cuts[cuts >= a]:
            c = np.where(v < a, order[0], np.where(v < b, order[1], order[2]))
            wrong = int((c != labels).sum())
            if wrong < best[0]:
                best = (wrong, a, b)
    return best


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):
            print("could not lower the priority", file=sys.stderr)


def main():
    lower_priority()
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("T14_CACHE", RESULTS / "t14-cache"))
    shrinks = pd.read_csv(RESULTS / ("e19-shrinks.csv" if (RESULTS / "e19-shrinks.csv").exists() else "e19-shrinks.csv.gz"))
    rows = []
    for name in RECORDS:
        a, i = cached(name, cache)
        label = LABELS.get(name)
        if label is None:
            continue
        for infoset in sorted(shrinks[shrinks.record == name].infoset.unique()):
            rows.append(dict(record=name, game=i.game.iloc[0], infoset=infoset, label=label, **signals(a, i, infoset)))
        print(f"  {name}", flush=True)
    d = pd.DataFrame(rows)
    d["class"] = classify(d.flip)
    d["class_per_action"] = classify(d.per_action)
    d["class_kesten"] = classify(d.kesten)
    d.to_csv(RESULTS / "t14-flips.csv", index=False)

    lab = d[d.label != "unlabelled"]
    out = ["# Topic 14, P1: sign flips against E19's regimes", "", "Written by `analysis/t14_flips.py`. Flip fraction: per infoset, the median "
           f"over every {STRETCH}-pass stretch of the window of the share of passes whose regret increment points against the last pass's "
           "(the dot product over the support below 0). Classes: above 0.4 floor crawl, below 0.1 near-LO crawl, otherwise dips.", ""]
    out += ["## Per record", "", "| Record | Label | Infosets | Flip fraction (median, range) | Per action | Kesten (iterate) | g (median) | Classed floor / near-LO / dips |",
            "|---|---|---|---|---|---|---|---|"]
    for name, x in d.groupby("record", sort=False):
        counts = " / ".join(str(int((x["class"] == c).sum())) for c in ("floor", "near-LO", "dips"))
        out.append(f"| {name} | {x.label.iloc[0]} | {len(x)} | {x.flip.median():.3f} ({x.flip.min():.3f} to {x.flip.max():.3f}) | {x.per_action.median():.3f} | "
                   f"{x.kesten.median():.3f} | {x.g.median():.3g} | {counts} |")
    out += ["", "## Misassigned against E19's labels (51 labelled infosets)", "", "| Signal | Thresholds | Misassigned | Share | Floor wrong | Near-LO wrong | Dips wrong |",
            "|---|---|---|---|---|---|---|"]
    for name, col in [("Regret increment, dot (P1's signal)", "class"), ("Regret increment, per action", "class_per_action"), ("Kesten, iterate", "class_kesten")]:
        wrong = lab[col] != lab.label
        per = [int(wrong[lab.label == c].sum()) for c in ("floor", "near-LO", "dips")]
        out.append(f"| {name} | 0.1, 0.4 (predeclared) | {int(wrong.sum())} | {wrong.mean():.0%} | {per[0]} of {(lab.label == 'floor').sum()} | "
                   f"{per[1]} of {(lab.label == 'near-LO').sum()} | {per[2]} of {(lab.label == 'dips').sum()} |")
    # upper bounds: the best thresholds on these same infosets (not a test)
    for name, col, order in [("Regret increment, dot", "flip", ("near-LO", "dips", "floor")), ("Kesten, iterate", "kesten", ("near-LO", "dips", "floor")),
                             ("g (median), fitted gain", "g", ("floor", "near-LO", "dips")), ("Share of passes with g below LO", "low", ("dips", "near-LO", "floor"))]:
        wrong, lo, hi = best_thresholds(lab[col].to_numpy(), lab.label.to_numpy(), order)
        out.append(f"| {name}, best cuts in hindsight | {lo:.3g}, {hi:.3g} ({' < '.join(order)}) | {wrong} | {wrong / len(lab):.0%} | | | |")
    out += ["", "## Per infoset", "", "| Record | Infoset | Label | Class | Flip | Flip (whole window) | Per action | Kesten | g | Share g < LO | Actions | Movement a pass |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d.rename(columns={"class": "cls"}).itertuples():
        out.append(f"| {r.record} | {r.infoset} | {r.label} | {r.cls} | {r.flip:.3f} | {r.flip_mean:.3f} | {r.per_action:.3f} | {r.kesten:.3f} | "
                   f"{r.g:.3g} | {r.low:.2f} | {r.actions} | {r.move:.2g} |")
    (RESULTS / "t14-p1.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
