"""Topic 14 follow-up 5: a dip detector from the size of the increment, offline

    python analysis/f14_dips.py

Reads E19's 13 cycle records (lab cycle windows under UNDO: 100 passes on leduc:bets=2-2,
duel:seed=24 and duel:seed=51, 50 passes on leduc:ranks=9+mistake:10:0.5;
F:/claude-hdd-scratch/rust_mc_cfr-lab/e19/) through analysis/t14_flips.py's reader and cache
(cache in F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/cache, or $T14_CACHE), and the same
labelled infosets as topic 14's P1 (results/e19-shrinks.csv: the infosets UNDO shrank inside
each window, labelled by E19's window label): 31 floor crawl, 8 near-LO crawl, 12 dips, and
d51-16000's one unlabelled infoset reported apart.

The detector, fixed before looking (follow-up 5 as written):
  * Series, per infoset over its whole window (50 or 100 passes):
      primary    k, the running fit the pace reads (the record's `k` column)
      alternate  |r|, the L1 size of the regrets the pass added (sum over the infoset's
                 actions of |instant|)
  * Autocorrelation: the usual estimator, mean removed, lag-l products summed over the
    N - l pairs and divided by the lag-0 sum (so long lags shrink toward 0).
  * A dip: some lag l in 10..min(40, N - 10) is a local peak (acf(l) >= acf(l - 1) and
    acf(l) >= acf(l + 1)) with acf(l) above 0.3. A series with no variance is no dip.
  * Prediction: 10 or more of the 12 dip infosets detected and at most 1 of the 8 near-LO
    crawls flagged. Against: 4 or more near-LO crawls flagged. With 12 and 8 infosets this is
    a screen, not a result.
Also reported, not part of the prediction: the floor crawls flagged, and the same detector on
the linearly detrended series (a crawl's steady decline is not an oscillation).

Writes results/f14-dips.csv (per infoset) and results/f14-dips.md.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CACHE = Path(os.environ.get("T14_CACHE", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/cache"))
LAG_LO, LAG_HI, LEVEL = 10, 40, 0.3

spec = importlib.util.spec_from_file_location("t14_flips", HERE / "t14_flips.py")
t14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t14)


def acf(x, max_lag):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    d = float((x * x).sum())
    if not d > 0:
        return None
    return np.array([float((x[: len(x) - l] * x[l:]).sum()) / d for l in range(max_lag + 1)])


def detect(x):
    """(detected, lag of the highest qualifying peak, its value, the largest acf in the lag
    range) for one series"""
    n = len(x)
    hi = min(LAG_HI, n - 10)
    a = acf(x, hi + 1)
    if a is None or hi < LAG_LO:
        return False, np.nan, np.nan, np.nan
    best = (False, np.nan, np.nan)
    for l in range(LAG_LO, hi + 1):
        if a[l] > LEVEL and a[l] >= a[l - 1] and a[l] >= a[l + 1]:
            if not best[0] or a[l] > best[2]:
                best = (True, l, a[l])
    return best[0], best[1], best[2], float(a[LAG_LO: hi + 1].max())


def detrend(x):
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x))
    if len(x) < 3:
        return x
    p = np.polyfit(t, x, 1)
    return x - np.polyval(p, t)


def series(a, i, infoset):
    x = a[a.infoset == infoset]
    steps = np.sort(x.step.unique())
    size = x.assign(m=x.instant.abs()).groupby("step").m.sum().reindex(steps).to_numpy()
    k = i[i.infoset == infoset].set_index("step").k.reindex(steps).to_numpy()
    return steps, k, size


def main():
    t14.lower_priority()
    shrinks = pd.read_csv(RESULTS / ("e19-shrinks.csv" if (RESULTS / "e19-shrinks.csv").exists() else "e19-shrinks.csv.gz"))
    rows = []
    for name in t14.RECORDS:
        label = t14.LABELS.get(name)
        if label is None:
            continue
        a, i = t14.cached(name, CACHE)
        for infoset in sorted(shrinks[shrinks.record == name].infoset.unique()):
            steps, k, size = series(a, i, infoset)
            row = dict(record=name, game=i.game.iloc[0], infoset=infoset, label=label, passes=len(steps),
                       k_nan=int(np.isnan(k).sum()))
            for tag, s in (("k", k), ("size", size)):
                s = s[~np.isnan(s)]
                for kind, v in (("", s), ("_detrended", detrend(s))):
                    det, lag, val, top = detect(v)
                    row.update({f"{tag}{kind}_dip": det, f"{tag}{kind}_lag": lag, f"{tag}{kind}_peak": val, f"{tag}{kind}_max": top})
            rows.append(row)
        print(f"  {name}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f14-dips.csv", index=False, float_format="%.6g")

    lab = d[d.label != "unlabelled"]
    out = ["# Topic 14 follow-up 5: a dip detector from the size of the increment", "",
           "Written by `analysis/f14_dips.py` from E19's cycle records (UNDO's rows). A series is called a dip if its autocorrelation "
           f"has a local peak above {LEVEL} at some lag in {LAG_LO}..min({LAG_HI}, N - 10), N the window's passes (100 on bets, d24 and d51; "
           "50 on r9m, where lag 40 rests on 10 pairs). Primary series: the running k the pace reads; alternate: |r|, the L1 size of the "
           "pass's regrets. Prediction: 10 or more of 12 dips detected, at most 1 of 8 near-LO crawls flagged; against: 4 or more near-LO "
           "crawls flagged.", "",
           "## Detected or flagged, by label", "",
           "| Series | Dips detected (of 12) | Near-LO flagged (of 8) | Floor crawls flagged (of 31) | Verdict |", "|---|---|---|---|---|"]
    for tag, title in (("k", "k (primary)"), ("size", "|r| (alternate)"), ("k_detrended", "k, detrended"), ("size_detrended", "|r|, detrended")):
        col = f"{tag}_dip"
        n = {c: int(lab[lab.label == c][col].sum()) for c in ("dips", "near-LO", "floor")}
        if n["dips"] >= 10 and n["near-LO"] <= 1:
            verdict = "confirmed"
        elif n["near-LO"] >= 4:
            verdict = "refuted (against)"
        else:
            verdict = "neither (fails the prediction, short of the against line)"
        out.append(f"| {title} | {n['dips']} | {n['near-LO']} | {n['floor']} | {verdict} |")
    out += ["", "## Per record", "", "| Record | Label | Passes | Infosets | k: detected | |r|: detected | k: peak lags | |r|: peak lags |",
            "|---|---|---|---|---|---|---|---|"]
    for name, x in d.groupby("record", sort=False):
        lags_k = ", ".join(str(int(v)) for v in x.k_lag.dropna())
        lags_s = ", ".join(str(int(v)) for v in x.size_lag.dropna())
        out.append(f"| {name} | {x.label.iloc[0]} | {x.passes.iloc[0]} | {len(x)} | {int(x.k_dip.sum())} | {int(x.size_dip.sum())} | "
                   f"{lags_k or '-'} | {lags_s or '-'} |")
    out += ["", "## Per infoset", "", "| Record | Infoset | Label | k: dip, lag, peak, largest acf in range | |r|: dip, lag, peak, largest | k detrended: dip | |r| detrended: dip |",
            "|---|---|---|---|---|---|---|"]

    def cell(r, tag):
        det, lag, peak, top = r[f"{tag}_dip"], r[f"{tag}_lag"], r[f"{tag}_peak"], r[f"{tag}_max"]
        return f"{'yes' if det else 'no'}, {'' if np.isnan(lag) else int(lag)}, {'' if np.isnan(peak) else f'{peak:.2f}'}, {top:.2f}"
    for _, r in d.iterrows():
        out.append(f"| {r.record} | {r.infoset} | {r.label} | {cell(r, 'k')} | {cell(r, 'size')} | {'yes' if r.k_detrended_dip else 'no'} | "
                   f"{'yes' if r.size_detrended_dip else 'no'} |")
    (RESULTS / "f14-dips.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:16]))


if __name__ == "__main__":
    sys.exit(main())
