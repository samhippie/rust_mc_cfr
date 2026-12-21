"""Topic 15 follow-ups 5 and 6: what decides duel:seed=24, and the solve-time tails to 500,000

    python analysis/f15_d24.py slim      (once: the slim per-infoset log from the full one on F:)
    python analysis/f15_d24.py           (writes results/f15-d24.md)

Runs (experiments/f15_runs.py; UCF = pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:
1.5/extrapolate:10:10/sparse, one `lab run --jobs 1` per copy, precise scoring). Copies: the game scaled by
K = 1 + k 1e-10, k = 0, +-1, ..., +-32 (65 copies) on duel:seed=24, k = 0, +-1, ..., +-19, 20 (40 copies) on
signal:seed=554+mistake:30:1:257. Checkpoints 2^(1/24) apart plus 5,000, 49,152, 50,000, 150,000, 438,000
and 500,000.
  d24diag  duel:seed=24 to 150,000 with `--diag` every 50 iterations (per infoset: the gain's k, the guess's
           scale, the pace's product of factors, the sum S of positive regrets, g = k / S, and the next
           strategy) and `--events` (results/f15-d24diag*.csv; the full diag log on F:, a slim copy here:
           every 50 iterations to 20,000, every 250 after, 9 significant digits)
  d24fine  duel:seed=24, the first 9 copies, to 1,000 with `--diag` every iteration (results/f15-d24fine*)
  d24      duel:seed=24 to 1,000,000 with `--stop 1e-12:50000` (results/f15-d24.csv)
  s554     signal:seed=554+mistake:30:1:257 to 500,000 with `--stop 1e-12:50000` (results/f15-s554.csv)

Follow-up 5. Labels: 'floor' = the copy's score at 150,000 (log10 min(average, last iterate) NashConv) is at
the 2e-15 x range floor; second label 'solved' = some checkpoint to 150,000 is below 1e-12 (topic 15's T).
Features at an iteration: per infoset log10 pace, g, log10 S/K, k/K, the guess's scale and the three action
probabilities; per run the restart count, log10 NashConv at that checkpoint (5,000 only) and K. AUC: a
floor copy scoring higher; 'folded' = max(AUC, 1 - AUC), since the prediction names no direction. The
chance level of the best of the features is a permutation null (2,000 shuffles of the labels).
Prediction: one infoset's pace factor at 5,000 separates floor from non-floor with AUC >= 0.9 (folded).
Against: nothing better than 0.7 at 5,000.
Parting: the relative difference of each logged quantity between a copy and K = 1 (k/K and S/K scaled
back by K), the first iteration it passes 1e-12, 1e-8, 1e-4 and 1e-2 (d24fine); the first logged iteration
two copies' strategies differ by more than 1e-3 and 0.1 in some action (d24diag); the number of distinct
strategy profiles at 1e-3 (single linkage); the first restart at which a copy's restart iterations differ
from K = 1's (events).

Follow-up 6. T = the first checkpoint whose NashConv (the better of average and last iterate) is below
1e-12; censored past 500,000 (and, for duel:seed=24, shown to 1,000,000). Percentiles as topic 15's
order statistics (the ceil(q n)-th smallest, censored runs last); a ratio whose 90th percentile is
censored is a lower bound (cap / P10). Prediction: duel:seed=24's P90/P10 passes 30 (its 90th
percentile past 438,000). Against: at least 27 of 30 runs (90%) solve by 438,000.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from f15_common import RESULTS, auc, auc_band, gzip_copy, read

FULL = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f15/f15-d24diag-diag.csv")
SLIM = RESULTS / "f15-d24diag-slim.csv"
D24, S554 = "duel:seed=24", "signal:seed=554+mistake:30:1:257"
FLOOR2 = 4e-15  # 2e-15 x range, range 2
SOLVED = 1e-12
QUANT = ["lpace", "g", "lsum", "kK", "scale", "s0", "s1", "s2"]


def kscale(game):
    k = game.partition("+scale:")[2]
    return k or "1"


def slim():
    d = pd.read_csv(FULL)
    keep = (d.step <= 20_000) | (d.step % 250 == 0)
    d = d[keep]
    sig = d.sigma.str.split(";", expand=True).astype(float)
    out = pd.DataFrame({"K": d.game.map(kscale), "step": d.step, "work": d.work, "restarts": d.restarts, "infoset": d.infoset,
                        "k": d.k, "scale": d.scale, "pace": d.pace, "sum": d["sum"], "g": d.g,
                        "s0": sig[0], "s1": sig[1], "s2": sig[2]})
    out.to_csv(SLIM, index=False, float_format="%.9g")
    gzip_copy(SLIM)
    print(f"wrote {SLIM} ({len(out)} rows)")


def features(diag):
    d = diag.copy()
    kf = d.K.astype(float)
    d["lpace"] = np.log10(d.pace)
    d["lsum"] = np.log10(np.maximum(d["sum"] / kf, 1e-300))
    d["kK"] = d.k / kf
    return d


def run_table(runs, cap):
    """per copy: T (first checkpoint below 1e-12, to cap), scores at 5,000, 50,000, 150,000"""
    runs = runs.copy()
    runs["nc"] = np.minimum(runs.nash_conv, runs.nash_conv_last)
    rows = []
    for g, x in runs.groupby("game"):
        x = x.sort_values("steps")
        hit = x[(x.nc < SOLVED) & (x.steps <= cap + 5)]

        def at(n):
            y = x[(x.steps - n).abs() <= 5]
            return float(y.nc.iloc[-1]) if len(y) else np.nan

        rows.append(dict(game=g, K=kscale(g), T=float(hit.steps.iloc[0]) if len(hit) else np.nan, end=int(x.steps.max()),
                         nc5=at(5000), nc50=at(50_000), nc150=at(150_000), nc_end=float(x.nc.iloc[-1])))
    return pd.DataFrame(rows)


def order_stat(t, q):
    t = np.sort(np.where(np.isnan(t), np.inf, t))
    return t[int(np.ceil(q * len(t))) - 1]


def folded(a):
    return max(a, 1 - a)


def fu5(out):
    runs = read("f15-d24diag.csv")
    lab = run_table(runs, 150_000).set_index("K")
    lab["floor"] = lab.nc150 <= FLOOR2 * (1 + 1e-12)
    lab["solved"] = lab["T"].notna()
    # the same trajectories as the d24 runs (which stop): checkpoints to 150,000 identical?
    d24 = read("f15-d24.csv")
    m = runs.merge(d24, on=["game", "steps"], suffixes=("", "_b"))
    same = bool(((m.nash_conv == m.nash_conv_b) & (m.nash_conv_last == m.nash_conv_last_b)).all())
    out += ["## Follow-up 5: what decides `duel:seed=24`", "",
            f"Labels at 150,000 over the 65 copies: {int(lab.floor.sum())} at the rel2 floor (4e-15), {int(lab.solved.sum())} with some "
            f"checkpoint below 1e-12 (topic 15's 'solved'); {int((lab.solved & ~lab.floor).sum())} of the solved crawl below 1e-12 late "
            f"and sit at {np.log10(lab[lab.solved & ~lab.floor].nc150).min():.2f} to {np.log10(lab[lab.solved & ~lab.floor].nc150).max():.2f} "
            "at 150,000.", "",
            f"The diag runs' checkpoints equal the d24 runs' (no --diag, with --stop) at all {len(m)} shared checkpoints, bit for bit: {same}.", ""]
    # outcome against K: contiguous blocks would mean a smooth dependence on the scale
    srt = lab.assign(kf=lab.index.astype(float)).sort_values("kf")
    seq = srt.floor.to_numpy()
    runs_n = 1 + int((seq[1:] != seq[:-1]).sum())
    n1, n0 = int(seq.sum()), int((~seq).sum())
    exp_runs = 1 + 2 * n1 * n0 / (n1 + n0)
    out += [f"Floor copies by K (sorted): {''.join('F' if s else '.' for s in seq)} ({runs_n} runs of equal labels; "
            f"{exp_runs:.1f} expected if the labels were shuffled), so the outcome is not a smooth function of the scale.", ""]
    diag = features(read("f15-d24diag-slim.csv", dtype={"K": str}))
    counts = diag.groupby("step").K.nunique()
    steps = sorted(counts[counts == counts.max()].index)  # the runs end at 150,000 iterations + checks: the last steps lack copies
    diag = diag[diag.step.isin(steps)]
    rng = np.random.default_rng(5)

    def feature_matrix(t):
        x = diag[diag.step == t]
        p = x.pivot_table(index="K", columns="infoset", values=QUANT)
        p.columns = [f"{q}_{i}" for q, i in p.columns]
        r = x.groupby("K").restarts.first().rename("restarts")
        return p.join(r)

    def aucs(F, y, digits=None):
        res = {}
        for c in F.columns:
            v = F[c].to_numpy(float)
            if digits is not None:
                v = np.array([float(f"{a:.{digits}g}") for a in v])
            res[c] = auc(v[y], v[~y])
        return pd.Series(res)

    F5 = feature_matrix(5000)
    F5 = F5.join(np.log10(lab.nc5).rename("log_nc_5000")).join(lab.index.to_series().astype(float).rename("K"))
    ev5 = read("f15-d24diag-events.csv")
    ev5 = ev5[ev5.kind.isin(["average", "extrapolated"]) & (ev5.step <= 5000)]
    since = (5000 - ev5.groupby(ev5.game.map(kscale)).step.max()).reindex(F5.index).fillna(5000)
    F5 = F5.join(since.rename("since_restart"))
    rows = []
    for label in ("floor", "solved"):
        y = lab.loc[F5.index, label].to_numpy(bool)
        a = aucs(F5, y)
        a3 = aucs(F5, y, digits=3)
        null = []
        for _ in range(2000):
            yy = rng.permutation(y)
            null.append(max(folded(auc(F5[c].to_numpy(float)[yy], F5[c].to_numpy(float)[~yy])) for c in F5.columns))
        null = np.array(null)
        rows.append((label, y.sum(), a, a3, null))
    out += ["### AUCs at 5,000", "",
            "Folded AUC (raw AUC in brackets: above 0.5 = higher in floor copies). '3 digits' rounds each feature to 3 significant digits "
            "first, so only differences of 0.1% or more count.", "",
            "| Feature | floor (12) | floor, 3 digits | solved (24) | solved, 3 digits |", "|---|---|---|---|---|"]
    fl, so = rows[0], rows[1]
    order = sorted(F5.columns, key=lambda c: -folded(fl[2][c]))
    for c in order:
        out.append(f"| {c} | {folded(fl[2][c]):.3f} ({fl[2][c]:.3f}) | {folded(fl[3][c]):.3f} | {folded(so[2][c]):.3f} ({so[2][c]:.3f}) | "
                   f"{folded(so[3][c]):.3f} |")
    pace_cols = [c for c in F5.columns if c.startswith("lpace_")]
    for label, npos, a, _, null in rows:
        best = max(F5.columns, key=lambda c: folded(a[c]))
        bp = max(pace_cols, key=lambda c: folded(a[c]))
        y = lab.loc[F5.index, label].to_numpy(bool)
        v = F5[bp].to_numpy(float)
        lo_, hi_ = auc_band(v[y], v[~y])
        out += ["", f"- Label {label}: {bp} at 5,000 has median {np.median(v[y]):.3f} in the {npos} {label} copies and {np.median(v[~y]):.3f} in "
                f"the others (log10 of the pace's product); AUC {a[bp]:.3f}, bootstrap 5-95% band {lo_:.3f} to {hi_:.3f} (20,000 resamples)."]
        out += [f"- Label {label} ({npos} of 65): the best pace factor is {bp} at {folded(a[bp]):.3f}; the best feature of all is {best} at "
                f"{folded(a[best]):.3f}. Under shuffled labels the best of the {len(F5.columns)} features reaches {np.percentile(null, 50):.3f} "
                f"(median) and {np.percentile(null, 95):.3f} (95th percentile)."]
    # the AUC curve over iterations
    curve = []
    for t in steps:
        Ft = feature_matrix(t)
        y = lab.loc[Ft.index, "floor"].to_numpy(bool)
        a = aucs(Ft, y)
        fa = a.map(folded)
        curve.append(dict(step=t, best=fa.max(), which=fa.idxmax(), pace=fa[[c for c in fa.index if c.startswith("lpace_")]].max()))
    cv = pd.DataFrame(curve)
    first9 = cv[cv.best >= 0.9].step.min()
    first9p = cv[cv.pace >= 0.9].step.min()
    tail = cv[cv.step >= first9] if np.isfinite(first9) else cv.iloc[0:0]
    out += ["", "### The best folded AUC over iterations (label floor)", "",
            "| Iteration | Best folded AUC (feature) | Best pace factor |", "|---|---|---|"]
    for t in (100, 200, 500, 1000, 2000, 3000, 5000, 7500, 10_000, 15_000, 20_000, 30_000, 50_000, 75_000, 100_000, 149_000):
        r = cv[cv.step == t]
        if len(r):
            r = r.iloc[0]
            out.append(f"| {t:,} | {r.best:.3f} ({r.which}) | {r.pace:.3f} |")
    if np.isfinite(first9):
        txt = (f"First logged iteration where some feature reaches a folded AUC of 0.9: {first9:,.0f} (after it, "
               f"{(tail.best >= 0.9).mean():.0%} of logged iterations stay at 0.9 or more); ")
    else:
        txt = "No feature reaches a folded AUC of 0.9 at any logged iteration; "
    txt += f"a pace factor first reaches 0.9 at {first9p:,.0f}." if np.isfinite(first9p) else "no pace factor reaches 0.9."
    early = cv[cv.step <= 2000]
    txt += (f" Up to 2,000 the best folded AUC at any logged iteration is {early.best.max():.3f} (at {int(early.loc[early.best.idxmax(), 'step']):,}, "
            f"{early.loc[early.best.idxmax(), 'which']}).")
    out += ["", txt, ""]
    # parting: fine log
    raw = read("f15-d24fine-diag.csv")
    fine = raw[["step", "infoset", "k", "scale", "pace", "sum", "g"]].assign(K=raw.game.map(kscale))
    fine = features(fine)
    fine[["s0", "s1", "s2"]] = raw.sigma.str.split(";", expand=True).astype(float).to_numpy()
    piv = fine.pivot_table(index="step", columns=["K", "infoset"], values=QUANT)
    out += ["### Where the copies part", "", "From the every-iteration log of the first 9 copies (results/f15-d24fine-diag.csv): the first "
            "iteration at which a quantity's relative difference from the K = 1 copy, in any infoset, passes each level.", "",
            "| Copy K | 1e-12 | 1e-8 | 1e-4 | 1e-2 (quantity, infoset) |", "|---|---|---|---|---|"]
    ks = [k for k in fine.K.unique() if k != "1"]
    first_macro = []
    for k in ks:
        cells = []
        best = (np.inf, "", -1)
        for th in (1e-12, 1e-8, 1e-4, 1e-2):
            tmin = np.inf
            for q in ["lpace", "lsum", "g", "kK", "scale", "s0", "s1", "s2"]:
                for i in range(4):
                    a, b = piv[(q, k, i)].to_numpy(), piv[(q, "1", i)].to_numpy()
                    if q in ("lpace", "lsum"):
                        rel = np.abs(a - b) * np.log(10)  # log10 difference -> relative
                    else:
                        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
                    hit = np.nonzero(rel > th)[0]
                    if len(hit) and piv.index[hit[0]] < tmin:
                        tmin = piv.index[hit[0]]
                        if th == 1e-2:
                            best = (tmin, q, i)
            cells.append(f"{tmin:,.0f}" if np.isfinite(tmin) else "none")
        first_macro.append(best[0])
        cells[-1] += f" ({best[1]}, {best[2]})"
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    # parting over all 65: strategies
    S = diag.pivot_table(index="step", columns=["K", "infoset"], values=["s0", "s1", "s2"])
    Ks = sorted(diag.K.unique(), key=float)
    arr = {k: np.stack([S[(s, k, i)].to_numpy() for s in ("s0", "s1", "s2") for i in range(4)], axis=1) for k in Ks}
    stp = S.index.to_numpy()
    part = []
    for k in Ks:
        if k == "1":
            continue
        D = np.nanmax(np.abs(arr[k] - arr["1"]), axis=1)
        part.append(dict(K=k, p3=stp[np.argmax(D > 1e-3)] if (D > 1e-3).any() else np.nan,
                         p1=stp[np.argmax(D > 0.1)] if (D > 0.1).any() else np.nan))
    part = pd.DataFrame(part)
    # floor against non-floor pairs
    flo = [k for k in Ks if lab.loc[k, "floor"]]
    non = [k for k in Ks if not lab.loc[k, "floor"]]
    pair = []
    for a in flo:
        for b in non:
            D = np.nanmax(np.abs(arr[a] - arr[b]), axis=1)
            pair.append(stp[np.argmax(D > 1e-3)] if (D > 1e-3).any() else np.nan)
    pair = np.array(pair, float)

    def clusters(t, tol=1e-3):
        i = np.nonzero(stp == t)[0][0]
        M = np.stack([arr[k][i] for k in Ks])
        lab_ = list(range(len(Ks)))

        def find(a):
            while lab_[a] != a:
                a = lab_[a]
            return a
        for a in range(len(Ks)):
            for b in range(a + 1, len(Ks)):
                if np.nanmax(np.abs(M[a] - M[b])) < tol:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        lab_[rb] = ra
        return len({find(a) for a in range(len(Ks))})
    cl = {t: clusters(t) for t in (100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 149_000) if t in stp}
    ev = read("f15-d24diag-events.csv")
    ev = ev[ev.kind.isin(["average", "extrapolated"])]
    sched = {kscale(g): x.sort_values("step").step.to_numpy() for g, x in ev.groupby("game")}
    ref = sched["1"]
    firsts = []
    for k, s in sched.items():
        if k == "1":
            continue
        n = min(len(s), len(ref))
        j = next((i for i in range(n) if s[i] != ref[i]), n)
        firsts.append(dict(K=k, idx=j, at=min(s[j] if j < len(s) else np.inf, ref[j] if j < len(ref) else np.inf)))
    fr = pd.DataFrame(firsts)
    out += ["", f"Over the 65 copies (every 50 iterations): a copy's strategy first differs from K = 1's by more than 1e-3 in some action "
            f"at iteration {part.p3.min():,.0f} to {part.p3.max():,.0f} (median {part.p3.median():,.0f}), by more than 0.1 at "
            f"{part.p1.min():,.0f} to {part.p1.max():,.0f} (median {part.p1.median():,.0f}). Floor copies against non-floor copies "
            f"({len(pair)} pairs): first differ by 1e-3 at {np.nanmin(pair):,.0f} to {np.nanmax(pair):,.0f} (median {np.nanmedian(pair):,.0f}).",
            "", "Distinct strategy profiles among the 65 (single linkage, 1e-3 in every action): " +
            ", ".join(f"{t:,}: {n}" for t, n in cl.items()) + ".", "",
            f"Restart schedules (restarts from the average or the extrapolation; events): the first restart at which a copy's iterations "
            f"differ from K = 1's is restart number {fr.idx.min() + 1} to {fr.idx.max() + 1} (median {fr.idx.median() + 1:.0f}), at iteration "
            f"{fr['at'].min():,.0f} to {fr['at'].max():,.0f} (median {fr['at'].median():,.0f}); K = 1's first restarts are at "
            + ", ".join(f"{int(v):,}" for v in ref[:6]) + ".", ""]
    a5 = rows[0][2]
    bp = max(pace_cols, key=lambda c: folded(a5[c]))
    from scipy.stats import spearmanr
    rho_since = spearmanr(F5[bp], F5.since_restart)[0]
    out += [f"The pace's product is reset at each restart (`:undo`), so it also measures time since the last restart: {bp} and the "
            f"iterations since the last restart at 5,000 (since_restart; medians {F5.since_restart[lab.loc[F5.index, 'floor']].median():,.0f} in "
            f"floor copies, {F5.since_restart[~lab.loc[F5.index, 'floor']].median():,.0f} in the others) have Spearman {rho_since:+.2f}; "
            f"since_restart alone gives a folded AUC of {folded(a5['since_restart']):.3f}.", ""]
    best_all = max(F5.columns, key=lambda c: folded(a5[c]))
    verdict = ("confirmed" if folded(a5[bp]) >= 0.9 else "refuted (the against holds)" if max(folded(a5[c]) for c in F5.columns) <= 0.7
               else "inconclusive: neither")
    out += ["### Verdict (follow-up 5)", "",
            f"- Best pace factor at 5,000: {bp}, folded AUC {folded(a5[bp]):.3f} (label floor, 12 of 65); best of all features {best_all} "
            f"{folded(a5[best_all]):.3f}; shuffled-label 95th percentile of the best feature {np.percentile(rows[0][4], 95):.3f}.",
            f"- Prediction (a pace factor >= 0.9): {verdict}.",
            f"- The copies part at iteration {int(min(first_macro))}" + (f" to {int(max(first_macro))}" if max(first_macro) > min(first_macro) else "")
            + " (the first relative difference above 1e-2 from K = 1, the 8 copies of the fine log), long before 5,000; a feature that "
            "separates floor from non-floor copies appears only later (the curve above).", ""]
    return lab


def tails(name, runs, cap, out, extra_cap=None):
    r = run_table(runs, extra_cap or cap)
    n = len(r)
    t = r["T"].to_numpy(float)
    t_cap = np.where(t <= cap + 5, t, np.nan)
    p10, p50, p90 = (order_stat(t_cap, q) for q in (0.1, 0.5, 0.9))
    ratio = p90 / p10 if np.isfinite(p90) and np.isfinite(p10) else np.nan
    bound = cap / p10 if not np.isfinite(p90) and np.isfinite(p10) else np.nan
    solved = {b: int((t <= b + 5).sum()) for b in (50_000, 150_000, 438_000, 500_000, 1_000_000) if b <= (extra_cap or cap)}
    row = dict(game=name, copies=n, p10=p10, p50=p50, p90=p90, ratio=ratio, bound=bound, **{f"by_{b}": v for b, v in solved.items()})
    if extra_cap:
        p90x = order_stat(t, 0.9)
        row["p90_1m"] = p90x
        row["ratio_1m"] = p90x / order_stat(t, 0.1) if np.isfinite(p90x) else np.nan
    return row, r


def fu6(out):
    rows = []
    d, rd = tails(D24, read("f15-d24.csv"), 500_000, out, extra_cap=1_000_000)
    s, rs = tails(S554, read("f15-s554.csv"), 500_000, out)
    rows = [d, s]
    out += ["## Follow-up 6: solve times to 500,000 over rounding copies", "",
            "| Game | Copies | Solved by 50,000 / 150,000 / 438,000 / 500,000 | P10 | Median | P90 | P90/P10 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: f"{v:,.0f}" if np.isfinite(v) else ">500k"  # noqa: E731
        rat = f"{r['ratio']:.1f}" if np.isfinite(r["ratio"]) else f">= {r['bound']:.1f} (censored)"
        out.append(f"| `{r['game']}` | {r['copies']} | {r['by_50000']} / {r['by_150000']} / {r['by_438000']} / {r['by_500000']} | {f(r['p10'])} | "
                   f"{f(r['p50'])} | {f(r['p90'])} | {rat} |")
    t15 = read("t15-runs.csv")
    out += ["", "Topic 15's 30 parameter variants (results/t15-runs.csv, to 150,000, old binary) for comparison: " + "; ".join(
        f"`{g}` {int((x.t_hit <= 50_005).sum())} of 30 solved by 50,000 and {int(x.t_hit.notna().sum())} of 30 by 150,000, "
        f"P10 {np.sort(x.t_hit.fillna(np.inf).to_numpy())[2]:,.0f}" for g, x in t15[t15.game.isin([D24, S554])].groupby("game")) + "."]
    out += ["", f"`{D24}` to 1,000,000: {d['by_1000000']} of {d['copies']} solved; P90 "
            + (f"{d['p90_1m']:,.0f}, P90/P10 {d['ratio_1m']:.1f}" if np.isfinite(d["p90_1m"]) else "still censored") + ".", ""]
    need = int(np.ceil(0.9 * d["copies"]))
    lo500 = d["ratio"] if np.isfinite(d["ratio"]) else d["bound"]
    lo1m = d["ratio_1m"] if np.isfinite(d["ratio_1m"]) else 1_000_000 / d["p10"]
    verdict = ("confirmed" if lo1m > 30 and d["by_438000"] < need else "refuted" if d["by_438000"] >= need else "inconclusive")
    out += ["### Verdict (follow-up 6)", "",
            f"- Prediction (`{D24}`: P90/P10 above 30, P90 past 438,000): to 500,000 the 90th percentile is "
            f"{('censored (past 500,000)' if not np.isfinite(d['p90']) else format(d['p90'], ',.0f'))}, so P90/P10 is at least {lo500:.1f}; "
            f"to 1,000,000 it is {('still censored, so P90/P10 is at least ' + format(lo1m, '.1f')) if not np.isfinite(d['ratio_1m']) else format(lo1m, '.1f')} "
            f"-> {verdict}.",
            f"- Against restated for {d['copies']} copies (90% solve by 438,000: at least {need} of {d['copies']}): {d['by_438000']} solve.",
            f"- `{S554}` ({s['copies']} copies): P90/P10 {s['ratio']:.1f} (P90 {s['p90']:,.0f}).", ""]
    # topic 03's copies are the same trajectories as K = 1, 1 +- 1e-10, 1 +- 2e-10 here
    f03 = read("f03-ucf-runs.csv")
    f03 = f03[(f03.game == D24) & (f03.rule == "ucf")]
    runs = read("f15-d24.csv")
    runs["K"] = runs.game.map(kscale)
    cmp = []
    for r in f03.itertuples():
        x = rd.set_index("K").loc[str(r.copy)]
        cmp.append(f"K = {r.copy}: topic 03 T_conv {r.converged_work:,.0f}" if np.isfinite(r.converged_work) else f"K = {r.copy}: topic 03 unconverged by 1M")
        cmp[-1] += f", here T {x['T']:,.0f}" if np.isfinite(x["T"]) else f", here unsolved at {x['end']:,} (NashConv {x['nc_end']:.1e})"
    f03dir = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/ucf")
    shared = same = 0
    for k in ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"):
        f = f03dir / f"duel_seed-24__ucf__{k}" / "curve.csv"
        if f.exists():
            j = pd.read_csv(f).merge(runs[runs.K == k], on="steps", suffixes=("_a", "_b"))
            shared += len(j)
            same += int(((j.nash_conv_a == j.nash_conv_b) & (j.nash_conv_last_a == j.nash_conv_last_b)).sum())
    check = (f"Their curves (on F:, f03/ucf) equal these runs at {same} of {shared} shared checkpoints, bit for bit." if shared else
             "(Their curves on F: were not found, so the trajectories were not compared here.)")
    out += ["Topic 03's UCF copies of `duel:seed=24` (results/f03-ucf-runs.csv) are the same five scales as k = 0, +-1, +-2 here, so the same "
            "trajectories; they add no independent copies. " + check + " Their T_conv (last iterate at most 1e-13 of the range, i.e. 2e-13, 16 checkpoints a "
            "decade) against T here (below 1e-12; runs stop at the first checkpoint past 50,000 below it): " + "; ".join(cmp) + ".", ""]
    return rd, rs


def main():
    if sys.argv[1:] == ["slim"]:
        slim()
        return
    out = ["# Topic 15 follow-ups 5 and 6: `duel:seed=24` and the solve-time tails", "",
           "Written by `analysis/f15_d24.py`. " + " ".join(" ".join(__doc__.split("\n\n")[1:]).split()), ""]
    fu5(out)
    fu6(out)
    (RESULTS / "f15-d24.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
