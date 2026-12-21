"""Topic 03's follow-ups: results/f03-tables.md

    python analysis/f03_followups.py            all sections
    python analysis/f03_followups.py fu6        one section (fu1, fu2, fu3, fu4, fu5, fu6), printed

Follow-ups 3, 4 and 6 need no new runs: they read topic 03's results (t03-runs.csv,
t03-runs-actions.csv, t03-cycles.csv, or their .csv.gz). Follow-ups 1, 2 and 5 read the
results of experiments/f03_drift.py, f03_ucf.py and f03_local.py.

Halves: the lab's half A / half B of the 192 mixed games (analysis/e10.py halves() on the
192, as experiments/rep_shift.py half_b() takes it), intersected with the stalled games.
Topic 03 itself split the 58 games with the same function, which is a different split.
"""

import gzip
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TIE = 1e-11
THRESHOLD = 2 / 3          # E12's cycle threshold 2 / (1 + 2 theta), theta = 1 (pdcfr+'s full prediction)
SIGNAL30 = "signal:seed=30"  # topic 01's follow-up: cycles in some rounding copies, drifts in others


def read(name):
    p = RESULTS / name
    if p.exists():
        return pd.read_csv(p)
    gz = RESULTS / (name + ".gz")
    return pd.read_csv(gz) if gz.exists() else None


def gzip_csv(name):
    src = RESULTS / name
    if src.exists():
        with open(src, "rb") as f, gzip.open(RESULTS / (name + ".gz"), "wb") as g:
            shutil.copyfileobj(f, g)


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan, np.nan, int(ok.sum())
    r, p = spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def fmt(r):
    s, p, n = r
    return f"{s:+.2f} (p {p:.2g}, n {n})" if np.isfinite(s) else f"– (n {n})"


def halves():
    t = read("e4-targets.csv")
    mixed = sorted(t[~t.degenerate.astype(bool)].game.unique())
    shuffled = list(mixed)
    random.Random(7).shuffle(shuffled)
    return set(shuffled[: len(shuffled) // 2]), set(shuffled[len(shuffled) // 2:])


def partial_spearman(x, y, controls):
    """Spearman partial correlation: Pearson correlation of the residuals of rank(x) and
    rank(y) after least squares on the ranks of the controls"""
    df = pd.DataFrame({"x": x, "y": y, **{f"c{i}": c for i, c in enumerate(controls)}}).replace([np.inf, -np.inf], np.nan).dropna()
    r = df.rank()
    Z = np.column_stack([np.ones(len(r))] + [r[f"c{i}"].values for i in range(len(controls))])
    res = []
    for col in ("x", "y"):
        beta, *_ = np.linalg.lstsq(Z, r[col].values, rcond=None)
        res.append(r[col].values - Z @ beta)
    return float(np.corrcoef(res[0], res[1])[0, 1]), len(df)


# ---------------------------------------------------------------- topic 03's runs


def t03_runs():
    runs = read("t03-runs.csv")
    p = runs[runs.rule == "pdcfr+"].set_index("game").copy()
    p["settled"] = p.t_settle <= p.iterations * 2 / 3
    p["conv"] = p.converged.notna()
    return p


def last_join(p):
    """Per game, the last action to join: among the actions that end played at z (topic
    03's tracked actions), the one whose support status changed last; ties go to the
    smallest sequence probability. Returns its z-probability, behaviour and last change."""
    a = read("t03-runs-actions.csv")
    a = a[(a.rule == "pdcfr+") & a.played]
    out = {}
    for g, x in a.groupby("game"):
        m = x.last_flip.max()
        y = x[x.last_flip == m].sort_values("prob").iloc[0]
        out[g] = {"join_prob": y.prob, "join_behaviour": y.behaviour, "join_last": int(m), "join_ties": int((x.last_flip == m).sum())}
    return pd.DataFrame(out).T.reindex(p.index)


# ---------------------------------------------------------------- follow-up 6: what delta_b stands for


def fu6():
    p = t03_runs()
    p = p.join(last_join(p))
    x = p[p.settled].copy()
    y = np.log10(x.t_settle.clip(lower=1))
    b = -np.log10(x.delta_b)
    seq = np.log10(x.sequences)
    j = -np.log10(x.join_prob.astype(float))
    a, bh = halves()
    out = ["## Follow-up 6: what delta_b stands for", "",
           f"Topic 03's {len(x)} settled `pdcfr+` runs (results/t03-runs.csv, `rule == \"pdcfr+\"`, `t_settle <= 2/3 iterations`). "
           "Spearman (rank) correlations; partial correlations are Pearson correlations of the rank residuals after "
           "least squares on the controls' ranks. Signs as in topic 03: log(1 / margin) against log T_settle. "
           "The last action to join is, per game, the action that ends played at z whose support status changed last "
           "(results/t03-runs-actions.csv, `played`, largest `last_flip`; ties to the smallest `prob`).", ""]
    rows = [("log(1/delta_b) with log T_settle (topic 03's +0.80)", rho(b, y)),
            ("log(1/p_join) with log T_settle", rho(j, y)),
            ("log(1/delta_b) with log(1/p_join)", rho(b, j)),
            ("log(1/delta_b) with log sequences", rho(b, seq)),
            ("log sequences with log T_settle", rho(seq, y))]
    out += ["| Correlation | All settled |", "|---|---|"]
    out += [f"| {name} | {fmt(r)} |" for name, r in rows]
    out += ["", "| Partial correlation of log(1/delta_b) with log T_settle, controlling for | All settled | Half A | Half B |",
            "|---|---|---|---|"]
    for name, ctrl in (("nothing (plain Spearman)", []), ("log sequences", [seq]), ("log(1/p_join)", [j]),
                       ("log sequences and log(1/p_join)", [seq, j])):
        cells = []
        for sel in (np.ones(len(x), bool), x.index.isin(a), x.index.isin(bh)):
            if ctrl:
                r, n = partial_spearman(b[sel].values, y[sel].values, [c[sel].values for c in ctrl])
            else:
                r, _, n = rho(b[sel], y[sel])
            cells.append(f"{r:+.2f} (n {n})")
        out.append(f"| {name} | {' | '.join(cells)} |")
    rng = np.random.default_rng(3)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        boot.append(partial_spearman(b.values[i], y.values[i], [seq.values[i], j.values[i]])[0])
    out += ["", f"Bootstrap (2,000 resamples of the {len(x)} games) of the partial correlation controlling for both: "
            f"5-95% band {np.nanpercentile(boot, 5):+.2f} to {np.nanpercentile(boot, 95):+.2f}."]
    # the reverse: does p_join keep information once delta_b is known?
    r1, n1 = partial_spearman(j.values, y.values, [b.values])
    r2, n2 = partial_spearman(j.values, y.values, [b.values, seq.values])
    same = (x.join_prob.astype(float) == x.delta_b)
    out += ["", f"- The other way round: log(1/p_join) with log T_settle controlling for log(1/delta_b): {r1:+.2f} (n {n1}); "
            f"for log(1/delta_b) and log sequences: {r2:+.2f}.",
            f"- The last action to join is delta_b's own sequence on {int(same.sum())} of {len(x)} games; p_join is within 10x of "
            f"delta_b on {int(((x.join_prob.astype(float) / x.delta_b) < 10).sum())}.",
            f"- p_join, median {x.join_prob.astype(float).median():.1e} (quartiles {x.join_prob.astype(float).quantile(.25):.1e} to "
            f"{x.join_prob.astype(float).quantile(.75):.1e}); delta_b, median {x.delta_b.median():.1e}.", ""]
    x[["sequences", "t_settle", "delta_b", "delta_a", "join_prob", "join_behaviour", "join_last", "join_ties"]].to_csv(RESULTS / "f03-deltab.csv")
    return out


# ---------------------------------------------------------------- follow-ups 3 and 4: the cycle windows


def cycles():
    """One row per cycle (game, player, infoset, action) of results/t03-cycles.csv: its
    windows, whether it ended (no window of it after its last, before the game's last
    window), g's path"""
    raw = read("t03-cycles.csv")
    grid = {g: sorted(x["T"].unique()) for g, x in raw.groupby("game")}
    crowded = raw.groupby(["game", "T"]).cyclers.max()
    crowded = set(crowded[crowded > 20].index)  # windows where only the top 20 cyclers were recorded
    c = raw[raw.flips > 0]
    res = []
    for (g, p, i, a), x in c.groupby(["game", "player", "infoset", "action"]):
        x = x.sort_values("T")
        Ts = list(x["T"])
        w = [grid[g].index(t) for t in Ts]
        res.append(dict(game=g, player=int(p), infoset=int(i), action=int(a), n=len(x), first=Ts[0], last=Ts[-1],
                        w_first=w[0], w_last=w[-1], ended=Ts[-1] < grid[g][-1], contiguous=(w[-1] - w[0] + 1 == len(w)),
                        g0=x.g.iloc[0], g1=x.g.iloc[-1], Ts=Ts, gs=list(x.g), ws=w,
                        crowded_end=any((g, t) in crowded for t in grid[g][w[-1]:w[-1] + 2])))
    return pd.DataFrame(res), grid


def fu3():
    c, grid = cycles()
    y = c[(c.n >= 6) & c.ended].copy()
    preds, slopes = [], []
    for _, r in y.iterrows():
        h = r.n // 2
        T = np.log10(np.array(r.Ts[:h], float))
        G = np.log10(np.clip(np.array(r.gs[:h], float), 1e-12, None))
        k, b0 = np.polyfit(T, G, 1)
        slopes.append(k)
        preds.append(10 ** ((np.log10(THRESHOLD) - b0) / k) if k < 0 else np.inf)
    y["slope"] = slopes
    y["predicted"] = preds
    y["half_T"] = [r.Ts[r.n // 2 - 1] for _, r in y.iterrows()]
    y["in_band"] = (y.g1 >= 0.6) & (y.g1 <= 0.9)
    out = ["## Follow-up 3: a cycle's end from its g trajectory", "",
           "Cycles from results/t03-cycles.csv (`pdcfr+`, 40-iteration windows 8 a decade from 1,000 on the 10 cycling and 4 "
           "drifting hard games; an action cycles in a window if its support status changes in at least 20 of the 40 "
           "iterations). A cycle ends at its last window if the game has later windows. For each of the cycles spanning at "
           "least 6 windows that end, log10 g is fitted against log10 T over the first half of its windows (n // 2) and "
           "extrapolated to g = 2/3; the predicted end is where the line crosses it (none if g isn't falling). The actual end is "
           "the start of the cycle's last window. Window counts follow topic 03's table (windows need not be contiguous).", ""]
    rows = []
    for name, sel in (("all ending cycles of 6+ windows", np.ones(len(y), bool)),
                      ("those whose last g is in [0.6, 0.9] (the prediction's set)", y.in_band.values),
                      ("the same without signal:seed=30", (y.in_band & (y.game != SIGNAL30)).values),
                      ("last g above 1", (y.g1 > 1).values)):
        z = y[sel]
        fin = np.isfinite(z.predicted)
        pr = np.where(fin, z.predicted, 1e30)
        r_all = rho(np.log10(pr), np.log10(z["last"]))
        r_fin = rho(np.log10(z.predicted[fin]), np.log10(z["last"][fin]))
        base = rho(np.log10(z.half_T), np.log10(z["last"]))
        ratio = (z.predicted[fin] / z["last"][fin])
        mult = np.log10(z["last"] / z.half_T).values
        loo = np.array([np.median(np.delete(mult, i)) for i in range(len(mult))]) if len(mult) > 1 else np.array([np.nan])
        pers = np.log10(z.half_T.values) + loo - np.log10(z["last"].values)
        part = partial_spearman(np.log10(pr), np.log10(z["last"].values), [np.log10(z.half_T.values)])[0]
        rows.append(f"| {name} | {len(z)} | {int((~fin).sum())} | {fmt(r_all)} | {fmt(r_fin)} | {fmt(base)} | {part:+.2f} | "
                    f"{ratio.median():.2g} | {((ratio > 0.5) & (ratio < 2)).mean():.0%} | {(np.abs(pers) < np.log10(2)).mean():.0%} |")
    out += ["| Cycles | n | g not falling over the first half | Spearman, predicted end with actual (not falling ranked last) | "
            "the same, falling only | baseline: the first half's last window with the actual end | partial: predicted with actual, given the first half's last window | "
            "predicted / actual (median, falling) | within 2x | baseline within 2x (first half's end times the others' median multiple) |",
            "|---|---|---|---|---|---|---|---|---|---|"] + rows
    z = y[y.in_band]
    out += ["", f"Slopes of log g on log T over the first half (prediction's set, n {len(z)}): median {z.slope.median():+.2f}, "
            f"quartiles {z.slope.quantile(.25):+.2f} to {z.slope.quantile(.75):+.2f}; positive on {int((z.slope >= 0).sum())}.",
            f"Ending cycles of 6+ windows by game: " + ", ".join(f"`{g}` {n}" for g, n in y.game.value_counts().items()) + ".", ""]
    y.drop(columns=["Ts", "gs", "ws"]).to_csv(RESULTS / "f03-cycle-ends.csv", index=False)
    return out


def fu4():
    c, grid = cycles()
    ends = {g: list(x.w_last[x.ended]) for g, x in c.groupby("game")}
    keyed = c.set_index(["game", "player", "infoset", "action"])

    def coincide(g, w, me, offsets):
        """another ending cycle of the game ends at window w + o for some o in offsets"""
        others = c[(c.game == g) & c.ended & ~((c.player == me[0]) & (c.infoset == me[1]) & (c.action == me[2]))]
        return bool(others.w_last.isin([w + o for o in offsets]).any())

    out = ["## Follow-up 4: are the high-g cycle ends coupled?", "",
           "Long cycles (6+ windows, as in follow-up 3) that end, from results/t03-cycles.csv. A cycle's end coincides with another's "
           "if another cycle of the same game (any infoset, either player) has its last window at the given offset from this "
           "one's last window (in the game's window grid, 8 a decade). The random-window rate takes, for each cycle, every one "
           "of its windows except the last, as if the cycle ended there, and asks the same question.", ""]
    head = ["| Long cycles ending with | n | criterion | at their end | random window of the same cycle |", "|---|---|---|---|---|"]
    rows = []
    for nmin in (6, 10):
        y = c[(c.n >= nmin) & c.ended]
        for label, sel in (("g > 1", y.g1 > 1), ("g in [0.6, 0.9]", (y.g1 >= 0.6) & (y.g1 <= 0.9)), ("g > 1, without signal:seed=30", (y.g1 > 1) & (y.game != SIGNAL30)),
                           ("g > 1, end window uncrowded", (y.g1 > 1) & ~y.crowded_end)):
            z = y[sel]
            for crit, offs in (("same window", (0,)), ("same or next (as posed)", (0, 1)), ("within one window either side", (-1, 0, 1))):
                at_end = np.mean([coincide(r.game, r.w_last, (r.player, r.infoset, r.action), offs) for _, r in z.iterrows()]) if len(z) else np.nan
                rand = []
                for _, r in z.iterrows():
                    ws = [w for w in r.ws if w != r.w_last]
                    if ws:
                        rand.append(np.mean([coincide(r.game, w, (r.player, r.infoset, r.action), offs) for w in ws]))
                rows.append(f"| {nmin}+ windows, {label} | {len(z)} | {crit} | {at_end:.0%} | {np.mean(rand) if rand else np.nan:.0%} |")
    out += head + rows
    def coincide_low(g, w, me):
        others = c[(c.game == g) & c.ended & (c.g1 < 1) & ~((c.player == me[0]) & (c.infoset == me[1]) & (c.action == me[2]))]
        return bool(others.w_last.isin([w]).any())
    for label, sel in (("high-g ends (6+ windows, g > 1)", lambda y: y.g1 > 1), ("the same without signal:seed=30", lambda y: (y.g1 > 1) & (y.game != SIGNAL30)),
                       ("ends with g in [0.6, 0.9], for comparison", lambda y: (y.g1 >= 0.6) & (y.g1 <= 0.9))):
        y = c[(c.n >= 6) & c.ended]
        y = y[sel(y)]
        at_end = np.mean([coincide_low(r.game, r.w_last, (r.player, r.infoset, r.action)) for _, r in y.iterrows()])
        rand = np.mean([np.mean([coincide_low(r.game, w, (r.player, r.infoset, r.action)) for w in r.ws if w != r.w_last])
                        for _, r in y.iterrows() if len(r.ws) > 1])
        out += [f"- A candidate driver, another cycle (any length) ending with g below 1 in the same window; {label}, n {len(y)}: "
                f"{at_end:.0%} at their end, {rand:.0%} at a random window of the same cycle."]
    out[-3] = "\n" + out[-3]
    # how many other cycles end with the high-g ones, and where the high-g ends sit
    y = c[(c.n >= 6) & c.ended & (c.g1 > 1)]
    same = [int(((c.game == r.game) & c.ended & (c.w_last == r.w_last)).sum() - 1) for _, r in y.iterrows()]
    lastw = {g: max(ends[g]) if ends.get(g) else None for g in ends}
    at_final = [r.w_last == lastw[r.game] for _, r in y.iterrows()]
    out += ["", f"- High-g ends (6+ windows, g > 1, n {len(y)}): other cycles ending in the same window, median {np.median(same):.0f} "
            f"(mean {np.mean(same):.1f}); {int(np.sum(at_final))} of {len(y)} are in their game's last window with any cycle ending "
            f"(the plateau's end).",
            "- Windows where more than 20 actions cycled kept only the top 20 (experiments/t03_neartie.py cycle_windows), so a cycle "
            f"can seem to end there; {int(y.crowded_end.sum())} of the high-g ends are at or just before such a window.", ""]
    by = y.groupby("game").size()
    out += ["High-g ends by game: " + ", ".join(f"`{g}` {n}" for g, n in by.items()) + ".", ""]
    return out



# ---------------------------------------------------------------- follow-up 1: drift or rounding on the duels


def fits(t, nc):
    """power law over [1e4, 1e6] and [1e5, 1e6], and a linear rate (log NashConv linear in t) over [1e5, 1e6]"""
    t, nc = np.asarray(t, float), np.asarray(nc, float)
    out = {}
    for lo, key in ((1e4, "2dec"), (1e5, "1dec")):
        s = (t >= lo) & (nc > 0)
        X, Y = np.log10(t[s]), np.log10(nc[s])
        k, b = np.polyfit(X, Y, 1)
        out[f"p_{key}"] = -k
        out[f"r2_pow_{key}"] = 1 - np.var(Y - (k * X + b)) / np.var(Y)
    s = (t >= 1e5) & (nc > 0)
    X, Y = t[s], np.log10(nc[s])
    k, b = np.polyfit(X, Y, 1)
    out["decades_per_100k"] = -k * 1e5
    out["r2_lin_1dec"] = 1 - np.var(Y - (k * X + b)) / np.var(Y)
    out["t_at_1e-13"] = (np.log10(1e-13) - b) / k if k < 0 else np.inf
    return out


def fu1():
    tr = read("t03-runs-traces.csv")
    tr = tr[tr.rule == "pdcfr+"]
    runs = t03_runs()
    lp = read("f03-drift-lp.csv")
    games = list(lp.game) if lp is not None else []
    out = ["## Follow-up 1: drift or rounding on the duels that settle but never converge", "",
           f"The {len(games)} duels whose `pdcfr+` support settled but whose last iterate never reached 1e-13 of the range in topic 03's "
           "million iterations (results/t03-runs.csv: `converged` empty, `t_settle <= 2/3 iterations`).", ""]
    rows = []
    for g in games:
        x = tr[tr.game == g].sort_values("t")
        f = fits(x.t, x.nc)
        nc_at = lambda T: x.nc.iloc[(x.t - T).abs().argmin()]  # noqa: E731
        L = lp.set_index("game").loc[g]
        rows.append(f"| `{g}` | {int(runs.loc[g, 'sequences'])} | {int(runs.loc[g, 't_settle']):,} | {int(L.support_p1)} / {int(L.support_p2)} | "
                    f"{nc_at(1e4):.1e} | {nc_at(1e5):.1e} | {nc_at(1e6):.1e} | {f['p_2dec']:.2f} ({f['r2_pow_2dec']:.2f}) | "
                    f"{f['p_1dec']:.2f} ({f['r2_pow_1dec']:.2f}) | {f['decades_per_100k']:.2f} ({f['r2_lin_1dec']:.2f}) | {f['t_at_1e-13']:,.0f} | "
                    f"{max(abs(L.value_gap), abs(L.value_gap_p2)):.0e}, {L.restricted_nc_full:.0e} |")
    out += ["Last-iterate NashConv over the range from topic 03's recorded runs (results/t03-runs-traces.csv). p is the power-law exponent "
            "(NashConv ~ t^-p, least squares on log-log) with R^2 in brackets; the linear rate is the slope of log10 NashConv against t "
            "(decades per 100,000 iterations), with the iteration where that line reaches 1e-13. The restricted LP keeps each player's "
            "sequences with realisation probability above 1e-9 in the final iterate (results/f03-drift-lp.csv): the gap between its "
            "value and the game's, and the full game's NashConv of its solution, both over the range.", "",
            "| Game | Seq. | T_settle | support P1 / P2 (sequences) | NC 1e4 | NC 1e5 | NC 1e6 | p over [1e4, 1e6] | p over [1e5, 1e6] | "
            "linear rate over [1e5, 1e6] | reaches 1e-13 at | restricted LP: value gap, NashConv |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    rr = read("f03-drift-rerun.csv")
    if rr is not None:
        out += ["**Double-double continuations** (results/f03-drift-rerun.csv). Topic 03's float64 run reproduced to iteration 900,000 "
                "(its NashConv equal to the recorded trace's at every recorded checkpoint), its state saved, and continued to 1,000,000 "
                "in float64 and in double-double from the same state. NashConv of each profile evaluated in float64 and in double-double "
                "(`nc_dd_eval`).", "",
                "| Game | t | float64 run | double-double run | dd / f64 (both dd-evaluated) | float64 run, dd-evaluated | dd run, dd-evaluated |", "|---|---|---|---|---|---|---|"]
        for g in sorted(rr.game.unique()):
            a = rr[(rr.game == g) & (rr.kind == "f64")].set_index("t")
            b = rr[(rr.game == g) & (rr.kind == "dd")].set_index("t")
            j = a.join(b, lsuffix="_f", rsuffix="_d", how="inner")
            for t in [x for x in j.index if x % 20_000 == 0 or x == j.index.max()]:
                r = j.loc[t]
                out.append(f"| `{g}` | {t:,} | {r.nc_f:.4e} | {r.nc_d:.4e} | {r.nc_dd_eval_d / r.nc_dd_eval_f:.5f} | {r.nc_dd_eval_f:.4e} | {r.nc_dd_eval_d:.4e} |")
            ratio = j.nc_dd_eval_d / j.nc_dd_eval_f
            out.append(f"| `{g}` | all {len(j)} checkpoints | | | {ratio.min():.5f} to {ratio.max():.5f} | | |")
        out += [""]
        full = rr[rr.kind.str.startswith("full")]
        if len(full):
            out += ["**Full double-double runs from iteration 1** against topic 03's float64 run (results/f03-drift-rerun.csv, `kind` full:N; "
                    "the float64 side from results/t03-runs-traces.csv).", "",
                    "| Game | t | float64 (recorded) | double-double (dd-evaluated) | ratio |", "|---|---|---|---|---|"]
            for g in sorted(full.game.unique()):
                y = full[full.game == g].set_index("t")
                x = tr[tr.game == g].set_index("t").nc
                common = sorted(set(y.index) & set(x.index))
                for t in [c for c in common if c in (100, 300, 1000, 10000) or c >= 100000][::1]:
                    out.append(f"| `{g}` | {t:,} | {x.loc[t]:.3e} | {y.loc[t].nc_dd_eval:.3e} | {y.loc[t].nc_dd_eval / x.loc[t]:.3f} |")
                rat = np.array([y.loc[t].nc_dd_eval / x.loc[t] for t in common if t >= 100000])
                out.append(f"| `{g}` | all {len(rat)} recorded checkpoints from 100,000 | | | {rat.min():.3f} to {rat.max():.3f} |")
            out += [""]
    cp = read("f03-drift-copies.csv")
    if cp is not None:
        out += ["**Float64 rounding copies** (results/f03-drift-copies.csv): topic 03's run on the game with every payoff times K "
                "(K = 1 is the recorded run, K+ = 1 + 1e-10, K- = 1 - 1e-10).", "",
                "| Game | NC 1e6: K=1 / K+ / K- | copy / recorded at 1e6 | p over [1e4, 1e6]: K=1 / K+ / K- | p over [1e5, 1e6]: K=1 / K+ / K- | "
                "linear rate (decades per 100k): K=1 / K+ / K- |", "|---|---|---|---|---|---|"]
        cnt = {"p2": [0, 0, 0], "nc": [0, 0, 0], "acc": [0, 0, 0], "n": 0}
        for g in games:
            x = tr[tr.game == g].set_index("t").nc
            c1 = cp[(cp.game == g) & (cp.kind == "copy1.0000000001")].set_index("t").nc
            c2 = cp[(cp.game == g) & (cp.kind == "copy0.9999999999")].set_index("t").nc
            if not len(c1) or not len(c2):
                continue
            f = [fits(s_.index, s_.values) for s_ in (x, c1, c2)]
            cnt["n"] += 1
            for i, (s_, fi) in enumerate(zip((x, c1, c2), f)):
                cnt["p2"][i] += fi["p_2dec"] < 1
                cnt["nc"][i] += s_.iloc[-1] > 1e-11
                cnt["acc"][i] += fi["p_1dec"] > fi["p_2dec"]
            out.append(f"| `{g}` | {x.iloc[-1]:.2e} / {c1.iloc[-1]:.2e} / {c2.iloc[-1]:.2e} | {c1.iloc[-1] / x.iloc[-1]:.2f}, {c2.iloc[-1] / x.iloc[-1]:.2f} | "
                       + " / ".join(f"{fi['p_2dec']:.2f}" for fi in f) + " | " + " / ".join(f"{fi['p_1dec']:.2f}" for fi in f) + " | "
                       + " / ".join(f"{fi['decades_per_100k']:.2f}" for fi in f) + " |")
        out += ["", f"Of the {cnt['n']} duels, per copy (K=1 / K+ / K-): p < 1 over [1e4, 1e6] on {' / '.join(map(str, cnt['p2']))}; "
                f"NashConv above 1e-11 at 1e6 on {' / '.join(map(str, cnt['nc']))}; the last decade's p above the two decades' "
                f"(accelerating) on {' / '.join(map(str, cnt['acc']))}.", ""]
    ex = read("f03-drift-extend.csv")
    if ex is not None:
        out += ["**Extension past a million** (results/f03-drift-extend.csv): the float64 run from its saved state at 900,000, NashConv every "
                "10,000, until it first reaches 1e-13 of the range, then 100,000 more (at most 3,000,000).", "",
                "| Game | predicted (linear rate over [1e5, 1e6]) | first at or below 1e-13 | predicted / actual | NashConv at the end |", "|---|---|---|---|---|"]
        for g in sorted(ex.game.unique()):
            y = ex[ex.game == g].sort_values("t")
            x = tr[tr.game == g].sort_values("t")
            pred = fits(x.t.values, x.nc.values)["t_at_1e-13"]
            hit = y.first_floor.iloc[0]
            out.append(f"| `{g}` | {pred:,.0f} | {hit:,.0f} | {pred / hit:.2f} | {y.nc.iloc[-1]:.1e} at {y.t.iloc[-1]:,} |" if hit == hit else
                       f"| `{g}` | {pred:,.0f} | not by {y.t.iloc[-1]:,} | | {y.nc.iloc[-1]:.1e} at {y.t.iloc[-1]:,} |")
        out += [""]
    return out


# ---------------------------------------------------------------- follow-up 2: settling under UCF


CYCLE4 = ["leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5"]
DRIFT2 = ["duel:seed=53", "duel:seed=51"]


def fu2():
    d = read("f03-ucf-runs.csv")
    if d is None:
        return []
    d["copy"] = d["copy"].astype(str)
    runs = t03_runs()
    delta = runs.delta
    ucf = d[d.rule == "ucf"]
    pdl = d[(d.rule == "pdcfr+") & (d["copy"] != "py")]
    py = d[(d.rule == "pdcfr+") & (d["copy"] == "py")].set_index("game")
    out = ["## Follow-up 2: settling under UCF", "",
           "experiments/f03_ucf.py. UCF (`lab run`, five rounding copies: payoffs times 1, 1 +- 1e-10, 1 +- 2e-10) on topic 03's 58 games; "
           "`pdcfr+` on the lab's definition of the support in topic 03's Python engine on all 58 (`copy` py) and in the lab "
           "(`pdcfr+/restart-avg:0.5:1.5/cap:0`, copies 1 and 1.0000000001) on the six dose games and four more. Support: sequences with "
           "realisation probability above 1e-6, tracked every iteration (the lab's `--support` log), so a cycle's phase can't alias it "
           "(topic 01's note on E12's checkpoint statistic). T_conv: first checkpoint (16 a decade) with last-iterate NashConv at most 1e-13 "
           "of the range; T_settle: the last support change up to max(1.5 T_conv, T_conv + 2000), or the run's end; settled: T_settle at "
           "most 2/3 of that (results/f03-ucf-runs.csv). delta is topic 03's, at `pdcfr+`'s converged point (results/t03-runs.csv).", ""]
    # definitions
    both = py.dropna(subset=["t_settle_t03def"])
    r_def = rho(np.log10(both.t_settle.clip(lower=1)), np.log10(both.t_settle_t03def.clip(lower=1)))
    same = (both.t_settle == both.t_settle_t03def).sum()
    within = ((both.t_settle.clip(lower=1) / both.t_settle_t03def.clip(lower=1)).between(0.5, 2)).sum()
    out += [f"**Definitions.** In the Python runs, T_settle on the lab's definition against topic 03's (behaviour above 1e-9 at infosets "
            f"the final iterate reaches): Spearman {fmt(r_def)}; equal on {same}, within 2x on {within} of {len(both)}. "
            f"The Python run's topic-03 T_settle equals topic 03's recorded one on "
            f"{int((both.t_settle_t03def == runs.t_settle.reindex(both.index)).sum())} of {len(both)} (the same engine and game).", ""]
    # status overview
    def status(x):
        return f"{int(x.converged.notna().sum())} converged, {int(x.settled.sum())} settled of {len(x)}"
    out += [f"- UCF: {status(ucf)} runs ({ucf.game.nunique()} games); runs settled in every copy: "
            f"{int(ucf.groupby('game').settled.all().sum())} games, in none: {int((~ucf.groupby('game').settled.any()).sum())}.",
            f"- pdcfr+ (Python, lab definition): {status(py)}; pdcfr+ (lab): {status(pdl)}.", ""]
    # the six dose games
    out += ["**The four cycle games and the two drift duels.** T_settle per copy; the ratio pdcfr+ / UCF over every pair of a pdcfr+ "
            "copy (py, lab 1, lab 1.0000000001) and a UCF copy.", "",
            "| Game | kind | pdcfr+ T_settle (py; lab 1; lab K+) | UCF T_settle (5 copies) | UCF settled | UCF T_conv (median) | "
            "pdcfr+ / UCF: min to max (median) | 5-95% band | prediction | holds in every pair |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    picks = {}
    for g in CYCLE4 + DRIFT2:
        pc = [py.loc[g, "t_settle"]] if g in py.index else []
        pl = pdl[pdl.game == g].sort_values("copy")
        pc += list(pl.t_settle)
        uc = ucf[ucf.game == g].sort_values("copy")
        if not len(uc) or not pc:
            continue
        lo, hi, b5, b95, med = band(np.clip(pc, 1, None), uc.t_settle.clip(lower=1))
        kind = "cycle" if g in CYCLE4 else "drift"
        if kind == "cycle":
            pred, ok = ">= 3", lo >= 3
        else:
            pred, ok = "1/1.5 to 1.5", (lo >= 1 / 1.5) and (hi <= 1.5)
        picks[g] = (np.clip(pc, 1, None), uc.t_settle.clip(lower=1).values)
        out.append(f"| `{g}` | {kind} | {'; '.join(f'{int(t):,}' for t in pc)} | {', '.join(f'{int(t):,}' for t in uc.t_settle)} | "
                   f"{int(uc.settled.sum())} of {len(uc)} | {uc.converged.median():,.0f} | {lo:.2f} to {hi:.2f} ({med:.2f}) | {b5:.2f} to {b95:.2f} | "
                   f"{pred} | {'yes' if ok else 'no'} |")
    if all(g in picks for g in CYCLE4):
        rng = np.random.default_rng(5)
        gm = np.zeros(20000)
        for g in CYCLE4:
            a, b = picks[g]
            gm += np.log(a[rng.integers(0, len(a), 20000)] / b[rng.integers(0, len(b), 20000)])
        gm = np.exp(gm / len(CYCLE4))
        out += ["", f"Geometric mean of pdcfr+ / UCF over the four cycle games: median {np.median(gm):.1f}, 5-95% band "
                f"{np.percentile(gm, 5):.1f} to {np.percentile(gm, 95):.1f} (20,000 picks of one copy per game and rule)."]
    # the delta correlation
    out += ["", "**delta against T_settle** (Spearman of log10 T_settle with log10(1/delta), settled runs only; for UCF, the median and 5-95% "
            "band over 20,000 picks of one copy per game).", "",
            "| Rule | Games | All | Half A | Half B | without signal:seed=30 |", "|---|---|---|---|---|---|"]
    A, B = halves()

    def corr(x):
        x = x[x.settled]
        return rho(np.log10(x.t_settle.clip(lower=1)), -np.log10(delta.reindex(x.game).values))[0]

    rng = np.random.default_rng(9)
    games = sorted(ucf.game.unique())
    res = {k: [] for k in ("all", "A", "B", "no30")}
    nset = []
    if games:
        T = np.array([ucf[ucf.game == g].sort_values("copy").t_settle.clip(lower=1).values[:5] for g in games], dtype=float)
        S = np.array([ucf[ucf.game == g].sort_values("copy").settled.values[:5] for g in games], dtype=bool)
        dl = -np.log10(delta.reindex(games).values)
        inA = np.array([g in A for g in games])
        inB = np.array([g in B for g in games])
        no30 = np.array([g != SIGNAL30 for g in games])
        rows = np.arange(len(games))
        for _ in range(20000):
            c = rng.integers(0, T.shape[1], len(games))
            t, ok = np.log10(T[rows, c]), S[rows, c]
            nset.append(int(ok.sum()))
            for key, sel in (("all", ok), ("A", ok & inA), ("B", ok & inB), ("no30", ok & no30)):
                res[key].append(rho(t[sel], dl[sel])[0])
    if res["all"]:
        cell = lambda v: f"{np.nanmedian(v):+.2f} ({np.nanpercentile(v, 5):+.2f} to {np.nanpercentile(v, 95):+.2f})"  # noqa: E731
        out.append(f"| UCF | {len(games)} (settled per pick: {min(nset)} to {max(nset)}) | {cell(res['all'])} | {cell(res['A'])} | {cell(res['B'])} | {cell(res['no30'])} |")
    pyr = py.reset_index()
    out.append(f"| pdcfr+, Python, lab definition | {len(pyr)} (settled {int(pyr.settled.sum())}) | {corr(pyr):+.2f} | {corr(pyr[pyr.game.isin(A)]):+.2f} | "
               f"{corr(pyr[pyr.game.isin(B)]):+.2f} | {corr(pyr[pyr.game != SIGNAL30]):+.2f} |")
    t3 = runs.reset_index().rename(columns={"index": "game"})
    out.append(f"| pdcfr+, topic 03 (its definition) | {len(t3)} (settled {int(t3.settled.sum())}) | {corr(t3):+.2f} | {corr(t3[t3.game.isin(A)]):+.2f} | "
               f"{corr(t3[t3.game.isin(B)]):+.2f} | {corr(t3[t3.game != SIGNAL30]):+.2f} |")
    # UCF against pdcfr+ per game
    med = ucf.groupby("game").t_settle.median().clip(lower=1)
    allset = ucf.groupby("game").settled.all()
    j = pd.DataFrame({"ucf": med, "py": py.t_settle.clip(lower=1), "ucf_set": allset, "py_set": py.settled}).dropna()
    jj = j[j.ucf_set.astype(bool) & j.py_set.astype(bool)]
    ratio = np.log10(jj.py / jj.ucf)
    out += ["", f"Over the {len(jj)} games settled in every UCF copy and in the Python pdcfr+ run: pdcfr+ / UCF T_settle (UCF's median copy) has "
            f"geometric mean {10 ** ratio.mean():.2g}, median {10 ** ratio.median():.2g}; UCF shorter on {int((ratio > 0).sum())}, "
            f"3x shorter on {int((ratio >= np.log10(3)).sum())}, longer on {int((ratio < 0).sum())}. Spearman of the two rules' T_settle: "
            f"{fmt(rho(np.log10(jj.py), np.log10(jj.ucf)))}.", ""]
    late = ucf[~ucf.settled]
    if len(late):
        out += ["UCF runs that didn't settle: " + ", ".join(f"`{g}` {n}" for g, n in late.game.value_counts().items()) + "."]
    out += [""]
    return out


# ---------------------------------------------------------------- follow-up 5: a local fix at the cycling infoset


def band(a, b, picks=20000, seed=11):
    """ratio a / b over all pairs of copies (min, max), and the 5-95% band of the ratio of
    one random copy of each"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pairs = (a[:, None] / b[None, :]).ravel()
    rng = np.random.default_rng(seed)
    r = a[rng.integers(0, len(a), picks)] / b[rng.integers(0, len(b), picks)]
    return pairs.min(), pairs.max(), np.percentile(r, 5), np.percentile(r, 95), np.median(pairs)


def fu5():
    d = read("f03-local.csv")
    if d is None:
        return []
    out = ["## Follow-up 5: a local fix at the cycling infoset", "",
           "experiments/f03_local.py: topic 03's engine (`pdcfr+` as `lab run`), changed at one infoset from iteration 1,000 "
           "(P2's infoset 34 on leduc+skew:2:883+drop:0.25:838, P2's infoset 54 on leduc:cap=1): `mass:10` multiplies its regret "
           "sums by 10 once (g = k/S falls 10 times); `theta0` drops its prediction every iteration (the threshold moves from 2/3 "
           "to 2). Five rounding copies each (payoffs times K), the baseline on the same five. Runs go to 1.5 T_conv (at most "
           "1,000,000). T_settle as topic 03 defines it (results/f03-local.csv).", "",
           "| Game | Variant | T_settle per copy | T_conv per copy | baseline / variant T_settle: all copy pairs (median) | 5-95% band | "
           "last change at the treated infoset (copies) | T_settle elsewhere (median) | final NashConv, max over copies (floored 2e-15 / 1e-15) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for g in sorted(d.game.unique()):
        base = d[(d.game == g) & (d.variant == "none")].sort_values("copy")
        for v in ("none", "mass:10", "theta0"):
            x = d[(d.game == g) & (d.variant == v)].sort_values("copy")
            if not len(x):
                continue
            lo, hi, b5, b95, med = band(base.t_settle.clip(lower=1), x.t_settle.clip(lower=1))
            conv = ", ".join(f"{int(c):,}" if pd.notna(c) else ">1M" for c in x.converged)
            fnc = x.final_nc.max()
            out.append(f"| `{g}` | {v} | {', '.join(f'{int(t):,}' for t in x.t_settle)} | {conv} | {lo:.2f} to {hi:.2f} ({med:.2f}) | "
                       f"{b5:.2f} to {b95:.2f} | {int(x.last_in_target.sum())} of {len(x)} | {x.t_settle_elsewhere.median():,.0f} | "
                       f"{max(fnc, 2e-15):.1e} / {max(fnc, 1e-15):.1e} |")
    out += [""]
    for g in sorted(d.game.unique()):
        for v in ("mass:10", "theta0"):
            x = d[(d.game == g) & (d.variant == v)]
            if len(x):
                out.append(f"- `{g}` {v}: last changes at " + "; ".join(f"{r['copy']}: {r.last_infosets} at {int(r.t_settle):,}" for _, r in x.iterrows()) +
                           f". Treated infoset's last change, median {x.target_last_flip.median():,.0f}; its flips after iteration 1,000, median {x.target_flips_after_start.median():,.0f}.")
                # does the rest of the game settle as it did without the change?
                base = d[(d.game == g) & (d.variant == "none")].set_index("copy").t_settle_elsewhere
                y = x.set_index("copy").t_settle_elsewhere
                same = int((base.reindex(y.index) == y).sum())
                r = (base.reindex(y.index) / y)
                out.append(f"  - The rest of the game (T_settle outside the treated infoset): the same iteration as without the change in {same} of {len(y)} "
                           f"copies; without / with, {r.min():.2f} to {r.max():.2f}.")
    out += [""]
    return out


# ---------------------------------------------------------------- main


SECTIONS = {"fu1": fu1, "fu2": fu2, "fu6": fu6, "fu3": fu3, "fu4": fu4, "fu5": fu5}


def main():
    which = sys.argv[1:] or list(SECTIONS)
    out = ["# Topic 03's follow-ups", "", "Generated by `analysis/f03_followups.py`.", ""]
    for w in which:
        out += SECTIONS[w]()
    if sys.argv[1:]:
        print("\n".join(out))
    else:
        (RESULTS / "f03-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        for name in ("f03-deltab.csv", "f03-cycle-ends.csv"):
            gzip_csv(name)
        print("wrote results/f03-tables.md")


if __name__ == "__main__":
    main()
