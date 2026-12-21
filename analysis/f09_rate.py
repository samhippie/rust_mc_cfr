"""Topic 09 follow-up 3: what sets the rate after settlement (restricted sharpness, sum size)

    python analysis/f09_rate.py           (results/f09-rate.md, results/f09-rate.csv)

Outcome (as t09's P2 table): per game, iterations per decade of NashConv fall inside its cascades
(t09's cascade definition: chains of 3+ restarts each within max(200, 0.1 t) of the last, falling
100x or more), the sum of the cascades' lengths over the sum of their falls in decades; R/sparse on
the stalled LP-solvable games at 50,000. The recorded run (results/t09-p1-events.csv) and the fixed
binary's two copies (results/f09-p1rerun-events-{1,1.0000000001}.csv).

Predictors:
- face: topic 02's face sharpness (the game cut to the interior equilibrium's support;
  results/t02-games.csv `face_sharpness`), the reference (+0.58 against 1/face on these games in t09).
- restricted: the same measurement on the game cut to R/sparse's settled support (realisation
  probability above 1e-6 in the last iterate at 50,000; experiments/f09_restricted.py,
  results/f09-restricted.csv `restricted_sharpness`).
- size: at each restart inside a cascade, the mean over infosets of the regret sum's mass (sum of
  positive regrets) over the payoff range (`lab run --sums`, results/f09-p1rerun-sums-K.csv
  `mass_mean`); per game, the geometric mean over its cascade restarts. Secondary versions: the
  median over infosets of mass / counterfactual reach / range (`mass_cf_median`), and the geometric
  mean over infosets of mass over what the last pass added (`held_gmean`, passes' worth held).
  Only the fixed copies have it.

Tests (prediction: restricted and size together reach R^2 >= 0.5, and Spearman of per-decade with
1/restricted >= 0.7; against: neither beats face's Spearman by more than 0.05):
- Spearman of per-decade with 1/face, 1/restricted, and size (all games, half A, half B).
- OLS of log10 per-decade on log10 restricted and log10 size: R^2 in sample, and fitted on one half,
  scored on the other (R^2 out of sample).
- Beyond sharpness and size (topic 03's question): the residual's Spearman with fully mixed (the
  settled support is every sequence) and with topic 03's delta_a (smallest strict gap of an unplayed
  action at the equilibrium, results/t03-runs.csv), and the duels: topic 03's 7 drift duels' linear
  rates under pdcfr+ (results/f03-tables.md, Follow-up 1) against their restricted sharpness.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("t09_analysis", HERE / "t09_cascades.py")
t09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t09)
sys.path.insert(0, str(HERE))
import e10  # noqa: E402

# topic 03 follow-up 1's linear rates (decades per 100,000 iterations over [1e5, 1e6]; f03-tables.md)
DUEL_RATES = {"duel:seed=9": 0.66, "duel:seed=68": 0.47, "duel:seed=10": 0.34, "duel:seed=64": 0.14,
              "duel:seed=932+reveal:0.7": 0.12, "duel:seed=55": 0.19, "duel:seed=56": 0.11}


def per_game(ev, sums=None, rng=None):
    rows = []
    for (run, game), x in ev.groupby(["run_id", "game"]):
        cs = t09.cascades(x)
        if not cs:
            continue
        length = sum(c["end"] - c["onset"] for c in cs)
        fall = sum(c["fall"] for c in cs)
        steps = np.concatenate([c["restart_steps"] for c in cs])
        row = dict(game=game, cascades=len(cs), restarts=len(steps), per_decade=length / fall,
                   settled_cascades=sum(1 for c in cs if c["onset"] >= 100))
        if sums is not None:
            s = sums[(sums.game == game) & sums.step.isin(steps)]
            r = rng.get(game, np.nan)
            row.update(size=float(np.exp(np.log(s.mass_mean / r).mean())) if len(s) else np.nan,
                       size_cf=float(np.exp(np.log(s.mass_cf_median / r).mean())) if len(s) else np.nan,
                       held=float(np.exp(np.log(s.held_gmean).mean())) if len(s) else np.nan, size_n=len(s))
        rows.append(row)
    return pd.DataFrame(rows)


def rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return spearmanr(x[ok], y[ok])[0] if ok.sum() > 4 else np.nan, int(ok.sum())


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def r2(beta, X, y):
    pred = np.column_stack([np.ones(len(y)), X]) @ beta
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    sh = pd.read_csv(RESULTS / "t02-games.csv").set_index("game")
    rest = pd.read_csv(RESULTS / "f09-restricted.csv")
    stalled = rest[rest.kind == "stalled"].set_index("game")
    duels = rest[rest.kind == "duel"].set_index("game")
    rng = sh["range"].to_dict()
    t3 = pd.read_csv(RESULTS / ("t03-runs.csv.gz" if (RESULTS / "t03-runs.csv.gz").exists() else "t03-runs.csv"))
    t3 = t3[t3.rule == "pdcfr+"].set_index("game")
    a_half, b_half = e10.halves(t09.mixed_games())
    out = ["# Topic 09 follow-up 3: what sets the rate after settlement", "", "Written by analysis/f09_rate.py (definitions in its docstring).", ""]
    # support check
    out += [f"Settled supports (results/f09-restricted.csv, {len(stalled)} stalled LP games): fully mixed {int(stalled.fully_mixed.sum())}; "
            f"restricted value gap to the game's value at most {np.nanmax(np.abs(stalled[['restricted_value_gap_p1', 'restricted_value_gap_p2']].values)):.1e} "
            f"of the range; equal to the interior equilibrium's support size on "
            f"{int(((stalled.support_p1 == sh.reindex(stalled.index).face_sequences_p1) & (stalled.support_p2 == sh.reindex(stalled.index).face_sequences_p2)).sum())} games, "
            f"smaller on {int(((stalled.support_p1 + stalled.support_p2) < (sh.reindex(stalled.index).face_sequences_p1 + sh.reindex(stalled.index).face_sequences_p2)).sum())}, "
            f"larger on {int(((stalled.support_p1 + stalled.support_p2) > (sh.reindex(stalled.index).face_sequences_p1 + sh.reindex(stalled.index).face_sequences_p2)).sum())}.",
            f"log10(restricted / face sharpness): median {np.log10(stalled.restricted_sharpness / sh.reindex(stalled.index).face_sharpness).median():+.2f}; "
            f"equal within 0.01 on {int((np.log10(stalled.restricted_sharpness / sh.reindex(stalled.index).face_sharpness).abs() <= 0.01).sum())}.", ""]
    sources = [("recorded (t09-p1)", t09.csv("t09-p1-events.csv"), None)]
    for k in ("1", "1.0000000001"):
        ev, su = t09.csv(f"f09-p1rerun-events-{k}.csv"), t09.csv(f"f09-p1rerun-sums-{k}.csv")
        if ev is not None:
            ev = ev.assign(game=ev.game.str.replace(f"+scale:{k}", "", regex=False))
            su = su.assign(game=su.game.str.replace(f"+scale:{k}", "", regex=False))
            # the scaled game's range is K times the game's
            rr = {g: v * float(k) for g, v in rng.items()}
            sources.append((f"fixed binary, {'unscaled' if k == '1' else 'scaled ' + k}", ev, (su, rr)))
    frames = []
    out += ["## Spearman with iterations per decade", "",
            "Positive = slower where sharpness is lower (1/sharpness) or the sums are larger (size).", "",
            "| Source | n | 1/face | 1/restricted | size (mean mass / range) | size_cf (median mass / cf reach / range) | held (passes' worth) | 1/restricted, half A | half B | 1/face, half A | half B |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, ev, extra in sources:
        p = per_game(ev, *(extra if extra else (None, None)))
        p = p[p.game.isin(stalled.index) & p.game.isin(sh.index)]
        p["face"] = p.game.map(sh.face_sharpness)
        p["restricted"] = p.game.map(stalled.restricted_sharpness)
        p["fully_mixed"] = p.game.map(stalled.fully_mixed)
        p["delta_a"] = p.game.map(t3.delta_a)
        p["source"] = label
        frames.append(p)
        y = p.per_decade.values
        cells = [rho(y, 1 / p.face.values), rho(y, 1 / p.restricted.values)]
        for col in ("size", "size_cf", "held"):
            cells.append(rho(y, p[col].values) if col in p else (np.nan, 0))
        ha, hb = p.game.isin(a_half).values, p.game.isin(b_half).values
        cells += [rho(y[ha], 1 / p.restricted.values[ha]), rho(y[hb], 1 / p.restricted.values[hb]),
                  rho(y[ha], 1 / p.face.values[ha]), rho(y[hb], 1 / p.face.values[hb])]
        out.append(f"| {label} | {len(p)} | " + " | ".join("" if np.isnan(r) else f"{r:+.2f}" + (f" (n {n})" if n != len(p) else "") for r, n in cells) + " |")
    out.append("")
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(RESULTS / "f09-rate.csv", index=False)
    # regressions on the fixed copies
    out += ["## OLS of log10 iterations per decade", "",
            "In sample over all games; out of sample: fitted on one half (A or B of the 192) and scored on the other.", "",
            "| Source | Predictors | n | R^2 in sample | R^2 on B (fit on A) | R^2 on A (fit on B) | Coefficients |", "|---|---|---|---|---|---|---|"]
    for label, g in d.groupby("source", sort=False):
        if g["size"].isna().all() if "size" in g else True:
            continue
        g = g.dropna(subset=["face", "restricted", "size"])
        y = np.log10(g.per_decade.values)
        specs = [("face", ["face"]), ("restricted", ["restricted"]), ("size", ["size"]), ("restricted + size", ["restricted", "size"]),
                 ("face + size", ["face", "size"]), ("restricted + size_cf", ["restricted", "size_cf"]), ("restricted + held", ["restricted", "held"]),
                 ("restricted + size + fully mixed", ["restricted", "size", "fully_mixed"])]
        ha, hb = g.game.isin(a_half).values, g.game.isin(b_half).values
        for name, cols in specs:
            X = np.column_stack([np.log10(g[c].astype(float).values) if c != "fully_mixed" else g[c].astype(float).values for c in cols])
            ok = np.all(np.isfinite(X), axis=1)
            Xo, yo, hao, hbo = X[ok], y[ok], ha[ok], hb[ok]
            beta = ols(Xo, yo)
            rin = r2(beta, Xo, yo)
            rb = r2(ols(Xo[hao], yo[hao]), Xo[hbo], yo[hbo]) if hao.sum() > len(cols) + 2 and hbo.sum() > 2 else np.nan
            ra = r2(ols(Xo[hbo], yo[hbo]), Xo[hao], yo[hao]) if hbo.sum() > len(cols) + 2 and hao.sum() > 2 else np.nan
            out.append(f"| {label} | {name} | {ok.sum()} | {rin:.2f} | {rb:.2f} | {ra:.2f} | " + ", ".join(f"{c} {b:+.2f}" for c, b in zip(["const"] + cols, beta)) + " |")
    out.append("")
    # beyond sharpness and size: residuals
    out += ["## Beyond sharpness and size", ""]
    for label, g in d.groupby("source", sort=False):
        if "size" not in g or g["size"].isna().all():
            continue
        g = g.dropna(subset=["restricted", "size"])
        y = np.log10(g.per_decade.values)
        X = np.column_stack([np.log10(g.restricted.values), np.log10(g["size"].values)])
        res = y - np.column_stack([np.ones(len(y)), X]) @ ols(X, y)
        fm = g.fully_mixed.astype(bool).values
        da = np.log10(g.delta_a.values.astype(float))
        r_da, n_da = rho(res, da)
        out.append(f"- {label}: residual of log per-decade (after restricted + size), fully mixed games (n {fm.sum()}) median "
                   f"{np.median(res[fm]) if fm.any() else np.nan:+.2f}, others (n {(~fm).sum()}) {np.median(res[~fm]):+.2f}; "
                   f"Spearman of the residual with log delta_a {r_da:+.2f} (n {n_da}); raw per-decade, fully mixed median "
                   f"{np.median(g.per_decade[fm]) if fm.any() else np.nan:.0f} against {np.median(g.per_decade[~fm]):.0f}.")
    out.append("")
    # the duels
    if len(duels):
        dd = duels.copy()
        dd["rate"] = dd.index.map(DUEL_RATES)
        dd["delta_a"] = dd.index.map(t3.delta_a)
        dd["face"] = dd.index.map(sh.face_sharpness)
        r_res, n_res = rho(dd.rate.values, dd.restricted_sharpness.values)
        out += ["## Topic 03's drift duels (pdcfr+ without restarts; linear rate after settlement)", "",
                f"Spearman of the rate (decades per 100,000 iterations) with restricted sharpness: {r_res:+.2f} (n {n_res}).", "",
                "| Duel | Rate | Support P1 / P2 of sequences | Fully mixed | Restricted sharpness | Face sharpness | delta_a | Restricted value gap |",
                "|---|---|---|---|---|---|---|---|"]
        for gname, r in dd.sort_values("rate", ascending=False).iterrows():
            out.append(f"| `{gname}` | {r.rate:.2f} | {r.support_p1} / {r.support_p2} of {r.sequences_p1} / {r.sequences_p2} | {r.fully_mixed} | "
                       f"{r.restricted_sharpness:.3g} | {r.face:.3g} | {r.delta_a:.2g} | {max(abs(r.restricted_value_gap_p1), abs(r.restricted_value_gap_p2)):.1e} |")
        out.append("")
    (RESULTS / "f09-rate.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
