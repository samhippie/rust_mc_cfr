"""Topic 15 follow-up 2: do UCF's parameters predict the outcome? (existing data, no runs)

    python analysis/f15_params.py        (writes results/f15-params.md)

Data: topic 15's ensemble, results/t15-ens.csv(.gz) (30 variants of UCF per game; variant 0 is UCF,
variants 1-29 draw C, LO and CAP within +-10% and take the extrapolation's spacing S from 9, 10, 11
in turn: experiments/t15_sensitive.py variants()). Outcome: the score at 50,000, log10 min(average,
last iterate) NashConv, floored at 2e-15 x range (rel2) and at 1e-15 (abs). Second outcome (extra,
not in the prediction): T, the first checkpoint below 1e-12 to 150,000 (results/t15-runs.csv), censored
runs ranked last.

Tests per game (the five games with a spread above 1 order): Spearman of the score with C, LO and CAP
over the 30 variants; Kruskal-Wallis of the score across the three spacings (S = 9: 10 runs, 10: 11,
11: 9). Prediction (follow-up 2): no parameter reaches |rho| >= 0.4 on any of the five and no spacing
group differs at p < 0.05. Against: |rho| >= 0.5 on at least 2 games.

Two leads from the existing data, checked on rounding copies (runs, experiments/f15_runs.py; the game
scaled by K = 1 + k 1e-10, 50,000 iterations, precise scoring, the pinned e680980 binary):
  fu2leduc  `leduc:bets=2-2`: variants 3, 9, 12, 14 (topic 15's plateau runs) and 6, 15, 1, 2 (floor runs;
            6 and 15 share the plateau runs' spacing 11), 5 copies each (k = 0, +-1, +-2)
  fu2lo27   `duel:seed=27`: UCF with LO = 0.09, 0.1, 0.11 (the variants' +-10%), 10 copies each (k = 0,
            +-1, ..., +-4, 5); LO = 0.1 on k = 0, +-1, +-2 repeats topic 09's UCF runs
"""

import importlib.util
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, kruskal, spearmanr

from f15_common import RESULTS, ROOT, SPREADING, ranges, read, score

_spec = importlib.util.spec_from_file_location("t15_driver", ROOT / "experiments" / "t15_sensitive.py")
t15 = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(ROOT / "experiments"))
_spec.loader.exec_module(t15)


def table():
    v = pd.DataFrame(t15.variants(), columns=["variant", "C", "LO", "CAP", "S", "rule"])
    d = read("t15-ens.csv")
    d = d[d.game.isin(SPREADING)]
    d = d[(d.steps - 50_000).abs() <= 5]
    d = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    rng = ranges(SPREADING)
    d = d.merge(v, on="rule")
    d["rel2"] = score(d.nash_conv, d.nash_conv_last, d.game.map(rng), "rel2")
    d["abs"] = score(d.nash_conv, d.nash_conv_last, 1.0, "abs")
    r = read("t15-runs.csv")[["game", "variant", "t_hit", "censored"]]
    d = d.merge(r, on=["game", "variant"])
    d["t_rank"] = d.t_hit.fillna(np.inf)
    return d


def main():
    d = table()
    assert d.groupby("game").size().eq(30).all(), d.groupby("game").size()
    out = ["# Topic 15 follow-up 2: do UCF's parameters predict the outcome?", "",
           "Written by `analysis/f15_params.py` from results/t15-ens.csv.gz and t15-runs.csv.gz (topic 15's 30 variants "
           "of UCF per game, old binary, plain scoring). " + " ".join(" ".join(__doc__.split("\n\n")[2:4]).split()), ""]
    rows = []
    for floor in ("rel2", "abs"):
        for g in SPREADING:
            x = d[d.game == g]
            row = {"game": g, "floor": floor, "spread": x[floor].max() - x[floor].min()}
            for p in ("C", "LO", "CAP"):
                rho, pv = spearmanr(x[p], x[floor])
                row[f"rho_{p}"], row[f"p_{p}"] = rho, pv
            groups = [x.loc[x.S == s, floor].to_numpy() for s in (9, 10, 11)]
            row["kw_p"] = kruskal(*groups).pvalue if x[floor].nunique() > 1 else np.nan
            for s, gr in zip((9, 10, 11), groups):
                row[f"median_S{s}"] = np.median(gr)
            if floor == "rel2":
                for p in ("C", "LO", "CAP"):
                    row[f"rhoT_{p}"] = spearmanr(x[p], x.t_rank)[0]
                tg = [x.loc[x.S == s, "t_rank"].to_numpy() for s in (9, 10, 11)]
                row["kwT_p"] = kruskal(*tg).pvalue
            rows.append(row)
    t = pd.DataFrame(rows)
    out += ["## Spearman of the score at 50,000 with each parameter, and Kruskal-Wallis across the spacings", "",
            "| Game | Floor | Spread (orders) | rho C (p) | rho LO (p) | rho CAP (p) | KW p (S) | median S=9 / 10 / 11 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| `{r.game}` | {r.floor} | {r.spread:.2f} | {r.rho_C:+.2f} ({r.p_C:.2f}) | {r.rho_LO:+.2f} ({r.p_LO:.2f}) | "
                   f"{r.rho_CAP:+.2f} ({r.p_CAP:.2f}) | {r.kw_p:.2f} | {r.median_S9:.2f} / {r.median_S10:.2f} / {r.median_S11:.2f} |")
    rel = t[t.floor == "rel2"]
    rhos = rel[["rho_C", "rho_LO", "rho_CAP"]].abs()
    n04, n05 = int((rhos >= 0.4).to_numpy().sum()), int((rhos >= 0.5).any(axis=1).sum())
    kw05 = int((rel.kw_p < 0.05).sum())
    # how often |rho| >= 0.4 arises by chance with 30 runs (permutation, 20,000 draws)
    rng = np.random.default_rng(2)
    null = np.array([abs(spearmanr(np.arange(30), rng.permutation(30))[0]) for _ in range(20_000)])
    out += ["", f"Floor rel2: {n04} of the 15 correlations reach |rho| >= 0.4 (by chance with 30 runs: {np.mean(null >= 0.4):.3f} each, "
            f"{15 * np.mean(null >= 0.4):.2f} expected of 15); games with some |rho| >= 0.5: {n05}; spacing groups differing at "
            f"p < 0.05: {kw05} of 5. Largest |rho|: {rhos.to_numpy().max():.2f}.", ""]
    out += ["## Extra: the same against T (first checkpoint below 1e-12 to 150,000, censored runs last)", "",
            "| Game | rho C | rho LO | rho CAP | KW p (S) |", "|---|---|---|---|---|"]
    for r in rel.itertuples():
        out.append(f"| `{r.game}` | {r.rhoT_C:+.2f} | {r.rhoT_LO:+.2f} | {r.rhoT_CAP:+.2f} | {r.kwT_p:.2f} |")
    # the four plateau runs on leduc:bets=2-2
    x = d[d.game == "leduc:bets=2-2"].sort_values("variant")
    hi = x["abs"].max()
    pl = x[x["abs"] >= hi - 1]
    counts = pl.S.value_counts()
    top = int(counts.max())
    size = {s: int((x.S == s).sum()) for s in (9, 10, 11)}
    n = len(pl)
    # chance that `top` or more of the n plateau runs share one spacing, under a random draw of n of the 30
    from itertools import combinations
    labels = x.S.to_numpy()
    hits = total = 0
    for comb in combinations(range(len(labels)), n):
        total += 1
        vals, cnt = np.unique(labels[list(comb)], return_counts=True)
        hits += cnt.max() >= top
    p_share = hits / total
    p11 = hypergeom(30, size[11], n).sf(top - 1)
    out += ["", "## The plateau runs on `leduc:bets=2-2`", "",
            f"Plateau (within 1 order of the highest score, abs floor): variants {', '.join(str(v) for v in pl.variant)} with spacings "
            f"{', '.join(str(s) for s in pl.S)} (S = 9, 10, 11 hold {size[9]}, {size[10]}, {size[11]} of the 30 runs). {top} of the {n} share "
            f"S = {int(counts.idxmax())}; the chance that {top} or more of {n} runs drawn at random share some spacing is {p_share:.2f} "
            f"(that they share S = 11 in particular: {p11:.3f}).", ""]
    out += leads(d)
    verdict = ("confirmed" if n04 == 0 and kw05 == 0 else "refuted" if n05 >= 2 else "mixed: neither the prediction nor its against holds")
    out += ["## Verdict", "", f"- Prediction (no |rho| >= 0.4, no spacing group at p < 0.05): {n04} correlations at |rho| >= 0.4, "
            f"{kw05} spacing tests at p < 0.05 -> {verdict}.", f"- Against (|rho| >= 0.5 on at least 2 games): {n05} games.", ""]
    (RESULTS / "f15-params.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def copies(name, rng):
    d = read(f"f15-{name}.csv")
    d = d[(d.steps - 50_000).abs() <= 5]
    d = d.loc[d.groupby(["game", "rule"]).steps.idxmax()].copy()
    d["K"] = d.game.str.partition("+scale:")[2].replace("", "1")
    d["rel2"] = score(d.nash_conv, d.nash_conv_last, rng, "rel2")
    return d


def leads(t):
    from scipy.stats import fisher_exact, mannwhitneyu
    out = ["## Two leads checked on rounding copies (runs)", ""]
    v = pd.DataFrame(t15.variants(), columns=["variant", "C", "LO", "CAP", "S", "rule"])
    rng = ranges(["leduc:bets=2-2"])["leduc:bets=2-2"]
    floor = np.log10(2e-15 * rng)
    c = copies("fu2leduc", rng).merge(v, on="rule")
    old = t[t.game == "leduc:bets=2-2"].set_index("variant").rel2
    ks = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
    out += ["### `leduc:bets=2-2`: do the plateau variants stay on the plateau?", "",
            f"Score at 50,000 (rel2; the floor is {floor:.2f}); 'old' is topic 15's run (old binary, plain scoring).", "",
            "| Variant | C, LO, CAP, S | Old | " + " | ".join(f"K = {k}" for k in ks) + " | Copies at the floor |", "|---" * (4 + len(ks)) + "|"]
    at = {}
    for var in (3, 9, 12, 14, 6, 15, 1, 2):
        x = c[c.variant == var].set_index("K").rel2
        r = v[v.variant == var].iloc[0]
        at[var] = x
        out.append(f"| {var} | {r.C:g}, {r.LO:g}, {r.CAP:g}, {r.S} | {old[var]:.2f} | " + " | ".join(f"{x[k]:.2f}" for k in ks) +
                   f" | {int((x <= floor + 1e-9).sum())} of 5 |")
    pla, flo = (3, 9, 12, 14), (6, 15, 1, 2)
    same_k1 = all((at[w]["1"] > floor + 1) == (old[w] > floor + 1) for w in pla + flo)
    pn = sum(int((at[w].drop("1") > floor + 1e-9).sum()) for w in pla)
    fn = sum(int((at[w].drop("1") > floor + 1e-9).sum()) for w in flo)
    p = fisher_exact([[pn, 16 - pn], [fn, 16 - fn]], alternative="greater").pvalue
    out += ["", f"- The K = 1 copy on this binary lands in the same class (floor or not) as topic 15's run for all 8 variants: {same_k1}.",
            f"- On the other four copies: the plateau variants miss the floor in {pn} of 16, the floor variants in {fn} of 16 "
            f"(Fisher one-sided p = {p:.3f}). UCF itself (variant 0) reaches the floor on all 5 of the same copies (topic 09's runs, "
            "results/f15-ladder.md step 7).", ""]
    # duel:seed=27, LO
    rng = ranges(["duel:seed=27"])["duel:seed=27"]
    c = copies("fu2lo27", rng)
    c["LO"] = c.rule.str.extract(r"pace:([0-9.]+):undo")[0].astype(float)
    rho, prho = spearmanr(c.LO, c.rel2)
    a, b = c[c.LO == 0.09].rel2, c[c.LO == 0.11].rel2
    mw = mannwhitneyu(a, b, alternative="two-sided").pvalue
    rep = []
    for k in ks:
        g = "duel:seed=27" + ("" if k == "1" else f"+scale:{k}")
        o = read(f"f09-sens-run-{k}.csv")
        o = o[(o.game == g) & (o.rule == "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse")]
        o = o[o.steps <= 50_005].sort_values("steps").iloc[-1]
        m = c[(c.game == g) & (c.LO == 0.1)].iloc[0]
        rep.append(o.nash_conv == m.nash_conv and o.nash_conv_last == m.nash_conv_last)
    out += ["### `duel:seed=27`: does LO move the outcome? (rho +0.45 over the variants)", "",
            "| LO | Copies | Median | Lowest / highest | Below -11 |", "|---|---|---|---|---|"]
    for lo, x in c.groupby("LO"):
        out.append(f"| {lo:g} | {len(x)} | {x.rel2.median():.2f} | {x.rel2.min():.2f} / {x.rel2.max():.2f} | {int((x.rel2 < -11).sum())} |")
    out += ["", f"- Spearman of the score with LO over the {len(c)} runs: {rho:+.2f} (p = {prho:.2f}); LO = 0.09 against 0.11 (Mann-Whitney, "
            f"10 and 10): p = {mw:.2f}; medians {a.median():.2f} and {b.median():.2f}.",
            f"- LO = 0.1 on the five copies k = 0, +-1, +-2 equals topic 09's UCF runs at 50,000 bit for bit: {all(rep)}.", ""]
    return out


if __name__ == "__main__":
    main()
