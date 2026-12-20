"""Topic 11, P2: how many independent directions do the tier-2 (equilibrium) traits span?

    python analysis/t11_pca.py

Fixed before computing. One row per LP game (136), the traits at the LP's equilibrium:

  sharpness            log, results/sharpness.csv (E10)
  face_sharpness       log, results/t02-games.csv (topic 02)
  perturb              log of the geometric mean over S of the median over seeds of
                       max(dist_p1, dist_p2) / S (t02-perturb.csv: how far the equilibrium
                       moves per unit payoff perturbation)
  punish_min           log of the least exact punishability per unit move over reached
                       infosets (t02-infosets.csv, profile star_int)
  punish_dist_min      the same per unit distance
  margin               log of E12's smallest near-tie margin (t05-margins.csv, smallest)
  delta_b              log, t06-traits.csv star_int (best-response value gap of the pure
                       neighbours)
  mix_share, pure_w, entropy_w, support_w   t06-traits.csv star_int
  min_mixed            log, t06 star_int
  evpi, belief_Hn      t01-traits.csv star_int
  G_min, dv            root (when 0, what all) summed over players, t04-reveal.csv
  O, O_ratio           t07-coupling.csv star_O, star_ratio
  luck                 t08-games.csv profile star, luck_chance
  gap_median, gap_mean log, t01 star_int

Main analysis: PCA of the Spearman correlation matrix (ranks, standardised) on the complete
cases. Count the components for 80% of the variance. Varimax-rotate the retained ones and
assign each trait to the component of its largest |loading|. P2 holds if the count is at most
3 with sharpness and the margin on different components; fails if they share one or more
than 5 are needed. Robustness: the same on standardised values (logs as listed) and on
median-filled data (all 136).

Writes results/t11-pca.md and results/t11-pca-loadings.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import markdown  # noqa: E402

RESULTS = ROOT / "results"
LOGS = ["sharpness", "face_sharpness", "perturb", "punish_min", "punish_dist_min", "margin", "delta_b", "min_mixed",
        "gap_median", "gap_mean", "evpi", "G_min", "dv"]


def lg(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-15))


def table():
    sh = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    d = pd.DataFrame(index=sh.index)
    d["sharpness"] = sh["sharpness"]
    d["face_sharpness"] = pd.read_csv(RESULTS / "t02-games.csv.gz").set_index("game")["face_sharpness"]
    pt = pd.read_csv(RESULTS / "t02-perturb.csv.gz")
    pt["m"] = np.maximum(pt.dist_p1, pt.dist_p2) / pt.S
    med = pt.groupby(["game", "S"]).m.median().reset_index()
    d["perturb"] = 10 ** med.groupby("game").m.apply(lambda v: lg(v).mean())
    inf = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    inf = inf[inf.profile == "star_int"]
    d["punish_min"] = inf.groupby("game").punish.min()
    d["punish_dist_min"] = inf.groupby("game").punish_dist.min()
    d["margin"] = pd.read_csv(RESULTS / "t05-margins.csv.gz").set_index("game")["smallest"]
    t6 = pd.read_csv(RESULTS / "t06-traits.csv.gz")
    t6 = t6[t6.profile == "star_int"].set_index("game")
    for c in ["delta_b", "mix_share", "pure_w", "entropy_w", "support_w", "min_mixed"]:
        d[c] = t6[c]
    t1 = pd.read_csv(RESULTS / "t01-traits.csv.gz")
    t1 = t1[t1.profile == "star_int"].set_index("game")
    for c in ["evpi", "belief_Hn", "gap_median", "gap_mean"]:
        d[c] = t1[c]
    t4 = pd.read_csv(RESULTS / "t04-reveal.csv.gz")
    t4 = t4[(t4["when"].astype(str) == "0") & (t4["what"] == "all")].groupby("game")[["G_min", "dv"]].sum()
    d["G_min"], d["dv"] = t4["G_min"], t4["dv"]
    t7 = pd.read_csv(RESULTS / "t07-coupling.csv").set_index("game")
    d["O"], d["O_ratio"] = t7["star_O"], t7["star_ratio"]
    t8 = pd.read_csv(RESULTS / "t08-games.csv.gz")
    d["luck"] = t8[t8.profile == "star"].set_index("game")["luck_chance"]
    for c in LOGS:
        d[c] = lg(d[c])
    return d.replace([np.inf, -np.inf], np.nan)


def varimax(L, iters=500, tol=1e-10):
    p, k = L.shape
    R = np.eye(k)
    last = 0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(axis=0)) / p))
        R = u @ vt
        if s.sum() < last * (1 + tol):
            break
        last = s.sum()
    return L @ R


def pca(d, ranks):
    z = d.rank() if ranks else d
    z = (z - z.mean()) / z.std(ddof=0)
    keep = z.columns[z.std(ddof=0).fillna(0) > 0]
    z = z[keep].fillna(0)
    corr = np.corrcoef(z.values, rowvar=False)
    w, v = np.linalg.eigh(corr)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    share = w / w.sum()
    cum = np.cumsum(share)
    k80 = int(np.searchsorted(cum, 0.8) + 1)
    L = v[:, :k80] * np.sqrt(w[:k80])
    Lr = varimax(L) if k80 > 1 else L
    load = pd.DataFrame(Lr, index=keep, columns=[f"RC{i + 1}" for i in range(k80)])
    return share, cum, k80, load, w


def main():
    d = table()
    print("missing per trait:", d.isna().sum()[d.isna().sum() > 0].to_dict())
    complete = d.dropna()
    filled = d.fillna(d.median())
    out = ["# Topic 11, P2: PCA of the tier-2 traits on the LP games\n",
           f"Written by analysis/t11_pca.py. {len(d.columns)} traits on {len(d)} LP games; complete cases {len(complete)}. "
           "Main analysis: Spearman (ranks), complete cases. Components kept: the fewest reaching 80% of the variance, "
           "then varimax-rotated; each trait goes to the component of its largest |loading|.\n",
           f"Missing before dropping: {d.isna().sum()[d.isna().sum() > 0].to_dict()}\n"]
    summary = []
    main_load = None
    for label, data, ranks in [("Spearman, complete cases", complete, True), ("Pearson on logs, complete cases", complete, False),
                               ("Spearman, median-filled (136)", filled, True)]:
        share, cum, k80, load, w = pca(data, ranks)
        assign = load.abs().idxmax(axis=1)
        same = assign["sharpness"] == assign["margin"]
        summary.append({"analysis": label, "games": len(data), "PC1": f"{share[0]:.1%}", "PC1-3": f"{cum[2]:.1%}",
                        "PC1-5": f"{cum[4]:.1%}", "components for 80%": k80, "eigenvalues > 1": int((w > 1).sum()),
                        "sharpness on": assign["sharpness"], "margin on": assign["margin"], "same component": same})
        print(summary[-1])
        if main_load is None:
            main_load = load.assign(assigned=assign)
            cum_main = cum
    t = pd.DataFrame(summary)
    out.append("## Summary\n\n" + markdown(t, list(t.columns)) + "\n")
    show = main_load.copy()
    for c in show.columns[:-1]:
        show[c] = [f"{v:+.2f}" for v in show[c]]
    show = show.reset_index().rename(columns={"index": "trait"})
    out.append("## Varimax loadings, main analysis\n\n" + markdown(show, list(show.columns)) + "\n")
    out.append("Cumulative variance, main analysis: " + ", ".join(f"{i + 1}: {c:.1%}" for i, c in enumerate(cum_main[:8])) + "\n")
    corr = complete.rank().corr()
    out.append(f"Spearman between sharpness and margin on the complete cases: {corr.loc['sharpness', 'margin']:+.2f}.\n")
    main_load.to_csv(RESULTS / "t11-pca-loadings.csv")
    (RESULTS / "t11-pca.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote results/t11-pca.md")


if __name__ == "__main__":
    main()
