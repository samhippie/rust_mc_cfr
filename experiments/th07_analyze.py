"""Theory Batch 2 (T7): Export compact summary CSV/JSON to results/ and compute
family breakdowns, A1 x_end rotation diagnostics, B1 by-way breakdown, B2 equal-time
comparison, and C per-opponent / extra-arm breakdowns.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import th07_read as R7
import th_games as G

H = Path("F:/claude-hdd-scratch/theory/T07")
RES = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    summary = R7.read_all(H)
    (RES / "th07-summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else str(x))
    )

    for fname in ("part_a_small.csv", "part_a_large.csv", "part_a3_quiet.csv", "part_b1.csv", "part_b2.csv", "part_c.csv"):
        src = H / fname
        dst = RES / f"th07-{fname.replace('_', '-')}"
        shutil.copy2(src, dst)
        print(f"copied {dst.name}: {dst.stat().st_size} bytes")

    print("\n=== A1 BY FAMILY ===")
    a1 = pd.read_csv(H / "part_a_small.csv")
    for rule in ("CFR+", "DCFR"):
        sub = a1[a1.rule == rule].copy()
        sub["exact"] = sub.last_err_10k <= 1e-10
        print(f"[{rule}]")
        print(sub.groupby(["family", sub.rotations > 0])["exact"].agg(["sum", "count", "mean"]).to_string())

    print("\n=== A1 DIAGNOSTIC: 3 SOLVED ROTATING BATTLESHIP GAMES (rotations at x_end) ===")
    for nm in ("A_battleship_000", "A_battleship_002", "A_battleship_005"):
        g = G.Game.load(str(H / "trees" / f"{nm}.tree"), name=nm)
        s = G.solve(g, inner=True)
        r_cfr = G.run(g, G.RULES["plus"], 2000)
        x_end = g.plans(r_cfr.current())
        err_end = g.nash_conv(x_end) / g.range
        inner_rot = int(G._shares(g, s.used)[0] - s.free[0])
        for tol in (1e-6, 1e-9):
            u_end = [x > tol for x in x_end]
            fr_end = G.freedom(g, u_end)
            rot_end = int(G._shares(g, u_end)[0] - fr_end[0]) if fr_end is not None else None
            print(f"  {nm}: inner_rot={inner_rot}, inner_free={s.free}, CFR+@2k err/rng={err_end:.2e}, x_end(tol={tol:.0e}) rot={rot_end}, free={fr_end}")

    print("\n=== A2 PER-GAME TABLE ===")
    a2 = pd.read_csv(H / "part_a_large.csv")
    print(a2[["tree", "family", "nodes", "dcfr_100_err", "cfrp_100_err", "dcfr_5000_err", "uc_5000_err", "wall_dcfr5000", "wall_uc", "censored_5000"]].to_string(index=False))

    print("\n=== A3 PER-TREE TABLE ===")
    a3 = pd.read_csv(H / "part_a3_quiet.csv")
    print(a3[["tree", "family", "rotations", "quiet", "found_avg", "pred_law", "rel_miss_law", "rel_miss_rival", "censored", "note"]].to_string(index=False))

    print("\n=== B1 BY FAMILY & BY WAY ===")
    b1 = pd.read_csv(H / "part_b1.csv")
    base = b1[b1.way == "as it is"].set_index("tree")
    rows = []
    for _, r in b1[b1.way != "as it is"].iterrows():
        b = base.loc[r.tree]
        fl = np.log(r.found_err / b.found_err)
        item = dict(tree=r.tree, family=r.family, way=r.way)
        for c in ("pred_t2", "pred_wiki_exact", "pred_wiki_cfr100", "pred_price_alone", "pred_roots_mean"):
            item[c] = abs(fl - np.log(r[c] / b[c])) if (r[c] > 0 and b[c] > 0) else np.nan
        rows.append(item)
    md = pd.DataFrame(rows)
    print("By family (median miss across trees):")
    print(md.groupby(["family", "tree"])[["pred_t2", "pred_wiki_exact", "pred_wiki_cfr100", "pred_price_alone", "pred_roots_mean"]].mean().groupby("family").median().apply(np.exp).round(3).to_string())
    print("\nBy way (median miss):")
    print(md.groupby("way")[["pred_t2", "pred_wiki_exact", "pred_wiki_cfr100", "pred_price_alone", "pred_roots_mean"]].median().apply(np.exp).round(3).to_string())

    print("\n=== B2 STRATA COUNTS, FAMILY BREAKDOWN & EQUAL-TIME ===")
    b2 = pd.read_csv(H / "part_b2.csv")
    print("Strata counts (trees):", b2.drop_duplicates("tree").groupby(["family", "stratum"]).size().to_dict())
    for st in ("stayed_mixing", "settled_kappa_pos", "settled_kappa_zero"):
        sub = b2[b2.stratum == st]
        if sub.empty:
            continue
        for bud in (1_000_000, 10_000_000, 30_000_000):
            piv = sub[sub.nodes == bud].pivot_table(index=["tree", "seed"], columns="arm", values="error").dropna()
            lr = np.log(piv["floored"] / piv["fading"]).groupby(level="tree").mean()
            m, lo, hi = R7.t_ci(lr.to_numpy(), 0.95)
            print(f"  equal-nodes {st:18s} {bud // 1_000_000:2d}M: n={len(lr):2d}, ratio={np.exp(m):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}], worse={(lr > 0).sum()}/{len(lr)}")
        w = sub[sub.nodes == 30_000_000].groupby(["tree", "arm"]).wall_s.mean().unstack().dropna()
        sr = w["floored"] / w["fading"]
        print(f"  wall_s ratio (floored/fading at 30M) {st:18s}: median={sr.median():.3f} (range {sr.min():.3f}-{sr.max():.3f})")
    print("By family at 30M equal-nodes (stayed_mixing):")
    for fam, fg in b2[(b2.stratum == "stayed_mixing") & (b2.nodes == 30_000_000)].groupby("family"):
        piv = fg.pivot_table(index=["tree", "seed"], columns="arm", values="error").dropna()
        lr = np.log(piv["floored"] / piv["fading"]).groupby(level="tree").mean()
        m, lo, hi = R7.t_ci(lr.to_numpy(), 0.95)
        print(f"  {fam:12s}: n={len(lr):2d}, ratio={np.exp(m):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}], worse={(lr > 0).sum()}/{len(lr)}")

    eqt_rows = []
    for tree, g in b2.groupby("tree"):
        st = g.stratum.iloc[0]
        fade = g[g.arm == "fading"].groupby("nodes").agg(err=("error", lambda x: np.exp(np.log(x.clip(1e-30)).mean())), w=("wall_s", "mean"))
        flr = g[g.arm == "floored"].groupby("nodes").agg(err=("error", lambda x: np.exp(np.log(x.clip(1e-30)).mean())), w=("wall_s", "mean"))
        if 30_000_000 not in fade.index or 30_000_000 not in flr.index:
            continue
        t_fade_30, t_flr_30 = fade.loc[30_000_000, "w"], flr.loc[30_000_000, "w"]
        t_target = min(t_fade_30, t_flr_30)

        def interp_err(tab, t_tot, target):
            n_eff = np.clip(30_000_000.0 * target / max(t_tot, 1e-9), 1_000_000.0, 30_000_000.0)
            return float(np.exp(np.interp(np.log(n_eff), np.log(tab.index.to_numpy(float)), np.log(tab["err"].to_numpy(float).clip(1e-30)))))

        eqt_rows.append(dict(tree=tree, stratum=st, family=g.family.iloc[0],
                             ratio_eqt=interp_err(flr, t_flr_30, t_target) / interp_err(fade, t_fade_30, t_target),
                             t_ratio=t_flr_30 / t_fade_30))
    eqt = pd.DataFrame(eqt_rows)
    for st in ("stayed_mixing", "settled_kappa_pos", "settled_kappa_zero"):
        sub = eqt[eqt.stratum == st]
        if sub.empty:
            continue
        lr = np.log(sub["ratio_eqt"]).to_numpy()
        m, lo, hi = R7.t_ci(lr, 0.95)
        print(f"  EQUAL-TIME  {st:18s}: n={len(sub):2d}, ratio={np.exp(m):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}], worse={(lr > 0).sum()}/{len(sub)}")

    print("\n=== C BREAKDOWN BY OPPONENT & EXTRA ARMS ===")
    c = pd.read_csv(H / "part_c.csv")
    valid = c[c.can_be_won >= 0.01 * c["range"]]
    for opp in sorted(valid.opponent.unique()):
        sub = valid[valid.opponent == opp]
        sa = sub[sub.arm == "CFR+ 1000"].set_index("tree")
        sg = sub[sub.arm == "CFR+ 1000 again"].set_index("tree")
        sp = sub[sub.arm == "CFR+ 1000 partner"].set_index("tree")
        spa = sub[sub.arm == "CFR+ 1000 partner->again"].set_index("tree")
        idx = sa.index.intersection(sg.index).intersection(sp.index).intersection(spa.index)
        r_ag = float((sg.loc[idx, "won"] - sa.loc[idx, "won"]).sum() / sa.loc[idx, "can_be_won"].sum())
        r_p = float((sp.loc[idx, "won"] - sa.loc[idx, "won"]).sum() / sa.loc[idx, "can_be_won"].sum())
        r_pa = float((spa.loc[idx, "won"] - sa.loc[idx, "won"]).sum() / sa.loc[idx, "can_be_won"].sum())
        r_ap = float((sg.loc[idx, "won"] - sp.loc[idx, "won"]).sum() / sp.loc[idx, "can_be_won"].sum())
        r_pap = float((spa.loc[idx, "won"] - sp.loc[idx, "won"]).sum() / sp.loc[idx, "can_be_won"].sum())
        print(f"  opp={opp:14s} (n={len(idx):2d}): ag-base={r_ag:+.4f}, part-base={r_p:+.4f}, p->ag-base={r_pa:+.4f}, ag-part={r_ap:+.4f}, p->ag-part={r_pap:+.4f}")

    for a_new, a_ref in (("CFR+ 3000", "CFR+ 1000"), ("half 10000 again", "half 10000")):
        sn = valid[valid.arm == a_new].set_index(["tree", "opponent"])
        sr = valid[valid.arm == a_ref].set_index(["tree", "opponent"])
        idx = sn.index.intersection(sr.index)
        wm = (sn.loc[idx, "won"] - sr.loc[idx, "won"]).groupby(level="tree").sum()
        cw = sr.loc[idx, "can_be_won"].groupby(level="tree").sum()
        est, lo, hi = R7.jackknife_ratio_ci(wm.to_numpy(), cw.to_numpy(), 0.95)
        print(f"  arm {a_new:18s} vs {a_ref:10s}: ratio={est:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={len(wm)})")

    print("\n=== C1 & C2 BY FAMILY ===")
    for fam in sorted(valid.family.unique()):
        sf = valid[valid.family == fam]
        sn = sf[sf.arm == "CFR+ 1000 again"].set_index(["tree", "opponent"])
        sr = sf[sf.arm == "CFR+ 1000"].set_index(["tree", "opponent"])
        sp = sf[sf.arm == "CFR+ 1000 partner"].set_index(["tree", "opponent"])
        spa = sf[sf.arm == "CFR+ 1000 partner->again"].set_index(["tree", "opponent"])
        idx = sn.index.intersection(sr.index).intersection(sp.index).intersection(spa.index)
        wm1 = (sn.loc[idx, "won"] - sr.loc[idx, "won"]).groupby(level="tree").sum()
        wm2 = (spa.loc[idx, "won"] - sn.loc[idx, "won"]).groupby(level="tree").sum()
        cw = sr.loc[idx, "can_be_won"].groupby(level="tree").sum()
        e1, l1, h1 = R7.jackknife_ratio_ci(wm1.to_numpy(), cw.to_numpy(), 0.95)
        e2, l2, h2 = R7.jackknife_ratio_ci(wm2.to_numpy(), cw.to_numpy(), 0.95)
        print(f"  {fam:12s} (n={len(wm1):2d}): C1 ag-base={e1:+.4f} [{l1:+.4f}, {h1:+.4f}] | C2 p->ag-ag={e2:+.4f} [{l2:+.4f}, {h2:+.4f}]")


if __name__ == "__main__":
    main()
