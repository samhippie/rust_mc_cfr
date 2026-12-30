"""Theory Batch 2 (T7): Complete pre-registered reader and statistical helpers.

Implements every pre-registered line from topics/theory/batch-02/T7.md:
  - A1 (T6 border: 0-rot vs >=1-rot exactness at pass 10,000, 95% exact Clopper-Pearson CI)
  - A2 (T6 look: DCFR-100 vs DCFR-5000 agreement on 10 large games, CFR+-100 & UC secondary)
  - A3 (T3 quiet runs: share within 10% of th03_law.foretell at 75k-100k, vs last/T rival)
  - B1 (T2 formula: true variance-averaged wiki noise sum from T2-recount, NOT th02_games.rivals()[0];
        3-clause T2 formula with largest-support solution, 1 - exp(-0.64 tau^0.95), most-played move lead;
        98% t-CI over trees; price_alone secondary)
  - B2 (T2 isolated floor: dcfr:2:0.5:1+ vs dcfr:2:0.5:1, equal-nodes, paired seeds,
        stratified into stayed-mixing vs settled-with-kappa>0 at 10M and 30M nodes)
  - C1 (T5 second solve vs non-synthetic opponents: ratio-of-sums with game-level jackknife 95% CI,
        worst loss beyond run error 2*max(e_avg_run1, e_avg_run2), plus again vs partner and
        partner->again vs partner)
  - C2 (T5 partner-anchored: paired (partner->again) - (plain again), jackknife & t 95% CI)

Censoring rule: crashed/timed-out runs count as MISS in share lines; conservative [low, high]
bounds are reported; >20% censored -> Undecided. Never plug cap values silently into ratios.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import th02_games as W
import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T07")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SOLVED_TOL = 1e-10
CENSOR_LIMIT = 0.20


# ---------------------------------------------------------------------------- true wiki noise sum & T2 3-clause formula


def wiki_noise_sum(game: G.Game, sigma: list[np.ndarray]) -> tuple[float, float]:
    """True variance-averaged wiki noise sum (exact match to T2-recount/rivals.py:wiki).

    Returns (var_avg_sum, roots_avg_sum):
      - var_avg_sum:  sum_I sqrt(reach_I) * sqrt(mean_{a in I} Var(payoff | I, a))   [TRUE WIKI]
      - roots_avg_sum: sum_I sqrt(reach_I) * mean_{a in I} sqrt(Var(payoff | I, a))  [old th02_games.rivals()[0]]
    """
    kind, value = game.nodes["kind"], game.nodes["value"]
    chance = game.prob.copy()
    for q in (0, 1):
        chance[game.back[q]] = sigma[q][game.step[game.back[q]]]
    one = np.where(kind == 0, value, 0.0)
    two = np.where(kind == 0, value ** 2, 0.0)
    for nodes, row, e in reversed(game.floors):
        one[nodes] = np.bincount(row, chance[e] * one[game.child[e]], len(nodes))
        two[nodes] = np.bincount(row, chance[e] * two[game.child[e]], len(nodes))
    var_avg_sum = 0.0
    roots_avg_sum = 0.0
    for p in (0, 1):
        side = game.side[p]
        others = np.ones(len(kind))
        for _, _, e in game.floors:
            others[game.child[e]] = others[game.source[e]] * np.where(game.mover[e] == 2 + p, 1.0, chance[e])
        e = game.back[p]
        w, seq, c = others[game.source[e]], game.step[e], game.child[e]
        r, a, b = (np.bincount(seq, x, side.n)[1:] for x in (w, w * one[c], w * two[c]))
        var = np.maximum(b / np.maximum(r, 1e-300) - (a / np.maximum(r, 1e-300)) ** 2, 0.0) * (r > 1e-15)
        set_ = side.info[1:]
        reach = np.bincount(set_, r, side.m) / side.count
        use = (side.count > 1) & (reach > 1e-15)
        var_avg_sum += float((np.sqrt(reach) * np.sqrt(np.bincount(set_, var, side.m) / side.count))[use].sum())
        roots_avg_sum += float((np.sqrt(reach) * np.bincount(set_, np.sqrt(var), side.m) / side.count)[use].sum())
    return var_avg_sum, roots_avg_sum


def t2_three_clause(game: G.Game, sigma: list[np.ndarray], T: float, draws: int = 32,
                    rng: np.random.Generator | None = None,
                    fixed: tuple[bool, bool] = (False, False)) -> dict[str, float]:
    """T2's 3-clause formula on exact largest-support solution:
      pull - free + price
    using most-played move's lead (W.moves_part) and paid-share factor 1 - exp(-0.64 * tau^0.95).
    """
    sig_full = W.beyond(game, sigma)
    reach, square, gap = W.moves_part(game, sig_full, "es")
    if len(reach):
        tau = T * gap ** 2 / square
        paid = 1.0 - np.exp(-0.64 * (tau ** 0.95))
        price = float(reach @ (W.PRICE / T * square / gap * paid))
    else:
        price = 0.0
    pull, free = W.pulls(game, sig_full, "es", max(1, int(round(T))), draws, rng or np.random.default_rng(0), fixed)
    return {
        "pull": float(pull),
        "free": float(free),
        "price": float(price),
        "told": float(max(pull - free + price, 0.0)),
    }


# ---------------------------------------------------------------------------- statistical primitives


def cp_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided exact Clopper-Pearson confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    a = (1.0 - level) / 2.0
    lo = float(stats.beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0
    hi = float(stats.beta.ppf(1.0 - a, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def t_ci(vals: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi) two-sided t-CI."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    m = float(v.mean())
    if n == 1:
        return (m, np.nan, np.nan)
    se = float(v.std(ddof=1) / np.sqrt(n))
    hw = float(stats.t.ppf(0.5 + level / 2.0, n - 1) * se)
    return (m, m - hw, m + hw)


def jackknife_ratio_ci(num_by_game: np.ndarray, den_by_game: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Game-level delete-1 jackknife CI for ratio-of-sums sum(num) / sum(den)."""
    num = np.asarray(num_by_game, dtype=float)
    den = np.asarray(den_by_game, dtype=float)
    n = len(num)
    tot_n, tot_d = float(num.sum()), float(den.sum())
    if n == 0 or abs(tot_d) <= 1e-30:
        return (np.nan, np.nan, np.nan)
    est = tot_n / tot_d
    if n == 1:
        return (est, np.nan, np.nan)
    jk = (tot_n - num) / np.maximum(tot_d - den, 1e-300)
    jk_mean = float(jk.mean())
    se = float(np.sqrt((n - 1) / n * np.sum((jk - jk_mean) ** 2)))
    z = float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    return (est, est - z * se, est + z * se)


def jackknife_mean_ci(vals: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Game-level delete-1 jackknife CI for a mean."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    est = float(v.mean())
    if n == 1:
        return (est, np.nan, np.nan)
    jk = (v.sum() - v) / (n - 1)
    se = float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2)))
    z = float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    return (est, est - z * se, est + z * se)


def check_censor(n_censored: int, n_total: int) -> bool:
    return n_total == 0 or (n_censored / n_total) > CENSOR_LIMIT


# ---------------------------------------------------------------------------- line readers


def read_a1(df: pd.DataFrame) -> dict[str, Any]:
    """A1: T6 border (0-rot vs >=1-rot exact <=1e-10*range by pass 10,000)."""
    out: dict[str, Any] = {}
    for rule in ("CFR+", "DCFR"):
        sub = df[df["rule"] == rule].copy()
        n_tot = len(sub)
        n_cens = int(sub["censored"].sum()) if "censored" in sub else 0
        # Censored counts as MISS
        sub["exact"] = (~sub.get("censored", False)) & (sub["last_err_10k"] <= SOLVED_TOL)
        z = sub[sub["rotations"] == 0]
        p = sub[sub["rotations"] >= 1]
        k0, n0 = int(z["exact"].sum()), len(z)
        k1, n1 = int(p["exact"].sum()), len(p)
        lo0, hi0 = cp_ci(k0, n0, 0.95)
        lo1, hi1 = cp_ci(k1, n1, 0.95)
        # Conservative bounds if censored flipped to best-case
        c0 = int(z["censored"].sum()) if "censored" in z else 0
        c1 = int(p["censored"].sum()) if "censored" in p else 0
        pt0 = k0 / n0 if n0 else np.nan
        pt1 = k1 / n1 if n1 else np.nan
        if check_censor(n_cens, n_tot):
            verdict, v0, v1 = "Undecided", "Undecided", "Undecided"
        else:
            v0 = "YES" if (lo0 > 0.75 and pt0 >= 0.90) else ("NO" if hi0 < 0.80 else "Undecided")
            v1 = "YES" if (hi1 < 0.15 and pt1 <= 0.05) else ("NO" if lo1 > 0.05 else "Undecided")
            if lo0 > 0.75 and pt0 >= 0.90 and hi1 < 0.15 and pt1 <= 0.05:
                verdict = "YES"
            elif hi0 < 0.80 or lo1 > 0.05:
                verdict = "NO"
            else:
                verdict = "Undecided"
        out[rule] = {
            "verdict": verdict,
            "zero_rot": {"k": k0, "n": n0, "pt": pt0, "ci95": [lo0, hi0], "censored": c0, "verdict": v0,
                         "bounds": [k0 / max(n0, 1), (k0 + c0) / max(n0, 1)]},
            "pos_rot": {"k": k1, "n": n1, "pt": pt1, "ci95": [lo1, hi1], "censored": c1, "verdict": v1,
                        "bounds": [k1 / max(n1, 1), (k1 + c1) / max(n1, 1)]},
            "censored": n_cens, "total": n_tot,
        }
    return out


def read_a2(df: pd.DataFrame) -> dict[str, Any]:
    """A2: T6 look on 10 large games (DCFR-100 vs DCFR-5000 primary; CFR+-100 & UC secondary)."""
    n_tot = len(df)
    n_cens = int(df["censored_5000"].sum()) if "censored_5000" in df else 0
    agree = 0
    false_exact = 0
    false_nonexact = 0
    cfr_agree = 0
    ambig = 0
    for _, r in df.iterrows():
        if r.get("censored_5000", False) or r.get("censored_100", False):
            ambig += 1
            continue
        d100 = r["dcfr_100_err"] <= SOLVED_TOL
        d5000 = r["dcfr_5000_err"] <= SOLVED_TOL
        if d100 == d5000:
            agree += 1
        elif d100 and not d5000:
            false_exact += 1
        else:
            false_nonexact += 1
        if pd.notna(r.get("cfrp_100_err")):
            c100 = r["cfrp_100_err"] <= SOLVED_TOL
            if c100 == d5000:
                cfr_agree += 1
    if check_censor(n_cens, n_tot) or ambig > 3:
        verdict = "Undecided"
    elif false_exact >= 2 or agree <= 5:
        verdict = "NO"
    elif agree >= 8 and false_exact == 0:
        verdict = "YES"
    else:
        verdict = "Undecided"
    return {
        "verdict": verdict,
        "agree": agree,
        "total": n_tot,
        "false_exact": false_exact,
        "false_nonexact": false_nonexact,
        "ambiguous_or_censored": ambig,
        "cfrp_100_agree_vs_dcfr5000": cfr_agree,
    }


def read_a3(df: pd.DataFrame) -> dict[str, Any]:
    """A3: T3 quiet-run forecast at passes 75k-100k (also report <=15 rotations subset)."""
    def _eval(sub: pd.DataFrame) -> dict[str, Any]:
        n_tot = len(sub)
        n_cens = int(sub["censored"].sum()) if "censored" in sub else 0
        quiet = sub[sub["quiet"] & (~sub.get("censored", False))].copy()
        n_q = len(quiet)
        if n_q == 0:
            return {"verdict": "Undecided", "n_quiet": 0, "n_total": n_tot, "censored": n_cens}
        k_in10 = int((quiet["rel_miss_law"] <= 0.10).sum())
        k_beat = int((quiet["rel_miss_law"] < quiet["rel_miss_rival"]).sum())
        lo, hi = cp_ci(k_in10, n_q, 0.95)
        beat_rate = k_beat / n_q
        if check_censor(n_cens, n_tot) or n_q < 10:
            verdict = "Undecided"
        elif lo > 0.50 and beat_rate >= 0.70:
            verdict = "YES"
        elif hi < 0.50 or beat_rate < 0.50:
            verdict = "NO"
        else:
            verdict = "Undecided"
        return {
            "verdict": verdict,
            "n_quiet": n_q,
            "n_total": n_tot,
            "censored": n_cens,
            "within_10pct": k_in10,
            "ci95": [lo, hi],
            "beats_last_over_T": k_beat,
            "beat_rate": beat_rate,
        }

    return {
        "all_pos_rot": _eval(df),
        "le_15_rot": _eval(df[df["rotations"] <= 15]),
    }


def read_b1(df: pd.DataFrame) -> dict[str, Any]:
    """B1: T2 3-clause formula vs true variance-averaged wiki noise sum (98% t-CI over trees).
    Secondary comparison vs price_alone; also reports wiki_cfr100 and buggy roots_mean.
    """
    n_tot = int(df["tree"].nunique())
    n_cens = int(df.groupby("tree")["censored"].any().sum()) if "censored" in df else 0
    ok = df[~df.get("censored", False)].copy()
    # Geo-mean error over seeds per (tree, way)
    base = ok[ok["way"] == "as it is"].set_index("tree")
    rows = []
    for (tree, way), r in ok[ok["way"] != "as it is"].set_index(["tree", "way"]).iterrows():
        if tree not in base.index:
            continue
        b = base.loc[tree]
        if r["found_err"] <= 0 or b["found_err"] <= 0:
            continue
        f_log = np.log(r["found_err"] / b["found_err"])
        item: dict[str, Any] = {"tree": tree, "way": way, "found_log": f_log}
        for col in ("pred_t2", "pred_wiki_exact", "pred_wiki_cfr100", "pred_price_alone", "pred_roots_mean"):
            if col in r and r[col] > 0 and b[col] > 0:
                item[f"miss_{col}"] = abs(f_log - np.log(r[col] / b[col]))
            else:
                item[f"miss_{col}"] = np.nan
        rows.append(item)
    if not rows:
        return {"verdict": "Undecided", "n_trees": 0, "censored_trees": n_cens}
    md = pd.DataFrame(rows)
    by_tree = md.groupby("tree")[[c for c in md.columns if c.startswith("miss_")]].mean()
    m_wiki, lo_wiki, hi_wiki = t_ci((by_tree["miss_pred_wiki_exact"] - by_tree["miss_pred_t2"]).to_numpy(), 0.98)
    med_t2 = float(np.exp(by_tree["miss_pred_t2"].median()))
    m_price, lo_price, hi_price = t_ci((by_tree["miss_pred_price_alone"] - by_tree["miss_pred_t2"]).to_numpy(), 0.98)
    if check_censor(n_cens, n_tot):
        verdict = "Undecided"
    elif np.exp(lo_wiki) > 1.0 and med_t2 <= 1.50:
        verdict = "YES"
    elif np.exp(hi_wiki) <= 1.0 or med_t2 > 1.75:
        verdict = "NO"
    else:
        verdict = "Undecided"
    summary = {
        "verdict": verdict,
        "n_trees": int(len(by_tree)),
        "censored_trees": n_cens,
        "t2_typical_miss": med_t2,
        "wiki_exact_over_t2_98ci": [float(np.exp(m_wiki)), float(np.exp(lo_wiki)), float(np.exp(hi_wiki))],
        "price_alone_over_t2_98ci_secondary": [float(np.exp(m_price)), float(np.exp(lo_price)), float(np.exp(hi_price))],
    }
    for col in ("miss_pred_wiki_exact", "miss_pred_wiki_cfr100", "miss_pred_price_alone", "miss_pred_roots_mean"):
        if col in by_tree:
            summary[f"median_{col}"] = float(np.exp(by_tree[col].median()))
    return summary


def read_b2(df: pd.DataFrame) -> dict[str, Any]:
    """B2: T2 isolated floor (floored / fading) at equal-nodes, paired seeds,
    stratified into (i) stayed_mixing and (ii) settled_kappa_pos at 10M and 30M nodes.
    """
    out: dict[str, Any] = {}
    for stratum in ("stayed_mixing", "settled_kappa_pos"):
        sub = df[df["stratum"] == stratum].copy()
        n_trees_tot = int(sub["tree"].nunique())
        n_cens_trees = int(sub.groupby("tree")["censored"].any().sum()) if "censored" in sub else 0
        ok = sub[~sub.get("censored", False)].copy()
        res_by_budget = {}
        for budget in (1_000_000, 10_000_000, 30_000_000):
            b = ok[ok["nodes"] == budget]
            # Pair identical seeds within each tree
            piv = b.pivot_table(index=["tree", "seed"], columns="arm", values="error")
            if "fading" not in piv or "floored" not in piv:
                res_by_budget[str(budget)] = {"n_trees": 0, "geo_mean_ratio": np.nan, "ci95": [np.nan, np.nan]}
                continue
            piv = piv.dropna(subset=["fading", "floored"])
            piv = piv[(piv["fading"] > 0) & (piv["floored"] > 0)]
            if piv.empty:
                res_by_budget[str(budget)] = {"n_trees": 0, "geo_mean_ratio": np.nan, "ci95": [np.nan, np.nan]}
                continue
            log_ratio = np.log(piv["floored"] / piv["fading"]).groupby(level="tree").mean()
            m, lo, hi = t_ci(log_ratio.to_numpy(), 0.95)
            res_by_budget[str(budget)] = {
                "n_trees": int(len(log_ratio)),
                "geo_mean_ratio": float(np.exp(m)),
                "ci95": [float(np.exp(lo)), float(np.exp(hi))],
                "floored_worse_trees": int((log_ratio > 0).sum()),
            }
        b10, b30 = res_by_budget["10000000"], res_by_budget["30000000"]
        if check_censor(n_cens_trees, n_trees_tot) or b10["n_trees"] < 6 or b30["n_trees"] < 6:
            verdict = "Undecided"
        elif b10["ci95"][0] > 1.0 and b30["ci95"][0] > 1.0:
            verdict = "YES"
        elif b10["ci95"][1] <= 1.0 or b30["ci95"][1] <= 1.0:
            verdict = "NO"
        else:
            verdict = "Undecided"
        out[stratum] = {"verdict": verdict, "n_trees_total": n_trees_tot, "censored_trees": n_cens_trees, "budgets": res_by_budget}
    return out


def read_c(df: pd.DataFrame) -> dict[str, Any]:
    """C1 & C2: T5 second solve vs non-synthetic opponents.
    Required columns:
      tree, opponent, arm, won, can_be_won, range, err_avg (error of that arm as payoff units)
    """
    arms_needed = {"CFR+ 1000", "CFR+ 1000 again", "CFR+ 1000 partner", "CFR+ 1000 partner->again"}
    present = set(df["arm"].unique())
    if not arms_needed.issubset(present):
        return {"C1": {"verdict": "Undecided", "error": f"missing arms {arms_needed - present}"}, "C2": {"verdict": "Undecided"}}

    # Filter to valid opponents with can_be_won >= 0.01 * range
    valid = df[(df["can_be_won"] >= 0.01 * df["range"])].copy()
    if valid.empty:
        return {"C1": {"verdict": "Undecided", "n_trees": 0}, "C2": {"verdict": "Undecided", "n_trees": 0}}

    n_trees_tot = int(valid["tree"].nunique())
    n_cens_trees = int(valid.groupby("tree")["censored"].any().sum()) if "censored" in valid else 0
    ok = valid[~valid.get("censored", False)].copy()

    def _pair_stats(arm_new: str, arm_ref: str) -> dict[str, Any]:
        sub_n = ok[ok["arm"] == arm_new].set_index(["tree", "opponent"])
        sub_r = ok[ok["arm"] == arm_ref].set_index(["tree", "opponent"])
        idx = sub_n.index.intersection(sub_r.index)
        if len(idx) == 0:
            return {"n_trees": 0, "ratio": np.nan, "ci95": [np.nan, np.nan]}
        sn, sr = sub_n.loc[idx], sub_r.loc[idx]
        won_more = (sn["won"] - sr["won"]).to_numpy()
        cbw = sr["can_be_won"].to_numpy()
        rng = sr["range"].to_numpy()
        # Run error: 2 * max(e_avg_run1, e_avg_run2) in payoff units
        run_err = 2.0 * np.maximum(sr["err_avg"].to_numpy(), sn["err_avg"].to_numpy())
        loss_pts = won_more / cbw                              # share of can_be_won (1 pt = 0.01)
        loss_rng = won_more / rng                              # share of range
        excess_loss_pts = np.minimum(0.0, (won_more + run_err) / cbw)
        pair_df = pd.DataFrame({
            "tree": idx.get_level_values("tree"),
            "opponent": idx.get_level_values("opponent"),
            "won_more": won_more,
            "cbw": cbw,
            "loss_pts": loss_pts,
            "loss_rng": loss_rng,
            "excess_loss_pts": excess_loss_pts,
        })
        by_tree = pair_df.groupby("tree")[["won_more", "cbw"]].sum()
        est, lo, hi = jackknife_ratio_ci(by_tree["won_more"].to_numpy(), by_tree["cbw"].to_numpy(), 0.95)
        tree_worst_excess = pair_df.groupby("tree")["excess_loss_pts"].min()
        n_bad_trees = int((tree_worst_excess < -0.01).sum())
        return {
            "n_trees": int(len(by_tree)),
            "n_pairs": int(len(pair_df)),
            "ratio_of_sums": est,
            "jk_ci95": [lo, hi],
            "worst_loss_pts": float(pair_df["loss_pts"].min()),
            "worst_loss_pct_range": float(100.0 * pair_df["loss_rng"].min()),
            "worst_excess_loss_pts": float(tree_worst_excess.min()),
            "trees_losing_gt_1pt_beyond_err": n_bad_trees,
            "frac_bad_trees": float(n_bad_trees / max(len(by_tree), 1)),
        }

    c1_s = _pair_stats("CFR+ 1000 again", "CFR+ 1000")
    if check_censor(n_cens_trees, n_trees_tot) or c1_s["n_trees"] == 0:
        c1_v = "Undecided"
    elif c1_s["jk_ci95"][0] > 0.01 and c1_s["worst_excess_loss_pts"] >= -0.01:
        c1_v = "YES"
    elif c1_s["jk_ci95"][1] < 0.01 or c1_s["frac_bad_trees"] > 0.02:
        c1_v = "NO"
    else:
        c1_v = "Undecided"
    c1_s["verdict"] = c1_v
    c1_s["censored_trees"] = n_cens_trees
    c1_s["n_trees_total"] = n_trees_tot

    # Also report again vs partner, partner->again vs partner
    again_vs_partner = _pair_stats("CFR+ 1000 again", "CFR+ 1000 partner")
    pagain_vs_partner = _pair_stats("CFR+ 1000 partner->again", "CFR+ 1000 partner")

    # C2: paired (partner->again) - (plain again)
    sa = ok[ok["arm"] == "CFR+ 1000 again"].set_index(["tree", "opponent"])
    sp = ok[ok["arm"] == "CFR+ 1000 partner->again"].set_index(["tree", "opponent"])
    idx2 = sa.index.intersection(sp.index)
    if len(idx2) == 0:
        c2_s = {"verdict": "Undecided", "n_trees": 0}
    else:
        diff_share = ((sp.loc[idx2, "won"] - sa.loc[idx2, "won"]) / sa.loc[idx2, "can_be_won"]).groupby(level="tree").mean().to_numpy()
        jm, jlo, jhi = jackknife_mean_ci(diff_share, 0.95)
        tm, tlo, thi = t_ci(diff_share, 0.95)
        if check_censor(n_cens_trees, n_trees_tot):
            c2_v = "Undecided"
        elif jlo > 0.0:
            c2_v = "YES"
        elif jhi < 0.0:
            c2_v = "NO"
        else:
            c2_v = "Undecided"
        c2_s = {
            "verdict": c2_v,
            "n_trees": int(len(diff_share)),
            "mean_diff_share": jm,
            "jk_ci95": [jlo, jhi],
            "t_ci95": [tlo, thi],
        }

    return {
        "C1": c1_s,
        "C2": c2_s,
        "again_vs_partner": again_vs_partner,
        "partner_again_vs_partner": pagain_vs_partner,
    }


def read_all(data_dir: Path = HOME) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, fname, fn in (
        ("A1", "part_a_small.csv", read_a1),
        ("A2", "part_a_large.csv", read_a2),
        ("A3", "part_a3_quiet.csv", read_a3),
        ("B1", "part_b1.csv", read_b1),
        ("B2", "part_b2.csv", read_b2),
        ("C", "part_c.csv", read_c),
    ):
        p = data_dir / fname
        if p.exists():
            out[key] = fn(pd.read_csv(p))
        else:
            out[key] = {"status": "missing", "file": str(p)}
    return out


if __name__ == "__main__":
    res = read_all(Path(sys.argv[1]) if len(sys.argv) > 1 else HOME)
    print(json.dumps(res, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)))
