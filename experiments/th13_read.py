"""Topic T13 pre-registered reader: computes verdicts, exact 95% t-CIs,
equal-nodes & equal-time ratios, censoring/skip counts, and exports compact CSVs/JSON.

Pre-registered lines (topics/theory/batch-04/T13.md):
  - T13-A (settled_kappa_pos floor harm, Oshi-Zumo part_b, n=16, 10M nodes, 3 seeds):
      Deciding clock: equal-nodes (10M), geometric mean ratio floored/fading, 95% t-CI on log-ratios:
        * YES:       95% CI wholly > 1.25  (and >=10 valid games, <=20% censored)
        * NO:        95% CI wholly < 1.15  (and >=10 valid games, <=20% censored)
        * Undecided: else
      Also reports 1M equal-nodes, equal-time (T7 wall_s scaling AND per-seed seconds interpolation),
      and empirical fading 1M->10M slope per game.
  - T13-B (non-degenerate D_neither_two_stage, fresh n=12, PDCFR+, eps in {1e-1, 1e-1.5, 1e-2},
           5M cap, --stop-below 1e-7, wait_last(0.01)):
        * CONFIRMED O(1/eps^2): <=20% censored, mean log-log slope 95% t-CI wholly in [1.75, 2.25],
                                AND >=10/12 individual draws have slope >= 1.60
        * REFUTED (~1/eps):     <=20% censored AND 95% t-CI wholly in [0.75, 1.25]
        * Undecided:            else or >20% censored
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

HOME = Path("F:/claude-hdd-scratch/theory/T13")
RES = Path(__file__).resolve().parent.parent / "results"
CENSOR_LIMIT = 0.20


def t_ci95(vals) -> tuple[float, tuple[float, float], int]:
    """Two-sided 95% t-CI: returns (mean, (lo, hi), n)."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return float("nan"), (float("nan"), float("nan")), 0
    m = float(arr.mean())
    if n < 2:
        return m, (float("nan"), float("nan")), n
    sd = float(arr.std(ddof=1))
    hw = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return m, (m - hw, m + hw), n


def ols_slope(xs, ys) -> float:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------- T13-A reader


def _interp_log_error(nodes_arr: np.ndarray, err_arr: np.ndarray, n_eff: float) -> float:
    order = np.argsort(nodes_arr)
    lx = np.log(nodes_arr[order].astype(float))
    ly = np.log(np.clip(err_arr[order].astype(float), 1e-30, None))
    return float(np.exp(np.interp(np.log(n_eff), lx, ly)))


def read_t13a(df: pd.DataFrame, draw_log: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate T13-A pre-registered line + equal-time & per-game diagnostics."""
    if df.empty:
        return {"verdict": "Undecided", "n_trees_total": 0, "n_valid_10m": 0}, pd.DataFrame()

    n_trees_tot = int(df["tree"].nunique())
    cens_by_tree = df.groupby("tree")["censored"].any() if "censored" in df else pd.Series(False, index=df["tree"].unique())
    n_cens_trees = int(cens_by_tree.sum())
    cens_frac = n_cens_trees / max(n_trees_tot, 1)

    ok = df[~df["censored"].astype(bool)].copy()

    # Equal-nodes at 1M and 10M (paired identical seeds within each tree)
    budgets_out: dict[str, Any] = {}
    per_game_lr: dict[int, pd.Series] = {}
    for budget in (1_000_000, 10_000_000):
        b = ok[ok["nodes"] == budget]
        piv = b.pivot_table(index=["tree", "seed"], columns="arm", values="error")
        if "fading" not in piv or "floored" not in piv:
            budgets_out[str(budget)] = {"n_trees": 0, "geo_mean_ratio": float("nan"), "ci95": [float("nan"), float("nan")]}
            per_game_lr[budget] = pd.Series(dtype=float)
            continue
        piv = piv.dropna(subset=["fading", "floored"])
        piv = piv[(piv["fading"] > 0.0) & (piv["floored"] > 0.0)]
        if piv.empty:
            budgets_out[str(budget)] = {"n_trees": 0, "geo_mean_ratio": float("nan"), "ci95": [float("nan"), float("nan")]}
            per_game_lr[budget] = pd.Series(dtype=float)
            continue
        lr = np.log(piv["floored"] / piv["fading"]).groupby(level="tree").mean()
        per_game_lr[budget] = lr
        m, (lo, hi), n = t_ci95(lr.to_numpy())
        budgets_out[str(budget)] = {
            "n_trees": n,
            "geo_mean_ratio": float(np.exp(m)) if np.isfinite(m) else float("nan"),
            "ci95": [float(np.exp(lo)) if np.isfinite(lo) else float("nan"),
                     float(np.exp(hi)) if np.isfinite(hi) else float("nan")],
            "floored_worse_trees": int((lr > 0.0).sum()),
            "min_tree_ratio": float(np.exp(lr.min())),
            "max_tree_ratio": float(np.exp(lr.max())),
        }

    # Per-game table + equal-time comparisons
    # (1) T7 B2 exact wall_s scaling: n_eff = clip(10M * min(w_fade, w_flr) / w_arm, 1M, 10M)
    # (2) Per-seed solver seconds interpolation at t_target = min(sec_fade_10M, sec_flr_10M)
    per_game_rows = []
    for tree, g in df.groupby("tree", sort=True):
        meta_row = g.iloc[0]
        is_cens = bool(g["censored"].any())
        row: dict[str, Any] = {
            "tree": str(tree),
            "game_seed": int(meta_row["game_seed"]) if "game_seed" in g else -1,
            "nodes_tree": int(meta_row["nodes_tree"]) if "nodes_tree" in g else -1,
            "rot": int(meta_row["rot"]) if "rot" in g else 0,
            "kappa": float(meta_row["kappa"]) if "kappa" in g else float("nan"),
            "censored": is_cens,
        }
        if is_cens:
            per_game_rows.append(row)
            continue

        # Geometric mean error per (arm, nodes)
        fade = g[g["arm"] == "fading"]
        flr = g[g["arm"] == "floored"]
        f_agg = fade.groupby("nodes").agg(
            err=("error", lambda x: float(np.exp(np.log(np.clip(x, 1e-30, None)).mean()))),
            w=("wall_s", "mean"),
            sec=("seconds", "mean") if "seconds" in g else ("wall_s", "mean"),
        )
        r_agg = flr.groupby("nodes").agg(
            err=("error", lambda x: float(np.exp(np.log(np.clip(x, 1e-30, None)).mean()))),
            w=("wall_s", "mean"),
            sec=("seconds", "mean") if "seconds" in g else ("wall_s", "mean"),
        )

        if 1_000_000 in f_agg.index and 10_000_000 in f_agg.index:
            fade_slope = float((np.log(f_agg.loc[10_000_000, "err"]) - np.log(f_agg.loc[1_000_000, "err"])) / np.log(10.0))
        else:
            fade_slope = float("nan")
        if 1_000_000 in r_agg.index and 10_000_000 in r_agg.index:
            flr_slope = float((np.log(r_agg.loc[10_000_000, "err"]) - np.log(r_agg.loc[1_000_000, "err"])) / np.log(10.0))
        else:
            flr_slope = float("nan")

        row["fade_slope_1m_10m"] = fade_slope
        row["flr_slope_1m_10m"] = flr_slope
        row["emp_settled"] = bool(np.isfinite(fade_slope) and fade_slope < -1.5)
        row["err_fade_1m"] = float(f_agg.loc[1_000_000, "err"]) if 1_000_000 in f_agg.index else float("nan")
        row["err_flr_1m"] = float(r_agg.loc[1_000_000, "err"]) if 1_000_000 in r_agg.index else float("nan")
        row["err_fade_10m"] = float(f_agg.loc[10_000_000, "err"]) if 10_000_000 in f_agg.index else float("nan")
        row["err_flr_10m"] = float(r_agg.loc[10_000_000, "err"]) if 10_000_000 in r_agg.index else float("nan")
        row["ratio_1m"] = float(np.exp(per_game_lr[1_000_000].get(tree, float("nan"))))
        row["ratio_10m"] = float(np.exp(per_game_lr[10_000_000].get(tree, float("nan"))))

        # Equal-time Method 1: T7 B2 exact wall_s scaling
        if 10_000_000 in f_agg.index and 10_000_000 in r_agg.index and len(f_agg) >= 2 and len(r_agg) >= 2:
            w_f = float(f_agg.loc[10_000_000, "w"])
            w_r = float(r_agg.loc[10_000_000, "w"])
            w_tgt = min(w_f, w_r)
            n_eff_f = float(np.clip(10_000_000.0 * w_tgt / max(w_f, 1e-9), 1_000_000.0, 10_000_000.0))
            n_eff_r = float(np.clip(10_000_000.0 * w_tgt / max(w_r, 1e-9), 1_000_000.0, 10_000_000.0))
            ef_eqt = _interp_log_error(f_agg.index.to_numpy(float), f_agg["err"].to_numpy(float), n_eff_f)
            er_eqt = _interp_log_error(r_agg.index.to_numpy(float), r_agg["err"].to_numpy(float), n_eff_r)
            row["wall_fade_s"] = w_f
            row["wall_flr_s"] = w_r
            row["wall_ratio"] = w_r / max(w_f, 1e-9)
            row["ratio_eqt_wall"] = er_eqt / max(ef_eqt, 1e-30)
        else:
            row["wall_fade_s"] = float("nan")
            row["wall_flr_s"] = float("nan")
            row["wall_ratio"] = float("nan")
            row["ratio_eqt_wall"] = float("nan")

        # Equal-time Method 2: per-seed solver `seconds` log-log interpolation
        if "seconds" in g and 10_000_000 in f_agg.index and 10_000_000 in r_agg.index:
            s_ratios = []
            sec_ratios = []
            for s_id in sorted(set(fade["seed"]).intersection(set(flr["seed"]))):
                fs = fade[fade["seed"] == s_id].sort_values("nodes")
                rs = flr[flr["seed"] == s_id].sort_values("nodes")
                if len(fs) < 2 or len(rs) < 2:
                    continue
                tf10 = float(fs["seconds"].iloc[-1])
                tr10 = float(rs["seconds"].iloc[-1])
                if tf10 <= 0 or tr10 <= 0:
                    continue
                t_tgt = min(tf10, tr10)
                sec_ratios.append(tr10 / tf10)
                # Interpolate log(err) vs log(seconds) if strictly increasing, else scale nodes
                if (fs["seconds"].to_numpy() > 0).all() and (rs["seconds"].to_numpy() > 0).all() and fs["seconds"].iloc[0] < tf10 and rs["seconds"].iloc[0] < tr10:
                    ef_s = _interp_log_error(fs["seconds"].to_numpy(float), fs["error"].to_numpy(float), max(t_tgt, float(fs["seconds"].iloc[0])))
                    er_s = _interp_log_error(rs["seconds"].to_numpy(float), rs["error"].to_numpy(float), max(t_tgt, float(rs["seconds"].iloc[0])))
                else:
                    nf = float(np.clip(10_000_000.0 * t_tgt / tf10, 1_000_000.0, 10_000_000.0))
                    nr = float(np.clip(10_000_000.0 * t_tgt / tr10, 1_000_000.0, 10_000_000.0))
                    ef_s = _interp_log_error(fs["nodes"].to_numpy(float), fs["error"].to_numpy(float), nf)
                    er_s = _interp_log_error(rs["nodes"].to_numpy(float), rs["error"].to_numpy(float), nr)
                s_ratios.append(np.log(er_s / max(ef_s, 1e-30)))
            row["sec_fade_10m"] = float(f_agg.loc[10_000_000, "sec"])
            row["sec_flr_10m"] = float(r_agg.loc[10_000_000, "sec"])
            row["sec_ratio"] = float(np.mean(sec_ratios)) if sec_ratios else float("nan")
            row["ratio_eqt_sec"] = float(np.exp(np.mean(s_ratios))) if s_ratios else float("nan")
        else:
            row["sec_fade_10m"] = float("nan")
            row["sec_flr_10m"] = float("nan")
            row["sec_ratio"] = float("nan")
            row["ratio_eqt_sec"] = float("nan")

        per_game_rows.append(row)

    pg_df = pd.DataFrame(per_game_rows)

    def _ratio_ci(col: str) -> dict[str, Any]:
        if col not in pg_df:
            return {"n_trees": 0, "geo_mean_ratio": float("nan"), "ci95": [float("nan"), float("nan")]}
        vals = pg_df.loc[~pg_df["censored"], col].dropna()
        vals = vals[vals > 0]
        lr = np.log(vals.to_numpy(float))
        m, (lo, hi), n = t_ci95(lr)
        return {
            "n_trees": n,
            "geo_mean_ratio": float(np.exp(m)) if np.isfinite(m) else float("nan"),
            "ci95": [float(np.exp(lo)) if np.isfinite(lo) else float("nan"),
                     float(np.exp(hi)) if np.isfinite(hi) else float("nan")],
            "floored_worse_trees": int((lr > 0.0).sum()),
        }

    b10 = budgets_out["10000000"]
    # Pre-registered verdict line (T13.md):
    #   YES: 95% CI wholly > 1.25 (and >= 10 valid games, <= 20% censored)
    #   NO:  95% CI wholly < 1.15 (and >= 10 valid games, <= 20% censored)
    #   Undecided: else
    if cens_frac > CENSOR_LIMIT or b10["n_trees"] < 10 or not np.isfinite(b10["ci95"][0]):
        verdict = "Undecided"
    elif b10["ci95"][0] > 1.25:
        verdict = "YES"
    elif b10["ci95"][1] < 1.15:
        verdict = "NO"
    else:
        verdict = "Undecided"

    draw_summary = None
    if draw_log:
        counts: dict[str, int] = {}
        for d in draw_log:
            r = str(d.get("reason", "unknown"))
            counts[r] = counts.get(r, 0) + 1
        draw_summary = {
            "total_candidates_scanned": len(draw_log),
            "accepted": counts.get("accepted", 0),
            "yield_rate": counts.get("accepted", 0) / max(len(draw_log), 1),
            "by_reason": counts,
        }

    emp_settled_count = int(pg_df["emp_settled"].sum()) if "emp_settled" in pg_df else 0
    wall_ratios = pg_df.loc[~pg_df["censored"], "wall_ratio"].dropna() if "wall_ratio" in pg_df else pd.Series(dtype=float)
    sec_ratios = pg_df.loc[~pg_df["censored"], "sec_ratio"].dropna() if "sec_ratio" in pg_df else pd.Series(dtype=float)

    summary = {
        "verdict": verdict,
        "deciding_clock": "equal_nodes_10M",
        "n_trees_total": n_trees_tot,
        "censored_trees": n_cens_trees,
        "cens_frac": cens_frac,
        "emp_settled_count": emp_settled_count,
        "equal_nodes": budgets_out,
        "equal_time_wall_s": _ratio_ci("ratio_eqt_wall"),
        "equal_time_solver_sec": _ratio_ci("ratio_eqt_sec"),
        "wall_s_ratio_median": float(wall_ratios.median()) if len(wall_ratios) else float("nan"),
        "wall_s_ratio_range": [float(wall_ratios.min()), float(wall_ratios.max())] if len(wall_ratios) else [float("nan"), float("nan")],
        "solver_sec_ratio_median": float(sec_ratios.median()) if len(sec_ratios) else float("nan"),
        "solver_sec_ratio_range": [float(sec_ratios.min()), float(sec_ratios.max())] if len(sec_ratios) else [float("nan"), float("nan")],
        "draw_audit": draw_summary,
    }
    return summary, pg_df


# ---------------------------------------------------------------------------- T13-B reader


def read_t13b(rows: list[dict[str, Any]], draw_log: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate T13-B pre-registered line on fresh n=12 non-degenerate draws.

    Returns (summary, per_run_rows, per_draw_rows).
    """
    if not rows:
        return {"verdict": "Undecided", "n_draws": 0}, [], []

    by_seed: dict[int, dict[float, dict[str, Any]]] = {}
    per_run_rows: list[dict[str, Any]] = []
    for r in rows:
        eps_r = round(float(r["eps"]), 12)
        di = r["deltas"].index(0.01) if 0.01 in r["deltas"] else 1
        rec = dict(
            seed=int(r["seed"]),
            eps=float(r["eps"]),
            horizon=int(r["horizon"]),
            steps=int(r["steps"]),
            wait_last_01=int(r["wait_last"][di]),
            cens_last_01=bool(r["cens_last"][di]),
            first_last_01=int(r["first_last"][di]),
            wait_avg_01=int(r["wait_avg"][di]),
            cens_avg_01=bool(r["cens_avg"][di]),
            wait_last_001=int(r["wait_last"][2]) if len(r["wait_last"]) > 2 else -1,
            cens_last_001=bool(r["cens_last"][2]) if len(r["cens_last"]) > 2 else False,
            final_ev_last=float(r["final_ev_last"]),
            final_ev_avg=float(r["final_ev_avg"]),
            final_nc_last=float(r["final_nc_last"]) if r.get("final_nc_last") is not None else float("nan"),
            max_burst_last=float(r["max_burst_last"]),
            max_burst_step=int(r["max_burst_step"]),
            elapsed_ms=float(r["elapsed_ms"]),
        )
        per_run_rows.append(rec)
        by_seed.setdefault(rec["seed"], {})[eps_r] = rec

    eps_vals = sorted({round(r["eps"], 12) for r in per_run_rows}, reverse=True)
    log_inv_eps = [math.log10(1.0 / e) for e in eps_vals]

    draw_meta_by_seed = {int(d["seed"]): d for d in (draw_log or [])}
    slopes_last: list[float] = []
    slopes_avg: list[float] = []
    cens_draws_last = 0
    cens_draws_avg = 0
    cens_by_eps = {f"{e:.6g}": 0 for e in eps_vals}
    per_draw_rows: list[dict[str, Any]] = []

    for s in sorted(by_seed):
        d = by_seed[s]
        if any(e not in d for e in eps_vals):
            continue
        any_c_last = False
        any_c_avg = False
        for e in eps_vals:
            if d[e]["cens_last_01"]:
                any_c_last = True
                cens_by_eps[f"{e:.6g}"] += 1
            if d[e]["cens_avg_01"]:
                any_c_avg = True
        if any_c_last:
            cens_draws_last += 1
            sl_last = float("nan")
        else:
            sl_last = ols_slope(log_inv_eps, [math.log10(max(d[e]["wait_last_01"], 1)) for e in eps_vals])
            slopes_last.append(sl_last)
        if any_c_avg:
            cens_draws_avg += 1
            sl_avg = float("nan")
        else:
            sl_avg = ols_slope(log_inv_eps, [math.log10(max(d[e]["wait_avg_01"], 1)) for e in eps_vals])
            slopes_avg.append(sl_avg)

        dm = draw_meta_by_seed.get(s, {})
        per_draw_rows.append(dict(
            seed=s,
            rot=dm.get("rot", -1),
            min_s1_share=dm.get("min_s1_share", float("nan")),
            ev_raw_span=dm.get("ev_raw_span", float("nan")),
            w_01=d[eps_vals[0]]["wait_last_01"],
            w_00316=d[eps_vals[1]]["wait_last_01"] if len(eps_vals) > 1 else -1,
            w_001=d[eps_vals[2]]["wait_last_01"] if len(eps_vals) > 2 else -1,
            cens_last=any_c_last,
            slope_last=sl_last,
            slope_ge_160=bool((not any_c_last) and np.isfinite(sl_last) and sl_last >= 1.60),
            slope_avg=sl_avg,
            max_burst_last=max(d[e]["max_burst_last"] for e in eps_vals),
            total_ms=sum(d[e]["elapsed_ms"] for e in eps_vals),
        ))

    n_total = len(per_draw_rows)
    cens_frac = cens_draws_last / max(n_total, 1)
    m_l, ci_l, n_l = t_ci95(slopes_last)
    m_a, ci_a, n_a = t_ci95(slopes_avg)
    n_ge_160 = sum(1 for r in per_draw_rows if r["slope_ge_160"])

    # Pre-registered verdict (T13.md):
    #   CONFIRMED O(1/eps^2): <=20% censored, 95% t-CI wholly in [1.75, 2.25], AND >=10/12 draws >= 1.60
    #   REFUTED (~1/eps):     <=20% censored AND 95% t-CI wholly in [0.75, 1.25]
    #   Undecided:            else or >20% censored
    if cens_frac > CENSOR_LIMIT or n_l < 2 or not np.isfinite(ci_l[0]):
        verdict = "Undecided"
    elif ci_l[0] >= 1.75 and ci_l[1] <= 2.25 and n_ge_160 >= 10:
        verdict = "CONFIRMED O(1/eps^2)"
    elif ci_l[0] >= 0.75 and ci_l[1] <= 1.25:
        verdict = "REFUTED (~1/eps persists)"
    else:
        verdict = "Undecided"

    meds_last = {}
    for e in eps_vals:
        ws = [by_seed[s][e]["wait_last_01"] for s in by_seed if e in by_seed[s] and not by_seed[s][e]["cens_last_01"]]
        meds_last[f"{e:.6g}"] = float(np.median(ws)) if ws else float("nan")

    skipped_draws = [d for d in (draw_log or []) if not d.get("ok", True)]
    summary = dict(
        verdict=verdict,
        n_draws=n_total,
        cens_draws_last=cens_draws_last,
        cens_frac_last=cens_frac,
        cens_by_eps=cens_by_eps,
        slope_last_mean=m_l,
        slope_last_ci95=list(ci_l),
        slope_last_n=n_l,
        slopes_last=[round(x, 4) for x in slopes_last],
        n_slopes_ge_160=n_ge_160,
        min_slope_last=float(min(slopes_last)) if slopes_last else float("nan"),
        max_slope_last=float(max(slopes_last)) if slopes_last else float("nan"),
        slope_avg_mean=m_a,
        slope_avg_ci95=list(ci_a),
        slope_avg_n=n_a,
        medians_uncens_last=meds_last,
        burst_count_gt_001=sum(1 for r in per_run_rows if r["max_burst_last"] > 0.001),
        max_burst_overall=max((r["max_burst_last"] for r in per_run_rows), default=float("nan")),
        total_candidates_scanned=len(draw_log) if draw_log else n_total,
        skipped_draws_count=len(skipped_draws),
        skipped_draws=[dict(seed=d["seed"], reason=d["reason"], free=d.get("free"), s1_p0=d.get("s1_p0"), s1_p1=d.get("s1_p1")) for d in skipped_draws],
    )
    return summary, per_run_rows, per_draw_rows


def export_all(data_dir: Path = HOME, res_dir: Path = RES) -> dict[str, Any]:
    """Read raw outputs from F:/claude-hdd-scratch/theory/T13/ and export compact CSVs/JSON."""
    res_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    a_raw = data_dir / "t13a_raw.csv"
    a_log = load_jsonl(data_dir / "t13a_draw_log.jsonl")
    if a_raw.exists():
        df_a = pd.read_csv(a_raw)
        s_a, pg_a = read_t13a(df_a, a_log)
        summary["T13A"] = s_a
        df_a.to_csv(res_dir / "th13-a-raw.csv", index=False, lineterminator="\n")
        pg_a.to_csv(res_dir / "th13-a-per-game.csv", index=False, lineterminator="\n")

    b_raw = data_dir / "t13b_raw.jsonl"
    b_log = load_jsonl(data_dir / "t13b_draw_log.jsonl")
    if b_raw.exists():
        rows_b = load_jsonl(b_raw)
        s_b, run_rows, draw_rows = read_t13b(rows_b, b_log)
        summary["T13B"] = s_b
        if run_rows:
            with open(res_dir / "th13-b-runs.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()))
                w.writeheader()
                w.writerows(run_rows)
        if draw_rows:
            with open(res_dir / "th13-b-per-draw.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(draw_rows[0].keys()))
                w.writeheader()
                w.writerows(draw_rows)

    (res_dir / "th13-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    data_d = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME
    out = export_all(data_d, RES)
    print(json.dumps(out, indent=2))
