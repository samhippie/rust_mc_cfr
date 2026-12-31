"""Topic T23: High-branching external vs outcome sampling — exact reader & exporter.

Pre-registered primary hypotheses (R(A, S) = GM(err_ext / err_out) at equal wall-time T10;
< 1 = external better, > 1 = outcome better; 4 sampling seeds averaged on log scale before
cell-level inference):
  - S1 (A=3, S=2, paired df=5 t-CI):       95% CI upper < 0.85 -> EXT WINS
  - S2 (A=10, S=2, paired df=5 t-CI):      95% CI lower > 1.15 -> OUTCOME INVERTS
                                           95% CI upper < 0.85 -> EXT STILL WINS
                                           else -> UNDECIDED / CROSSOVER ZONE
    (Also reports A=4, S=3 on same exact df=5 scale.)
  - S3 (Welch two-sample t-CI on log(err_ext / err_out), independent cells A=10 vs A=3 at S=2,
        exponentiated to R(10, 2) / R(3, 2)):
                                           95% CI lower > 1.50 -> BRANCHING ERODES EXT
                                           95% CI upper < 1.15 -> NO BRANCHING EROSION
                                           else -> UNDECIDED
    (Secondary: matching Welch t-CI for R(4, 3) / R(2, 3) at S=3.)

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th23_read.py --mode trial
    python experiments/th23_read.py --mode main --export
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import statistics
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th23_games as G
import th23_run as R

RESULTS_DIR = SCRIPT_DIR.parent / "results"
FLOOR = 1e-12
MARKS_ORDER = ("T10", "T3", "T30", "w10", "w3", "w30")


def paired_log_t_ci(log_ratios: list[float]) -> dict:
    """Exact paired t-CI on log-scale values, exponentiated to geometric-mean ratio."""
    x = np.asarray(log_ratios, dtype=np.float64)
    n = int(x.size)
    if n < 1:
        raise ValueError("Empty sample")
    mean_log = float(np.mean(x))
    ratio = math.exp(mean_log)
    wins_ext = int(np.sum(x < 0.0))
    wins_out = int(np.sum(x > 0.0))
    if n == 1:
        return dict(
            n=1, df=0, mean_log=mean_log, sd_log=float("nan"), se_log=float("nan"),
            t_crit=float("nan"), t_stat=float("nan"), p_value=float("nan"),
            ratio=ratio, ci_lo=float("nan"), ci_hi=float("nan"),
            wins_ext=wins_ext, wins_out=wins_out,
        )
    df = n - 1
    sd_log = float(np.std(x, ddof=1))
    se_log = sd_log / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    if se_log == 0.0:
        t_stat = 0.0 if mean_log == 0.0 else math.copysign(float("inf"), mean_log)
        p_val = 1.0 if mean_log == 0.0 else 0.0
    else:
        t_stat = mean_log / se_log
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return dict(
        n=n,
        df=df,
        mean_log=mean_log,
        sd_log=sd_log,
        se_log=se_log,
        t_crit=t_crit,
        t_stat=t_stat,
        p_value=p_val,
        ratio=ratio,
        ci_lo=math.exp(mean_log - t_crit * se_log),
        ci_hi=math.exp(mean_log + t_crit * se_log),
        wins_ext=wins_ext,
        wins_out=wins_out,
    )


def welch_log_ratio_ci(log_x: list[float], log_y: list[float]) -> dict:
    """Two-sample Welch t-CI on (mean(log_x) - mean(log_y)), exponentiated to GM(X) / GM(Y)."""
    x = np.asarray(log_x, dtype=np.float64)
    y = np.asarray(log_y, dtype=np.float64)
    n1, n2 = int(x.size), int(y.size)
    if n1 < 2 or n2 < 2:
        diff = float(np.mean(x) - np.mean(y))
        return dict(
            n1=n1, n2=n2, df=float("nan"), diff_log=diff, se_log=float("nan"),
            t_crit=float("nan"), t_stat=float("nan"), p_value=float("nan"),
            ratio=math.exp(diff), ci_lo=float("nan"), ci_hi=float("nan"),
        )
    diff = float(np.mean(x) - np.mean(y))
    v1 = float(np.var(x, ddof=1)) / n1
    v2 = float(np.var(y, ddof=1)) / n2
    se = math.sqrt(v1 + v2)
    denom = (v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1)
    df = ((v1 + v2) ** 2) / denom if denom > 0.0 else float(n1 + n2 - 2)
    t_crit = float(stats.t.ppf(0.975, df))
    if se == 0.0:
        t_stat = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        p_val = 1.0 if diff == 0.0 else 0.0
    else:
        t_stat = diff / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return dict(
        n1=n1,
        n2=n2,
        df=df,
        diff_log=diff,
        se_log=se,
        t_crit=t_crit,
        t_stat=t_stat,
        p_value=p_val,
        ratio=math.exp(diff),
        ci_lo=math.exp(diff - t_crit * se),
        ci_hi=math.exp(diff + t_crit * se),
    )


def verdict_S1(ci_lo: float, ci_hi: float) -> str:
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_hi < 0.85:
        return "EXT WINS"
    if ci_lo > 1.15:
        return "OUTCOME INVERTS"
    return "NOT REPLICATED / UNDECIDED"


def verdict_S2(ci_lo: float, ci_hi: float) -> str:
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.15:
        return "OUTCOME INVERTS"
    if ci_hi < 0.85:
        return "EXT STILL WINS"
    return "UNDECIDED / CROSSOVER ZONE"


def verdict_S3(ci_lo: float, ci_hi: float) -> str:
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.50:
        return "BRANCHING ERODES EXT"
    if ci_hi < 1.15:
        return "NO BRANCHING EROSION"
    return "UNDECIDED"


def load_readings(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        nc = float(r["nash_conv"])
        nc_last = float(r["nash_conv_last"])
        rng = float(r["payoff_range"])
        sec = float(r["seconds"])
        if not (math.isfinite(nc) and math.isfinite(nc_last) and math.isfinite(rng) and rng > 0.0):
            raise ValueError(f"Invalid numerical value in {path}: {r}")
        out.append(
            dict(
                cell=r["cell"],
                stages=int(r["stages"]),
                actions=int(r["actions"]),
                seed_tree=int(r["seed_tree"]),
                game=r["game"],
                tree_hash=r["tree_hash"],
                nodes=int(r["nodes"]),
                payoff_range=rng,
                clock=r["clock"],
                est=r["est"],
                seed=int(r["seed"]),
                mark=r["mark"],
                target_touches=int(r["target_touches"]),
                steps=int(r["steps"]),
                touches=int(r["touches"]),
                work=float(r["work"]),
                seconds=sec,
                nash_conv=nc,
                nash_conv_last=nc_last,
                nc_norm=nc / rng,
                nc_last_norm=nc_last / rng,
                nc_mode=r.get("nc_mode", ""),
            )
        )
    return out


def analyze_clock(manifest: dict, timing: dict, readings: list[dict], metric: str = "nc_norm") -> dict:
    """Aggregate raw readings -> per-tree seed-averaged log metrics -> cell stats & verdicts."""
    games = manifest["games"]
    game_by_name = {g["game"]: g for g in games}
    present_cells = [c["cell"] for c in G.CELLS if any(r["cell"] == c["cell"] for r in readings)]

    # Group by (game, mark, est) -> list of seed rows
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    n_floored = 0
    n_zero_raw = 0
    for r in readings:
        val = r[metric]
        if val <= 0.0:
            n_zero_raw += 1
        if val < FLOOR:
            n_floored += 1
        grouped.setdefault((r["game"], r["mark"], r["est"]), []).append(r)

    per_tree_rows: list[dict] = []
    for g in games:
        if g["cell"] not in present_cells:
            continue
        gname = g["game"]
        for m in MARKS_ORDER:
            es_rows = grouped.get((gname, m, "es"), [])
            os_rows = grouped.get((gname, m, "os"), [])
            if len(es_rows) != len(R.EVAL_SEEDS) or len(os_rows) != len(R.EVAL_SEEDS):
                raise RuntimeError(
                    f"Incomplete seeds for {gname} {m}: es={len(es_rows)}, os={len(os_rows)} (expected {len(R.EVAL_SEEDS)})"
                )
            es_logs = [math.log(max(x[metric], FLOOR)) for x in es_rows]
            os_logs = [math.log(max(x[metric], FLOOR)) for x in os_rows]
            mean_log_es = statistics.mean(es_logs)
            mean_log_os = statistics.mean(os_logs)
            diff_log = mean_log_es - mean_log_os
            per_tree_rows.append(
                dict(
                    cell=g["cell"],
                    stages=int(g["stages"]),
                    actions=int(g["actions"]),
                    es_leaves=int(g["es_leaves"]),
                    seed_tree=int(g["seed"]),
                    game=gname,
                    tree_hash=g["tree_hash"],
                    nodes=int(g["nodes"]),
                    terminals=int(g["terminals"]),
                    infosets=int(g["infosets"]),
                    payoff_range=float(g["payoff_range"]),
                    mark=m,
                    es_err_gm=math.exp(mean_log_es),
                    os_err_gm=math.exp(mean_log_os),
                    log_es=mean_log_es,
                    log_os=mean_log_os,
                    log_ratio=diff_log,
                    ratio=math.exp(diff_log),
                    es_work_mean=statistics.mean(x["work"] for x in es_rows),
                    os_work_mean=statistics.mean(x["work"] for x in os_rows),
                    es_steps_mean=statistics.mean(x["steps"] for x in es_rows),
                    os_steps_mean=statistics.mean(x["steps"] for x in os_rows),
                    es_nodes_per_step=sum(x["touches"] for x in es_rows) / sum(x["steps"] for x in es_rows),
                    os_nodes_per_step=sum(x["touches"] for x in os_rows) / sum(x["steps"] for x in os_rows),
                )
            )

    cell_rows: list[dict] = []
    cell_log_ratios: dict[tuple[str, str], list[float]] = {}
    for cell in present_cells:
        c_cfg = G.CELL_BY_NAME[cell]
        t_cell = timing["cells"][cell]
        for m in MARKS_ORDER:
            sub = [r for r in per_tree_rows if r["cell"] == cell and r["mark"] == m]
            lrs = [r["log_ratio"] for r in sub]
            cell_log_ratios[(cell, m)] = lrs
            st = paired_log_t_ci(lrs)
            es_gm = math.exp(statistics.mean(r["log_es"] for r in sub))
            os_gm = math.exp(statistics.mean(r["log_os"] for r in sub))
            cell_rows.append(
                dict(
                    cell=cell,
                    stages=c_cfg["stages"],
                    actions=c_cfg["actions"],
                    es_leaves=c_cfg["es_leaves"],
                    mark=m,
                    n_trees=st["n"],
                    df=st["df"],
                    es_ns_node=t_cell["est"]["es"]["median_ns"],
                    os_ns_node=t_cell["est"]["os"]["median_ns"],
                    os_over_es_ns=t_cell["os_over_es_ns"],
                    es_nodes_per_step=statistics.mean(r["es_nodes_per_step"] for r in sub),
                    os_nodes_per_step=statistics.mean(r["os_nodes_per_step"] for r in sub),
                    es_work_mean=statistics.mean(r["es_work_mean"] for r in sub),
                    os_work_mean=statistics.mean(r["os_work_mean"] for r in sub),
                    es_err_gm=es_gm,
                    os_err_gm=os_gm,
                    ratio=st["ratio"],
                    ci_lo=st["ci_lo"],
                    ci_hi=st["ci_hi"],
                    t_stat=st["t_stat"],
                    p_value=st["p_value"],
                    wins_ext=st["wins_ext"],
                    wins_out=st["wins_out"],
                )
            )

    # Warm eval ns/node cross-check (discard seed 995801 which paid process-first discount init; use 995802-995804 at T30)
    warm_eval_seeds = set(R.EVAL_SEEDS[1:])
    timing_crosscheck: dict[str, dict] = {}
    for cell in present_cells:
        t_cell = timing["cells"][cell]
        cc = {}
        for est in ("es", "os"):
            sub = [r for r in readings if r["cell"] == cell and r["est"] == est and r["mark"] == "T30" and r["seed"] in warm_eval_seeds and r["seconds"] > 0.0]
            ns_eval = [r["seconds"] * 1e9 / r["touches"] for r in sub]
            eval_med = statistics.median(ns_eval) if ns_eval else float("nan")
            bench_med = t_cell["est"][est]["median_ns"]
            cc[est] = dict(
                bench_median_ns=bench_med,
                eval_warm_median_ns=eval_med,
                eval_over_bench=eval_med / bench_med if bench_med > 0 else float("nan"),
                n_warm_eval=len(ns_eval),
            )
        cc["bench_os_over_es"] = t_cell["os_over_es_ns"]
        cc["eval_os_over_es"] = (
            cc["os"]["eval_warm_median_ns"] / cc["es"]["eval_warm_median_ns"]
            if cc["es"]["eval_warm_median_ns"] > 0 else float("nan")
        )
        timing_crosscheck[cell] = cc

    # Pre-registered hypotheses (only when all 6 cells present)
    verdicts: list[dict] = []
    if all(c in present_cells for c in ("s2_a3", "s2_a10", "s3_a2", "s3_a4")):
        s1 = paired_log_t_ci(cell_log_ratios[("s2_a3", "T10")])
        verdicts.append(
            dict(
                line="S1",
                role="primary",
                description="R(A=3, S=2) at T10 (paired df=5 t-CI)",
                metric="R(3, 2)",
                df=s1["df"],
                ratio=s1["ratio"],
                ci_lo=s1["ci_lo"],
                ci_hi=s1["ci_hi"],
                t_stat=s1["t_stat"],
                p_value=s1["p_value"],
                wins_ext=f"{s1['wins_ext']}/{s1['n']}",
                verdict=verdict_S1(s1["ci_lo"], s1["ci_hi"]),
            )
        )
        s2 = paired_log_t_ci(cell_log_ratios[("s2_a10", "T10")])
        verdicts.append(
            dict(
                line="S2",
                role="primary",
                description="R(A=10, S=2) at T10 [100 leaves/trav] (paired df=5 t-CI)",
                metric="R(10, 2)",
                df=s2["df"],
                ratio=s2["ratio"],
                ci_lo=s2["ci_lo"],
                ci_hi=s2["ci_hi"],
                t_stat=s2["t_stat"],
                p_value=s2["p_value"],
                wins_ext=f"{s2['wins_ext']}/{s2['n']}",
                verdict=verdict_S2(s2["ci_lo"], s2["ci_hi"]),
            )
        )
        s2_s3 = paired_log_t_ci(cell_log_ratios[("s3_a4", "T10")])
        verdicts.append(
            dict(
                line="S2_S3",
                role="secondary_prespec",
                description="R(A=4, S=3) at T10 [64 leaves/trav] (paired df=5 t-CI)",
                metric="R(4, 3)",
                df=s2_s3["df"],
                ratio=s2_s3["ratio"],
                ci_lo=s2_s3["ci_lo"],
                ci_hi=s2_s3["ci_hi"],
                t_stat=s2_s3["t_stat"],
                p_value=s2_s3["p_value"],
                wins_ext=f"{s2_s3['wins_ext']}/{s2_s3['n']}",
                verdict=verdict_S2(s2_s3["ci_lo"], s2_s3["ci_hi"]),
            )
        )
        s3 = welch_log_ratio_ci(cell_log_ratios[("s2_a10", "T10")], cell_log_ratios[("s2_a3", "T10")])
        verdicts.append(
            dict(
                line="S3",
                role="primary",
                description="R(10, 2) / R(3, 2) at T10 (two-sample Welch t-CI)",
                metric="R(10, 2) / R(3, 2)",
                df=s3["df"],
                ratio=s3["ratio"],
                ci_lo=s3["ci_lo"],
                ci_hi=s3["ci_hi"],
                t_stat=s3["t_stat"],
                p_value=s3["p_value"],
                wins_ext="-",
                verdict=verdict_S3(s3["ci_lo"], s3["ci_hi"]),
            )
        )
        s3_sec = welch_log_ratio_ci(cell_log_ratios[("s3_a4", "T10")], cell_log_ratios[("s3_a2", "T10")])
        verdicts.append(
            dict(
                line="S3_S3",
                role="secondary_prespec",
                description="R(4, 3) / R(2, 3) at T10 (two-sample Welch t-CI)",
                metric="R(4, 3) / R(2, 3)",
                df=s3_sec["df"],
                ratio=s3_sec["ratio"],
                ci_lo=s3_sec["ci_lo"],
                ci_hi=s3_sec["ci_hi"],
                t_stat=s3_sec["t_stat"],
                p_value=s3_sec["p_value"],
                wins_ext="-",
                verdict=verdict_S3(s3_sec["ci_lo"], s3_sec["ci_hi"]),
            )
        )

    return dict(
        metric=metric,
        n_rows=len(readings),
        n_zero_raw=n_zero_raw,
        n_floored=n_floored,
        present_cells=present_cells,
        per_tree=per_tree_rows,
        cells=cell_rows,
        verdicts=verdicts,
        timing_crosscheck=timing_crosscheck,
    )


def write_csv(path: Path, rows: list[dict], cols: list[str] | None = None) -> None:
    if not rows:
        return
    fieldnames = cols or list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    G.atomic_write_text(path, buf.getvalue())


def print_report(mode: str, clock: str, res: dict, last_res: dict | None = None) -> None:
    print(f"\n=== T23 REPORT ({mode}, clock={clock}, metric={res['metric']}) ===")
    print(f"Rows: {res['n_rows']} | zero_raw: {res['n_zero_raw']} | floored(<1e-12): {res['n_floored']}")

    if res["verdicts"]:
        print("\nPre-Registered Verdicts (T10, avg strategy NashConv):")
        print(f"{'Line':7s} {'Metric':18s} {'Ratio':>8s} {'95% CI':>20s} {'df':>6s} {'t':>8s} {'p':>10s} {'Ext<Out':>8s}  Verdict")
        for v in res["verdicts"]:
            ci_str = f"[{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]" if not math.isnan(v["ci_lo"]) else "[nan, nan]"
            df_str = f"{v['df']:.2f}" if isinstance(v["df"], float) else str(v["df"])
            print(
                f"{v['line']:7s} {v['metric']:18s} {v['ratio']:8.4f} {ci_str:>20s} {df_str:>6s} "
                f"{v['t_stat']:8.3f} {v['p_value']:10.3e} {str(v['wins_ext']):>8s}  {v['verdict']}"
            )

    print("\nCell Summary at T10 (Primary) and w10 (Equal-Work):")
    for mark in ("T10", "w10", "T3", "T30"):
        print(f"\n  Mark = {mark}:")
        print(f"  {'Cell':6s} {'S':>2s} {'A':>2s} {'L/tr':>4s} {'es_ns':>6s} {'os_ns':>6s} {'os/es':>6s} {'es_err':>10s} {'os_err':>10s} {'Ratio':>8s} {'95% CI':>20s} {'Ext<Out':>7s}")
        for r in [x for x in res["cells"] if x["mark"] == mark]:
            ci_str = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if not math.isnan(r["ci_lo"]) else "[trial]"
            print(
                f"  {r['cell']:6s} {r['stages']:2d} {r['actions']:2d} {r['es_leaves']:4d} "
                f"{r['es_ns_node']:6.1f} {r['os_ns_node']:6.1f} {r['os_over_es_ns']:6.3f} "
                f"{r['es_err_gm']:10.3e} {r['os_err_gm']:10.3e} {r['ratio']:8.4f} {ci_str:>20s} {r['wins_ext']}/{r['n_trees']}"
            )

    print("\nTiming Cross-Check (Benchmark vs Warm Eval Seeds 995802-995804 at T30):")
    for cell, cc in res["timing_crosscheck"].items():
        print(
            f"  {cell:6s} es: bench={cc['es']['bench_median_ns']:5.1f} eval={cc['es']['eval_warm_median_ns']:5.1f} ({cc['es']['eval_over_bench']:.3f}x) | "
            f"os: bench={cc['os']['bench_median_ns']:5.1f} eval={cc['os']['eval_warm_median_ns']:5.1f} ({cc['os']['eval_over_bench']:.3f}x) | "
            f"ratio os/es: bench={cc['bench_os_over_es']:.3f} eval={cc['eval_os_over_es']:.3f}"
        )

    if last_res is not None:
        print("\nSecondary Diagnostic: Last-Iterate NashConv at T10:")
        for r in [x for x in last_res["cells"] if x["mark"] == "T10"]:
            ci_str = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if not math.isnan(r["ci_lo"]) else "[trial]"
            print(f"  {r['cell']:6s} ratio={r['ratio']:.4f} {ci_str} ext<out={r['wins_ext']}/{r['n_trees']}")


def export_results(mode: str, manifest: dict, timing: dict, primary: dict, last_diag: dict, secondary_clock: dict | None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Games table
    write_csv(
        RESULTS_DIR / "th23-games.csv",
        manifest["games"],
        cols=[
            "cell", "stages", "actions", "types", "es_leaves", "seed", "game", "tree_hash",
            "nodes", "terminals", "chance_nodes", "infosets_p1", "infosets_p2", "infosets",
            "actions_total", "max_actions", "depth", "payoff_min", "payoff_max", "payoff_range",
            "uniform_nash_conv", "screen_steps", "screen_nc_norm", "screen_nc_last_norm",
        ],
    )
    # 2. Timing summary table
    t_rows = []
    for c_cfg in G.CELLS:
        cell = c_cfg["cell"]
        tc = timing["cells"][cell]
        for est in ("es", "os"):
            e = tc["est"][est]
            cc = primary["timing_crosscheck"][cell][est]
            t_rows.append(
                dict(
                    cell=cell,
                    stages=c_cfg["stages"],
                    actions=c_cfg["actions"],
                    es_leaves=c_cfg["es_leaves"],
                    clock=timing["clock"],
                    est=est,
                    timing_touches=tc["timing_touches"],
                    n_runs=e["n_runs"],
                    median_ns=round(e["median_ns"], 3),
                    smallest_ns=round(e["smallest_ns"], 3),
                    largest_ns=round(e["largest_ns"], 3),
                    q25_ns=round(e["q25_ns"], 3),
                    q75_ns=round(e["q75_ns"], 3),
                    median_over_smallest=round(e["median_over_smallest"], 4),
                    flag_over_15pct=int(e["flag_over_15pct"]),
                    nodes_per_step=round(e["nodes_per_step"], 3),
                    eval_warm_median_ns=round(cc["eval_warm_median_ns"], 3),
                    eval_over_bench=round(cc["eval_over_bench"], 4),
                )
            )
    write_csv(RESULTS_DIR / "th23-timing.csv", t_rows)

    # 3. Per-tree table (all marks)
    write_csv(RESULTS_DIR / "th23-per-tree.csv", primary["per_tree"])
    # 4. Cell summary table (all marks)
    write_csv(RESULTS_DIR / "th23-cells.csv", primary["cells"])
    # 5. Verdicts table
    write_csv(RESULTS_DIR / "th23-verdicts.csv", primary["verdicts"])

    # 6. Compact JSON summary
    summary = dict(
        topic="T23",
        mode=mode,
        binary=manifest["binary"],
        binary_commit=manifest["binary_commit"],
        binary_sha256=manifest["binary_sha256"],
        rule=R.RULE,
        estimators=R.ESTIMATORS,
        primary_clock=timing["clock"],
        eval_seeds=R.EVAL_SEEDS,
        dedup_loaded=manifest["dedup_loaded"],
        dup_skipped=manifest["dup_skipped"],
        tried_total=manifest["tried_total"],
        settled_skipped_count=manifest["settled_skipped_count"],
        n_total=manifest["n_total"],
        n_rows_primary=primary["n_rows"],
        n_zero_raw=primary["n_zero_raw"],
        n_floored=primary["n_floored"],
        verdicts=primary["verdicts"],
        cells_T10=[r for r in primary["cells"] if r["mark"] == "T10"],
        cells_w10=[r for r in primary["cells"] if r["mark"] == "w10"],
        cells_T3=[r for r in primary["cells"] if r["mark"] == "T3"],
        cells_T30=[r for r in primary["cells"] if r["mark"] == "T30"],
        cells_T10_last=[r for r in last_diag["cells"] if r["mark"] == "T10"],
        timing_crosscheck=primary["timing_crosscheck"],
        secondary_clock_1000_hold_10=secondary_clock,
    )
    G.atomic_write_text(RESULTS_DIR / "th23-summary.json", json.dumps(summary, indent=2) + "\n")
    print(f"\n[export] wrote compact results to {RESULTS_DIR}/th23-*.{{csv,json}}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="T23 exact results reader and compact exporter")
    p.add_argument("--mode", choices=("trial", "main"), required=True)
    p.add_argument("--clock", default=R.PRIMARY_CLOCK)
    p.add_argument("--export", action="store_true", help="Export compact CSV/JSON files to results/th23-*")
    args = p.parse_args()

    paths = R.mode_paths(args.mode, args.clock)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    timing = json.loads(paths["timing"].read_text(encoding="utf-8"))
    readings = load_readings(paths["readings"])

    primary = analyze_clock(manifest, timing, readings, metric="nc_norm")
    last_diag = analyze_clock(manifest, timing, readings, metric="nc_last_norm")
    print_report(args.mode, args.clock, primary, last_res=last_diag)

    secondary_summary = None
    sec_paths = R.mode_paths(args.mode, R.SECONDARY_CLOCK)
    if args.clock == R.PRIMARY_CLOCK and sec_paths["readings"].exists() and sec_paths["timing"].exists():
        sec_timing = json.loads(sec_paths["timing"].read_text(encoding="utf-8"))
        sec_readings = load_readings(sec_paths["readings"])
        sec_res = analyze_clock(manifest, sec_timing, sec_readings, metric="nc_norm")
        print_report(args.mode, R.SECONDARY_CLOCK, sec_res)
        secondary_summary = dict(
            clock=R.SECONDARY_CLOCK,
            n_rows=sec_res["n_rows"],
            n_zero_raw=sec_res["n_zero_raw"],
            n_floored=sec_res["n_floored"],
            cells_T10=[r for r in sec_res["cells"] if r["mark"] == "T10"],
            cells_w10=[r for r in sec_res["cells"] if r["mark"] == "w10"],
            cells_T3=[r for r in sec_res["cells"] if r["mark"] == "T3"],
            cells_T30=[r for r in sec_res["cells"] if r["mark"] == "T30"],
            timing_crosscheck=sec_res["timing_crosscheck"],
        )

    if args.export:
        if args.mode != "main":
            raise SystemExit("Refusing --export on non-main mode")
        export_results(args.mode, manifest, timing, primary, last_diag, secondary_summary)


if __name__ == "__main__":
    main()
