"""Topic T14: Pre-registered reader and statistical analyzer for game-length PPO-with-pull runs.

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas).
Computes the locked primary metric (last-20% geometric mean of t % 7 == 0 exact NashConv checkpoints,
averaged across 2 training seeds per game in log space) and secondary metric (final-pass NashConv),
along with exact 95% t-CIs on log-ratios and pre-registered verdicts L1, L2, L3.

CLI:
    python th14_read.py --manifest F:/claude-hdd-scratch/theory/T14/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T14/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th14
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARMS = ("weak_short", "strong_short", "weak_long", "strong_long")
STAGES = (2, 4, 8)
FLOOR = 1e-17


def paired_log_ratio_ci(log_num, log_den):
    """Exact paired 95% t-CI on log(num / den), returned on ratio scale."""
    d = np.asarray(log_num, dtype=float) - np.asarray(log_den, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError(f"Need n >= 2 for paired t-CI, got {n}")
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    lo = math.exp(mean_d - t_crit * se_d)
    hi = math.exp(mean_d + t_crit * se_d)
    p_val = float(2.0 * stats.t.sf(abs(mean_d / se_d), df)) if se_d > 0 else (0.0 if mean_d != 0 else 1.0)
    return dict(
        n=n,
        df=float(df),
        log_mean=mean_d,
        log_sd=sd_d,
        log_se=se_d,
        ratio=math.exp(mean_d),
        ci_lo=lo,
        ci_hi=hi,
        wins=int(np.sum(d < 0.0)),
        p_two_sided=p_val,
    )


def welch_interaction_ci(d_high, d_low):
    """Welch two-sample 95% t-CI on (d_high - d_low), where each d is a per-game log-ratio."""
    a = np.asarray(d_high, dtype=float)
    b = np.asarray(d_low, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        raise ValueError(f"Need n >= 2 per group, got {na}, {nb}")
    diff = float(np.mean(a) - np.mean(b))
    va = float(np.var(a, ddof=1)) / na
    vb = float(np.var(b, ddof=1)) / nb
    se = math.sqrt(va + vb)
    if se > 0.0:
        df_welch = ((va + vb) ** 2) / ((va ** 2) / (na - 1) + (vb ** 2) / (nb - 1))
        t_crit = float(stats.t.ppf(0.975, df_welch))
        p_val = float(2.0 * stats.t.sf(abs(diff / se), df_welch))
    else:
        df_welch = float(na + nb - 2)
        t_crit = float(stats.t.ppf(0.975, df_welch))
        p_val = 0.0 if diff != 0 else 1.0

    # Also compute pooled Student t-CI as a diagnostic check
    sp2 = (((na - 1) * float(np.var(a, ddof=1))) + ((nb - 1) * float(np.var(b, ddof=1)))) / (na + nb - 2)
    se_pool = math.sqrt(sp2 * (1.0 / na + 1.0 / nb))
    t_pool = float(stats.t.ppf(0.975, na + nb - 2))

    return dict(
        n_high=na,
        n_low=nb,
        df_welch=float(df_welch),
        log_diff=diff,
        log_se_welch=se,
        ratio=math.exp(diff),
        ci_lo=math.exp(diff - t_crit * se),
        ci_hi=math.exp(diff + t_crit * se),
        p_welch=p_val,
        pooled_ci_lo=math.exp(diff - t_pool * se_pool),
        pooled_ci_hi=math.exp(diff + t_pool * se_pool),
    )


def verdict_l1(res):
    if res["ci_hi"] < 0.85:
        return "SURVIVES"
    if res["ci_lo"] > 1.00:
        return "FAILS / FLIPS"
    return "UNDECIDED"


def verdict_l2(res):
    if res["ci_hi"] < 0.85:
        return "HELPS"
    if res["ci_lo"] > 0.95:
        return "NO GAIN / HARMS"
    return "UNDECIDED"


def verdict_l3(res):
    if res["ci_hi"] < 0.85:
        return "GROWS WITH LENGTH"
    if res["ci_lo"] > 0.95:
        return "FLAT / SHRINKS"
    return "UNDECIDED"


def load_and_summarize(manifest_path, runs_dir):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)

    frames = []
    for r in manifest.itertuples():
        p = runs_path / f"{r.game}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing run CSV for {r.game}: {p}")
        df = pd.read_csv(p)
        frames.append(df)

    raw = pd.concat(frames, ignore_index=True)
    if raw["level"].isna().any():
        raise ValueError("NaN detected in level column")

    passes_vals = sorted(raw["passes"].unique().tolist())
    if len(passes_vals) != 1:
        raise ValueError(f"Mixed passes values found: {passes_vals}")
    passes = int(passes_vals[0])

    # Check completeness
    expected_games = set(manifest["game"])
    found_games = set(raw["game"])
    if expected_games != found_games:
        raise ValueError(f"Game mismatch: missing {expected_games - found_games}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    # Primary metric: last-20% geometric mean of t % 7 == 0 checkpoints
    fifth = raw[(raw["t"] > passes * 0.8) & (raw["t"] % 7 == 0)]
    n_ckpts = fifth.groupby(["game", "arm", "train_seed"])["t"].count()
    if (n_ckpts < 1).any():
        raise ValueError("Some (game, arm, train_seed) has no last-20% t%7==0 checkpoints")

    per_seed_primary = (
        fifth.groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_last20=("log_level", "mean"), n_ckpts=("t", "count"), cpu_s_arm=("cpu_s_arm", "first"))
    )

    # Secondary metric: final pass t == passes
    final_df = raw[raw["t"] == passes]
    per_seed_final = (
        final_df.groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_final=("log_level", "mean"))
    )

    per_seed = per_seed_primary.merge(
        per_seed_final, on=["game", "stages", "game_seed", "arm", "train_seed"], how="inner"
    )
    if len(per_seed) != len(manifest) * len(ARMS) * raw["train_seed"].nunique():
        raise ValueError(f"Incomplete per-seed grid: got {len(per_seed)} rows")

    # Average across training seeds in log space (geometric mean across seeds, matching t94_trainer)
    per_game = (
        per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            log_last20=("log_last20", "mean"),
            log_final=("log_final", "mean"),
            n_seeds=("train_seed", "nunique"),
            n_ckpts=("n_ckpts", "first"),
            cpu_s_arm=("cpu_s_arm", "first"),
        )
    )
    per_game["gm_last20"] = np.exp(per_game["log_last20"])
    per_game["gm_final"] = np.exp(per_game["log_final"])

    # Compute contrasts for both primary (log_last20) and secondary (log_final)
    contrast_specs = [
        ("pull_long", "strong_long", "weak_long"),
        ("pull_short", "strong_short", "weak_short"),
        ("credit_weak", "weak_long", "weak_short"),
        ("credit_strong", "strong_long", "strong_short"),
        ("both_vs_base", "strong_long", "weak_short"),
    ]

    contrast_rows = []
    summary = dict(
        passes=passes,
        games_per_pass=int(raw["games_per_pass"].iloc[0]),
        n_games_total=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        n_ckpts_last20=int(per_game["n_ckpts"].iloc[0]),
        total_trainer_cpu_s=float(per_game["cpu_s_arm"].sum()),
        arm_levels={},
        contrasts={},
        interactions={},
        verdicts={},
    )

    for metric_name, col in (("primary_last20", "log_last20"), ("secondary_final", "log_final")):
        piv = per_game.pivot(index=["stages", "game"], columns="arm", values=col)
        summary["arm_levels"][metric_name] = {}
        summary["contrasts"][metric_name] = {}
        summary["interactions"][metric_name] = {}

        for s in STAGES:
            sub = piv.loc[s]
            summary["arm_levels"][metric_name][str(s)] = {
                arm: float(math.exp(sub[arm].mean())) for arm in ARMS
            }
            summary["contrasts"][metric_name][str(s)] = {}
            for cname, num, den in contrast_specs:
                res = paired_log_ratio_ci(sub[num].values, sub[den].values)
                summary["contrasts"][metric_name][str(s)][cname] = res
                contrast_rows.append(
                    dict(
                        metric=metric_name,
                        kind="paired",
                        stages=str(s),
                        contrast=cname,
                        num=num,
                        den=den,
                        ratio=res["ratio"],
                        ci_lo=res["ci_lo"],
                        ci_hi=res["ci_hi"],
                        wins=res["wins"],
                        n=res["n"],
                        df=res["df"],
                        p_value=res["p_two_sided"],
                    )
                )

        # Length interactions (8 vs 2, and 4 vs 2 diagnostic)
        for cname, num, den in (
            ("credit_weak_8_vs_2", "weak_long", "weak_short"),
            ("credit_strong_8_vs_2", "strong_long", "strong_short"),
            ("pull_long_8_vs_2", "strong_long", "weak_long"),
            ("pull_short_8_vs_2", "strong_short", "weak_short"),
        ):
            d8 = piv.loc[8][num].values - piv.loc[8][den].values
            d2 = piv.loc[2][num].values - piv.loc[2][den].values
            res = welch_interaction_ci(d8, d2)
            summary["interactions"][metric_name][cname] = res
            contrast_rows.append(
                dict(
                    metric=metric_name,
                    kind="interaction_8_vs_2",
                    stages="8/2",
                    contrast=cname,
                    num=num,
                    den=den,
                    ratio=res["ratio"],
                    ci_lo=res["ci_lo"],
                    ci_hi=res["ci_hi"],
                    wins="",
                    n=f"{res['n_high']}+{res['n_low']}",
                    df=res["df_welch"],
                    p_value=res["p_welch"],
                )
            )

    # Pre-registered verdicts on primary metric (last-20% geometric mean of t % 7 == 0)
    l1_res = summary["contrasts"]["primary_last20"]["8"]["pull_long"]
    l2_res = summary["contrasts"]["primary_last20"]["8"]["credit_weak"]
    l3_res = summary["interactions"]["primary_last20"]["credit_weak_8_vs_2"]
    summary["verdicts"] = dict(
        L1=dict(
            verdict=verdict_l1(l1_res),
            contrast="strong_long / weak_long at stages=8",
            **l1_res,
        ),
        L2=dict(
            verdict=verdict_l2(l2_res),
            contrast="weak_long / weak_short at stages=8",
            **l2_res,
        ),
        L3=dict(
            verdict=verdict_l3(l3_res),
            contrast="(weak_long / weak_short)_8 / (weak_long / weak_short)_2",
            **l3_res,
        ),
    )

    return manifest, per_game, pd.DataFrame(contrast_rows), summary


def print_report(summary):
    print("=" * 78)
    print(
        f"T14 SUMMARY | passes={summary['passes']} games_per_pass={summary['games_per_pass']} "
        f"n_games={summary['n_games_total']} seeds={summary['train_seeds']} "
        f"last20_ckpts={summary['n_ckpts_last20']}"
    )
    print("=" * 78)
    for metric in ("primary_last20", "secondary_final"):
        print(f"\n--- Metric: {metric} ---")
        print("Arm geometric-mean NashConv (over range=2.0):")
        for s in STAGES:
            lv = summary["arm_levels"][metric][str(s)]
            print(
                f"  stages={s}: "
                + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS)
            )
        print("Paired geometric-mean ratios [95% t-CI] (wins/n):")
        for cname in ("pull_long", "pull_short", "credit_weak", "credit_strong", "both_vs_base"):
            parts = []
            for s in STAGES:
                r = summary["contrasts"][metric][str(s)][cname]
                parts.append(
                    f"S={s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] ({r['wins']}/{r['n']})"
                )
            print(f"  {cname:14s} | " + " | ".join(parts))
        print("Length interactions (S=8 / S=2, Welch 95% t-CI):")
        for cname, r in summary["interactions"][metric].items():
            print(
                f"  {cname:22s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(df={r['df_welch']:.1f}, p={r['p_welch']:.4g}; pooled [{r['pooled_ci_lo']:.3f}, {r['pooled_ci_hi']:.3f}])"
            )
    print("\n=== PRE-REGISTERED VERDICTS (primary_last20) ===")
    for k in ("L1", "L2", "L3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:18s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}]"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th14")
    args = ap.parse_args()

    manifest, per_game, contrasts_df, summary = load_and_summarize(args.manifest, args.runs)
    print_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Drop absolute local path column from committed CSV
        m_clean = manifest.drop(columns=[c for c in ("json_path",) if c in manifest.columns])
        m_clean.to_csv(out / f"{args.prefix}-games.csv", index=False)
        per_game.to_csv(out / f"{args.prefix}-per-game.csv", index=False)
        contrasts_df.to_csv(out / f"{args.prefix}-contrasts.csv", index=False)
        (out / f"{args.prefix}-summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"\nExported results to {out}/{args.prefix}-*.csv and {args.prefix}-summary.json")


if __name__ == "__main__":
    main()
