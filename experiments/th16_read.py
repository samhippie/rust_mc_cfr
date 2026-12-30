"""Topic T16: Pre-registered reader and statistical analyzer for stages=8 horizon & share 2x2 runs.

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas).
Computes locked primary metrics:
  - w1000: geometric mean of t % 7 == 0 exact NashConv over t in {805, 812, ..., 994} (28 checkpoints)
  - w300:  geometric mean of t % 7 == 0 exact NashConv over t in {245, 252, ..., 294} (8 checkpoints)
averaged across the 2 training seeds per game in log space, with exact paired 95% t-CIs (df = 7)
across n = 8 fresh stages=8 games and pre-registered verdicts H1, H2, H3.

CLI:
    python th16_read.py --manifest F:/claude-hdd-scratch/theory/T16/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T16/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th16
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARMS = ("weak_s0", "strong_s0", "weak_s05", "strong_s05")
FLOOR = 1e-17
W300_CKPTS = tuple(t for t in range(1, 301) if t > 300 * 0.8 and t % 7 == 0)
W1000_CKPTS = tuple(t for t in range(1, 1001) if t > 1000 * 0.8 and t % 7 == 0)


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
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean_d) if mean_d != 0.0 else 0.0
        p_val = 0.0 if mean_d != 0.0 else 1.0
    return dict(
        n=n,
        df=df,
        t_crit=t_crit,
        t_stat=t_stat,
        log_mean=mean_d,
        log_sd=sd_d,
        log_se=se_d,
        ratio=math.exp(mean_d),
        ci_lo=lo,
        ci_hi=hi,
        wins=int(np.sum(d < 0.0)),
        p_two_sided=p_val,
    )


def verdict_h1(res):
    """H1: strong_s0 / weak_s0 at passes=1,000."""
    if res["ci_hi"] < 0.85:
        return "STRONG PULL HELPS"
    if res["ci_lo"] > 1.00:
        return "STILL HARMS"
    return "UNDECIDED"


def verdict_h2(res):
    """H2: within-trajectory copy-horizon interaction (strong_s05/weak_s05)_1000 / (strong_s05/weak_s05)_300."""
    if res["ci_hi"] < 0.85:
        return "CATCHES UP WITH COPIES"
    if res["ci_lo"] > 0.95:
        return "PERSISTS / WORSENS"
    return "UNDECIDED"


def verdict_h3(res):
    """H3: strong_s05 / strong_s0 at passes=1,000."""
    if res["ci_hi"] < 0.85:
        return "SHARE HELPS"
    if res["ci_lo"] > 1.15:
        return "SHARE HURTS / FLOOR"
    return "UNDECIDED"


def _aggregate_window(raw, t_set, col_prefix):
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(
            **{
                f"log_{col_prefix}": ("log_level", "mean"),
                f"n_{col_prefix}": ("t", "count"),
                f"spread_{col_prefix}": ("spread", "mean"),
                f"norm_bites_{col_prefix}": ("norm_bites", "mean"),
                f"moved20_{col_prefix}": ("moved20", "mean"),
            }
        )
    )
    if (per_seed[f"n_{col_prefix}"] != expected_n).any():
        bad = per_seed[per_seed[f"n_{col_prefix}"] != expected_n]
        raise ValueError(
            f"Window {col_prefix} expected {expected_n} checkpoints per (game,arm,seed), got mismatch:\n{bad.head()}"
        )
    return per_seed


def load_and_summarize(manifest_path, runs_dir):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)

    frames = []
    for r in manifest.itertuples():
        p = runs_path / f"{r.game}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing run CSV for {r.game}: {p}")
        frames.append(pd.read_csv(p))

    raw = pd.concat(frames, ignore_index=True)
    for col in ("level", "spread", "norm_bites", "moved20"):
        vals = raw[col].astype(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite values detected in column {col}")

    passes_vals = sorted(raw["passes"].unique().tolist())
    if passes_vals != [1000]:
        raise ValueError(f"Expected passes == 1000, got {passes_vals}")
    passes = int(passes_vals[0])

    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Expected lam == 0.95, got {lam_vals}")

    expected_games = set(manifest["game"])
    found_games = set(raw["game"])
    if expected_games != found_games:
        raise ValueError(f"Game mismatch: missing {expected_games - found_games}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    # Primary windows: w1000 (28 ckpts) and w300 (8 ckpts)
    ps_w1000 = _aggregate_window(raw, set(W1000_CKPTS), "w1000")
    ps_w300 = _aggregate_window(raw, set(W300_CKPTS), "w300")

    # Point diagnostics: t=1000 and t=300
    ps_t1000 = (
        raw[raw["t"] == 1000]
        .groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_t1000=("log_level", "mean"), cpu_s_arm=("cpu_s_arm", "first"))
    )
    ps_t300 = (
        raw[raw["t"] == 300]
        .groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_t300=("log_level", "mean"))
    )

    keys = ["game", "stages", "game_seed", "arm", "train_seed"]
    per_seed = (
        ps_w1000.merge(ps_w300, on=keys, how="inner")
        .merge(ps_t1000, on=keys, how="inner")
        .merge(ps_t300, on=keys, how="inner")
    )
    expected_rows = len(manifest) * len(ARMS) * raw["train_seed"].nunique()
    if len(per_seed) != expected_rows:
        raise ValueError(f"Incomplete per-seed grid: expected {expected_rows}, got {len(per_seed)}")

    # Geometric mean across training seeds (= arithmetic mean in log space)
    per_game = (
        per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            log_w1000=("log_w1000", "mean"),
            log_w300=("log_w300", "mean"),
            log_t1000=("log_t1000", "mean"),
            log_t300=("log_t300", "mean"),
            spread_w1000=("spread_w1000", "mean"),
            norm_bites_w1000=("norm_bites_w1000", "mean"),
            moved20_w1000=("moved20_w1000", "mean"),
            spread_w300=("spread_w300", "mean"),
            norm_bites_w300=("norm_bites_w300", "mean"),
            moved20_w300=("moved20_w300", "mean"),
            n_seeds=("train_seed", "nunique"),
            n_w1000=("n_w1000", "first"),
            n_w300=("n_w300", "first"),
            cpu_s_arm=("cpu_s_arm", "first"),
        )
    )
    for m in ("w1000", "w300", "t1000", "t300"):
        per_game[f"gm_{m}"] = np.exp(per_game[f"log_{m}"])

    # Sort deterministically by game_seed then arm order
    arm_rank = {a: i for i, a in enumerate(ARMS)}
    per_game["arm_rank"] = per_game["arm"].map(arm_rank)
    per_game = per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)

    # Trajectory diagnostic at every copy boundary t = 100, 200, ..., 1000
    epoch_df = (
        raw[raw["t"] % 100 == 0]
        .groupby(["game", "arm", "t"], as_index=False)
        .agg(log_level=("log_level", "mean"))
    )
    epoch_traj = {}
    for arm in ARMS:
        sub_a = epoch_df[epoch_df["arm"] == arm]
        epoch_traj[arm] = {
            str(int(t)): float(math.exp(g["log_level"].mean()))
            for t, g in sub_a.groupby("t")
        }

    # Build wide pivots ordered by game_seed
    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {}
    for m in ("w1000", "w300", "t1000", "t300"):
        piv[m] = per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]

    # Per-game ratio table for transparency
    per_game_ratios = []
    for g in game_order:
        w1 = piv["w1000"].loc[g]
        w3 = piv["w300"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                weak_s0_w1000=float(math.exp(w1["weak_s0"])),
                strong_s0_w1000=float(math.exp(w1["strong_s0"])),
                weak_s05_w1000=float(math.exp(w1["weak_s05"])),
                strong_s05_w1000=float(math.exp(w1["strong_s05"])),
                weak_s0_w300=float(math.exp(w3["weak_s0"])),
                strong_s0_w300=float(math.exp(w3["strong_s0"])),
                weak_s05_w300=float(math.exp(w3["weak_s05"])),
                strong_s05_w300=float(math.exp(w3["strong_s05"])),
                h1_pull_s0_w1000=float(math.exp(w1["strong_s0"] - w1["weak_s0"])),
                pull_s05_w1000=float(math.exp(w1["strong_s05"] - w1["weak_s05"])),
                pull_s05_w300=float(math.exp(w3["strong_s05"] - w3["weak_s05"])),
                h2_horizon_s05=float(
                    math.exp((w1["strong_s05"] - w1["weak_s05"]) - (w3["strong_s05"] - w3["weak_s05"]))
                ),
                h3_share_strong_w1000=float(math.exp(w1["strong_s05"] - w1["strong_s0"])),
                share_weak_w1000=float(math.exp(w1["weak_s05"] - w1["weak_s0"])),
            )
        )

    contrast_specs = [
        ("pull_s0", "strong_s0", "weak_s0"),
        ("pull_s05", "strong_s05", "weak_s05"),
        ("share_strong", "strong_s05", "strong_s0"),
        ("share_weak", "weak_s05", "weak_s0"),
        ("strong_s05_vs_weak_s0", "strong_s05", "weak_s0"),
        ("strong_s0_vs_weak_s05", "strong_s0", "weak_s05"),
    ]

    summary = dict(
        passes=passes,
        games_per_pass=int(raw["games_per_pass"].iloc[0]),
        lam=float(lam_vals[0]),
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        n_ckpts_w300=len(W300_CKPTS),
        n_ckpts_w1000=len(W1000_CKPTS),
        w300_ckpts=list(W300_CKPTS),
        w1000_ckpts=list(W1000_CKPTS),
        total_trainer_cpu_s=float(per_game["cpu_s_arm"].sum()),
        arm_levels={},
        diagnostics={},
        epoch_trajectory=epoch_traj,
        contrasts={},
        within_trajectory={},
        interactions={},
        per_game_ratios=per_game_ratios,
        verdicts={},
    )

    # Diagnostics per arm
    for win in ("w300", "w1000"):
        summary["diagnostics"][win] = {}
        for arm in ARMS:
            sub_a = per_game[per_game["arm"] == arm]
            summary["diagnostics"][win][arm] = dict(
                spread_mean=float(sub_a[f"spread_{win}"].mean()),
                norm_bites_mean=float(sub_a[f"norm_bites_{win}"].mean()),
                moved20_mean=float(sub_a[f"moved20_{win}"].mean()),
                moved20_min=float(sub_a[f"moved20_{win}"].min()),
                moved20_max=float(sub_a[f"moved20_{win}"].max()),
            )

    contrast_rows = []
    for m in ("w1000", "w300", "t1000", "t300"):
        sub = piv[m]
        summary["arm_levels"][m] = {arm: float(math.exp(sub[arm].mean())) for arm in ARMS}
        summary["contrasts"][m] = {}
        for cname, num, den in contrast_specs:
            res = paired_log_ratio_ci(sub[num].values, sub[den].values)
            summary["contrasts"][m][cname] = res
            contrast_rows.append(
                dict(
                    metric=m,
                    kind="paired",
                    contrast=cname,
                    num=num,
                    den=den,
                    **res,
                )
            )
        # 2x2 interaction (strong_s05/weak_s05) / (strong_s0/weak_s0)
        d_s05 = sub["strong_s05"].values - sub["weak_s05"].values
        d_s0 = sub["strong_s0"].values - sub["weak_s0"].values
        inter_2x2 = paired_log_ratio_ci(d_s05, d_s0)
        summary["interactions"][f"pull_x_share_{m}"] = inter_2x2
        contrast_rows.append(
            dict(
                metric=m,
                kind="interaction_2x2",
                contrast="pull_x_share",
                num="strong_s05/weak_s05",
                den="strong_s0/weak_s0",
                **inter_2x2,
            )
        )

    # Within-trajectory evolution w1000 / w300 (paired across the same 8 games, df = 7)
    for arm in ARMS:
        res = paired_log_ratio_ci(piv["w1000"][arm].values, piv["w300"][arm].values)
        summary["within_trajectory"][f"{arm}_1000_vs_300"] = res
        contrast_rows.append(
            dict(
                metric="w1000_vs_w300",
                kind="within_arm",
                contrast=f"{arm}_1000_vs_300",
                num=f"{arm}_w1000",
                den=f"{arm}_w300",
                **res,
            )
        )

    # Horizon interactions (ratio of paired ratios, w1000 vs w300, df = 7)
    for cname, num, den in (
        ("pull_s05_horizon", "strong_s05", "weak_s05"),
        ("pull_s0_horizon", "strong_s0", "weak_s0"),
        ("share_strong_horizon", "strong_s05", "strong_s0"),
        ("share_weak_horizon", "weak_s05", "weak_s0"),
    ):
        d1000 = piv["w1000"][num].values - piv["w1000"][den].values
        d300 = piv["w300"][num].values - piv["w300"][den].values
        res = paired_log_ratio_ci(d1000, d300)
        summary["interactions"][cname] = res
        contrast_rows.append(
            dict(
                metric="w1000_vs_w300",
                kind="horizon_interaction",
                contrast=cname,
                num=f"({num}/{den})_w1000",
                den=f"({num}/{den})_w300",
                **res,
            )
        )

    # Also point-checkpoint horizon diagnostic t=1000 vs t=300 for H2
    d_t1000 = piv["t1000"]["strong_s05"].values - piv["t1000"]["weak_s05"].values
    d_t300 = piv["t300"]["strong_s05"].values - piv["t300"]["weak_s05"].values
    summary["interactions"]["pull_s05_horizon_point"] = paired_log_ratio_ci(d_t1000, d_t300)

    # Pre-registered verdicts
    h1_res = summary["contrasts"]["w1000"]["pull_s0"]
    h2_res = summary["interactions"]["pull_s05_horizon"]
    h3_res = summary["contrasts"]["w1000"]["share_strong"]
    summary["verdicts"] = dict(
        H1=dict(
            verdict=verdict_h1(h1_res),
            contrast="strong_s0 / weak_s0 at w1000 (passes=1000)",
            **h1_res,
        ),
        H2=dict(
            verdict=verdict_h2(h2_res),
            contrast="(strong_s05 / weak_s05)_w1000 / (strong_s05 / weak_s05)_w300",
            **h2_res,
        ),
        H3=dict(
            verdict=verdict_h3(h3_res),
            contrast="strong_s05 / strong_s0 at w1000 (passes=1000)",
            **h3_res,
        ),
    )

    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary


def print_report(summary):
    print("=" * 84)
    print(
        f"T16 SUMMARY | stages=8 | passes={summary['passes']} games_per_pass={summary['games_per_pass']} "
        f"lam={summary['lam']} | n={summary['n_games']} seeds={summary['train_seeds']} | "
        f"ckpts: w300={summary['n_ckpts_w300']}, w1000={summary['n_ckpts_w1000']}"
    )
    print("=" * 84)

    for m in ("w300", "w1000", "t300", "t1000"):
        lv = summary["arm_levels"][m]
        print(f"\n--- Metric: {m} ---")
        print("  Arm GM NashConv: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
        for cname in ("pull_s0", "pull_s05", "share_strong", "share_weak"):
            r = summary["contrasts"][m][cname]
            print(
                f"  {cname:14s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, df={r['df']}, p={r['p_two_sided']:.4g})"
            )
        ix = summary["interactions"][f"pull_x_share_{m}"]
        print(
            f"  {'pull_x_share':14s}: {ix['ratio']:.3f} [{ix['ci_lo']:.3f}, {ix['ci_hi']:.3f}] "
            f"(df={ix['df']}, p={ix['p_two_sided']:.4g})"
        )

    print("\n--- Within-trajectory evolution (w1000 / w300, paired df=7) ---")
    for arm in ARMS:
        r = summary["within_trajectory"][f"{arm}_1000_vs_300"]
        print(
            f"  {arm:10s} 1000/300: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
            f"(improved {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
        )
    for cname in ("pull_s05_horizon", "pull_s0_horizon", "share_strong_horizon", "share_weak_horizon"):
        r = summary["interactions"][cname]
        print(
            f"  {cname:22s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
            f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
        )

    print("\n--- Diagnostics (mean across 8 games) ---")
    for win in ("w300", "w1000"):
        print(f"  Window {win}:")
        for arm in ARMS:
            d = summary["diagnostics"][win][arm]
            print(
                f"    {arm:10s}: spread={d['spread_mean']:.4f}  norm_bites={d['norm_bites_mean']:.4f}  "
                f"moved20={d['moved20_mean']:.4f} [{d['moved20_min']:.4f}, {d['moved20_max']:.4f}]"
            )

    print("\n=== PRE-REGISTERED VERDICTS (df = 7, paired 95% t-CI) ===")
    for k in ("H1", "H2", "H3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:24s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th16")
    args = ap.parse_args()

    manifest, per_game, contrasts_df, ratios_df, summary = load_and_summarize(args.manifest, args.runs)
    print_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        m_clean = manifest.drop(columns=[c for c in ("json_path",) if c in manifest.columns])
        m_clean.to_csv(out / f"{args.prefix}-games.csv", index=False)
        per_game.to_csv(out / f"{args.prefix}-per-game.csv", index=False)
        contrasts_df.to_csv(out / f"{args.prefix}-contrasts.csv", index=False)
        ratios_df.to_csv(out / f"{args.prefix}-ratios.csv", index=False)
        (out / f"{args.prefix}-summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"\nExported results to {out}/{args.prefix}-*.csv and {args.prefix}-summary.json")


if __name__ == "__main__":
    main()
