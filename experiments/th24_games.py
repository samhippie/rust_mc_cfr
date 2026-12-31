"""Topic T24: Weak & zero magnetic pull (alpha in {0.0, 0.045}) on genuine full multi-branching
2-stage simultaneous high-action games (stages = 2, actions = 5, types = 2, NI = 104, L = 2,500).

Reuses th22_games's exact game generator, LP screener, and strategy/plan mappers with zero edits,
and adds:
  - Generalized exact weighted Kuhn mixture helper kuhn_weighted_mix_plans(g_th, sigmas_list, weights)
    supporting BOTH uniform weights (1/4, 1/4, 1/4, 1/4) and linear recency weights (1, 2, 3, 4)/10.
  - Strict TB8/TB9 dedup discipline: main build loads BOTH trial_manifest.json AND
    code/rust_mc_cfr-lab/results/th22-games.csv (checking BOTH seed collisions and exact WL
    (num_key, col_sig) hashes!) before scanning 997,000-997,799 for n = 8 fresh games.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th24_games.py trial [--out F:/claude-hdd-scratch/theory/T24/trial]
    python th24_games.py build [--out F:/claude-hdd-scratch/theory/T24/games]
                               [--trial-manifest F:/claude-hdd-scratch/theory/T24/trial_manifest.json]
                               [--th22-games code/rust_mc_cfr-lab/results/th22-games.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th22_games as G22  # noqa: E402

# Re-export exact T22 game-family constants & helpers
STAGES = G22.STAGES
ACTIONS = G22.ACTIONS
K_TYPES = G22.K_TYPES
N_TEST_GAMES = G22.N_TEST_GAMES

EXPECTED_NI = G22.EXPECTED_NI
EXPECTED_SEQ_PER_SIDE = G22.EXPECTED_SEQ_PER_SIDE
EXPECTED_L = G22.EXPECTED_L
EXPECTED_NODES = G22.EXPECTED_NODES

# Pre-registered T24 seed blocks (reserved in topics/theory/used-games.md)
TEST_SEED_START = 997000
TEST_SEED_MAX = 997799
TRIAL_SEED_START = 997900
TRIAL_SEED_MAX = 997999
MAX_TRIED = 800

HOME = Path("F:/claude-hdd-scratch/theory/T24")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"
DEFAULT_TH22_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th22-games.csv"

UNIFORM_MIX_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
RECENCY_MIX_WEIGHTS = (0.1, 0.2, 0.3, 0.4)

build_t29_dict = G22.build_t29_dict
build_th_game = G22.build_th_game
map_th_sigma_to_t29 = G22.map_th_sigma_to_t29
map_t29_to_th_sigma = G22.map_t29_to_th_sigma
dropped_metrics = G22.dropped_metrics
analyze_game = G22.analyze_game
passes_screen = G22.passes_screen


def kuhn_weighted_mix_plans(g_th, sigmas_list, weights):
    """Exact Kuhn weighted mixture realization plan x_w = sum_k w_k * x(sigma_k) in th_games.

    Returns (x_clean, sigma_mix) where sigma_mix = g_th.strategies(x_w) and x_clean = g_th.plans(sigma_mix),
    verifying exact Kuhn projection and round-trip <= 1e-12.
    """
    import numpy as np

    if not sigmas_list:
        raise ValueError("sigmas_list must be non-empty")
    if len(sigmas_list) != len(weights):
        raise ValueError(f"sigmas_list len {len(sigmas_list)} != weights len {len(weights)}")
    w_arr = [float(w) for w in weights]
    if any(w < 0.0 for w in w_arr):
        raise ValueError(f"weights must be non-negative, got {w_arr}")
    if abs(sum(w_arr) - 1.0) > 1e-12:
        raise ValueError(f"weights must sum to 1.0, got {sum(w_arr):.15f}")

    max_row_drift = 0.0
    for sig in sigmas_list:
        for p, side in enumerate(g_th.side):
            drift = float(np.max(np.abs(side.sums(sig[p]) - 1.0)))
            if drift > max_row_drift:
                max_row_drift = drift
    if max_row_drift > 1e-5:
        raise AssertionError(f"Input strategy row sum drift too large: {max_row_drift:.3e}")

    plans_list = [g_th.plans(sig) for sig in sigmas_list]
    x_mix = [
        sum(w * pl[p] for w, pl in zip(w_arr, plans_list))
        for p in (0, 1)
    ]
    sigma_mix = g_th.strategies(x_mix)
    x_clean = g_th.plans(sigma_mix)
    tol = max(1e-12, 10.0 * max_row_drift)
    for p in (0, 1):
        err = float(np.max(np.abs(x_clean[p] - x_mix[p])))
        if err > tol:
            raise AssertionError(f"Kuhn weighted plan projection error {err:.3e} > {tol:.3e} on player {p}")
        err_rt = float(np.max(np.abs(g_th.plans(g_th.strategies(x_clean))[p] - x_clean[p])))
        if err_rt > 1e-12:
            raise AssertionError(f"Kuhn weighted plan round-trip error {err_rt:.3e} > 1e-12 on player {p}")
    return x_clean, sigma_mix


def kuhn_mix_plans(g_th, sigmas_list):
    """Exact uniform Kuhn mixture realization plan."""
    w = [1.0 / len(sigmas_list)] * len(sigmas_list)
    return kuhn_weighted_mix_plans(g_th, sigmas_list, w)


def kuhn_recency_mix_plans(g_th, sigmas_list):
    """Exact linear recency-weighted Kuhn mixture (weights 1:2:3:4 / 10 for K = 4)."""
    k = len(sigmas_list)
    denom = k * (k + 1) / 2.0
    w = [(i + 1) / denom for i in range(k)]
    return kuhn_weighted_mix_plans(g_th, sigmas_list, w)


def load_dedup_filter(
    manifest_paths: list[Path] | None = None,
    csv_paths: list[Path] | None = None,
) -> tuple[set[tuple[str, str]], set[int]]:
    """Load (num_key, col_sig) WL signatures AND seeds from JSON manifests and CSV game tables.

    For CSV files like results/th22-games.csv that omit num_key/col_sig, deterministically
    rebuilds each game from its seed to compute its exact WL signature (num_key, col_sig).
    """
    import th10_games as T10G

    sigs: set[tuple[str, str]] = set()
    seeds: set[int] = set()

    for mp in manifest_paths or []:
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        for rec in data.get("manifest", []):
            if "seed" in rec and rec["seed"] != "":
                seeds.add(int(rec["seed"]))
            nk = rec.get("num_key", "")
            cs = rec.get("col_sig", "")
            if nk and cs:
                sigs.add((nk, cs))
            elif "seed" in rec and rec["seed"] != "":
                nk2, cs2 = T10G.game_signature(build_th_game(int(rec["seed"])))
                sigs.add((nk2, cs2))

    for cp in csv_paths or []:
        with open(cp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s_val = int(row["seed"])
                seeds.add(s_val)
                nk = row.get("num_key", "")
                cs = row.get("col_sig", "")
                if nk and cs:
                    sigs.add((nk, cs))
                else:
                    nk2, cs2 = T10G.game_signature(build_th_game(s_val))
                    sigs.add((nk2, cs2))

    return sigs, seeds


def select_and_export(
    out_dir: str | Path,
    seed_start: int,
    seed_max: int,
    count: int,
    manifest_json_path: str | Path,
    dedup_manifests: list[Path] | None = None,
    dedup_csvs: list[Path] | None = None,
) -> tuple[list[dict], dict]:
    """Deterministically scan seeds in [seed_start, seed_max], enforce seed + WL dedup, export JSON + CSV + JSON manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mjson = Path(manifest_json_path)
    mjson.parent.mkdir(parents=True, exist_ok=True)

    dedup_manifests = list(dedup_manifests or [])
    dedup_csvs = list(dedup_csvs or [])
    seen_sigs, seen_seeds = load_dedup_filter(dedup_manifests, dedup_csvs)
    initial_dedup_sigs = len(seen_sigs)
    initial_dedup_seeds = len(seen_seeds)

    rows = []
    seed = int(seed_start)
    found = 0
    tried = 0
    dup_skipped = 0
    screen_skipped = 0

    while found < count:
        if seed > seed_max or tried >= MAX_TRIED:
            raise RuntimeError(
                f"Could not find {count} passing T24 games in [{seed_start}, {seed_max}] "
                f"(tried={tried}, found={found}, dup_skipped={dup_skipped}, screen_skipped={screen_skipped})"
            )

        if seed in seen_seeds:
            tried += 1
            dup_skipped += 1
            print(f"[DUP ] seed={seed}: seed collides with dedup set", flush=True)
            seed += 1
            continue

        meta = analyze_game(seed)
        tried += 1
        assert meta["nodes"] == EXPECTED_NODES, f"unexpected nodes={meta['nodes']}"
        assert meta["NI"] == EXPECTED_NI, f"unexpected NI={meta['NI']}"
        assert meta["seq0"] == EXPECTED_SEQ_PER_SIDE and meta["seq1"] == EXPECTED_SEQ_PER_SIDE
        assert meta["L"] == EXPECTED_L, f"unexpected L={meta['L']}"

        sig_pair = (meta["num_key"], meta["col_sig"])
        if sig_pair in seen_sigs:
            dup_skipped += 1
            print(f"[DUP ] {meta['game']}: WL signature collides with dedup set", flush=True)
            seed += 1
            continue

        if passes_screen(meta):
            seen_sigs.add(sig_pair)
            seen_seeds.add(seed)
            d = build_t29_dict(seed)
            json_path = out / f"{meta['game']}.json"
            json_path.write_text(json.dumps(d), encoding="utf-8")
            meta["json_path"] = str(json_path)
            rows.append(meta)
            found += 1
            print(
                f"[KEEP] {meta['game']}: NI={meta['NI']} seq={meta['seq0']} L={meta['L']} "
                f"rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"mixed={meta['mixed_infosets']}(s0={meta['mixed_s0']},s1={meta['mixed_s1']}) "
                f"lp_used={meta['lp_used_actions']}",
                flush=True,
            )
        else:
            screen_skipped += 1
            print(
                f"[SKIP] {meta['game']}: rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"mixed={meta['mixed_infosets']} lp_nc={meta['lp_nash_conv']:.2e}",
                flush=True,
            )
        seed += 1

    manifest_csv = out / "manifest.csv"
    fieldnames = [k for k in rows[0].keys() if k not in ("num_key", "col_sig")] + ["num_key", "col_sig"]
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    stats = dict(
        seed_start=int(seed_start),
        seed_max=int(seed_max),
        count=int(count),
        tried=int(tried),
        dup_skipped=int(dup_skipped),
        screen_skipped=int(screen_skipped),
        initial_dedup_signatures=int(initial_dedup_sigs),
        initial_dedup_seeds=int(initial_dedup_seeds),
        dedup_sources=[str(p) for p in dedup_manifests + dedup_csvs],
    )
    payload = dict(stats=stats, manifest=rows)
    mjson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(rows)} T24 games ({tried} tried, {dup_skipped} dup_skipped, "
        f"dedup_sigs={initial_dedup_sigs}, dedup_seeds={initial_dedup_seeds}) -> {manifest_csv} & {mjson}",
        flush=True,
    )
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    ap.add_argument("--th22-games", default=str(DEFAULT_TH22_GAMES_CSV))
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    th22_csv = Path(args.th22_games)
    if not th22_csv.exists():
        raise FileNotFoundError(
            f"T24 dedup discipline requires T22 games table: {th22_csv} not found!"
        )

    if args.mode == "trial":
        out = args.out or str(HOME / "trial")
        mjson = args.manifest_json or str(DEFAULT_TRIAL_MANIFEST)
        select_and_export(
            out,
            TRIAL_SEED_START,
            TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=mjson,
            dedup_manifests=[],
            dedup_csvs=[th22_csv],
        )
    else:
        trial_mp = Path(args.trial_manifest)
        if not trial_mp.exists():
            raise FileNotFoundError(
                f"TB8/TB9 dedup discipline requires trial manifest before main build: {trial_mp} not found! "
                "Run `th24_games.py trial` first."
            )
        out = args.out or str(HOME / "games")
        mjson = args.manifest_json or str(DEFAULT_MAIN_MANIFEST)
        select_and_export(
            out,
            TEST_SEED_START,
            TEST_SEED_MAX,
            count=N_TEST_GAMES,
            manifest_json_path=mjson,
            dedup_manifests=[trial_mp],
            dedup_csvs=[th22_csv],
        )


if __name__ == "__main__":
    main()
