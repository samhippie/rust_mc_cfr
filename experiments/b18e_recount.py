"""Independent recount for Batch 18E (EMA update cadence & matched-strength R-NaD)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b18e/results.json")
ARMS = ["rev_snap_100", "rev_ema_099", "rev_ema_0995", "rev_ema_iter", "rnad_matched", "rnad_weak"]


def geom_ratio_ci90(num: np.ndarray, den: np.ndarray):
    eps = 1e-12
    lr = np.log(np.maximum(num, eps)) - np.log(np.maximum(den, eps))
    m = float(lr.mean())
    se = float(lr.std(ddof=1) / math.sqrt(len(lr)))
    t90 = float(stats.t.ppf(0.95, df=len(lr) - 1))
    return math.exp(m), math.exp(m - t90 * se), math.exp(m + t90 * se)


def main():
    rows = json.loads(RES.read_text("utf8"))
    by_key = {(r["seed"], r["sigma"], r["draw"], r["arm"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    sigmas = sorted({r["sigma"] for r in rows})
    draws = sorted({r["draw"] for r in rows})
    print(f"Loaded {len(rows)} rows ({len(seeds)} seeds x {len(sigmas)} sigmas x {len(draws)} draws x {len(ARMS)} arms)")

    for sig in sigmas:
        print(f"\n=== sigma = {sig} (per-game geometric mean over 5 draws; n={len(seeds)} games) ===")
        base_g = np.array([np.exp(np.mean([np.log(max(by_key[(s, sig, d, "rev_snap_100")]["nc_ema"], 1e-12)) for d in draws])) for s in seeds])
        rnad_m_g = np.array([np.exp(np.mean([np.log(max(by_key[(s, sig, d, "rnad_matched")]["nc_ema"], 1e-12)) for d in draws])) for s in seeds])
        for arm in ARMS:
            vals = np.array([by_key[(s, sig, d, arm)]["nc_ema"] for s in seeds for d in draws])
            coll = np.mean([by_key[(s, sig, d, arm)]["collapsed"] for s in seeds for d in draws])
            g = np.array([np.exp(np.mean([np.log(max(by_key[(s, sig, d, arm)]["nc_ema"], 1e-12)) for d in draws])) for s in seeds])
            gm = float(np.exp(np.mean(np.log(np.maximum(g, 1e-12)))))
            rat, lo, hi = geom_ratio_ci90(g, base_g)
            extra = ""
            if arm == "rnad_weak":
                wr, wlo, whi = geom_ratio_ci90(g, rnad_m_g)
                extra = f" | vs rnad_matched: {wr:.3f}x [{wlo:.3f}, {whi:.3f}]"
            print(f"  {arm:14s}: gm_nc={gm:.5f}  ratio_vs_snap={rat:.3f}x [{lo:.3f}, {hi:.3f}]  collapse={coll:.3f}{extra}")


if __name__ == "__main__":
    main()
