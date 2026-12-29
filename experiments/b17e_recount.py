"""Independent recount of Batch 17E from saved .npy solved strategies."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b17e")
T81_DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t81")


def exact_perfect_independent(game_json: Path, pol: np.ndarray) -> float:
    g = json.loads(game_json.read_text("utf8"))
    n, A = len(g["player"]), g["actions"]
    N = n * A
    ok = np.zeros((n, A), bool)
    for i, mv in enumerate(g["legal"]):
        ok[i, mv] = True
    v = np.array(g["value"], float)
    v = v * (2.0 / np.ptp(v))
    c = np.array(g["chance"], float)
    E = len(v)
    D = max(len(o[p]) for o in g["own"] for p in (0, 1))
    S = np.full((2, E, D + 1), N, int)
    for e, o in enumerate(g["own"]):
        for p in (0, 1):
            S[p, e, :len(o[p])] = o[p]
    P = np.append(np.where(ok, pol, 0.0).ravel(), 1.0)[S]
    tot = 0.0
    for p in (0, 1):
        got = np.zeros(N + 1)
        last = S[p, np.arange(E), D - 1]
        np.add.at(got, last, (1 - 2 * p) * c * v * P[1 - p].prod(1))
        for k in range(D - 1, -1, -1):
            places, first = np.unique(S[p, :, k] // A, return_index=True)
            before = S[p, first, k - 1] if k else np.full(len(first), N)
            top = np.where(ok[places], got[places[:, None] * A + np.arange(A)], -np.inf).max(1)
            np.add.at(got, before, top)
        tot += got[-1]
    return float(tot / 2.0)


def main():
    data = json.loads((OUT / "results.json").read_text("utf8"))
    max_err = 0.0
    configs = ["K1_exact", "K5_foe_exact", "K5_both_exact", "K1_learned", "K5_foe_learned", "K5_both_learned"]
    for row in data:
        gj = T81_DATA / "games" / f"goofspiel_4_info_winners_noise_0.2_{row['seed']}.json"
        for cname in configs:
            pol = np.load(OUT / "plays" / f"{row['seed']}-{row['arm']}-s{row['net_seed']}-{cname}.npy")
            e = exact_perfect_independent(gj, pol)
            diff = abs(e - row["scores"][cname]["err"])
            max_err = max(max_err, diff)
            assert diff < 1e-12, (row["seed"], row["arm"], cname, diff)
    print(f"RECOUNT OK: {len(data) * len(configs)} strategies verified, max_err={max_err:.2e}")

    for arm in ("P", "S2"):
        sub = [r for r in data if r["arm"] == arm]
        print(f"\nGroup {arm} (n={len(sub)}):")
        for c in configs:
            rs = [r["scores"][c]["ratio"] for r in sub]
            gm = math.exp(float(np.mean(np.log(rs))))
            harm = sum(x > 1.25 for x in rs)
            print(f"  {c:16s} geom_ratio={gm:.3f}  harm(>1.25)={harm}/{len(sub)}  range=[{min(rs):.3f}, {max(rs):.3f}]")
        for kind in ("exact", "learned"):
            k5 = [r["scores"][f"K5_both_{kind}"]["ratio"] for r in sub]
            k1 = [r["scores"][f"K1_{kind}"]["ratio"] for r in sub]
            rel = math.exp(float(np.mean(np.log(np.array(k5) / np.array(k1)))))
            print(f"  K5_both / K1 ({kind}): {rel:.3f}")


if __name__ == "__main__":
    main()
