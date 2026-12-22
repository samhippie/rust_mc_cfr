"""Topic 18's theory, checked against eigenvalues of the exact derivative

    python experiments/t18_theory.py    -> results/t18-theory.csv (.csv.gz); needs t18_runs.py p1 (its saved states)

At the equilibria the P1 runs end at on five duels, with the regret sums replaced by random ones (each infoset's
own sum times exp(N(0,1)), 5 draws, then all scaled so that the largest singular value h_max is 0.5; sums an equilibrium
does not fix):
  common   one theta for all infosets, 0, 0.3, 0.5 or 1: largest distance between the derivative's spectrum and the closed
           form's (1s for the neutral part, 0s, and the roots of l(l-1)^2 + h^2 (l + theta (l-1))^2 = 0 for each h)
  mixed    each infoset its own theta, uniform in [0,1], or 0 on a random half and 1 on the rest: 1 - |l| of the slowest modes
           (h below 0.1) against the first-order law h^2 (u.Theta_0 u + v.Theta_1 v) / 2, and against h^2 with their mean theta
  edge     where the smallest real root reaches -1: h_max scaled to 2/(1+2 theta), theta common; the root there
"""

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402

GAMES = ["duel:seed=9", "duel:seed=56", "duel:seed=64", "duel:seed=10", "duel:seed=55"]


def main():
    M.t03.lower_priority()
    rng = np.random.default_rng(18)
    rows = []
    for g in GAMES:
        eng = M.engine(g)
        R, m = pickle.load(open(Q.part("p1", g, "1"), "rb"))["stateT"][-2:]
        F = M.fixed_point(eng, R, m)
        for draw in range(5):
            S = [F.S[p] * np.exp(rng.standard_normal(len(F.S[p]))) for p in (0, 1)]
            h0 = M.Local(eng, F.on, F.s, S).svd()[0]

            def at(hmax):
                return [s * h0 / hmax for s in S]
            for th in (0.0, 0.3, 0.5, 1.0):
                L = M.Local(eng, F.on, F.s, at(0.5), th)
                h = L.svd()
                J, _, _, G = M.frozen_jacobian(eng, F.s, at(0.5), F.on, (th, th))
                ev = np.linalg.eigvals(J)
                rows.append({"game": g, "draw": draw, "kind": "common", "theta": th, "modes": len(h), "h_max": h[0], "h_min": h[-1],
                             "spectrum_distance": M.match_spectra(ev, M.predicted_spectrum(h, L.N, th)),
                             "own_terms": float(max(np.abs(G[0][0]).max(), np.abs(G[1][1]).max()) / np.abs(G[0][1]).max())})
                edge = 2 / (1 + 2 * th)
                ev = np.linalg.eigvals(M.frozen_jacobian(eng, F.s, at(edge), F.on, (th, th))[0])
                rows.append({"game": g, "draw": draw, "kind": "edge", "theta": th, "modes": len(h), "h_max": edge,
                             "smallest_real": float(ev.real.min())})
            L = M.Local(eng, F.on, F.s, at(0.5))
            h = L.svd()
            for kind in ("uniform", "half"):
                k = [len(x) for x in F.S]
                th = [rng.uniform(size=n) if kind == "uniform" else (rng.uniform(size=n) < 0.5).astype(float) for n in k]
                full = [np.concatenate([[0.0], th[p][eng.px[p].seq_inf[1:]]]) for p in (0, 1)]
                ev = np.linalg.eigvals(M.frozen_jacobian(eng, F.s, at(0.5), F.on, full)[0])
                pos = ev[ev.imag > 1e-7]
                for j in np.flatnonzero(h < 0.1):
                    near = [abs(h[i] - h[j]) for i in range(len(h)) if i != j]
                    q = pos[np.argmin(np.abs(np.angle(pos) - h[j]))]
                    t0, t1 = full[0][L.idx[0]], full[1][L.idx[1]]
                    law = h[j] ** 2 * ((L.U[:, j] ** 2) @ t0 + (L.Vt[j] ** 2) @ t1) / 2
                    rows.append({"game": g, "draw": draw, "kind": "mixed-" + kind, "theta": np.nan, "modes": len(h), "h_max": h[0], "h": h[j],
                                 "gap": min(near) if near else np.nan, "decay": 1 - abs(q), "law": law, "mean_theta_law": h[j] ** 2 * (t0.mean() + t1.mean()) / 2})
    Q.write("t18-theory", rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d[d.kind == "common"].groupby("theta").agg(worst=("spectrum_distance", "max"), own=("own_terms", "max"), n=("draw", "size")).to_string())
    print(d[d.kind == "edge"].groupby("theta").smallest_real.agg(["min", "max"]).to_string())
    x = d[d.kind.str.startswith("mixed")].copy()
    x["err"], x["err_mean"] = x.law / x.decay - 1, x.mean_theta_law / x.decay - 1
    print(x.groupby(["kind", "game"]).agg(n=("h", "size"), h=("h", "median"), err_med=("err", lambda v: v.abs().median()), err_max=("err", lambda v: v.abs().max()),
                                         mean_med=("err_mean", lambda v: v.abs().median())).to_string())


if __name__ == "__main__":
    main()
