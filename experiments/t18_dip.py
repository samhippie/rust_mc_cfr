"""Topic 18, P5a: is the dip on leduc:bets=2-2 a mode of the map

    python experiments/t18_dip.py       from topic 10's windows on F: -> results/t18-dip-*.csv (.csv.gz)

The window: `lab cycle` on leduc:bets=2-2 under UNDO (pdcfr+/gainp:10:0.6/pace:0.1:undo + restarts, extrapolation,
/sparse), passes 10,001 to 10,400, unscaled and x1.0000000001 (F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bets*-10000-w400,
topic 10 follow-up 4). Per pass and infoset: strategy after the pass, last instantaneous regrets m, regret sums R, the
prediction's scale theta (gainp's), the pace product.

The map: `frozen_jacobian` at the equilibrium on the window's support nearest to the last pass's strategies, with
each infoset's median theta and median sum over the window ("median"), or those of the first pass ("first"). Its
eigenvectors v_k and left eigenvectors w_k (scipy's, scaled to w_k . v_k = 1). The state of a pass is (R, m) on the support, each
infoset's part times (map's sum / its sum at that pass).
A pair's contribution to 254's share p: 2 Re(c_k(t) l_k), c_k(t) = w_k . (state(t) - fixed point), l_k the pair's effect on
the strategy.
  now    c_k(t) read from the state of pass t
  first  c_k run from the window's first state alone by c -> lambda_k c + w_k . f
R^2 = 1 - Var(p - contribution) / Var(p) over the 400 passes.
The flat_ columns (added after seeing that 96% of p's variance is a slow drift): the same with a parabola fitted over the
window taken out of both sides.
The linear pass with each pass's own theta or sums or both ("varying_theta", "varying_S", "varying") from the first state;
with both at their medians ("constant") it gives the median map's course back.

Found while writing this, before any R^2 was read off a correct version: (1) the log's strategy for player 2 is the one it
played in the pass, not the one it holds after it, so both players' strategies are rebuilt from the state (R + theta m;
this reproduces the next pass's regrets to 1e-13); (2) the window's support holds no equilibrium (the game's has 4 to 9 more
actions a player), so the nearest point leaves regrets of up to 2.6e-6 on the support. They act as a constant push f on
the linear pass and are kept as one.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import eig  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
F10 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10")
WINDOWS = {"1": "bets-10000-w400", "1.0000000001": "bets-s-10000-w400"}
DIP = 254


def load(stem, k):
    """The engine and the window as arrays: passes x sequences (internal numbering), per player"""
    a = pd.read_csv(F10 / f"{stem}.csv", usecols=["step", "infoset", "action", "sigma", "instant", "regret"])
    i = pd.read_csv(F10 / f"{stem}.infosets.csv", usecols=["step", "infoset", "player", "scale", "pace"])
    eng = M.engine("leduc:bets=2-2", k)
    a["player"] = a.infoset.map(i.drop_duplicates("infoset").set_index("infoset").player)
    steps = np.array(sorted(a.step.unique()))
    w = {"steps": steps}
    for c in ("sigma", "instant", "regret"):
        w[c] = [np.zeros((len(steps), px.n)) for px in eng.px]
    for p in (0, 1):
        where = {key: int(eng.px[p].inv[s]) for key, s in eng.game.sf.seqs[p].items() if key is not None}
        y = a[a.player == p]
        col = np.array([where[(q, b)] for q, b in zip(y.infoset, y.action)])
        for c in ("sigma", "instant", "regret"):
            w[c][p][y.step.to_numpy() - steps[0], col] = y[c].to_numpy()
    for c in ("scale", "pace"):
        w[c] = []
        for p in (0, 1):
            ids = {v: j for j, v in enumerate(Q.infoset_ids(eng, p))}
            y = i[i.player == p]
            v = np.ones((len(steps), len(ids)))
            v[y.step.to_numpy() - steps[0], [ids[q] for q in y.infoset]] = y[c].to_numpy()
            w[c].append(v)
    return eng, w


def one(k, stem):
    eng, w = load(stem, k)
    px, n = eng.px, len(w["steps"])
    ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
    ths_t = [np.stack([np.concatenate([[0.0], w["scale"][p][t][px[p].seq_inf[1:]]]) for t in range(n)]) for p in (0, 1)]
    w["sigma"] = [np.stack([px[p].match(w["regret"][p][t] + ths_t[p][t] * w["instant"][p][t]) for t in range(n)]) for p in (0, 1)]
    check = max(np.abs(px[0].regrets(w["sigma"][0][t], eng.gradient(0, px[1].plan(w["sigma"][1][t])))[0] - w["instant"][0][t + 1]).max() for t in range(n - 1))
    on_t = [M.support(eng, [w["sigma"][p][t] for p in (0, 1)]) for t in range(n)]
    on = on_t[-1]
    changes = sum(not all(np.array_equal(a, b) for a, b in zip(o, on)) for o in on_t)
    idx = [np.flatnonzero(o) for o in on]
    inf = [px[p].seq_inf[idx[p]] for p in (0, 1)]
    S_t = [np.stack([px[p].positive_sum(w["regret"][p][t]) for t in range(n)]) for p in (0, 1)]
    kd = int(np.flatnonzero(ids[0] == DIP)[0])
    jd = int(px[0].starts[kd])                      # 254's first action
    i_d = int(np.flatnonzero(idx[0] == jd)[0])
    share = w["sigma"][0][:, jd]
    # the recorded pass against the engine's: the sums' jumps (pace), and the strategy from the state
    on_inf = [np.unique(q) for q in inf]
    moved = []
    for p in (0, 1):
        d = np.array([np.maximum(w["regret"][p][t - 1] * t03.d(w["steps"][t] - 1) + w["instant"][p][t], 0.0) for t in range(1, n)])
        S_exp = np.stack([px[p].positive_sum(v) for v in d])
        for q in on_inf[p]:
            f = np.divide(S_t[p][1:, q], S_exp[:, q], out=np.ones(n - 1), where=S_exp[:, q] > 0)
            hit = np.abs(f - 1) > 1e-9
            if hit.any():
                moved.append({"copy": k, "infoset": f"P{p + 1}I{ids[p][q]}", "passes": int(hit.sum()), "product": float(np.prod(f[hit])),
                              "S_first": S_t[p][0, q], "S_last": S_t[p][-1, q]})
    # the fixed point: the equilibrium on the support nearest to the last strategies
    last = [w["sigma"][p][-1] for p in (0, 1)]
    L = M.Local(eng, on, last, [S_t[p][-1] for p in (0, 1)])
    s_eq, dist = L.equilibrium()
    x_eq = [px[p].plan(np.where(on[p], s_eq[p], 0.0)) for p in (0, 1)]
    nc_eq = eng.nash_conv(x_eq) / eng.range
    push = [px[p].regrets(np.where(on[p], s_eq[p], 0.0), eng.gradient(p, x_eq[1 - p]))[0][idx[p]] for p in (0, 1)]
    rows, pairs, series = [], [], []
    n0, n1 = len(idx[0]), len(idx[1])
    var = np.var(share)
    T3 = np.vander(np.linspace(-1, 1, n), 3)          # constant, line and parabola: the drift under the swing

    def coords(t, S):
        out = []
        for p in (0, 1):
            f = np.divide(S[p], S_t[p][t], out=np.ones(len(S[p])), where=S_t[p][t] > 0)[inf[p]]
            out += [w["regret"][p][t][idx[p]] * f, w["instant"][p][t][idx[p]] * f]
        return np.concatenate(out)

    flat = lambda y: y - T3 @ np.linalg.lstsq(T3, y, rcond=None)[0]
    for label in ("median", "first"):
        if label == "median":
            th = [np.median(w["scale"][p], axis=0) for p in (0, 1)]
            S = [np.median(S_t[p], axis=0) for p in (0, 1)]
        else:
            th, S = [w["scale"][p][0] for p in (0, 1)], [S_t[p][0] for p in (0, 1)]
        ths = [np.concatenate([[0.0], th[p][px[p].seq_inf[1:]]]) for p in (0, 1)]
        J, D, _, _ = M.frozen_jacobian(eng, s_eq, S, on, ths)
        # left and right eigenvectors, each pair scaled to w.v = 1 (a simple eigenvalue needs no inverse of V, which is
        # singular here: the repeated 0s and 1s share eigenvectors)
        ev, WL, V = eig(J, left=True, right=True)
        W = WL.conj().T
        W = W / np.einsum("ij,ji->i", W, V)[:, None]
        base = np.concatenate([(s_eq[0] * S[0][px[0].seq_inf])[idx[0]], np.zeros(n0), (s_eq[1] * S[1][px[1].seq_inf])[idx[1]], np.zeros(n1)])
        X = np.stack([coords(t, S) for t in range(n)]) - base
        C = X @ W.T                                   # passes x modes
        # the effect of a state on 254's share: D (R + theta m), row of the first action
        row = np.concatenate([D[0][i_d], D[0][i_d] * ths[0][idx[0]], np.zeros(2 * n1)])
        ell = row @ V
        full = X @ row
        eps = 1e-9
        pr = np.flatnonzero(ev.imag > eps)
        period = 2 * np.pi / np.angle(ev[pr])
        now = 2 * np.real(C[:, pr] * ell[pr])
        # the push in one pass, from the fixed point: r_0 = push_0 moves z_0 and through it r_1
        z = push[0] * (1 + ths[0][idx[0]])
        _, _, _, G = M.frozen_jacobian(eng, s_eq, S, on)
        r1 = push[1] + G[1][0] @ z
        force = np.concatenate([push[0], push[0], r1, r1])
        rest = (W[pr] @ force) / (1 - ev[pr])          # where the push alone would hold each pair
        lam_t = np.exp(np.log(ev[pr])[None, :] * np.arange(n)[:, None])
        first = 2 * np.real((lam_t * (C[0, pr] - rest) + rest) * ell[pr])
        r2_now = 1 - np.var(share[:, None] - now, axis=0) / var
        fs, vs = flat(share), np.var(flat(share))
        r2_flat = 1 - np.var(fs[:, None] - flat(now), axis=0) / vs
        r2_flat_first = 1 - np.var(fs[:, None] - flat(first), axis=0) / vs
        r2_first = 1 - np.var(share[:, None] - first, axis=0) / var
        ds = [np.hstack([D[0], D[0] * ths[0][idx[0]], np.zeros((n0, 2 * n1))]) @ V[:, pr], np.hstack([np.zeros((n1, 2 * n0)), D[1], D[1] * ths[1][idx[1]]]) @ V[:, pr]]
        names = np.array([f"P{p + 1}I{ids[p][q]}" for p in (0, 1) for q in on_inf[p]])
        wt = np.concatenate([np.stack([(np.abs(ds[p][inf[p] == q]) ** 2).sum(axis=0) for q in on_inf[p]]) for p in (0, 1)])
        wt = wt / wt.sum(axis=0)
        tops = [" ".join(f"{names[i]}:{wt[i, j]:.2f}" for i in np.argsort(-wt[:, j])[:4]) for j in range(len(pr))]
        for j, q in enumerate(pr):
            pairs.append({"copy": k, "map": label, "weights": tops[j], "period": period[j], "modulus": abs(ev[q]), "r2_now": r2_now[j], "r2_first": r2_first[j],
                          "r2_flat_now": r2_flat[j], "r2_flat_first": r2_flat_first[j],
                          "swing": float(np.ptp(now[:, j]))})
        band = (period >= 45) & (period <= 75)
        # the whole linear map from the first state
        Jt, state, lin = J, X[0].copy(), []
        for t in range(n):
            lin.append(row @ state)
            state = Jt @ state + force
        lin = np.array(lin)
        near1 = np.abs(ev - 1) < 1e-9
        best, bb = int(np.argmax(r2_now)), np.flatnonzero(band)
        rows.append({"copy": k, "map": label, "support_p1": n0, "support_p2": n1, "support_changes": changes, "nc_first": eng.nash_conv([px[p].plan(w["sigma"][p][0]) for p in (0, 1)]) / eng.range,
                     "nc_last": eng.nash_conv([px[p].plan(last[p]) for p in (0, 1)]) / eng.range, "nc_equilibrium": nc_eq, "distance": dist,
                     "share_equilibrium": s_eq[0][jd], "share_low": share.min(), "share_high": share.max(), "theta_254": th[0][kd], "S_254": S[0][kd],
                     "theta_254_low": w["scale"][0][:, kd].min(), "theta_254_high": w["scale"][0][:, kd].max(),
                     "modes": len(ev), "at_1": int(near1.sum()), "log_check": check, "push_max": max(np.abs(q).max() for q in push), "modulus_max_not_1": float(np.abs(ev[~near1]).max()),
                     "real_at_or_below_-1": int(((np.abs(ev.imag) < eps) & (ev.real <= -1)).sum()),
                     "pairs": len(pr), "pairs_45_75": int(band.sum()),
                     "best_pair_period": period[best], "best_pair_modulus": abs(ev[pr[best]]), "best_pair_r2_now": r2_now[best],
                     "best_45_75_r2_now": r2_now[bb].max() if len(bb) else np.nan, "best_45_75_period": period[bb[np.argmax(r2_now[bb])]] if len(bb) else np.nan,
                     "best_45_75_r2_first": r2_first[bb].max() if len(bb) else np.nan, "best_any_r2_first": r2_first.max(),
                     "sum_45_75_r2_now": 1 - np.var(share - now[:, band].sum(axis=1)) / var,
                     "best_flat_now": r2_flat.max(), "best_flat_period": period[int(np.argmax(r2_flat))], "best_flat_modulus": abs(ev[pr[int(np.argmax(r2_flat))]]),
                     "second_flat_now": np.sort(r2_flat)[-2], "best_45_75_flat_now": r2_flat[bb].max() if len(bb) else np.nan,
                     "best_45_75_flat_first": r2_flat_first[bb].max() if len(bb) else np.nan, "best_45_75_modulus": abs(ev[pr[bb[np.argmax(r2_flat[bb])]]]) if len(bb) else np.nan,
                     "drift_share_of_variance": 1 - vs / var, "whole_map_flat_r2": 1 - np.var(fs - flat(lin)) / vs,
                     "linearised_share_r2": 1 - np.var(share - full) / var, "whole_map_first_r2": 1 - np.var(share - lin) / var})
        series.append(pd.DataFrame({"copy": k, "map": label, "pass": w["steps"], "share": share, "linearised": s_eq[0][jd] + full, "whole_map": s_eq[0][jd] + lin,
                                    "best_pair": now[:, best], "best_45_75": now[:, bb[np.argmax(r2_now[bb])]] if len(bb) else np.nan}))
    # the linear pass with every pass's own theta and sums; with both held at their medians it must give `whole_map` back
    _, _, _, G = M.frozen_jacobian(eng, s_eq, [np.ones(len(ids[p])) for p in (0, 1)], on)        # gains at S = 1; divide by S_t
    med_th = [np.repeat(np.concatenate([[0.0], np.median(w["scale"][p], axis=0)[px[p].seq_inf[1:]]])[None], n, axis=0) for p in (0, 1)]
    med_S = [np.repeat(np.median(S_t[p], axis=0)[None], n, axis=0) for p in (0, 1)]

    def linear_pass(th, S):
        inv = [np.divide(1.0, S[p][:, inf[p]], out=np.zeros((n, len(idx[p]))), where=S[p][:, inf[p]] > 0) for p in (0, 1)]
        th = [th[p][:, idx[p]] for p in (0, 1)]
        # deviations over the sum, which a rescaling of the sum leaves alone: u = (R - s_eq S) / S, v = m / S
        u = [w["regret"][p][0][idx[p]] * np.divide(1.0, S_t[p][0][inf[p]], out=np.zeros(len(idx[p])), where=S_t[p][0][inf[p]] > 0) - s_eq[p][idx[p]] for p in (0, 1)]
        v = [w["instant"][p][0][idx[p]] * np.divide(1.0, S_t[p][0][inf[p]], out=np.zeros(len(idx[p])), where=S_t[p][0][inf[p]] > 0) for p in (0, 1)]
        same, out = inf[0] == kd, []
        for t in range(n):
            z = (u[0] + th[0][t] * v[0]) * same
            out.append(z[i_d] - s_eq[0][jd] * z.sum())
            if t == n - 1:
                break
            r0 = (push[0] + G[0][0] @ (u[0] + th[0][t] * v[0]) + G[0][1] @ (u[1] + th[1][t] * v[1]))
            u[0], v[0] = u[0] + r0 * inv[0][t + 1], r0 * inv[0][t + 1]
            r1 = push[1] + G[1][1] @ (u[1] + th[1][t] * v[1]) + G[1][0] @ (u[0] + th[0][t + 1] * v[0])
            u[1], v[1] = u[1] + r1 * inv[1][t + 1], r1 * inv[1][t + 1]
        return np.array(out)

    runs = {"varying": (ths_t, S_t), "varying_theta": (ths_t, med_S), "varying_S": (med_th, S_t), "constant": (med_th, med_S)}
    runs = {name: linear_pass(*a) for name, a in runs.items()}
    for r in rows:
        for name, y in runs.items():
            r[f"{name}_r2"] = 1 - np.var(share - y) / var
            r[f"{name}_flat_r2"] = 1 - np.var(flat(share) - flat(y)) / np.var(flat(share))
    for s in series:
        for name, y in runs.items():
            s[name] = s_eq[0][jd] + y
    return rows, pairs, series, moved


if __name__ == "__main__":
    t03.lower_priority()
    R, P, S, V = [], [], [], []
    for k, stem in WINDOWS.items():
        a, b, c, d = one(k, stem)
        R, P, S, V = R + a, P + b, S + c, V + d
    Q.write("t18-dip", R)
    Q.write("t18-dip-pairs", P, "%.8g")
    Q.write("t18-dip-series", pd.concat(S), "%.8g")
    Q.write("t18-dip-sums", V)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(R).T.to_string())
    print(pd.DataFrame(V).to_string())
