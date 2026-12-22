"""Topic 18, P5: is a period-2 cycle an eigenvalue at or below -1 of the map at the point the cycle surrounds

    python experiments/t18_cycles.py [JOBS]     -> results/t18-cycles.csv, t18-cycles-eigen.csv, t18-cycles-track.csv (.csv.gz)

The four games: topic 03's intervention games whose plateau is a cycle. The infoset recorded as cycling is
`last_infoset` of results/t03-runs.csv (the infoset of the last action to change). pdcfr+ (t18_map.Run), payoffs
times K = 1 and 1.0000000001.

cycle   the state at T = 17,783, the window of topic 03's P4 (results/t03-cycles.csv), where that infoset changes
        support every pass in all four games
after   the state at min(1.2 T_settle, T_conv), once nothing changes support any more (the null)

The point: the midpoint of the strategies after passes T and T + 1, on the union of their supports, with the mean of
their infoset sums. The derivative: `frozen_jacobian` there, a player's own terms kept (the regrets are not 0 at a
midpoint). An eigenvalue counts as "at or below -1" when it is real and at most -1. An eigenvector's weight at an
infoset: its share of the squared norm of the strategy part, ds = D (dR + dm), over both players' infosets. For the
measured cycle: the same share for the half difference of the two strategies.
Beside it the closed form (own terms left out): the singular values above 2/3 and where their vectors sit.

late    added after seeing `cycle` and `after`: the last window of results/t03-cycles.csv in which the recorded
        infoset still changes support, when most other cycles have ended
track   also added then: the closed form's largest singular value at midpoints along the run, 0.02 to 1.2 times
        T_settle, to compare the pass where it falls below 2/3 with T_settle
"""

import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
GAMES = ["leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5"]
T_CYCLE = 17_783


def shares(px, idx, ds):
    """Per infoset (internal number), the squared norm of ds (a vector over the supported sequences idx)"""
    out = np.zeros(len(px.lens))
    np.add.at(out, px.seq_inf[idx], np.abs(ds) ** 2)
    return out


def at_point(eng, ids, r, label, game, k, target):
    """The midpoint after pass r.t and the next, its derivative and spectrum"""
    flips = [np.zeros(px.n, int) for px in eng.px]
    look = M.Run.at(eng, r.R, r.m, r.t)
    s1 = look.sigma()
    f = t03.d(r.t)
    S1 = [eng.px[p].positive_sum(r.R[p] * f + r.m[p]) for p in (0, 1)]
    look.step()
    s2 = look.sigma()
    f = t03.d(look.t)
    S2 = [eng.px[p].positive_sum(look.R[p] * f + look.m[p]) for p in (0, 1)]
    prev = s2
    for _ in range(39):
        look.step()
        now = look.sigma()
        for p in (0, 1):
            flips[p] += (now[p] > 1e-9) != (prev[p] > 1e-9)
        prev = now
    mid = [(a + b) / 2 for a, b in zip(s1, s2)]
    S = [(a + b) / 2 for a, b in zip(S1, S2)]
    u1, u2 = M.support(eng, s1), M.support(eng, s2)
    on = [a | b for a, b in zip(u1, u2)]
    J, D, idx, _ = M.frozen_jacobian(eng, mid, S, on)
    ev, vec = np.linalg.eig(J)
    n0, n1 = len(idx[0]), len(idx[1])
    p_t, inf_t = target
    k_t = int(np.flatnonzero(ids[p_t] == inf_t)[0])
    cyc = [shares(eng.px[p], idx[p], ((s2[p] - s1[p]) / 2)[idx[p]]) for p in (0, 1)]
    tot = sum(c.sum() for c in cyc)
    x_mid = [eng.px[p].plan(np.where(on[p], mid[p], 0.0)) for p in (0, 1)]
    flipping = {(p, int(q)) for p in (0, 1) for q in np.unique(eng.px[p].seq_inf[np.flatnonzero((flips[p] >= 20) & (on[p]))])}
    rows = []

    def describe(v, lam, kind):
        dz = [v[:n0] + v[n0:2 * n0], v[2 * n0:2 * n0 + n1] + v[2 * n0 + n1:]]
        ds = [D[p] @ dz[p] for p in (0, 1)]
        w = [shares(eng.px[p], idx[p], ds[p]) for p in (0, 1)]
        t = sum(a.sum() for a in w)
        w = [a / t for a in w]
        flat = np.concatenate(w)
        o = np.argsort(-flat)[:3]
        nm = [f"P{1 if i < len(w[0]) else 2}I{ids[0][i] if i < len(w[0]) else ids[1][i - len(w[0])]}" for i in o]
        both = np.concatenate([ds[0], ds[1]])
        c = np.concatenate([(s2[p] - s1[p])[idx[p]] / 2 for p in (0, 1)])
        cos = float(np.abs(np.vdot(both, c)) / max(np.linalg.norm(both) * np.linalg.norm(c), 1e-300))
        rows.append({"game": game, "copy": k, "point": label, "kind": kind, "eigenvalue": lam.real, "imag": abs(lam.imag), "modulus": abs(lam),
                     "weight_recorded": w[p_t][k_t], "top1": nm[0], "top1_weight": flat[o[0]], "top2": nm[1], "top2_weight": flat[o[1]],
                     "top3": nm[2], "top3_weight": flat[o[2]], "cosine_with_cycle": cos})

    real = np.abs(ev.imag) < 1e-9
    below = np.flatnonzero(real & (ev.real <= -1.0))
    for i in below[np.argsort(ev.real[below])]:
        describe(vec[:, i], ev[i], "own terms kept")
    if len(below) == 0:
        i = np.flatnonzero(real)[np.argmin(ev.real[real])]
        describe(vec[:, i], ev[i], "own terms kept, most negative")
    other = np.flatnonzero(~real & (np.abs(ev) > 1 + 1e-6) & (ev.imag > 0))
    # the closed form at the same point
    L = M.Local(eng, on, mid, S)
    h = L.svd()
    for i, x in enumerate(h):
        if x <= 2 / 3 and i > 0:
            break
        lam = M.cubic_roots(x)
        lam = lam[np.argmax(np.abs(lam))]
        # z of the mode at the eigenvalue: r = (l-1)/l a, z_0 = a + alpha; a and b in the ratio the 4x4 map gives
        l4, v4 = np.linalg.eig(M.mode_matrix(x))
        j = np.argmax(np.abs(l4))
        za, zb = v4[0, j] + v4[1, j], v4[2, j] + v4[3, j]
        d0 = np.divide(L.U[:, i], L.w[0], out=np.zeros(n0), where=L.w[0] > 0) * za
        d1 = np.divide(L.Vt[i], L.w[1], out=np.zeros(n1), where=L.w[1] > 0) * zb
        describe(np.concatenate([d0, 0 * d0, d1, 0 * d1]), complex(lam), f"closed form, h = {x:.4f}")
    r0, _ = eng.px[0].regrets(mid[0], eng.gradient(0, x_mid[1]))
    r1, _ = eng.px[1].regrets(mid[1], eng.gradient(1, x_mid[0]))
    summary = {"game": game, "copy": k, "point": label, "T": r.t, "nc_T": r.nash_conv(), "nc_midpoint": eng.nash_conv(x_mid) / eng.range,
               "nc_next": eng.nash_conv([eng.px[p].plan(s2[p]) for p in (0, 1)]) / eng.range,
               "support_p1": n0, "support_p2": n1, "recorded": f"P{p_t + 1}I{inf_t}", "flipping_infosets": len(flipping),
               "flipping": " ".join(f"P{p + 1}I{ids[p][q]}" for p, q in sorted(flipping)), "recorded_flips": (p_t, k_t) in flipping,
               "cycle_weight_recorded": cyc[p_t][k_t] / tot if tot > 0 else np.nan, "eigenvalues_at_or_below_-1": len(below),
               "most_negative": ev.real[real].min(), "complex_pairs_above_1": len(other), "h_max": h[0], "h_above_2/3": int((h > 2 / 3).sum()),
               "S_recorded": S[p_t][k_t], "regret_at_midpoint": max(np.abs(r0[idx[0]]).max(), np.abs(r1[idx[1]]).max()) / eng.range}
    return summary, rows


def midpoint(eng, r):
    """The closed form at the midpoint of the strategies after pass r.t and the next"""
    look = M.Run.at(eng, r.R, r.m, r.t)
    s1, f = look.sigma(), t03.d(r.t)
    S1 = [eng.px[p].positive_sum(r.R[p] * f + r.m[p]) for p in (0, 1)]
    look.step()
    s2, f = look.sigma(), t03.d(look.t)
    S2 = [eng.px[p].positive_sum(look.R[p] * f + look.m[p]) for p in (0, 1)]
    on = [a | b for a, b in zip(M.support(eng, s1), M.support(eng, s2))]
    mid = [(a + b) / 2 for a, b in zip(s1, s2)]
    return M.Local(eng, on, mid, [(a + b) / 2 for a, b in zip(S1, S2)]), mid, on


def one(args):
    game, k = args
    out = Q.part("cycles", game, k)
    if out.exists():
        return args
    t0 = time.process_time()
    rec = Q.settled_games().loc[game]
    target = (int(rec.last_player), int(rec.last_infoset))
    eng = M.engine(game, k)
    ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
    T2 = int(min(1.2 * rec.t_settle, rec.converged))
    w = pd.read_csv(M.RESULTS / "t03-cycles.csv.gz")
    w = w[(w.game == game) & (w.player == target[0]) & (w.infoset == target[1])]
    points = {T_CYCLE: "cycle", int(w["T"].max()): "late", T2: "after"}
    ts = int(rec.t_settle)
    grid = {int(round(f * ts)) for f in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.05, 1.1, 1.2)}
    r = M.Run(eng)
    res, rows, track = [], [], []
    for T in sorted(grid | set(points)):
        while r.t < T:
            r.step()
        if T in points:
            a, b = at_point(eng, ids, r, points[T], game, k, target)
            res.append(a)
            rows += b
            print({x: a[x] for x in ("game", "copy", "point", "T", "flipping", "eigenvalues_at_or_below_-1", "most_negative", "h_max")}, flush=True)
        if T in grid:
            L, mid, on = midpoint(eng, r)
            h = L.svd()
            k_t = int(np.flatnonzero(ids[target[0]] == target[1])[0])
            track.append({"game": game, "copy": k, "T": T, "T_over_settle": T / ts, "h_max": h[0], "h_2": h[1], "modes_above_2/3": int((h > 2 / 3).sum()),
                          "S_recorded": float(L.sums[target[0]][k_t]), "nc": r.nash_conv()})
    for a in res:
        a["seconds"] = time.process_time() - t0
    Q.save(out, (res, rows, track))
    return args


if __name__ == "__main__":
    t03.lower_priority()
    Q.pooled(one, [(g, k) for k in Q.COPIES for g in GAMES], int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    got = [pickle.load(open(f, "rb")) for f in sorted((Q.PARTS / "cycles").glob("*.pkl"))]
    Q.write("t18-cycles", [x for a, _, _ in got for x in a])
    Q.write("t18-cycles-eigen", [x for _, b, _ in got for x in b])
    Q.write("t18-cycles-track", [x for _, _, c in got for x in c])
