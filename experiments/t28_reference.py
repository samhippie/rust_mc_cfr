"""Topic 28: is the equilibrium file a usable reference where the learned player goes, and what to use where it isn't

    python experiments/t28_reference.py solve [GAME...]    the tremble equilibria, F:/.../t28/sigma/GAME-tremble.npy
    python experiments/t28_reference.py check              results/t28-reference.csv (the checks behind the choice)

A solver's strategy says nothing at infosets its own player never reaches. Here: OFF = infosets with own reach under
1e-3 in the solved strategy (its own player's probabilities multiplied along the way), ON = the rest.

The tremble equilibrium. Every player's row at every infoset is held to (1 - EPS) tau + EPS lam, with lam the mean of
the three learned policies' rows, and the game is solved for tau with PDCFR+ (alternating; discount alpha 2.3,
averaging weight t^5) on the sequence form. The trembles reach every infoset, in the proportions the learned players
stray there, so tau is trained wherever a learned player goes, against an opponent that answers it. The gap reported is
the held game's own NashConv (best responses that tremble too).

The completed reference of a solved strategy: its own rows on ON, tau on OFF.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swap_test as ST  # noqa: E402
import t28_data as D  # noqa: E402

EPS = 0.05
OFF = 1e-3
ITERATIONS = 800


def responses(S, p, x, lam, eps):
    """p's best response among strategies that tremble, against plan x: its value"""
    u = S.pay[p] @ np.where(S.seq_player == p, 0.0, x)
    for I, slots, starts, which in reversed(S.layers[p]):
        m = (1 - eps) * np.maximum.reduceat(u[slots], starts) + eps * np.add.reduceat(lam[slots] * u[slots], starts)
        u += np.bincount(S.parent[I], m, minlength=S.ns + 2)
    return u[S.ns + p]


def tremble_solve(S, lam, eps, iterations, free=None, fixed=None, target=0.0, log=None, alpha=2.3, gamma=5.0):
    """PDCFR+ for tau with rows held to (1 - eps) tau + eps lam. With `free` (a mask) and `fixed` (a strategy), the
    rows outside the mask are held at `fixed` and only the others are learned"""
    ns = S.ns
    inf = S.seq_inf[:-2]
    R, M = np.zeros(ns), np.zeros(ns)  # regret sums, last regrets
    A = np.zeros(ns)  # sum of weighted plans
    tau = S.uniform()
    hold = None if free is None else ~free[inf]

    def act(t):
        s = (1 - eps) * t + eps * lam
        return s if hold is None else np.where(hold, fixed, s)

    t0 = time.time()
    cur = act(tau)
    pl = S.seq_player[:-2]
    best = (np.inf, None, 0)
    for t in range(1, iterations + 1):
        for p in (0, 1):
            m = pl == p
            x = S.plan(cur)
            q, _ = S.action_values(p, x, cur)
            q = q[:ns]
            r = q - np.add.reduceat(tau * q, S.off[:-1])[inf]
            w = (t - 1) ** alpha / ((t - 1) ** alpha + 1) if t > 1 else 0.0
            R[m] = np.maximum(R[m] * w + r[m], 0.0)
            M[m] = r[m]
            w = t ** alpha / (t ** alpha + 1)
            nxt = S.normalise(np.where(m, np.maximum(R * w + M, 0.0), 0.0))
            tau = np.where(m, nxt, tau)
            cur = act(tau)
        x = S.plan(cur)
        A = A * ((t - 1) / t) ** gamma + x[S.parent[inf]] * tau
        if t % 50 == 0 or t == iterations:
            avg = S.normalise(A)
            s = act(avg)
            x = S.plan(s)
            gap = responses(S, 0, x, lam, eps) + responses(S, 1, x, lam, eps) if free is None else np.nan
            nc = S.nash_conv(s)
            if log:
                log(t, gap, nc, time.time() - t0)
            score = gap if free is None else nc
            if score < best[0]:
                best = (score, avg, t)
            if score <= target:
                break
    return best


def learned_mean(g):
    return np.mean([D.sigma(g, k) for k in D.POLICIES], axis=0)


def solve(games):
    rows = []
    for g in games:
        S = D.seq(g)
        gap, tau, t = tremble_solve(S, learned_mean(g), EPS, ITERATIONS, target=1e-5,
                                    log=lambda t, a, b, s: print(f"  {g} {t}: gap in the held game {a:.3e}, NashConv of the held play {b:.3e} ({s:.0f}s)", flush=True) if t % 250 == 0 else None)
        np.save(D.DATA / "sigma" / f"{g}-tremble.npy", tau)
        print(f"{g}: tremble equilibrium after {t} iterations, gap {gap:.3e}; tau alone: NashConv {S.nash_conv(tau):.3e}, value {S.value(tau):+.6f}", flush=True)
        rows.append({"game": g, "eps": EPS, "iterations": t, "gap_held": gap, "nc_tau": S.nash_conv(tau)})
    return rows


def completed(S, g, label, off=OFF):
    """The solved strategy `label` with its unreached rows from the tremble equilibrium"""
    s = D.sigma(g, label)
    own = S.own_reach(S.plan(s))
    return np.where((own < off)[S.seq_inf[:-2]], np.load(D.DATA / "sigma" / f"{g}-tremble.npy"), s), own


def seat(S, i):
    return S.player == i


def local_gain(S, i, own, ref, x_other, mask, cf_floor=1e-9):
    """i's best-response gain at the infosets of the mask: what the best action adds over ref's row, with ref played
    below and the opponent on plan x_other, weighted by `own` (the learned player's own reach there); the weight; and
    the weight at infosets the opponent's plan does not reach (no value there)"""
    q, v = S.action_values(i, x_other, ref)
    cf = S.cf_reach(i, x_other)
    best = np.maximum.reduceat(q[:S.ns], S.off[:-1])
    m = mask & seat(S, i) & S.real
    ok = m & (cf > cf_floor)
    return float((own * (best - v))[ok].sum()), float((own * cf)[m].sum())


def best_completion(S, sig, off, iterations=100):
    """The least NashConv of sig with the rows of `off` chosen freely (each player's apart: its half of NashConv), as far as
    `iterations` passes get: an upper estimate of it"""
    # the opponent of the player being completed must be free to best-respond: a held game with only `off` free gives
    # the completion only if both sides adapt, so solve one seat at a time against a free opponent
    out = []
    for i in (0, 1):
        free = np.where(seat(S, i), off, True)
        nc, tau, t = half_solve(S, sig, free, i, iterations)
        out.append((nc, tau))
    return out[0][0] + out[1][0], np.where(S.seq_player[:-2] == 0, out[0][1], out[1][1])


def half_solve(S, sig, free, i, iterations, alpha=2.3, gamma=5.0):
    """min over i's rows in `free` of the opponent's best-response value; i's other rows held at sig, the opponent free"""
    ns, inf = S.ns, S.seq_inf[:-2]
    pl = S.seq_player[:-2]
    R, M, A = np.zeros(ns), np.zeros(ns), np.zeros(ns)
    hold = ~free[inf]
    tau = sig.copy()
    cur = np.where(hold, sig, tau)
    best = (np.inf, None, 0)
    for t in range(1, iterations + 1):
        for p in (1 - i, i):
            m = pl == p
            x = S.plan(cur)
            q = S.action_values(p, x, cur)[0][:ns]
            r = q - np.add.reduceat(cur * q, S.off[:-1])[inf]
            w = (t - 1) ** alpha / ((t - 1) ** alpha + 1) if t > 1 else 0.0
            R[m] = np.maximum(R[m] * w + r[m], 0.0)
            M[m] = r[m]
            w = t ** alpha / (t ** alpha + 1)
            nxt = S.normalise(np.where(m, np.maximum(R * w + M, 0.0), 0.0))
            cur = np.where(m & ~hold, nxt, cur)
        A = A * ((t - 1) / t) ** gamma + S.plan(cur)[S.parent[inf]] * cur
        if t % 50 == 0:
            avg = np.where(hold, sig, S.normalise(A))
            nc = S.exploit(i, avg)
            if nc < best[0]:
                best = (nc, avg, t)
    return best


def check():
    """For every solved strategy and learned policy: how much of the learned play falls on OFF, how good the solved
    rows are there (local gains; NashConv of the learned policy with only OFF replaced), and the least possible"""
    rows = []
    for g in D.GAMES:
        S = D.seq(g)
        tau = np.load(D.DATA / "sigma" / f"{g}-tremble.npy")
        for label in [k for k, games in D.REFS.items() if g in games]:
            raw = D.sigma(g, label)
            xr = S.plan(raw)
            own_ref = S.own_reach(xr)
            for cut in (1e-6, 1e-3):
                off = own_ref < cut
                ref, _ = completed(S, g, label, cut)
                for pol in D.POLICIES:
                    sig = D.sigma(g, pol)
                    sp, br, own = S.reaches(sig)
                    on = S.real
                    nc = S.nash_conv(sig)
                    row = {"game": g, "ref": label, "off_below": cut, "policy": pol, "nc_ref": S.nash_conv(raw), "nc_completed": S.nash_conv(ref), "nc_policy": nc,
                           "off_infosets": int((off & on).sum()), "reach_self": sp[on].sum(), "reach_self_off": sp[on & off].sum(),
                           "reach_br": br[on].sum(), "reach_br_off": br[on & off].sum()}
                    for i in (0, 1):
                        a = S.nash_conv(S.swapped(sig, raw, seat(S, i)))
                        b = S.exploit(i, raw) + S.exploit(1 - i, sig)
                        row[f"nc_seat{i + 1}_swapped"] = a
                        row[f"seat{i + 1}_check"] = abs(a - b)
                    for name, r in (("raw", raw), ("completed", ref)):
                        gain = [local_gain(S, i, own, r, S.plan(r), off) for i in (0, 1)]
                        row[f"gain_{name}"] = gain[0][0] + gain[1][0]
                        row[f"nc_off_{name}"] = S.nash_conv(S.swapped(sig, r, off))
                    if label == "t12" and cut == 1e-3:
                        row["nc_off_least"] = best_completion(S, sig, off)[0] if off[on].any() else nc
                    rows.append(row)
                    print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    D.write(pd.DataFrame(rows), "t28-reference")


if __name__ == "__main__":
    ST.lower_priority()
    if sys.argv[1:2] == ["check"]:
        check()
        sys.exit()
    if sys.argv[1:2] == ["solve"]:
        solve(sys.argv[2:] or D.GAMES)
    else:
        raise SystemExit(__doc__)
