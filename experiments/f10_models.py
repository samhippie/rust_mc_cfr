"""Topic 10 follow-ups: small exact models

    python experiments/f10_models.py PART

matrix   A check of experiments/t10_models.py's Matrix (topic 10's restart model): its docstring
         says alternating passes. The check runs Matrix.step and two hand-written updates, one
         alternating (player 2's regrets against player 1's strategy after player 1's update)
         and one simultaneous (both against the strategies at the start of the iteration),
         from the same start on the five games of t10_models.GAMES, and reports which one
         Matrix matches bit for bit. -> results/f10-matrix.csv
noise3   Follow-up 3 in the model: t10_models.noise's one two-action infoset (its own response
         k, a white push of size sd on its advantage, S held), with the guess's scale theta
         fixed at 1, 0.5 and 0, and adaptive as gainp sets it (theta = min(1, max(0, C/g - 1/2))
         with C = 0.6 and g the running clipped k over S before the pass, as the lab's
         guess_scale). Per run: the pooled fit over S (sum of -dx.P dr over sum of |dx|^2,
         unclipped), the running clipped k over S (median), theta's median, and the white-push
         floor (1+theta)/((1+theta)^2+theta^2) at the fixed theta or at the median theta.
         -> results/f10-noise3.csv
grow     Follow-up 1's prototype: the response test for growth in the same model, with S free to
         be lifted (held at a target that lifts multiply and undos divide). theta adaptive as
         gainp (C = 0.6). Triggers: PMU's (the pooled running fit over S above 2C = 1.2 lifts by
         g/1.2 every pass, no test) and GROW's (the regret increment flipped on 8 of the last 10
         passes, g at least LO = 0.1: lift by L). The test (follow-up 1): after a lift by L, fit k
         afresh over the next W = 10 passes that move (the first pass after the lift left out);
         keep the lift if (k_after / S_after) / (k_before / S_before) <= Q / L (Q = 1.5), else
         undo it and block growth for 10 W passes. A lift is tried only where g / L stays at or
         above LO, so the pace would not shrink the lifted sum straight back. Cases: noise-driven
         (true g 1e-4 to 0.05 at S = 20, push sd 1e-2 and 1e-3) and self-caused (true g 0.5, 2.5,
         4 and 8 at S = 1, push 1e-4), 10,000 passes each, L in {1.5, 2, 3, 4}. Counts: lifts
         tried, kept and undone, the final S over the start's, the final true g, and whether the
         last 1,000 passes still swing with period two. -> results/f10-grow-model.csv

Deterministic (numpy's default_rng with fixed seeds).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

_spec = importlib.util.spec_from_file_location("t10_models", ROOT / "experiments" / "t10_models.py")
t10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t10)

C = 0.6


def white_floor(theta):
    return (1 + theta) / ((1 + theta) ** 2 + theta ** 2)


# ---------------------------------------------------------------- the Matrix check


def strategy(R, m, theta):
    v = np.maximum(R + theta * m, 0.0)
    s = v.sum()
    return v / s if s > 0 else np.full(len(R), 1.0 / len(R))


def hand_step(A, R, m, t, theta, alternating):
    """one PDCFR+ iteration as t10's Matrix does it, alternating or simultaneous"""
    if t > 1:
        f = (t - 1) ** t10.ALPHA / ((t - 1) ** t10.ALPHA + 1)
        R = [r * f for r in R]
    sig = [strategy(R[0], m[0], theta), strategy(R[1], m[1], theta)]
    start = [s.copy() for s in sig]
    R, m = list(R), list(m)
    for p in (0, 1):
        other = sig if alternating else start
        u = A @ other[1] if p == 0 else -(other[0] @ A)
        r = u - start[p] @ u if not alternating else u - sig[p] @ u
        R[p] = np.maximum(R[p] + r, 0.0)
        m[p] = r
        sig[p] = strategy(R[p], m[p], theta)
    return R, m


def matrix():
    rows = []
    for name, A in t10.GAMES.items():
        A = np.asarray(A, float)
        g = t10.Matrix(A)
        Ra = [np.zeros(k) for k in A.shape]
        ma = [np.zeros(k) for k in A.shape]
        Rs, ms = [r.copy() for r in Ra], [x.copy() for x in ma]
        same_alt = same_sim = True
        first_sim_diff = None
        for t in range(1, 201):
            g.step()
            Ra, ma = hand_step(A, Ra, ma, t, 1.0, True)
            Rs, ms = hand_step(A, Rs, ms, t, 1.0, False)
            alt_eq = all(np.array_equal(g.R[p], Ra[p]) for p in (0, 1))
            sim_eq = all(np.array_equal(g.R[p], Rs[p]) for p in (0, 1))
            same_alt &= alt_eq
            if not sim_eq and first_sim_diff is None:
                first_sim_diff = t
            same_sim &= sim_eq
            # keep the simultaneous trajectory comparable pass by pass: restart it from Matrix's state
            Rs, ms = [r.copy() for r in g.R], [x.copy() for x in g.m]
        rows.append(dict(game=name, passes=200, equals_alternating=same_alt, equals_simultaneous=same_sim,
                         first_pass_simultaneous_differs=first_sim_diff))
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f10-matrix.csv", index=False)
    return d


# ---------------------------------------------------------------- follow-up 3: the floor with theta fixed


def noise_run(theta_mode, sd, S, k=1.0, s_star=0.3, passes=20000, burn=1000, seed=5):
    rng = np.random.default_rng(seed)
    R = S * np.array([1 - s_star, s_star])
    m = np.zeros(2)
    prev = None
    khat, cnt = 0.0, 0
    num = den = 0.0
    ghat, thetas = [], []
    for t in range(passes):
        if theta_mode == "adaptive":
            g = khat / S
            theta = 1.0 if g <= 0 else min(1.0, max(0.0, C / g - 0.5))
        else:
            theta = float(theta_mode)
        v = np.maximum(R + theta * m, 0.0)
        sig = v / v.sum()
        adv = k * (s_star - sig[1]) + sd * rng.standard_normal()
        u = np.array([0.0, adv])
        r = u - sig @ u
        if prev is not None:
            ps, pr_ = prev
            dx, dr = sig - ps, r - pr_
            sq = dx @ dx
            if sq > 1e-30:
                cross = dr @ dx - (0.5 * (sig + ps) @ dx) * dr.sum()
                kt = -cross / sq
                n = min(max(cnt, 1), 10)
                cnt = min(cnt + 1, 11)
                khat += (max(kt, 0.0) - khat) / n
                if t >= burn:
                    num += -cross
                    den += sq
                    ghat.append(khat / S)
                    thetas.append(theta)
        prev = (sig.copy(), r.copy())
        R = np.maximum(R + r, 0.0)
        R *= S / R.sum()
        m = r
    ghat, thetas = np.array(ghat), np.array(thetas)
    th_med = float(np.median(thetas))
    return dict(theta_mode=str(theta_mode), sd=sd, S=S, g_true=k / S, pooled_over_S=num / den / S, ghat_median=float(np.median(ghat)),
                theta_median=th_med, theta_q25=float(np.quantile(thetas, 0.25)), theta_q75=float(np.quantile(thetas, 0.75)),
                floor_at_theta=white_floor(th_med), ghat_over_floor=float(np.median(ghat)) / white_floor(th_med),
                pooled_over_floor=num / den / S / white_floor(th_med))


def noise3():
    rows = []
    for mode in (1.0, 0.5, 0.0, "adaptive"):
        for sd in (1e-3, 1e-2):
            for S in (2.0, 5.0, 20.0, 100.0, 500.0, 2000.0):
                rows.append(noise_run(mode, sd, S))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f10-noise3.csv", index=False)
    return d


# ---------------------------------------------------------------- follow-up 1: the response test in the model


def grow_run(case, g_true, S0, sd, trigger, test, L, passes=10000, s_star=0.3, seed=11, low=0.1, W=10, Q=1.5, block=10,
             memory=10, max_total=100.0, stat="mean", doubling=False):
    """one infoset, S lifted by the trigger (and the test), theta adaptive (gainp, C 0.6, from the
    running clipped k); the pooled running fit (gainp:pooled) feeds PMU's trigger"""
    rng = np.random.default_rng(seed)
    k = g_true * S0
    S = S0
    R = S * np.array([1 - s_star, s_star])
    m = np.zeros(2)
    prev = None
    khat, cnt = 0.0, 0
    pc = ps_ = 0.0  # pooled running means of -cross and |dx|^2
    pcnt = 0
    flips = 0  # bit history of the increment's flips
    last_inc = None
    grown = 1.0
    tried = kept = undone = 0
    pending = None  # dict(g_before, L, sum, n, skip, age, cross, sq)
    blocked_until = -1
    wc = ws = 0.0  # running pooled means over W passes (the test's "before" with stat pooled)
    wcnt = 0
    nblock = block
    last_kept = -1
    ratios = []
    lifts_pmu = 0
    sigs = []
    for t in range(passes):
        g_run = khat / S
        theta = 1.0 if g_run <= 0 else min(1.0, max(0.0, C / g_run - 0.5))
        v = np.maximum(R + theta * m, 0.0)
        sig = v / v.sum()
        adv = k * (s_star - sig[1]) + sd * rng.standard_normal()
        u = np.array([0.0, adv])
        r = u - sig @ u
        kt = None
        if prev is not None:
            p_s, p_r = prev
            dx, dr = sig - p_s, r - p_r
            sq = dx @ dx
            if sq > 1e-30:
                cross = dr @ dx - (0.5 * (sig + p_s) @ dx) * dr.sum()
                kt = -cross / sq
                n = min(max(cnt, 1), memory)
                cnt = min(cnt + 1, memory + 1)
                khat += (max(kt, 0.0) - khat) / n
                pn = min(max(pcnt, 1), memory)
                pcnt = min(pcnt + 1, memory + 1)
                pc += (-cross - pc) / pn
                ps_ += (sq - ps_) / pn
                wn = min(max(wcnt, 1), W)
                wcnt = min(wcnt + 1, W + 1)
                wc += (-cross - wc) / wn
                ws += (sq - ws) / wn
        # the increment's flip, as the lab's pace_flip: this pass's regrets against the last's
        flipped = last_inc is not None and float(r @ last_inc) < 0.0
        flips = ((flips << 1) | int(flipped)) & ((1 << 10) - 1)
        last_inc = r.copy()
        prev = (sig.copy(), r.copy())
        R = np.maximum(R + r, 0.0)
        R *= S / R.sum()
        m = r
        sigs.append(sig[1])
        g_now = khat / S
        g_test = (max(wc / ws, 0.0) / S if ws > 0 else 0.0) if stat == "pooled" else g_now
        # the response test, if one is pending
        if pending is not None:
            pending["age"] += 1
            if kt is not None:
                if pending["skip"]:
                    pending["skip"] = False
                else:
                    pending["sum"] += max(kt, 0.0)
                    pending["cross"] += -cross
                    pending["sq"] += sq
                    pending["n"] += 1
            if pending["n"] >= W or pending["age"] > 4 * W:
                if stat == "pooled":
                    g_after = max(pending["cross"] / pending["sq"], 0.0) / S if pending["n"] else 0.0
                else:
                    g_after = (pending["sum"] / pending["n"]) / S if pending["n"] else 0.0
                if pending["n"]:
                    ratios.append(g_after / pending["g_before"])
                if pending["n"] and g_after / pending["g_before"] > Q / pending["L"]:
                    S /= pending["L"]
                    R /= pending["L"]
                    grown /= pending["L"]
                    undone += 1
                    blocked_until = t + nblock * W
                    if doubling:
                        nblock *= 2
                else:
                    kept += 1
                    last_kept = t
                pending = None
            continue
        if trigger == "pmu":
            gp = max(pc / ps_, 0.0) / S if ps_ > 0 else 0.0
            if gp > 2 * C:
                f = gp / (2 * C)
                if test:
                    if t < blocked_until or g_now / f < low or g_test <= 0:
                        continue
                    pending = dict(g_before=g_test, L=f, sum=0.0, n=0, skip=True, age=0, cross=0.0, sq=0.0)
                    tried += 1
                else:
                    lifts_pmu += 1
                    tried += 1
                    kept += 1
                S *= f
                R *= f
                grown *= f
        elif trigger == "grow":
            if g_now >= low and bin(flips).count("1") >= 8 and grown < max_total:
                f = min(L, max_total / grown)
                if test:
                    if t < blocked_until or g_now / f < low or g_test <= 0:
                        continue
                    pending = dict(g_before=g_test, L=f, sum=0.0, n=0, skip=True, age=0, cross=0.0, sq=0.0)
                tried += 1
                if not test:
                    kept += 1
                S *= f
                R *= f
                grown *= f
                flips = 0
    x = np.array(sigs[-1000:])
    swing = np.abs(np.diff(x)).mean()
    back = np.abs(x[2:] - x[:-2]).mean()
    return dict(case=case, g_true_start=g_true, S0=S0, sd=sd, seed=seed, trigger=trigger, test=test, L=L if trigger == "grow" else np.nan,
                stat=stat if test else "", W=W if test else np.nan, doubling=doubling if test else False,
                tried=tried, kept=kept, undone=undone, last_kept=last_kept,
                ratio_median=float(np.median(ratios)) if ratios else np.nan, S_final_over_S0=S / S0, g_true_final=k / S,
                swing_last1000=swing, period2_last1000=bool(swing > 1e-6 and back < 0.25 * swing))


def grow():
    rows = []
    # the push's size scales out of the noise cases (sd 1e-2 and 1e-3 gave identical counts with one
    # seed), so the replicates are seeds
    cases = [("noise", g, 20.0, 1e-2, seed) for g in (1e-3, 0.05) for seed in range(11, 16)]
    cases += [("self", g, 1.0, 1e-4, seed) for g in (0.5, 2.5, 4.0, 8.0) for seed in range(11, 16)]
    configs = [("pmu", False, None, "mean", 10, False)] + [("pmu", True, None, st, 10, False) for st in ("mean", "pooled")]
    configs += [("grow", False, L, "mean", 10, False) for L in (1.5, 2.0, 3.0, 4.0)]
    configs += [("grow", True, L, st, W, dbl) for L in (1.5, 2.0, 3.0, 4.0) for st in ("mean", "pooled") for W in (10, 20) for dbl in (False, True)]
    for case, g, S0, sd, seed in cases:
        for trigger, test, L, st, W, dbl in configs:
            rows.append(grow_run(case, g, S0, sd, trigger, test, L, stat=st, W=W, doubling=dbl, seed=seed))
        print(case, g, sd, seed, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f10-grow-model.csv", index=False)
    return d


def lower_priority():
    """Below-normal priority for this process (the handle needs its pointer type)"""
    import ctypes
    import os
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)


def main():
    lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"matrix": matrix, "noise3": noise3, "grow": grow}.get(part)
    if fn is None:
        sys.exit(__doc__)
    fn()


if __name__ == "__main__":
    main()
