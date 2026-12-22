"""Topic 18: the runs behind P1 to P4

    python experiments/t18_runs.py p1 [JOBS]      the seven duels: pdcfr+ from pass 1 until the tail is linear, and the map there
    python experiments/t18_runs.py extend [JOBS]  the same runs on from T to 3,000,000 (or NashConv 1e-14), copy 1 only
    python experiments/t18_runs.py arms [JOBS]    P2 and P3: sums x2 and x1/2, theta 1/2 and 0, from pass 100,000 and from P1's end
    python experiments/t18_runs.py p4 [JOBS]      the settled games of topic 03: tail, map, baselines
    python experiments/t18_runs.py collect        parts on F: -> results/t18-*.csv and .csv.gz

Engine and map: experiments/t18_map.py. Copies: every payoff times K = 1 and 1.0000000001 (plain pdcfr+ is
scale-free, so in exact arithmetic the copies are the same run).

p1    NashConv of the last iterate every 100 passes. From pass 1,000,000 on, every 100,000: stop when the slopes of
      log10 NashConv over the last two windows of 100,000 agree within 10% (of the larger), or at 3,000,000, or when
      NashConv falls under 1e-14 of the range. State kept at 100,000 and every 100,000 after. Sums per infoset at
      topic 03's checkpoints and every 10,000. At the end T: `fixed_point` at the state after T, its singular values,
      the slowest mode's rate; the linear map's NashConv curve over the last 200,000 passes from the state at T - 200,000;
      the same map at the run's raw last strategies and sums (P1 as first worded, no fixed point solved for).
extend  added after seeing p1: two windows can agree while two slow modes still beat against each other. Every 1,000
      passes the amplitudes of the five slowest modes (the map at p1's T), so the slowest mode's own decay is measured
      apart from the others; the last two windows' slopes; the map at the new end.
arms  500,000 passes from the state at 100,000 and from P1's last state, prediction and sums changed at the start and
      never again. Slope over the last 300,000. The map at the changed state: rate of the slowest mode, and the slope of
      its curve over the same 300,000 passes.
p4    topic 03's 49 settled pdcfr+ runs, repeated to their recorded T_conv (1,000,000 if they never converged), NashConv
      every pass up to 30,000 passes, else every 10. Tail: T_settle to the first reading at or below 1e-13. Measured rate:
      slope over the tail's second half. Map at the tail's end.
"""

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
RESULTS, PARTS = M.RESULTS, M.SCRATCH / "parts"
COPIES = ["1", "1.0000000001"]
ARMS = {"base": (1.0, 1.0), "double": (2.0, 1.0), "half": (0.5, 1.0), "theta0.5": (1.0, 0.5), "theta0": (1.0, 0.0)}


def part(kind, *names):
    d = PARTS / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / ("__".join(t03.safe(str(n)) for n in names) + ".pkl")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    pickle.dump(obj, open(tmp, "wb"))
    tmp.replace(path)


def infoset_ids(eng, p):
    return np.array([int(eng.game.tp[p].ids[i]) for i in eng.px[p].order])


def on_infosets(eng, on):
    return [np.unique(eng.px[p].seq_inf[np.flatnonzero(on[p])]) for p in (0, 1)]


def geomean_S(eng, F):
    ks = on_infosets(eng, F.on)
    return logmean(np.concatenate([F.S[p][ks[p]] for p in (0, 1)]) / eng.range)


def logmean(v):
    """The geometric mean of the positive entries"""
    v = np.asarray(v)
    return float(np.exp(np.mean(np.log(v[v > 0]))))


def map_row(eng, F, prefix=""):
    h = F.svd()
    lm = [M.log_modulus(x, F.theta) for x in h]
    e = F.expected_rank()
    neutral = F.N[0] + F.N[1] - 2 * F.rank
    game = F.infosets[0] + F.infosets[1] + e[0][1] + e[1][1]
    stable = [x for x in lm if x < 0]
    slow = int(np.argmax(np.where(np.array(lm) < 0, lm, -np.inf))) if stable else -1
    row = {"support_p1": F.N[0], "support_p2": F.N[1], "infosets_p1": F.infosets[0], "infosets_p2": F.infosets[1],
           "rank": F.rank, "neutral_map": neutral, "neutral_game": game, "moves_p1": e[0][1], "moves_p2": e[1][1],
           "h_max": h[0], "h_min": h[-1], "h_next_dropped": F.h[F.rank] if len(F.h) > F.rank else 0.0,
           "unstable_modes": int(sum(x > 0 for x in lm)), "slow_h": h[slow] if slow >= 0 else np.nan,
           "rate_slowest": M.decades(lm[slow]) if slow >= 0 else np.nan,
           "modulus_deficit": -np.expm1(lm[slow]) if slow >= 0 else np.nan, "S_geomean": geomean_S(eng, F),
           # the slowest mode when the game's own count of neutral directions decides which singular values are 0
           "rate_slowest_game_count": M.decades(lm[(F.N[0] + F.N[1] - game) // 2 - 1]) if neutral <= game and (F.N[0] + F.N[1] - game) // 2 >= 1 else np.nan,
           "fixed_point_moved": getattr(F, "moved", np.nan), "dead_sequences": F.dead, "dead_coupling": F.dead_coupling}
    return {prefix + k: v for k, v in row.items()}


def p1_run(game, k):
    """The run, kept as it is on F: (parts/p1raw)"""
    out = part("p1raw", game, k)
    if out.exists():
        return pickle.load(open(out, "rb"))
    t0 = time.process_time()
    eng = M.engine(game, k)
    r = M.Run(eng)
    marks = t03.marks(1_000_000)
    ts, ncs, S_t, S_v, states, trace = [], [], [], [], {}, []
    seen, last_change = None, 0
    while True:
        r.step()
        t = r.t
        if t % 100 == 0:
            ts.append(t)
            ncs.append(r.nash_conv())
            on = M.support(eng, r.sigma())
            if seen is not None and not all(np.array_equal(a, b) for a, b in zip(on, seen)):
                last_change = t
            seen = on
        if t in marks:
            trace.append((t, r.nash_conv()))
        if t in marks or t % 10_000 == 0:
            S_t.append(t)
            S_v.append([x.copy() for x in M.sums(eng, r.R, [0 * a for a in r.m])])
        if t % 100_000 == 0:
            states[t] = ([a.copy() for a in r.R], [a.copy() for a in r.m])
            if t >= 1_000_000:
                a, b = np.array(ts), np.array(ncs)
                w1, w2 = (a > t - 200_000) & (a <= t - 100_000), a > t - 100_000
                s1, s2 = M.slope(a[w1], b[w1])[0], M.slope(a[w2], b[w2])[0]
                agree = abs(s1 - s2) <= 0.1 * max(abs(s1), abs(s2))
                if agree or t >= 3_000_000 or b[-1] < 1e-14:
                    break
    x = {"T": r.t, "ts": np.array(ts), "ncs": np.array(ncs), "S_t": S_t, "S_v": S_v, "trace": trace, "s1": s1, "s2": s2, "agree": bool(agree),
         "last_change": last_change, "states": {t: states[t] for t in (100_000, r.t - 200_000, r.t - 100_000, r.t)},
         "seconds": time.process_time() - t0}
    save(out, x)
    return x


def p1_one(args):
    game, k = args
    out = part("p1", game, k)
    if out.exists():
        return game, k
    x = p1_run(game, k)
    t0 = time.process_time()
    eng = M.engine(game, k)
    T, ts, ncs, states, S_t, S_v = x["T"], x["ts"], x["ncs"], x["states"], x["S_t"], x["S_v"]
    marks = t03.marks(1_000_000)
    w = ts > T - 200_000
    both, r2 = M.slope(ts[w], ncs[w])
    R, m = states[T]
    F = M.fixed_point(eng, R, m)
    row = {"game": game, "copy": k, "T": T, "nc_T": ncs[-1], "slope_1": x["s1"], "slope_2": x["s2"], "windows_agree": x["agree"],
           "slope": both, "r2": r2, "support_last_change": x["last_change"]}
    row.update(map_row(eng, F))
    # P1 as first worded: the closed form at the raw last strategies and sums
    raw = F.raw
    row["rate_raw"] = M.decades(M.log_modulus(raw.svd()[-1]))
    amp_T, _ = F.modes(R, m)
    # the linear map's own curve over the windows, from the state at their start (at the end's equilibrium and support)
    R0, m0 = states[T - 200_000]
    G = M.fixed_point(eng, R0, m0)
    amp, rest = G.modes(R0, m0)
    tt = ts[w][1::2]
    lin = G.curve(amp, rest, tt - (T - 200_000))
    real = ncs[w][1::2]
    row["rate_curve"], row["r2_curve"] = M.slope(tt, lin)
    row["curve_log10_error_max"] = float(np.abs(np.log10(lin) - np.log10(real)).max())
    row["rate_slowest_window_start"] = M.decades(M.log_modulus(G.svd()[-1]))
    # the same curve from the slowest mode alone
    only = np.zeros_like(amp)
    only[-1] = amp[-1]
    row["rate_curve_slowest_only"] = M.slope(tt, G.curve(only, rest, tt - (T - 200_000)))[0]
    size = (amp_T[:, [0, 2]] ** 2).sum(axis=1)
    row["slowest_amplitude_share"] = size[-1] / size.sum()
    # how the sums and the ends of the spectrum moved, at the final equilibrium's strategies
    ks = on_infosets(eng, F.on)
    hist = []
    keep = {t for t in S_t if t % 100_000 == 0} | {t for t in S_t if t in marks and np.isclose(np.log10(t) * 4, round(np.log10(t) * 4), atol=0.03)}
    for t, S in zip(S_t, S_v):
        if t in keep:
            hh = M.Local(eng, F.on, F.s, S).svd()
            hist.append({"game": game, "copy": k, "t": t, "h_max": hh[0], "h_min": hh[-1], "rate_slowest": M.decades(M.log_modulus(hh[-1])),
                         "S_geomean": logmean(np.concatenate([S[p][ks[p]] for p in (0, 1)]) / eng.range)})
    by = dict(zip(S_t, S_v))
    rows_S = []
    for p in (0, 1):
        ids = infoset_ids(eng, p)
        own = F.x[p][eng.px[p].parent]
        for q in ks[p]:
            rows_S.append({"game": game, "copy": k, "player": p, "infoset": ids[q], "actions_played": int(F.on[p][eng.px[p].seq_inf == q].sum()),
                           "own_reach": own[q], **{f"S_{lab}": by[t][p][q] for lab, t in (("100k", 100_000), ("T-200k", T - 200_000), ("T-100k", T - 100_000), ("T", T))}})
    a = np.array([[y["S_T-200k"], y["S_T"]] for y in rows_S])
    a = a[a[:, 0] > 0]
    ch = np.abs(a[:, 1] / a[:, 0] - 1)
    row.update({"S_change_max": ch.max(), "S_change_median": np.median(ch), "seconds": x["seconds"] + time.process_time() - t0})
    save(out, {"row": row, "S": rows_S, "hist": hist, "modes": mode_rows(eng, F, R, m, game, k), "trace": x["trace"],
               "nc": [{"game": game, "copy": k, "t": int(t), "nc": v} for t, v in zip(ts, ncs) if t > T - 200_000 or t % 2000 == 0],
               "lin": [{"game": game, "copy": k, "t": int(t), "nc_map": v} for t, v in zip(tt, lin)],
               "state100k": states[100_000], "stateT": (T, R, m)})
    print(f"{game} x{k}: T {T:,} slopes {x['s1']:.4f} {x['s2']:.4f} map {row['rate_slowest']:.4f} curve {row['rate_curve']:.4f} "
          f"h {row['h_max']:.3f}..{row['h_min']:.2e} S change {row['S_change_max']:.1e} [{row['seconds']:.0f}s]", flush=True)
    return game, k


def extend_one(game):
    out = part("extend", game)
    if out.exists():
        return game
    t0 = time.process_time()
    eng = M.engine(game)
    T, R, m = pickle.load(open(part("p1", game, "1"), "rb"))["stateT"]
    F = M.fixed_point(eng, R, m)
    F.svd()
    r = M.Run.at(eng, R, m, T)
    ts, ncs, amps = [], [], []
    slow = list(range(F.rank - 1, max(-1, F.rank - 6), -1))
    while r.t < 3_000_000:
        r.step()
        if r.t % 100 == 0:
            ts.append(r.t)
            ncs.append(r.nash_conv())
            if r.t % 1000 == 0:
                a, _ = F.modes(r.R, r.m)
                size = (a[:, [0, 2]] ** 2).sum(axis=1)
                amps.append({"game": game, "t": r.t, "all": np.sqrt(size.sum()), **{f"mode{j}": np.sqrt(size[i]) for j, i in enumerate(slow)}})
            if ncs[-1] < 1e-14 and r.t % 100_000 == 0:
                break
    ts, ncs, A = np.array(ts), np.array(ncs), pd.DataFrame(amps)
    G = M.fixed_point(eng, r.R, r.m)
    above = ncs > 2e-14
    end = int(ts[above][-1]) // 1000 * 1000
    row = {"game": game, "T_from": T, "T_end": r.t, "fit_end": end, "nc_end": ncs[-1], "map_rate_from": M.decades(M.log_modulus(F.h[slow[0]])),
           "map_rate_second": M.decades(M.log_modulus(F.h[slow[1]])) if len(slow) > 1 else np.nan, "map_rate_end": M.decades(M.log_modulus(G.svd()[-1]))}
    for lab, lo, hi in (("slope_1", end - 200_000, end - 100_000), ("slope_2", end - 100_000, end), ("slope_500k", end - 500_000, end)):
        w = (ts > lo) & (ts <= hi)
        row[lab], row[lab + "_r2"] = M.slope(ts[w], ncs[w]) if lo >= T - 1 or w.sum() > 500 else (np.nan, np.nan)
    w = (A.t > end - 500_000) & (A.t <= end)
    row["mode0_rate"], row["mode0_r2"] = M.slope(A.t[w], A.mode0[w])
    w1 = A.t <= T + 200_000
    row["mode0_rate_first200k"], _ = M.slope(A.t[w1], A.mode0[w1])
    if "mode1" in A:
        row["mode1_rate_first200k"], _ = M.slope(A.t[w1], A.mode1[w1])
    row["mode0_share_start"] = float(A.mode0.iloc[0] ** 2 / A["all"].iloc[0] ** 2)
    j = int(np.flatnonzero(A.t <= end)[-1])
    row["mode0_share_end"] = float(A.mode0.iloc[j] ** 2 / A["all"].iloc[j] ** 2)
    row["seconds"] = time.process_time() - t0
    save(out, {"row": row, "nc": [{"game": game, "t": int(t), "nc": v} for t, v in zip(ts, ncs) if t % 500 == 0], "amps": amps})
    print(row, flush=True)
    return game


def mode_strategy(F, i):
    """Per player, the behaviour strategy's response to the slowest-turning motion of mode i: |ds|^2 per infoset summed
    over a full turn. z moves along T^(-1/2) u (player 0) and T^(-1/2) v (player 1), a quarter turn apart."""
    out = []
    F.svd()
    for p in (0, 1):
        vec = F.U[:, i] if p == 0 else F.Vt[i]
        dz = np.divide(vec, F.w[p], out=np.zeros(len(vec)), where=F.w[p] > 0)
        idx = F.idx[p]
        inf = F.eng.px[p].seq_inf[idx]
        un, first = np.unique(inf, return_index=True)
        tot = np.add.reduceat(dz, first)
        inv = np.searchsorted(un, inf)
        ds = np.where(F.w[p] > 0, (dz - F.s[p][idx] * tot[inv]) / np.where(F.w[p] > 0, F.Sseq[p], 1.0), 0.0)
        out.append((un, np.add.reduceat(ds * ds, first), ds))
    return out


def mode_rows(eng, F, R, m, game, k, top=3):
    amp, _ = F.modes(R, m)
    size = np.sqrt((amp[:, [0, 2]] ** 2).sum(axis=1))
    rows = []
    n = F.rank
    for i in range(n - 1, max(-1, n - 1 - top), -1):
        d = mode_strategy(F, i)
        w = np.concatenate([d[0][1], d[1][1]])
        w = w / w.sum()
        names = [f"P1I{infoset_ids(eng, 0)[q]}" for q in d[0][0]] + [f"P2I{infoset_ids(eng, 1)[q]}" for q in d[1][0]]
        o = np.argsort(-w)
        rows.append({"game": game, "copy": k, "rank_from_slowest": n - 1 - i, "h": F.h[i], "rate": M.decades(M.log_modulus(F.h[i], F.theta)),
                     "period": 2 * np.pi / F.h[i], "amplitude_share": size[i] ** 2 / (size ** 2).sum(), "infosets": len(w),
                     "effective_infosets": 1 / (w ** 2).sum(), "top1": names[o[0]], "top1_share": w[o[0]], "top2_share": w[o[:2]].sum(),
                     "for_half": int(np.searchsorted(np.cumsum(w[o]), 0.5) + 1)})
    return rows


def arm_one(args):
    game, k, start, arm = args
    out = part("arms", game, k, start, arm)
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    p1 = pickle.load(open(part("p1", game, k), "rb"))
    if start == "100k":
        T, (R, m) = 100_000, p1["state100k"]
    else:
        T, R, m = p1["stateT"]
    c, theta = ARMS[arm]
    R = [a * c for a in R]
    F = M.fixed_point(eng, R, m, theta)
    row = {"game": game, "copy": k, "start": start, "T": T, "arm": arm, "nc_start": M.Run.at(eng, R, m, T, theta).nash_conv()}
    row.update(map_row(eng, F))
    r = M.Run.at(eng, R, m, T, theta)
    n, every = 500_000, 100
    ts, ncs, hist, flips = [], [], [], 0
    seen = M.support(eng, r.sigma())
    ks = on_infosets(eng, F.on)
    for i in range(1, n + 1):
        r.step()
        if i % every == 0:
            ts.append(i)
            ncs.append(r.nash_conv())
        if i % 9 == 0 and i <= 20_000 or i % 999 == 0:   # odd gaps, so a period of two shows as a change
            on = M.support(eng, r.sigma())
            flips += not all(np.array_equal(a, b) for a, b in zip(on, seen))
            seen = on
        if i in (100, 1000, 10_000) or i % 100_000 == 0:
            S = M.sums(eng, r.R, [0 * a for a in r.m])
            h = M.Local(eng, F.on, F.s, S, theta).svd()
            hist.append({"game": game, "copy": k, "start": start, "arm": arm, "passes": i, "h_max": h[0], "h_min": h[-1],
                         "S_geomean": logmean(np.concatenate([S[p][ks[p]] for p in (0, 1)]) / eng.range)})
    ts, ncs = np.array(ts), np.array(ncs)
    good = ncs > 1e-14
    w = (ts > n - 300_000) & good
    row["slope"], row["r2"] = M.slope(ts[w], ncs[w]) if w.sum() > 100 else (np.nan, np.nan)
    row["fit_from"], row["fit_to"] = (int(ts[w][0]), int(ts[w][-1])) if w.any() else (0, 0)
    amp, rest = F.modes(R, m)
    if row["unstable_modes"] == 0 and w.any():
        lin = F.curve(amp, rest, ts[w][::5])
        row["rate_curve"], row["r2_curve"] = M.slope(ts[w][::5], lin)
    else:
        row["rate_curve"] = row["r2_curve"] = np.nan
    row.update({"nc_end": ncs[-1], "nc_max": ncs.max(), "support_changes_seen": flips, "seconds": time.process_time() - t0})
    save(out, {"row": row, "hist": hist, "nc": [{"game": game, "copy": k, "start": start, "arm": arm, "passes": int(t), "nc": v}
                                                for t, v in zip(ts, ncs) if t % 500 == 0]})
    print(f"{game} x{k} {start} {arm}: slope {row['slope']:.4f} (r2 {row['r2']:.3f}) map slowest {row['rate_slowest']:.4f} curve {row['rate_curve']:.4f} "
          f"h_max {row['h_max']:.3f} -> {hist[-1]['h_max'] if hist else np.nan:.3f} [{row['seconds']:.0f}s]", flush=True)
    return args


def settled_games():
    r = pd.read_csv(RESULTS / "t03-runs.csv.gz")
    r = r[r.rule == "pdcfr+"]
    return r[r.t_settle <= r.iterations * 2 / 3].set_index("game")


def p4_one(args):
    game, k = args
    out = part("p4", game, k)
    if out.exists():
        return args
    t0 = time.process_time()
    rec = settled_games().loc[game]
    eng = M.engine(game, k)
    end = int(rec.converged) if np.isfinite(rec.converged) else 1_000_000
    every = 1 if end <= 30_000 else 10
    r = M.Run(eng)
    ts, ncs, ring = [], [], []
    flips, last_flip = None, 0
    states = {}
    grid = sorted({int(x) for x in np.unique(np.round(np.logspace(1, np.log10(end), 60)))} | {end})
    first = None
    n = [px.n for px in eng.px]
    lf = [np.zeros(x, int) for x in n]
    prev = None
    while r.t < end:
        r.step()
        sig = r.sigma()
        now = [s > 1e-9 for s in sig]
        if prev is not None:
            for p in (0, 1):
                ch = now[p] != prev[p]
                if ch.any():
                    lf[p][ch] = r.t
        prev = now
        if r.t % every == 0:
            nc = eng.nash_conv([eng.px[p].plan(s) for p, s in enumerate(sig)]) / eng.range
            ts.append(r.t)
            ncs.append(nc)
            if first is None and nc <= 1e-13:
                first = r.t
                states["end"] = (r.t, [a.copy() for a in r.R], [a.copy() for a in r.m])
        if r.t in grid:
            states[r.t] = (r.t, [a.copy() for a in r.R], [a.copy() for a in r.m])
    if "end" not in states:
        states["end"] = (r.t, r.R, r.m)
    # T_settle as topic 03 defines it, over the infosets the last strategy reaches by its own play
    x = r.plans()
    tr = t03.tracked(eng, x)
    settle = max(int(np.where(tr[p], lf[p], 0).max()) for p in (0, 1))
    T_end = first or r.t
    ts, ncs = np.array(ts), np.array(ncs)
    tail = (ts >= settle) & (ts <= T_end)
    row = {"game": game, "copy": k, "t_settle_recorded": int(rec.t_settle), "t_settle": settle, "T_end": T_end, "converged": first is not None,
           "tail_passes": T_end - settle}
    if tail.sum() > 10:
        row["tail_decades"] = float(np.log10(ncs[tail][0]) - np.log10(max(ncs[tail][-1], 1e-17)))
        half = tail & (ts >= settle + (T_end - settle) / 2)
        row["slope"], row["r2"] = M.slope(ts[half], np.maximum(ncs[half], 1e-17))
        row["fit_passes"] = int(ts[half][-1] - ts[half][0])
        row["fit_decades"] = row["slope"] * row["fit_passes"] / 1e5
    _, R, m = states["end"]
    try:
        F = M.fixed_point(eng, R, m)
        row.update(map_row(eng, F))
        eqn = eng.nash_conv(F.x) / eng.range
        row["nc_fixed_point"] = eqn
        # the map's own curve over the fit window, from the kept state nearest after its start
        cand = [t for t in states if t != "end" and settle + (T_end - settle) / 2 <= t < T_end]
        if cand:
            t1 = min(cand)
            _, R1, m1 = states[t1]
            G = M.fixed_point(eng, R1, m1, on=F.on)
            amp, rest = G.modes(R1, m1)
            tt = ts[(ts > t1) & (ts <= T_end)]
            tt = tt[:: max(1, len(tt) // 400)]
            lin = G.curve(amp, rest, tt - t1)
            ok = lin > 1e-17
            row["curve_from"] = t1
            row["rate_curve"], _ = M.slope(tt[ok], lin[ok])
            real = ncs[np.isin(ts, tt[ok])]
            row["slope_same_passes"], _ = M.slope(tt[ok], np.maximum(real, 1e-17))
    except (AssertionError, np.linalg.LinAlgError, ValueError) as e:
        row["map_error"] = repr(e)[:200]
    row["seconds"] = time.process_time() - t0
    keep = (ts >= settle) & (ts <= T_end)
    step = max(1, int(keep.sum() // 1500))
    save(out, {"row": row, "nc": [{"game": game, "copy": k, "t": int(t), "nc": v} for t, v in zip(ts[keep][::step], ncs[keep][::step])]})
    print(f"{game} x{k}: settle {settle} (recorded {int(rec.t_settle)}) end {T_end} slope {row.get('slope', np.nan):.3g} map {row.get('rate_slowest', np.nan):.3g} "
          f"curve {row.get('rate_curve', np.nan):.3g} [{row['seconds']:.0f}s] {row.get('map_error', '')}", flush=True)
    return args


def pooled(fn, tasks, jobs):
    """At most `jobs` workers, fewer while the rest of the machine is busy (experiments/rep_shift.py's `allowed`,
    asked again every 20 s): a task starts only while the running ones are under the allowance"""
    import rep_shift
    todo, running, last, room = list(tasks), [], 0.0, 1
    with Pool(jobs, initializer=t03.lower_priority) as pool:
        while todo or running:
            for r in [r for r in running if r.ready()]:
                r.get()
                running.remove(r)
            if todo and time.time() - last > 20:
                room, last = min(jobs, rep_shift.allowed(len(running))), time.time()
            while todo and len(running) < room:
                running.append(pool.apply_async(fn, (todo.pop(0),)))
            time.sleep(0.5)


def write(name, rows, digits=None):
    df = pd.DataFrame(rows)
    f = RESULTS / f"{name}.csv"
    df.to_csv(f, index=False, float_format=digits)
    import gzip
    import shutil
    with open(f, "rb") as a, open(f"{f}.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as b:
        shutil.copyfileobj(a, b)
    print(f"{f.name}: {len(df)} rows, {Path(str(f) + '.gz').stat().st_size / 1e6:.2f} MB gz")


def collect():
    def load(kind):
        return [pickle.load(open(f, "rb")) for f in sorted((PARTS / kind).glob("*.pkl"))] if (PARTS / kind).exists() else []
    p1 = load("p1")
    if p1:
        write("t18-p1", [x["row"] for x in p1])
        write("t18-p1-sums", [y for x in p1 for y in x["S"]], "%.9g")
        write("t18-p1-spectrum", [y for x in p1 for y in x["hist"]])
        write("t18-p1-modes", [y for x in p1 for y in x["modes"]])
        write("t18-p1-nc", [y for x in p1 for y in x["nc"]], "%.8g")
        write("t18-p1-curve", [y for x in p1 for y in x["lin"]], "%.8g")
        rec = pd.read_csv(RESULTS / "t03-runs-traces.csv.gz")
        rec = rec[rec.rule == "pdcfr+"].set_index(["game", "t"]).nc
        rows = []
        for x in p1:
            if x["row"]["copy"] == "1":
                g = x["row"]["game"]
                d = [abs(nc - rec[(g, t)]) for t, nc in x["trace"] if (g, t) in rec.index]
                rel = [abs(nc / rec[(g, t)] - 1) for t, nc in x["trace"] if (g, t) in rec.index and rec[(g, t)] > 0]
                rows.append({"game": g, "checkpoints": len(d), "max_abs_difference": max(d), "max_rel_difference": max(rel)})
        write("t18-p1-trace", rows)
    ext = load("extend")
    if ext:
        write("t18-extend", [x["row"] for x in ext])
        write("t18-extend-nc", [y for x in ext for y in x["nc"]], "%.8g")
        write("t18-extend-amps", [y for x in ext for y in x["amps"]], "%.6g")
    arms = load("arms")
    if arms:
        write("t18-arms", [x["row"] for x in arms])
        write("t18-arms-spectrum", [y for x in arms for y in x["hist"]])
        write("t18-arms-nc", [y for x in arms for y in x["nc"]], "%.6g")
    p4 = load("p4")
    if p4:
        for x in p4:                                  # parts from before this column: the counts agree, so it is the same number
            if x["row"].get("neutral_map") == x["row"].get("neutral_game"):
                x["row"].setdefault("rate_slowest_game_count", x["row"].get("rate_slowest"))
        write("t18-p4", [x["row"] for x in p4])
        write("t18-p4-nc", [y for x in p4 for y in x["nc"]], "%.6g")


def main():
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if what == "p1":
        pooled(p1_one, [(g, k) for k in COPIES for g in M.SEVEN], jobs)
    elif what == "extend":
        pooled(extend_one, M.SEVEN, jobs)
    elif what == "arms":
        pooled(arm_one, [(g, k, s, a) for s, ks in (("100k", COPIES), ("end", COPIES[:1])) for k in ks for g in M.SEVEN for a in ARMS], jobs)
    elif what == "p4":
        s = settled_games().sort_values("seconds", ascending=False)
        pooled(p4_one, [(g, k) for k in COPIES for g in s.index], jobs)
    elif what != "collect":
        raise SystemExit(__doc__)
    collect()


if __name__ == "__main__":
    main()
