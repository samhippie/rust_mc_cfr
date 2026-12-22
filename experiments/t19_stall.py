"""Topic 19, P1, P1a and P1b: the seven games at the stall under R/sparse

    python experiments/t19_stall.py run [JOBS]    -> parts on F:
    python experiments/t19_stall.py collect       -> results/t19-stall.csv, -modes, -swap, -group (.csv.gz)

Reads the windows t19_ladder.py recorded at scale 1 (its last 200 passes before the budget, cut to the last stretch without a
restart): the four games of the 69 at 20,000 and 50,000, the three of half B at 5,000, and the comparison games at the same
budgets, both copies.

modes   the closed form at the midpoint of the stretch's last two iterates, on every action those two play (`left_out` counts the
        actions, played on other passes of the stretch, that this leaves out). What swings: the played sums z+ = max(R + m, 0) after each pass, in the coordinates
        T^(1/2) in which the map splits. A mode's share is its part of the total variance over the passes, both players
        together; `off` is what lies in no mode (scales and moves inside the equilibrium set).
fit     R2 of each pass's regrets, predicted by the map from the strategies the pass uses: 1 - |r - r_lin|^2 / |r|^2 in the same
        coordinates, over the stretch. `fit_z` predicts them from R + m without the clipping at 0.
period  share of the actions' strategy variance that a strict alternation explains: 1 - var(s(t+2) - s(t)) / (2 var(s))
swap    experiments/swap_test.py on the last iterate and on the run's answer. Reference 1: the equilibrium nearest to the strategy
        (L1 in the plans, one LP per player); reference 2: UCF's answer at 50,000. Check of each reference: insert only its rows
        at infosets its own player does not reach, and see whether NashConv rises.
gain    of an infoset: the largest singular value of its own rows (columns) of H; see `modes`
group   all infosets that alternate (an action's support status changes on at least half of the stretch's last 40 passes, or its
        strategy alternates by more than 1e-6 with `period` of the infoset above 0.9) swapped at once, against 200 random sets of as
        many played infosets with the same reach profile (matched one by one on own reach x opponent-and-chance reach).
"""

import pickle
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swap_test as W  # noqa: E402
import t19_ladder as D  # noqa: E402
from t19_long import prune  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

M, Q, t03 = D.M, D.Q, D.t03
W.LAB = D.LAB
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + D.TAIL
EDGE = 2 / 3


def stall_budgets(game):
    base = {v: k for k, v in D.AGAINST.items()}.get(game, game)
    return [5000] if base in D.HALF_B else [20000, 50000]


def series(eng, w):
    """Per player, the strategies after each pass of the stretch (passes x sequences)"""
    s = [w.sigma(i) for i in range(len(w))]
    return [np.stack([x[p] for x in s]) for p in (0, 1)]


def alternating(eng, sig, most=40):
    """Per player and infoset: does it alternate, how much of its variance period 2 explains, how far it moves, how often a support
    status changes (most over its actions)"""
    out = []
    for p in (0, 1):
        px = eng.px[p]
        s = sig[p][-most - 1:]
        fl = ((s[1:] > D.TAU) != (s[:-1] > D.TAU)).sum(0)
        var = ((s - s.mean(0)) ** 2).mean(0)
        two = ((s[2:] - s[:-2]) ** 2).mean(0) / 2 if len(s) > 2 else var
        a = lambda v: np.add.reduceat(v[1:], px.red)  # noqa: E731
        V, T2 = a(var), a(two)
        amp = np.maximum.reduceat(np.abs(s[1:] - s[:-1]).max(0)[1:], px.red) if len(s) > 1 else np.zeros(len(px.lens))
        fr = np.maximum.reduceat(fl[1:], px.red)
        period = np.where(V > 0, 1 - T2 / np.where(V > 0, V, 1.0), 0.0)
        flick = fr >= (len(s) - 1) / 2
        out.append({"on": flick | ((amp > 1e-6) & (period > 0.9)), "flicker": flick, "period": period, "move": amp, "variance": V})
    return out


def modes(eng, w):
    sig = series(eng, w)
    on = [np.zeros(px.n, bool) for px in eng.px]
    for p in (0, 1):
        px = eng.px[p]
        for s in sig[p]:
            x = px.plan(s)
            on[p][1:] |= (s[1:] > D.TAU) & (x[px.seq_parent[1:]] > D.TAU)
    i = len(w) - 2
    mid = [(sig[p][i] + sig[p][i + 1]) / 2 for p in (0, 1)]
    S = [(a + b) / 2 for a, b in zip(w.sums(i), w.sums(i + 1))]
    # the map is taken at the midpoint, so an action the stretch played but neither of its last two iterates does has no place in it
    gone = 0
    for p in (0, 1):
        n = on[p].sum()
        on[p] &= mid[p] > 0
        on[p] = prune(eng, on)[p]
        gone += int(n - on[p].sum())
    L = M.Local(eng, on, mid, S)
    L.svd()
    k = L.rank
    zs = [w.z(t) for t in range(len(w))]
    y = [np.stack([L.w[p] * np.maximum(z[p], 0.0)[L.idx[p]] for z in zs]) for p in (0, 1)]
    amp = [y[0] @ L.U[:, :k], y[1] @ L.Vt[:k].T]
    var = [a.var(0) for a in amp]
    total = sum(v.var(0).sum() for v in y)
    share = (var[0] + var[1]) / total if total > 0 else np.zeros(k)
    # the pass's regrets from the strategies it uses, against the map's K ds (coordinates T^(1/2) r)
    num = num_z = den = 0.0
    for t in range(len(w) - 1):
        z0, z1 = zs[t], None
        s0 = [sig[p][t] for p in (0, 1)]
        r = [w.m[p][t + 1] for p in (0, 1)]
        # player 0's regrets answer player 1's strategy from before the pass; player 1's answer player 0's new one
        x0new = eng.px[0].match(w.R[0][t + 1] + w.theta[0][t + 1] * w.m[0][t + 1])
        z0new = w.R[0][t + 1] + w.theta[0][t + 1] * w.m[0][t + 1]
        sums0 = eng.px[0].positive_sum(z0new)[eng.px[0].seq_inf[L.idx[0]]]
        sums1 = eng.px[1].positive_sum(z0[1])[eng.px[1].seq_inf[L.idx[1]]]
        own = [np.where(L.w[p] > 0, L.w[p] ** 2 * L.Sseq[p], 0.0) for p in (0, 1)]          # own reach of the infoset
        ds1 = own[1] * (s0[1][L.idx[1]] - L.s[1][L.idx[1]])
        ds0 = own[0] * (x0new[L.idx[0]] - L.s[0][L.idx[0]])
        lin = [L.K @ ds1, -(L.K.T @ ds0)]
        zz1 = own[1] * (z0[1][L.idx[1]] / np.where(sums1 > 0, sums1, 1.0) - L.s[1][L.idx[1]])
        zz0 = own[0] * (z0new[L.idx[0]] / np.where(sums0 > 0, sums0, 1.0) - L.s[0][L.idx[0]])
        linz = [L.K @ zz1, -(L.K.T @ zz0)]
        for p in (0, 1):
            a = L.w[p] * r[p][L.idx[p]]
            num += ((a - L.w[p] * lin[p]) ** 2).sum()
            num_z += ((a - L.w[p] * linz[p]) ** 2).sum()
            den += (a ** 2).sum()
    h = L.h[:k]
    o = np.argsort(-share)
    un = np.flatnonzero(h > EDGE)
    alt = alternating(eng, sig)
    d2 = [((sig[p][2:] - sig[p][:-2]) ** 2).mean(0).sum() / 2 for p in (0, 1)] if len(w) > 2 else [0, 0]
    vs = [sig[p].var(0).sum() for p in (0, 1)]
    row = {"passes": len(w), "left_out": gone, "support_p1": L.N[0], "support_p2": L.N[1], "h_max_played": h[0], "modes_above_edge": len(un), "modes": k,
           "share_unstable": float(share[un].sum()), "share_top_unstable": float(share[un].max(initial=0.0)), "share_top": float(share[o[0]]), "h_top": h[o[0]],
           "share_second": float(share[o[1]]), "h_second": h[o[1]], "share_off": float(1 - share.sum()), "fit": 1 - num / den, "fit_z": 1 - num_z / den,
           "period": 1 - sum(d2) / sum(vs) if sum(vs) > 0 else np.nan, "alternating_infosets": int(sum(a["on"].sum() for a in alt)),
           "flickering_infosets": int(sum(a["flicker"].sum() for a in alt)), "played_infosets": int(sum(len(np.unique(eng.px[p].seq_inf[L.idx[p]])) for p in (0, 1)))}
    rows = [{"mode": int(j) + 1, "h": h[j], "share": share[j]} for j in o[:8]]
    # an infoset's own gain: the largest singular value of H's rows (player 1's infoset: columns) at it, that is the h of a game in
    # which only this infoset of its player moves. It has the same edge, 2 / (1 + 2 theta), and theta does not enter it
    gains = {}
    for p in (0, 1):
        inf = eng.px[p].seq_inf[L.idx[p]]
        for k_ in np.unique(inf):
            B = L.H[inf == k_] if p == 0 else L.H[:, inf == k_].T
            G = B @ B.T
            gains[(p, int(k_))] = float(np.sqrt(max(np.linalg.eigvalsh(G)[-1], 0.0)))
    return row, rows, alt, gains


def matched_sets(rng, reach, pool, target, draws):
    """Random sets of as many infosets from `pool` as in `target`, each chosen among the ones nearest in log reach (the 10 nearest
    not yet taken)"""
    lr = np.log(np.maximum(reach, 1e-12))
    out = []
    for _ in range(draws):
        free = list(pool)
        take = []
        for i in rng.permutation(target):
            if not free:
                break
            near = np.argsort(np.abs(lr[free] - lr[i]), kind="stable")[:10]
            take.append(free.pop(int(rng.choice(near))))
        out.append(np.array(take, dtype=int))
    return out


def nearest(eng, co, sigma):
    """The equilibrium nearest to a strategy (L1 in each player's plan), as one vector over the slots"""
    new = []
    for p in (0, 1):
        px = eng.px[p]
        plan = eng.to_original(p, px.plan(co.split(sigma)[p]))
        for slack in (1e-11, 1e-10, 1e-9):
            try:
                x, _ = t03.nearest_equilibrium(eng.game, p, plan, slack)
                break
            except AssertionError:
                continue
        new.append(t03.clean_plan(px, eng.to_internal(p, x))[0])
    return co.join(new)


def one(args):
    game, k = args
    out = D.SCRATCH / "parts" / "stall"
    out.mkdir(parents=True, exist_ok=True)
    out = out / f"{t03.safe(game)}__{k}.pkl"
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    co = D.Coordinates(eng)
    pre = D.prefix("ladder", game, k, "1")
    stall = game in D.SEVEN
    rows, mode_rows, swap_rows, group_rows = [], [], [], []
    if stall:
        S = W.SeqForm.from_game(game if k == "1" else f"{game}+scale:{k}", D.LAB)
        ucf = D.prefix("ucf", game, k, "ucf")
        D.solve(ucf, game, k, UCF, [50000], 2)
        ref2 = S.normalise(np.fromfile(f"{ucf}.bin", dtype="<f8", count=S.ns))
    for b in stall_budgets(game):
        w = D.Window(pre, co, b)
        head = {"game": game, "copy": k, "budget": b}
        row, ms, alt, gains = modes(eng, w)
        # where the last stretch began: the recorded window may hold all of it or only its end
        row["stretch_longer_than_window"] = w.cut == 0
        row.update({"nc_answer": w.row.nash_conv / w.row.range, "nc_last": w.row.nash_conv_last / w.row.range, "stall": stall})
        rows.append({**head, **row})
        mode_rows += [{**head, **x} for x in ms]
        if not stall:
            continue
        group = np.array(sorted(int(co.ids[p][i]) for p in (0, 1) for i in np.flatnonzero(alt[p]["on"])), dtype=int)
        info = {int(co.ids[p][i]): (alt[p]["on"][i], alt[p]["flicker"][i], alt[p]["period"][i], alt[p]["move"][i], gains.get((p, i), np.nan)) for p in (0, 1) for i in range(len(alt[p]["on"]))}
        for what, sigma in (("last", w.last), ("answer", w.answer)):
            sigma = S.normalise(sigma)
            nc = S.nash_conv(sigma)
            for name, ref in (("nearest", S.normalise(nearest(eng, co, sigma))), ("ucf", ref2)):
                own = S.own_reach(S.plan(ref))
                dead = own <= 1e-12
                rise = -S.group(sigma, ref, dead) / S.range
                fault = S.single_swaps(sigma, ref) / S.range
                self_play, vs_br, own_s = S.reaches(sigma)
                order = np.argsort(-fault, kind="stable")
                for place, i in enumerate(order[:12]):
                    on, flick, period, move, gain = info.get(int(i), (False, False, np.nan, 0.0, np.nan))
                    swap_rows.append({**head, "profile": what, "reference": name, "place": place + 1, "infoset": f"P{S.player[i] + 1}I{i}", "fault": fault[i],
                                      "fault_share": fault[i] / (nc / S.range), "alternates": bool(on), "flickers": bool(flick), "period": period, "move": move, "gain": gain,
                                      "reach": self_play[i]})
                mask = np.zeros(S.NI, bool)
                mask[group] = True
                rng = np.random.default_rng(zlib.crc32(f"{game}|{k}|{b}|{what}|{name}".encode()))
                pool = np.flatnonzero(S.real & (own_s > 1e-9) & ~mask)
                ctl = []
                for take in matched_sets(rng, self_play, pool, group, 200):
                    mm = np.zeros(S.NI, bool)
                    mm[take] = True
                    ctl.append(S.group(sigma, ref, mm) / nc)
                group_rows.append({**head, "profile": what, "reference": name, "nc": nc / S.range, "nc_reference": S.nash_conv(ref) / S.range, "dead_rows_rise": rise,
                                   "infosets": len(group), "played": int((S.real & (own_s > 1e-9)).sum()), "group_share": S.group(sigma, ref, mask) / nc,
                                   "control_median": np.median(ctl), "control_p95": np.quantile(ctl, 0.95), "control_p05": np.quantile(ctl, 0.05),
                                   "single_positive_sum": np.maximum(fault, 0).sum() / (nc / S.range),
                                   "top_is_alternating": bool(mask[order[0]]), "top3_alternating": int(mask[order[:3]].sum()),
                                   "p1_all": S.group(sigma, ref, S.player == 0) / nc, "p2_all": S.group(sigma, ref, S.player == 1) / nc})
    for r in rows:
        r["seconds"] = time.process_time() - t0
    Q.save(out, (rows, mode_rows, swap_rows, group_rows, {}))
    print(game, k, [f"{r['budget']}: h {r['h_max_played']:.3f} top {r['share_top']:.2f}@{r['h_top']:.3f} fit {r['fit']:.3f}" for r in rows], f"[{time.process_time() - t0:.0f}s]", flush=True)
    return args


def collect():
    got = [pickle.load(open(f, "rb")) for f in sorted((D.SCRATCH / "parts" / "stall").glob("*.pkl"))]
    for i, name in enumerate(("t19-stall", "t19-stall-modes", "t19-stall-swap", "t19-stall-group")):
        Q.write(name, [x for g in got for x in g[i]], "%.7g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        Q.pooled(one, [(g, k) for k in D.COPIES for g in D.SEVEN + list(D.AGAINST.values())], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        collect()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
