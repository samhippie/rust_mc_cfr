"""Topic 21, P1: where the remaining error of UCF (and GTPOOL) sits on the two games no rule reliably solves

    python experiments/t21_map.py runs     UCF and GTPOOL on the ten tie-breaking copies, states at 10,000, 50,000 and 200,000
    python experiments/t21_map.py motion   how the strategies still move there (after runs) -> results/t21-motion.csv
    python experiments/t21_map.py map      the swap test at each of them -> results/t21-map.csv (per run) and t21-infosets.csv.gz

The strategy tested is the run's answer (the better of the average and the last restart point), which is what is scored. References:
`nearest`, the equilibrium at the least L1 distance from it in sequence form (one LP per player, solved again on its final basis), and
`interior`, a relative-interior equilibrium (topic 01's, the same for every copy). An infoset the reference doesn't reach keeps the
run's own strategy. Fault of an infoset: the fall in NashConv when it alone is swapped (swap_test.py). The worst 10% of the infosets
with two or more actions are then swapped together. Controls: 200 random sets with the same total reach (both playing the answer,
within 5%) and 200 with the same number of infosets. An infoset alternates where, over the last 100 passes, the played strategy's step
points against the step before (steps shorter than 1e-12 don't count) on at least 80% of them.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.optimize._highspy._core as hc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swap_test  # noqa: E402
from t21_runs import GAMES, HOME, LOW, ROOT, RULES, SEEDS, tree  # noqa: E402

RUN = os.environ.get("T21_RUN", str(HOME / "bin" / "t21_run-cfd108f+t21.exe"))
STATES = HOME / "states"
JOBS = int(os.environ.get("JOBS", 10))
BUDGETS = [10000, 50000, 200000]
WINDOW = 102                                                                          # 100 pairs of steps
UNREACHED = 1e-9
WORST = 0.1


# ---- the nearest equilibrium

def lp(M, cost, lower, upper, rl, ru):
    """min cost.z, lower <= z <= upper, rl <= Mz <= ru; the solution solved again on its basis"""
    M = M.tocsc()
    M.sort_indices()
    h = hc._Highs()
    for k, v in (("output_flag", False), ("threads", 1), ("parallel", "off"), ("primal_feasibility_tolerance", 1e-10), ("dual_feasibility_tolerance", 1e-10),
                 ("small_matrix_value", 1e-12), ("solver", "simplex")):
        h.setOptionValue(k, v)
    p, inf = hc.HighsLp(), hc.kHighsInf
    p.num_row_, p.num_col_ = M.shape
    p.col_cost_, p.col_lower_, p.col_upper_ = cost, np.clip(lower, -inf, inf), np.clip(upper, -inf, inf)
    p.row_lower_, p.row_upper_ = np.clip(rl, -inf, inf), np.clip(ru, -inf, inf)
    a = p.a_matrix_
    a.format_, a.num_row_, a.num_col_ = hc.MatrixFormat.kColwise, *M.shape
    a.start_, a.index_, a.value_ = M.indptr.astype(np.int32), M.indices.astype(np.int32), M.data
    h.passModel(p)
    h.run()
    assert h.getModelStatus() == hc.HighsModelStatus.kOptimal, h.modelStatusToString(h.getModelStatus())
    s, b, B = h.getSolution(), h.getBasis(), hc.HighsBasisStatus
    z = np.array(s.col_value)
    cs, rs = list(b.col_status), list(b.row_status)
    C, R = np.array([i for i, x in enumerate(cs) if x == B.kBasic]), np.array([i for i, x in enumerate(rs) if x != B.kBasic])
    fixed = np.array([0.0 if x == B.kBasic else (upper[i] if x == B.kUpper else lower[i] if np.isfinite(lower[i]) else 0.0) for i, x in enumerate(cs)])
    if len(C) != len(R):
        return z, False
    want = np.array([ru[i] if rs[i] == B.kUpper or not np.isfinite(rl[i]) else rl[i] for i in R]) - M[R] @ fixed
    K = M[R][:, C].tocsc()
    try:
        lu = splu(K)
        y = lu.solve(want)
        for _ in range(3):
            y += lu.solve(want - K @ y)
    except RuntimeError:
        return z, False
    new = fixed.copy()
    new[C] = y
    return (new, True) if np.isfinite(y).all() and np.abs(new - z).max() < 1e-5 * (1 + np.abs(z).max()) else (z, False)


class Equilibria:
    """Player p's equilibrium strategies in sequence form: variables x (p's sequences) and u (the opponent's infoset values, the empty sequence's last)"""

    def __init__(self, S, p):
        self.S, self.p, o = S, p, 1 - p
        ns = S.ns
        self.mine = np.flatnonzero(S.seq_player == p)                                 # slots, the empty sequence last
        his = np.flatnonzero(S.seq_player == o)
        I, J = np.flatnonzero(S.player == p), np.flatnonzero(S.player == o)
        at, ro, cj = (np.full(n, -1) for n in (ns + 2, ns + 2, S.NI))
        at[self.mine], ro[his], cj[J] = np.arange(len(self.mine)), np.arange(len(his)), np.arange(len(J))
        self.n, self.m = len(self.mine), len(J) + 1
        ci = np.full(S.NI, -1)
        ci[I] = np.arange(len(I))
        s = self.mine[:-1]
        E = sp.coo_matrix((np.r_[np.ones(len(s)), -np.ones(len(I)), 1.0], (np.r_[ci[S.seq_inf[s]], np.arange(len(I)), len(I)], np.r_[at[s], at[S.parent[I]], at[ns + p]])), shape=(len(I) + 1, self.n))
        t = his[:-1]
        F = sp.coo_matrix((np.r_[np.ones(len(t)), 1.0, -np.ones(len(J))], (np.r_[ro[t], ro[ns + o], ro[S.parent[J]]], np.r_[cj[S.seq_inf[t]], len(J), np.arange(len(J))])), shape=(len(his), self.m))
        P = S.pay[o][his][:, self.mine]
        self.f = 100.0 / np.abs(P.data).max()
        self.M = sp.vstack([sp.hstack([E, sp.csr_matrix((len(I) + 1, self.m))]), sp.hstack([-P * self.f, F])]).tocsr()  # Ex = e, Fu - Px >= 0
        self.rl = np.r_[np.zeros(len(I)), 1.0, np.zeros(len(his))]
        self.ru = np.r_[np.zeros(len(I)), 1.0, np.full(len(his), np.inf)]
        lo, hi = np.r_[np.zeros(self.n), np.full(self.m, -np.inf)], np.full(self.n + self.m, np.inf)
        z, _ = lp(self.M, np.r_[np.zeros(self.n + self.m - 1), 1.0], lo, hi, self.rl, self.ru)
        self.top = z[-1]                                                              # the opponent's value, times f

    def nearest(self, x0):
        """The equilibrium strategy with the least sum of |x - x0| (x0 per sequence in S's numbering)"""
        n, m = self.n, self.m
        D = sp.hstack([sp.identity(n), sp.csr_matrix((n, m)), -sp.identity(n), sp.identity(n)])
        M = sp.vstack([sp.hstack([self.M, sp.csr_matrix((self.M.shape[0], 2 * n))]), D])
        x = x0[self.mine]
        up = np.r_[np.full(n + m - 1, np.inf), self.top + 1e-12 * max(1.0, abs(self.top)), np.full(2 * n, np.inf)]
        z, exact = lp(M, np.r_[np.zeros(n + m), np.ones(2 * n)], np.r_[np.zeros(n), np.full(m, -np.inf), np.zeros(2 * n)], up, np.r_[self.rl, x], np.r_[self.ru, x])
        return np.maximum(z[:n], 0.0), exact


def behaviour(S, plan, sigma):
    """A strategy from a sequence-form plan (both players); an infoset the plan doesn't reach keeps sigma. Also which ones those are"""
    tot = np.add.reduceat(plan[:S.ns], S.off[:-1])
    far = tot <= UNREACHED
    q = S.seq_inf[:-2]
    return np.where(far[q], sigma, plan[:S.ns] / np.where(far, 1.0, tot)[q]), far


def interior(game):
    """Topic 01's relative-interior equilibrium, moved to the nearest exact one, as a plan over the tree's slots, kept in HOME"""
    f = HOME / f"interior-{game}.npy"
    if not f.exists():
        import t04_reveal as t04
        from t21_runs import LAB
        t04.LAB = LAB
        g, S = t04.Original(GAMES[game], rough=False), swap_test.SeqForm.from_tree(tree(game, 0))
        s = np.zeros(S.ns)
        for p in (0, 1):
            tp = g.game.tp[p]
            for i, v in zip(tp.ids, tp.behaviour(g.star_int[p])):
                s[S.off[i]:S.off[i + 1]] = v
        x = S.plan(s)
        rough = S.nash_conv(s) / S.range
        for p in (0, 1):                                                              # topic 01's LPs leave about 1e-9; the nearest exact equilibrium takes it out
            e = Equilibria(S, p)
            x[e.mine] = e.nearest(x)[0]
        left = S.nash_conv(behaviour(S, x, s)[0]) / S.range
        print(f"{game}: interior equilibrium at {rough:.1e}, {left:.1e} once moved by {np.abs(x - S.plan(s)).sum():.1e}")
        assert left < 1e-13
        np.save(f, x)
    return np.load(f)


# ---- the swap test

def test(S, sigma, plan, rng, draws=200):
    """One strategy against one reference plan: a summary and the per-infoset table"""
    ref, far = behaviour(S, plan, sigma)
    R, real = S.range, S.real
    nc, floor = S.nash_conv(sigma) / R, S.nash_conv(ref) / R
    fault = np.nan_to_num(S.single_swaps(sigma, ref)) / R
    fault[~real] = 0.0
    self_play, vs_br, own = S.reaches(sigma)
    ids = np.flatnonzero(real)
    order = ids[np.argsort(-fault[ids], kind="stable")]
    k = int(np.ceil(WORST * len(ids)))

    def share(chosen):
        mask = np.zeros(S.NI, bool)
        mask[chosen] = True
        return S.group(sigma, ref, mask) / R / (nc - floor)

    worst = order[:k]
    out = {"nash_conv": nc, "floor": floor, "infosets": len(ids), "swapped": k, "share": share(worst), "share_all": share(ids), "single_sum": fault[worst].sum() / (nc - floor),
           "best_single": fault[worst[0]] / (nc - floor), "positive": int((fault > 1e-3 * (nc - floor)).sum()), "unreached": int(far[ids].sum()), "unreached_worst": int(far[worst].sum()),
           "reach_worst": self_play[worst].sum(), "reach_all": self_play[ids].sum(), "distance": np.abs(S.plan(sigma) - np.r_[plan[:S.ns], 1.0, 1.0]).sum()}
    for q in (0.05, 0.2, 0.3, 0.5):
        out[f"share_{q:g}"] = share(order[: int(np.ceil(q * len(ids)))])
    same, count, sizes = [], [], []
    goal = out["reach_worst"]
    for _ in range(draws):
        for _ in range(200):                                                          # add infosets in random order while they fit; keep it if it ends within 5%
            left, chosen = goal, []
            for i in rng.permutation(ids):
                if self_play[i] <= left * 1.0 + 0.05 * goal:
                    chosen.append(i)
                    left -= self_play[i]
                    if left <= 0.0:
                        break
            if abs(left) <= 0.05 * goal:
                break
        same.append(share(np.array(chosen)))
        sizes.append(len(chosen))
        count.append(share(rng.choice(ids, k, replace=False)))
    out.update({"random_reach": np.median(same), "random_reach_95": np.quantile(same, .95), "random_reach_size": np.median(sizes), "random_count": np.median(count), "random_count_95": np.quantile(count, .95)})
    ahead, share_ahead, back, share_back = joint(S, sigma, ref)
    out.update({"forward": len(ahead), "forward_share": share_ahead, "backward": len(back), "backward_share": share_back, "backward_players": f"{(S.player[back] == 0).sum()}+{(S.player[back] == 1).sum()}",
                "changed": int(((np.add.reduceat(np.abs(ref - sigma), S.off[:-1]) * own > 1e-9) & real).sum())})
    rank = np.zeros(S.NI, int)
    rank[order] = np.arange(1, len(ids) + 1)
    return out, pd.DataFrame({"infoset": ids, "player": S.player[ids] + 1, "depth": S.depth[ids], "fault": fault[ids], "rank": rank[ids], "reach": self_play[ids], "reach_br": vs_br[ids], "own_reach": own[ids], "unreached": far[ids], "backward": np.isin(ids, back), "change": np.add.reduceat(np.abs(ref - sigma), S.off[:-1])[ids]})


def joint(S, sigma, ref):
    """Added after a first trial, since the infosets' faults are coupled. `forward`: swap the infoset that helps most, again and again, until none does.
    `backward`: from everything swapped, take back the infoset that is missed least while at least 80% of NashConv stays removed; what is left is a set
    that does it together (not surely the smallest). Returns both sets in the order chosen, and the shares"""
    nc, q = S.nash_conv(sigma), S.seq_inf[:-2]
    cur, ahead = sigma.copy(), []
    while True:
        f = np.nan_to_num(S.single_swaps(cur, ref))
        j = int(f.argmax())
        if f[j] <= 1e-6 * nc:
            break
        cur = np.where(q == j, ref, cur)
        ahead.append(j)
    share = 1 - S.nash_conv(cur) / nc
    moved = np.maximum.reduceat(np.abs(ref - sigma), S.off[:-1]) * S.own_reach(np.maximum(S.plan(sigma), S.plan(ref)))
    inside = S.real & (moved > 0)
    cur = np.where(inside[q], ref, sigma)
    while inside.any():
        f = np.where(inside, np.nan_to_num(S.single_swaps(cur, sigma), nan=0.0), -np.inf)
        j = int(f.argmax())
        if 1 - (S.nash_conv(cur) - f[j]) / nc < 0.8:
            break
        inside[j] = False
        cur = np.where(q == j, sigma, cur)
    return np.array(ahead, int), share, np.flatnonzero(inside), 1 - S.nash_conv(cur) / nc


def read(stem):
    """The states t21_run wrote: per budget its row and arrays"""
    c, out, at = pd.read_csv(f"{stem}.csv"), [], 0
    b = np.fromfile(f"{stem}.bin", "<f8")
    for budget, x in c.groupby("budget"):
        N, M, W = int(x.infosets.iloc[0]), int(x.slots.iloc[0]), len(x)
        got = {}
        for k in ("answer", "average", "last"):
            got[k] = b[at:at + M]
            at += M
        per = b[at:at + W * (3 * N + 3 * M)].reshape(W, -1)
        at += per.size
        for j, k in enumerate(("pace", "k", "scale")):
            got[k] = per[:, j * N:(j + 1) * N]
        for j, k in enumerate(("played", "instant", "regret")):
            got[k] = per[:, 3 * N + j * M:3 * N + (j + 1) * M]
        out.append((int(budget), x.iloc[-1], got))
    assert at == len(b)
    return out


def flips(S, played):
    """Per infoset, the share of the recorded passes whose step points against the step before"""
    d = np.diff(played, axis=0)
    dot, size = np.add.reduceat(d[1:] * d[:-1], S.off[:-1], axis=1), np.sqrt(np.add.reduceat(d * d, S.off[:-1], axis=1))
    return ((dot < 0) & (size[1:] > 1e-12) & (size[:-1] > 1e-12)).mean(0), size.mean(0)


def one_map(job):
    game, seed, rule = job
    swap_test.lower_priority()
    t0 = time.process_time()
    S = swap_test.SeqForm.from_tree(tree(game, seed))
    sets = [Equilibria(S, p) for p in (0, 1)]
    inner = interior(game)
    rows, tables = [], []
    for budget, info, got in read(STATES / f"{game}-{seed}-{rule}"):
        sigma = got["answer"]
        x, near, exact = S.plan(sigma), np.zeros(S.ns + 2), True
        for e in sets:
            near[e.mine], ok = e.nearest(x)
            exact &= ok
        turn, step = flips(S, got["played"])
        for name, plan in (("nearest", near), ("interior", inner)):
            r, t = test(S, sigma, plan, np.random.default_rng(seed))
            turns = turn[t.infoset.to_numpy()]
            worst = t["rank"] <= r["swapped"]
            assert abs(r["nash_conv"] - info.nash_conv / S.range) < 1e-9 * r["nash_conv"] + 1e-15, (r["nash_conv"], info.nash_conv / S.range)
            r.update({"alternating": int((turns >= 0.8).sum()), "alternating_worst": int((turns[worst] >= 0.8).sum())})
            key = {"game": game, "seed": seed, "rule": rule, "budget": budget, "reference": name}
            rows.append({**key, "answer": info.answer, "restarts": info.restarts, "exact": exact, **r})
            tables.append(t.assign(turn=turns, step=step[t.infoset.to_numpy()], sum=np.add.reduceat(np.maximum(got["regret"][-1], 0), S.off[:-1])[t.infoset.to_numpy()], pace=got["pace"][-1][t.infoset.to_numpy()], **key))
    print(game, seed, rule, f"{time.process_time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows).assign(seconds=time.process_time() - t0), pd.concat(tables)


def runs(rules=("UCF", "GTPOOL")):
    STATES.mkdir(exist_ok=True)

    def one(job):
        game, seed, rule = job
        stem = STATES / f"{game}-{seed}-{rule}"
        if not Path(f"{stem}.csv").exists():
            t = time.time()
            subprocess.run([RUN, f"file:{tree(game, seed)}", RULES[rule], ",".join(map(str, BUDGETS)), str(WINDOW), str(stem)], check=True, capture_output=True, creationflags=LOW)
            return time.time() - t
        return 0.0

    t = time.time()
    with ThreadPoolExecutor(JOBS) as pool:
        spent = sum(pool.map(one, [(g, s, r) for g in GAMES for s in SEEDS for r in rules]))
    print(f"runs: {time.time() - t:.0f} s here, {spent / 3600:.2f} core-hours")


def motion():
    """Per run and budget: the infosets whose strategy still moves, their mean step, how many alternate, how many flip as growth's trigger reads it
    (the regret increment against the pass before, over the actions either pass played, on 8 of 10), restarts so far"""
    rows = []
    for g in GAMES:
        for s in SEEDS:
            S = swap_test.SeqForm.from_tree(tree(g, s))
            for rule in ("UCF", "GTPOOL"):
                for budget, info, got in read(STATES / f"{g}-{s}-{rule}"):
                    x, inst = got["played"], got["instant"]
                    turn, step = flips(S, x)
                    on = (x[1:] > 0) | (x[:-1] > 0)
                    trig = (np.add.reduceat(np.where(on, inst[1:] * inst[:-1], 0.0), S.off[:-1], axis=1) < 0).mean(0)
                    m = step > 1e-12
                    mid = (lambda v: float(np.median(v[m]))) if m.any() else (lambda v: np.nan)
                    rows.append({"game": g, "seed": s, "rule": rule, "budget": budget, "moving": int(m.sum()), "step": mid(step), "alternating": int((turn[m] >= 0.8).sum()), "flipping": int((trig[m] >= 0.8).sum()),
                                 "turn": mid(turn), "flip": mid(trig), "pace_1": float((got["pace"][-1][m] >= 0.999).mean()) if m.any() else np.nan, "nash_conv": info.nash_conv / S.range, "nash_conv_last": info.nash_conv_last / S.range,
                                 "restarts": info.restarts, "answer": info.answer})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "t21-motion.csv", index=False)


def maps():
    for g in GAMES:
        interior(g)
    jobs = [(g, s, r) for g in GAMES for s in SEEDS for r in ("UCF", "GTPOOL")]
    with ProcessPoolExecutor(JOBS) as pool:
        got = list(pool.map(one_map, jobs))
    d, t = (pd.concat([x[k] for x in got], ignore_index=True) for k in (0, 1))
    d.to_csv(ROOT / "results" / "t21-map.csv", index=False)
    t.to_csv(ROOT / "results" / "t21-infosets.csv.gz", index=False)
    print(f"{d.groupby(['game', 'seed', 'rule']).seconds.first().sum() / 3600:.2f} core-hours")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"runs": runs, "map": maps, "motion": motion}[s]()
