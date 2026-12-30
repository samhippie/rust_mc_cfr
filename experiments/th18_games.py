"""Topic T18: Skewed rare-type stages=8 bounded-branching private-type stopping/escalation ladders.

Uses th14_games.py's exact payoff generator (K=4 private types, stages=8, nodes=785, NI=64, L=400,
exact range=2.0 normalization, deterministic LP screen rot>=1, free=(0,0), reach_last>=0.10),
modified ONLY by the skewed independent private-type prior:
    P_TYPE = (0.55, 0.25, 0.14, 0.06)   (sum == 1.0)
so each chance branch (t0, t1) has probability P_TYPE[t0] * P_TYPE[t1] in BOTH build_t29_dict
and build_th_game.

Also provides exact secondary-diagnostic evaluators (reusable by th18_read.py and independent recounters):
  - cond_expl_by_type(g_th, sigma, p_type): exact per-type conditional exploitability cond_expl(t)
    satisfying sum_{t=0}^3 p_type[t] * cond_expl(t) == NashConv identically (<= 1e-12).
  - dropped_metrics(g_th, sol, sigma_learned): fraction of LP-equilibrium-used actions
    (sol.sigma > 0.02 at LP-reached infosets) played at < 1e-3 and < 1e-2.

Fresh T18 seed block 981,000-982,999:
  - trial calibration: 1 game starting at 982,900 -> F:/claude-hdd-scratch/theory/T18/trial
  - fresh test games:  8 games starting at 981,000 -> F:/claude-hdd-scratch/theory/T18/games

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th18_games.py trial [--out F:/claude-hdd-scratch/theory/T18/trial]
    python th18_games.py build [--out F:/claude-hdd-scratch/theory/T18/games]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from th14_games import (  # noqa: E402
    K_TYPES,
    generate_raw_payoffs,
    infoset_index,
    one_hot,
    passes_screen,
)

STAGES = 8
N_TEST_GAMES = 8
P_TYPE = (0.55, 0.25, 0.14, 0.06)
assert len(P_TYPE) == K_TYPES and abs(sum(P_TYPE) - 1.0) <= 1e-12 and all(p > 0.0 for p in P_TYPE)

TEST_SEED_START = 981000
TEST_SEED_MAX = 981999
TRIAL_SEED_START = 982900
TRIAL_SEED_MAX = 982999
MAX_TRIED = 100

EXPECTED_NODES = 785
EXPECTED_NI = 64
EXPECTED_L = 400


def validate_p_type(p_type, k_types=K_TYPES):
    p = tuple(float(x) for x in p_type)
    if len(p) != k_types:
        raise ValueError(f"Expected {k_types} type probabilities, got {len(p)}")
    if any(x <= 0.0 for x in p):
        raise ValueError(f"All type probabilities must be > 0, got {p}")
    if abs(sum(p) - 1.0) > 1e-12:
        raise ValueError(f"Type probabilities must sum to 1.0, got sum={sum(p)}")
    return p


def build_t29_dict(stages, seed, k_types=K_TYPES, p_type=P_TYPE):
    """Build exact t29_learn.Game JSON dictionary with range == 2.0 and skewed independent P_TYPE."""
    p_type = validate_p_type(p_type, k_types)
    spec = generate_raw_payoffs(stages, seed, k_types=k_types)
    a_cnt = 2
    ni = 2 * stages * k_types
    player = [0] * ni
    before = [-1] * ni
    legal = [[0, 1] for _ in range(ni)]
    inputs = [None] * ni

    for k in range(stages):
        for p in (0, 1):
            for t in range(k_types):
                idx = infoset_index(p, k, t, k_types)
                player[idx] = p
                if k > 0:
                    prev_i = infoset_index(p, k - 1, t, k_types)
                    before[idx] = prev_i * a_cnt + 1  # reached via action 1 (escalate)
                inputs[idx] = [p] + one_hot(k, stages) + one_hot(t, k_types)

    assert len({tuple(x) for x in inputs}) == ni, "duplicate infoset inputs"

    chance, value, own = [], [], []
    for t0 in range(k_types):
        for t1 in range(k_types):
            chance_prob = float(p_type[t0] * p_type[t1])
            pref0, pref1 = [], []
            for k in range(stages):
                i0 = infoset_index(0, k, t0, k_types)
                i1 = infoset_index(1, k, t1, k_types)
                # (stop, stop)
                chance.append(chance_prob)
                value.append(spec["truce"][k][t0][t1])
                own.append([pref0 + [i0 * a_cnt + 0], pref1 + [i1 * a_cnt + 0]])
                # (stop, escalate)
                chance.append(chance_prob)
                value.append(spec["p1_win"][k][t0][t1])
                own.append([pref0 + [i0 * a_cnt + 0], pref1 + [i1 * a_cnt + 1]])
                # (escalate, stop)
                chance.append(chance_prob)
                value.append(spec["p0_win"][k][t0][t1])
                own.append([pref0 + [i0 * a_cnt + 1], pref1 + [i1 * a_cnt + 0]])
                # advance along (escalate, escalate)
                pref0 = pref0 + [i0 * a_cnt + 1]
                pref1 = pref1 + [i1 * a_cnt + 1]
            # showdown leaf
            chance.append(chance_prob)
            value.append(spec["show"][t0][t1])
            own.append([pref0, pref1])

    lo, hi = min(value), max(value)
    assert abs((hi - lo) - 2.0) <= 1e-12, f"normalized range != 2.0: {hi - lo}"

    return dict(
        game=f"ladder_s{stages}_{seed}",
        stages=stages,
        seed=int(seed),
        k_types=k_types,
        p_type=list(p_type),
        actions=a_cnt,
        player=player,
        before=before,
        legal=legal,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )


def build_th_game(stages, seed, k_types=K_TYPES, p_type=P_TYPE):
    """Build exact th_games.Game tree with skewed independent P_TYPE for LP solving and exact evaluation."""
    import th_games as G

    p_type = validate_p_type(p_type, k_types)
    spec = generate_raw_payoffs(stages, seed, k_types=k_types)

    def build_stage(t0, t1, k):
        if k == stages:
            return G.End(spec["show"][t0][t1])
        nxt = build_stage(t0, t1, k + 1)
        p1_after_stop = G.Decision(
            1, (t1, k), {"stop": G.End(spec["truce"][k][t0][t1]), "esc": G.End(spec["p1_win"][k][t0][t1])}
        )
        p1_after_esc = G.Decision(
            1, (t1, k), {"stop": G.End(spec["p0_win"][k][t0][t1]), "esc": nxt}
        )
        return G.Decision(0, (t0, k), {"stop": p1_after_stop, "esc": p1_after_esc})

    branches = [
        (float(p_type[t0] * p_type[t1]), build_stage(t0, t1, 0))
        for t0 in range(k_types)
        for t1 in range(k_types)
    ]
    return G.Game.from_tree(G.Chance(branches), name=f"ladder_s{stages}_{seed}")


def map_th_sigma_to_t29(g_th, sigma, stages=STAGES, k_types=K_TYPES):
    """Map th_games strategy pair [sig0, sig1] to t29_learn NI x 2 nested list."""
    ni = 2 * stages * k_types
    pol = [[0.0, 0.0] for _ in range(ni)]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, (typ, stage) in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = side.start[idx]
            p_stop = float(sigma[p][s0 + acts.index("stop")])
            p_esc = float(sigma[p][s0 + acts.index("esc")])
            t29_i = infoset_index(p, stage, typ, k_types)
            pol[t29_i] = [p_stop, p_esc]
    return pol


def map_t29_to_th_sigma(g_th, pol_t29, stages=STAGES, k_types=K_TYPES):
    """Map t29_learn NI x 2 policy array to th_games strategy pair [sig0, sig1]."""
    import numpy as np

    sigma = [np.ones(side.n, dtype=float) for side in g_th.side]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, (typ, stage) in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = side.start[idx]
            t29_i = infoset_index(p, stage, typ, k_types)
            p_stop, p_esc = float(pol_t29[t29_i][0]), float(pol_t29[t29_i][1])
            sigma[p][s0 + acts.index("stop")] = p_stop
            sigma[p][s0 + acts.index("esc")] = p_esc
    return sigma


def cond_expl_by_type(g_th, sigma, p_type=P_TYPE):
    """Exact per-type conditional exploitability cond_expl(t) for t in {0..K-1}.

    For each player p and private type t, player p's infoset subtree rooted at (t, stage=0)
    is weighted by P_TYPE[t] in counterfactual payoffs:
        gain_p(t) = (v_br_p(t, 0) - v_cur_p(t, 0)) / P_TYPE[t] >= 0
        cond_expl(t) = (gain_0(t) + gain_1(t)) / g_th.range >= 0.
    Since sum_t (v_cur_0(t, 0) + v_cur_1(t, 0)) = U_0(sigma) + U_1(sigma) = 0 identically,
        sum_{t=0}^{K-1} P_TYPE[t] * cond_expl(t) == g_th.nash_conv(g_th.plans(sigma)) / g_th.range
    to machine precision (<= 1e-12).
    """
    p_type = validate_p_type(p_type, len(p_type))
    k_types = len(p_type)
    x = g_th.plans(sigma)
    v_br = []
    v_cur = []
    for p in (0, 1):
        grad = g_th.gradient(p, x[1 - p])
        _, vb = g_th.side[p].values(grad, sigma=None)
        _, vc = g_th.side[p].values(grad, sigma=sigma[p])
        v_br.append(vb)
        v_cur.append(vc)

    cond_expl = []
    gain_p0 = []
    gain_p1 = []
    rng = float(g_th.range)
    for t in range(k_types):
        idx0 = g_th.side[0].keys.index((t, 0))
        idx1 = g_th.side[1].keys.index((t, 0))
        g0 = float(v_br[0][idx0] - v_cur[0][idx0]) / p_type[t]
        g1 = float(v_br[1][idx1] - v_cur[1][idx1]) / p_type[t]
        gain_p0.append(g0 / rng)
        gain_p1.append(g1 / rng)
        cond_expl.append((g0 + g1) / rng)

    total_nc = float(g_th.nash_conv(x) / rng)
    weighted_sum = sum(p_type[t] * cond_expl[t] for t in range(k_types))
    decomp_err = abs(weighted_sum - total_nc)
    if decomp_err > 1e-12:
        raise AssertionError(
            f"Per-type cond_expl decomposition error {decomp_err:.3e} > 1e-12 "
            f"(weighted_sum={weighted_sum:.15e}, nash_conv={total_nc:.15e})"
        )

    p_thin = p_type[2] + p_type[3]
    p_common = p_type[0] + p_type[1]
    cond_expl_thin23 = (p_type[2] * cond_expl[2] + p_type[3] * cond_expl[3]) / p_thin
    cond_expl_common01 = (p_type[0] * cond_expl[0] + p_type[1] * cond_expl[1]) / p_common
    return dict(
        cond_expl=cond_expl,
        gain_p0=gain_p0,
        gain_p1=gain_p1,
        cond_expl_thin23=float(cond_expl_thin23),
        cond_expl_common01=float(cond_expl_common01),
        nash_conv=total_nc,
        weighted_sum=float(weighted_sum),
        decomp_err=float(decomp_err),
    )


def dropped_metrics(g_th, sol, sigma_learned, sigma_thresh=0.02):
    """Fraction of LP-equilibrium-used actions (sol.sigma > sigma_thresh at LP-reached infosets)
    played at < 1e-3 (dropped_1e3) and < 1e-2 (dropped_1e2) by sigma_learned.

    LP-reached infosets follow th_games.traits exactly:
        (sol.x[p][side.parent[i]] > 0) and (g_th.reach(p, sol.x)[i] > 0).
    Also breaks down counts for thin types t in {2, 3} and rare type t == 3.
    """
    n_all = n_1e3 = n_1e2 = 0
    n_thin = n_thin_1e3 = n_thin_1e2 = 0
    n_t3 = n_t3_1e3 = n_t3_1e2 = 0
    n_mixed_used = n_mixed_1e3 = n_mixed_1e2 = 0
    min_prob = 1.0

    for p in (0, 1):
        side = g_th.side[p]
        r_opp = g_th.reach(p, sol.x)
        for i in range(side.m):
            if not (sol.x[p][side.parent[i]] > 0.0 and r_opp[i] > 0.0):
                continue
            typ, _stage = side.keys[i]
            s0 = int(side.start[i])
            cnt = int(side.count[i])
            lp_probs = sol.sigma[p][s0 : s0 + cnt]
            is_mixed = float(lp_probs.max()) < 0.98
            for a in range(cnt):
                if float(lp_probs[a]) > sigma_thresh:
                    pl = float(sigma_learned[p][s0 + a])
                    if pl < min_prob:
                        min_prob = pl
                    d3 = int(pl < 1e-3)
                    d2 = int(pl < 1e-2)
                    n_all += 1
                    n_1e3 += d3
                    n_1e2 += d2
                    if typ in (2, 3):
                        n_thin += 1
                        n_thin_1e3 += d3
                        n_thin_1e2 += d2
                    if typ == 3:
                        n_t3 += 1
                        n_t3_1e3 += d3
                        n_t3_1e2 += d2
                    if is_mixed:
                        n_mixed_used += 1
                        n_mixed_1e3 += d3
                        n_mixed_1e2 += d2

    frac = lambda num, den: float(num / den) if den > 0 else float("nan")
    return dict(
        n_lp_used=n_all,
        n_dropped_1e3=n_1e3,
        n_dropped_1e2=n_1e2,
        dropped_1e3=frac(n_1e3, n_all),
        dropped_1e2=frac(n_1e2, n_all),
        n_lp_used_thin=n_thin,
        dropped_1e3_thin=frac(n_thin_1e3, n_thin),
        dropped_1e2_thin=frac(n_thin_1e2, n_thin),
        n_lp_used_t3=n_t3,
        dropped_1e3_t3=frac(n_t3_1e3, n_t3),
        dropped_1e2_t3=frac(n_t3_1e2, n_t3),
        n_lp_used_mixed=n_mixed_used,
        dropped_1e3_mixed=frac(n_mixed_1e3, n_mixed_used),
        dropped_1e2_mixed=frac(n_mixed_1e2, n_mixed_used),
        min_prob_on_lp_used=float(min_prob) if n_all > 0 else float("nan"),
    )


def analyze_game(stages, seed, k_types=K_TYPES, p_type=P_TYPE):
    """Solve skewed game exactly via LP in th_games and return structural + equilibrium traits."""
    import th_games as G

    p_type = validate_p_type(p_type, k_types)
    g = build_th_game(stages, seed, k_types=k_types, p_type=p_type)
    s = G.solve(g, inner=True)
    tr = G.traits(g, s)

    reach_by_stage = []
    opp_r0 = g.reach(0, s.x)
    for k in range(stages):
        rk = 0.0
        for t0 in range(k_types):
            idx = g.side[0].keys.index((t0, k))
            rk += float(s.x[0][g.side[0].parent[idx]] * opp_r0[idx])
        reach_by_stage.append(rk)

    mixed_cnt = 0
    for p in (0, 1):
        side = g.side[p]
        r_opp = g.reach(p, s.x)
        for i in range(side.m):
            if s.x[p][side.parent[i]] * r_opp[i] > 1e-3:
                probs = s.sigma[p][side.start[i] : side.start[i] + side.count[i]]
                if float(probs.max()) < 0.98:
                    mixed_cnt += 1

    dm_self = dropped_metrics(g, s, s.sigma)
    ni = int(g.side[0].m + g.side[1].m)
    return dict(
        game=g.name,
        stages=stages,
        seed=int(seed),
        p_type=";".join(f"{x:.2f}" for x in p_type),
        nodes=int(len(g.nodes)),
        NI=ni,
        L=int(len(g.end_value)),
        low=float(g.low),
        high=float(g.high),
        range=float(g.range),
        value=float(s.value),
        lp_nash_conv=float(s.nash_conv),
        rot=int(tr["couplings"]),
        free0=int(tr["free"][0]),
        free1=int(tr["free"][1]),
        mixed_infosets=int(mixed_cnt),
        lp_used_actions=int(dm_self["n_lp_used"]),
        lp_used_thin=int(dm_self["n_lp_used_thin"]),
        lp_used_t3=int(dm_self["n_lp_used_t3"]),
        reach_last=float(reach_by_stage[-1]),
        reach_by_stage=";".join(f"{x:.4f}" for x in reach_by_stage),
    )


def select_and_export(out_dir, seed_start, seed_max, count, p_type=P_TYPE):
    """Deterministically scan stages=8 skewed seeds in [seed_start, seed_max], export JSON + manifest CSV."""
    p_type = validate_p_type(p_type, K_TYPES)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seed = int(seed_start)
    found = 0
    tried = 0
    while found < count:
        if seed > seed_max or tried >= MAX_TRIED:
            raise RuntimeError(
                f"Could not find {count} passing stages={STAGES} skewed games in "
                f"[{seed_start}, {seed_max}] (tried={tried})"
            )
        meta = analyze_game(STAGES, seed, k_types=K_TYPES, p_type=p_type)
        tried += 1
        assert meta["nodes"] == EXPECTED_NODES, f"unexpected nodes={meta['nodes']}"
        assert meta["NI"] == EXPECTED_NI, f"unexpected NI={meta['NI']}"
        assert meta["L"] == EXPECTED_L, f"unexpected L={meta['L']}"
        if passes_screen(meta):
            d = build_t29_dict(STAGES, seed, k_types=K_TYPES, p_type=p_type)
            json_path = out / f"{meta['game']}.json"
            json_path.write_text(json.dumps(d), encoding="utf-8")
            meta["json_path"] = str(json_path)
            rows.append(meta)
            found += 1
            print(
                f"[KEEP] {meta['game']}: nodes={meta['nodes']} NI={meta['NI']} L={meta['L']} "
                f"rot={meta['rot']} mixed={meta['mixed_infosets']} reach_last={meta['reach_last']:.3f} "
                f"lp_used={meta['lp_used_actions']}(thin={meta['lp_used_thin']},t3={meta['lp_used_t3']})"
            )
        else:
            print(
                f"[SKIP] {meta['game']}: rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"reach_last={meta['reach_last']:.3f}"
            )
        seed += 1

    manifest = out / "manifest.csv"
    fieldnames = list(rows[0].keys())
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} stages={STAGES} skewed games ({tried} tried) and manifest to {manifest}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "trial":
        out = args.out or "F:/claude-hdd-scratch/theory/T18/trial"
        select_and_export(out, TRIAL_SEED_START, TRIAL_SEED_MAX, count=1)
    else:
        out = args.out or "F:/claude-hdd-scratch/theory/T18/games"
        select_and_export(out, TEST_SEED_START, TEST_SEED_MAX, count=N_TEST_GAMES)


if __name__ == "__main__":
    main()
