"""Topic T14: Bounded-branching private-type stopping/escalation ladder games (stages in {2, 4, 8}).

Builds simultaneous 2-action ({stop, escalate}) multi-stage escalation ladders with K=4 private types
per player (16 uniform chance branches). At each stage k = 0..S-1:
  - (stop, stop)     -> truce leaf
  - (stop, escalate) -> P1 seizes stage stake leaf
  - (escalate, stop) -> P0 seizes stage stake leaf
  - (escalate, escalate) -> advances to stage k+1 (or showdown leaf after stage S-1)

Every game satisfies:
  - nodes <= 1,500, NI <= 250, L <= 500 even at S = 8 (785 nodes, 64 infosets, 400 leaves)
  - Exact payoff normalization to range == 2.0 (min == -1.0, max == +1.0) BEFORE exporting JSON
    so t29_learn.Game.nash_conv (which divides by 2) matches th_games.Game.nash_conv / range to <= 1e-12.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th14_games.py trial [--out F:/claude-hdd-scratch/theory/T14/trial]
    python th14_games.py build [--out F:/claude-hdd-scratch/theory/T14/games]
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

STAGES = (2, 4, 8)
K_TYPES = 4
N_PER_STAGE = 8
TEST_SEED_STARTS = {2: 971000, 4: 971030, 8: 971060}
TRIAL_SEED_START = 972900

# Fixed generator hyperparameters (locked from trial probe on 972,900-972,915)
P_LO = 0.35
P_HI = 0.70
P_SHOW = 2.60
SHOW_STRENGTH = 0.70
SHOW_NOISE = 0.75
TRUCE_SCALE = 0.50
WIN_NOISE = 0.40


def one_hot(idx, n):
    return [1 if j == idx else 0 for j in range(n)]


def generate_raw_payoffs(stages, seed, k_types=K_TYPES):
    """Deterministic raw payoffs and exact range=2.0 normalized payoffs for ladder(stages, seed)."""
    rng = random.Random(int(seed))
    u = lambda: rng.uniform(-1.0, 1.0)

    m_show = [
        [SHOW_STRENGTH * (t0 - t1) / (k_types - 1) + SHOW_NOISE * u() for t1 in range(k_types)]
        for t0 in range(k_types)
    ]
    p_k = [P_LO + (P_HI - P_LO) * (k / max(1, stages - 1)) for k in range(stages)]
    truce = [
        [[TRUCE_SCALE * p_k[k] * u() for t1 in range(k_types)] for t0 in range(k_types)]
        for k in range(stages)
    ]
    p0_win = [
        [[p_k[k] * (1.0 + WIN_NOISE * u()) for t1 in range(k_types)] for t0 in range(k_types)]
        for k in range(stages)
    ]
    p1_win = [
        [[-p_k[k] * (1.0 + WIN_NOISE * u()) for t1 in range(k_types)] for t0 in range(k_types)]
        for k in range(stages)
    ]
    show = [[P_SHOW * m_show[t0][t1] for t1 in range(k_types)] for t0 in range(k_types)]

    raw = []
    for t0 in range(k_types):
        for t1 in range(k_types):
            for k in range(stages):
                raw.append(truce[k][t0][t1])
                raw.append(p1_win[k][t0][t1])
                raw.append(p0_win[k][t0][t1])
            raw.append(show[t0][t1])

    lo, hi = min(raw), max(raw)
    span = hi - lo
    mid = 0.5 * (lo + hi)
    if span <= 0.0:
        raise ValueError(f"degenerate payoff span for stages={stages}, seed={seed}")
    norm = lambda v: (v - mid) * 2.0 / span

    return dict(
        stages=stages,
        seed=int(seed),
        k_types=k_types,
        raw_low=lo,
        raw_high=hi,
        raw_range=span,
        truce=[[[norm(truce[k][t0][t1]) for t1 in range(k_types)] for t0 in range(k_types)] for k in range(stages)],
        p0_win=[[[norm(p0_win[k][t0][t1]) for t1 in range(k_types)] for t0 in range(k_types)] for k in range(stages)],
        p1_win=[[[norm(p1_win[k][t0][t1]) for t1 in range(k_types)] for t0 in range(k_types)] for k in range(stages)],
        show=[[norm(show[t0][t1]) for t1 in range(k_types)] for t0 in range(k_types)],
    )


def infoset_index(player, stage, typ, k_types=K_TYPES):
    return ((stage * 2) + player) * k_types + typ


def build_t29_dict(stages, seed, k_types=K_TYPES):
    """Build exact t29_learn.Game JSON dictionary with range == 2.0."""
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

    chance_prob = 1.0 / (k_types * k_types)
    chance, value, own = [], [], []
    for t0 in range(k_types):
        for t1 in range(k_types):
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
        actions=a_cnt,
        player=player,
        before=before,
        legal=legal,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )


def build_th_game(stages, seed, k_types=K_TYPES):
    """Build exact th_games.Game tree for LP solving and NashConv cross-verification."""
    import th_games as G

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

    p_branch = 1.0 / (k_types * k_types)
    branches = [(p_branch, build_stage(t0, t1, 0)) for t0 in range(k_types) for t1 in range(k_types)]
    return G.Game.from_tree(G.Chance(branches), name=f"ladder_s{stages}_{seed}")


def analyze_game(stages, seed, k_types=K_TYPES):
    """Solve game exactly via LP in th_games and return structural + equilibrium traits."""
    import th_games as G

    g = build_th_game(stages, seed, k_types=k_types)
    s = G.solve(g, inner=True)
    tr = G.traits(g, s)

    # Compute equilibrium reach to each stage k = 0..stages-1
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

    ni = int(g.side[0].m + g.side[1].m)
    return dict(
        game=g.name,
        stages=stages,
        seed=int(seed),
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
        reach_last=float(reach_by_stage[-1]),
        reach_by_stage=";".join(f"{x:.4f}" for x in reach_by_stage),
    )


def passes_screen(meta):
    """Pre-registered structural + LP screen (strictly independent of any learner)."""
    return (
        meta["nodes"] <= 1500
        and meta["NI"] <= 250
        and meta["L"] <= 500
        and abs(meta["range"] - 2.0) <= 1e-12
        and meta["lp_nash_conv"] <= 1e-12
        and meta["rot"] >= 1
        and meta["free0"] == 0
        and meta["free1"] == 0
        and meta["reach_last"] >= 0.10
    )


def select_and_export(out_dir, starts, count_per_stage):
    """Deterministically scan seeds per stage length, export JSON + manifest CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for stages in STAGES:
        seed = starts[stages]
        found = 0
        tried = 0
        while found < count_per_stage:
            if tried > 25:
                raise RuntimeError(f"Could not find {count_per_stage} passing games for stages={stages}")
            meta = analyze_game(stages, seed)
            tried += 1
            if passes_screen(meta):
                d = build_t29_dict(stages, seed)
                json_path = out / f"{meta['game']}.json"
                json_path.write_text(json.dumps(d), encoding="utf-8")
                meta["json_path"] = str(json_path)
                rows.append(meta)
                found += 1
                print(
                    f"[KEEP] {meta['game']}: nodes={meta['nodes']} NI={meta['NI']} L={meta['L']} "
                    f"rot={meta['rot']} mixed={meta['mixed_infosets']} reach_last={meta['reach_last']:.3f}"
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
    print(f"Wrote {len(rows)} games and manifest to {manifest}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "trial":
        out = args.out or "F:/claude-hdd-scratch/theory/T14/trial"
        # Single trial seed per stage length in 972,900-972,999
        select_and_export(out, {2: 972900, 4: 972900, 8: 972900}, count_per_stage=1)
    else:
        out = args.out or "F:/claude-hdd-scratch/theory/T14/games"
        select_and_export(out, TEST_SEED_STARTS, count_per_stage=N_PER_STAGE)


if __name__ == "__main__":
    main()
