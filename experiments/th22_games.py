"""Topic T22: Genuine full multi-branching 2-stage simultaneous high-action games
(stages = 2, actions = 5, types = 2, public stage-0 action history).

Structure (exact for every generated game):
  - Chance at root: (t0, t1) in {0, 1} x {0, 1}, uniform probability 0.25 each.
  - Stage 0: simultaneous choice a0 in {0..4} by P0 (infoset (0, t0)),
             b0 in {0..4} by P1 (infoset (1, t1)). -> 4 stage-0 infosets (2/player).
  - Public history after stage 0: both players observe (a0, b0) (25 histories).
  - Stage 1: simultaneous choice a1 in {0..4} by P0 (infoset (0, t0, a0, b0)),
             b1 in {0..4} by P1 (infoset (1, t1, a0, b0)). -> 100 stage-1 infosets (50/player).
  - Totals: NI = 104 infosets (52/player), 261 sequence-form vars/player, L = 2,500 leaves,
            3,125 tree nodes.
  - Exact payoff normalization to range == 2.0 (low == -1.0, high == +1.0) BEFORE exporting JSON
    so t29_learn.Game.nash_conv (divides by 2) matches th_games.Game.nash_conv / range to <= 1e-12.
  - Exact LP screen: rot >= 1, free == (0, 0), mixed >= 2, range == 2.0, lp_nash_conv <= 1e-12.

Dedup discipline (TB8 lesson):
  - Trial build (994,900-994,999) writes BOTH trial/manifest.csv and trial_manifest.json with
    deterministic WL signatures (numbers_key, colours_det).
  - Main build (993,000-993,999) loads trial_manifest.json into its dedup filter before scanning
    fresh test seeds, guaranteeing zero overlap/isomorphism with trial or earlier accepted draws.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th22_games.py trial [--out F:/claude-hdd-scratch/theory/T22/trial]
    python th22_games.py build [--out F:/claude-hdd-scratch/theory/T22/games]
                               [--trial-manifest F:/claude-hdd-scratch/theory/T22/trial_manifest.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

STAGES = 2
ACTIONS = 5
K_TYPES = 2
N_TEST_GAMES = 8

EXPECTED_NI = 104
EXPECTED_SEQ_PER_SIDE = 261
EXPECTED_L = 2500
EXPECTED_NODES = 3125

TEST_SEED_START = 993000
TEST_SEED_MAX = 993999
TRIAL_SEED_START = 994900
TRIAL_SEED_MAX = 994999
MAX_TRIED = 1000

HOME = Path("F:/claude-hdd-scratch/theory/T22")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"

# Fixed payoff generator component weights (5-action cyclic stage-0 core + public/private both stages)
W_S0_CYC = 3.00
W_S0_PUB = 0.55
W_S0_PRIV = 0.55
W_S1_CYC = 0.40
W_S1_PUB = 0.55
W_S1_PRIV = 0.75

# Asymmetric 5-action circulant cyclic core (unique full-support mixed equilibrium)
_C5_DIFF = (0.0, 1.0, 0.7, -0.7, -1.0)


def one_hot(idx: int, n: int) -> list[int]:
    return [1 if j == idx else 0 for j in range(n)]


def stage0_index(player: int, typ: int) -> int:
    return player * K_TYPES + typ


def stage1_index(player: int, typ: int, a0: int, b0: int) -> int:
    return 2 * K_TYPES + (((player * K_TYPES + typ) * ACTIONS + a0) * ACTIONS + b0)


def generate_raw_payoffs(seed: int) -> dict:
    """Deterministic 2-stage 5-action 2-type cyclic payoffs normalized to exact range == 2.0."""
    rng = random.Random(int(seed))
    g = lambda: rng.gauss(0.0, 1.0)

    # Seeded action relabelings for the 5-action cyclic cores
    p0_s0 = list(range(ACTIONS))
    p1_s0 = list(range(ACTIONS))
    rng.shuffle(p0_s0)
    rng.shuffle(p1_s0)
    p0_s1 = list(range(ACTIONS))
    p1_s1 = list(range(ACTIONS))
    rng.shuffle(p0_s1)
    rng.shuffle(p1_s1)

    m0_pub = [[g() for _ in range(ACTIONS)] for _ in range(ACTIONS)]
    m0_priv = [
        [[[g() for _ in range(ACTIONS)] for _ in range(ACTIONS)] for _ in range(K_TYPES)]
        for _ in range(K_TYPES)
    ]
    m1_pub = [
        [[[g() for _ in range(ACTIONS)] for _ in range(ACTIONS)] for _ in range(ACTIONS)]
        for _ in range(ACTIONS)
    ]
    m1_priv = [
        [
            [
                [[[g() for _ in range(ACTIONS)] for _ in range(ACTIONS)] for _ in range(ACTIONS)]
                for _ in range(ACTIONS)
            ]
            for _ in range(K_TYPES)
        ]
        for _ in range(K_TYPES)
    ]

    raw = []
    for t0 in range(K_TYPES):
        for t1 in range(K_TYPES):
            for a0 in range(ACTIONS):
                for b0 in range(ACTIONS):
                    cyc0 = _C5_DIFF[(p0_s0[a0] - p1_s0[b0]) % ACTIONS]
                    base0 = (
                        W_S0_CYC * cyc0
                        + W_S0_PUB * m0_pub[a0][b0]
                        + W_S0_PRIV * m0_priv[t0][t1][a0][b0]
                    )
                    for a1 in range(ACTIONS):
                        for b1 in range(ACTIONS):
                            cyc1 = _C5_DIFF[(p0_s1[a1] - p1_s1[b1]) % ACTIONS]
                            v = (
                                base0
                                + W_S1_CYC * cyc1
                                + W_S1_PUB * m1_pub[a0][b0][a1][b1]
                                + W_S1_PRIV * m1_priv[t0][t1][a0][b0][a1][b1]
                            )
                            raw.append(v)

    assert len(raw) == EXPECTED_L
    lo, hi = min(raw), max(raw)
    span = hi - lo
    mid = 0.5 * (lo + hi)
    if span <= 0.0:
        raise ValueError(f"degenerate payoff span for seed={seed}")

    scale = 2.0 / span
    norm_flat = [(v - mid) * scale for v in raw]

    payoffs = []
    pos = 0
    for _t0 in range(K_TYPES):
        p_t0 = []
        for _t1 in range(K_TYPES):
            p_t1 = []
            for _a0 in range(ACTIONS):
                p_a0 = []
                for _b0 in range(ACTIONS):
                    p_b0 = []
                    for _a1 in range(ACTIONS):
                        p_b0.append(norm_flat[pos : pos + ACTIONS])
                        pos += ACTIONS
                    p_a0.append(p_b0)
                p_t1.append(p_a0)
            p_t0.append(p_t1)
        payoffs.append(p_t0)

    assert pos == EXPECTED_L
    return dict(
        seed=int(seed),
        raw_low=float(lo),
        raw_high=float(hi),
        raw_range=float(span),
        payoffs=payoffs,
    )


def build_t29_dict(seed: int) -> dict:
    """Build exact t29_learn.Game JSON dictionary for stages=2, actions=5, types=2 (range == 2.0)."""
    spec = generate_raw_payoffs(seed)
    payoffs = spec["payoffs"]
    ni = EXPECTED_NI
    player = [0] * ni
    before = [-1] * ni
    legal = [list(range(ACTIONS)) for _ in range(ni)]
    inputs: list[list[int] | None] = [None] * ni

    for p in (0, 1):
        for typ in range(K_TYPES):
            i0 = stage0_index(p, typ)
            player[i0] = p
            before[i0] = -1
            inputs[i0] = (
                [p]
                + one_hot(0, STAGES)
                + one_hot(typ, K_TYPES)
                + one_hot(-1, ACTIONS)
                + one_hot(-1, ACTIONS)
            )
            for a0 in range(ACTIONS):
                for b0 in range(ACTIONS):
                    i1 = stage1_index(p, typ, a0, b0)
                    own_a0 = a0 if p == 0 else b0
                    opp_a0 = b0 if p == 0 else a0
                    player[i1] = p
                    before[i1] = i0 * ACTIONS + own_a0
                    inputs[i1] = (
                        [p]
                        + one_hot(1, STAGES)
                        + one_hot(typ, K_TYPES)
                        + one_hot(own_a0, ACTIONS)
                        + one_hot(opp_a0, ACTIONS)
                    )

    assert all(x is not None for x in inputs)
    assert len({tuple(x) for x in inputs}) == ni, "duplicate infoset inputs"

    chance_prob = 1.0 / (K_TYPES * K_TYPES)
    chance = []
    value = []
    own = []

    for t0 in range(K_TYPES):
        i0_s0 = stage0_index(0, t0)
        for t1 in range(K_TYPES):
            i1_s0 = stage0_index(1, t1)
            for a0 in range(ACTIONS):
                s0_p0 = i0_s0 * ACTIONS + a0
                for b0 in range(ACTIONS):
                    s0_p1 = i1_s0 * ACTIONS + b0
                    i0_s1 = stage1_index(0, t0, a0, b0)
                    i1_s1 = stage1_index(1, t1, a0, b0)
                    for a1 in range(ACTIONS):
                        s1_p0 = i0_s1 * ACTIONS + a1
                        for b1 in range(ACTIONS):
                            s1_p1 = i1_s1 * ACTIONS + b1
                            chance.append(chance_prob)
                            value.append(float(payoffs[t0][t1][a0][b0][a1][b1]))
                            own.append([[s0_p0, s1_p0], [s0_p1, s1_p1]])

    assert len(value) == EXPECTED_L
    lo, hi = min(value), max(value)
    assert abs((hi - lo) - 2.0) <= 1e-12, f"normalized range != 2.0: {hi - lo}"
    assert abs(lo - (-1.0)) <= 1e-12 and abs(hi - 1.0) <= 1e-12

    return dict(
        game=f"sim2_a5_t2_{seed}",
        stages=STAGES,
        actions=ACTIONS,
        k_types=K_TYPES,
        seed=int(seed),
        player=player,
        before=before,
        legal=legal,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )


def build_th_game(seed: int):
    """Build exact th_games.Game tree for stages=2, actions=5, types=2."""
    import th_games as G

    spec = generate_raw_payoffs(seed)
    payoffs = spec["payoffs"]
    p_branch = 1.0 / (K_TYPES * K_TYPES)

    branches = []
    for t0 in range(K_TYPES):
        for t1 in range(K_TYPES):
            s0_p0_moves = {}
            for a0 in range(ACTIONS):
                s0_p1_moves = {}
                for b0 in range(ACTIONS):
                    s1_p0_moves = {}
                    for a1 in range(ACTIONS):
                        s1_p1_moves = {
                            b1: G.End(float(payoffs[t0][t1][a0][b0][a1][b1]))
                            for b1 in range(ACTIONS)
                        }
                        s1_p0_moves[a1] = G.Decision(1, (1, t1, a0, b0), s1_p1_moves)
                    s0_p1_moves[b0] = G.Decision(0, (1, t0, a0, b0), s1_p0_moves)
                s0_p0_moves[a0] = G.Decision(1, (0, t1), s0_p1_moves)
            branches.append((p_branch, G.Decision(0, (0, t0), s0_p0_moves)))

    return G.Game.from_tree(G.Chance(branches), name=f"sim2_a5_t2_{seed}")


def _key_to_t29_index(player: int, key: tuple) -> int:
    if key[0] == 0:
        _, typ = key
        return stage0_index(player, typ)
    _, typ, a0, b0 = key
    return stage1_index(player, typ, a0, b0)


def map_th_sigma_to_t29(g_th, sigma) -> list[list[float]]:
    """Map th_games strategy pair [sig0, sig1] to t29_learn NI x A nested list."""
    pol = [[0.0] * ACTIONS for _ in range(EXPECTED_NI)]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, key in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = int(side.start[idx])
            t29_i = _key_to_t29_index(p, key)
            row = [0.0] * ACTIONS
            for offset, act in enumerate(acts):
                row[int(act)] = float(sigma[p][s0 + offset])
            pol[t29_i] = row
    return pol


def map_t29_to_th_sigma(g_th, pol_t29):
    """Map t29_learn NI x A behavioral policy array to th_games strategy pair [sig0, sig1]."""
    import numpy as np

    sigma = [np.ones(side.n, dtype=float) for side in g_th.side]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, key in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = int(side.start[idx])
            t29_i = _key_to_t29_index(p, key)
            row = pol_t29[t29_i]
            for offset, act in enumerate(acts):
                sigma[p][s0 + offset] = float(row[int(act)])
    return sigma


def kuhn_mix_plans(g_th, sigmas_list):
    """Exact Kuhn uniform mixture realization plan x_mix = (1/K) sum_k x(sigma_k) in th_games.

    Returns (x_clean, sigma_mix) where sigma_mix = g_th.strategies(x_mix) and x_clean = g_th.plans(sigma_mix)
    matches t29_learn.Game.plan(game.policy(plan_mix)) to <= 1e-12 (eliminating O(1e-7) float32 softmax
    normalization drift from saved PyTorch policies while verifying exact Kuhn round-trip <= 1e-12).
    """
    import numpy as np

    if not sigmas_list:
        raise ValueError("sigmas_list must be non-empty")
    max_row_drift = 0.0
    for sig in sigmas_list:
        for p, side in enumerate(g_th.side):
            drift = float(np.max(np.abs(side.sums(sig[p]) - 1.0)))
            if drift > max_row_drift:
                max_row_drift = drift
    if max_row_drift > 1e-5:
        raise AssertionError(f"Input strategy row sum drift too large: {max_row_drift:.3e}")

    plans_list = [g_th.plans(sig) for sig in sigmas_list]
    x_mix = [
        np.mean([pl[p] for pl in plans_list], axis=0)
        for p in (0, 1)
    ]
    sigma_mix = g_th.strategies(x_mix)
    x_clean = g_th.plans(sigma_mix)
    tol = max(1e-12, 10.0 * max_row_drift)
    for p in (0, 1):
        err = float(np.max(np.abs(x_clean[p] - x_mix[p])))
        if err > tol:
            raise AssertionError(f"Kuhn plan projection error {err:.3e} > {tol:.3e} on player {p}")
        # Exact Kuhn round-trip on the normalized float64 behavioral mixture must be <= 1e-12
        err_rt = float(np.max(np.abs(g_th.plans(g_th.strategies(x_clean))[p] - x_clean[p])))
        if err_rt > 1e-12:
            raise AssertionError(f"Kuhn plan round-trip error {err_rt:.3e} > 1e-12 on player {p}")
    return x_clean, sigma_mix


def dropped_metrics(g_th, sol, sigma_learned, sigma_thresh: float = 0.02) -> dict:
    """Fraction of LP-equilibrium-used actions (sol.sigma > sigma_thresh at LP-reached infosets)
    played at < 1e-3 (dropped_1e3) and < 1e-2 (dropped_1e2) by sigma_learned.

    LP-reached infosets follow th_games.traits:
        (sol.x[p][side.parent[i]] > 0) and (g_th.reach(p, sol.x)[i] > 0).
    """
    n_all = n_1e3 = n_1e2 = 0
    n_s0 = n_s0_1e3 = n_s0_1e2 = 0
    n_s1 = n_s1_1e3 = n_s1_1e2 = 0
    n_mixed_used = n_mixed_1e3 = n_mixed_1e2 = 0
    min_prob = 1.0

    for p in (0, 1):
        side = g_th.side[p]
        r_opp = g_th.reach(p, sol.x)
        for i in range(side.m):
            if not (sol.x[p][side.parent[i]] > 0.0 and r_opp[i] > 0.0):
                continue
            stage = int(side.keys[i][0])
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
                    if stage == 0:
                        n_s0 += 1
                        n_s0_1e3 += d3
                        n_s0_1e2 += d2
                    else:
                        n_s1 += 1
                        n_s1_1e3 += d3
                        n_s1_1e2 += d2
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
        n_lp_used_s0=n_s0,
        dropped_1e3_s0=frac(n_s0_1e3, n_s0),
        dropped_1e2_s0=frac(n_s0_1e2, n_s0),
        n_lp_used_s1=n_s1,
        dropped_1e3_s1=frac(n_s1_1e3, n_s1),
        dropped_1e2_s1=frac(n_s1_1e2, n_s1),
        n_lp_used_mixed=n_mixed_used,
        dropped_1e3_mixed=frac(n_mixed_1e3, n_mixed_used),
        dropped_1e2_mixed=frac(n_mixed_1e2, n_mixed_used),
        min_prob_on_lp_used=float(min_prob) if n_all > 0 else float("nan"),
    )


def analyze_game(seed: int) -> dict:
    """Solve game exactly via LP in th_games and return structural + equilibrium + WL dedup traits."""
    import th_games as G
    import th10_games as T10G

    g = build_th_game(seed)
    s = G.solve(g, inner=True)
    tr = G.traits(g, s)
    num_key, col_sig = T10G.game_signature(g)

    mixed_cnt = 0
    mixed_s0 = 0
    mixed_s1 = 0
    reached_s1 = 0
    for p in (0, 1):
        side = g.side[p]
        r_opp = g.reach(p, s.x)
        for i in range(side.m):
            reach_i = float(s.x[p][side.parent[i]] * r_opp[i])
            if reach_i > 1e-3:
                stage = int(side.keys[i][0])
                if stage == 1:
                    reached_s1 += 1
                probs = s.sigma[p][side.start[i] : side.start[i] + side.count[i]]
                if float(probs.max()) < 0.98:
                    mixed_cnt += 1
                    if stage == 0:
                        mixed_s0 += 1
                    else:
                        mixed_s1 += 1

    dm_self = dropped_metrics(g, s, s.sigma)
    ni = int(g.side[0].m + g.side[1].m)
    return dict(
        game=g.name,
        stages=STAGES,
        actions=ACTIONS,
        k_types=K_TYPES,
        seed=int(seed),
        nodes=int(len(g.nodes)),
        NI=ni,
        seq0=int(g.side[0].n),
        seq1=int(g.side[1].n),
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
        mixed_s0=int(mixed_s0),
        mixed_s1=int(mixed_s1),
        reached_s1=int(reached_s1),
        lp_used_actions=int(dm_self["n_lp_used"]),
        lp_used_s0=int(dm_self["n_lp_used_s0"]),
        lp_used_s1=int(dm_self["n_lp_used_s1"]),
        num_key=num_key,
        col_sig=col_sig,
    )


def passes_screen(meta: dict) -> bool:
    """Pre-registered exact LP screen for T22 (strictly independent of any learner)."""
    return (
        meta["NI"] == EXPECTED_NI
        and meta["seq0"] == EXPECTED_SEQ_PER_SIDE
        and meta["seq1"] == EXPECTED_SEQ_PER_SIDE
        and meta["L"] == EXPECTED_L
        and meta["nodes"] == EXPECTED_NODES
        and abs(meta["range"] - 2.0) <= 1e-12
        and meta["lp_nash_conv"] <= 1e-12
        and meta["rot"] >= 1
        and meta["free0"] == 0
        and meta["free1"] == 0
        and meta["mixed_infosets"] >= 2
    )


def load_dedup_signatures(manifest_paths: list[Path]) -> set[tuple[str, str]]:
    """Load (num_key, col_sig) signatures from one or more manifest JSON files (TB8 dedup lesson)."""
    sigs: set[tuple[str, str]] = set()
    for mp in manifest_paths:
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        for rec in data.get("manifest", []):
            nk = rec.get("num_key", "")
            cs = rec.get("col_sig", "")
            if nk and cs:
                sigs.add((nk, cs))
    return sigs


def select_and_export(
    out_dir: str | Path,
    seed_start: int,
    seed_max: int,
    count: int,
    manifest_json_path: str | Path,
    dedup_manifests: list[Path] | None = None,
) -> tuple[list[dict], dict]:
    """Deterministically scan seeds in [seed_start, seed_max], enforce WL dedup, export JSON + CSV + JSON manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mjson = Path(manifest_json_path)
    mjson.parent.mkdir(parents=True, exist_ok=True)

    dedup_manifests = list(dedup_manifests or [])
    seen_sigs = load_dedup_signatures(dedup_manifests)
    initial_dedup_n = len(seen_sigs)

    rows = []
    seed = int(seed_start)
    found = 0
    tried = 0
    dup_skipped = 0
    screen_skipped = 0

    while found < count:
        if seed > seed_max or tried >= MAX_TRIED:
            raise RuntimeError(
                f"Could not find {count} passing T22 games in [{seed_start}, {seed_max}] "
                f"(tried={tried}, found={found}, dup_skipped={dup_skipped}, screen_skipped={screen_skipped})"
            )
        meta = analyze_game(seed)
        tried += 1
        assert meta["nodes"] == EXPECTED_NODES, f"unexpected nodes={meta['nodes']}"
        assert meta["NI"] == EXPECTED_NI, f"unexpected NI={meta['NI']}"
        assert meta["seq0"] == EXPECTED_SEQ_PER_SIDE and meta["seq1"] == EXPECTED_SEQ_PER_SIDE
        assert meta["L"] == EXPECTED_L, f"unexpected L={meta['L']}"

        sig_pair = (meta["num_key"], meta["col_sig"])
        if sig_pair in seen_sigs:
            dup_skipped += 1
            print(f"[DUP ] {meta['game']}: signature collides with dedup set", flush=True)
            seed += 1
            continue

        if passes_screen(meta):
            seen_sigs.add(sig_pair)
            d = build_t29_dict(seed)
            json_path = out / f"{meta['game']}.json"
            json_path.write_text(json.dumps(d), encoding="utf-8")
            meta["json_path"] = str(json_path)
            rows.append(meta)
            found += 1
            print(
                f"[KEEP] {meta['game']}: NI={meta['NI']} seq={meta['seq0']} L={meta['L']} "
                f"rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"mixed={meta['mixed_infosets']}(s0={meta['mixed_s0']},s1={meta['mixed_s1']}) "
                f"lp_used={meta['lp_used_actions']}",
                flush=True,
            )
        else:
            screen_skipped += 1
            print(
                f"[SKIP] {meta['game']}: rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"mixed={meta['mixed_infosets']} lp_nc={meta['lp_nash_conv']:.2e}",
                flush=True,
            )
        seed += 1

    manifest_csv = out / "manifest.csv"
    fieldnames = [k for k in rows[0].keys() if k not in ("num_key", "col_sig")] + ["num_key", "col_sig"]
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    stats = dict(
        seed_start=int(seed_start),
        seed_max=int(seed_max),
        count=int(count),
        tried=int(tried),
        dup_skipped=int(dup_skipped),
        screen_skipped=int(screen_skipped),
        initial_dedup_signatures=int(initial_dedup_n),
        dedup_sources=[str(p) for p in dedup_manifests],
    )
    payload = dict(stats=stats, manifest=rows)
    mjson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(rows)} T22 games ({tried} tried, {dup_skipped} dup_skipped, "
        f"dedup_loaded={initial_dedup_n}) -> {manifest_csv} & {mjson}",
        flush=True,
    )
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    if args.mode == "trial":
        out = args.out or str(HOME / "trial")
        mjson = args.manifest_json or str(DEFAULT_TRIAL_MANIFEST)
        select_and_export(
            out,
            TRIAL_SEED_START,
            TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=mjson,
            dedup_manifests=[],
        )
    else:
        trial_mp = Path(args.trial_manifest)
        if not trial_mp.exists():
            raise FileNotFoundError(
                f"TB8 dedup discipline requires trial manifest before main build: {trial_mp} not found! "
                "Run `th22_games.py trial` first."
            )
        out = args.out or str(HOME / "games")
        mjson = args.manifest_json or str(DEFAULT_MAIN_MANIFEST)
        select_and_export(
            out,
            TEST_SEED_START,
            TEST_SEED_MAX,
            count=N_TEST_GAMES,
            manifest_json_path=mjson,
            dedup_manifests=[trial_mp],
        )


if __name__ == "__main__":
    main()
