"""Theory Batch 2 T9: Game builders, CFRTREE1 & TH09TREE exporters, and diagnostic helpers.

Spec: topics/theory/batch-02/T9.md
Seed block: 944,000-945,999
  - Family 1 (one_stage, n=8/subfamily = 32 draws): 944,000-944,319
      split:   944,000..944,007
      both:    944,080..944,087
      one:     944,160..944,167
      neither: 944,240..944,247
  - Family 2 (two_stage, 12 paired base draws): 944,400-944,519 (944,400..944,411)
      EN, NE, LN, NL, NN, D_event_only_s2, D_coupled_s2
  - Family 3 (control_tiny_price, 6 draws): 944,600-944,659 (944,600..944,605)
  - Trial / crossover / gate seed: 945,900 (NEVER touches test seeds)
"""
import copy
import os
import struct
import sys

import numpy as np
import scipy.sparse as sp

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import th_games as G
import th04_games as T4

TRIAL_SEED = 945900

ONE_STAGE_SUBFAMILIES = ("split", "both", "one", "neither")
TWO_STAGE_SUBFAMILIES = ("EN", "NE", "LN", "NL", "NN", "D_event_only_s2", "D_coupled_s2")
# NN and D_coupled_s2 are structurally identical trees (deduplicated in Phase B runs).
TWO_STAGE_UNIQUE = ("EN", "NE", "LN", "NL", "D_event_only_s2", "D_coupled_s2")

ONE_STAGE_SEEDS = {
    "split": [944000 + d for d in range(8)],
    "both": [944080 + d for d in range(8)],
    "one": [944160 + d for d in range(8)],
    "neither": [944240 + d for d in range(8)],
}
TWO_STAGE_SEEDS = [944400 + d for d in range(12)]
TINY_PRICE_SEEDS = [944600 + d for d in range(6)]

EPS_EXACT = [10.0 ** (-k / 2.0) for k in range(2, 7)]          # 1e-1, 1e-1.5, 1e-2, 1e-2.5, 1e-3
EPS_EXACT_FINE = EPS_EXACT + [1e-4]                            # E1: 1e-1..1e-4
EPS_TWO_STAGE = [0.1, 10.0 ** -1.5, 0.01]                      # E2/E3 tightened grid
EPS_EXACT_PERDIGIT = EPS_TWO_STAGE                             # backwards alias
EPS_SAMPLE = [0.1, 10.0 ** -1.5, 0.01, 10.0 ** -2.5]           # aligned sampled grid
EPS_SAMPLE_FAST = EPS_SAMPLE + [1e-3]                          # extra point for split/both

UC_DEFAULT = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UC_FITMIN13 = "pdcfr+/gainp:10:0.6/fitmin:1e-13/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"


# ------------------------------------------------------------------------------------------------ Family 1: one_stage


def draw_one_stage(seed):
    """Draw a pair of 2x2 range-1 mixing games (M, qm), (N, qn) with shares in [0.15,0.40] U [0.60,0.85]."""
    rng = np.random.default_rng(seed)
    return T4.mixing(rng), T4.mixing(rng)


def build_one_stage(kind, eps, parts):
    """Build a one-stage rare-event game (split, both, one, neither).

    Returns (game, alone, eq_x):
      game:  th_games.Game with root chance node [(1-eps, usual), (eps, event)]
      alone: copy of game with usual leaves zeroed out (event_err/eps = alone.nash_conv(x)/eps)
      eq_x:  exact equilibrium plan vector in game
    """
    (M, qm), (N, qn) = parts
    p_u, q_u = qm
    p_e, q_e = qn
    us = [(p_u, 1.0 - p_u), (q_u, 1.0 - q_u)]
    ev = [(p_e, 1.0 - p_e), (q_e, 1.0 - q_e)]

    share = [{}, {}]

    if kind == "both":
        def branch(event):
            def d1(a):
                k1 = ("ev" if event else "u", 1)
                share[1][k1] = list(ev[1] if event else us[1])
                return G.Decision(1, k1, {b: G.End(N[a, b] if event else M[a, b]) for b in (0, 1)})
            k0 = ("ev" if event else "u", 0)
            share[0][k0] = list(ev[0] if event else us[0])
            return G.Decision(0, k0, {a: d1(a) for a in (0, 1)})
        tree = G.Chance([(1.0 - eps, branch(False)), (eps, branch(True))])

    elif kind == "split":
        # Product-split (perfect-recall tree split matching th04_games.py): neither player sees
        # the event, and each player asks usual (u in {0,1}) first, then event (e in {0,1}) in a
        # child decision indexed by own usual move u. In full-width ratio-invariant CFR, every
        # copy ("ev", p, u) sees regrets scaled by eps * reach(u) and therefore plays identically
        # at every eps (O(1) pass-by-pass).
        def branch(event):
            def p1_ev(u0, e0, u1):
                k = ("ev", 1, u1)
                share[1][k] = list(ev[1])
                return G.Decision(1, k, {e1: G.End(N[e0, e1] if event else M[u0, u1]) for e1 in (0, 1)})

            def p1_u(u0, e0):
                k = ("u", 1)
                share[1][k] = list(us[1])
                return G.Decision(1, k, {u1: p1_ev(u0, e0, u1) for u1 in (0, 1)})

            def p0_ev(u0):
                k = ("ev", 0, u0)
                share[0][k] = list(ev[0])
                return G.Decision(0, k, {e0: p1_u(u0, e0) for e0 in (0, 1)})

            k0 = ("u", 0)
            share[0][k0] = list(us[0])
            return G.Decision(0, k0, {u0: p0_ev(u0) for u0 in (0, 1)})
        tree = G.Chance([(1.0 - eps, branch(False)), (eps, branch(True))])

    elif kind == "one":
        # P0 sees the event (2 decisions of 2 moves); P1 is blind (1 decision of 4 moves (u, e)).
        both_opts = [(u, e) for u in (0, 1) for e in (0, 1)]
        share[1][("b", 1)] = [us[1][u] * ev[1][e] for u, e in both_opts]

        def branch(event):
            k0 = ("ev" if event else "u", 0)
            share[0][k0] = list(ev[0] if event else us[0])
            return G.Decision(0, k0, {
                a: G.Decision(1, ("b", 1), {
                    (u, e): G.End(N[a, e] if event else M[a, u]) for u, e in both_opts
                }) for a in (0, 1)
            })
        tree = G.Chance([(1.0 - eps, branch(False)), (eps, branch(True))])

    elif kind == "neither":
        # Both players are blind (1 decision of 4 moves (u, e) each).
        both_opts = [(u, e) for u in (0, 1) for e in (0, 1)]
        share[0][("b", 0)] = [us[0][u] * ev[0][e] for u, e in both_opts]
        share[1][("b", 1)] = [us[1][u] * ev[1][e] for u, e in both_opts]

        def branch(event):
            return G.Decision(0, ("b", 0), {
                (u0, e0): G.Decision(1, ("b", 1), {
                    (u1, e1): G.End(N[e0, e1] if event else M[u0, u1]) for u1, e1 in both_opts
                }) for u0, e0 in both_opts
            })
        tree = G.Chance([(1.0 - eps, branch(False)), (eps, branch(True))])

    else:
        raise ValueError(f"Unknown one_stage kind: {kind}")

    game = G.Game.from_tree(tree, f"os_{kind}_{eps:g}")
    alone = make_alone(game)
    x = game.plans([np.r_[1.0, np.concatenate([share[p][k] for k in side.keys])] for p, side in enumerate(game.side)])
    return game, alone, x


# ------------------------------------------------------------------------------------------------ Family 2: two_stage


def draw_two_stage(seed, least=0.15, price=0.05):
    """Draw a two-stage event game meeting used_shares in [0.15,0.40] U [0.60,0.85] and unused_loss >= price."""
    return T4.draw_event(seed, least=least, price=price)


def draw_tiny_price(seed, least=0.15, lo=0.002, hi=0.01):
    """Draw a two-stage event game with at least one unused action having loss in [lo, hi] (and all >= lo).

    Checks that the game has a unique equilibrium (free == [0, 0]) and all used shares >= least.
    """
    rng = np.random.default_rng(seed)
    while True:
        E = rng.uniform(-0.5, 0.5, (2, 2, 2, 2))
        eg = T4.event_alone(E)
        s = G.solve(eg, inner=True)
        used = s.used
        there = [s.x[p][side.above] > 0 for p, side in enumerate(eg.side)]
        if s.free != [0, 0]:
            continue
        ok = True
        unused_losses = []
        for u, x, q, l, t in zip(used, s.x, s.sigma, s.loss, there):
            if not ((u[1:3] & (x[1:3] >= least)).all() and (q[u] >= least).all()):
                ok = False
                break
            ul = l[t & ~u]
            if len(ul) > 0:
                if (ul < lo).any():
                    ok = False
                    break
                unused_losses.extend(ul.tolist())
        if ok and any(lo <= v <= hi for v in unused_losses):
            usual = [T4.mixing(rng), T4.mixing(rng)]
            return usual, E, s.sigma, float(min(unused_losses))


def make_alone(game):
    """Copy of game keeping only the event branch (child[1] of root chance node 0).

    NOTE: Explicitly rebuilds alone.AT so th_games.Game.gradient(p=1, ...) does NOT read stale
    usual-branch payoffs from game.AT (a latent bug in th04_games.py:488 when called directly).
    """
    assert game.nodes["kind"][0] == 1 and game.nodes["edges"][0] == 2
    ends = np.flatnonzero(game.nodes["kind"] == 0) >= game.child[1]
    alone = copy.copy(game)
    alone.A = sp.csr_matrix(((game.end_chance * game.end_value)[ends], tuple(game.end_seq[:, ends])), shape=game.A.shape)
    alone.AT = alone.A.T.tocsr()
    return alone


def build_two_stage(kind, eps, parts):
    """Build a two-stage rare-event game: EN, NE, LN, NL, NN, D_event_only_s2, D_coupled_s2.

    EN, NE, LN, NL, NN use th04_games.rare().
    D_event_only_s2 (17F style): neither player sees event at stage 1 (blind (u1, e1));
      usual branch ends after stage 1 paying M[u1, v1];
      event branch proceeds to stage 2 paying E[e1, f1, e2, f2] where BOTH players know the event occurred.
    D_coupled_s2 (paired structural control for D_event_only_s2):
      identical to NN — stage 2 is reachable in BOTH usual and event branches at the SAME infosets,
      so stage 2 is coupled across usual and event (predicts 1/eps^2 last-iterate per digit).
    """
    usual, E, sigma = parts
    if kind in ("EN", "NE", "LN", "NL", "NN"):
        game, alone, x = T4.rare(kind, eps, usual, E, sigma)
        alone.AT = alone.A.T.tocsr()
        return game, alone, x
    elif kind == "D_coupled_s2":
        game, alone, x = T4.rare("NN", eps, usual, E, sigma)
        alone.AT = alone.A.T.tocsr()
        game.name = "D_coupled_s2"
        return game, alone, x
    elif kind == "D_event_only_s2":
        (M, qm), _ = usual
        share = [{}, {}]
        both = [(u, e) for u in (0, 1) for e in (0, 1)]
        for p in (0, 1):
            share[p][(1, None, None)] = [
                (qm[p] if u == 0 else 1.0 - qm[p]) * sigma[p][1 + e] for u, e in both
            ]
            for (u1, e1) in both:
                share[p][(2, (u1, e1), True)] = [sigma[p][3 + 2 * e1 + e] for e in (0, 1)]

        def usual_branch():
            return G.Decision(0, (1, None, None), {
                (u0, e0): G.Decision(1, (1, None, None), {
                    (u1, e1): G.End(M[u0, u1]) for u1, e1 in both
                }) for u0, e0 in both
            })

        def event_branch():
            return G.Decision(0, (1, None, None), {
                (u0, e0): G.Decision(1, (1, None, None), {
                    (u1, e1): G.Decision(0, (2, (u0, e0), True), {
                        e2: G.Decision(1, (2, (u1, e1), True), {
                            f2: G.End(E[e0, e1, e2, f2]) for f2 in (0, 1)
                        }) for e2 in (0, 1)
                    }) for u1, e1 in both
                }) for u0, e0 in both
            })

        game = G.Game.from_tree(G.Chance([(1.0 - eps, usual_branch()), (eps, event_branch())]), "D_event_only_s2")
        alone = make_alone(game)
        x = game.plans([np.r_[1.0, np.concatenate([share[p][k] for k in side.keys])] for p, side in enumerate(game.side)])
        return game, alone, x
    else:
        raise ValueError(f"Unknown two_stage kind: {kind}")


# ------------------------------------------------------------------------------------------------ TH09TREE exporter


def write_th09_tree(path, game, eps):
    """Write a compact TH09TREE binary file for th09_exact.rs and th09_sample.rs.

    Header:
      i32[8]: [num_nodes, num_edges, num_infosets, total_actions, p0_infosets, p1_infosets, event_root, 0]
      f64[2]: [eps, payoff_range]
    Body:
      i32[num_nodes]: kind (0=term, 1=chance, 2=p0, 3=p1)
      i32[num_nodes]: first_edge
      i32[num_nodes]: num_edges
      i32[num_nodes]: infoset (-1 if not decision; mapped to 0..num_infosets)
      i32[num_edges]: child
      f64[num_nodes]: value (full game terminal payoff to P0)
      f64[num_nodes]: event_value (event-branch terminal payoff to P0, 0 on usual leaves)
      f64[num_edges]: prob (chance edge probability)
      i32[num_infosets]: owner (0 or 1)
      i32[num_infosets]: info_offset (offset into 0..total_actions)
      i32[num_infosets]: info_count
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    kind_raw = game.nodes["kind"].astype(np.int32)
    edges_raw = game.nodes["edges"].astype(np.int32)
    info_raw = game.nodes["info"].astype(np.int32)
    val_raw = game.nodes["value"].astype(np.float64)
    first_raw = (np.cumsum(edges_raw, dtype=np.int64) - edges_raw).astype(np.int32)
    child_raw = game.child.astype(np.int32)
    prob_raw = game.prob.astype(np.float64)

    assert kind_raw[0] == 1 and edges_raw[0] == 2, "Expected root chance node with (usual, event) branches"
    event_root = int(child_raw[1])

    # Map th_games info IDs to dense 0..num_infosets, preserving owner and action counts
    num_nodes = len(kind_raw)
    num_edges = len(child_raw)
    info_map = {}
    owners = []
    counts = []
    infoset_of_node = np.full(num_nodes, -1, dtype=np.int32)
    for u in range(num_nodes):
        if kind_raw[u] >= 2:
            raw_id = int(info_raw[u])
            if raw_id not in info_map:
                info_map[raw_id] = len(owners)
                owners.append(int(game.owner[raw_id]))
                counts.append(int(edges_raw[u]))
            else:
                assert counts[info_map[raw_id]] == int(edges_raw[u])
            infoset_of_node[u] = info_map[raw_id]

    num_infosets = len(owners)
    owners = np.array(owners, dtype=np.int32)
    counts = np.array(counts, dtype=np.int32)
    offsets = (np.cumsum(counts, dtype=np.int64) - counts).astype(np.int32)
    total_actions = int(counts.sum())
    p0_infosets = int((owners == 0).sum())
    p1_infosets = int((owners == 1).sum())

    # Event terminal mask: nodes with index >= event_root (since DFS writes usual subtree before event subtree)
    # Verify via BFS from event_root just to be 100% safe.
    in_event = np.zeros(num_nodes, dtype=bool)
    stack = [event_root]
    while stack:
        u = stack.pop()
        if not in_event[u]:
            in_event[u] = True
            f0, n0 = int(first_raw[u]), int(edges_raw[u])
            for e in range(f0, f0 + n0):
                stack.append(int(child_raw[e]))
    event_val = np.where((kind_raw == 0) & in_event, val_raw, 0.0).astype(np.float64)
    term_vals = val_raw[kind_raw == 0]
    payoff_range = float(term_vals.max() - term_vals.min())

    with open(path, "wb") as f:
        f.write(struct.pack("<8i2d", num_nodes, num_edges, num_infosets, total_actions,
                            p0_infosets, p1_infosets, event_root, 0, float(eps), payoff_range))
        f.write(kind_raw.tobytes())
        f.write(first_raw.tobytes())
        f.write(edges_raw.tobytes())
        f.write(infoset_of_node.tobytes())
        f.write(child_raw.tobytes())
        f.write(val_raw.tobytes())
        f.write(event_val.tobytes())
        f.write(prob_raw.tobytes())
        f.write(owners.tobytes())
        f.write(offsets.tobytes())
        f.write(counts.tobytes())
    return path


def write_cfrtree1(path, game):
    """Save a CFRTREE1 file for lab-edf5768.exe."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return game.save(path)


def diag_event_curves(diag_path, game, alone, eps):
    """Parse lab-edf5768.exe --diag output (with --diag-every 1) and compute pass-by-pass event_err/eps.

    Returns (steps, event_err_over_eps_last).
    """
    # Build mapping from lab-edf5768 infoset index (0..N-1) -> th_games side sequences.
    # th_games.Game.save writes owner in order 0..len(game.owner)-1 matching game.nodes["info"].
    n_info = len(game.owner)
    side_pos = {int(num): (p, k) for p in (0, 1) for k, num in enumerate(game.side[p].number)}

    steps = []
    errs = []
    cur_step = None
    cur_sig = [np.ones(s.n) for s in game.side]
    cur_seen = 0

    with open(diag_path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 16:
                continue
            step = int(parts[3])
            info_id = int(parts[6])
            sig_vals = [float(x) for x in parts[15].split(";")]
            p, k = side_pos[info_id]
            s = game.side[p]
            a0 = int(s.start[k])
            cur_sig[p][a0:a0 + len(sig_vals)] = sig_vals
            if cur_step is None:
                cur_step = step
            cur_seen += 1
            if cur_seen == n_info:
                x = game.plans(cur_sig)
                errs.append(float(alone.nash_conv(x) / eps))
                steps.append(cur_step)
                cur_step = None
                cur_seen = 0
    return np.array(steps, dtype=np.int64), np.array(errs, dtype=np.float64)


def last_crossing_wait(steps, vals, delta, horizon):
    """Exact wait = last pass with vals >= delta, plus 1. Censored = True if vals[-1] >= delta."""
    above = np.flatnonzero(vals >= delta)
    if len(above) == 0:
        return 1, False
    last_idx = int(above[-1])
    if last_idx == len(vals) - 1:
        return int(horizon) + 1, True
    return int(steps[last_idx]) + 1, False


def main():
    print(f"th09_games quick sanity on trial seed {TRIAL_SEED}")
    parts1 = draw_one_stage(TRIAL_SEED)
    for k in ONE_STAGE_SUBFAMILIES:
        g, alone, x = build_one_stage(k, 0.01, parts1)
        print(f"  one_stage/{k:8s}: nodes={len(g.nodes):3d} infosets={len(g.owner)} nc(eq)={g.nash_conv(x):.2e} ev(eq)={alone.nash_conv(x)/0.01:.2e}")
    parts2 = draw_two_stage(TRIAL_SEED)
    for k in TWO_STAGE_SUBFAMILIES:
        g, alone, x = build_two_stage(k, 0.01, parts2)
        d01 = T4.passes_a_digit(g, x)
        print(f"  two_stage/{k:15s}: nodes={len(g.nodes):3d} infosets={len(g.owner):2d} nc(eq)={g.nash_conv(x):.2e} ev(eq)={alone.nash_conv(x)/0.01:.2e} formula_d={d01:.1f}")
    tp = draw_tiny_price(TRIAL_SEED)
    print(f"  tiny_price: min_unused_loss={tp[3]:.5f}")


if __name__ == "__main__":
    main()
