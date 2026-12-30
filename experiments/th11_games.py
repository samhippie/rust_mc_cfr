"""Topic T11 game builders: exact 17F D_neither_two_stage & T8 Gap (b) cohorts.

Seed blocks (reserved in topics/theory/used-games.md):
  - T11-A fresh: 963,000-963,011 (n=12)
  - T11-A used diagnostic (NEVER pooled): 17F 17001-17010 (n=10)
  - T11-B fresh: 963,100-963,299 (n=200: 100 depth-1 at 963,100-963,199, 100 depth-2 at 963,200-963,299)
  - T11-B used diagnostic (NEVER pooled): T8 p2-942512, p2-942953
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import th_games as G  # noqa: E402
import th04_games as T4  # noqa: E402
import th08_games as M8  # noqa: E402
import th09_games as M9  # noqa: E402

T11A_USED_SEEDS = list(range(17001, 17011))
T11A_FRESH_SEEDS = list(range(963000, 963012))
T11A_EPS = [0.1, 10.0 ** -1.5, 0.01]
T11A_HORIZON = 5_000_000

T11B_D1_SEEDS = list(range(963100, 963200))
T11B_D2_SEEDS = list(range(963200, 963300))
T11B_HORIZON = 100_000
T11B_SNAP = 10_000
T11B_P2_USED = [(942512, 100.0, "p2-942512"), (942953, 100.0, "p2-942953")]


# ------------------------------------------------------------------------------------------------ T11-A: exact 17F D_neither_two_stage


def _share(rng):
    return float(rng.uniform(0.15, 0.40) if rng.random() < 0.5 else rng.uniform(0.60, 0.85))


def _mat2x2(rng):
    p, q = _share(rng), _share(rng)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    raw = np.outer([1.0 - p, -p], [1.0 - q, -q])
    return sign * raw / (raw.max() - raw.min())


def draw_b17f_p1(seed: int):
    """Exact RNG stream of b17f_theory.draw_p1(seed_idx) where seed = 17000 + seed_idx.

    Draws M, N1, N2 (unused by D_neither_two_stage, kept for exact stream parity with 17F), and sub[2][2].
    """
    rng = np.random.default_rng(seed)
    M = _mat2x2(rng)
    N1 = _mat2x2(rng)
    N2 = _mat2x2(rng)
    sub = [[_mat2x2(rng) for _ in range(2)] for _ in range(2)]
    return M, N1, N2, sub


def build_d_neither_two_stage(seed: int, eps: float):
    """Build 17F's exact D_neither_two_stage tree in th_games format.

    Stage 1: neither player sees the event; P0 picks x in {0..3} (i=x//2, a1=x%2),
             P1 picks y in {0..3} (j=y//2, b1=y%2).
    Usual (1 - eps): game ends immediately paying M[x//2, y//2].
    Event (eps): enters stage 2 subgame sub[x%2][y%2]; P0 observes own x (infoset s2_x),
                 P1 observes own y (infoset s2_y), paying sub[x%2][y%2][a2, b2].
    Note: stage-2 infosets are ONLY reached in the event branch.
    Returns (game, alone).
    """
    M, _N1, _N2, sub = draw_b17f_p1(seed)
    acts4 = list("wxyz")
    acts2 = ["c", "d"]

    usual_node = G.Decision(0, ("s1_blind", 0), {
        acts4[x]: G.Decision(1, ("s1_blind", 1), {
            acts4[y]: G.End(float(M[x // 2, y // 2])) for y in range(4)
        }) for x in range(4)
    })

    def ev_s2(x, y):
        mat = sub[x % 2][y % 2]
        return G.Decision(0, ("s2", 0, x), {
            acts2[a2]: G.Decision(1, ("s2", 1, y), {
                acts2[b2]: G.End(float(mat[a2, b2])) for b2 in (0, 1)
            }) for a2 in (0, 1)
        })

    ev_node = G.Decision(0, ("s1_blind", 0), {
        acts4[x]: G.Decision(1, ("s1_blind", 1), {
            acts4[y]: ev_s2(x, y) for y in range(4)
        }) for x in range(4)
    })

    tree = G.Chance([(1.0 - eps, usual_node), (eps, ev_node)])
    game = G.Game.from_tree(tree, f"b17f_D_{seed}_{eps:g}")
    alone = M9.make_alone(game)
    return game, alone


# ------------------------------------------------------------------------------------------------ T11-B: Gap (b) trembled games


def _depth1_signaling_game(seed: int):
    """Depth-1-per-player chance-dealt game: each player observes a private card (0 or 1) and acts ONCE (2 or 3 actions).

    Because each player moves at most once per path, `th08_games.trembled(base, eps)` preserves exact Identities (1)-(3)
    with zero info-set splitting and `own_reach(I) == 1` identically at every place!
    """
    rng = np.random.default_rng(seed)
    alpha = float(rng.uniform(0.3, 0.7))
    beta = float(rng.uniform(0.3, 0.7))
    k0 = 3 if (seed % 4 == 3) else 2
    k1 = 3 if (seed % 4 == 1) else 2
    mats = [[M8._zero_val_matrix(rng, rng.dirichlet(np.full(k0, 2.5)), rng.dirichlet(np.full(k1, 2.5)), scale=1.0)
             + float(rng.uniform(-0.3, 0.3))
             for _ in range(2)] for _ in range(2)]
    branches = []
    for c0, p0 in ((0, alpha), (1, 1.0 - alpha)):
        for c1, p1 in ((0, beta), (1, 1.0 - beta)):
            mat = mats[c0][c1]
            sub = G.Decision(0, f"p0_c{c0}", {
                a: G.Decision(1, f"p1_c{c1}", {
                    b: G.End(float(mat[a, b])) for b in range(k1)
                }) for a in range(k0)
            })
            branches.append((p0 * p1, sub))
    return G.Game.from_tree(G.Chance(branches), f"d1sig-{seed}")


def build_t11b_game(seed: int):
    """Build one T11-B fresh Gap (b) trembled game.

    Returns (name, depth_cls, eps, model, game, exec_eps).
      - 963,100..963,199: depth-1-per-player (chance-forced trembled(), own_reach == 1, exec_eps == 0.0)
          963,100..963,149 -> eps = 1e-2; 963,150..963,199 -> eps = 1e-3
      - 963,200..963,299: depth-2-per-player (exec-tremble, exact Identities 1-3 w/ factor (1-eps), x_hat >= c_I > 0)
          963,200..963,249 -> eps = 1e-2; 963,250..963,299 -> eps = 1e-3
    """
    if 963100 <= seed < 963200:
        eps = 1e-2 if seed < 963150 else 1e-3
        if seed % 2 == 0:
            rng = np.random.default_rng(seed)
            k = 3 if (seed % 4 == 0) else 4
            mat = M8._zero_val_matrix(
                rng,
                rng.dirichlet(np.full(k, 2.0)),
                rng.dirichlet(np.full(k, 2.0)),
                scale=1.0,
            )
            base = G.Game.matrix(mat, name=f"d1mat-{seed}")
            subtype = f"matrix_{k}x{k}"
        else:
            base = _depth1_signaling_game(seed)
            subtype = "depth1_private"
        g = M8.trembled(base, eps, max_nodes=20_000)
        return f"b-{seed}", "depth1", eps, f"chance-forced:{subtype}", g, 0.0
    elif 963200 <= seed < 963300:
        eps = 1e-2 if seed < 963250 else 1e-3
        r = seed % 3
        if r == 0:
            g = M8.tiny_share_tree(seed, delta_range=(1e-4, 2e-2))
            subtype = "tiny_share"
        elif r == 1:
            g = M8.control_tree(seed)
            subtype = "control"
        else:
            g = M8.offpath_amp_tree(seed, amp=10.0)
            subtype = "offpath_amp10"
        return f"b-{seed}", "depth2", eps, f"exec-tremble:{subtype}", g, eps
    else:
        raise ValueError(f"Seed {seed} outside T11-B range 963100..963299")
