"""Topic T8 game transforms and tree generators.

    import th08_games as M
    gt = M.trembled(game, eps=1e-2)                # chance-forced transform (exact Identities 1-3, perfect recall)
    g = M.tiny_share_tree(943_000)                 # P3-MAIN: signaling tree with structural delta in [1e-4, 2e-3], rotations > 0
    g = M.control_tree(943_500)                    # P3-GUARD: normal/rotating tree with delta >= 0.05
    g = M.offpath_amp_tree(942_500, amp=100.0)     # P2: depth-2-per-player tree with amp-scaled off-path subgame

Note on trembled(game, eps):
  Preserving perfect recall in a literal extensive-form tree requires tagging descendant information sets of player p
  with player p's intended earlier action. Thus `chance * opp_reach >= c > 0` holds globally, while `own_reach x(I)`
  stays strictly positive automatically only on depth-1-per-player trees (and can vanish at own depth >= 2). For
  arbitrary-depth trees where every place satisfies `x_hat(I) >= c > 0`, use `th08_run.exe`'s `--exec-eps` mode
  (execution tremble `hat_sigma_I = (1-eps)*sigma_I + eps*uniform_I`), which keeps exact Identities (1)-(3) with
  factor (1-eps) and zero tree blowup. Both tremble models alter the game's equilibrium.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th_games as G  # noqa: E402
import numpy as np  # noqa: E402


def trembled(game, eps, max_nodes=50_000):
    """Chance-forced eps-tremble transform of `game`, keeping exact perfect recall and exact Identities (1)-(3).

    At every decision node of player p with k actions a_0..a_{k-1} and children u_0..u_{k-1}, choosing action a_i
    passes through a chance node that routes to u_i with probability (1 - eps) + eps / k and to every other u_j
    with probability eps / k. To preserve perfect recall, descendant info sets of player p are tagged by p's sequence
    of intended actions. Raises ValueError if the expanded tree would exceed `max_nodes`."""
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    nodes = game.nodes
    kind = nodes["kind"]
    edges = nodes["edges"].astype(int)
    info = nodes["info"].astype(int)
    val = nodes["value"]
    first = np.cumsum(edges) - edges
    child = game.child
    prob = game.prob
    # Map original global info-set id -> (owner, action_names)
    act_names = {}
    for p, side in enumerate(game.side):
        for k_idx, orig in enumerate(side.number):
            act_names[int(orig)] = (p, side.acts[k_idx])

    count = [0]

    def bump():
        count[0] += 1
        if count[0] > max_nodes:
            raise ValueError(f"{game.name}: trembled(eps={eps:g}) exceeds max_nodes={max_nodes}; use exec-eps mode instead")

    def build(u, ctx):
        bump()
        kd = int(kind[u])
        if kd == 0:
            return G.End(float(val[u]))
        f, e = int(first[u]), int(edges[u])
        if kd == 1:
            branches = [(float(prob[f + j]), build(int(child[f + j]), ctx)) for j in range(e)]
            return G.Chance(branches)
        p = kd - 2
        orig = int(info[u])
        _, names = act_names[orig]
        # Key includes player p's intended-action history so perfect recall always holds.
        # When player p moves at most once per path, ctx[p] is always () so no info set splits.
        key = (orig, ctx[p]) if ctx[p] else orig
        if e == 1:
            new_ctx = (ctx[0] + ((orig, 0),), ctx[1]) if p == 0 else (ctx[0], ctx[1] + ((orig, 0),))
            return G.Decision(p, key, {names[0]: build(int(child[f]), new_ctx)})
        moves = {}
        for i in range(e):
            new_ctx = (ctx[0] + ((orig, i),), ctx[1]) if p == 0 else (ctx[0], ctx[1] + ((orig, i),))
            branches = []
            for j in range(e):
                pr = (1.0 - eps + eps / e) if j == i else (eps / e)
                branches.append((pr, build(int(child[f + j]), new_ctx)))
            bump()
            moves[names[i]] = G.Chance(branches)
        return G.Decision(p, key, moves)

    root = build(0, ((), ()))
    return G.Game.from_tree(root, f"{game.name}+tremble:{eps:g}")


def _zero_val_matrix(rng, x, y, scale=1.0):
    """Random matrix A with unique value 0 at (x, y) (x @ A = 0, A @ y = 0)."""
    A = rng.normal(scale=scale, size=(len(x), len(y)))
    A = A - np.outer(np.ones(len(x)), x @ A)
    A = A - np.outer(A @ y, np.ones(len(y)))
    return A


def tiny_share_tree(seed, delta_range=(1e-4, 2e-3), variant=None):
    """Extensive-form game tree with structural equilibrium share delta in delta_range and rotations > 0.

    Structure (signaling/bluffing tree):
      Chance deals Strong (1 - alpha) or Weak (alpha), alpha in [0.3, 0.7].
      Player 0 observes the card:
        - Strong: {bet, check}  (bet strictly dominates check at equilibrium)
        - Weak:   {bet (bluff), check}  (exact equilibrium bluff share = delta)
      Behind `bet`, Player 1 chooses {call, fold} (exact equilibrium call share = q in [0.25, 0.75]).
      Behind `weak:check`, a random 2x2 zero-value rotating subgame keeps rotations >= 2 without shifting delta.
      Total unique NE has free = [0, 0], rotations = 2, least_share = delta.
    variant: None (alternates by seed % 2 between 'signaling' and 'signaling_3x3'), or explicit name."""
    rng = np.random.default_rng(seed)
    delta = float(10.0 ** rng.uniform(np.log10(delta_range[0]), np.log10(delta_range[1])))
    alpha = float(rng.uniform(0.3, 0.7))
    L = float(rng.uniform(1.0, 3.0))
    q = float(rng.uniform(0.25, 0.75))
    # Weak indifference: q * (-L) + (1 - q) * F = 0 => F = q * L / (1 - q)
    # P1 indifference behind bet: (1 - alpha) * V + alpha * delta * (-L) = (1 - alpha + alpha * delta) * F
    F = q * L / (1.0 - q)
    V = F + alpha * delta * (L + F) / (1.0 - alpha)
    # Subgame size behind weak:check
    use_3 = (variant == "signaling_3x3") or (variant is None and (seed % 2 == 1))
    k = 3 if use_3 else 2
    x_sub = rng.dirichlet(np.full(k, 4.0))
    y_sub = rng.dirichlet(np.full(k, 4.0))
    M = _zero_val_matrix(rng, x_sub, y_sub, scale=float(rng.uniform(0.4, 1.0)))
    sub = G.Decision(0, "chk0", {i: G.Decision(1, "chk1", {j: G.End(float(M[i, j])) for j in range(k)}) for i in range(k)})

    def bet_node(val_call):
        return G.Decision(1, "bet", {"call": G.End(float(val_call)), "fold": G.End(float(F))})

    strong = G.Decision(0, "strong", {"bet": bet_node(V), "check": G.End(0.0)})
    weak = G.Decision(0, "weak", {"bet": bet_node(-L), "check": sub})
    return G.Game.from_tree(G.Chance([(1.0 - alpha, strong), (alpha, weak)]), f"tiny-{seed}")


def control_tree(seed):
    """Normal / rotating extensive-form tree with equilibrium shares >= 0.05 and rotations > 0 (for P3-GUARD).

    Alternates between:
      - even seeds: random 2-step tree (both players choose twice, shares in [0.15, 0.85], unique NE, rotations >= 1)
      - odd seeds:  balanced signaling tree with delta in [0.10, 0.45] (same shape as tiny_share_tree, large shares)."""
    if seed % 2 == 1:
        return tiny_share_tree(seed, delta_range=(0.10, 0.45), variant="signaling")
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.15, 0.85, 6)
    x, y = (np.array([a * b, a * (1 - b), (1 - a) * c, (1 - a) * (1 - c)]) for a, b, c in (s[:3], s[3:]))
    A = _zero_val_matrix(rng, x, y, scale=1.0)
    twice = lambda p, end: G.Decision(p, "first", {i: G.Decision(p, f"after {i}", {j: end(2 * i + j) for j in (0, 1)}) for i in (0, 1)})
    return G.Game.from_tree(twice(0, lambda k: twice(1, lambda m: G.End(float(A[k, m])))), f"ctrl-{seed}")


def offpath_amp_tree(seed, amp=1.0):
    """Depth-2-per-player adversarial tree with an amp-scaled rotating subgame behind a losing or tiny-share move.

    Player 0 chooses at root: {main, off}.
      - Behind `main`: a 2x2 (or 3x3) rotating game with value 0 and O(1) payoffs (equilibrium shares in [0.2, 0.8]).
      - Behind `off`:  a 2x2 (or 3x3) rotating subgame shifted down by loss `l` (so `off` is strictly losing for P0
                       against P1's equilibrium mix, or weakly coupled when l is small) with payoffs scaled by `amp`.
    Player 1 does NOT observe P0's first move before P1's first move, OR observes it behind a chance mix, creating
    genuine tree coupling where an off-path place faces amp-times-larger swings while barely affecting equilibrium."""
    rng = np.random.default_rng(seed)
    amp = float(amp)
    mode = seed % 3
    if mode == 0:
        # Both players move twice; P0's `off` branch feeds into P1's shared first decision with small chance leak
        # so P1's strategy swings affect the amp-scaled off-path subgame!
        x0 = rng.dirichlet([3.0, 3.0])
        y0 = rng.dirichlet([3.0, 3.0])
        M_main = _zero_val_matrix(rng, x0, y0, scale=1.0)
        x1 = rng.dirichlet([3.0, 3.0])
        y1 = rng.dirichlet([3.0, 3.0])
        M_off = _zero_val_matrix(rng, x1, y1, scale=amp)
        loss = float(rng.uniform(0.02, 0.15))
        # P0 chooses {main, off}; P0 chooses again {0, 1}; P1 chooses {0, 1} WITHOUT knowing main vs off,
        # then observes whether main/off? No, keeping P1 blind to main vs off couples both directly!
        p1_main = lambda i: G.Decision(1, "p1_first", {j: G.End(float(M_main[i, j])) for j in (0, 1)})
        p1_off = lambda i: G.Decision(1, "p1_first", {j: G.End(float(M_off[i, j] - loss)) for j in (0, 1)})
        root = G.Decision(0, "p0_root", {
            "main": G.Decision(0, "p0_main", {i: p1_main(i) for i in (0, 1)}),
            "off": G.Decision(0, "p0_off", {i: p1_off(i) for i in (0, 1)}),
        })
        return G.Game.from_tree(root, f"offpath-m0-{seed}-amp{amp:g}")
    elif mode == 1:
        # Sequential coupling: both players choose twice (like two_steps), P0's second choice behind action 1
        # has amp-scaled payoffs with a shift making P0's action 1 strictly losing (unless P1 swings toward it).
        s = rng.uniform(0.2, 0.8, 4)
        x_m = np.array([s[0], 1.0 - s[0]])
        y_m = np.array([s[1], 1.0 - s[1]])
        A_m = _zero_val_matrix(rng, x_m, y_m, scale=1.0)
        x_o = np.array([s[2], 1.0 - s[2]])
        y_o = np.array([s[3], 1.0 - s[3]])
        A_o = _zero_val_matrix(rng, x_o, y_o, scale=amp)
        loss = float(rng.uniform(0.05, 0.25))
        # P0 chooses {0 (main), 1 (off)}, then again {0, 1}. P1 chooses {0, 1} blindly, then {0, 1} blindly.
        def p1_tree(pay_fn):
            return G.Decision(1, "p1_0", {
                j: G.Decision(1, f"p1_1_{j}", {k: G.End(float(pay_fn(j, k))) for k in (0, 1)})
                for j in (0, 1)
            })
        root = G.Decision(0, "p0_0", {
            0: G.Decision(0, "p0_main", {i: p1_tree(lambda j, k, i=i: A_m[i, j] + 0.3 * A_m[i, k]) for i in (0, 1)}),
            1: G.Decision(0, "p0_off", {i: p1_tree(lambda j, k, i=i: A_o[i, j] - 0.5 * A_o[i, k] - loss) for i in (0, 1)}),
        })
        return G.Game.from_tree(root, f"offpath-m1-{seed}-amp{amp:g}")
    else:
        # 3-action rotating off-path subgame behind a small-loss opening move with P1 observing with prob 0.5
        x0 = rng.dirichlet([3.0, 3.0, 3.0])
        y0 = rng.dirichlet([3.0, 3.0, 3.0])
        M_main = _zero_val_matrix(rng, x0, y0, scale=1.0)
        x1 = rng.dirichlet([2.0, 2.0, 2.0])
        y1 = rng.dirichlet([2.0, 2.0, 2.0])
        M_off = _zero_val_matrix(rng, x1, y1, scale=amp)
        loss = float(rng.uniform(0.01, 0.1))
        def branch(M, shift, tag):
            return G.Decision(0, f"p0_{tag}", {
                i: G.Chance([
                    (0.5, G.Decision(1, "p1_blind", {j: G.End(float(M[i, j] - shift)) for j in range(3)})),
                    (0.5, G.Decision(1, f"p1_seen_{tag}", {j: G.End(float(M[i, j] - shift)) for j in range(3)})),
                ]) for i in range(3)
            })
        root = G.Decision(0, "p0_root", {"main": branch(M_main, 0.0, "main"), "off": branch(M_off, loss, "off")})
        return G.Game.from_tree(root, f"offpath-m2-{seed}-amp{amp:g}")


def jitter_test_game():
    """Trivially solved game (matching-free: strict dominance on row 0 and col 0) with a tiny perturbation
    so action 1 stays strictly below 0 while experiencing tiny floating-point/sign jitter in m."""
    return G.Game.matrix([[1.0, 2.0], [1.0 - 1e-6, 0.0]], name="trivial-jitter")


def jitter_near_tie_game():
    """Strictly dominated game where P0's action 1 ties at (1, 0) up to 1e-13 (inside dust scale) and experiences
    tiny m oscillation around 0."""
    return G.Game.matrix([[1.0, 2.0], [1.0 - 1e-13, 0.0]], name="trivial-near-tie")
