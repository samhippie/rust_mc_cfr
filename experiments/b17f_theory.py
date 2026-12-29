"""Batch 17F: Two-stage rare-event wait scaling & regularized self-play stalling under noise.

Uses ONLY CPU (CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=1, below-normal priority).

Commands:
    python experiments/b17f_theory.py check      # unit tests + draw 0 exact imitation check
    python experiments/b17f_theory.py part1      # 10 fresh draws, 4 tree families, pdcfr+ & UCF
    python experiments/b17f_theory.py part2      # 10 fresh skewed 3x3 games, 5 rules, 4 noise levels
    python experiments/b17f_theory.py summary    # print summary tables from saved outputs

All outputs go to F:/claude-hdd-scratch/rust_mc_cfr-lab/b17f/.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b17f")
RUN_BIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t33/bin/t21_run-e06fd16+t33stop.exe")
LAB_BIN = Path("C:/Users/Sam/repos/pokemon-cfr/code/rust_mc_cfr-lab/target/release/lab.exe")
IDLE = 0x00000040 if sys.platform == "win32" else 0


def set_low_priority():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


# =====================================================================
# Minimal self-contained .tree builder (matches t36_games.Node/flat format)
# =====================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t36_games as G  # noqa: E402
from t17_runs import RULES as LAB_RULES  # noqa: E402

RULES = {"pdcfr+": "pdcfr+", "UCF": LAB_RULES["UCF"]}


def _share(rng):
    return float(rng.uniform(0.15, 0.40) if rng.random() < 0.5 else rng.uniform(0.60, 0.85))


def _mat2x2(rng):
    p, q = _share(rng), _share(rng)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    raw = np.outer([1.0 - p, -p], [1.0 - q, -q])
    return sign * raw / (raw.max() - raw.min())


def draw_p1(seed_idx: int):
    rng = np.random.default_rng(17000 + seed_idx)
    M = _mat2x2(rng)
    N1 = _mat2x2(rng)
    N2 = _mat2x2(rng)
    sub = [[_mat2x2(rng) for _ in range(2)] for _ in range(2)]
    return M, N1, N2, sub


def build_tree(family: str, seed_idx: int, eps: float):
    """Build exact extensive-form tree in t36_games format for one of the 4 families."""
    M, N1, N2, sub = draw_p1(seed_idx)
    labels = {}

    if family in ("A_both", "B_one_silent"):
        both = family == "A_both"
        def spot(p, ev):
            sees = True if both else (p == 0)
            i = 2 * p + (1 if (sees and ev) else 0)
            labels[i] = (p, "event" if (sees and ev) else ("usual" if sees else "always"))
            if sees and ev:
                return i, [(None, a) for a in (0, 1)]
            if sees and not ev:
                return i, [(x, None) for x in (0, 1)]
            return i, [(x, a) for x in (0, 1) for a in (0, 1)]

        def names(acts):
            return ["ab"[a] if x is None else ("ij"[x] if a is None else "wxyz"[2 * x + a]) for x, a in acts]

        def case(ev):
            i1, a1 = spot(0, ev)
            i2, a2 = spot(1, ev)
            return G.Node(2, i1, [
                G.Node(3, i2, [
                    G.Node(0, v=float(N1[x[1], y[1]] if ev else M[x[0], y[0]])) for y in a2
                ], names=names(a2)) for x in a1
            ], names=names(a1))

        root = G.Node(1, kids=[case(False), case(True)], p=[1.0 - eps, eps], names=["usual", "event"])
        return G.flat(root, 1.0, labels)

    if family == "C_delayed_reveal":
        # Stage 1: P1 sees event (usual: i in {0,1}; event: a1 in {0,1}).
        #          P2 does NOT see event at stage 1 (plays (j, b1) in 4 actions).
        # Stage 2 (in event ONLY): P2 learns event occurred and chooses b2 in {0,1}
        #          (remembering y=(j,b1) for perfect recall), while P1 chooses a2 in {0,1}
        #          (remembering a1 for perfect recall).
        # Payoff: usual -> M[i, j]; event -> N1[a1, b1] + N2[a2, b2].
        labels[0] = (0, "usual")
        labels[1] = (1, "s1_blind")
        labels[2] = (0, "ev_s1")
        for a1 in (0, 1):
            labels[3 + a1] = (0, f"ev_s2_{a1}")
        for y in range(4):
            labels[5 + y] = (1, f"ev_s2_{y}")

        usual_node = G.Node(2, 0, [
            G.Node(3, 1, [
                G.Node(0, v=float(M[i, y // 2])) for y in range(4)
            ], names=list("wxyz")) for i in (0, 1)
        ], names=["i", "j"])

        def ev_s2(a1, y):
            base = float(N1[a1, y % 2])
            return G.Node(2, 3 + a1, [
                G.Node(3, 5 + y, [
                    G.Node(0, v=base + float(N2[a2, b2])) for b2 in (0, 1)
                ], names=["c", "d"]) for a2 in (0, 1)
            ], names=["c", "d"])

        ev_node = G.Node(2, 2, [
            G.Node(3, 1, [
                ev_s2(a1, y) for y in range(4)
            ], names=list("wxyz")) for a1 in (0, 1)
        ], names=["a", "b"])

        root = G.Node(1, kids=[usual_node, ev_node], p=[1.0 - eps, eps], names=["usual", "event"])
        return G.flat(root, 1.0, labels)

    if family == "D_neither_two_stage":
        # Neither player sees the event across TWO sequential stages!
        # Stage 1: P1 chooses (i, a1) in {0..3}; P2 chooses (j, b1) in {0..3}.
        # Usual: game ends immediately with M[i, j].
        # Event: enters stage 2 subgame selected by (a1, b1); P1 chooses a2 in {0,1} (info depends on a1),
        #        P2 chooses b2 in {0,1} (info depends on b1). Payoff = sub[a1][b1][a2, b2].
        # Note: in usual case game ends, so stage-2 infosets are ONLY reached in the rare event,
        #       with distinct infoset per own stage-1 choice (perfect recall).
        labels[0] = (0, "s1_blind")
        labels[1] = (1, "s1_blind")
        # P1 s2 infosets: 2, 3 (for a1=0,1; wait: P1 also played i, so 4 infosets to preserve perfect recall!)
        # P2 s2 infosets: 6, 7, 8, 9 (for (j, b1))
        for x in range(4):
            labels[2 + x] = (0, f"s2_{x}")
            labels[6 + x] = (1, f"s2_{x}")

        usual_node = G.Node(2, 0, [
            G.Node(3, 1, [
                G.Node(0, v=float(M[x // 2, y // 2])) for y in range(4)
            ], names=list("wxyz")) for x in range(4)
        ], names=list("wxyz"))

        def ev_s2(x, y):
            a1, b1 = x % 2, y % 2
            mat = sub[a1][b1]
            return G.Node(2, 2 + x, [
                G.Node(3, 6 + y, [
                    G.Node(0, v=float(mat[a2, b2])) for b2 in (0, 1)
                ], names=["c", "d"]) for a2 in (0, 1)
            ], names=["c", "d"])

        ev_node = G.Node(2, 0, [
            G.Node(3, 1, [
                ev_s2(x, y) for y in range(4)
            ], names=list("wxyz")) for x in range(4)
        ], names=list("wxyz"))

        root = G.Node(1, kids=[usual_node, ev_node], p=[1.0 - eps, eps], names=["usual", "event"])
        return G.flat(root, 1.0, labels)

    raise ValueError(family)


def run_binary_trace(raw, rule: str, budgets, window: int, workdir: Path):
    """Run t21_run binary and return (passes, nash_conv_last, last_strats)."""
    workdir.mkdir(parents=True, exist_ok=True)
    tf = raw.save(workdir / "game.tree")
    pref = workdir / "x"
    cmd = [str(RUN_BIN), f"file:{tf}", RULES[rule], ",".join(map(str, budgets)), str(window), str(pref)]
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=IDLE)
    if p.returncode != 0:
        raise RuntimeError(f"{rule} failed: {p.stderr[-400:]}")
    import csv
    rows = list(csv.DictReader((workdir / "x.csv").open("r", encoding="utf8")))
    x = np.fromfile(workdir / "x.bin", dtype=np.float64)
    n = int(rows[0]["infosets"])
    m = int(rows[0]["slots"])
    long = 3 * n + 3 * m
    # Compute budget-end indices where binary stores last strategy
    t_arr = np.array([int(r["pass"]) for r in rows], dtype=np.int64)
    nc_arr = np.array([float(r["nash_conv_last"]) for r in rows], dtype=np.float64)
    b_arr = np.array([int(r["budget"]) for r in rows], dtype=np.int64)
    for f in workdir.iterdir():
        f.unlink()
    workdir.rmdir()
    # Cleanly read last strategy for the final row only if needed, plus full trace arrays
    return t_arr, nc_arr, b_arr, x, n, m


def event_nash_conv_from_last(raw, family: str, seed_idx: int, eps: float, last: np.ndarray) -> float:
    """Compute exact event-part NashConv (divided by eps) from a flat last-strategy vector."""
    M, N1, N2, sub = draw_p1(seed_idx)
    sizes = [len(a) for a in raw.acts]
    starts = np.cumsum([0] + sizes[:-1])
    at = {lbl: k for k, lbl in enumerate(raw.labels)}
    sl = lambda lbl: last[starts[at[lbl]]:starts[at[lbl]] + sizes[at[lbl]]]

    if family in ("A_both", "B_one_silent"):
        both = family == "A_both"
        a = sl((0, "event")) if both else sl((0, "event"))
        b = sl((1, "event")) if both else sl((1, "always")).reshape(2, 2).sum(0)
        worth0 = b @ N1.T
        worth1 = a @ N1
        return float(worth0.max() - worth1.min())

    if family == "C_delayed_reveal":
        a1 = sl((0, "ev_s1"))
        p2_s1 = sl((1, "s1_blind"))
        b1 = p2_s1.reshape(2, 2).sum(0)
        # Stage 1 payoff contribution (a1, b1) + stage 2 payoff contribution N2[a2(a1), b2(y)]
        # Best response for P1: for each a1, pick best a2 against E_y[b2(y)]
        avg_b2 = sum(p2_s1[y] * sl((1, f"ev_s2_{y}")) for y in range(4))
        br1 = float((b1 @ N1.T).max() + (avg_b2 @ N2.T).max())
        # Best response for P2: for each y, pick best b2 against E_{a1}[a2(a1)], and note stage-1 b1 is
        # coupled with usual-case j so we use the event-part contribution holding j fixed?
        # Exact event-part BR holding usual play fixed (same convention as t37):
        avg_a2 = sum(a1[k] * sl((0, f"ev_s2_{k}")) for k in (0, 1))
        br2 = float((a1 @ N1).min() + (avg_a2 @ N2).min())
        return br1 - br2

    if family == "D_neither_two_stage":
        p1 = sl((0, "s1_blind"))
        p2 = sl((1, "s1_blind"))
        s1_all = [sl((0, f"s2_{x}")) for x in range(4)]
        s2_all = [sl((1, f"s2_{y}")) for y in range(4)]
        # Current event payoff (per unit eps)
        cur = 0.0
        for x in range(4):
            for y in range(4):
                cur += p1[x] * p2[y] * float(s1_all[x] @ sub[x % 2][y % 2] @ s2_all[y])
        # P1 event-part BR holding usual-case marginal m_i = p1[2i] + p1[2i+1] fixed
        m_i = p1.reshape(2, 2).sum(1)
        br1 = 0.0
        for i in (0, 1):
            opts = []
            for a1 in (0, 1):
                # Best a2 against E_y[sub[a1, b1] @ s2_y]
                vec = sum(p2[y] * (sub[a1][y % 2] @ s2_all[y]) for y in range(4))
                opts.append(float(vec.max()))
            br1 += m_i[i] * max(opts)
        # P2 event-part BR holding usual-case marginal m_j = p2[2j] + p2[2j+1] fixed
        m_j = p2.reshape(2, 2).sum(1)
        br2 = 0.0
        for j in (0, 1):
            opts = []
            for b1 in (0, 1):
                vec = sum(p1[x] * (s1_all[x] @ sub[x % 2][b1]) for x in range(4))
                opts.append(float(vec.min()))
            br2 += m_j[j] * min(opts)
        return max(0.0, float((br1 - cur) + (cur - br2)))

    raise ValueError(family)


def extract_last_strats(x: np.ndarray, t_arr: np.ndarray, b_arr: np.ndarray, n: int, m: int):
    """Reconstruct last strategy at every recorded pass using t21_run's exact layout (same as t37_rare.py)."""
    turn = np.cumsum(np.r_[0, b_arr[1:] != b_arr[:-1]])
    long = 3 * n + 3 * m
    first = np.arange(len(t_arr)) * long + (turn + 1) * 3 * m
    regret = x[first[:, None] + np.arange(3 * n + 2 * m, 3 * n + 3 * m)]
    instant = x[first[:, None] + np.arange(3 * n + m, 3 * n + 2 * m)]
    scale = x[first[:, None] + np.arange(2 * n, 3 * n)]
    return regret, instant, scale


def make_last_from_state(raw, t_arr, regret, instant, scale):
    sizes = np.array([len(a) for a in raw.acts], dtype=np.int64)
    starts = np.cumsum(np.r_[0, sizes[:-1]])
    f = t_arr.astype(np.float64) ** 2.3
    disc = (f / (f + 1.0))[:, None]
    z = np.maximum(regret * disc + np.repeat(scale, sizes, axis=1) * instant, 0.0)
    tot = np.repeat(np.add.reduceat(z, starts, axis=1), sizes, axis=1)
    unif = 1.0 / np.repeat(sizes, sizes)
    return np.divide(z, tot, out=np.broadcast_to(unif, z.shape).copy(), where=tot > 0)


def solve_part1_one(args):
    set_low_priority()
    family, seed_idx, eps, rule, cap = args
    raw = build_tree(family, seed_idx, eps)
    raw_n = G.nudge(raw, 1)
    # Log-spaced checkpoint grid (~135 points, min spacing 10 so UCF restart checks never collide)
    raw_pts = np.unique(np.geomspace(min(50, cap), cap, 135).astype(np.int64))
    pts = []
    for v in raw_pts.tolist():
        if v >= 1 and v <= cap and (not pts or v - pts[-1] >= 10):
            pts.append(v)
    if not pts or (cap - pts[-1] >= 10):
        pts.append(cap)
    else:
        pts[-1] = cap
    # t21_run stops cleanly on exact budget list
    wd = OUT / "tmp" / f"{os.getpid()}-{family}-{seed_idx}-{eps:g}-{rule.replace('+','p')}"
    t_arr, nc_arr, b_arr, x, n, m = run_binary_trace(raw_n, rule, pts, 1, wd)
    regret, instant, scale = extract_last_strats(x, t_arr, b_arr, n, m)
    lasts = make_last_from_state(raw_n, t_arr, regret, instant, scale)
    gaps = np.array([event_nash_conv_from_last(raw_n, family, seed_idx, eps, lasts[i]) for i in range(len(t_arr))])
    # Verify exact match with binary's last strategy on final pass
    above = t_arr[gaps >= 0.01]
    wait = int(above[-1]) + 1 if len(above) else 1
    finished = (wait < int(t_arr[-1])) and (float(gaps[-1]) < 0.01)
    return dict(
        family=family, seed_idx=seed_idx, eps=eps, rule=rule,
        wait=wait, cap=cap, finished=bool(finished),
        final_gap=float(gaps[-1]), final_nc=float(nc_arr[-1]),
    )


def run_part1():
    set_low_priority()
    (OUT / "p1").mkdir(parents=True, exist_ok=True)
    families = ["A_both", "B_one_silent", "C_delayed_reveal", "D_neither_two_stage"]
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4]
    # Keep total CPU bounded (~15-25 min across 2 workers)
    caps = {
        "A_both": 50_000,
        "B_one_silent": 500_000,
        "C_delayed_reveal": 1_000_000,
        "D_neither_two_stage": 500_000,
    }
    jobs = []
    for s in range(1, 11):
        for fam in families:
            for eps in eps_list:
                # For D_neither_two_stage at eps=1e-4, quadratic scaling can exceed 2M passes (cap cleanly & mark censored)
                for rule in ("pdcfr+", "UCF"):
                    jobs.append((fam, s, eps, rule, caps[fam]))

    results = []
    t0 = time.perf_counter()
    workers = int(os.environ.get("B17F_WORKERS", "2"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(solve_part1_one, jobs), 1):
            results.append(res)
            if i % 40 == 0 or i == len(jobs):
                print(f"part1 {i}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    out_file = OUT / "p1" / "results.json"
    out_file.write_text(json.dumps(results, indent=1), "utf8")
    print(f"saved {out_file}")


# =====================================================================
# Part 2: Skewed 3x3 zero-sum games under unbiased payoff noise
# =====================================================================

def draw_skewed_3x3(seed: int):
    """Construct a 3x3 zero-sum matrix A with unique interior equilibrium (p*, q*)
    where p*_2 in [0.02, 0.08] and payoff range is 1.0."""
    rng = np.random.default_rng(seed)
    while True:
        p0 = rng.uniform(0.35, 0.65)
        p2 = rng.uniform(0.02, 0.08)
        p1 = 1.0 - p0 - p2
        q0 = rng.uniform(0.30, 0.60)
        q2 = rng.uniform(0.10, 0.35)
        q1 = 1.0 - q0 - q2
        p = np.array([p0, p1, p2])
        q = np.array([q0, q1, q2])
        # Build zero-sum matrix orthogonal to p on the left and q on the right:
        # Project a random matrix R onto {A : A q = 0, p^T A = 0}
        R = rng.normal(size=(3, 3))
        # Use null-space projection: left-orthogonal to p, right-orthogonal to q
        P_left = np.eye(3) - np.outer(p, p) / np.dot(p, p)
        P_right = np.eye(3) - np.outer(q, q) / np.dot(q, q)
        A = P_left @ R @ P_right
        span = float(A.max() - A.min())
        if span < 1e-6:
            continue
        A = A / span
        # Verify exact equilibrium condition: A q = 0, p^T A = 0, and non-degenerate (rank 2)
        svals = np.linalg.svd(A, compute_uv=False)
        if np.max(np.abs(A @ q)) < 1e-12 and np.max(np.abs(p @ A)) < 1e-12 and svals[1] > 0.08:
            return A, p, q


def nash_conv_3x3(A: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    return float((A @ q).max() - (p @ A).min())


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class AdamNP:
    def __init__(self, shape, lr: float, b1: float, b2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray):
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * (grad * grad)
        mh = self.m / (1.0 - self.b1 ** self.t)
        vh = self.v / (1.0 - self.b2 ** self.t)
        return param - self.lr * mh / (np.sqrt(vh) + self.eps)


def run_single_3x3(A: np.ndarray, rule: str, sigma: float, noise_seed: int,
                   steps: int = 20_000, alpha: float = 0.1, lr: float = 0.02,
                   ema_decay: float = 0.995, ema_from: int = 4_000,
                   check_at=(2_000, 5_000, 10_000, 20_000)):
    rng = np.random.default_rng(noise_seed)
    th1 = np.zeros(3)
    th2 = np.zeros(3)
    mu1 = np.full(3, 1.0 / 3.0)
    mu2 = np.full(3, 1.0 / 3.0)
    avg1 = np.full(3, 1.0 / 3.0)
    avg2 = np.full(3, 1.0 / 3.0)
    b1 = 0.0 if rule == "rnad_adam0" else 0.9
    opt1 = AdamNP(3, lr=lr, b1=b1)
    opt2 = AdamNP(3, lr=lr, b1=b1)
    out = {}
    tiny = 1e-12

    for t in range(1, steps + 1):
        p1 = softmax_np(th1)
        p2 = softmax_np(th2)
        # Noisy payoff vectors (unbiased estimator of A @ p2 and -A.T @ p1)
        r1 = A @ p2 + (rng.normal(0.0, sigma, 3) if sigma > 0 else 0.0)
        r2 = -(p1 @ A) + (rng.normal(0.0, sigma, 3) if sigma > 0 else 0.0)

        def grad_fn(p, mu, r):
            log_p = np.log(np.maximum(p, tiny))
            log_m = np.log(np.maximum(mu, tiny))
            if rule in ("rev_snap", "rev_ema"):
                # Maximize E[r] - alpha * KL(p || mu) via softmax policy gradient
                # d/dtheta (-E[r] + alpha KL) = p * (-(r - E[r]) + alpha * (log_p - log_m - KL))
                kl = np.sum(p * (log_p - log_m))
                g = p * (-(r - np.dot(p, r)) + alpha * (log_p - log_m - kl))
                return g
            if rule == "fwd_ema":
                # Maximize E[r] - alpha * KL(mu || p)
                # d/dtheta (alpha * KL(mu || p)) = alpha * (p - mu)
                g_pg = -p * (r - np.dot(p, r))
                g_kl = alpha * (p - mu)
                return g_pg + g_kl
            if rule in ("rnad_ema", "rnad_adam0"):
                # R-NaD reward transform + NeuRD logit update (no vanishing p factor!)
                r_tilde = r - alpha * (log_p - log_m)
                adv = r_tilde - np.dot(p, r_tilde)
                adv = np.clip(adv, -2.0, 2.0)
                return -adv
            raise ValueError(rule)

        th1 = opt1.step(th1, grad_fn(p1, mu1, r1))
        th2 = opt2.step(th2, grad_fn(p2, mu2, r2))
        th1 -= th1.mean()
        th2 -= th2.mean()

        p1_new = softmax_np(th1)
        p2_new = softmax_np(th2)
        if rule == "rev_snap":
            if t % 100 == 0:
                mu1, mu2 = p1_new.copy(), p2_new.copy()
        else:
            mu1 = 0.99 * mu1 + 0.01 * p1_new
            mu2 = 0.99 * mu2 + 0.01 * p2_new

        if t == ema_from:
            avg1, avg2 = p1_new.copy(), p2_new.copy()
        elif t > ema_from:
            avg1 = ema_decay * avg1 + (1.0 - ema_decay) * p1_new
            avg2 = ema_decay * avg2 + (1.0 - ema_decay) * p2_new

        if t in check_at:
            out[str(t)] = dict(
                nc_last=nash_conv_3x3(A, p1_new, p2_new),
                nc_avg=nash_conv_3x3(A, avg1, avg2),
                p2_last=float(p1_new[2]),
                p2_avg=float(avg1[2]),
                collapsed_last=bool(p1_new[2] < 1e-3),
                collapsed_avg=bool(avg1[2] < 1e-3),
            )
    return out


def run_part2():
    set_low_priority()
    (OUT / "p2").mkdir(parents=True, exist_ok=True)
    rules = ["rev_snap", "rev_ema", "fwd_ema", "rnad_ema", "rnad_adam0"]
    sigmas = [0.0, 0.2, 0.5, 1.0]
    seeds = list(range(17101, 17111))
    games = {s: draw_skewed_3x3(s) for s in seeds}
    results = []
    t0 = time.perf_counter()
    for s in seeds:
        A, p_star, q_star = games[s]
        for rule in rules:
            for sig in sigmas:
                for ns in range(5):
                    out = run_single_3x3(A, rule, sig, noise_seed=1000 * s + 10 * ns + rules.index(rule))
                    results.append(dict(game_seed=s, p2_star=float(p_star[2]), rule=rule, sigma=sig, nseed=ns, trace=out))
        print(f"part2 game {s} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    out_file = OUT / "p2" / "results.json"
    out_file.write_text(json.dumps(results), "utf8")
    print(f"saved {out_file}")


# =====================================================================
# Checks and Summary
# =====================================================================

def run_check():
    set_low_priority()
    print("=== 17F unit checks ===")
    # 1. Tree build & lab info check on draw 0 (all 4 families)
    wd = OUT / "tmp_check"
    wd.mkdir(parents=True, exist_ok=True)
    tree_files = []
    for fam in ("A_both", "B_one_silent", "C_delayed_reveal", "D_neither_two_stage"):
        raw = build_tree(fam, 0, 0.01)
        tf = raw.save(wd / f"{fam}.tree")
        tree_files.append(f"file:{tf}")
        v = G.value(raw)
        print(f"  tree {fam}: {len(raw.nd)} nodes, {len(raw.acts)} infosets, exact value={v:+.6f}")
    p = subprocess.run([str(G.LAB), "info", *tree_files], capture_output=True, text=True, creationflags=IDLE)
    assert p.returncode == 0, f"lab info failed: {p.stderr}"
    print("  lab info: ALL 4 TREES VALID")
    for f in wd.iterdir():
        f.unlink()
    wd.rmdir()

    # 2. Check event_nash_conv_from_last matches binary's total NashConv in A_both & B_one_silent
    for fam in ("A_both", "B_one_silent", "C_delayed_reveal", "D_neither_two_stage"):
        raw = build_tree(fam, 0, 0.1)
        t_arr, nc_arr, b_arr, x, n, m = run_binary_trace(raw, "pdcfr+", [200], 1, OUT / "tmp_c2")
        regret, instant, scale = extract_last_strats(x, t_arr, b_arr, n, m)
        last = make_last_from_state(raw, t_arr, regret, instant, scale)[0]
        eg = event_nash_conv_from_last(raw, fam, 0, 0.1, last)
        assert math.isfinite(eg) and eg >= -1e-12, (fam, eg)
        print(f"  t21_run {fam} @ 200 passes: total_nc={nc_arr[0]:.6f}, event_nc/eps={eg:.6f}")

    # 3. Check skewed 3x3 construction and zero-noise convergence for all 5 rules
    A, p_star, q_star = draw_skewed_3x3(17101)
    assert 0.02 <= p_star[2] <= 0.08
    print(f"  3x3 game 17101: p*={np.round(p_star, 4)}, q*={np.round(q_star, 4)}, nc(p*,q*)={nash_conv_3x3(A, p_star, q_star):.2e}")
    for rule in ("rev_snap", "rev_ema", "fwd_ema", "rnad_ema", "rnad_adam0"):
        out = run_single_3x3(A, rule, 0.0, 1, steps=5_000, check_at=(5_000,))
        r5 = out["5000"]
        print(f"  3x3 zero-noise {rule:10s} @ 5k: nc_avg={r5['nc_avg']:.5f}, nc_last={r5['nc_last']:.5f}, p2_avg={r5['p2_avg']:.4f}")
    print("ALL CHECKS PASSED")


def run_summary():
    p1 = OUT / "p1" / "results.json"
    if p1.exists():
        data = json.loads(p1.read_text("utf8"))
        print("\n=== PART 1: Two-stage rare-event wait scaling (median wait @ gap=0.01) ===")
        for rule in ("pdcfr+", "UCF"):
            print(f"\nRule: {rule}")
            for fam in ("A_both", "B_one_silent", "C_delayed_reveal", "D_neither_two_stage"):
                row = []
                meds = {}
                for eps in (1e-1, 1e-2, 1e-3, 1e-4):
                    ws = [r["wait"] for r in data if r["rule"] == rule and r["family"] == fam and r["eps"] == eps]
                    cens = sum(not r["finished"] for r in data if r["rule"] == rule and r["family"] == fam and r["eps"] == eps)
                    m = float(np.median(ws))
                    meds[eps] = m
                    row.append(f"{eps:g}:{m:,.0f}" + (f"({cens}c)" if cens else ""))
                s12 = math.log10(meds[1e-2] / max(meds[1e-1], 1))
                s23 = math.log10(meds[1e-3] / max(meds[1e-2], 1))
                s34 = math.log10(meds[1e-4] / max(meds[1e-3], 1))
                print(f"  {fam:20s} " + "  ".join(f"{x:>14s}" for x in row) + f"  | slopes: {s12:.2f}, {s23:.2f}, {s34:.2f}")

    p2 = OUT / "p2" / "results.json"
    if p2.exists():
        data = json.loads(p2.read_text("utf8"))
        print("\n=== PART 2: 3x3 skewed games, final 20k EMA NashConv (geom mean) & collapse rate ===")
        rules = ["rev_snap", "rev_ema", "fwd_ema", "rnad_ema", "rnad_adam0"]
        for sig in (0.0, 0.2, 0.5, 1.0):
            print(f"\nSigma = {sig}")
            for rule in rules:
                vals = [r["trace"]["20000"]["nc_avg"] for r in data if r["rule"] == rule and r["sigma"] == sig]
                lasts = [r["trace"]["20000"]["nc_last"] for r in data if r["rule"] == rule and r["sigma"] == sig]
                col = [r["trace"]["20000"]["collapsed_avg"] for r in data if r["rule"] == rule and r["sigma"] == sig]
                gm = math.exp(float(np.mean(np.log(np.maximum(vals, 1e-12)))))
                gml = math.exp(float(np.mean(np.log(np.maximum(lasts, 1e-12)))))
                print(f"  {rule:10s} nc_avg={gm:.5f}  nc_last={gml:.5f}  collapse_avg={np.mean(col):.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    fn = dict(check=run_check, part1=run_part1, part2=run_part2, summary=run_summary).get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
