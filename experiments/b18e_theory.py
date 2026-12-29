"""Batch 18E: Small-game bridge — EMA update cadence & matched-strength R-NaD (CPU only).

Uses 10 fresh skewed 3x3 zero-sum matrix games (seeds 18501..18510, reserved in used-games.md).
Runs strictly CPU-only (CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=1, below-normal priority).

Answers two Batch 17 surprises:
1. Why did rev_ema beat rev_snap by 0.335x in 17F P2 yet hurt 17C-1?
   Compare rev_snap_100, rev_ema_099 (per-step), rev_ema_0995 (per-step), and rev_ema_iter (1x per 100 steps).
2. Does matched-strength R-NaD reward transform (keeping softmax damping, NOT un-damped NeuRD)
   avoid 17C-2's over-sharpening / collapse?
   Compare rnad_matched (eta = alpha * mean_adv_std proxy) vs rnad_weak (0.2x matched, mimicking 17C-2).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b18e")
SEEDS = list(range(18501, 18511))
SIGMAS = [0.0, 0.5, 1.0]
DRAWS = 5
ARMS = ["rev_snap_100", "rev_ema_099", "rev_ema_0995", "rev_ema_iter", "rnad_matched", "rnad_weak"]


def set_low_priority():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def draw_skewed_3x3(seed: int):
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
        R = rng.normal(size=(3, 3))
        P_left = np.eye(3) - np.outer(p, p) / np.dot(p, p)
        P_right = np.eye(3) - np.outer(q, q) / np.dot(q, q)
        A = P_left @ R @ P_right
        span = float(A.max() - A.min())
        if span < 1e-6:
            continue
        A = A / span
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
    def __init__(self, shape, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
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


def run_one(args):
    set_low_priority()
    seed, sigma, draw, arm = args
    A, p_star, q_star = draw_skewed_3x3(seed)
    steps = 20_000
    alpha = 0.1
    lr = 0.02
    ema_eval_decay = 0.995
    ema_from = 4_000
    tiny = 1e-12
    # Match immediate payoff pull: in 3x3 softmax PG with unnormalized r in [-1,1],
    # alpha=0.1 directly multiplies KL(p||mu) in payoff units, so rnad_matched uses eta=alpha,
    # and rnad_weak uses eta=0.2*alpha (mimicking 17C-2's ~4.7x weaker immediate pull).
    eta = alpha if arm == "rnad_matched" else (0.2 * alpha if arm == "rnad_weak" else 0.0)

    rng = np.random.default_rng(1_000_000 + seed * 100 + draw * 10 + int(round(sigma * 10)))
    th1 = np.zeros(3)
    th2 = np.zeros(3)
    mu1 = np.full(3, 1.0 / 3.0)
    mu2 = np.full(3, 1.0 / 3.0)
    avg1 = np.full(3, 1.0 / 3.0)
    avg2 = np.full(3, 1.0 / 3.0)
    opt1 = AdamNP(3, lr=lr, b1=0.9)
    opt2 = AdamNP(3, lr=lr, b1=0.9)

    for t in range(1, steps + 1):
        p1 = softmax_np(th1)
        p2 = softmax_np(th2)
        r1 = A @ p2 + (rng.normal(0.0, sigma, 3) if sigma > 0 else 0.0)
        r2 = -(p1 @ A) + (rng.normal(0.0, sigma, 3) if sigma > 0 else 0.0)

        def grad(p, mu, r):
            log_p = np.log(np.maximum(p, tiny))
            log_m = np.log(np.maximum(mu, tiny))
            if arm.startswith("rnad_"):
                # R-NaD reward transform KEEPING softmax policy-gradient damping (NOT NeuRD!)
                r_tilde = r - eta * (log_p - log_m)
                return -p * (r_tilde - np.dot(p, r_tilde))
            # Reverse-KL regularized softmax policy gradient
            kl = float(np.sum(p * (log_p - log_m)))
            return p * (-(r - np.dot(p, r)) + alpha * (log_p - log_m - kl))

        th1 = opt1.step(th1, grad(p1, mu1, r1))
        th2 = opt2.step(th2, grad(p2, mu2, r2))
        p1_new = softmax_np(th1)
        p2_new = softmax_np(th2)

        if arm in ("rev_snap_100", "rnad_matched", "rnad_weak"):
            if t % 100 == 0:
                mu1 = p1_new.copy()
                mu2 = p2_new.copy()
        elif arm == "rev_ema_099":
            mu1 = 0.99 * mu1 + 0.01 * p1_new
            mu2 = 0.99 * mu2 + 0.01 * p2_new
        elif arm == "rev_ema_0995":
            mu1 = 0.995 * mu1 + 0.005 * p1_new
            mu2 = 0.995 * mu2 + 0.005 * p2_new
        elif arm == "rev_ema_iter":
            if t % 100 == 0:
                # 1 - 0.99^100 = 0.63397 -> decay 0.36603 matches 100 steps of 0.99
                d = 0.99 ** 100
                mu1 = d * mu1 + (1.0 - d) * p1_new
                mu2 = d * mu2 + (1.0 - d) * p2_new

        if t <= ema_from:
            avg1 = p1_new.copy()
            avg2 = p2_new.copy()
        else:
            avg1 = ema_eval_decay * avg1 + (1.0 - ema_eval_decay) * p1_new
            avg2 = ema_eval_decay * avg2 + (1.0 - ema_eval_decay) * p2_new

    nc_ema = nash_conv_3x3(A, avg1, avg2)
    collapsed = bool(avg1[2] < 0.005)
    return {
        "seed": seed,
        "sigma": sigma,
        "draw": draw,
        "arm": arm,
        "nc_ema": nc_ema,
        "p2_ema": float(avg1[2]),
        "p2_star": float(p_star[2]),
        "collapsed": collapsed,
    }


def main():
    set_low_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, sig, d, a) for s in SEEDS for sig in SIGMAS for d in range(DRAWS) for a in ARMS]
    print(f"Running 18E: {len(jobs)} jobs (workers=2, CPU low priority)...", flush=True)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            results.append(r)
            if i % 180 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    out_file = OUT / "results.json"
    out_file.write_text(json.dumps(results, indent=1), "utf8")
    print(f"Saved {out_file} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
