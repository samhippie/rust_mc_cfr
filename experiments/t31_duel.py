"""Topic 31, P2 to P5: duels as tree files and as arrays

`write` makes the lab's `duel` with the topic's keys (levels=2N+1, draw=0, win, loss or tie) as a tree file, node for node as
`lab export` does, with these changes on request:
  see=0      the other's choices are not seen
  twist=W    adds W * D[t1][t2][a1][a2] to the log-odds of moving up, D seeded normal: the types change which action is good
  shown      player 1 also sees player 2's type, from the start
  pay="sum"  the final level itself (the sum of the stages' results) instead of its sign
  copy=K     K > 0 breaks exact ties: every payoff times its own 1 + 1e-13 u, u uniform on -1..1 with seed K
`write_separated` makes the control without dependence between stages: new types every stage, no level carried over, every
stage's result (+1, -1, 0) paid. Its tree grows 48 times a stage.

`Duel` and `Separated` hold the same games as arrays over the public history h (both players' choices and the moves so far),
which makes a pass cheap enough for Python. `python experiments/t31_duel.py` checks all of it on the pilot's seeds.
"""
import io
import math
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t31")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/bin/lab-814bb49+t20.exe"
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
STAY, SPREAD, EDGE, T = 0.2, 1.0, 0.5, 2
IDLE, U64 = 0x40, (1 << 64) - 1


def call(args):
    """Runs the lab at Idle priority. It raises itself to below normal at its start, so this sets Idle again after that"""
    import ctypes
    k = ctypes.windll.kernel32
    p = subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=IDLE)

    def lower():
        for wait in (0.05, 0.3, 1.0):
            time.sleep(wait)
            if p.poll() is not None:
                return
            k.SetPriorityClass(ctypes.c_void_p(int(p._handle)), IDLE)
    threading.Thread(target=lower, daemon=True).start()
    out, err = p.communicate()
    if p.returncode:
        raise RuntimeError(err[-600:])
    return out


def run(paths, rule, steps, *more, columns=("nash_conv", "nash_conv_last", "value")):
    text = call([LAB, "run", "--jobs", 1, "--games", ",".join(f"file:{p}" for p in paths), "--algos", rule, "--est", "full", "--steps", steps, *more])
    return pd.read_csv(io.StringIO(text), comment="#")[["game", "steps", *columns, "seconds"]]


# ---------------------------------------------------------------- the generator


def mix(*words):
    h = 0x243F6A8885A308D3
    for w in words:
        h = ((h ^ w) + 0x9E3779B97F4A7C15) & U64
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & U64
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & U64
        h ^= h >> 31
    return h


def gaussian(*words):
    h = mix(*words)
    u = ((h >> 11) + 0.5) / (1 << 53)
    v = (mix(h) >> 11) / (1 << 53)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2 * math.pi * v)


def moves(seed, A=2, twist=0.0):
    """[t1][t2][a1][a2] -> chances of up, down, stay"""
    P = np.zeros((T, T, A, A, 3))
    for t1, t2, a, b in np.ndindex(T, T, A, A):
        z = SPREAD * gaussian(seed, a, b, 0x7AB1E) + EDGE * (t1 - t2)
        if twist:
            z += twist * gaussian(seed, a, b, t1, t2, 0x7715)
        up = 1.0 / (1.0 + math.exp(-z))
        P[t1, t2, a, b] = (1 - STAY) * up, (1 - STAY) * (1 - up), STAY
    return P


STEP = np.array([1, -1, 0])


def histories(N, A):
    """For k = 0..N: the level after each public history h of k stages; h -> h * 3AA + (a1 * A + a2) * 3 + move"""
    lev = [np.zeros(1, int)]
    for _ in range(N):
        lev.append((lev[-1][:, None] + np.tile(STEP, A * A)[None, :]).ravel())
    return lev


# ---------------------------------------------------------------- tree files


def save(path, name, kind, edges, info, value, children, chance, player):
    rec = np.zeros(len(kind), np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]))
    rec["k"], rec["e"], rec["i"], rec["v"] = kind, edges, info, value
    nb = name.encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"CFRTREE1" + struct.pack("<4Q", len(nb), len(kind), len(children), len(player)) + nb + rec.tobytes()
                     + children.astype("<u4").tobytes() + chance.astype("<f8").tobytes() + player.astype("u1").tobytes()
                     + np.arange(1, len(player) + 1, dtype="<u8").tobytes())
    return path


class Arrays:
    """Nodes with known preorder places, put together group by group"""

    def __init__(self, n):
        self.kind, self.edges = np.zeros(n, int), np.zeros(n, int)
        self.info, self.value = np.full(n, 0xFFFFFFFF, np.int64), np.zeros(n)
        self.links = []

    def add(self, at, kind, children, info=None, chance=None):
        """nodes AT (m,), children (m, k)"""
        self.kind[at], self.edges[at] = kind, children.shape[1]
        if info is not None:
            self.info[at] = info
        self.links.append((at, children, chance))

    def write(self, path, name, player):
        first = np.concatenate([[0], np.cumsum(self.edges)])
        child, chance = np.zeros(first[-1], int), np.zeros(first[-1])
        for at, ch, p in self.links:
            e = first[at][:, None] + np.arange(ch.shape[1])
            child[e] = ch
            if p is not None:
                chance[e] = p
        return save(path, name, self.kind, self.edges, self.info, self.value, child, chance, np.asarray(player))


def jitter(n, copy):
    return 1 + 1e-13 * np.random.default_rng(copy).uniform(-1, 1, n) if copy else np.ones(n)


def write(path, seed, N, A=2, see=1, twist=0.0, shown=False, pay="sign", copy=0):
    P, B = moves(seed, A, twist), 3 * A * A
    size = [1]                                      # the subtree of player 1's node with k stages to go
    for _ in range(N):
        size.append(1 + A * (1 + A * (1 + 3 * size[-1])))
    g = Arrays(1 + T * T * size[N])
    t = np.repeat(np.arange(T * T), 1)              # the pair of types of each node of this stage
    at, lev, h = 1 + t * size[N], np.zeros(T * T, int), np.zeros(T * T, int)
    own = [np.zeros(T * T, int), np.zeros(T * T, int)]           # each player's view of the history
    g.add(np.zeros(1, int), 1, at[None, :], chance=np.full((1, T * T), 1 / T**2))
    player, count = [], 0
    for k in range(N, 0, -1):
        s2, sc, sn = 1 + A * (1 + 3 * size[k - 1]), 1 + 3 * size[k - 1], size[k - 1]
        t1, t2 = t // T, t % T
        view = 3 * A * A if see else 3 * A
        n = view ** (N - k)
        i1 = count + (own[0] * T + t1) * (T if shown else 1) + (t2 if shown else 0)
        n1 = n * T * (T if shown else 1)
        i2 = count + n1 + own[1] * T + t2
        player += [0] * n1 + [1] * (n * T)
        count += n1 + n * T
        c1 = at[:, None] + 1 + np.arange(A) * s2
        g.add(at, 2, c1, info=i1)
        c2 = c1[:, :, None] + 1 + np.arange(A) * sc
        g.add(c1.ravel(), 3, c2.reshape(-1, A), info=np.repeat(i2, A))
        c3 = c2[..., None] + 1 + np.arange(3) * sn
        g.add(c2.ravel(), 1, c3.reshape(-1, 3), chance=P[t1, t2].reshape(-1, 3))
        a, b, m = (x.ravel() for x in np.broadcast_arrays(np.arange(A)[None, :, None, None], np.arange(A)[None, None, :, None], np.arange(3)[None, None, None, :]))
        a, b, m = (np.tile(x, len(at)) for x in (a, b, m))
        rep = lambda x: np.repeat(x, B)
        own = [rep(own[0]) * view + ((a * A + b) * 3 + m if see else a * 3 + m), rep(own[1]) * view + ((b * A + a) * 3 + m if see else b * 3 + m)]
        at, t, lev = c3.ravel(), rep(t), rep(lev) + STEP[m]
    g.value[at] = (np.sign(lev) if pay == "sign" else lev) * jitter(len(at), copy)
    return g.write(path, f"duel {seed} at {N}", player)


def write_separated(path, seed, N, A=2, copy=0):
    P, B = moves(seed, A), 3 * A * A
    size = [1]
    for _ in range(N):                               # chance (types), player 1, player 2, chance (move)
        size.append(1 + T * T * (1 + A * (1 + A * (1 + 3 * size[-1]))))
    g = Arrays(size[N])
    at, won, own = np.zeros(1, int), np.zeros(1), [np.zeros(1, int), np.zeros(1, int)]
    player, count = [], 0
    for k in range(N, 0, -1):
        sn = size[k - 1]
        sc = 1 + 3 * sn
        s2 = 1 + A * sc
        s1 = 1 + A * s2
        c0 = at[:, None] + 1 + np.arange(T * T) * s1
        g.add(at, 1, c0, chance=np.full(c0.shape, 1 / T**2))
        at = c0.ravel()
        t = np.tile(np.arange(T * T), len(c0))
        won, own = np.repeat(won, T * T), [np.repeat(own[0], T * T) * T + t // T, np.repeat(own[1], T * T) * T + t % T]
        n = (B * T) ** (N - k) * T
        player += [0] * n + [1] * n
        c1 = at[:, None] + 1 + np.arange(A) * s2
        g.add(at, 2, c1, info=count + own[0])
        c2 = c1[:, :, None] + 1 + np.arange(A) * sc
        g.add(c1.ravel(), 3, c2.reshape(-1, A), info=np.repeat(count + n + own[1], A))
        count += 2 * n
        c3 = c2[..., None] + 1 + np.arange(3) * sn
        g.add(c2.ravel(), 1, c3.reshape(-1, 3), chance=P[t // T, t % T].reshape(-1, 3))
        b = np.tile(np.arange(B), len(at))
        own = [np.repeat(x, B) * B + b for x in own]
        at, won = c3.ravel(), np.repeat(won, B) + STEP[b % 3]
    g.value[at] = won * jitter(len(at), copy)
    return g.write(path, f"separated duel {seed} at {N}", player)


# ---------------------------------------------------------------- the same games as arrays


def match(R):
    p = np.maximum(R, 0)
    s = p.sum(-1, keepdims=True)
    return np.where(s > 0, p / np.where(s > 0, s, 1), 1 / R.shape[-1])


class Game:
    """Strategies are s[p][k]: (views of player p at stage k, actions). `values(p, s)` gives player p's counterfactual values q[k] of its
    actions against the other player's part of s, with p itself playing `pick(k, q)` below (default: its part of s)"""

    def uniform(self):
        return [[np.full((n, self.A), 1 / self.A) for n in self.views[p]] for p in (0, 1)]

    def own_reach(self, p, s):
        r = [np.ones(self.views[p][0])]
        for k in range(self.N - 1):
            r.append(self.carry(p, r[k][:, None] * s[p][k]))
        return r

    def gain(self, p, s, best=lambda k, q: q.max(1)):
        """player p's best value against the other's part of s"""
        return self.values(p, s, best)[1]

    def nash_conv(self, s, best=lambda k, q: q.max(1)):
        return self.gain(0, s, best) + self.gain(1, s, best)

    def solve(self, steps, rule="dcfr", at=()):
        """Alternating full passes as the lab runs them: DCFR(1.5, 0, 2) or CFR. Returns the average, and NashConv at the steps AT"""
        R = [[np.zeros((n, self.A)) for n in self.views[p]] for p in (0, 1)]
        S = [[np.zeros((n, self.A)) for n in self.views[p]] for p in (0, 1)]
        s, out = self.uniform(), {}
        for t in range(1, steps + 1):
            for p in (0, 1):
                w = t**2 if rule == "dcfr" else 1
                for k, r in enumerate(self.own_reach(p, s)):
                    S[p][k] += w * r[:, None] * s[p][k]
                q, _ = self.values(p, s)
                for k in range(self.N):
                    if rule == "dcfr" and t > 1:
                        R[p][k] *= np.where(R[p][k] > 0, (t - 1) ** 1.5 / ((t - 1) ** 1.5 + 1), 0.5)
                    R[p][k] += q[k] - (s[p][k] * q[k]).sum(1, keepdims=True)
                    s[p][k] = match(R[p][k])
            if t in at:
                out[t] = self.nash_conv([[match(x) for x in S[p]] for p in (0, 1)])
        return [[match(x) for x in S[p]] for p in (0, 1)], out


class Duel(Game):
    """views: h * T + own type, for both players (h counts player 1's choice first)"""

    def __init__(self, seed, N, A=2, twist=0.0, pay="sign", copy=0):
        self.N, self.A, self.B = N, A, 3 * A * A
        P = moves(seed, A, twist).reshape(T, T, -1)                               # [t1][t2][block]
        c = np.full((1, T, T), 1 / T**2)
        self.c = [c]
        for _ in range(N):
            c = (c[:, None] * np.moveaxis(P, 2, 0)[None]).reshape(-1, T, T)
            self.c.append(c)
        lev = histories(N, A)[N]
        v = (np.sign(lev) if pay == "sign" else lev)[:, None, None]
        self.C = c * v * jitter(c.size, copy).reshape(c.shape)
        self.views = [[self.B**k * T for k in range(N)]] * 2

    def carry(self, p, x):
        """(views, a) -> the next stage's views, repeated over the other's choice and the move"""
        x = x.reshape(-1, T, self.A).transpose(0, 2, 1)                           # h, a, t
        x = x[:, :, None, None] if p == 0 else x[:, None, :, None]
        return np.broadcast_to(x, (len(x), self.A, self.A, 3, T)).reshape(-1)

    def others(self, p, s):
        """the counterfactual reach of player p's views per stage, and the other's own reach at the end"""
        r = self.own_reach(1 - p, s)
        end = self.carry(1 - p, r[-1][:, None] * s[1 - p][-1]).reshape(-1, T)
        w = "htu,hu->ht" if p == 0 else "htu,ht->hu"
        return [np.einsum(w, self.c[k], r[k].reshape(-1, T)).ravel() for k in range(self.N)], end

    def values(self, p, s, pick=None):
        r = self.own_reach(1 - p, s)
        end = self.carry(1 - p, r[-1][:, None] * s[1 - p][-1]).reshape(-1, T)
        u = np.einsum("htu,hu->ht", self.C, end) if p == 0 else -np.einsum("htu,ht->hu", self.C, end)
        q = [None] * self.N
        for k in range(self.N - 1, -1, -1):
            u = u.reshape(-1, self.A, self.A, 3, T).sum((2, 3) if p == 0 else (1, 3))      # h, a, t
            q[k] = u.transpose(0, 2, 1).reshape(-1, self.A)
            u = pick(k, q[k]) if pick else (s[p][k] * q[k]).sum(1)
            u = u.reshape(-1, T)
        return q, float(u.sum())


class Separated(Game):
    """views: (h, own types so far, own type now) = ((h * T^k + past) * T + now). With `merged`, one view per own type and stage: the history,
    which does not matter, is forgotten"""

    def __init__(self, seed, N, A=2, copy=0):
        self.N, self.A, self.B = N, A, 3 * A * A
        self.P = moves(seed, A)                                                   # t1 t2 a1 a2 m
        self.views = [[(self.B * T) ** k * T for k in range(N)]] * 2
        self.c, self.pay = [np.ones((1, 1, 1))], []
        rng = np.random.default_rng(copy)
        for k in range(N):
            H = self.B**k
            u = 1 + 1e-13 * rng.uniform(-1, 1, (H, T, T, A, A)) if copy else 1.0
            self.pay.append((self.P @ STEP)[None] / T**2 * u * np.ones((H, 1, 1, 1, 1)))    # h t1 t2 a1 a2, with the types' chance
            if k + 1 < N:                                                          # chance's reach of (h', past types of both)
                x = np.einsum("hij,tuabm->habmitju", self.c[k], self.P / T**2)
                self.c.append(x.reshape(H * self.B, T ** (k + 1), T ** (k + 1)))

    def carry(self, p, x):
        k = round(math.log(len(x) / T, self.B * T))
        x = x.reshape(self.B**k, T ** (k + 1), self.A).transpose(0, 2, 1)          # h, a, types so far
        x = x[:, :, None, None] if p == 0 else x[:, None, :, None]
        x = np.broadcast_to(x, (len(x), self.A, self.A, 3, T ** (k + 1))).reshape(-1)
        return np.repeat(x, T)                                                     # the next type, whichever it is

    def values(self, p, s, pick=None):
        r = self.own_reach(1 - p, s)
        q, u = [None] * self.N, None
        for k in range(self.N - 1, -1, -1):
            H, past = self.B**k, T**k
            o = (r[k][:, None] * s[1 - p][k]).reshape(H, past, T * self.A)         # the other's reach of (h, past, type, choice)
            if p == 0:
                m = o @ self.pay[k].transpose(0, 2, 4, 1, 3).reshape(H, T * self.A, T * self.A)      # h, other's past, t1 a1
                x = self.c[k] @ m
            else:
                m = o @ -self.pay[k].transpose(0, 1, 3, 2, 4).reshape(H, T * self.A, T * self.A)
                x = self.c[k].transpose(0, 2, 1) @ m
            x = x.reshape(H, past * T, self.A)
            if u is not None:                                                      # u: h' (a1 a2 m), own types so far
                x = x + u.reshape(H, self.A, self.A, 3, past * T).sum((2, 3) if p == 0 else (1, 3)).transpose(0, 2, 1)
            q[k] = x.reshape(-1, self.A)
            u = pick(k, q[k]) if pick else (s[p][k] * q[k]).sum(1)
            if k:
                u = u.reshape(-1, T).sum(1).reshape(H, past)
        return q, float(u.sum())


# ---------------------------------------------------------------- checks


def name(seed, n, A=2, see=1):
    return f"duel:seed={seed}:stages={n}:actions={A}:types=2:levels={2 * n + 1}:see={see}:draw=0:stay=0.2:spread=1:edge=0.5+scale:1000+clip:1"


def body(path):
    b = Path(path).read_bytes()
    nl, n, ne, ni = struct.unpack_from("<4Q", b, 8)
    at = 40 + nl
    rec = np.frombuffer(b, np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]), n, at)
    return rec, np.frombuffer(b, "<u4", ne, at + 17 * n), np.frombuffer(b, "<f8", ne, at + 17 * n + 4 * ne), np.frombuffer(b, "u1", ni, at + 17 * n + 12 * ne)


def same(a, b):
    """The same tree up to the numbering of infosets: (nodes, largest difference in chances and payoffs) or why not"""
    (r, c, p, w), (r2, c2, p2, w2) = body(a), body(b)
    if len(r) != len(r2) or (r["k"] != r2["k"]).any() or (c != c2).any() or len(w) != len(w2):
        return f"differs: {len(r)} {len(r2)} nodes, {len(w)} {len(w2)} infosets"
    d = r["k"] >= 2
    pairs = np.unique(np.stack([r["i"][d], r2["i"][d]], 1), axis=0)
    if not len(pairs) == len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])):
        return "infosets differ"
    return f"{len(r)} nodes, {len(w)} infosets, chances within {np.abs(p - p2).max():.0e}, payoffs within {np.abs(r['v'] - r2['v']).max():.0e}"


def check():
    tmp = HOME / "check"
    tmp.mkdir(parents=True, exist_ok=True)
    for seed, n, A, see in ((9001, 1, 2, 1), (9002, 2, 2, 0), (9003, 3, 2, 1), (9004, 4, 2, 1), (9005, 4, 2, 0), (9006, 3, 3, 1)):
        call([LAB, "export", name(seed, n, A, see), tmp / "a.tree"])
        print(f"seed {seed}, {n} stages, {A} actions, see={see}:", same(write(tmp / "b.tree", seed, n, A, see), tmp / "a.tree"), flush=True)
    call([LAB, "export", name(9003, 3) + "+refine:1:0", tmp / "a.tree"])
    print("types shown:", same(write(tmp / "b.tree", 9003, 3, shown=True), tmp / "a.tree"))
    for what, seed, n, tree, game in [("duel", 9001, n, write, Duel) for n in (1, 2, 3, 4)] + [("separated", 9002, n, write_separated, Separated) for n in (1, 2, 3)]:
        f = tree(tmp / f"{what}{n}.tree", seed, n)
        for rule in ("dcfr", "cfr"):
            d = run([f], rule, 300, "--at", "10,100,300")
            t0 = time.time()
            _, mine = game(seed, n).solve(300, rule, (10, 100, 300))
            lab = d.drop_duplicates("steps").set_index("steps").nash_conv
            print(f"{what} {seed} at {n}, {rule}: " + ", ".join(f"{k}: lab {lab[k]:.6e} mine {v:.6e}" for k, v in mine.items()) + f"; {(time.time() - t0) * 1000 / 300:.1f} ms a pass here, lab {d.seconds.max() * 1000 / 300:.1f}", flush=True)


if __name__ == "__main__":
    check()
