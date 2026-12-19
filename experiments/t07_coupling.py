"""Topic 07: coupling between infosets, and when prediction helps

    python experiments/t07_coupling.py runs [JOBS]       P1's outcomes: plus, plus/predict, pcfr+, dcfr+, pdcfr+
                                                          on the 192 mixed games, 1,000 full-pass iterations
    python experiments/t07_coupling.py couple [JOBS]     the coupling passes on the 192 mixed games
    python experiments/t07_coupling.py leduc             P4: the coupling passes on leduc:ranks=3..6, and four rules
                                                          there (5,000 iterations)
    python experiments/t07_coupling.py check GAME        the Python gainp engine against `lab run`
    python experiments/t07_coupling.py scale [JOBS]      P3: gainp with a coupling-based cap on the prediction
                                                          scale, 136 LP games, 5,000 iterations
    python experiments/t07_coupling.py scale-seeds [JOBS] the chosen cap and gainp, four nudged starts each
    python experiments/t07_coupling.py scale-lab [JOBS]  the lab's own gainp on the same games (the noise between runs)
    python experiments/t07_coupling.py pair              P2/P6: the two-infoset (pair) model
    python experiments/t07_coupling.py records           P5/P7/P8: E19's cycle records, read against the tree, and
                                                          five 400-pass windows of UNDO made with `lab cycle`

The coupling measures (fixed before looking at outcomes). For player p at a profile sigma,
c_I is the vector of counterfactual action values at infoset I (chance and opponent reach
included, so the values `lab`'s regrets are made of), centred on its mean over I's actions
(the part regret matching responds to; the centring also takes I's own strategy out).

- opponent coupling O_I: the RMS over K = 4 random perturbations of how far c_I moves when
  the opponent's behaviour strategy is mixed with a random one (sigma_o <- (1 - eps) sigma_o +
  eps u, u uniform on each simplex, eps = 0.01), over eps;
- self coupling S_I: the same for p's own behaviour strategy at every infoset (only those
  below I change c_I);
- both over the infoset's counterfactual reach w_I (chance and opponent) and the payoff
  range, so in payoff units; the game-level numbers are means weighted by the infoset's
  reach rho_I = pi_p(I) w_I (all of chance and both players), over the infosets with
  rho_I > 1e-9;
- rotation share at I over a window of consecutive iterates sigma^t -> sigma^{t+1}: with
  D_opp = c_I(sigma_p^t, sigma_o^{t+1}) - c_I(sigma^t) and D_self = c_I(sigma_p^{t+1},
  sigma_o^t) - c_I(sigma^t), sum |D_opp|^2 / sum (|D_opp|^2 + |D_self|^2); the game-level
  share weights each infoset's sums by pi_p(I)^2 (the change in the regrets' contribution
  to the expected value).

Profiles: plain CFR's average after 100 iterations (alternating, uniform weights, as t01's
cfr100), the LP equilibrium sigma* where the game is one of the 136 LP games, and, for the
rotation share, the iterates of regret matching+ (`plus`, alternating) from 51 to 100.

The records (P5, P7): for a recorded pass t, player 2's regrets come from the recorded
profile at t and player 1's from its own strategy recorded at t - 1 against player 2's at t
(checked to 1e-11 on r9m-1000). The regret change dr(t) is split exactly into the part from
the player's own (downstream) change and, per opponent infoset J, the part from changing J
alone; R^2(J) = 1 - sum |dr - delta_J|^2 / sum |dr|^2 picks the best single partner.

Writes results/t07-*.csv; P8's 400-pass windows go to F:/claude-hdd-scratch/rust_mc_cfr-lab/t07/.
"""

import ctypes
import importlib.util
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import e10  # noqa: E402  (E9's half split)

# topic 03's driver (analysis/ holds a module of the same name, so load it by path)
_spec = importlib.util.spec_from_file_location("t03_driver", ROOT / "experiments" / "t03_neartie.py")
t03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t03)

LAB = str(ROOT / "target-alt2" / "release" / "lab")
t03.LAB = LAB
t03.equilibria.LAB = LAB
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t07")
BELOW_NORMAL = 0x00004000
EPS = 0.01
K = 4
REACHED = 1e-9
RUN_RULES = ["plus", "plus/predict", "pcfr+", "dcfr+", "pdcfr+"]


def lower_priority():
    """Below-normal priority for this process (the handle needs its pointer type; see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def mixed_games():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").degenerate.first()
    return sorted(d[~d.astype(bool)].index)


def lp_games():
    return set(pd.read_csv(RESULTS / "sharpness.csv").game)


def lab(*args):
    subprocess.run([LAB, "run", *map(str, args)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                   creationflags=BELOW_NORMAL)


# ---------------------------------------------------------------- the tree


class Game7:
    """A game in t03's internal numbering, with per player the matrix B_p (infosets x the
    opponent's sequences) of chance weights, so that w = B_p y is each infoset's
    counterfactual reach, and each internal infoset's lab id"""

    def __init__(self, name, raw=None):
        raw = raw if raw is not None else t03.export(name)
        self.name = name
        self.game = t03.build(name, raw)
        self.eng = t03.Engine(self.game)
        self.px = self.eng.px
        sf = self.game.sf
        self.lab_id = [np.array([self.game.tp[p].ids[i] for i in self.px[p].order]) for p in (0, 1)]
        # (lab infoset, action) -> internal sequence, per player
        self.seq_of = []
        for p in (0, 1):
            inv = self.px[p].inv
            self.seq_of.append({key: int(inv[s]) for key, s in sf.seqs[p].items() if key is not None})
        self.inf_of = [{int(l): k for k, l in enumerate(self.lab_id[p])} for p in (0, 1)]
        nodes, children, chance, player = raw
        rows = [[], []]
        cols = [[], []]
        vals = [[], []]
        stack = [(0, 1.0, 0, 0)]  # node, chance reach, last internal sequence of P1, of P2
        while stack:
            i, c, s0, s1 = stack.pop()
            kind, first, edges, inf, value = nodes[i]
            if kind == 0:
                continue
            if kind == 1:
                for e in range(first, first + edges):
                    if chance[e] > 0:
                        stack.append((children[e], c * chance[e], s0, s1))
                continue
            p = kind - 2
            rows[p].append(self.inf_of[p][inf])
            cols[p].append(s1 if p == 0 else s0)
            vals[p].append(c)
            for a, e in enumerate(range(first, first + edges)):
                s = self.seq_of[p][(inf, a)]
                stack.append((children[e], c, s, s1) if p == 0 else (children[e], c, s0, s))
        self.B = [csr_matrix((vals[p], (rows[p], cols[p])), shape=(len(self.px[p].lens), self.px[1 - p].n)) for p in (0, 1)]
        self.range = self.game.range

    def sigma_of_plan(self, p, x):
        """Behaviour strategy (per internal sequence) from a realisation plan: uniform where
        the parent sequence is never played"""
        px = self.px[p]
        par = x[px.seq_parent]
        out = np.where(par > 1e-300, x / np.where(par > 1e-300, par, 1.0), px.inv_len)
        out[0] = 1.0
        # renormalise (rounding)
        tot = np.add.reduceat(out[1:], px.red)
        out[1:] /= tot[px.seq_inf[1:]]
        return out

    def centred(self, p, u):
        """u at each infoset's sequences minus its mean over them (internal, from index 1)"""
        px = self.px[p]
        mean = np.add.reduceat(u[1:], px.red) / px.lens
        return u[1:] - mean[px.seq_inf[1:]]

    def c(self, p, sigma_p, y):
        """centred counterfactual action values of player p, sigma_p below, opponent plan y"""
        u, _ = self.px[p].values(sigma_p, self.eng.gradient(p, y))
        return self.centred(p, u)

    def per_infoset(self, p, v):
        """sum over each infoset's sequences of v (a vector over sequences 1..)"""
        return np.add.reduceat(v, self.px[p].red)


def mix_random(px, sigma, eps, rng):
    """(1 - eps) sigma + eps u, u uniform on each infoset's simplex"""
    e = rng.exponential(size=px.n)
    e[0] = 1.0
    tot = np.add.reduceat(e[1:], px.red)
    u = e.copy()
    u[1:] = e[1:] / tot[px.seq_inf[1:]]
    out = (1 - eps) * sigma + eps * u
    out[0] = 1.0
    return out


def coupling(g, sigma, eps=EPS, k=K, seed=0):
    """Per player, per internal infoset: O_I, S_I (payoff units), w_I, pi_I"""
    rng = np.random.default_rng(seed)
    plans = [g.px[p].plan(sigma[p]) for p in (0, 1)]
    out = []
    for p in (0, 1):
        o = 1 - p
        base = g.c(p, sigma[p], plans[o])
        opp = np.zeros(len(g.px[p].lens))
        own = np.zeros(len(g.px[p].lens))
        for _ in range(k):
            y = g.px[o].plan(mix_random(g.px[o], sigma[o], eps, rng))
            opp += g.per_infoset(p, (g.c(p, sigma[p], y) - base) ** 2)
            s = mix_random(g.px[p], sigma[p], eps, rng)
            own += g.per_infoset(p, (g.c(p, s, plans[o]) - base) ** 2)
        w = g.B[p] @ plans[o]
        pi = plans[p][g.px[p].parent]
        scale = np.where(w > 0, w, np.inf) * eps * g.range
        out.append({"O": np.sqrt(opp / k) / scale, "S": np.sqrt(own / k) / scale, "w": w, "pi": pi})
    return out


def rotation(g, iterates):
    """Per player, per internal infoset: sum over consecutive pairs of |D_opp|^2 and
    |D_self|^2 (counterfactual units), and the own reach at the last iterate"""
    out = []
    for p in (0, 1):
        o = 1 - p
        so = np.zeros(len(g.px[p].lens))
        ss = np.zeros(len(g.px[p].lens))
        for a, b in zip(iterates[:-1], iterates[1:]):
            ya, yb = g.px[o].plan(a[o]), g.px[o].plan(b[o])
            base = g.c(p, a[p], ya)
            so += g.per_infoset(p, (g.c(p, a[p], yb) - base) ** 2)
            ss += g.per_infoset(p, (g.c(p, b[p], ya) - base) ** 2)
        pi = g.px[p].plan(iterates[-1][p])[g.px[p].parent]
        out.append({"opp2": so, "self2": ss, "pi": pi})
    return out


# ---------------------------------------------------------------- profiles


def cfr_average(g, iterations=100):
    """plain CFR (alternating, uniform weights): the average's behaviour strategies"""
    eng, px = g.eng, g.px
    R = [np.zeros(x.n) for x in px]
    sig = [x.match(r) for x, r in zip(px, R)]
    plans = [px[p].plan(sig[p]) for p in (0, 1)]
    sums = [np.zeros(x.n) for x in px]
    for _ in range(iterations):
        for p in (0, 1):
            r, _ = px[p].regrets(sig[p], eng.gradient(p, plans[1 - p]))
            sums[p] += plans[p]
            R[p] += r
            sig[p] = px[p].match(R[p])
            plans[p] = px[p].plan(sig[p])
    return [g.sigma_of_plan(p, sums[p] / sums[p][0]) for p in (0, 1)]


def plus_iterates(g, first=51, last=100):
    """regret matching+ (alternating), the iterates after iterations first..last"""
    eng, px = g.eng, g.px
    R = [np.zeros(x.n) for x in px]
    sig = [x.match(r) for x, r in zip(px, R)]
    plans = [px[p].plan(sig[p]) for p in (0, 1)]
    out = []
    for t in range(1, last + 1):
        for p in (0, 1):
            r, _ = px[p].regrets(sig[p], eng.gradient(p, plans[1 - p]))
            R[p] = np.maximum(R[p] + r, 0.0)
            sig[p] = px[p].match(R[p])
            plans[p] = px[p].plan(sig[p])
        if t >= first:
            out.append([s.copy() for s in sig])
    return out


def lp_sigma(g):
    sf = g.game.sf
    out = []
    for p in (0, 1):
        _, x = sf.solve(p)
        out.append(g.sigma_of_plan(p, g.eng.to_internal(p, np.asarray(x))))
    return out


# ---------------------------------------------------------------- game-level summaries


def summarise(g, cp, prefix):
    """game-level reach-weighted means of O, S, their ratio and the share of infosets
    where O > S"""
    O, S, R, n, oshare = [], [], [], 0, []
    for p in (0, 1):
        rho = cp[p]["pi"] * cp[p]["w"]
        m = rho > REACHED
        O.append((rho[m], cp[p]["O"][m]))
        S.append((rho[m], cp[p]["S"][m]))
        n += int(m.sum())
    rho = np.concatenate([r for r, _ in O])
    o = np.concatenate([v for _, v in O])
    s = np.concatenate([v for _, v in S])
    W = rho.sum()
    row = {f"{prefix}_O": float((rho * o).sum() / W), f"{prefix}_S": float((rho * s).sum() / W), f"{prefix}_n": n}
    row[f"{prefix}_ratio"] = row[f"{prefix}_O"] / max(row[f"{prefix}_O"] + row[f"{prefix}_S"], 1e-300)
    row[f"{prefix}_share"] = float((rho * (o > s)).sum() / W)
    # per-infoset opponent share O/(O+S), reach-weighted
    tot = o + s
    row[f"{prefix}_oshare"] = float((rho * np.where(tot > 0, o / np.where(tot > 0, tot, 1), 0.5)).sum() / W)
    return row


def summarise_rotation(g, rt, prefix="rot"):
    num = den = 0.0
    shares, ws = [], []
    for p in (0, 1):
        w2 = rt[p]["pi"] ** 2
        num += float((w2 * rt[p]["opp2"]).sum())
        den += float((w2 * (rt[p]["opp2"] + rt[p]["self2"])).sum())
        tot = rt[p]["opp2"] + rt[p]["self2"]
        m = (tot > 0) & (rt[p]["pi"] > REACHED)
        shares.append(rt[p]["opp2"][m] / tot[m])
        ws.append(rt[p]["pi"][m])
    sh, w = np.concatenate(shares), np.concatenate(ws)
    return {f"{prefix}_share": num / den if den > 0 else np.nan,
            f"{prefix}_mean": float((w * sh).sum() / w.sum()) if w.sum() > 0 else np.nan}


def couple_one(name):
    lower_priority()
    t0 = time.time()
    try:
        g = Game7(name)
        row = {"game": name, "infosets": int(sum(len(x.lens) for x in g.px)), "sequences": int(sum(x.n for x in g.px))}
        sig = cfr_average(g, 100)
        row.update(summarise(g, coupling(g, sig), "cfr100"))
        row.update(summarise_rotation(g, rotation(g, plus_iterates(g))))
        if name in lp_games():
            row.update(summarise(g, coupling(g, lp_sigma(g)), "star"))
        row["seconds"] = time.time() - t0
        return row
    except Exception as exc:  # noqa: BLE001
        return {"game": name, "error": repr(exc)}


def couple(jobs):
    games = mixed_games()
    rows = []
    print(f"couple: {len(games)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(couple_one, games), 1):
            rows.append(row)
            print(f"  {k}/{len(games)} {row['game']} {row.get('seconds', row.get('error'))}", flush=True)
    pd.DataFrame(rows).sort_values("game").to_csv(RESULTS / "t07-coupling.csv", index=False)


def runs(jobs):
    games = mixed_games()
    out = RESULTS / "t07-runs.csv"
    for start in range(0, len(games), 24):
        lab("--games", ",".join(games[start:start + 24]), "--algos", ",".join(RUN_RULES), "--est", "full",
            "--steps", 1000, "--points", 4, "--jobs", jobs, "--out", out)
        print(f"  {min(start + 24, len(games))} of {len(games)}", flush=True)


def leduc():
    rows = []
    for n in (3, 4, 5, 6):
        name = f"leduc:ranks={n}"
        g = Game7(name)
        row = {"game": name}
        row.update(summarise(g, coupling(g, cfr_average(g, 100)), "cfr100"))
        row.update(summarise_rotation(g, rotation(g, plus_iterates(g))))
        row.update(summarise(g, coupling(g, lp_sigma(g)), "star"))
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "t07-leduc.csv", index=False)
    out = RESULTS / "t07-leduc-runs.csv"
    if not out.exists():
        lab("--games", ",".join(f"leduc:ranks={n}" for n in (3, 4, 5, 6)), "--algos", "plus,pcfr+,dcfr,pdcfr+", "--est", "full",
            "--steps", 5000, "--points", 4, "--jobs", 4, "--out", out)


# ---------------------------------------------------------------- P3: gainp with a coupling cap


class GainRun:
    """`lab run`'s pdcfr+/gainp:M:C (no restarts) step by step, as src/lab/solver.rs does it:
    regrets discounted at the start of each iteration (before the guess is added), alternating
    passes that each recompute both players' strategies, each infoset's guess scale min(1,
    max(0, C/g - 1/2)) from g = k / (sum of its positive regrets), k the running mean (over
    about M passes) of the projected fit -(dx . (dr - m 1.dr)) / |dx|^2 clipped at 0. With
    `cap` (per player, per internal infoset) the scale is also held to at most cap."""

    def __init__(self, g, memory=10, c=0.6, cap=None, alpha=2.3, gamma=5.0, seed=None):
        self.g, self.px = g, g.px
        # with a seed, the first pass's regrets are multiplied by 1 + 1e-10 N(0, 1): a
        # rounding-sized nudge, to sample how far the run's chaotic dynamics carry it
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.memory, self.c, self.cap, self.alpha, self.gamma = memory, c, cap, alpha, gamma
        n = [x.n for x in self.px]
        m = [len(x.lens) for x in self.px]
        self.R = [np.zeros(k) for k in n]
        self.inst = [np.zeros(k) for k in n]
        self.before = [np.zeros(k) for k in n]
        self.gsig = [np.zeros(k) for k in n]
        self.k = [np.zeros(j) for j in m]
        self.count = [np.zeros(j, dtype=np.int64) for j in m]
        self.sums = [np.zeros(k) for k in n]
        self.wsum = 0.0
        self.t = 0

    def d(self, t):
        return t ** self.alpha / (t ** self.alpha + 1.0)

    def scale(self, p):
        px = self.px[p]
        tot = px.positive_sum(self.R[p])
        gain = np.where(tot > 0, self.k[p] / np.where(tot > 0, tot, 1.0), 0.0)
        s = np.where(gain > 0, np.minimum(1.0, np.maximum(0.0, self.c / np.where(gain > 0, gain, 1.0) - 0.5)), 1.0)
        if self.cap is not None:
            s = np.minimum(s, self.cap[p])
        return s

    def strategy(self, p, discount=1.0):
        px = self.px[p]
        sc = self.scale(p)
        v = self.R[p] * discount
        v[1:] += sc[px.seq_inf[1:]] * self.inst[p][1:]
        return px.match(v)

    def step(self):
        px, eng = self.px, self.g.eng
        self.t += 1
        t = self.t
        if t > 1:
            f = self.d(t - 1)
            self.R = [r * f for r in self.R]
        w = float(t) ** self.gamma
        for p in (0, 1):
            sig = [self.strategy(0), self.strategy(1)]
            y = px[1 - p].plan(sig[1 - p])
            self.before[p] = self.inst[p]
            r, _ = px[p].regrets(sig[p], eng.gradient(p, y))
            self.inst[p] = r
            self.R[p] = np.maximum(self.R[p] + r, 0.0)
            if t == 1 and self.rng is not None:
                self.R[p] *= 1.0 + 1e-10 * self.rng.standard_normal(len(self.R[p]))
            self.sums[p] += w * px[p].plan(sig[p])
            # the gain's fit
            s, prev = sig[p], self.gsig[p]
            dr, dx = r - self.before[p], s - prev
            red = lambda v: np.add.reduceat(v[1:], px[p].red)  # noqa: E731
            cross = red(dr * dx) - red(0.5 * (s + prev) * dx) * red(dr)
            square = red(dx * dx)
            self.gsig[p] = s.copy()
            first = self.count[p] == 0
            fit = ~first & (square > 1e-18)
            n = np.minimum(self.count[p], self.memory).astype(float)
            kobs = np.maximum(-cross / np.where(square > 0, square, 1.0), 0.0)
            self.k[p] = np.where(fit, self.k[p] + (kobs - self.k[p]) / np.where(n > 0, n, 1.0), self.k[p])
            self.count[p] = np.where(first, 1, np.where(fit, np.minimum(self.count[p] + 1, self.memory + 1), self.count[p]))
        self.wsum += w

    def last_plans(self):
        f = self.d(self.t)
        return [self.px[p].plan(self.strategy(p, f)) for p in (0, 1)]

    def average_plans(self):
        return [s / self.wsum for s in self.sums]


def gain_check(name, steps=1000):
    """the Python gainp against `lab run`"""
    import tempfile
    g = Game7(name)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.csv"
        subprocess.run([LAB, "run", "--games", name, "--algos", "pdcfr+/gainp:10:0.6", "--est", "full", "--steps", str(steps),
                        "--points", "4", "--out", str(out)], check=True, stdout=subprocess.DEVNULL, creationflags=BELOW_NORMAL)
        ref = pd.read_csv(out).set_index("steps")
    run = GainRun(g)
    for t in range(1, steps + 1):
        run.step()
        if t in ref.index:
            last = g.eng.nash_conv(run.last_plans())
            avg = g.eng.nash_conv(run.average_plans())
            print(f"{t}: last {last:.6e} (lab {ref.at[t, 'nash_conv_last']:.6e}), average {avg:.6e} (lab {ref.at[t, 'nash_conv']:.6e})")


def infoset_share(g, sigma):
    """per player, per internal infoset, O / (O + S) at the profile (1 where both are 0)"""
    cp = coupling(g, sigma)
    out = []
    for p in (0, 1):
        tot = cp[p]["O"] + cp[p]["S"]
        out.append(np.where(tot > 0, cp[p]["O"] / np.where(tot > 0, tot, 1.0), 1.0))
    return out


CAPS = {"gainp": None, "share>0": 0.0, "share>0.5": 0.5, "share>0.7": 0.7, "share>0.9": 0.9}


def scale_one(name, steps=5000):
    lower_priority()
    t0 = time.time()
    g = Game7(name)
    share = infoset_share(g, cfr_average(g, 100))
    rows = []
    for label, a in CAPS.items():
        cap = None if a is None else [np.clip((sh - a) / (1 - a), 0.0, 1.0) for sh in share]
        run = GainRun(g, cap=cap)
        for _ in range(steps):
            run.step()
        last = g.eng.nash_conv(run.last_plans()) / g.range
        avg = g.eng.nash_conv(run.average_plans()) / g.range
        capped = np.nan if cap is None else float(np.mean(np.concatenate(cap) < 1))
        rows.append({"game": name, "rule": label, "steps": steps, "last": last, "average": avg,
                     "score": float(np.log10(max(min(last, avg), 1e-15))), "capped_share": capped})
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows


def scale_seeds_one(name, steps=5000, seeds=(1, 2, 3, 4), labels=("gainp", "share>0.5")):
    lower_priority()
    g = Game7(name)
    share = infoset_share(g, cfr_average(g, 100))
    rows = []
    for label in labels:
        a = CAPS[label]
        cap = None if a is None else [np.clip((sh - a) / (1 - a), 0.0, 1.0) for sh in share]
        for seed in seeds:
            run = GainRun(g, cap=cap, seed=seed)
            for _ in range(steps):
                run.step()
            last = g.eng.nash_conv(run.last_plans()) / g.range
            avg = g.eng.nash_conv(run.average_plans()) / g.range
            rows.append({"game": name, "rule": label, "seed": seed, "last": last, "average": avg,
                         "score": float(np.log10(max(min(last, avg), 1e-15)))})
    return rows


def scale_seeds(jobs):
    """the rule chosen on half A and gainp, each with four nudged starts"""
    games = [x for x in mixed_games() if x in lp_games()]
    rows = []
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, rs in enumerate(pool.imap_unordered(scale_seeds_one, games), 1):
            rows.extend(rs)
            print(f"  {k}/{len(games)} {rs[0]['game']}", flush=True)
    pd.DataFrame(rows).sort_values(["game", "rule", "seed"]).to_csv(RESULTS / "t07-scale-seeds.csv", index=False)


def scale_lab(jobs):
    """`lab run`'s own gainp on the same games, for the noise between two runs of one rule"""
    games = [x for x in mixed_games() if x in lp_games()]
    for start in range(0, len(games), 34):
        lab("--games", ",".join(games[start:start + 34]), "--algos", "pdcfr+/gainp:10:0.6", "--est", "full", "--steps", 5000,
            "--points", 4, "--jobs", jobs, "--out", RESULTS / "t07-scale-lab.csv")


def scale(jobs):
    games = [x for x in mixed_games() if x in lp_games()]
    rows = []
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, rs in enumerate(pool.imap_unordered(scale_one, games), 1):
            rows.extend(rs)
            print(f"  {k}/{len(games)} {rs[0]['game']} {rs[0]['seconds']:.0f} s", flush=True)
    pd.DataFrame(rows).sort_values(["game", "rule"]).to_csv(RESULTS / "t07-scale.csv", index=False)


# ---------------------------------------------------------------- P2 and P6: the pair model


def pair_map(g, h, theta, alternating=True):
    """E12's one-infoset model for two infosets, one per player, each with a rare action
    whose regret sum x_i (over the main action's sum S, fixed) and last regret m_i set its
    share's deviation e_i = x_i + theta m_i. A pass adds r_1 = -g e_1 + h e_2 at P1 and
    r_2 = -g e_2 - h e_1 at P2 (g = k/S the self term, as in E12; h the cross term, of
    opposite sign for the two players as in a zero-sum game). Alternating: P2's pass sees
    P1's new share. Returns the 4x4 linear map on (x1, m1, x2, m2)."""
    M = np.zeros((4, 4))
    for j in range(4):
        x1, m1, x2, m2 = np.eye(4)[j]
        e1, e2 = x1 + theta * m1, x2 + theta * m2
        r1 = -g * e1 + h * e2
        x1, m1 = x1 + r1, r1
        if alternating:
            e1 = x1 + theta * m1
        r2 = -g * e2 - h * e1
        x2, m2 = x2 + r2, r2
        M[:, j] = (x1, m1, x2, m2)
    return M


def pair_linear():
    thetas = np.round(np.linspace(0, 4, 801), 4)
    rows = []
    for alternating in (True, False):
        for g in (0.0, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0):
            for h in (0.0, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5):
                if g == 0 and h == 0:
                    continue
                rad = np.array([np.abs(np.linalg.eigvals(pair_map(g, h, th, alternating))).max() for th in thetas])
                best = int(np.argmin(rad))
                rows.append({"alternating": alternating, "g": g, "h": h, "best_theta": thetas[best], "radius_best": rad[best],
                             "radius_0": rad[0], "radius_1": rad[200], "radius_0.5": rad[100],
                             "theta_at_edge": bool(best == len(thetas) - 1)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t07-pair-linear.csv", index=False)
    print(d.to_string())


class Pair:
    """A 2x2 zero-sum game played by two infosets under the lab's full-pass PDCFR+
    machinery without discounting (late in a run the discount is next to 1): regret sums
    floored at 0, the guess (last pass's regrets) times a scale, alternating passes, and
    optionally gainp's scale and the pace (UNDO without restarts, so nothing is ever undone),
    with the cap and FREE. P1's payoff is kappa * M."""

    def __init__(self, M, kappa=1.0, theta=1.0, gainp=True, pace=False, cap=None, free=None, low=0.1, rate=0.5, memory=10, c=0.6):
        self.M = kappa * np.asarray(M, float)
        self.theta, self.gainp, self.pace, self.cap, self.free = theta, gainp, pace, cap, free
        self.low, self.rate, self.memory, self.c = low, rate, memory, c
        self.R = [np.zeros(2), np.zeros(2)]
        self.inst = [np.zeros(2), np.zeros(2)]
        self.before = [np.zeros(2), np.zeros(2)]
        self.sig_prev = [None, None]
        self.k = [0.0, 0.0]
        self.count = [0, 0]
        self.product = [1.0, 1.0]
        self.sigma = [np.full(2, 0.5), np.full(2, 0.5)]

    def gain(self, p):
        tot = self.R[p].clip(min=0).sum()
        return self.k[p] / tot if tot > 0 else 0.0

    def scale(self, p):
        s = self.theta
        if self.gainp:
            g = self.gain(p)
            if g > 0:
                s = min(s, max(0.0, self.c / g - 0.5))
        return s

    def strategy(self, p):
        v = np.maximum(self.R[p] + self.scale(p) * self.inst[p], 0.0)
        t = v.sum()
        return v / t if t > 0 else np.full(2, 0.5)

    def regrets(self, p):
        if p == 0:
            u = self.M @ self.sigma[1]
        else:
            u = -(self.sigma[0] @ self.M)
        return u - self.sigma[p] @ u

    def pass_(self, p):
        self.sigma = [self.strategy(0), self.strategy(1)]
        self.before[p] = self.inst[p].copy()
        r = self.regrets(p)
        self.inst[p] = r
        self.R[p] = np.maximum(self.R[p] + r, 0.0)
        # gainp's fit of k (projected), as src/lab/solver.rs gain_update
        sig, prev = self.sigma[p], self.sig_prev[p]
        self.sig_prev[p] = sig.copy()
        if prev is None:
            self.count[p] = 1
        else:
            dr, dx = r - self.before[p], sig - prev
            cross = dr @ dx - (0.5 * (sig + prev) @ dx) * dr.sum()
            square = dx @ dx
            if square > 1e-18:
                n = min(self.count[p], self.memory)
                self.count[p] = min(self.count[p] + 1, self.memory + 1)
                self.k[p] += (max(-cross / square, 0.0) - self.k[p]) / n
        if self.pace and self.count[p] >= 2:
            tot = self.R[p].clip(min=0).sum()
            if tot > 0:
                g = self.k[p] / tot
                if 0 < g < self.low:
                    f = max(g / self.low, self.rate, np.abs(r).sum() / tot)
                    if self.cap is not None and (self.free is None or g >= self.free):
                        f = max(f, 1.0 / (self.cap * self.product[p]))
                    if f < 1.0:
                        self.product[p] *= f
                        self.R[p] = self.R[p] * f

    def step(self):
        self.pass_(0)
        self.pass_(1)

    def nash_conv(self, M):
        s = [self.strategy(0), self.strategy(1)]
        return (M @ s[1]).max() - (s[0] @ M).min()


PAIR_GAMES = {"rare": [[1.0, 0.0], [0.0, 0.25]],       # equilibrium shares 0.2 and 0.2
              "skew": [[2.0, -1.0], [-0.5, 0.5]],      # 0.25 and 0.375
              "rare2": [[1.0, 0.0], [-24.0, 25.0]]}    # P1's second action 0.02, P2 0.5
PAIR_RULES = {"gainp": dict(), "UNDO": dict(pace=True), "UC": dict(pace=True, cap=100.0),
              "UCF": dict(pace=True, cap=100.0, free=0.001), "theta 1": dict(gainp=False), "theta 0": dict(gainp=False, theta=0.0)}


def pair_run(M, kw, passes=30000, memory=None, shrink=None, floor=1e-12):
    """One pair run: passes to NashConv (over the range) <= floor, the final NashConv, and
    each infoset's gain and guess scale after 300 and at the end. memory: from pass 30 on,
    each infoset's sum held at most `memory` times the pass's regrets (L1); shrink: (pass,
    factor), both sums multiplied once"""
    M = np.asarray(M, float)
    rng_ = M.max() - M.min()
    pr = Pair(M, **kw)
    hit, at300 = None, None
    for t in range(1, passes + 1):
        pr.step()
        if memory is not None and t >= 30:
            for p in (0, 1):
                tot, size = pr.R[p].sum(), np.abs(pr.inst[p]).sum()
                if tot > memory * size > 0:
                    pr.R[p] = pr.R[p] * (memory * size / tot)
        if shrink is not None and t == shrink[0]:
            pr.R = [r * shrink[1] for r in pr.R]
        if t == 300:
            at300 = (pr.gain(0), pr.gain(1), pr.scale(0), pr.scale(1))
        nc = pr.nash_conv(M) / rng_
        if nc <= floor:
            hit = t
            break
    return {"passes": hit, "final_nash_conv": nc, "g0_300": at300[0] if at300 else np.nan, "g1_300": at300[1] if at300 else np.nan,
            "scale0_300": at300[2] if at300 else np.nan, "scale1_300": at300[3] if at300 else np.nan,
            "product0": pr.product[0], "product1": pr.product[1]}


def pair_sim():
    """P6 in the pair: the lab's rules on three 2x2 games from the start; the sums held at a
    few passes' regret (the floor crawl's state); and one shrink of both sums"""
    rows = []
    for gname, M in PAIR_GAMES.items():
        for rname, kw in PAIR_RULES.items():
            rows.append({"experiment": "rules", "game": gname, "rule": rname, "param": np.nan, **pair_run(M, kw)})
        for rname in ("gainp", "theta 1"):
            for mem in (100, 10, 3, 1):
                rows.append({"experiment": "memory", "game": gname, "rule": rname, "param": mem, **pair_run(M, PAIR_RULES[rname], memory=mem)})
            for at in (30, 100):
                for f in (0.1, 0.01, 1e-4):
                    rows.append({"experiment": f"shrink at {at}", "game": gname, "rule": rname, "param": f,
                                 **pair_run(M, PAIR_RULES[rname], shrink=(at, f))})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t07-pair-sim.csv", index=False)
    print(d.to_string())


# ---------------------------------------------------------------- P5, P7, P8: E19's cycle records

E19 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e19")
UNDO_LABEL = "pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
GAINP_LABEL = "pdcfr+/gainp:10:0.6/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RECORD_GAMES = {"r9m": "leduc:ranks=9+mistake:10:0.5", "bets": "leduc:bets=2-2", "d24": "duel:seed=24"}
# the records' shrinks and their g at the shrink (analysis/e19.py's boil) are in results/e19-shrinks.csv
MOVING = 1e-12


def read_record(name, rule=UNDO_LABEL):
    """E19's records, or this topic's longer windows (names ending -w400, from `lab cycle`
    with --window 400, in SCRATCH)"""
    base = SCRATCH if name.endswith("-w400") else E19
    a = pd.read_csv(base / f"cycle-{name}.csv", usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    i = pd.read_csv(base / f"cycle-{name}.infosets.csv", usecols=["rule", "step", "infoset", "player", "cf_reach", "own_reach", "k", "scale", "pace"])
    return a[a.rule == rule].drop(columns="rule"), i[i.rule == rule].drop(columns="rule")


def record_vectors(g, a, col):
    """per step, per player, the column as a vector over internal sequences"""
    out = {}
    lookup = {}
    for p in (0, 1):
        for (inf, act), s in g.seq_of[p].items():
            lookup[(inf, act)] = (p, s)
    for st, grp in a.groupby("step"):
        v = [np.zeros(x.n) for x in g.px]
        if col == "sigma":
            v[0][0] = v[1][0] = 1.0
        for inf, act, val in zip(grp.infoset.values, grp.action.values, grp[col].values):
            p, s = lookup[(int(inf), int(act))]
            v[p][s] = val
        out[int(st)] = v
    return out


def profiles_for(p, sig, t):
    """(own strategy, opponent strategy) that produced player p's regrets recorded at step t:
    P2's pass at t plays the recorded profile; P1's pass at t played P1's strategy recorded
    at t - 1 against P2's recorded at t (checked to 1e-11 on r9m-1000)"""
    if p == 1:
        return sig[t][1], sig[t][0]
    return sig[t - 1][0], sig[t][1]


def attribution(g, sig, steps, p):
    """For player p's infosets over the passes t in steps (each needing its predecessors):
    the recorded regret change dr(t) split into own (downstream) and per-opponent-infoset
    parts. Returns per (I, J) sums over t of <delta_J, dr> and |delta_J|^2, per I sums of
    |dr|^2, <delta_own, dr>, |delta_own|^2, and the per-step dr and delta_J for later use."""
    px, po = g.px[p], g.px[1 - p]
    nI, nJ = len(px.lens), len(po.lens)
    cross = np.zeros((nI, nJ))
    sq = np.zeros((nI, nJ))
    out = {"dr2": np.zeros(nI), "own_dot": np.zeros(nI), "own2": np.zeros(nI), "opp_dot": np.zeros(nI), "opp2": np.zeros(nI),
           "series": {}}
    for t in steps:
        s_now, o_now = profiles_for(p, sig, t)
        s_old, o_old = profiles_for(p, sig, t - 1)
        y_old = po.plan(o_old)
        base, _ = px.regrets(s_old, g.eng.gradient(p, y_old))
        now, _ = px.regrets(s_now, g.eng.gradient(p, po.plan(o_now)))
        dr = now - base
        own, _ = px.regrets(s_now, g.eng.gradient(p, y_old))
        own -= base
        opp, _ = px.regrets(s_old, g.eng.gradient(p, po.plan(o_now)))
        opp -= base
        red = lambda v: np.add.reduceat(v[1:], px.red)  # noqa: E731
        out["dr2"] += red(dr * dr)
        out["own_dot"] += red(own * dr)
        out["own2"] += red(own * own)
        out["opp_dot"] += red(opp * dr)
        out["opp2"] += red(opp * opp)
        dsig = np.abs(o_now - o_old)
        moving = np.flatnonzero(np.add.reduceat(dsig[1:], po.red) > MOVING)
        deltas = {}
        for J in moving:
            sl = slice(po.starts[J], po.starts[J] + po.lens[J])
            o = o_old.copy()
            o[sl] = o_now[sl]
            d, _ = px.regrets(s_old, g.eng.gradient(p, po.plan(o)))
            d -= base
            cross[:, J] += red(d * dr)
            sq[:, J] += red(d * d)
            deltas[int(J)] = d
        out["series"][t] = {"dr": dr, "own": own, "opp": opp, "deltas": deltas,
                            "dsig_opp": o_now - o_old, "dsig_own": s_now - s_old}
    out["cross"], out["sq"] = cross, sq
    return out


def record_analysis(name, crawl_g=1e-3, crawl_move=0.01):
    """P5 and P7 on one record (UNDO): per moving infoset of either player, its g over the
    window, its best single partner by the attribution and by the literal lag correlation,
    and the cross gain"""
    game = RECORD_GAMES[name.split("-")[0]]
    g = Game7(game)
    a, inf = read_record(name)
    sig = record_vectors(g, a, "sigma")
    reg = record_vectors(g, a, "regret")
    steps = sorted(sig)
    use = steps[2:]  # each pass needs the two before it (P1's profile lags one step)
    rows = []
    for p in (0, 1):
        px, po = g.px[p], g.px[1 - p]
        at = attribution(g, sig, use, p)
        lab_I = g.lab_id[p]
        lab_J = g.lab_id[1 - p]
        ii = inf[inf.player == p].copy()
        # g per pass: k (running mean, after the pass) over the positive regret sum
        pos = {t: np.add.reduceat(np.maximum(reg[t][p][1:], 0.0), px.red) for t in steps}
        kk = ii.pivot_table(index="step", columns="infoset", values="k")
        pace = ii.pivot_table(index="step", columns="infoset", values="pace")
        for I in range(len(px.lens)):
            lid = int(lab_I[I])
            sl = slice(px.starts[I], px.starts[I] + px.lens[I])
            move = np.mean([np.abs(sig[t][p][sl] - sig[t - 1][p][sl]).sum() for t in use])
            if at["dr2"][I] <= 0 or move < 1e-9:
                continue
            gs = np.array([kk.at[t, lid] / pos[t][I] if pos[t][I] > 0 else np.nan for t in use])
            # attribution: R^2 of dr on each single J's part
            r2 = 1 - (at["dr2"][I] - 2 * at["cross"][I] + at["sq"][I]) / at["dr2"][I]
            J = int(np.argmax(r2))
            # literal P5: I's regret change on its most variable action against J's strategy change on its
            # most variable action, lags 0 and 1 (J's change one step earlier), over all moving J
            ser = at["series"]
            drI = np.array([ser[t]["dr"][sl] for t in use])
            aI = int(np.argmax(drI.var(axis=0)))
            xI = drI[:, aI]
            best_lit, n_lit, best_lit_J = 0.0, 0, -1
            dsJ_all = np.array([ser[t]["dsig_opp"] for t in use])  # passes x opponent sequences
            for Jc in range(len(po.lens)):
                slJ = slice(po.starts[Jc], po.starts[Jc] + po.lens[Jc])
                block = dsJ_all[:, slJ]
                if np.abs(block).sum() <= MOVING * len(use):
                    continue
                yJ = block[:, int(np.argmax(block.var(axis=0)))]
                best_here = 0.0
                for lag in (0, 1):
                    xa, ya = (xI, yJ) if lag == 0 else (xI[1:], yJ[:-1])
                    if xa.std() > 0 and ya.std() > 0:
                        best_here = max(best_here, abs(np.corrcoef(xa, ya)[0, 1]))
                n_lit += best_here >= 0.9
                if best_here > best_lit:
                    best_lit, best_lit_J = best_here, Jc
            # cross gain: I's regret response per unit of J's move (both pooled over the window)
            dsJ = np.array([ser[t]["dsig_opp"][po.starts[J]:po.starts[J] + po.lens[J]] for t in use])
            cross_k = np.sqrt(at["sq"][I, J] / max((dsJ ** 2).sum(), 1e-300))
            # self k pooled and projected over the window (as gain_update, pooled): the regret
            # change against the change in the strategy the pass played; its positive part is
            # k, its negative part (regrets rising where the share rose: driven) is `anti_k`;
            # and per pass, the share of passes whose slope is driven
            num = den = 0.0
            driven = []
            for t in use:
                drs = ser[t]["dr"][sl]
                x_now, _ = profiles_for(p, sig, t)
                x_old, _ = profiles_for(p, sig, t - 1)
                dx = x_now[sl] - x_old[sl]
                m = 0.5 * (x_now[sl] + x_old[sl])
                c_t = drs @ dx - (m @ dx) * drs.sum()
                num += c_t
                den += dx @ dx
                if dx @ dx > 1e-18:
                    driven.append(c_t > 0)
            self_k = max(-num / den, 0.0) if den > 0 else np.nan
            anti_k = max(num / den, 0.0) if den > 0 else np.nan
            S_mean = float(np.mean([pos[t][I] for t in use]))
            rows.append({"record": name, "player": p, "infoset": lid, "actions": int(px.lens[I]), "move": move,
                         "g_median": float(np.nanmedian(gs)), "g_max": float(np.nanmax(gs)), "k_record": float(kk[lid].iloc[-1]),
                         "k_median": float(kk[lid].median()),
                         "product": float(pace[lid].iloc[-1]) if lid in pace else np.nan, "S": S_mean,
                         "own_share": at["own2"][I] / max(at["own2"][I] + at["opp2"][I], 1e-300),
                         "partner": int(lab_J[J]), "partner_r2": float(r2[J]), "partners_r2_over_0.81": int((r2 >= 0.81).sum()),
                         "second_r2": float(np.sort(r2)[-2]) if len(r2) > 1 else np.nan,
                         "literal_best": best_lit, "literal_partner": int(lab_J[best_lit_J]) if best_lit_J >= 0 else -1,
                         "literal_n_over_0.9": int(n_lit), "cross_k": cross_k, "self_k": self_k,
                         "anti_k": anti_k, "driven_share": float(np.mean(driven)) if driven else np.nan,
                         "cross_g": cross_k / S_mean if S_mean > 0 else np.nan, "self_g": self_k / S_mean if S_mean > 0 else np.nan})
    return pd.DataFrame(rows)


def descendants(raw):
    """pairs (I, J), J an infoset of the other player with a history below one of I's"""
    nodes, children, chance, player = raw
    pairs = set()
    stack = [(0, ())]
    while stack:
        i, anc = stack.pop()
        kind, first, edges, inf, value = nodes[i]
        if kind == 0:
            continue
        if kind >= 2:
            p = kind - 2
            for (q, I) in anc:
                if q != p:
                    pairs.add((I, inf))
            anc = anc + ((p, inf),)
        for e in range(first, first + edges):
            stack.append((children[e], anc))
    return pairs


def p8(name, before=20, after=20):
    """P8: per run of shrinks (UNDO) whose infoset has `before` and `after` passes inside the
    window: the sum of |dr|^2 (recorded regrets, pass to pass) over the `after` passes over
    that over the `before` passes, at the shrunk infoset and summed over the other player's
    infosets below it; and the same ratios at every non-shrink step of the same infosets"""
    game = RECORD_GAMES[name.split("-")[0]]
    raw = t03.export(game)
    below = {}
    for I, J in descendants(raw):
        below.setdefault(I, set()).add(J)
    a, inf = read_record(name)
    a = a.sort_values(["infoset", "action", "step"])
    a["dr"] = a.groupby(["infoset", "action"]).instant.diff()
    dr2 = (a.assign(d2=a.dr ** 2).groupby(["infoset", "step"]).d2.sum(min_count=1).unstack("infoset"))
    inf = inf.sort_values(["infoset", "step"])
    inf["factor"] = inf.pace / inf.groupby("infoset").pace.shift()
    inf["shrink"] = inf.factor < 1 - 1e-12
    inf["first"] = inf.shrink & ~inf.groupby("infoset").shrink.shift(fill_value=False)
    steps = sorted(dr2.index)
    lo, hi = steps[0], steps[-1]
    rows = []
    # only infosets that shrink in the window (their other passes are the baseline)
    inf = inf[inf.infoset.isin(set(inf[inf.shrink].infoset))]
    for _, ev in inf.iterrows():
        s, I = int(ev.step), int(ev.infoset)
        if s - before < lo + 1 or s + after > hi:
            continue
        Js = sorted(below.get(I, ()))
        pre = range(s - before, s)
        post = range(s + 1, s + after + 1)
        own_pre, own_post = dr2.loc[pre, I].sum(), dr2.loc[post, I].sum()
        opp_pre = dr2.loc[pre, Js].sum().sum() if Js else np.nan
        opp_post = dr2.loc[post, Js].sum().sum() if Js else np.nan
        rows.append({"record": name, "infoset": I, "step": s, "event": "first shrink" if ev["first"] else ("shrink" if ev.shrink else "none"),
                     "factor": ev.factor, "below": len(Js), "own_rise": own_post / own_pre if own_pre > 0 else np.nan,
                     "opp_rise": opp_post / opp_pre if opp_pre > 0 else np.nan})
    return pd.DataFrame(rows)


WINDOWS = [("bets", "leduc:bets=2-2", 1500), ("bets", "leduc:bets=2-2", 3000), ("bets", "leduc:bets=2-2", 10000),
           ("d24", "duel:seed=24", 3000), ("d24", "duel:seed=24", 12000)]


def windows():
    """P8's longer windows: UNDO's cycle records over 400 passes (E19's were 100)"""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for tag, game, steps in WINDOWS:
        path = SCRATCH / f"cycle-{tag}-{steps}-w400.csv"
        if not path.exists():
            subprocess.run([LAB, "cycle", "--games", game, "--algos", UNDO_LABEL, "--steps", str(steps), "--window", "400",
                            "--jobs", "1", "--out", str(path)], check=True, stdout=subprocess.DEVNULL, creationflags=BELOW_NORMAL)


def records():
    windows()
    out = []
    for name in ("r9m-1000", "r9m-4000", "r9m-7000", "bets-1500", "bets-3000", "bets-10000", "d24-3000", "d24-12000", "d24-20000"):
        t0 = time.time()
        out.append(record_analysis(name))
        print(f"  {name}: {len(out[-1])} moving infosets, {time.time() - t0:.0f} s", flush=True)
    pd.concat(out).to_csv(RESULTS / "t07-partners.csv", index=False)
    ev = []
    for name in ("bets-1500", "bets-3000", "bets-10000", "d24-3000", "d24-12000", "d24-20000", "r9m-7000",
                 "bets-1500-w400", "bets-3000-w400", "bets-10000-w400", "d24-3000-w400", "d24-12000-w400"):
        ev.append(p8(name))
        print(f"  P8 {name}: {len(ev[-1])} steps", flush=True)
    pd.concat(ev).to_csv(RESULTS / "t07-p8.csv", index=False)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "runs":
        lower_priority()
        runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "couple":
        lower_priority()
        couple(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "check":
        gain_check(sys.argv[2])
    elif part == "scale":
        lower_priority()
        scale(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "scale-seeds":
        lower_priority()
        scale_seeds(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "scale-lab":
        scale_lab(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "pair":
        pair_linear()
        pair_sim()
    elif part == "records":
        lower_priority()
        records()
    elif part == "leduc":
        lower_priority()
        leduc()
    else:
        sys.exit(__doc__)
    print("done", flush=True)
