"""Topic 27: sampling noise as a design tool, from the tree alone

    python experiments/t27_noise.py hold [JOBS]    P1: `lab probe`'s runs with the held strategy written out
                                                   (examples/t27_hold.rs), and topic 08's exact values there
                                                   -> results/t27-hold.csv
    python experiments/t27_noise.py long [JOBS]    after P1's verdict: ten times longer windows on two games
                                                   -> results/t27-long.csv
    python experiments/t27_noise.py rates [JOBS]   P2, P2b: the best exploration rates -> results/t27-rates.csv
    python experiments/t27_noise.py shares [JOBS]  P4: where external sampling's variance comes from, and how
                                                   often each chance node is visited -> results/t27-shares.csv
    python experiments/t27_noise.py fixed [JOBS]   T1, T3a: the three kinds of chance draws with uniform play held, half B
                                                   -> results/t27-fixed.csv
    python experiments/t27_noise.py lasting [JOBS] T4: does the error keep falling with more samples, on two duels
                                                   -> results/t27-lasting.csv

Conventions are topic 08's (experiments/t08_noise.py): the variance of one traversal's sampled regrets,
summed over the slots of both players, each per traversal of its own player. Every process runs at idle priority.
"""

import ctypes
import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t27")
HOLD = HOME / "bin" / "t27_hold-f5aafce+t27.exe"
HOLD_EVEN = HOME / "bin" / "t27_hold-f5aafce+each.exe"
IDLE = 0x40


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t08 = module("t08_experiment", "experiments/t08_noise.py")
t08.LAB = str(HOME / "bin" / "lab-f5aafce.exe")


def idle():
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), IDLE)


def tree_of(name):
    with tempfile.TemporaryDirectory() as tmp:
        return t08.Tree(t08.export(name, tmp))


class Side:
    """What player i's traversals need, at a profile: pe (each edge's probability), values, reaches"""

    def __init__(self, tree, sigma, i):
        self.pe = pe = tree.pe(sigma)
        v = tree.up(pe, tree.leaf)
        self.vi = vi = v if i == 0 else -v
        self.mine = mine = tree.eplayer == i
        self.others = tree.down(np.where(mine, 1.0, pe))                   # chance's and the opponent's reach
        self.own = tree.down(np.where(mine, pe, 1.0))                      # the player's own
        self.eh = np.nonzero(mine)[0]
        self.par, self.ch, self.slot = tree.eparent[self.eh], tree.echild[self.eh], tree.slot[self.eh]
        self.gap = vi[self.ch] - vi[self.par]                              # the exact regret at one history
        self.regret = np.bincount(self.slot, self.others[self.par] * self.gap, minlength=tree.NS)
        self.inner = np.nonzero(tree.kind == 2 + i)[0]                     # the player's decision nodes


# ---------------------------------------------------------------- P1

P1_GAMES = ["leduc:ranks=6", "leduc:ranks=8", "liars-dice:sides=4:dice=1-1:wild=1", "liars-dice:sides=5:dice=1-1:wild=1",
            "liars-dice:sides=6:dice=1-1:wild=1", "goofspiel:4:order=random:info=bids:payoff=points"]
WINDOWS = [10_000, 100_000, 1_000_000, 10_000_000]


def held(tree, sigma, eps=0.6):
    """The exact totals at a held strategy, and how the perfect-baseline part is spread over rare histories"""
    out = dict(signal=0.0, exact=0.0, exact_none=0.0)
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    rare = {n: 0.0 for n in (1, 10, 100)}
    second = 0.0
    for i in (0, 1):
        a = Side(tree, sigma, i)
        s = np.where(a.mine, s_slot[np.maximum(tree.slot, 0)], 1.0)
        q = tree.down(np.where(a.mine, s, 1.0))
        part = a.others[a.par] * a.gap ** 2 / q[a.par]
        signal = (a.regret ** 2).sum()
        out["signal"] += signal
        out["exact"] += part.sum() - signal
        second += part.sum()
        expected = WINDOWS[-1] / 2 * a.others[a.par] * q[a.par]            # visits to the history in the longest window
        for n in rare:
            rare[n] += part[expected < n].sum()
    out["exact_none"] = t08.noise(tree, sigma, eps, decompose=False)["var_os"]
    out.update({f"rare_{n}": rare[n] / second for n in rare})
    return out


def hold_run(job):
    name, seed = job
    out = HOME / "hold" / f"{P1_GAMES.index(name)}-{seed}"
    if not out.with_name(out.name + ".csv").exists():
        subprocess.run([str(HOLD), name, "cfr", "os:0.6/predict", str(seed), "10000", ",".join(map(str, WINDOWS)), out.as_posix()],
                       check=True, creationflags=IDLE)
    return job


def hold_exact(name):
    tree = tree_of(name)
    profile = t08.profiles(tree)["cfr100_cur"]
    rows = [dict(game=name, seed=0, **held(tree, profile))]                # seed 0: CFR's current strategy after 100 iterations
    for seed in range(1, 9):
        out = HOME / "hold" / f"{P1_GAMES.index(name)}-{seed}"
        x = np.fromfile(str(out) + ".bin")
        M = tree.NS
        assert len(x) == M * (1 + 2 * len(WINDOWS))
        row = dict(game=name, seed=seed, **held(tree, x[:M]))
        c = x[M:].reshape(len(WINDOWS), 2, M)
        for k, n in enumerate(WINDOWS):
            row[f"probe_{n}"] = np.maximum(c[k, 1] / (n / 2) - (c[k, 0] / (n / 2)) ** 2, 0).sum()
        n = (WINDOWS[-1] - WINDOWS[-2]) / 2                                # without the first 10^6 traversals
        row["probe_late"] = np.maximum((c[-1, 1] - c[-2, 1]) / n - ((c[-1, 0] - c[-2, 0]) / n) ** 2, 0).sum()
        rows.append(row)
    return rows


def main_hold(jobs):
    with Pool(jobs, initializer=idle) as pool:
        for job in pool.imap_unordered(hold_run, [(g, s) for g in reversed(P1_GAMES) for s in range(1, 9)], chunksize=1):
            print("  held", *job, flush=True)
        d = pd.DataFrame([r for rows in pool.imap(hold_exact, P1_GAMES, chunksize=1) for r in rows])
    d.to_csv(RESULTS / "t27-hold.csv", index=False)


LONG = [P1_GAMES[4], P1_GAMES[1]]                                          # six-sided dice, 8-rank Leduc
LONG_WINDOWS = [10_000_000, 30_000_000, 100_000_000]


def long_run(job):
    name, seed = job
    out = HOME / "hold" / f"long-{P1_GAMES.index(name)}-{seed}"
    if not out.with_name(out.name + ".csv").exists():
        subprocess.run([str(HOLD), name, "cfr", "os:0.6/predict", str(seed), "10000", ",".join(map(str, LONG_WINDOWS)), out.as_posix()],
                       check=True, creationflags=IDLE)
    return job


def main_long(jobs):
    with Pool(jobs, initializer=idle) as pool:
        pool.map(long_run, [(g, s) for g in LONG for s in range(1, 9)], chunksize=1)
    exact = pd.read_csv(RESULTS / "t27-hold.csv").set_index(["game", "seed"]).exact
    rows = []
    for name in LONG:
        for seed in range(1, 9):
            x = np.fromfile(str(HOME / "hold" / f"long-{P1_GAMES.index(name)}-{seed}") + ".bin")
            M = len(x) // (1 + 2 * len(LONG_WINDOWS))
            c = x[M:].reshape(len(LONG_WINDOWS), 2, M)
            part = lambda a, b, n: np.maximum((b[1] - a[1]) / (n / 2) - ((b[0] - a[0]) / (n / 2)) ** 2, 0).sum()  # noqa: E731
            zero = np.zeros((2, M))
            row = dict(game=name, seed=seed, exact=exact[name, seed])
            for k, n in enumerate(LONG_WINDOWS):
                row[f"probe_{n}"] = part(zero, c[k], n)
            row["probe_last"] = part(c[1], c[2], LONG_WINDOWS[2] - LONG_WINDOWS[1])
            rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "t27-long.csv", index=False)


# ---------------------------------------------------------------- P2


class Forms:
    """Outcome sampling's variance and work at one profile as sums over the players' own sequences:
    V = sum_q A_q / Q_q - S and N = sum_q n_q Q_q, with Q_q the product of the sampling probabilities along q.
    A sequence is an action slot, or one of the two empty ones (numbers NS and NS + 1)."""

    def __init__(self, tree, sigma, weight):
        """weight[infoset] multiplies the variance of its regrets"""
        self.tree, self.sigma = tree, sigma
        NS = tree.NS
        size = NS + 2
        self.nact = tree.nact[tree.slot_inf]
        node_seq = np.zeros((2, tree.n), dtype=np.int64)                   # each node's last own sequence, per player
        node_seq[0, 0], node_seq[1, 0] = NS, NS + 1
        for lv in tree.levels:
            for i in (0, 1):
                node_seq[i, tree.echild[lv]] = np.where(tree.eplayer[lv] == i, tree.slot[lv], node_seq[i, tree.eparent[lv]])
        self.up_to = np.full(size, -1, dtype=np.int64)                     # a sequence's parent
        dec = np.nonzero(tree.dec)[0]
        for i in (0, 1):
            h = dec[tree.kind[dec] == 2 + i]
            first = np.zeros(tree.NI, dtype=np.int64)
            first[tree.infoset[h]] = node_seq[i, h]
            assert (first[tree.infoset[h]] == node_seq[i, h]).all(), "perfect recall"
            own = np.nonzero(tree.slot_player == i)[0]
            self.up_to[own] = first[tree.slot_inf[own]]
        depth = np.zeros(size, dtype=np.int64)
        todo = np.arange(NS)
        at = self.up_to[todo]
        while len(todo):                                                   # own depth: steps to the empty sequence
            depth[todo] += 1
            on = at < NS
            todo, at = todo[on], self.up_to[at[on]]
        self.order = [np.nonzero(depth == d)[0] for d in range(1, depth.max() + 1)]
        self.A = {b: np.zeros(size) for b in ("perfect", "none")}
        self.n = np.zeros(size)
        self.S = 0.0
        term = np.nonzero(tree.kind == 0)[0]
        for i in (0, 1):
            a = Side(tree, sigma, i)
            w = weight[tree.infoset[a.par]]
            self.A["perfect"] += np.bincount(node_seq[i, a.par], w * a.others[a.par] * a.gap ** 2, minlength=size)
            self.S += (weight[tree.slot_inf] * a.regret ** 2).sum()
            # B at a terminal: each own decision above it, with the later own probabilities squared
            sk = a.pe
            B = np.zeros(tree.n)
            cc = np.where(a.mine, (1 - sk) ** 2 + (tree.nedges[tree.eparent] - 1) * sk ** 2, 0.0)
            here = np.where(a.mine, weight[tree.slot_inf[np.maximum(tree.slot, 0)]] * cc, 0.0)
            for lv in tree.levels:
                B[tree.echild[lv]] = np.where(a.mine[lv], B[tree.eparent[lv]] * sk[lv] ** 2 + here[lv], B[tree.eparent[lv]])
            self.A["none"] += np.bincount(node_seq[i, term], a.others[term] * tree.value[term] ** 2 * B[term], minlength=size)
            self.n += np.bincount(node_seq[i], a.others, minlength=size) / 2
        self.player = np.concatenate([tree.slot_player, [0, 1]])
        self.free = np.nonzero(tree.nact >= 2)[0]

    def probabilities(self, eps):
        """eps per infoset (or one number)"""
        e = np.broadcast_to(eps, self.tree.NI)[self.tree.slot_inf]
        return e / self.nact + (1 - e) * self.sigma

    def value(self, s, baseline, slope=False):
        """log(V N) for sampling probabilities s per slot; with its slope by log s"""
        Q = np.ones(self.tree.NS + 2)
        for lv in self.order:
            Q[lv] = Q[self.up_to[lv]] * s[lv]
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.where(self.A[baseline] > 0, self.A[baseline] / Q, 0.0)
        M = self.n * Q
        V, N = T.sum() - self.S, M.sum()
        if not slope:
            return V, N
        for lv in reversed(self.order):
            np.add.at(T, self.up_to[lv], T[lv])
            np.add.at(M, self.up_to[lv], M[lv])
        return np.log(V) + np.log(N), (-T / V + M / N)[:self.tree.NS]

    def cost(self, eps, baseline):
        V, N = self.value(self.probabilities(eps), baseline)
        return np.log(V) + np.log(N)

    def best_rates(self, baseline, floor=0.01, starts=(0.6, 0.1, 0.95)):
        tree, free = self.tree, self.free
        lean = 1 / self.nact - self.sigma

        def f(x):
            e = np.ones(tree.NI)
            e[free] = x
            s = self.probabilities(e)
            v, g = self.value(s, baseline, slope=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, g * lean / s, 0.0)
            return v, np.bincount(tree.slot_inf, g, minlength=tree.NI)[free]

        runs = []
        for start in starts:
            r = minimize(f, np.full(len(free), max(start, floor)), jac=True, method="L-BFGS-B", bounds=[(floor, 1.0)] * len(free),
                         options=dict(maxiter=3000, maxfun=6000, maxcor=30, ftol=1e-13, gtol=1e-9))
            runs.append((r.fun, r.x))
        runs.sort(key=lambda r: r[0])
        e = np.ones(tree.NI)
        e[free] = runs[0][1]
        return runs[0][0], e, runs[-1][0] - runs[0][0]

    def best_single(self, baseline, floor=0.01):
        grid = np.geomspace(floor, 1.0, 60)
        c = [self.cost(e, baseline) for e in grid]
        k = int(np.argmin(c))
        r = minimize_scalar(lambda e: self.cost(e, baseline), bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 59)]), method="bounded",
                            options=dict(xatol=1e-4))
        return min((r.fun, r.x), (c[k], grid[k]))

    def best_any(self, baseline, start):
        """Any distribution at each infoset, from the rates `start` on"""
        tree = self.tree

        def f(x):
            top = np.full(tree.NI, -np.inf)
            np.maximum.at(top, tree.slot_inf, x)
            z = np.exp(x - top[tree.slot_inf])
            s = z / np.bincount(tree.slot_inf, z, minlength=tree.NI)[tree.slot_inf]
            v, g = self.value(np.maximum(s, 1e-300), baseline, slope=True)
            return v, g - s * np.bincount(tree.slot_inf, g, minlength=tree.NI)[tree.slot_inf]

        r = minimize(f, np.log(self.probabilities(start)), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=3000, maxfun=6000, maxcor=30, ftol=1e-13, gtol=1e-9))
        return r.fun


def reach_weight(tree, sigma):
    """Per infoset: its player's own reach at sigma, squared"""
    w = np.zeros(tree.NI)
    for i in (0, 1):
        a = Side(tree, sigma, i)
        w[tree.infoset[a.inner]] = a.own[a.inner] ** 2
    return w


def rates_one(name):
    t0 = time.time()
    tree = tree_of(name)
    avg, cur = tree.cfr(100)
    w = reach_weight(tree, avg)
    row = dict(game=name, nodes=tree.n, infosets=tree.NI)
    # the closed forms against topic 08's, unweighted, at 0.6
    check = t08.noise(tree, avg, decompose=False)
    plain = Forms(tree, avg, np.ones(tree.NI))
    got = {b: plain.value(plain.probabilities(0.6), b) for b in ("perfect", "none")}
    row["check"] = max(abs(got["perfect"][0] / check["var_oracle"] - 1), abs(got["none"][0] / check["var_os"] - 1),
                       abs(got["none"][1] / check["nodes_os"] - 1))
    kept = {}
    for label, forms in (("reach", Forms(tree, avg, w)), ("plain", plain), ("cur", Forms(tree, cur, w))):
        for b in ("perfect", "none"):
            if label == "cur" and b == "none":
                continue
            base = forms.cost(0.6, b)
            key = f"{label}_{b}"
            best, e, spread = forms.best_rates(b)
            one, rate = forms.best_single(b)
            row.update({f"{key}_gain": np.exp(base - best), f"{key}_spread": spread, f"{key}_single": np.exp(base - one), f"{key}_rate": rate,
                        f"{key}_floor10": np.exp(base - forms.best_rates(b, 0.1)[0]),
                        f"{key}_any": np.exp(base - forms.best_any(b, e))})
            V0, N0 = forms.value(forms.probabilities(0.6), b)
            V1, N1 = forms.value(forms.probabilities(e), b)
            row.update({f"{key}_variance": V0 / V1, f"{key}_work": N0 / N1})
            kept[key] = (e, rate)
            if label == "cur":                                             # what the average's rates are worth here
                e, rate = kept["reach_perfect"]
                row.update(moved_gain=np.exp(base - forms.cost(e, b)), moved_single=np.exp(base - forms.cost(rate, b)))
    out = HOME / "rates"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / (hashlib.md5(name.encode()).hexdigest() + ".npz"), game=name, rates=kept["reach_perfect"][0],
                        single=kept["reach_perfect"][1], weight=w)
    row["seconds"] = time.time() - t0
    return row


def corpus():
    c = pd.read_csv(RESULTS / "e4-corpus.csv")
    return c.sort_values("nodes", ascending=False).game.tolist()


def main_rates(jobs, games=None):
    rows = []
    with Pool(jobs, initializer=idle) as pool:
        for k, row in enumerate(pool.imap_unordered(rates_one, games or corpus(), chunksize=1)):
            rows.append(row)
            if k % 25 == 0:
                print(f"  {k + 1}: {row['game']} {row['seconds']:.0f} s", flush=True)
    d = pd.DataFrame(rows).sort_values("game")
    if games:
        print(d.T.to_string())
    else:
        d.to_csv(RESULTS / "t27-rates.csv", index=False)


# ---------------------------------------------------------------- P4: the exact part


def by_node(tree, sigma, weight, i):
    """External sampling's variance for traverser i (no baseline), summed over i's slots with their infosets'
    weights, as each node's own part: the variance between its children (law of total variance along the path)"""
    a = Side(tree, sigma, i)
    pe, vi, mine = a.pe, a.vi, a.mine
    sampled = (tree.kind != 0) & (tree.kind != 2 + i)
    # below an own action: the variance of the value sampled under it
    between = np.where(sampled, np.bincount(tree.eparent, pe * vi[tree.echild] ** 2, minlength=tree.n) - vi ** 2, 0.0)
    slot_weight = np.where(mine, weight[tree.slot_inf[np.maximum(tree.slot, 0)]], 0.0)
    cc = (1 - pe) ** 2 + (tree.nedges[tree.eparent] - 1) * pe ** 2
    start = slot_weight * a.others[tree.eparent] * cc
    carried = np.zeros(tree.n)
    for lv in tree.levels:
        up = carried[tree.eparent[lv]]
        carried[tree.echild[lv]] = np.where(mine[lv], up * pe[lv] ** 2 + start[lv], up * pe[lv])
    part = carried * np.maximum(between, 0.0)
    # above an infoset: which of its histories is reached
    hs = a.inner
    if len(hs) == 0:                                                       # the player never moves
        return np.zeros(tree.n), a.others
    row = np.full(tree.n, -1, dtype=np.int64)
    row[hs] = np.arange(len(hs))
    gaps = np.zeros((len(hs), int(tree.nedges[hs].max())))
    gaps[row[a.par], tree.eact[a.eh]] = a.gap
    gaps *= np.sqrt(weight[tree.infoset[hs]])[:, None]
    into = np.ones(tree.n)
    into[tree.echild] = np.where(mine, 1.0, pe)
    cur, hid, w = hs.copy(), np.arange(len(hs)), np.ones(len(hs))
    rn, rh, rw = [], [], []
    while len(cur):
        keep = w != 0
        cur, hid, w = cur[keep], hid[keep], w[keep]
        rn.append(cur), rh.append(hid), rw.append(w)
        w = w * into[cur]
        cur = tree.parent[cur]
        ok = cur >= 0
        cur, hid, w = cur[ok], hid[ok], w[ok]
    rn, rh, rw = np.concatenate(rn), np.concatenate(rh), np.concatenate(rw)
    uniq, inverse = np.unique(rn * tree.NI + tree.infoset[hs[rh]], return_inverse=True)
    G = np.bincount(uniq // tree.NI, ((coo_matrix((rw, (inverse, rh)), shape=(len(uniq), len(hs))).tocsr() @ gaps) ** 2).sum(axis=1),
                    minlength=tree.n)
    inc = np.bincount(tree.eparent, pe * G[tree.echild], minlength=tree.n) - G
    return part + np.where(sampled, a.others * inc, 0.0), a.others


BUDGET = 10_000_000


def shares_one(name):
    t0 = time.time()
    tree = tree_of(name)
    avg, cur = tree.cfr(100)
    w = reach_weight(tree, avg)
    ones = np.ones(tree.NI)
    chance = tree.kind == 1
    rows = {"game": name, "nodes": tree.n, "chance_nodes": int(chance.sum()), "range": tree.range}
    for label, sigma, weight in (("reach", avg, w), ("plain", avg, ones), ("cur", cur, w)):
        (p0, o0), (p1, o1) = by_node(tree, sigma, weight, 0), by_node(tree, sigma, weight, 1)
        parts = p0 + p1
        work = (o0.sum() + o1.sum()) / 2                                   # nodes per traversal
        visits = BUDGET / work * (o0 + o1) / 2
        total = parts.sum()
        rows.update({f"{label}_variance": total, f"{label}_chance": parts[chance].sum() / total,
                     f"{label}_chance100": parts[chance & (visits >= 100)].sum() / total,
                     f"{label}_work": work, f"{label}_visits_median": np.median(visits[chance]) if chance.any() else np.nan,
                     f"{label}_visits_mean": visits[chance].mean() if chance.any() else np.nan})
        if label == "plain":
            check = t08.noise(tree, sigma, decompose=False)
            rows["check"] = max(abs(total / check["var_es"] - 1), abs(work / check["nodes_es"] - 1))
    rows["seconds"] = time.time() - t0
    return rows


EXTRA = ["kuhn:3", "leduc:ranks=3", P1_GAMES[4], P1_GAMES[5]]                # the paper's games


def main_shares(jobs, games=None):
    names = games or list(dict.fromkeys(EXTRA + corpus()))
    with Pool(jobs, initializer=idle) as pool:
        d = pd.DataFrame(list(pool.imap_unordered(shares_one, names, chunksize=1))).sort_values("game")
    if games:
        print(d.T.to_string())
    else:
        d.to_csv(RESULTS / "t27-shares.csv", index=False)
        print("largest gap to topic 08's totals", d.check.max())


FIXED = 100_000
SEEDS = 16


def fixed_one(name):
    """The squared error of the mean sampled regrets after FIXED traversals at uniform play, with each kind of chance draws"""
    t0 = time.time()
    tree = tree_of(name)
    sigma = tree.uniform()
    ones = np.ones(tree.NI)
    (p0, o0), (p1, o1) = by_node(tree, sigma, ones, 0), by_node(tree, sigma, ones, 1)
    parts, chance = p0 + p1, tree.kind == 1
    visits = FIXED / 2 * (o0 + o1)
    exact = np.zeros(tree.NS)
    for i in (0, 1):
        exact += np.where(tree.slot_player == i, Side(tree, sigma, i).regret, 0.0)
    row = dict(game=name, chance=parts[chance].sum() / parts.sum(), chance100=parts[chance & (visits >= 100)].sum() / parts.sum(),
               exact=parts.sum() / (FIXED / 2))
    for est in ("es", "es+even", "es+even:each"):
        error = []
        for seed in range(1, SEEDS + 1):
            out = HOME / "fixed" / f"{hashlib.md5(name.encode()).hexdigest()}-{est.replace(':', '-')}-{seed}"
            out.parent.mkdir(exist_ok=True)
            subprocess.run([str(HOLD_EVEN), name, "cfr", est, str(seed), "0", str(FIXED), out.as_posix()], check=True, creationflags=IDLE)
            x = np.fromfile(str(out) + ".bin")
            assert np.allclose(x[:tree.NS], sigma)
            error.append(((x[tree.NS:2 * tree.NS] / (FIXED / 2) - exact) ** 2).sum())
            for end in (".bin", ".csv"):
                out.with_name(out.name + end).unlink()
        row[est] = np.mean(error)
    row["seconds"] = time.time() - t0
    return row


def main_fixed(jobs):
    runs = module("t27_runs", "experiments/t27_runs.py")
    with Pool(jobs, initializer=idle) as pool:
        pd.DataFrame(pool.map(fixed_one, runs.half_b().index[::-1], chunksize=1)).to_csv(RESULTS / "t27-fixed.csv", index=False)


LASTING = [100_000, 1_000_000, 10_000_000]


def lasting_one(job):
    """The squared error of the mean regrets at the strategy held after 10^5 traversals"""
    name, est, seed = job
    tree = tree_of(name)
    out = HOME / "fixed" / f"lasting-{hashlib.md5(name.encode()).hexdigest()}-{est.replace(':', '-')}-{seed}"
    subprocess.run([str(HOLD_EVEN), name, "cfr", est, str(seed), "100000", ",".join(map(str, LASTING)), out.as_posix()], check=True, creationflags=IDLE)
    x = np.fromfile(str(out) + ".bin")
    sigma, c = x[:tree.NS], x[tree.NS:].reshape(len(LASTING), 2, tree.NS)
    exact = sum(np.where(tree.slot_player == i, Side(tree, sigma, i).regret, 0.0) for i in (0, 1))
    return dict(game=name, estimator=est, seed=seed, **{f"error_{n}": ((c[k, 0] / (n / 2) - exact) ** 2).sum() for k, n in enumerate(LASTING)})


def main_lasting(jobs):
    todo = [(g, e, s) for g in ("duel:seed=24", "duel:seed=383+depth:5") for e in ("es", "es+even", "es+even:each") for s in range(1, 9)]
    with Pool(jobs, initializer=idle) as pool:
        pd.DataFrame(pool.map(lasting_one, todo, chunksize=1)).to_csv(RESULTS / "t27-lasting.csv", index=False)


if __name__ == "__main__":
    idle()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    start = time.time()
    if what == "hold":
        main_hold(jobs)
    elif what == "rates":
        main_rates(jobs, sys.argv[3:])
    elif what == "lasting":
        main_lasting(jobs)
    elif what == "fixed":
        main_fixed(jobs)
    elif what == "shares":
        main_shares(jobs, sys.argv[3:])
    elif what == "long":
        main_long(jobs)
    else:
        sys.exit(__doc__)
    print(f"{what}: {time.time() - start:.0f} s")
