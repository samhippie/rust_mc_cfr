"""Topic 26: the runs. Every part is kept, so a stopped stage goes on where it was

    python experiments/t26_runs.py policies|tests|main|duels|noise|prior|copies|levels        (T26_JOBS processes, default 10, at Idle)

policies  the four starting policies of the 136 games, CFR's of the duels
tests     1. a free solve of a one-turn game is an equilibrium; 2. eta near 0 gives the policy back; and a plain second implementation of both
          regularised solves, checked infoset by infoset
main      P1 to P3: free (five seeds), anchored and gadget at eta 10 and 100, everywhere and only where both players come
duels     P3a: the gadget on topic 31's duels at 2, 3 and 4 stages
noise     P4: independent noise on the values after the turn
prior     P5: the solving player's beliefs from chance alone
copies    CFR's policy and its solves on two copies of every game with exact ties broken
levels    not in the brief: the gadget's solution only at the first or the last turns
"""
import ctypes
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t26_turns as R  # noqa: E402

RESULTS = R.ROOT / "results"
JOBS = int(os.environ.get("T26_JOBS", "10"))
CORPUS = pd.read_csv(RESULTS / "t04-games.csv.gz").game.tolist()
SEEDS = range(9201, 9251)
ROUGH = ("cfr100", "mmd0.05", "mmd0.0125")
POLICIES = ("equilibrium",) + ROUGH
LEVELS = (0.1, 0.3, 1.0, 3.0, 10.0)


def low():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def load(name):
    """name: a lab game, or (seed, stages) of a duel of topic 31, tie-breaking copy 1"""
    if isinstance(name, str):
        return R.Game(name)
    import t31_duel as D
    f = R.HOME / f"duel-{name[0]}-{name[1]}-{os.getpid()}.tree"
    D.write(f, name[0], name[1], copy=1)
    try:
        return R.Game(f)
    finally:
        f.unlink()


def tag(name):
    return f"{CORPUS.index(name):03d}" if isinstance(name, str) else f"duel-{name[0]}-{name[1]}"


def policies(name):
    f = R.HOME / "policies" / f"{tag(name)}.npz"
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    g = load(name)
    P, rows = {}, []
    if isinstance(name, str):
        for k in POLICIES:
            a = time.time()
            x, i = g.equilibrium() if k == "equilibrium" else (g.cfr(100), {}) if k == "cfr100" else g.mmd(float(k[3:]))
            P[k] = x
            rows.append({"game": name, "policy": k, "nash_conv": g.nc(x), "seconds": time.time() - a, **i})
    else:
        P["cfr100"] = g.cfr(100)
        rows.append({"game": f"{name[0]}-{name[1]}", "policy": "cfr100", "nash_conv": g.nc(P["cfr100"])})
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f.with_suffix(".csv"), index=False)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **P)
    os.replace(tmp, f)
    return P


def shape(g, eq=None):
    t, T = g.t, g.turns
    d = {"nodes": t.n, "infosets": t.NI, "real_turns": g.real_turns}
    if eq is not None:
        d["decisions"] = float(t.down(t.pe(eq))[t.dec & (t.nedges > 1)].sum())
    return d


def rng(*key):
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


# ---- stages: each takes a game and returns rows
def starts(name):
    policies(name)
    return pd.read_csv(R.HOME / "policies" / f"{tag(name)}.csv").to_dict("records")


def main(name):
    P, g = policies(name), load(name)
    rows, base = [], {"game": name, **shape(g, P["equilibrium"])}
    for k in POLICIES:
        s = P[k]
        both = g.onpath(s)
        row = lambda kind, eta, where, x, seed=0, **i: rows.append({**base, "policy": k, "kind": kind, "eta": eta, "where": where, "seed": seed, "nash_conv": g.nc(x), **i})
        rows.append({**base, "policy": k, "kind": "start", "eta": 0, "where": "all", "seed": 0, "nash_conv": g.nc(s), "share_on": float(both.mean())})
        for kind in ("anchored", "gadget"):
            for eta in (10.0, 100.0):
                x, i = g.solve(s, kind, eta)
                row(kind, eta, "all", x, **i)
                row(kind, eta, "both", g.only(s, x, both), **i)
        x, i = g.solve(s, "gadget", 100.0, passers=False)
        row("gadget, no opt-out without a decision", 100.0, "all", x, **i)
        for seed in range(5):
            x = g.free(s, rng("free", name, k, seed))
            row("free", math.inf, "all", x, seed, slack=g.slack)
            row("free", math.inf, "both", g.only(s, x, both), seed, slack=g.slack)
    return rows


def duels(name):
    P, g = policies(name), load(name)
    s = P["cfr100"]
    rows, base = [], {"seed": name[0], "stages": name[1], **shape(g)}
    if name[1] == 2:                                                                  # not in the brief: how much the equilibrium mixes, expected decisions at which no action has 99%
        e, i = g.equilibrium()
        top = np.zeros(g.t.NI)
        np.maximum.at(top, g.t.slot_inf, e)
        h = np.nonzero(g.t.dec)[0]
        base["mixes"] = float((g.t.down(g.t.pe(e))[h] * (top < 0.99)[g.t.infoset[h]]).sum())
        base["equilibrium"] = i["nc"]
    rows.append({**base, "kind": "start", "eta": 0, "nash_conv": g.nc(s)})
    for kind, eta in (("gadget", 10.0), ("gadget", 100.0), ("anchored", 100.0)):
        x, i = g.solve(s, kind, eta)
        rows.append({**base, "kind": kind, "eta": eta, "nash_conv": g.nc(x), **i})
    return rows


def copies(name):
    rows = []
    for copy in (0, 1, 2):
        g = R.Game(name, copy=copy)
        s = g.cfr(100)
        rows.append({"game": name, "copy": copy, "kind": "start", "eta": 0, "nash_conv": g.nc(s)})
        for kind, eta in (("gadget", 10.0), ("gadget", 100.0), ("anchored", 100.0)):
            rows.append({"game": name, "copy": copy, "kind": kind, "eta": eta, "nash_conv": g.nc(g.solve(s, kind, eta)[0])})
    return rows


def levels(name):
    """Not in the brief: the gadget's solution played only at the first real turns, or only at the last ones"""
    P, g = policies(name), load(name)
    t, T = g.t, g.turns
    above = count_above(g)
    first, last = np.zeros(t.NI, bool), np.zeros(t.NI, bool)
    for h, ent in enumerate(T.root):
        own = [T.I[h]] + [j for j in T.J[T.first[h]:T.first[h + 1]] if j >= 0]
        if g.real_root[ent] and above[ent] == 0:
            first[own] = True
        if not g.more[T.post[T.afirst[T.first[h]]:T.afirst[T.first[h + 1]]]].any():
            last[own] = True
    rows = []
    for k in ROUGH:
        s = P[k]
        x, _ = g.solve(s, "gadget", 100.0)
        row = lambda w, y: rows.append({"game": name, "policy": k, "where": w, "nash_conv": g.nc(y)})
        row("start", s)
        row("all", x)
        row("first", g.only(s, x, first))
        row("last", g.only(s, x, last))
        row("not the last", g.only(s, x, ~last))
        y, _ = g.solve(g.only(s, x, last), "gadget", 100.0)
        row("last, then the rest knowing it", g.only(g.only(s, x, last), y, ~last))
    return rows


def count_above(g):
    """Real turns on the way to each node, its own left out"""
    t = g.t
    c = np.zeros(t.n)
    for i in range(1, t.n):
        q = t.parent[i]
        c[i] = c[q] + g.real_root[q]
    return c


def noise(name):
    P, g = policies(name), load(name)
    T = g.turns
    rough = g.more[T.post]                                                            # somebody still has a choice after the turn
    rows = []
    for k in ROUGH:
        s = P[k]
        v, start = g.data(s)[0], g.nc(s)
        for m in LEVELS:
            for seed in range(3):
                z = rng("noise", name, seed).standard_normal(len(v))
                x, i = g.solve(s, "gadget", 100.0, v=v + m * start * g.t.range * z * rough)
                rows.append({"game": name, "policy": k, "level": m, "seed": seed, "start": start, "sd": m * start * g.t.range, "noisy": float(rough.mean()), "nash_conv": g.nc(x), **i})
    return rows


def prior(name):
    P, g = policies(name), load(name)
    t, T = g.t, g.turns
    rows = []
    for k in POLICIES:
        s = P[k]
        _, c, r1, r2 = g.data(s)
        # beliefs over the histories at the turn's start, at every infoset with a choice, as if the turn's own first move followed s
        first = np.arange(len(T.root))
        a = T.aroot[T.J >= 0], T.J[T.J >= 0], s[T.sa[T.J >= 0]]
        h, inf, w = np.concatenate([first, a[0]]), np.concatenate([T.I, a[1]]), np.concatenate([np.ones(len(first)), a[2]])
        me = np.concatenate([T.pl, 1 - T.pl[a[0]]])
        own, opp = np.where(me == 0, r1[h], r2[h]), np.where(me == 0, r2[h], r1[h])
        post, pri = c[h] * opp * w, c[h] * w
        A, B = (np.bincount(inf, x, minlength=t.NI) for x in (post, pri))
        ok = (post > 0) & (t.nact[inf] > 1)
        kl = np.bincount(inf[ok], post[ok] / A[inf[ok]] * np.log(post[ok] / A[inf[ok]] * B[inf[ok]] / pri[ok]), minlength=t.NI)
        reach = np.bincount(inf[ok], (post * own)[ok], minlength=t.NI)
        row = {"game": name, "policy": k, "start": g.nc(s), "divergence": float((reach * kl).sum() / reach.sum())}
        for eta in (10.0, 100.0):
            for w_ in ("post", "prior"):
                x, i = g.solve(s, "gadget", eta, weights=w_)
                rows.append({**row, "eta": eta, "weights": w_, "nash_conv": g.nc(x), **i})
    return rows


# ---- tests
def plain(g, s, kind, eta, x, follow=None):
    """The anchored or gadget solve's conditions, written again from the definitions with dictionaries; the largest difference between x and what its
    own infosets would play. For the gadget x is player `kind`'s game: both players' strategies in it, and `follow` per class"""
    t, T = g.t, g.turns
    v, c, r1, r2 = g.data(s)
    pi = lambda sl: s[sl]
    KL = {}
    for i in range(t.NI):
        q = slice(t.off[i], t.off[i] + t.nact[i])
        KL[i] = float(sum(a * math.log(a / b) for a, b in zip(x[q], s[q]) if a > 0 and b > 0))
    num, den, V, U, W = np.zeros(t.NS), np.zeros(t.NI), {}, {}, {}
    for h in range(len(T.root)):
        p, i = int(T.pl[h]), int(T.I[h])
        sg, rp, ro = (1, r1[h], r2[h]) if p == 0 else (-1, r2[h], r1[h])
        solver = None if kind == "anchored" else kind
        k = None if solver is None else (("root", int(T.K[h])) if p == solver else ("own", i))
        f = 1.0 if k is None else follow[k]
        den[i] += c[h] * ro
        for a in range(T.first[h], T.first[h + 1]):
            sa, j = T.sa[a], int(T.J[a])
            es = range(T.afirst[a], T.afirst[a + 1])
            r = sum((x[T.sb[e]] if j >= 0 else 1.0) * sg * v[e] for e in es)
            num[sa] += c[h] * ro * (f if p == solver else 1.0) * r
            if j >= 0:
                m = c[h] * rp * x[sa]
                if solver is not None and p != solver:                                # the solving player replies: what opted out counts as pi0
                    den[j] += c[h] * rp * (f * x[sa] + (1 - f) * pi(sa))
                    m *= f
                else:
                    den[j] += m
                for e in es:
                    num[T.sb[e]] -= m * sg * v[e]
            if k is not None:
                w = c[h] * (rp if p == solver else ro)
                V[k] = V.get(k, 0.0) + w * x[sa] * ((-r - (KL[j] / eta if j >= 0 else 0.0)) if p == solver else r)
                U[k] = U.get(k, 0.0) + w * pi(sa) * sum((pi(T.sb[e]) if j >= 0 else 1.0) * sg * v[e] for e in es) * (-1 if p == solver else 1)
        if k is not None:
            W[k] = W.get(k, 0.0) + c[h] * (rp if p == solver else ro)
            if p != solver:
                V[k] -= c[h] * ro * KL[i] / eta
    worst = 0.0
    for i in range(t.NI):
        q = slice(t.off[i], t.off[i] + t.nact[i])
        if den[i] > 0 and t.nact[i] > 1:
            z = s[q] * np.exp(eta * (num[q] - num[q].max()) / den[i])
            worst = max(worst, float(np.abs(z / z.sum() - x[q]).max()))
    for k, m in W.items():
        if m > 0:
            worst = max(worst, abs(1 / (1 + math.exp(eta * (U[k] - V[k]) / m)) - follow[k]))
    return worst


def tests(name):
    P, g = policies(name), load(name)
    T, rows = g.turns, []
    for k in POLICIES:
        s = P[k]
        row = {"game": name, "policy": k, "real_turns": g.real_turns, "start": g.nc(s)}
        if g.real_turns <= 1:
            row["free"] = max(g.nc(g.free(s, rng("test", name, k, n))) for n in range(2))
        for kind in ("anchored", "gadget"):
            row[f"moved_{kind}"] = float(np.abs(g.solve(s, kind, 1e-6)[0] - s).max())
        if g.t.n < 5000 and (s[g.t.nact[g.t.slot_inf] > 1] > 0).all():
            for eta in (10.0, 100.0):
                row[f"plain_anchored_{eta:g}"] = plain(g, s, "anchored", eta, g.solve(s, "anchored", eta, tol=1e-14)[0])
                w = 0.0
                for p in (0, 1):
                    x, follow = g.solve(s, "gadget", eta, raw=p, tol=1e-14)
                    w = max(w, plain(g, s, p, eta, x, {**{("root", q): follow[q] for q in range(T.NK)}, **{("own", q): follow[T.NK + q] for q in range(g.t.NI)}}))
                row[f"plain_gadget_{eta:g}"] = w
        rows.append(row)
    return rows


STAGES = {"policies": (starts, "all"), "tests": (tests, "corpus"), "main": (main, "corpus"), "duels": (duels, "duels"),
          "noise": (noise, "many"), "copies": (copies, "many"), "levels": (levels, "many"), "prior": (prior, "many")}


def part(job):
    stage, name = job
    f = R.HOME / "parts" / f"{stage}-{tag(name)}.csv"
    if not f.exists():
        a = time.process_time()
        d = pd.DataFrame(STAGES[stage][0](name))
        d["cpu"] = time.process_time() - a
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        d.to_csv(tmp, index=False)
        os.replace(tmp, f)
    return f


def run(stage):
    kind = STAGES[stage][1]
    names = [] if kind == "duels" else list(CORPUS)
    if kind == "many":                                                                # one turn is not the whole game
        m = pd.read_csv(RESULTS / "t26-main.csv.gz")
        names = [n for n in names if n in set(m[m.real_turns > 1].game)]
    if kind in ("duels", "all"):
        names += [(s, n) for n in (4, 3, 2) for s in SEEDS]
    (R.HOME / "parts").mkdir(parents=True, exist_ok=True)
    a = time.time()
    with ProcessPoolExecutor(JOBS, initializer=low) as p:
        jobs = [p.submit(part, (stage, n)) for n in names]
        for j in as_completed(jobs):
            j.result()
    fs = [R.HOME / "parts" / f"{stage}-{tag(n)}.csv" for n in names]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cpu = d.groupby(np.repeat(np.arange(len(fs)), [len(pd.read_csv(f)) for f in fs])).cpu.first().sum()
    d.drop(columns="cpu").to_csv(RESULTS / f"t26-{stage}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{stage}: {len(names)} games, {time.time() - a:.0f} s here, {cpu / 3600:.2f} core-hours", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
