"""Topic 31, P2 to P5: the runs (amendments in the topic file). JOBS processes at a time, resumable

    python experiments/t31_rest.py growth      P2 and P2a in the lab: dcfr, cfr, pdcfr+ on the duel (see=1, see=0, paid by its level)
    python experiments/t31_rest.py separated   P2a's control with my own DCFR and CFR
    python experiments/t31_rest.py noise       P4
    python experiments/t31_rest.py secret      P5
    python experiments/t31_rest.py lp          P5's check with exact linear programs
    python experiments/t31_rest.py pull        P3
-> results/t31-{growth,separated,noise,secret,lp,pull}.csv.gz
"""
import ctypes
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import t31_duel as D  # noqa: E402

JOBS = int(os.environ.get("T31_JOBS", 8))
SEEDS, STAGES, PARTS = range(9201, 9251), (1, 2, 3, 4), D.HOME / "parts"


def low():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetPriorityClass(k.GetCurrentProcess(), D.IDLE)


def one(job):
    work, *args = job
    f = PARTS / (work + "-" + "-".join(map(str, args)) + ".csv")
    if not f.exists():
        t = time.time()
        d = pd.DataFrame(globals()[work + "_"](*args))
        d["wall"] = time.time() - t
        d.to_csv(f.with_suffix(".part"), index=False)
        f.with_suffix(".part").replace(f)
    return pd.read_csv(f)


def pool(name, jobs):
    PARTS.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ProcessPoolExecutor(JOBS, initializer=low) as p:
        out = list(p.map(one, jobs))
    d = pd.concat(out, ignore_index=True)
    d.to_csv(D.ROOT / "results" / f"t31-{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{name}: {len(jobs)} jobs, {time.time() - t:.0f} s here, {sum(x.wall.iloc[0] for x in out) / 3600:.2f} core-hours of runs", flush=True)


def lab(kw, rules, steps, *more):
    f = D.write(D.HOME / "trees" / f"{os.getpid()}.tree", **kw)
    rows = [D.run([f], r, steps, *more).assign(rule=n) for n, r in rules]
    f.unlink()
    return pd.concat(rows).drop(columns="game")


# P2, P2a -------------------------------------------------------------------------

KINDS = {"see": {}, "blind": {"see": 0}, "level": {"pay": "sum"}}


def growth_(kind, seed, n, copy):
    rules = [("dcfr", "dcfr")] + ([("cfr", "cfr"), ("pdcfr+", "pdcfr+")] if copy == 1 else [])
    d = lab({"seed": seed, "N": n, "copy": copy, **KINDS[kind]}, rules, 1000, "--at", "100,300,1000")
    return d[d.steps.isin((100, 300, 1000))].drop_duplicates(["rule", "steps"]).assign(kind=kind, seed=seed, stages=n, copy=copy)


def separated_(seed, n, copy):
    g = D.Separated(seed, n, copy=copy)
    return [{"rule": r, "steps": k, "nash_conv": v, "kind": "separated", "seed": seed, "stages": n, "copy": copy}
            for r in (("dcfr", "cfr") if copy == 1 else ("dcfr",)) for k, v in g.solve(1000, r, (100, 300, 1000))[1].items()]


# P4 ------------------------------------------------------------------------------


def slots(tree, sigma, eps=0.6):
    """Per action slot: the exact regret, and the variance of one traversal's sampled regret under outcome sampling without and with a perfect
    baseline and under external sampling. The formulas are topic 08's (`noise`), kept per slot"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    s = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    term = tree.kind == 0
    out = np.zeros((4, tree.NS))
    for i in (0, 1):
        vi = v if i == 0 else -v
        mine = tree.eplayer == i
        se = np.where(mine, s[np.maximum(tree.slot, 0)], 1.0)
        po, Q = tree.down(np.where(mine, 1.0, pe)), tree.down(np.where(mine, se, 1.0))
        eh = np.nonzero(mine)[0]
        par, ch, sl = tree.eparent[eh], tree.echild[eh], tree.slot[eh]
        sk = sigma[sl]
        add = lambda x: np.bincount(sl, x, minlength=tree.NS)
        r_e = vi[ch] - vi[par]
        r = add(po[par] * r_e)
        W = tree.up(np.where(mine, pe**2 / se, pe), tree.leaf**2)
        each = lambda x: (1 - sk) ** 2 * x + np.bincount(par, sk**2 * x, minlength=tree.n)[par] - sk**2 * x     # x: per action sampled or enumerated
        Ves = tree.up(np.where(mine, pe**2, pe), np.where(term | (tree.kind == 2 + i), 0.0, np.bincount(tree.eparent, pe * vi[tree.echild] ** 2, minlength=tree.n) - vi**2))
        out += np.stack([r, add(each(po[par] * W[ch] / (Q[par] * se[eh]))) - r**2, add(po[par] * r_e**2 / Q[par]) - r**2,
                         add(each(po[par] * Ves[ch])) + add(po[par] * r_e**2) - r**2])
    return out


def noise_(seed, n, copy):
    import t08_noise as N
    f = D.write(D.HOME / "trees" / f"{os.getpid()}.tree", seed, n, copy=copy)
    tree = N.Tree(N.equilibria.load(f))
    f.unlink()
    avg, cur = tree.cfr(100)
    first = tree.depth[tree.rep[tree.slot_inf]] <= 2                          # chance, player 1's first choice, player 2's first choice
    rows = []
    for name, sig in (("uniform", tree.uniform()), ("cfr100", avg), ("cfr100_cur", cur)):
        r, os_, oracle, es = slots(tree, sig)
        for where, w in (("all", np.ones(tree.NS, bool)), ("first", first)):
            rows.append({"profile": name, "where": where, "slots": int(w.sum()), "signal": (r[w] ** 2).sum(), "os": os_[w].sum(), "oracle": oracle[w].sum(), "es": es[w].sum()})
        if n < 4:                                                             # topic 08's own function gives the same sums
            o = N.noise(tree, sig, decompose=False)
            for a, b in (("signal", "signal"), ("os", "var_os"), ("oracle", "var_oracle"), ("es", "var_es")):
                assert abs(rows[-2][a] - o[b]) <= 1e-9 * abs(o[b]) + 1e-15, (seed, n, name, a, rows[-2][a], o[b])
    return pd.DataFrame(rows).assign(seed=seed, stages=n, copy=copy)


# P5 ------------------------------------------------------------------------------


def secret_(twist, seed, n, copy):
    """`value` is the average's, while --stop also stops at a solved last iterate. So where the average is not there yet, run on without it"""
    rows = []
    for shown in (False, True):
        for steps, *stop in ((5000, "--stop", "1e-6"), (300,), (1000,), (5000,)):
            d = lab({"seed": seed, "N": n, "twist": twist, "shown": shown, "copy": copy}, [("UCF", D.UCF)], steps, *stop)
            if d.nash_conv.min() <= 1e-6 or d.steps.max() >= 5000:
                break
        rows.append(d[d.nash_conv <= max(1e-6, d.nash_conv.min())].iloc[[0]].assign(shown=int(shown), twist=twist, seed=seed, stages=n, copy=copy))
    return pd.concat(rows)


def lp_(twist, seed, n):
    """Both values from topic 04's sequence-form linear program"""
    import t04_reveal as R
    rows = []
    for shown in (False, True):
        f = D.write(D.HOME / "trees" / f"{os.getpid()}.tree", seed, n, twist=twist, shown=shown)
        sf = R.equilibria.SequenceForm(*R.equilibria.load(f))
        f.unlink()
        rows.append({"twist": twist, "seed": seed, "stages": n, "shown": int(shown), "v1": sf.solve(0)[0], "v2": sf.solve(1)[0]})
    return rows


# P3 ------------------------------------------------------------------------------


def pull_(seed, n, actions, copy):
    import t31_pull as P
    g = D.Duel(seed, n, actions, copy=copy)
    s, a = P.fixed(g, 0.05)
    H = P.entropy(g, s)
    row = {"seed": seed, "stages": n, "actions": actions, "copy": copy, "entropy": H, "entropy_all": P.entropy(g, s, True), "fixed": g.nash_conv(s), "fixed_off": a["off"], "fixed_passes": a["passes"]}
    for name in ("tremble", "relative") if actions == 2 and n <= 2 else ("tremble",) if actions == 2 else ("relative",):
        u, b = P.matched(g, H, name)
        row |= {name: g.nash_conv(u), **{f"{name}_{k}": v for k, v in b.items()}}
    return [row]


if __name__ == "__main__":
    low()
    big_first = sorted(STAGES, reverse=True)
    for stage in sys.argv[1:]:
        pool(stage, {
            "growth": lambda: [("growth", k, s, n, c) for n in big_first for c in (1, 2) for k in KINDS for s in SEEDS],
            "separated": lambda: [("separated", s, n, c) for n in big_first for c in (1, 2) for s in SEEDS],
            "noise": lambda: [("noise", s, n, 1) for n in big_first for s in SEEDS] + [("noise", s, n, 2) for n in STAGES for s in SEEDS[:5]],
            "secret": lambda: [("secret", w, s, n, c) for n in big_first for w, c in ((1.0, 1), (1.0, 2), (0.5, 1), (2.0, 1)) for s in SEEDS],
            "lp": lambda: [("lp", 1.0, s, n) for n in (3, 2, 1) for s in SEEDS[:10]],
            "pull": lambda: [("pull", s, n, a, c) for a, n in ((2, 4), (3, 3), (2, 3), (3, 2), (2, 2), (3, 1), (2, 1)) for c, S in ((1, SEEDS), (2, SEEDS[:10] if a == 2 else SEEDS[:5])) for s in S if c == 1 or n < 3],
        }[stage]())
