"""Topic 24 (what exact information does): the hint dial's runs on tie-breaking copies

    python experiments/t24_runs.py dial     four dials x eight values x five copies, pdcfr+ and UCF, 5,000 iterations (lab)
    python experiments/t24_runs.py bases    P4: the screen at eps = 1e-2, then six new bases at eight values
    python experiments/t24_runs.py exact    P1 and P2: my solver's run of the eps-game (split by history) and the exact-hint
                                            run's strategy played in it, on the regular dials (and the anomalous one)
    python experiments/t24_runs.py long     P3: to 500,000 iterations at eps = 1e-3 and 1e-6 (after dial)

A copy is a tree file whose payoffs are each multiplied by 1 + 1e-13 u, u uniform in -1..1 (seeds 1 to 5): unlike the scaled
copies (`+scale:K`) it breaks exact ties. Parts go to F:/claude-hdd-scratch/rust_mc_cfr-lab/t24/parts and are kept, so a
stopped run goes on where it was; each stage writes results/t24-STAGE.csv.gz. t24_quad.exe is experiments/t24_quad.cpp.
"""
import io
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t32_common import LAB, LOW, ROOT, RULES  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t24")
PARTS, TREES = HOME / "parts", HOME / "trees"
QUAD = str(HOME / "t24_quad.exe")
JOBS = int(os.environ.get("JOBS", 6))
EPS = [10.0**-k for k in range(1, 9)]
SEEDS = [1, 2, 3, 4, 5]
DIALS = {
    "leduc p2": "leduc:hint2=A",
    "signal48 p2": "signal:seed=48:hint2=A",
    "leduc both": "leduc:hint1=A:hint2=A",
    "signal48 both": "signal:seed=48:hint1=A:hint2=A",
}


def load(path):
    b = Path(path).read_bytes()
    nl, n, ne, ni = struct.unpack_from("<4Q", b, 8)
    at = 40 + nl
    nodes = np.frombuffer(b, np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]), n, at)
    end = at + 17 * n + 12 * ne
    return b, at, nodes, np.frombuffer(b, "u1", ni, end), np.frombuffer(b, "<u8", ni, end + ni)


def tree(spec, eps, seed):
    """The tree file of SPEC with hints wrong with probability EPS, payoffs jittered by SEED (0: not)"""
    tag = "".join(c if c.isalnum() else "_" for c in spec) + f"_{eps:g}"
    out = TREES / f"{tag}_s{seed}.tree"
    if out.exists():
        return out
    plain = TREES / f"{tag}_{seed}.tmp"
    subprocess.run([LAB, "export", spec.replace("A", repr(1 - eps) if eps else "1"), str(plain)], check=True, capture_output=True, creationflags=LOW)
    b, at, nodes, _, _ = load(plain)
    if seed:
        nodes = nodes.copy()
        nodes["v"] *= 1 + 1e-13 * np.random.default_rng(seed).uniform(-1, 1, len(nodes))
        b = b[:at] + nodes.tobytes() + b[at + nodes.nbytes:]
    part = out.with_suffix(".part")
    part.write_bytes(b)
    part.replace(out)
    plain.unlink()
    return out


def call(args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, creationflags=LOW)
    if r.returncode:
        raise RuntimeError(r.stderr[-500:])
    return r.stdout


def lab(spec, eps, seed, rule, steps, *more):
    text = call([LAB, "run", "--jobs", 1, "--games", f"file:{tree(spec, eps, seed)}", "--algos", RULES[rule], "--est", "full", "--steps", steps, *more])
    d = pd.read_csv(io.StringIO(text), comment="#")
    return d[["steps", "nash_conv", "nash_conv_last", "seconds"]].assign(rule=rule)


def pool(name, jobs, work):
    """work(job) -> frame, for each job (a tuple of strings and numbers), kept as parts"""
    PARTS.mkdir(parents=True, exist_ok=True)

    def one(job):
        f = PARTS / (name + "-" + "-".join(f"{x:g}" if isinstance(x, float) else str(x).replace(" ", "_").replace(":", "_") for x in job) + ".csv")
        if not f.exists():
            t = time.time()
            d = work(*job)
            d["wall"] = time.time() - t
            d.to_csv(f.with_suffix(".part"), index=False)
            f.with_suffix(".part").replace(f)
        return pd.read_csv(f)

    t = time.time()
    with ThreadPoolExecutor(JOBS) as p:
        out = list(p.map(one, jobs))
    print(f"{name}: {len(jobs)} runs, {time.time() - t:.0f} s here, {sum(d.wall.iloc[0] for d in out):.0f} s of runs in all", flush=True)
    return pd.concat(out, ignore_index=True)


def save(d, name):
    d.to_csv(ROOT / "results" / f"t24-{name}.csv.gz", index=False)


def dial():
    def work(base, eps, seed, rule):
        return lab(DIALS[base], eps, seed, rule, 5000, "--at", "1000,5000").assign(base=base, eps=eps, seed=seed)

    save(pool("dial", [(b, e, s, r) for b in DIALS for e in EPS for r in ("full", "UCF") for s in SEEDS], work), "dial")


def bases():
    def work(base, eps, seed):
        return lab(base + ":hint2=A", eps, seed, "full", 5000, "--at", "5000").assign(base=base, eps=eps, seed=seed)

    chosen, screen = ["leduc:cap=1", "leduc:ranks=4"], []
    k = 0
    while len(chosen) < 6:
        k += 1
        base = f"signal:seed={k}"
        if k == 48:
            continue
        nodes = len(load(tree(base + ":hint2=A", 1e-2, 1))[2])
        level = np.nan
        if nodes < 60000:
            d = pool("bases", [(base, 1e-2, s) for s in SEEDS], work)
            level = d[d.steps == 5000].nash_conv.median()
            if level > 1e-6:
                chosen.append(base)
        screen.append({"base": base, "nodes": nodes, "level": level, "taken": base in chosen})
    print(pd.DataFrame(screen).to_string())
    save(pd.DataFrame(screen), "screen")
    save(pool("bases", [(b, e, s) for b in chosen for e in EPS for s in SEEDS], work), "bases")


def slots(path):
    _, _, nodes, who, key = load(path)
    count = np.zeros(len(who), int)
    d = nodes["k"] >= 2
    count[nodes["i"][d]] = nodes["e"][d]
    at = np.r_[0, np.cumsum(count)[:-1]].astype(int)
    return {(int(w), int(k)): (int(a), int(c)) for w, k, a, c in zip(who, key, at, count)}, int(count.sum())


def exact():
    def base_run(base, seed):
        f = HOME / "dumps" / f"exact_{base.replace(' ', '_')}_{seed}.bin"
        f.parent.mkdir(exist_ok=True)
        call([QUAD, "run", "d", tree(DIALS[base], 0.0, seed), 5000, 5000, f])
        return pd.DataFrame([{"base": base, "seed": seed}])

    def work(base, eps, seed):
        t = tree(DIALS[base], eps, seed)
        own = HOME / "dumps" / f"eps_{base.replace(' ', '_')}_{eps:g}_{seed}.bin"
        rows = [pd.read_csv(io.StringIO(call([QUAD, "run", "d", t, 5000, 5000, own]))).assign(what="run")]
        small, m = slots(tree(DIALS[base], 0.0, seed))
        big, n = slots(t)
        ex, mine = (np.fromfile(HOME / "dumps" / f"exact_{base.replace(' ', '_')}_{seed}.bin"), np.fromfile(own))
        for fill in ("uniform", "own"):
            for j, which in enumerate(("avg", "last")):
                x = np.zeros(n)
                missing = 0
                for k, (a, c) in big.items():
                    if k in small:
                        assert small[k][1] == c
                        x[a:a + c] = ex[j * m + small[k][0]:][:c]
                    else:
                        missing += 1
                        x[a:a + c] = 1 / c if fill == "uniform" else mine[j * n + a:][:c]
                f = own.with_suffix(f".{fill}.{which}")
                x.tofile(f)
                rows.append(pd.read_csv(io.StringIO(call([QUAD, "eval", t, f]))).assign(what=f"exact strategy, {fill}", which=which, missing=missing))
                f.unlink()
        own.unlink()
        return pd.concat(rows).assign(base=base, eps=eps, seed=seed)

    pool("exactbase", [(b, s) for b in DIALS for s in SEEDS], base_run)
    save(pool("exact", [(b, e, s) for b in DIALS for e in EPS for s in SEEDS], work), "exact")


def long():
    d = pd.read_csv(ROOT / "results" / "t24-dial.csv.gz")
    d = d[(d.rule == "full") & (d.steps == 5000)]
    level = {(b, f"{e:g}", s): v for b, e, s, v in zip(d.base, d.eps, d.seed, d.nash_conv)}

    def work(base, eps, seed):
        x = level[base, f"{eps:g}", seed]
        return lab(DIALS[base], eps, seed, "full", 500000, "--points", 16, "--stop", f"{0.1 * x}:5000").assign(base=base, eps=eps, seed=seed, level=x)

    # ONLY=1e-6 runs one value of eps, ONLY=1e-6 BASES="leduc p2,signal48 p2" some of its dials, without writing the table
    only, some = float(os.environ.get("ONLY", 0)), os.environ.get("BASES", "leduc both,leduc p2,signal48 p2").split(",")
    d = pool("long", [(b, e, s) for e in (1e-3, 1e-6) if only in (0, e) for b in some for s in SEEDS], work)
    if not only:
        save(d, "long")


if __name__ == "__main__":
    TREES.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:]:
        {"dial": dial, "bases": bases, "exact": exact, "long": long}[stage]()
