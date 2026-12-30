"""Topic T53, how far to trust a signal: the games and the runs. Plan and result: topics/theory/side-2/T53.md in the docs repository. The reader is th53_read.py.

    python experiments/th53_run.py names HALF        results/th53-games-HALF.csv: the 24 base games. HALF is trial or test. No rule runs here
    python experiments/th53_run.py run HALF K N      every N-th game from the K-th on. What is done is skipped, so it may be stopped
    python experiments/th53_run.py found HALF        results/th53-found-HALF.csv.gz: means over the runs

Raw output: F:/claude-hdd-scratch/theory/T53/runs-HALF-*.jsonl, a line for each game, call, number of signals and dial: {arm: runs x looks x (nodes, best answer of player 1, of player 2, weight on the own sums)}
"""
import subprocess
import sys

import numpy as np
import pandas as pd

import th53_games as D
import th_games as G
import th_pool as P
import th_pool_twins as W
from th50_games import rank

OUT = P.RESULTS
EXE = D.HOME / "bin/sampler.exe"
LOOKS = (600, 6_000, 60_000)
LEAN = "lean:visits:1:2:own:borrow:inf:all"                      # the rule, settled on the trial's games
ARMS = dict(plain=("apart", "joined", LEAN), today=("apart", "joined", LEAN, "apart+borrow"))
SAMPLING = dict(trial=1_039_900, test=1_036_000)                 # seeds of the draws: this one and those after it
RUNS = dict(trial=dict(main=2, base=4, side=1, sizes=4, own=4), test=dict(main=5, base=8, side=2, sizes=8, own=8))


def sample(path, call, arms, seed, runs):
    out = subprocess.run([str(EXE), str(path), f"{path}.map", call, ",".join(arms), ",".join(map(str, LOOKS)), str(seed), str(runs)], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    v = np.array([x.split()[3:] for x in out.stdout.splitlines()], float).reshape(len(arms), runs, len(LOOKS), 4)
    return {a: r.tolist() for a, r in zip(arms, v)}


def names(half):
    """Game j starts with seed SEED + j. If it is refused, STEP is added until one is taken"""
    known = P.Lines(P.HOME / "trees.jsonl")
    known.add = lambda *a: sys.exit(f"{a[0]} isn't in the pool's file, and this program doesn't write there")
    used, pool = P.used(known), P.pool()
    trees = set(used) | set(pool.tree)
    old = {n: known[n]["nodes"] for n in {t.rpartition(" of topic ")[0] for t in used.values()}} | dict(zip(pool.name, pool.nodes))
    for f in [*OUT.glob("th51-games-*.csv"), *OUT.glob("th51-f3-games-*.csv"), *OUT.glob("th54-draws-*.csv"), *OUT.glob("th53-games-*.csv")]:
        d = pd.read_csv(f, comment="#")
        if f.name != f"th53-games-{half}.csv":
            trees |= set(d.tree.dropna()) if "tree" in d else set()
            old |= {n: k for n, k in zip(d.name, d.nodes) if isinstance(n, str) and n.split(":")[0] in ("signal", "duel", "leduc") and k <= 600}
    sizes, sums = {}, {}
    for n, k in old.items():
        sizes.setdefault(int(k), []).append(n)

    def traits(name, g):
        if name not in sums:
            sums[name] = W.numbers(g or G.Game.lab(name)), W.colours(g or G.Game.lab(name))
        return sums[name]

    rows = []
    for j in range(24):
        family, who, one = D.plan(j)
        seed, refused = D.SEED[half] + j, []
        while True:
            if seed > D.LAST[half]:
                sys.exit(f"{family}: no seed left")
            g = D.base(j, seed)
            path = D.HOME / f"trees/names-{half}.tree"
            tree = P.tree_id(g.save(path))
            why = "size" if not 60 <= len(g.nodes) <= 600 else "no choice" if not all(tree["choice"]) else "used" if tree["tree"] in trees else ""
            if not why:
                twin = [n for n in sizes.get(len(g.nodes), []) if traits(n, None) == traits(g.name, g)]
                why = f"twin of {twin[0]}" if twin else ""
            if not why:
                x = G.solve(g, inner=True)
                why = "solution" if x.nash_conv > 1e-12 * g.range else "nothing to learn" if g.nash_conv(g.plans(g.uniform())) < 1e-6 * g.range else ""
            if not why:
                place = D.one_place(g, x, who, seed) if one else -1
                break
            refused.append(f"{seed}:{why}")
            seed += D.STEP
        trees.add(tree["tree"])
        sizes.setdefault(len(g.nodes), []).append(g.name)
        traits(g.name, g)
        rows.append(dict(id=f"g{j:02}", family=family, name=g.name, seed=seed, nodes=len(g.nodes), tree=tree["tree"], rotations=rank(g, x.used), sees=who + 1, one=int(one), place=place, value=x.value, spread=g.end_value.std(),
                         mixes=sum(int((g.side[who].sums(x.used[who].astype(float))[k] > 1) and x.x[who][g.side[who].parent[k]] > 1e-9) for k in range(g.side[who].m)), refused=" ".join(refused)))
        print(*[rows[-1][k] for k in ("id", "name", "nodes", "rotations", "sees", "one", "mixes", "refused")], flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"th53-games-{half}.csv", index=False, lineterminator="\n")


def jobs(half):
    """(key, runs, arms, call, what to build) in the order they are run"""
    r = RUNS[half]
    for t in pd.read_csv(OUT / f"th53-games-{half}.csv").itertuples():
        j = int(t.id[1:])
        for call in ARMS:
            yield f"{t.id}|{call}|1|0", r["base"], ("apart",), call, (t, j, 1, 0.0)
            for tilt in D.DIALS:
                yield f"{t.id}|{call}|16|{tilt:g}", r["main"], ARMS[call], call, (t, j, 16, tilt)
            for k in (4, 64):
                for tilt in (0.0, 0.1):
                    yield f"{t.id}|{call}|{k}|{tilt:g}", r["side"], ARMS[call][:3], call, (t, j, k, tilt)
        yield f"{t.id}|sizes|16|0", r["sizes"], ("apart",), "plain", (t, j, 16, 0.0)
        yield f"{t.id}|sizes|64|0", r["sizes"], ("apart",), "plain", (t, j, 64, 0.0)
    for kind, name in D.own_names(half).items():
        for call in ARMS:
            yield f"{kind}|{call}|0|0", r["own"], ARMS[call], call, (kind, name)


def run(half, k, n):
    file = P.Lines(D.HOME / f"runs-{half}-{k}of{n}.jsonl")
    done = {a for f in D.HOME.glob(f"runs-{half}-*.jsonl") for a in P.Lines(f)}
    path, bases = D.HOME / f"trees/now-{half}-{k}.tree", {}
    for key, runs, arms, call, what in list(jobs(half)):
        if (int(key[1:3]) if key[0] == "g" else 0) % int(n) != int(k) or key in done:
            continue
        if len(what) == 2:
            game, twins = D.own_signal(*what)
        else:
            t, j, signals, tilt = what
            if t.id not in bases:
                g = D.base(j, int(t.seed))
                bases = {t.id: (g, G.solve(g, inner=True))}
            g, x = bases[t.id]
            game, twins = D.signal_game(g, x, j, int(t.seed), signals, tilt) if signals > 1 else (g, (np.arange(len(g.owner)), np.arange(len(g.nodes))))
        file.add(key, sample(D.save(game, twins, path), call, arms, SAMPLING[half] + (100 if "sizes" in key else 0), runs))


def found(half):
    rows = []
    for f in sorted(D.HOME.glob(f"runs-{half}-*.jsonl")):
        for key, arms in P.Lines(f).items():
            game, call, k, tilt = key.split("|")
            for arm, v in arms.items():
                v = np.array(v)
                total = v[:, :, 1] + v[:, :, 2]
                for look, T in enumerate(LOOKS):
                    rows.append(dict(id=game, call=call, signals=int(k), dial=float(tilt), arm=arm.split(":")[0], T=T, runs=len(v), nodes=v[:, look, 0].mean(), nash_conv=total[:, look].mean(), sd=total[:, look].std(ddof=1), best1=v[:, look, 1].mean(),
                                     best2=v[:, look, 2].mean(), weight=v[:, look, 3].mean()))
    d = pd.DataFrame(rows).sort_values(["id", "call", "signals", "dial", "arm", "T"])
    d.to_csv(OUT / f"th53-found-{half}.csv.gz", index=False, lineterminator="\n", float_format="%.8g", compression=dict(method="gzip", mtime=0))
    print(len(d), "rows")


if __name__ == "__main__":
    dict(names=names, run=run, found=found)[sys.argv[1]](*sys.argv[2:])
