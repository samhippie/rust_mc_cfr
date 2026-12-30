"""Topic T53, trials of the leaning rule on games that don't count (seeds 1,039,010 on). Prints lean over the better of apart and joined, by length and by dial.

    python experiments/th53_trial.py CALL LOOKS RUNS GAMES ARM ...          GAMES: a:b:c, every c-th from a to b
"""
import subprocess
import sys
import time

import numpy as np

import th53_games as D
import th_games as G

EXE = str(D.HOME / "bin/sampler.exe")


def sample(path, call, arms, looks, seed, runs):
    """{arm: runs x looks x (nodes, best answer of player 1, of player 2, weight)}"""
    out = subprocess.run([EXE, str(path), f"{path}.map", call, ",".join(arms), ",".join(map(str, looks)), str(seed), str(runs)], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    rows = [x.split() for x in out.stdout.splitlines()]
    v = np.array([x[3:] for x in rows], float).reshape(len(arms), runs, len(looks), 4)
    return dict(zip(arms, v))


if __name__ == "__main__":
    call, looks, runs = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
    a, b, c = map(int, sys.argv[4].split(":"))
    arms = ["apart", "joined", *sys.argv[5:]]
    res, w, spent = [], [], 0
    for j in range(a, b, c):
        seed = D.SEED["trial"] + j
        g = D.base(j, seed)
        while not 60 <= len(g.nodes) <= 600:
            seed += D.STEP
            g = D.base(j, seed)
        x = G.solve(g, inner=True)
        for tilt in D.DIALS:
            full, twins = D.signal_game(g, x, j, seed, D.SIGNALS, tilt)
            path = D.save(full, twins, D.HOME / f"trees/trial-{call}.tree")
            begun = time.time()
            r = sample(path, call, arms, looks, 1, runs)
            spent += time.time() - begun
            res.append([(r[z][:, :, 1] + r[z][:, :, 2]).mean(0) for z in arms])
            w.append([r[z][:, :, 3].mean(0) for z in arms])
        if len(arms) < 7: print(j, seed, g.name, len(g.nodes), D.plan(j)[1:], f"nodes a run {r['apart'][:, -1, 0].mean():.2g}, {spent:.1f} s; joined/apart", *[" ".join(f"{v:.2f}" for v in e[1] / e[0]) + ";" for e in res[-4:]], flush=True)
    e = np.array(res).reshape(-1, len(D.DIALS), len(arms), len(looks))                       # game, dial, arm, look
    np.save(D.HOME / f"trial-{call}.npy", e)
    if e.shape[2] > 6:
        for arm, v in zip(arms, np.moveaxis(e, 2, 0)):
            q = np.log(v / e[:, :, :2].min(2))
            print(f"{arm:44} " + "   ".join(" ".join(f"{np.exp(x):.2f}" for x in q[:, t].mean(0)) for t in range(4)) + "   all " + " ".join(f"{np.exp(x):.2f}" for x in q.mean((0, 1))) + "   worst " + " ".join(f"{np.exp(x):.1f}" for x in q.max((0, 1))))
        sys.exit()
    w = np.array(w).reshape(e.shape)
    q = np.log(e / e[:, :, :2].min(2, keepdims=True))
    for z, arm in enumerate(arms):
        m = q[:, :, z].mean(1)
        se = m.std(0, ddof=1) / np.sqrt(len(m))
        print(f"{arm:28} over the better one, by length: " + "  ".join(f"{np.exp(v):.2f} ({np.exp(v - 2.1 * s):.2f}-{np.exp(v + 2.1 * s):.2f})" for v, s in zip(m.mean(0), se)))
        for t, tilt in enumerate(D.DIALS):
            print(f"      dial {tilt:4}: " + "  ".join(f"{np.exp(q[:, t, z, l].mean()):.2f} worst {np.exp(q[:, t, z, l].max()):.2f} own weight {w[:, t, z, l].mean():.2f}" for l in range(len(looks))))
