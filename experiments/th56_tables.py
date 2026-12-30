"""T56, trial of the theory: 2x2 tables whose solution is known. An unseen card of 16 values adds bets that average out (spread BET). Both players play share : 1 - share.
Mean over runs of: truth (error), told, each half doubled, crosswise, over the mean truth. And player 1's lead: root mean squares of told, luck, truth, and how told and luck go together.
    th56_tables.py tables   |  model"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T56")


def table(share, bet, seed=1_119_500):
    path = HOME / "trees" / f"table-{share:g}-{bet:g}-{seed}.tree"
    if not path.exists():
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(16, 2, 2))
        g -= g.mean(0)
        g *= bet / g.std()
        base = 4 * np.outer([1 - share, -share], [1 - share, -share]) / (4 * share * (1 - share))
        G.Game.from_tree(G.Chance([(1 / 16, G.Decision(0, "I", {i: G.Decision(1, "K", {j: G.End(float(base[i, j] + g[k, i, j])) for j in (0, 1)}) for i in (0, 1)})) for k in range(16)])).save(path)
    return path


def tables():
    for bet in (0.0, 3.0):
        for share in (0.5, 0.6, 0.75, 0.9):
            for arm in ("ci+pl", "ci", "today", "two"):
                text = subprocess.run([str(HOME / "bin/run.exe"), str(table(share, bet)), arm, "t800,8000,80000,800000", "1119520", "48", "quick"], check=True, capture_output=True, text=True, creationflags=0x4000).stdout
                rows = np.array([[float(v) for v in x.split()[1:15]] for x in text.splitlines()])
                out = []
                for n in np.unique(rows[:, 2]):
                    r = rows[rows[:, 2] == n]
                    truth, told, half, cross = (r[:, i] + r[:, i + 1] for i in (4, 6, 8, 10))
                    out.append(f"{truth.mean():.1e} {told.mean() / truth.mean():5.2f} {half.mean() / truth.mean():5.2f} {cross.mean() / truth.mean():5.2f}")
                print(f"bets {bet:g} share {share:4} {arm:6}| " + " | ".join(out), flush=True)


def model():
    """The swing alone: player 1's lead D, player 2's lead E, plays that follow the other's lead, own luck each. dD = E / S dt + dL, dE = - D / S dt + dM, S = c sqrt t. Exact steps of 1 with rotation"""
    rng = np.random.default_rng(1_119_510)
    runs, T, c = 4000, 20000, 1.0
    D, E, L, F = (np.zeros(runs) for _ in range(4))
    for t in range(1, T + 1):
        a = 1 / (c * np.sqrt(t))
        l, m, f = rng.normal(size=(3, runs))
        D, E = np.cos(a) * D + np.sin(a) * E + l, np.cos(a) * E - np.sin(a) * D + m
        L += l
        F += f                                                                    # the difference of the two halves: same size, not seen by the learner
        if t in (100, 1000, 20000):
            r = lambda v: np.sqrt((v ** 2).mean() / t)
            print(f"t {t}: root mean squares over root t: told lead {r(D):.3f}, luck {r(L):.3f}, true lead {r(D - L):.3f}, half doubled {r(D + F):.3f}, correlation of told and luck {np.corrcoef(D, L)[0, 1]:.3f}")


if __name__ == "__main__":
    {"tables": tables, "model": model}[sys.argv[1]]()
