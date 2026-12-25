"""Topic 62, looked at afterwards, no line: does this topic's slide fit the five mixes that F1's tables lost?            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t62_f1_look.py          results/t62-f1-look.csv and a table

The five runs are those of follow-ups.md, "Check of F1", point 4 (batch 6): the place whose repair with exact play takes most of the run's error after pass 1,000. Own reader and scorer.
  COMMON hands     the other player's hands against which a call pays less than a fold; DECIDING hands: those against which it pays more. Weighted by how often they come under the run's own play
  d                what a call loses against the common hands, over folding, in payoffs of a range of 2; `gain` the same for the deciding ones
  GUIDE            odds of fold to call (1 - p) / p x e^(d / pull), p exact play's call: where the answer rests while the reference still has the right odds and no deciding hand comes
Exact play is topic 55's stored one (0.0077 of the range from equilibrium; the analysis session's better solution calls 81 to 94% at the same places).
"""

import csv
import glob
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t62_verdict as V                                                     # idle priority, processor 20
import numpy as np

DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
RUNS = [("21115", "a", 1), ("21115", "a", 2), ("63711", "a", 1), ("82793", "c", 1), ("82793", "c", 2)]
PULL, GAMES = {"a": 0.045, "c": 0.1}, 49_880


class Game:
    def __init__(self, seed):
        g = json.load(open(glob.glob(str(DATA / f"t55/games/*seed_{seed}_*.json"))[0]))
        self.n, self.A, self.g = len(g["player"]), g["actions"], g
        self.chance, self.value = np.array(g["chance"]), np.array(g["value"])
        assert self.value.min() == -1 and self.value.max() == 1
        end, deep = self.n * self.A, max(len(o) for w in g["own"] for o in w)
        self.path = np.full((2, len(self.value), deep), end)
        for i, w in enumerate(g["own"]):
            for p in (0, 1):
                self.path[p, i, :len(w[p])] = w[p]
        self.legal = np.zeros((self.n, self.A), bool)
        for i, x in enumerate(g["legal"]):
            self.legal[i, x] = True
        before, depth = g["before"], []
        for b in before:
            depth.append(0 if b < 0 else depth[b // self.A] + 1)
        self.order = sorted(range(self.n), key=lambda i: -depth[i])

    def own(self, q, p):
        return np.append(q.ravel(), 1.0)[self.path[p]].prod(1)

    def best(self, q, p):
        """What player p's best answer to q brings"""
        u = np.zeros(self.n * self.A + 1)
        last = np.array([(w[p] or [self.n * self.A])[-1] for w in self.g["own"]])
        np.add.at(u, last, self.chance * self.own(q, 1 - p) * self.value * (1 - 2 * p))
        for i in self.order:
            if self.g["player"][i] == p:
                b = self.g["before"][i]
                u[b if b >= 0 else -1] += u[i * self.A:(i + 1) * self.A][self.legal[i]].max()
        return u[-1]

    def error(self, q):
        return (self.best(q, 0) + self.best(q, 1)) / 2


def kept(stem, g):
    index = [tuple(x) for x in json.load(open(f"{stem}.json"))["index"]]
    return dict(zip(index, np.fromfile(f"{stem}.f64").reshape(-1, g.n, g.A)))


def hands(g, q, i):
    """At place i: for every way the other side can have come there, how often it comes a pass (without the caller's own choice at i), and what a call pays over a fold"""
    p = g.g["player"][i]
    fold, call = ((g.path[p] == i * g.A + k).any(1) for k in (0, 1))
    assert i * g.A + 1 not in g.g["before"], "the call doesn't end the caller's decisions"
    w = GAMES * g.chance * g.own(q, 0) * g.own(q, 1)
    u = g.value * (1 - 2 * p)
    pays = u[fold]
    assert np.ptp(pays) < 1e-12, "a fold pays different amounts"
    # leaves after a call: divide the caller's own choice out again
    return w[call] / q[i, 1], u[call] - pays[0]


def main():
    rows = []
    for seed, arm, run in RUNS:
        g = Game(seed)
        exact = np.fromfile(DATA / f"t55/exact/{seed}.f64").reshape(-1, g.n, g.A)[-1]
        d = {t: x for (who, s, t), x in kept(DATA / f"f1/parts/{seed}-{arm}", g).items() if who == "net" and s == run}
        q = d[1000]
        e, best = g.error(q), (0, -1)
        for i in np.flatnonzero(np.abs(q - exact).max(1) > 0.3):
            z = q.copy()
            z[i] = exact[i]
            best = max(best, (e - g.error(z), int(i)))
        i = best[1]
        by = {}
        for t, x in sorted(d.items()):
            w, over = hands(g, x, i)
            by[t] = w[over > 0].sum(), w[over < 0].sum(), w[over == 0].sum(), x[i, 1]
        w, over = hands(g, q, i)
        loses, wins = over < 0, over > 0
        cost, gain = -(w[loses] * over[loses]).sum() / w[loses].sum(), (w[wins] * over[wins]).sum() / w[wins].sum()
        late = [t for t in by if t >= 300 and t % 100 == 0]
        p, pull = exact[i, 1], PULL[arm]
        guide = exact[i, 0] / p * math.exp(cost / pull)
        rows.append(dict(game=seed, arm=arm, seed=run, place=i, share_of_error=best[0] / e, moves=int(g.legal[i].sum()), exact_call=p, call=q[i, 1], raise_=q[i, 2], deciding_lowest=min(by[t][0] for t in late), deciding_last=by[1000][0], common_last=by[1000][1], ties_last=by[1000][2], d=cost,
                         gain=gain, pull=pull, d_in_pulls=cost / pull, odds_right=exact[i, 0] / p, guide=guide, odds_found=q[i, 0] / q[i, 1], odds_highest=max(d[t][i, 0] / d[t][i, 1] for t in late)) | {f"call_{t}": by[t][3] for t in range(100, 1001, 100)} | {f"deciding_{t}": by[t][0] for t in range(100, 1001, 100)})
    with open(V.RESULTS / "t62-f1-look.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{x:.6g}" if isinstance(x, float) else x for k, x in r.items()} for r in rows)
    print("\n".join(V.grid(["Run", "Share of the error", "Right call", "Call at 1,000", "Raise", "Deciding hands a pass: lowest, last", "Common hands, ties", "Wrong call costs d", "Right call gains", "Pull", "d in pulls", "Odds right", "Guide", "Found at 1,000", "Highest"],
          [[f"{r['game']} {r['arm']}{r['seed']}", f"{r['share_of_error']:.0%}", f"{r['exact_call']:.2f}", f"{r['call']:.2f}", f"{r['raise_']:.2f} ({r['moves']} moves)", f"{r['deciding_lowest']:.2f}, {r['deciding_last']:.2f}", f"{r['common_last']:.1f}, {r['ties_last']:.1f}", f"{r['d']:.3f}", f"{r['gain']:.3f}", r["pull"],
            f"{r['d_in_pulls']:.2f}", f"{r['odds_right']:.2f}", f"{r['guide']:.2f}", f"{r['odds_found']:.2f}", f"{r['odds_highest']:.2f}"] for r in rows])))
    for r in rows:
        print(r["game"], r["arm"], r["seed"], "call by pass", *(f"{r[f'call_{t}']:.2f}" for t in range(100, 1001, 100)), "| deciding hands", *(f"{r[f'deciding_{t}']:.2f}" for t in range(100, 1001, 100)))


if __name__ == "__main__":
    main()
