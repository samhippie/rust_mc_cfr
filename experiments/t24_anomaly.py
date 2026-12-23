"""Topic 24, experiment 1: why signal:seed=48 with both hinted leaves the proportional line near eps = 1e-8

    python experiments/t24_anomaly.py scaled    the lab's five scaled copies (payoffs x 1 + k 1e-10)      -> results/t24-scaled.csv.gz
    python experiments/t24_anomaly.py ties      my solver in double and quadruple precision, with exact ties and with ties
                                                broken by 1e-13 (NOISE seeds 1, 2)                        -> results/t24-ties.csv.gz
    python experiments/t24_anomaly.py regular   the three regular dials in the lab, double and quadruple  -> results/t24-regular.csv.gz
    python experiments/t24_anomaly.py drift     two runs with the excursion: the infoset that carries the gain, and what the other
                                                player does behind the action that gains; then the gain once more with one
                                                infoset's drift undone (its strategy taken back from iteration 300) -> results/t24-drift.txt

t24_quad.exe is experiments/t24_quad.cpp. JOBS processes at a time (default 6).
"""
import io
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t24_runs as T  # noqa: E402

ODD = T.DIALS["signal48 both"]
AT = "100,178,316,562,1000,1778,3162,5000"


def pool(work, jobs):
    with ThreadPoolExecutor(T.JOBS) as p:
        return pd.concat(list(p.map(lambda j: work(*j), jobs)), ignore_index=True)


def solve(t, tree, steps=5000, at=AT, noise=0, dump=None):
    env = {**os.environ, "NOISE": f"{noise}:1e-13"} if noise else {k: v for k, v in os.environ.items() if k != "NOISE"}
    args = [T.QUAD, "run", t, str(tree), str(steps), at] + ([str(dump)] if dump else [])
    r = subprocess.run(args, capture_output=True, text=True, env=env, creationflags=T.LOW)
    assert r.returncode == 0, r.stderr
    return pd.read_csv(io.StringIO(r.stdout))


def lab(game):
    r = T.call([T.LAB, "run", "--jobs", 1, "--games", game, "--algos", "pdcfr+", "--est", "full", "--steps", 5000, "--at", AT])
    return pd.read_csv(io.StringIO(r), comment="#")[["steps", "nash_conv", "nash_conv_last"]]


def scaled():
    def work(eps, k):
        return lab(ODD.replace("A", repr(1 - eps) if eps else "1") + (f"+scale:{1 + k * 1e-10!r}" if k else "")).assign(eps=eps, k=k)

    T.save(pool(work, [(e, k) for e in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 0.0) for k in (0, 1, -1, 2, -2)]), "scaled")


def ties():
    trees = {e: T.tree(ODD, e, 0) for e in (1e-7, 1e-8, 1e-9)}
    T.save(pool(lambda t, e, z: solve(t, trees[e], noise=z).assign(precision=t, eps=e, noise=z),
                [(t, e, z) for t in "qd" for e in trees for z in (0, 1, 2)]), "ties")


def regular():
    names = [(b, e) for b in list(T.DIALS)[:3] for e in (1e-5, 1e-6, 1e-7, 1e-8)]
    trees = {(b, e): T.tree(T.DIALS[b], e, 0) for b, e in names}

    def work(t, b, e):
        if t == "lab":
            d = lab(f"file:{trees[b, e]}")
            return pd.concat([d.rename(columns={"steps": "step", c: "nash"})[["step", "nash"]].assign(which=w)
                              for w, c in (("avg", "nash_conv"), ("last", "nash_conv_last"))]).assign(precision=t, base=b, eps=e)
        return solve(t, trees[b, e])[["step", "which", "nash"]].assign(precision=t, base=b, eps=e)

    T.save(pool(work, [(t, b, e) for t in ("q", "d", "lab") for b, e in names]), "regular")


class Walk:
    """The tree with Python lists: gains per infoset against a strategy, best play below"""

    def __init__(self, path, eps):
        b, at, nodes, self.who, _ = T.load(path)
        n = len(nodes)
        ne = int(nodes["e"].sum())
        self.child = np.frombuffer(b, "<u4", ne, at + 17 * n).astype(int)
        self.chance = np.frombuffer(b, "<f8", ne, at + 17 * n + 4 * ne)
        self.kind, self.edges, self.info, self.value = nodes["k"].astype(int), nodes["e"].astype(int), nodes["i"].astype(int), nodes["v"]
        self.first = np.r_[0, np.cumsum(self.edges)[:-1]]
        self.count = np.zeros(len(self.who), int)
        d = self.kind >= 2
        self.count[self.info[d]] = self.edges[d]
        self.at = np.r_[0, np.cumsum(self.count)[:-1]]
        self.wrong, self.depth, self.parent, order = np.zeros(n, bool), np.zeros(n, int), np.full(n, -1), [0]
        for i in order:
            for j in range(self.edges[i]):
                c = self.child[self.first[i] + j]
                self.wrong[c] = self.wrong[i] or (self.kind[i] == 1 and self.chance[self.first[i] + j] < 1e-3)
                self.depth[c], self.parent[c] = self.depth[i] + 1, i
                order.append(c)
        self.order = order

    def gains(self, s, p):
        """Per infoset of P: own reach x (best action's value - the played mix's), P best-responding below"""
        n = len(self.kind)
        cf, own = np.ones(n), np.ones(n)
        for i in self.order:
            for j in range(self.edges[i]):
                e = self.first[i] + j
                w = self.chance[e] if self.kind[i] == 1 else s[self.at[self.info[i]] + j]
                mine = self.kind[i] == 2 + p
                cf[self.child[e]] = cf[i] * (1 if mine else w)
                own[self.child[e]] = own[i] * (w if mine else 1)
        v, tot, pick, gain = np.zeros(n), np.zeros(len(s)), np.zeros(len(self.who), int), np.zeros(len(self.who))
        order = np.array(self.order)
        for depth in range(self.depth.max(), -1, -1):
            level = order[self.depth[order] == depth]
            mine = [i for i in level if self.kind[i] == 2 + p]
            for i in mine:
                for j in range(self.edges[i]):
                    tot[self.at[self.info[i]] + j] += v[self.child[self.first[i] + j]]
            for i in mine:
                q = self.info[i]
                a = slice(self.at[q], self.at[q] + self.count[q])
                pick[q] = int(np.argmax(tot[a]))
                gain[q] = own[i] * (tot[a].max() - s[a] @ tot[a])
            for i in level:
                f = self.first[i]
                if self.kind[i] == 0:
                    v[i] = cf[i] * self.value[i] * (1 if p == 0 else -1)
                elif self.kind[i] == 2 + p:
                    v[i] = v[self.child[f + pick[self.info[i]]]]
                else:
                    v[i] = v[self.child[f:f + self.edges[i]]].sum()
        return gain, pick, cf


def drift():
    lines = []

    def say(x):
        print(x, flush=True)
        lines.append(x)

    for eps, noise in ((1e-8, 0), (1e-7, 1)):
        path = T.tree(ODD, eps, 0)
        marks = (300, 1000, 1778, 2371, 3162, 5000)
        dumps = {k: T.HOME / f"drift_{eps:g}_{noise}_{k}.bin" for k in marks}
        with ThreadPoolExecutor(T.JOBS) as p:
            runs = list(p.map(lambda k: solve("d", path, k, str(k), noise, dumps[k]), marks))
        g = Walk(path, eps)
        n = int(g.count.sum())
        s = {k: np.fromfile(dumps[k])[n:] for k in marks}  # the last iterate
        nash = {k: float(r[r.which == "last"].nash.iloc[0]) for k, r in zip(marks, runs)}
        say(f"eps {eps:g}, double, noise {noise}: NashConv of the last iterate " + ", ".join(f"{k}: {v:.2e}" for k, v in nash.items()))
        top = max(marks, key=lambda k: nash[k])
        both = [g.gains(s[top], p) for p in (0, 1)]
        p = int(np.argmax([x[0].max() for x in both]))
        gain, pick, cf = both[p]
        q = int(np.argmax(gain))
        a = slice(g.at[q], g.at[q] + g.count[q])
        say(f"  at {top}: player {p + 1}'s infoset {q} carries {gain[q] / nash[top]:.1%} of it; it plays {s[top][a].round(6).tolist()} and gains with action {pick[q]}")
        start = [g.child[g.first[i] + pick[q]] for i in range(len(g.kind)) if g.kind[i] == 2 + p and g.info[i] == q and not g.wrong[i]]
        seen, below = list(start), set()
        for i in seen:
            seen += g.child[g.first[i]:g.first[i] + g.edges[i]].tolist()
            if g.kind[i] == 3 - p:
                below.add(int(g.info[i]))
        say(f"  below that action after right hints: {len(below)} infosets of player {2 - p}")
        nodes = {}
        for i in range(len(g.kind)):
            if g.kind[i] == 3 - p and g.info[i] in below:
                nodes.setdefault(int(g.info[i]), []).append(i)
        _, _, other = both[1 - p]  # reach by chance and the player who gains
        moved = []
        for j in sorted(below):
            b = slice(g.at[j], g.at[j] + g.count[j])
            x = np.array([s[k][b] for k in marks])
            if np.abs(x - x[0]).max() > 1e-5:
                moved.append(j)
                right = sum(other[i] for i in nodes[j] if not g.wrong[i])
                wrong = sum(other[i] for i in nodes[j] if g.wrong[i])
                say(f"    infoset {j} (reach with right hints {right:.1e}, wrong {wrong:.1e}) plays at " + "; ".join(f"{k}: {np.array2string(v, precision=6, suppress_small=False)}" for k, v in zip(marks, x)))
        say(f"  player {p + 1}'s gain at {q}, and with one infoset taken back to iteration {marks[0]}:")
        for k in marks[1:]:
            cells = [f"as played {g.gains(s[k], p)[0][q]:.2e}"]
            for j in moved:
                x = s[k].copy()
                b = slice(g.at[j], g.at[j] + g.count[j])
                x[b] = s[marks[0]][b]
                cells.append(f"{j}: {g.gains(x, p)[0][q]:.2e}")
            say(f"    {k}: " + ", ".join(cells))
        for f in dumps.values():
            f.unlink()
    (T.ROOT / "results" / "t24-drift.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"scaled": scaled, "ties": ties, "regular": regular, "drift": drift}[stage]()
