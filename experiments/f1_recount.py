"""Follow-up F1, second count: T1 and T2 with their bands, from the kept policies and the game files alone

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f1_recount.py        compares with results/f1-verdicts.json and f1-scores.csv.gz at the end; writes nothing

Shares no code with f1_learn.py, f1_tables.py, topic 55's scripts or the lab. SCORER. A player's best answer is found on the list of the game's ends: from the player's last decision back to the first, the ends
are added up by the move that leads to them, the best move at each place is kept, and the ends behind every other move are struck out. What is left at the end is the best answer's payoff. No tree is walked.
RARE. numpy's median of the six visit counts. SAFE. From the list of ends, too: no end has the call followed by another move of the caller, and all ends right after it pay the caller at least 0.
BANDS. No random numbers: all 92,378 ways to draw ten games with replacement, each with its chance.
"""
import csv
import ctypes
import gzip
import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 20))
DATA, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab"), Path(__file__).resolve().parents[1] / "results"
A, PLAYED = 3, 49_880


class Ends:
    def __init__(self, seed):
        g = json.loads((DATA / f"t55/games/signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json").read_text())
        self.n, self.p, self.pay = len(g["player"]), np.array(g["chance"]), np.array(g["value"])
        self.slots = self.n * A
        long = max(len(w) for two in g["own"] for w in two)
        self.path = np.full((2, len(self.p), long), self.slots)             # slot by seat, end and number of the own move; `slots` where there is none
        for e, two in enumerate(g["own"]):
            for s in (0, 1):
                self.path[s, e, :len(two[s])] = two[s]
        self.legal = np.zeros((self.n, A), bool)
        for i, kinds in enumerate(g["legal"]):
            self.legal[i, kinds] = True
        self.safe = np.zeros(self.n, bool)
        lead_on, worst = np.zeros(self.slots + 1, bool), np.full(self.slots + 1, math.inf)
        for s in (0, 1):
            m = self.path[s]
            after = np.concatenate([m[:, 1:], np.full((len(m), 1), self.slots)], 1)
            lead_on[m[(m < self.slots) & (after < self.slots)]] = True
            last = (m < self.slots) & (after == self.slots)
            np.minimum.at(worst, m[last], np.broadcast_to(((1 - 2 * s) * self.pay)[:, None], m.shape)[last])
        call = np.arange(self.n) * A + 1
        self.safe = self.legal[:, 0] & ~lead_on[call] & (worst[call] >= 0) & np.isfinite(worst[call])

    def chances(self, q):
        """By seat, how likely its own moves are to lead to each end"""
        return np.append(q.ravel(), 1.0)[self.path].prod(2)

    def error(self, q):
        own, total = self.chances(q), 0.0
        for s in (0, 1):
            left = (1 - 2 * s) * self.pay * self.p * own[1 - s]
            for k in reversed(range(self.path.shape[2])):
                m = self.path[s, :, k]
                here = m < self.slots
                if here.any():
                    worth = np.bincount(m[here], left[here], self.slots)
                    met = np.bincount(m[here], minlength=self.slots) > 0
                    best = np.where(met, worth, -np.inf).reshape(self.n, A).argmax(1)
                    left[here & (best[np.minimum(m, self.slots - 1) // A] != m % A)] = 0
            total += left.sum()
        return total / (self.pay.max() - self.pay.min())

    def visits(self, q):
        w = np.broadcast_to((self.p * self.chances(q).prod(0))[None, :, None], self.path.shape)
        return PLAYED * np.bincount((self.path // A).ravel(), w.ravel(), self.n + 1)[:self.n]


def kept(stem, n):
    m = json.loads(Path(f"{stem}.json").read_text())
    x = np.fromfile(f"{stem}.f64").reshape(len(m["index"]), n, A)
    return {tuple(k): q for k, q in zip(m["index"], x)}


def ways(n=10):
    rows, chance = [], []
    for c in itertools.combinations_with_replacement(range(n), n):
        k = Counter(c)
        rows.append([k[i] / n for i in range(n)])
        chance.append(math.factorial(n) / math.prod(map(math.factorial, k.values())) / n ** n)
    assert abs(sum(chance) - 1) < 1e-9
    return np.array(rows), np.array(chance)


def band(x, rows, chance):
    v = rows @ np.asarray(x)
    o = np.argsort(v)
    c = np.cumsum(chance[o])
    return tuple(math.exp(v[o][np.searchsorted(c, q)]) for q in (0.05, 0.95))


def main():
    began = time.time()
    seeds = [int(r["seed"]) for r in csv.DictReader(open(RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    names = dict(net="last", avg="own", begun="reach")
    err, exact, folds = {}, {}, {}
    for s in seeds:
        g = Ends(s)
        right = np.fromfile(DATA / f"t55/exact/{s}.f64").reshape(g.n, A)
        for kind, folder in (("table", "f1/parts"), ("network", "t55/parts")):
            for a in "abc":
                q = kept(DATA / folder / f"{s}-{a}", g.n)
                if kind == "table":
                    q |= kept(DATA / folder / f"{s}-{a}-begun", g.n)
                    assert all(np.abs(q["begun", r, 100] - q["net", r, 100]).max() < 1e-6 for r in (1, 2))      # the average begins as the policy
                for who, name in names.items():
                    if (who, 1, 1000) not in q:
                        continue
                    seen = {(r, t): g.visits(q[who, r, t]) for r in (1, 2) for t in range(200 if who == "avg" else 100, 1001, 100)}
                    rare = np.median([seen[r, t] for r in (1, 2) for t in (800, 900, 1000)], 0) < 1
                    for r in (1, 2):
                        for t in {t for w, u, t in q if w == who and u == r}:
                            if t in (960, 980) or t % 100 == 0:
                                err[kind, a, name, s, r, t] = g.error(q[who, r, t])
                                if t % 100 == 0:
                                    exact[kind, a, name, s, r, t] = g.error(np.where(rare[:, None], right, q[who, r, t]))
                        few = np.exp(np.mean([np.log(np.maximum(seen[r, t], 1e-9)) for t in range(300, 1001, 100)], 0)) < 0.1
                        for low in (True, False):
                            x = q[who, r, 1000][g.safe & (few == low), 0]
                            c = folds.setdefault((kind, a, name, low), [0.0, 0])
                            c[0] += x.sum()
                            c[1] += len(x)
    print(f"{len(err)} policies scored ({time.time() - began:.0f} s)")
    rows, chance = ways()

    def logs(kind, a, who, runs=(1, 2)):
        return np.array([np.mean([math.log(np.mean([err[kind, a, who, s, r, t] for t in (960, 980, 1000)])) for r in runs]) for s in seeds])

    def holes(kind, a, who, t=1000, runs=(1, 2)):
        return np.array([np.mean([math.log(err[kind, a, who, s, r, t] / exact[kind, a, who, s, r, t]) for r in runs]) for s in seeds])
    word1 = lambda v, low, high: "holds" if v <= 0.8 and high < 1 else "against" if v >= 1 and low > 0.8 else "between"     # noqa: E731
    word2 = lambda v, low, high: "networks" if v <= 1.2 else "tables" if v >= 1.5 else "between"                             # noqa: E731
    mine = {}
    for who in names.values():
        for name, x, word in ((f"T1 {who}", logs("table", "b", who) - logs("table", "a", who), word1), (f"T2 {who}", holes("table", "a", who), word2)):
            two = band(x, rows, chance)
            mine[name] = (v := math.exp(x.mean())), two, word(v, *two)
    # only now the stored numbers are opened
    said, ok = json.loads((RESULTS / "f1-verdicts.json").read_text()), []
    for name, (v, two, word) in mine.items():
        x = said[name[:2]] if name.endswith("last") else said["others"][name]
        ok.append(abs(v / x["value"] - 1) < 1e-9 and max(abs(math.log(p / q)) for p, q in zip(two, x["band"])) < 0.03 and word == x["verdict"])
        print(f"{name:9} {v:.4f} ({two[0]:.3f} to {two[1]:.3f}), {word}; stored {x['value']:.4f} ({x['band'][0]:.3f} to {x['band'][1]:.3f}), {x['verdict']}: {'agrees' if ok[-1] else 'DIFFERS'}")
    x1, x2 = logs("table", "b", "last") - logs("table", "a", "last"), holes("table", "a", "last")
    m = [np.mean([np.mean([err["table", a, "last", s, r, t] for t in (960, 980, 1000)]) for s in seeds for r in (1, 2)]) for a in "ba"]
    ok.append(abs(m[0] / m[1] / said["T1"]["means"][0] - 1) < 1e-9)
    print(f"T1 as a ratio of mean errors {m[0] / m[1]:.4f}: {'agrees' if ok[-1] else 'DIFFERS'}")
    for n, x in (("T1", x1), ("T2", x2)):
        ok.append(all(abs(math.exp(np.delete(x, k).mean()) / said["less"][n][str(s)] - 1) < 1e-9 for k, s in enumerate(seeds)))
    for r in (1, 2):
        ok.append(abs(math.exp((logs("table", "b", "last", (r,)) - logs("table", "a", "last", (r,))).mean()) / said["seeds"]["T1"][str(r)] - 1) < 1e-9)
        ok.append(abs(math.exp(holes("table", "a", "last", 1000, (r,)).mean()) / said["seeds"]["T2"][str(r)] - 1) < 1e-9)
    print(f"one game left out, and the seeds apart: {'agree' if all(ok[-6:]) else 'DIFFER'}")
    for k, v in said["factors"].items():
        kind, a = k.split()
        ok.append(all(abs(math.exp(holes(kind, a, "last", t).mean()) / f - 1) < 1e-9 for t, f in zip(range(100, 1001, 100), v)))
        ok.append(abs(math.exp(logs(kind, a, "last").mean()) / said["stage"][k] - 1) < 1e-9)
    print(f"hole factors after every 100th pass and last stages, six arms: {'agree' if all(ok[-12:]) else 'DIFFER'}")
    worst, count = 0.0, 0
    for r in csv.DictReader(gzip.open(RESULTS / "f1-scores.csv.gz", "rt")):
        k = r["kind"], r["arm"], r["who"], int(r["game"]), int(r["seed"]), int(r["t"])
        if k in err:
            count += 1
            worst = max(worst, abs(err[k] / float(r["as_is"]) - 1), abs(exact[k] / float(r["exact"]) - 1) if k in exact else 0)
    ok.append(count == len(err) and worst < 1e-9)
    print(f"{count} stored errors: off by at most {worst:.0e}")
    by = {(r["kind"], r["arm"], r["who"]): r for r in csv.DictReader(open(RESULTS / "f1-by-pass.csv")) if r["t"] == "1000"}
    far = max(abs(c[0] / c[1] - float(by[k[:3]]["fold_late_under_0_1" if k[3] else "fold_late_from_0_1"])) for k, c in folds.items())
    ok.append(far < 1e-12 and all(c[1] == int(by[k[:3]]["places_late_under_0_1" if k[3] else "places_late_from_0_1"]) for k, c in folds.items()))
    c = [folds["network", "a", "last", low] for low in (True, False)]
    print(f"folded hands that can't lose after pass 1,000, all arms and policies: off by at most {far:.0e}. Networks, arm a: {100 * c[0][0] / c[0][1]:.1f}% under 0.1 visits, {100 * c[1][0] / c[1][1]:.2f}% from 0.1 on (the synthesis: 11.8% and 0.1%)")
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} comparisons agree; {time.process_time():.0f} core-seconds")
    (DATA / "f1/cpu" / f"{int(began)}-recount.json").write_text(json.dumps(dict(what="recount", wall=time.time() - began, cpu=time.process_time())))
    return all(ok)


if __name__ == "__main__":
    sys.exit(not main())
