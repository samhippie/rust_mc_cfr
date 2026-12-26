"""Follow-up F4: everything the page rests on, counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f4_recount.py          prints what agrees and what doesn't, writes results/f4-recount.md

The scorer is topic 64's second one (t64_recount.Poker): it plays poker from the rules, in arrays over the three cards, and uses the game file only to know which row of a policy is which place. `Walk` adds what both
players' own play brings at each place: what each move is worth, how often the place is met, and the games in which calling is right. Nothing here comes from f4_verdict.py, f4_beside.py or dropped_moves.py.
"""

import csv
import itertools
import json
import math
import sys

sys.dont_write_bytecode = True
import f4_core as C

C.settle()
import numpy as np
import t64_recount as R2

F, K, B = R2.F, R2.K, R2.B
report, bad = [], 0
N = 2_000
RATE = {"slow": 0.001, "table": 0.003333, "t2": 0.006667, "t4": 0.013333, "t8": 0.026667, "net": 0.001, "n2": 0.002}


def say(ok, text):
    global bad
    bad += not ok
    report.append(f"- {'agrees' if ok else '**DIFFERS**'}: {text}")
    print(("ok   " if ok else "FAIL ") + text, flush=True)


class Walk(R2.Poker):
    def walk(self, q, hero):
        """Fills in, for the places of player `hero`: worth of each move (range 2), visits a pass, and visits in which calling a bet that ends the game is no loss"""
        R, top = self.R, 1 + self.b1 + self.b2
        ways = {"": (K, B), "k": (K, B), "b": (F, K), "kb": (F, K)}
        beats = (self.wins >= 0).astype(float)

        def second(first, moves, pot, w, mine):
            if moves in ("kk", "bk", "kbk"):
                return (pot + (self.b2 if "b" in moves else 0)) * np.einsum("abk,bk->ak", self.wins, w)
            at, turn, total = self.rows[first, moves], len(moves) % 2, 0.0
            p = q[at]
            if turn == hero:
                self.met[at] = N / R * mine * w.sum(0)
                if "b" in moves:
                    self.right[at] = N / R * mine * np.einsum("abk,bk->ak", beats, w)
            for a in ways[moves]:
                if turn == hero:
                    x = np.broadcast_to(-pot * w.sum(0), (R, R)) if a == F else second(first, moves + "kb"[a == B], pot, w, mine * p[:, :, a])
                    with np.errstate(all="ignore"):
                        self.worth[at, a] = x / w.sum(0) / top
                    total = total + p[:, :, a] * x
                else:
                    x = w * p[:, :, a]
                    total = total + (np.broadcast_to(pot * x.sum(0), (R, R)) if a == F else second(first, moves + "kb"[a == B], pot, x, mine))
            return total

        def first(moves, w, mine):
            if moves in ("kk", "bk", "kbk"):
                return second(moves, "", 1 + (self.b1 if "b" in moves else 0), np.repeat(w[:, None], R, 1) / R, np.repeat(mine[:, None], R, 1)).sum(1)
            at, turn, total = self.rows[moves, None], len(moves) % 2, 0.0
            p = q[at]
            if turn == hero:
                self.met[at] = N / R * mine * w.sum()
            for a in ways[moves]:
                if turn == hero:
                    x = np.full(R, -w.sum()) if a == F else first(moves + "kb"[a == B], w, mine * p[:, a])
                    self.worth[at, a] = x / w.sum() / top
                    total = total + p[:, a] * x
                else:
                    x = w * p[:, a]
                    total = total + (np.full(R, x.sum()) if a == F else first(moves + "kb"[a == B], x, mine))
            return total

        return first("", np.full(R, 1 / R), np.ones(R)).mean()

    def look(self, q):
        self.worth, self.met, self.right = np.full((self.n, 3), np.nan), np.zeros(self.n), np.zeros(self.n)
        both = self.walk(q, 0) + self.walk(q, 1)
        assert abs(both) < 1e-12                                            # what one wins the other loses
        return self.worth, self.met, self.right


def geo(x):
    x = list(x)
    return math.exp(math.fsum(map(math.log, x)) / len(x))


def main():
    v, beside = json.loads((C.RESULTS / "f4-verdict.json").read_text()), json.loads((C.RESULTS / "f4-beside.json").read_text())
    stored = {(r["arm"], r["bets"], float(r["pull"]), r["who"], int(r["seed"]), int(r["t"])): float(r["error"]) for r in csv.DictReader(open(C.RESULTS / "f4-scores.csv"))}
    arms = [a for a in RATE if C.stem(a, "1-1", 0.1).with_suffix(".csv").exists()]
    say(sorted(arms) == sorted(v["arms"]), f"arms with runs: {', '.join(arms)}")
    run, soft, off, wrong, count, slide, calls, drops, visits_off = {}, {}, 0.0, [], 0, {}, {}, {}, 0
    for b in C.BETS:
        g = Walk("thin", b)
        exact = np.fromfile(C.T64.HOME / "exact" / f"thin_{b.replace('-', '_')}.f64", "<f8").reshape(g.n, 3)
        folds = np.concatenate([a.ravel() for key, a in g.rows.items() if (key[0] if key[1] is None else key[1]) in ("b", "kb")])
        ends = np.concatenate([a.ravel() for key, a in g.rows.items() if key[1] in ("b", "kb")])
        fold, end = np.zeros(g.n, bool), np.zeros(g.n, bool)
        fold[folds], end[ends] = True, True
        for arm, a in itertools.product(arms, C.PULLS):
            stem = C.stem(arm, b, a)
            d = json.loads(stem.with_suffix(".json").read_text())
            o, q = d["settings"], np.fromfile(f"{stem}.f64", "<f8").reshape(len(d["index"]), g.n, 3)
            want = dict(kind="net" if arm in ("net", "n2") else "table", rate=RATE[arm], end=0.1, alpha=a, alpha_end=a, share=0.05, share_end=0.05, games=N, every=100, clip=0.2, norm=1.0, noise=1, width=64, ref="own", fall=0, odd=0.0, last_copy=0,
                        double=0, avg=0.99, avg_from=200, scale="each", value="shared", layers="shared", noisy="all", touch=1)
            if any(o[k] != w for k, w in want.items()) or d["passes"] != 1000:
                wrong.append(stem.name)
            at = {(who, s, t): i for i, (who, s, t) in enumerate(d["index"])}
            for (who, s, t), i in at.items():
                if arm in ("t2", "t4", "t8", "n2") or t in (960, 980, 1000):
                    off, count = max(off, abs(g.error(q[i]) - stored[arm, b, a, who, s, t])), count + 1
            for s in (1, 2):
                stage = [q[at["net", s, t]] for t in (960, 980, 1000)]
                run[arm, b, a, s] = math.fsum(g.error(x) for x in stage) / 3
                soft[arm, b, a, s] = math.fsum(g.error(q[at["avg", s, t]]) for t in (960, 980, 1000)) / 3
                old = q[at["net", s, 400]]
                back = [np.where((fold & (x[:, F] > old[:, F]))[:, None], old, x) for x in stage]
                slide.setdefault((arm, a), []).append(math.fsum(map(g.error, back)) / 3)
                slide[arm, b, a, s] = slide[arm, a][-1]
                looks = {t: g.look(q[at["net", s, t]]) for t in sorted(t for w, x, t in at if (w, x) == ("net", s))}
                least = np.min([right for t, (_, _, right) in looks.items() if t >= 200], 0)
                met = np.median([m for t, (_, m, _) in looks.items() if t >= 200], 0)
                had = np.max([q[at["net", s, t]][:, K] for t in looks if t <= 500], 0)
                c, now = exact[:, K], q[at["net", s, 1000]][:, K]
                for key, cut, groups in (("lost_calls", 2, ((0, 1), (1, 3), (3, 1e9))), ("lost_calls_share", 2 * N / 49_880, ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, 1e9)))):
                    m = end & (met >= cut) & (c > 0.75) & (c < 0.97) & (had > 0.9 * c)
                    n = calls.setdefault((key, arm, a), np.zeros((len(groups), 2), int))
                    for i, (lo, hi) in enumerate(groups):
                        x = m & (least >= lo) & (least < hi)
                        n[i] += [(now[x] < 0.5 * c[x]).sum(), x.sum()]
                worth, m, _ = looks[1000]
                w = np.nan_to_num(worth, nan=-9.0)
                order = np.sort(w, 1)
                lead = order[:, 2] - order[:, 1]
                x = (m >= 10) & (lead >= 0.1)
                drops.setdefault((arm, a), []).append([int((x & (q[at["net", s, 1000]][np.arange(g.n), w.argmax(1)] < 1e-3)).sum()), int(x.sum()), int((m >= 10).sum())])
    say(not wrong, f"settings of all {6 * len(arms)} parts" + (f"; not {wrong}" if wrong else ""))
    say(off < 1e-12, f"{count:,} policies scored again (all of F4's, topic 64's at the last three passes): off by at most {off:.0e}")

    # the plan's table and amendment 11, from my own numbers, arm after arm
    cell = {k[:3]: geo(run[(*k[:3], s)] for s in (1, 2)) for k in run}

    def lead(have, c=cell):
        by, edge = {}, 0
        for b in C.BETS:
            tables = {(x, a): c[x, b, a] for x in have if x not in ("net", "n2") for a in C.PULLS}
            by[b] = min(c[x, b, a] for x in have if x in ("net", "n2") for a in C.PULLS) / min(tables.values())
            edge += min(tables, key=tables.get)[0] == "t4"
        return geo(by.values()), by, edge

    have, way = ["net", "slow", "table", "t2", "t4"], []
    while True:
        x, by, edge = lead(have)
        way.append(x)
        if x >= 1:
            result = "withdrawn"
        elif x <= 0.67:
            if edge >= 2 and "t8" not in have:
                have.append("t8")
                continue
            result = "stands"
        elif "n2" not in have:
            have.append("n2")
            continue
        else:
            result = "size only"
        break
    say(sorted(have) == sorted(arms) and result == v["result"] and len(way) == len(v["steps"]) and all(abs(x / d["ratio"] - 1) < 1e-9 for x, d in zip(way, v["steps"])),
        f"the way through the steps: {' > '.join(f'{x:.3f}' for x in way)}: {result}; by bets {', '.join(f'{x:.2f}' for x in by.values())}")
    say(abs(lead(have, {k[:3]: geo(soft[(*k[:3], s)] for s in (1, 2)) for k in soft})[0] / v["averaged"]["ratio"] - 1) < 1e-9, f"averaged weights: {v['averaged']['ratio']:.3f}")
    rng, ln = np.random.default_rng(1), []
    for _ in range(4000):
        c = {k: math.sqrt(math.prod(run[(*k, s)] for s in rng.integers(1, 3, 2))) for k in cell}
        by = lead(have, c)[1]
        ln.append(geo(by[C.BETS[i]] for i in rng.integers(3, size=3)))
    mine = np.quantile(ln, (0.05, 0.95))
    say(all(abs(x / y - 1) < 0.03 for x, y in zip(mine, v["band"])), f"the band, drawn again in another way: {mine[0]:.2f} to {mine[1]:.2f}, there {v['band'][0]:.2f} to {v['band'][1]:.2f}")
    x = max(abs(np.mean(slide[arm, a]) - beside["slide"][f"thin {arm} {a}"][2]) for arm in arms for a in C.PULLS)
    undone = {k: geo(slide[(*k, s)] for s in (1, 2)) for k in cell}
    one = lead(have, {k: undone[k] if k[0] not in ("net", "n2") else cell[k] for k in cell})[0]
    say(x < 1e-12 and abs(one / beside["ratios"]["slide undone in the table"]["all settings"] - 1) < 1e-9, f"slide undone: errors off by at most {x:.0e}; the ratio with it undone in the table {one:.3f}")
    for key, text in (("lost_calls", "lost calls, met twice a pass"), ("lost_calls_share", "lost calls, met in one of 24,940 games")):
        mine = {(arm, a): n for (k, arm, a), n in calls.items() if k == key}
        differ = {k: n.tolist() for k, n in mine.items() if n.tolist() != [y[:2] for y in beside[key][f"thin {k[0]} {k[1]}"].values()]}
        say(not differ, f"{text}: " + "; ".join(f"{arm} {a}: {n[:, 0].sum()} of {n[:, 1].sum()}" for (arm, a), n in mine.items()) + (f"; NOT {differ}" if differ else ""))
    differ = {k: (np.mean(n, 0).tolist(), beside["dropped"][f"thin {k[0]} {k[1]}"]["1000"]) for k, n in drops.items() if np.abs(np.mean(n, 0) - beside["dropped"][f"thin {k[0]} {k[1]}"]["1000"]).max() > 1e-9}
    say(not differ, "dropped moves a run at pass 1,000: " + "; ".join(f"{arm} {a}: {np.mean(n, 0)[0]:.1f}" for (arm, a), n in drops.items()) + (f"; NOT {differ}" if differ else ""))
    text = f"Recount of follow-up F4 (`f4_recount.py`): {len(report) - bad} of {len(report)} agree.\n\n" + "\n".join(report) + "\n"
    (C.RESULTS / "f4-recount.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(report) - bad} of {len(report)} agree")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    meter = C.Meter("recount")
    with C.turn(120):
        main()
    sys.exit(bad > 0)
