"""Topic 62: everything the page rests on, counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t62_recount.py          prints what agrees and what doesn't, writes results/t62-recount.md

Takes nothing from t62_games.py, t62_learn.py or t62_verdict.py. It reads the game files, the policies (.f64), the counts (.i32) and the trainer's own readings (.csv), and plays the game out: for every policy both
players' pure answers are tried on the leaves of one copy, given that it is played. No formula for the error, for exact play or for the dial. Exact play is found by trying: the mix that leaves the
other player indifferent, by bisection on the played-out values. Then the lines again, straight from the plan's words, and the comparison with results/t62-verdicts.json, t62-scores.csv.gz and t62-by-pass.csv.
"""

import ctypes
import gzip
import json
import math
import random
import sys
from pathlib import Path

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 20))
import numpy as np

HOME, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t62"), Path(__file__).resolve().parents[1] / "results"
LAST = [t for t in range(1, 1001) if t % 20 == 0 and t > 500]
report, bad = [], 0


def say(ok, text):
    global bad
    bad += not ok
    report.append(f"- {'agrees' if ok else '**DIFFERS**'}: {text}")
    print(("ok   " if ok else "FAIL ") + text, flush=True)


class Copy:
    """One copy of a game, from its file: which = 0 common, 1 rare"""

    def __init__(self, file, which):
        g = json.loads(Path(file).read_text())
        assert g["player"] == [0, 1, 0, 1]
        places = (2 * which, 2 * which + 1)
        rows = [i for i, own in enumerate(g["own"]) if any(s // 2 in places for o in own for s in o)]
        c = np.array([g["chance"][i] for i in rows])
        self.u = np.array([g["value"][i] for i in rows])
        self.rows = rows
        # the action each player takes at the own place on the way to the leaf, -1: none
        self.act = [np.array([next((s % 2 for s in g["own"][i][q] if s // 2 == places[q]), -1) for i in rows]) for q in (0, 1)]
        self.places = places
        self.p, u, self.u = c, self.u, np.ones(len(rows))                   # a leaf's chance is that of the cards alone; what all moves together bring is the copy's chance, whatever is played
        self.chance = self.value(0.3, 0.8)
        assert abs(self.value(0.9, 0.1) - self.chance) < 1e-15
        self.p, self.u = c / self.chance, u

    def value(self, one, two):
        """Payoff to player 1; one, two: chance of action 1 (arrays or numbers)"""
        total = 0.0
        for p, u, a, b in zip(self.p, self.u, *self.act):
            total = total + p * u * (1 if a < 0 else one if a else 1 - one) * (1 if b < 0 else two if b else 1 - two)
        return total

    def error(self, one, two):
        """Best answers by trying both pure ones; over a range of 2"""
        return (np.maximum(self.value(0, two), self.value(1, two)) - np.minimum(self.value(one, 0), self.value(one, 1))) / 2

    def exact(self):
        """(bluff, call): each makes the other's two answers worth the same"""
        def root(f):
            a, b = 0.0, 1.0
            assert f(a) * f(b) < 0
            for _ in range(100):
                m = (a + b) / 2
                a, b = (m, b) if f(a) * f(m) > 0 else (a, m)
            return (a + b) / 2
        return root(lambda one: self.value(one, 0) - self.value(one, 1)), root(lambda two: self.value(0, two) - self.value(1, two))


def load(folder="parts"):
    out = {}
    for f in sorted((HOME / folder).glob("*.f64")):
        j = json.loads(f.with_suffix(".json").read_text())
        n = len(j["seeds"])
        q = np.frombuffer(f.read_bytes(), "<f8").reshape(n, -1, 4)
        c = np.frombuffer(f.with_suffix(".i32").read_bytes(), "<i4").reshape(n, -1, 10)
        assert q.shape[1] == c.shape[1] == (3000 if folder == "long" else 1000)
        game = HOME / "games" / f"t62_{j['kind']}_{str(j['bluffs']).replace('.', 'p')}.json"
        out[f.stem] = dict(j=j, q=q, c=c, rare=Copy(game, 1), common=Copy(game, 0), rows=[r.split(",") for r in f.with_suffix(".csv").read_text().splitlines()[1:]])
    return out


def main():
    d = load()
    want = {}                                                               # the plan's cells, written out once more
    for a in ("0p045", "0p1"):
        want |= {f"table-same-{h}-{a}": 10 if h == "0p3" else 5 for h in ("300", "10", "1", "0p3", "0p1")}
        want |= {f"net-{k}-{h}-{a}": 10 if h == "0p3" else 5 for k in ("same", "opposite") for h in ("300", "10", "1", "0p3", "0p1")}
        want |= {f"table-{k}-0p3-{a}": 10 for k in ("cost96", "cost90", "cost33", "opposite")}
    main_ = {k: d[k] for k in want if k in d}
    say(set(want) == set(main_) and all(len(main_[k]["j"]["seeds"]) == n for k, n in want.items()), f"{len(main_)} parts with {sum(len(x['j']['seeds']) for x in main_.values())} runs, as the plan and its amendments list them")
    off = 0
    for k, x in d.items():
        o = x["j"]["all_settings"]
        ok = o["games"] == 49880 and o["alpha"] == x["j"]["pull"] and o["share"] == 0.05 and o["every"] == 100 and o["end"] == 0.1 and o["clip"] == 0.2 and o["norm"] == 1 and o["noise"] == 1 and o["fall"] == 0 and o["odd"] == 0
        ok &= o["rate"] == (0.001111 if "third" in k else 0.003333 if k.startswith("table") else 0.001) and o["kind"] == k.split("-")[0] and o["scale"] == ("common" if "common" in k else "each") and (x["j"]["start"] == "exact") == ("fromexact" in k)
        off += not ok
    say(off == 0, f"the settings the trainer used, in all {len(d)} parts")

    # exact play, the dial, the trainer's readings
    dial, worst, most = 0.0, 0.0, 0
    for k, x in d.items():
        for c in (x["rare"], x["common"]):
            one, two = c.exact()
            x.setdefault("exact", []).append((one, two))
            worst = max(worst, abs(c.error(one, two)))
        bluffs = 49880 * x["rare"].chance * sum(p for p, a in zip(x["rare"].p, x["rare"].act[0]) if a == 1) / 2 * x["exact"][0][0]      # the bluffing leaves share one hand, so half their sum
        dial = max(dial, abs(bluffs / x["j"]["bluffs"] - 1))
        q = x["q"]
        x["error"], x["error_common"] = x["rare"].error(q[..., 2], q[..., 3]), x["common"].error(q[..., 0], q[..., 1])
        both = x["rare"].chance * x["error"] + x["common"].chance * x["error_common"]
        for seed, t, level, *_ in x["rows"]:
            most = max(most, abs(both[x["j"]["seeds"].index(int(seed)), int(t) - 1] - float(level)))
    say(worst < 1e-15, f"exact play found by trying has an error of at most {worst:.0e}")
    say(dial < 1e-9, f"and makes the bluffs a pass the dial's (off by {dial:.0e})")
    # the trainer's probabilities are single precision, and a place's two miss 1 by up to 8e-8; stored is only one of them. With both the readings are met exactly (seen on a short run, 2026-12-25)
    say(most < 1e-7, f"both copies' errors by their chances are the trainer's own NashConv in all {sum(len(x['rows']) for x in d.values()):,} readings it wrote while training (off by at most {most:.0e}, its single precision)")

    # the drawn games against the policies that drew them, by leaf and block of 20 passes, one cell after the other: the seeds draw the same random numbers in every cell, so cells can't be pooled
    squares, largest = {}, 0.0
    for k, x in d.items():
        z = []
        for c in (x["common"], x["rare"]):
            q, n = x["q"][:, 19:999], x["c"][:, 20:1000]                    # pass t + 1 is played with the policy after pass t
            for row, p, a, b in zip(c.rows, c.p, *c.act):
                one, two = q[..., c.places[0]], q[..., c.places[1]]
                share = c.chance * p * (1 if a < 0 else one if a else 1 - one) * (1 if b < 0 else two if b else 1 - two) * np.ones(q.shape[:2])
                block = lambda y: y.reshape(len(y), -1, 20).sum(2)          # noqa: E731
                e, v, m = block(49880 * share), block(49880 * share * (1 - share)), block(n[..., row] - 49880 * share)
                z.append((m[e > 20] / np.sqrt(v[e > 20])))
        z = np.concatenate(z)
        squares[k], largest = (z ** 2).mean(), max(largest, abs(z).max())
    say(0.9 < min(squares.values()) and max(squares.values()) < 1.1 and largest < 6, f"the games drawn fit the policies that drew them in each part: mean square of the standardised differences by leaf and 20 passes {min(squares.values()):.2f} to {max(squares.values()):.2f}, largest {largest:.1f}")

    # scores and by-pass table
    rows = [r.split(",") for r in gzip.open(RESULTS / "t62-scores.csv.gz", "rt").read().splitlines()]
    head, rows = rows[0], rows[1:]
    at = {c: head.index(c) for c in head}
    far = farc = fars = 0.0
    for r in rows:
        k = f"{r[at['player']]}-{r[at['kind']]}-{float(r[at['bluffs']]):g}-{r[at['pull']]}".replace(".", "p")
        x, t = main_[k], int(r[at["t"]])
        s = x["j"]["seeds"].index(int(r[at["seed"]]))
        far = max(far, abs(x["error"][s, t - 1] - float(r[at["error"]])), abs(x["error_common"][s, t - 1] - float(r[at["error_common"]])))
        farc = max(farc, abs(x["q"][s, t - 1, 3] - float(r[at["call"]])))
        bl = [i for i, a in zip(x["rare"].rows, x["rare"].act[0]) if a == 1]
        fars = max(fars, abs(x["c"][s, t - 20:t][:, bl].sum() / 20 - float(r[at["seen"]])))
    say(len(rows) == 260 * 50 and max(far, farc, fars) < 1e-9, f"{len(rows):,} scores: errors off by at most {far:.0e}, calls by {farc:.0e}, bluffs seen by {fars:.0e}")

    # the lines, from the plan's words
    late = {k: x["error"][:, [t - 1 for t in LAST]].mean(1) for k, x in main_.items()}
    m = lambda k: [late[f"{k}-{a}"].mean() for a in ("0p045", "0p1")]       # noqa: E731
    p1, p2, p4 = m("table-same-0p3"), m("table-same-10"), m("table-cost96-0p3")
    mine = dict(P1="holds" if p1[0] >= .05 and p1[1] >= .05 else "against" if p1[0] <= .02 and p1[1] <= .02 else "between",
                P2="holds" if p2[0] <= .02 and p2[1] <= .02 else "against" if p2[0] >= .05 or p2[1] >= .05 else "between",
                P4="not the rule" if p4[0] <= .01 and p4[1] <= .01 else "the rule stands" if p4[0] >= .05 or p4[1] >= .05 else "between")
    draw = random.Random(626)

    def band(a, b, n=10000):
        x = sorted(sum(draw.choices(a, k=len(a))) / len(a) / (sum(draw.choices(b, k=len(b))) / len(b)) for _ in range(n))
        return x[n // 20], x[-n // 20]
    r3 = [o / s for o, s in zip(m("net-opposite-0p3"), m("net-same-0p3"))]
    b3 = [band(late[f"net-opposite-0p3-{a}"].tolist(), late[f"net-same-0p3-{a}"].tolist()) for a in ("0p045", "0p1")]
    kinds = ["holds" if r >= 2 else "against" if r <= 1.2 else "between" for r in r3]
    mine["P3"] = kinds[0] if kinds[0] == kinds[1] else "by pull"
    p5 = m("table-cost90-0p3")
    r5, b5 = p5[0] / p5[1], band(late["table-cost90-0p3-0p045"].tolist(), late["table-cost90-0p3-0p1"].tolist())
    mine["P5"] = "guide" if r5 >= 3 else "no guide" if r5 <= 1.5 else "between"
    v = json.loads((RESULTS / "t62-verdicts.json").read_text())
    for k, found in (("P1", p1), ("P2", p2), ("P4", p4)):
        say(v[k]["verdict"] == mine[k] and np.allclose(v[k]["errors"], found, rtol=1e-9), f"{k}: {found[0]:.4f} and {found[1]:.4f}, {mine[k]}")
    near = lambda a, b: all(abs(x / y - 1) < 0.06 for x, y in zip(a, b))    # noqa: E731
    say(v["P3"]["verdict"] == mine["P3"] and np.allclose(v["P3"]["ratios"], r3, rtol=1e-9) and all(near(a, b) for a, b in zip(v["P3"]["bands"], b3)) and v["P3"]["both_good"] == [bool(x < .02) for x in m("net-opposite-0p3")],
        f"P3: {r3[0]:.2f} ({b3[0][0]:.2f} to {b3[0][1]:.2f}) and {r3[1]:.2f} ({b3[1][0]:.2f} to {b3[1][1]:.2f}), {mine['P3']}; bands with other draws, within 6%")
    say(v["P5"]["verdict"] == mine["P5"] and abs(v["P5"]["ratio"] / r5 - 1) < 1e-9 and near(v["P5"]["band"], b5), f"P5: {r5:.2f} ({b5[0]:.2f} to {b5[1]:.2f}), {mine['P5']}")
    page = (RESULTS / "t62-tables.md").read_text(encoding="utf-8")
    say(all(f"**{x}**" in page for x in mine.values()), "the page names these verdicts")

    # the look at the cause: mean error and call by pass
    lines_ = [x.split(",") for x in (RESULTS / "t62-cause-by-pass.csv").read_text().splitlines()]
    at, far, met = {c: i for i, c in enumerate(lines_[0])}, 0.0, set()
    for x in lines_[1:]:
        k = f"{x[at['player']]}-{x[at['kind']]}-{float(x[at['bluffs']]):g}-{x[at['pull']]}{x[at['tag']]}".replace(".", "p")
        met.add(k)
        t = int(x[at["t"]]) - 1
        far = max(far, abs(d[k]["error"][:, t].mean() - float(x[at["error"]])), abs(d[k]["q"][:, t, 3].mean() - float(x[at["call"]])))
    say(len(met) == 10 and met >= set(d) - set(main_) and far < 1e-9, f"the look at the cause: {len(met)} cells, error and call at 50 passes each (off by at most {far:.0e}): " + ", ".join(f"{k.replace('table-same-0p3-', '')} {d[k]['error'][:, [t - 1 for t in LAST]].mean():.4f}" for k in sorted(met)))

    # amendment 19: a third of the rate over 3,000 passes
    if (HOME / "long").exists() and len(y := load("long")) == 2:
        found, far, ok = [], 0.0, True
        table = [x.split(",") for x in (RESULTS / "t62-long-by-pass.csv").read_text().splitlines()]
        at = {c: i for i, c in enumerate(table[0])}
        for a in ("0p045", "0p1"):
            x = y[f"table-same-0p3-{a}-third"]
            o = x["j"]["all_settings"]
            ok &= o["rate"] == 0.001111 and o["end"] == 0.1 and o["alpha"] == x["j"]["pull"] and o["share"] == 0.05 and o["every"] == 100 and o["games"] == 49880 and o["scale"] == "each" and x["j"]["start"] is None and x["j"]["seeds"] == list(range(1, 11)) and x["j"]["bluffs"] == 0.3
            err = x["rare"].error(x["q"][..., 2], x["q"][..., 3])
            both = x["rare"].chance * err + x["common"].chance * x["common"].error(x["q"][..., 0], x["q"][..., 1])
            for seed, t, level, *_ in x["rows"]:
                far = max(far, abs(both[int(seed) - 1, int(t) - 1] - float(level)))
            for z in table[1:]:
                if float(z[at["pull"]]) == x["j"]["pull"]:
                    t = int(z[at["t"]]) - 1
                    far = max(far, abs(err[:, t].mean() - float(z[at["error"]])), abs(x["q"][:, t, 3].mean() - float(z[at["call"]])))
            found.append(err[:, [t - 1 for t in range(1, 3001) if t % 20 == 0 and t >= 1560]].mean())
        word = "only later" if found[0] >= .05 and found[1] >= .05 else "keeps it" if found[0] <= .02 and found[1] <= .02 else "size only"
        say(ok and far < 1e-7 and f"**{word}.**" in (RESULTS / "t62-cause.md").read_text(encoding="utf-8"), f"amendment 19: {found[0]:.4f} and {found[1]:.4f}, {word}; settings, the trainer's readings and the table by pass (off by at most {far:.0e})")

    # cells: seeds with a low reading, and the median odds
    lows, medians = [], []
    for k, x in main_.items():
        right = x["exact"][0][1]
        q = x["q"][:, [t - 1 for t in LAST], 3]
        lows.append(f"{k} {int((q < right / 2).any(1).sum())} of {len(q)}")
        if k.startswith("table") and "0p3-" in k and "opposite" not in k:
            medians.append(f"{k} {np.median((1 - q) / q):.4g}")
    text = ["# Topic 62: the recount", "", "Written by `t62_recount.py`, which shares no code with the scripts it checks.", "", *report, "", "*Seeds with a reading under half of the right chance to call, passes 520 to 1,000:* " + "; ".join(lows) + ".", "",
            "*Median odds of fold to call, tables, 0.3 bluffs a pass:* " + "; ".join(medians) + ".", ""]
    (RESULTS / "t62-recount.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text[-4:]))
    print("all agree" if not bad else f"{bad} differ")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
