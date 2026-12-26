"""Topic 67: the verdicts counted a second time            (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t67_recount.py          prints what agrees and what doesn't, writes results/t67-recount.md

Takes nothing from t67_games.py, t67_learn.py, t67_dice.py or t67_verdict.py (t67_core.py alone, for the clock, the priority and the count of seconds). It reads the game files, the policies and the counts, and plays every
policy out: for each player all pure answers are tried on the ten leaves. No formula for the error or for exact play. A question's part is what the game loses if the other question is played exactly, and exact play is found
by bisection. Part 2 is read from the program's own files, run by run, in plain Python. Then the lines again, straight from the plan's words, and the comparison with results/t67-verdicts.json and the trainer's own readings.
"""

import csv
import itertools
import json
import math
import random
import sys

import t67_core as C
import numpy as np

report, bad = [], 0
# cost of giving up, pull, chance of the strong hand, the question's share of all games: from the plan's table and its first amendment
SAY = {"A": (0.6, 0.045, 4.8e-5, 0.5), "B": (0.6, 0.1, 4.8e-5, 0.5), "C": (0.85, 0.045, 1.48e-4, 0.5), "D": (0.6, 0.045, 4.8e-3, 0.5), "E": (0.6, 0.045, 0.5, 4.8e-5)}


def say(ok, text):
    global bad
    bad += not ok
    report.append(f"- {'agrees' if ok else '**DIFFERS**'}: {text}")
    print(("ok   " if ok else "FAIL ") + text, flush=True)


class Game:
    """From the file: ten leaves, four places with two actions, player 1 at places 0 and 2, player 2 at 1 and 3"""

    def __init__(self, cell, common):
        g = json.loads((C.HOME / "games" / f"t67_{'A' if cell == 'B' else cell}_{common}.json").read_text())
        assert g["player"] == [0, 1, 0, 1] and g["before"] == [-1] * 4 and max(g["value"]) - min(g["value"]) == 2
        c, self.cost = g["chance"], -g["value"][7]
        self.share, self.strong, self.beside = c[5] + c[7], c[5] / (c[5] + c[7]), (-g["value"][2], c[0] / (c[0] + c[2]))
        self.leaves = [(c * v,[s for side in own for s in side]) for c, v, own in zip(g["chance"], g["value"], g["own"])]
        self.exact = self.solve()

    def worth(self, q):
        """Payoff to player 1; q: four chances of action 1 (numbers or arrays)"""
        total = 0.0
        for w, slots in self.leaves:
            for s in slots:
                w = w * (q[s // 2] if s % 2 else 1 - q[s // 2])
            total = total + w
        return total

    def error(self, q):
        q = list(q)
        one = [self.worth([a, q[1], b, q[3]]) for a, b in itertools.product((0.0, 1.0), repeat=2)]
        two = [self.worth([q[0], a, q[2], b]) for a, b in itertools.product((0.0, 1.0), repeat=2)]
        return (np.max(np.stack(np.broadcast_arrays(*one)), 0) - np.min(np.stack(np.broadcast_arrays(*two)), 0)) / 2

    def solve(self):
        """Each mix makes the other player's two actions at that question worth the same"""
        x = [0.5] * 4
        for mine, other in ((0, 1), (1, 0), (2, 3), (3, 2)):
            def f(p):
                q = [0.5] * 4
                q[mine] = p                                                 # noqa: B023
                return self.worth([*q[:other], 0.0, *q[other + 1:]]) - self.worth([*q[:other], 1.0, *q[other + 1:]])      # noqa: B023
            lo, hi = 0.0, 1.0
            assert f(lo) * f(hi) < 0
            for _ in range(200):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if f(lo) * f(m) > 0 else (lo, m)
            x[mine] = (lo + hi) / 2
        return x

    def parts(self, q):
        """whole, common, seldom"""
        x = self.exact
        return self.error(q), self.error([q[0], q[1], x[2], x[3]]), self.error([x[0], x[1], q[2], q[3]])


def line_1(m, common):
    if not m > 0.01:
        return "against"
    if common / m > 1 / 3:
        return "no verdict"
    return "between" if m < 0.03 else "holds"


def line_3(r, low):
    if r <= 1.2:
        return "against"
    return "holds" if r >= 2 and low >= 0.03 else "between"


def line_dice(r, plain):
    if r <= 3 or r / plain < 1.25:
        return "against"
    return "holds" if r >= 8 and r / plain >= 2 else "between"


def near(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def part_1(v):
    cells = sorted(p.stem for p in (C.HOME / "parts").glob("*.csv"))
    say(set(cells) >= {f"table-{c}-alike" for c in "ABCDE"} | {"table-A-low"}, f"the parts that are there: {', '.join(cells)}")
    m, count = {}, {}
    for stem in cells:
        player, cell, common = stem.split("-")
        f = C.HOME / "parts" / stem
        j, g = json.loads(f.with_suffix(".json").read_text()), Game(cell, common)
        o = j["all_settings"]
        ok = (o["kind"], o["alpha"], o["share"], o["games"], o["every"], o["end"], o["rate"], o["noise"], o["avg"], o["avg_from"]) == (player, SAY[cell][1], 0.05, 49880, 100, 0.1, 0.003333 if player == "table" else 0.001, 1, 0.99, 200) and j["seeds"] == list(range(1, 21))
        ok &= g.cost == SAY[cell][0] and near(g.strong, SAY[cell][2]) and near(g.share, SAY[cell][3]) and near(g.beside[0], 0.777 if common == "alike" else 1 / 15) and near(g.beside[1], 0.5 if common == "alike" else 0.1) and g.error(g.exact) < 1e-15
        last = np.frombuffer((f.parent / f"{stem}.f64").read_bytes(), "<f8").reshape(20, 1000, 4)
        avg = np.frombuffer((f.parent / f"{stem}.avg.f64").read_bytes(), "<f8").reshape(20, 801, 4)
        games = np.frombuffer((f.parent / f"{stem}.i32").read_bytes(), "<i4").reshape(20, 1000, 10)
        worst = 0.0
        for who, q, late in (("last", last, last[:, 519:]), ("avg", avg, avg[:, 320:])):
            assert late.shape == (20, 481, 4)
            m[stem, who] = [x.mean(1) for x in g.parts(np.moveaxis(late, 2, 0))]
        whole = {"level": g.error(np.moveaxis(last, 2, 0)), "average": g.error(np.moveaxis(avg, 2, 0))}
        for r in csv.DictReader(open(f"{f}.csv", newline="")):
            s, t = int(r["seed"]) - 1, int(r["t"])
            worst = max(worst, abs(whole["level"][s, t - 1] - float(r["level"])), abs(whole["average"][s, t - 200] - float(r["average"])) if r["average"] else 0.0)
        count[stem] = games[:, 519:]
        say(ok, f"{stem}: settings and game as planned")
        # The trainer keeps ln(chance) in 32 bits, so a question's two chances add up to 1 only to 8e-8. Its reading uses both; the file holds one, and 1 minus it stands for the other.
        # With both kept the trainer's scorer gives its stored readings exactly (seeds 1 and 2 of A, 302 readings). The first limit here was 1e-14, which no such file can meet.
        say(worst < 1e-7, f"{stem}: my errors are the trainer's own NashConv to {worst:.0e}, last and averaged weights (32-bit rounding allows 1e-7)")
    for who in ("last", "avg"):
        get, x = (lambda s: m[s, who]), v["part 1"][who]                    # noqa: B023
        a, b, c = (get(f"table-{k}-alike") for k in "ABC")
        e, common, seldom = (float(y.mean()) for y in a)
        mine = line_1(e, common)
        say(mine == x["P1"]["verdict"] and near(e, x["P1"]["A"]["error"]) and near(common / e, x["P1"]["common_share"], 1e-6), f"P1, {who}: {e:.5f} (common question's part {common:.5f}, seldom one's {seldom:.5f}): {mine}")
        eb, ec = float(b[0].mean()), float(c[0].mean())
        mine = "against" if eb >= 0.03 or ec >= 0.03 else "holds" if eb <= 0.01 and ec <= 0.01 else "between"
        say(mine == x["P2"]["verdict"] and near(eb, x["P2"]["B"]["error"]) and near(ec, x["P2"]["C"]["error"]), f"P2, {who}: B {eb:.5f}, C {ec:.5f}: {mine}")
        if "ratio" in x["P3"]:
            low, alike = get("net-A-low")[0], get("net-A-alike")[0]
            r, mine = float(low.mean() / alike.mean()), line_3(low.mean() / alike.mean(), low.mean())
            rng = random.Random(1)
            z = sorted(sum(rng.choices(low.tolist(), k=20)) / sum(rng.choices(alike.tolist(), k=20)) for _ in range(5000))
            say(mine == x["P3"]["verdict"] and near(r, x["P3"]["ratio"]) and all(abs(z[int(k * 5000)] / w - 1) < 0.05 for k, w in zip((0.05, 0.95), x["P3"]["band"])), f"P3, {who}: {low.mean():.5f} over {alike.mean():.5f} = {r:.3f} (band with my own draws {z[250]:.2f} to {z[4750]:.2f}): {mine}")
        else:
            say(not any(s.startswith("net") for s in cells), f"P3, {who}: no networks, no verdict")
    rows = {(r["player"], r["cell"], r["common"], int(r["seed"])): r for r in csv.DictReader(open(C.RESULTS / "t67-seeds.csv", newline="")) if r["who"] == "last"}
    off = 0.0
    for stem in cells:
        for s in range(20):
            r = rows[(*stem.split("-"), s + 1)]
            z = count[stem][s]
            off = max(off, *(abs(float(r[k]) - w) / max(1e-6, abs(w)) for k, w in (("error", m[stem, "last"][0][s]), ("common_part", m[stem, "last"][1][s]), ("seldom_part", m[stem, "last"][2][s]), ("strong_seen", (z[:, 5] + z[:, 6]).mean()), ("bluffs_seen", (z[:, 8] + z[:, 9]).mean()))))
    say(off < 1e-6, f"t67-seeds.csv, {len(cells) * 20} runs: errors, both parts, strong hands and bluffs seen, off by at most {off:.0e} of their size")


def part_2(v):
    est, number = {"one": "os:0.6+even:all/predict", "every": "es+even:opp/predict"}, {}
    for sides in (4, 3, 2):
        for copy in ("", "63001", "63002", "63003", "63004", "63005"):
            name = f"liars-dice:{sides}" + (f"+mistake:100:0.5:{copy}" if copy else "")
            ln = {}
            for way in est:
                for seed in "1234":
                    f = C.HOME / "dice" / (name.replace(":", "-").replace("+", "_") + f"_{way}_{seed}.csv")
                    rows = list(csv.DictReader(open(f, newline="")))
                    assert len(rows) == 9 and {(r["game"], r["estimator"], r["seed"], r["rule"], r["batch"], r["nc_mode"]) for r in rows} == {(name, est[way], seed, "dcfr:2:0.5:1", "1000/hold:10", rows[0]["nc_mode"])}, (f, rows[0])
                    ln[way, seed] = [math.log(float(r["nash_conv"])) for r in sorted(rows, key=lambda r: float(r["touches"]))]
            number[sides, copy] = max(sum(ln["one", s][k] - ln["every", s][k] for s in "1234") / 4 for k in range(9))
    for line, sides in (("P4", 4), ("P5", 3)):
        x = v["part 2"][line]
        r, plain = math.exp(sum(number[sides, c] for c in ("63001", "63002", "63003", "63004", "63005")) / 5), math.exp(number[sides, ""])
        mine = line_dice(r, plain)
        say(mine == x["verdict"] and near(r, x["R"]) and near(plain, x["plain"]), f"{line}: with the loss {r:.4f}, plain {plain:.4f}, {r / plain:.3f} times: {mine}")
    r, plain = math.exp(sum(number[2, c] for c in ("63001", "63002", "63003", "63004", "63005")) / 5), math.exp(number[2, ""])
    x = v["part 2"]["beside, S = 2"]
    say(near(r, x["R"]) and near(plain, x["plain"]), f"S = 2, no line: with the loss {r:.4f}, plain {plain:.4f}")


def main():
    C.begin("recount")
    v = json.loads((C.RESULTS / "t67-verdicts.json").read_text())
    with C.lock(60):
        for part, work in (("part 1", part_1), ("part 2", part_2)):
            work(v) if part in v else print(f"{part}: no verdicts yet")
    print(f"{len(report) - bad} of {len(report)} agree")
    C.write(C.RESULTS / "t67-recount.md", "# Topic 67: the second count\n\nWritten by `t67_recount.py`, which shares no reader and no scorer with `t67_verdict.py`.\n\n" + "\n".join(report) + "\n")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
