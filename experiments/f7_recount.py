"""Follow-up F7: counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f7_recount.py test     topic 67's stored table A with *low* against its table of seeds, and the readings from the plan's words
    python experiments/f7_recount.py          the reading and what stands beside it, from the kept policies, against results/f7-verdicts.json and f7-seeds.csv

Shares no reader, scorer or verdict code with f7_verdict.py and t67_verdict.py. The game is topic 67's second counter's (t67_recount.Game): all pure answers are tried on the ten leaves, exact play is found by bisection."""

import csv
import json
import sys

sys.dont_write_bytecode = True
import f7_core as Q
import numpy as np
import t67_recount as T

C = Q.C


def numbers(folder, stem):
    """{who: columns of 20 seeds}, and how far the trainer's own readings are"""
    player, cell, common = stem.split("-")
    g, f, out, off = T.Game(cell, common), folder / stem, {}, 0.0
    games = np.frombuffer(f.with_name(stem + ".i32").read_bytes(), "<i4").reshape(20, 1000, 10)[:, 519:]
    assert (games.sum(2) == 49_880).all()
    for who, end, first, column in (("last", ".f64", 1, "level"), ("avg", ".avg.f64", 200, "average")):
        q = np.frombuffer(f.with_name(stem + end).read_bytes(), "<f8").reshape(20, 1001 - first, 4)
        late = np.moveaxis(q[:, 520 - first:], 2, 0)
        assert late.shape == (4, 20, 481)
        whole, common_, seldom = (x.mean(1) for x in g.parts(late))
        half = g.exact[3] / 2
        out[who] = dict(error=whole, common_part=common_, seldom_part=seldom, bluff_common=late[0].mean(1), call_common=late[1].mean(1), bluff=late[2].mean(1), call=late[3].mean(1), low=(late[3] < half).mean(1), strong_seen=(games[..., 5] + games[..., 6]).mean(1), bluffs_seen=(games[..., 8] + games[..., 9]).mean(1))
        every = g.error(np.moveaxis(q, 2, 0))
        with open(f.with_name(stem + ".csv"), newline="") as h:
            off = max(off, max(abs(every[int(r["seed"]) - 1, int(r["t"]) - first] - float(r[column])) for r in csv.DictReader(h) if r[column]))
    return out, off


def words(low, alike, low_common, alike_common):
    """The table of readings and points 8 and 9, from the plan's words; the last two are shares"""
    r = low / alike
    mostly_seldom = 3 * alike_common <= 1
    if r >= 2:
        if low < 0.03:
            return "no verdict, the damage is too small"
        return "holds" if 3 * low_common <= 1 else "no verdict"
    if r <= 1.2:
        if alike < 0.03:
            return "against, the game is dropped"
        return "the game is kept: networks fail" if mostly_seldom else "general unrest"
    if low >= 0.03 and alike >= 0.03:
        return "for the neighbour, the game is kept" if mostly_seldom else "general unrest"
    return "undecided"


def compare(mine, rows, common, player):
    off = 0.0
    for who, x in mine.items():
        for r in rows:
            if (r["player"], r["cell"], r["common"], r["who"]) == (player, "A", common, who):
                off = max(off, *(abs(float(r[c]) - v[int(r["seed"]) - 1]) for c, v in x.items()))
    return off


def read(name):
    with open(C.RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def test():
    x, off = numbers(Q.OLD / "parts", "table-A-low")
    d = compare(x, read("t67-seeds.csv"), "low", "table")
    ok = [d < 1e-8 and off < 1e-7]
    print(f"{'ok  ' if ok[0] else 'FAIL'} topic 67's table A with low: all columns of its 20 seeds off by at most {d:.0e}, the trainer's own readings by {off:.0e} (32-bit rounding allows 1e-7)")
    rows = [((0.06, 0.03, 0.33, 1), "holds"), ((0.06, 0.03, 0.34, 0), "no verdict"), ((0.029, 0.01, 0, 0), "no verdict, the damage is too small"), ((0.0359, 0.03, 1, 0.33), "the game is kept: networks fail"), ((0.0359, 0.03, 0, 0.34), "general unrest"), ((0.0299, 0.0299, 0, 0), "against, the game is dropped"),
            ((0.05, 0.03, 1, 0.33), "for the neighbour, the game is kept"), ((0.05, 0.03, 0, 0.34), "general unrest"), ((0.05, 0.029, 0, 0), "undecided"), ((0.015, 0.01, 0, 0), "undecided")]
    good = [words(*x) == w for x, w in rows]
    ok.append(all(good))
    print(f"{'ok  ' if all(good) else 'FAIL'} its own readings: {sum(good)} of {len(good)}")
    C.write(C.HOME / "recount-tested.json", json.dumps(all(ok)))
    return all(ok)


def main():
    v, rows, good, x = json.loads((C.RESULTS / "f7-verdicts.json").read_text()), read("f7-seeds.csv"), [], {}
    for common in ("low", "alike"):
        x[common], off = numbers(C.HOME / "parts", f"net-A-{common}")
        o = json.loads((C.HOME / "parts" / f"net-A-{common}.json").read_text())["all_settings"]
        plan = (o["kind"], o["rate"], o["alpha"], o["share"], o["games"], o["every"], o["avg"], o["avg_from"], o["width"]) == ("net", 0.001, 0.045, 0.05, 49_880, 100, 0.99, 200, 64)
        d = compare(x[common], rows, common, "net")
        good.append(plan and off < 1e-7 and d < 1e-8)
        print(f"{common}: settings as planned {plan}; the trainer's own readings off by at most {off:.0e}, all columns of the 20 seeds by {d:.0e}")
    lines, worst = read("f7-early.csv"), 0.0
    for player, folder in (("net", C.HOME / "parts"), ("table", Q.OLD / "parts")):
        for common in ("low", "alike"):
            stem = f"{player}-A-{common}"
            q = np.moveaxis(np.frombuffer((folder / f"{stem}.f64").read_bytes(), "<f8").reshape(20, 1000, 4)[:, 99:300], 2, 0)
            n = np.frombuffer((folder / f"{stem}.i32").read_bytes(), "<i4").reshape(20, 1000, 10)[:, 99:300]
            g = T.Game("A", common)
            y = dict(zip(("error", "common_part", "seldom_part", "bluff_common", "call_common", "bluff", "call", "low", "strong_seen", "bluffs_seen"), [z.mean(1) for z in (*g.parts(q), *q, q[3] < g.exact[3] / 2, n[..., 5] + n[..., 6], n[..., 8] + n[..., 9])]))
            mine = [r for r in lines if (r["player"], r["common"]) == (player, common)]
            assert len(mine) == 20
            worst = max(worst, *(abs(float(r[c]) - v[int(r["seed"]) - 1]) for r in mine for c, v in y.items()))
    good.append(worst < 1e-6)
    print(f"passes 100 to 300, networks and topic 67's tables: all columns off by at most {worst:.0e}")
    for who in ("last", "avg"):
        low, alike = (x[c][who]["error"].mean() for c in ("low", "alike"))
        shares = [x[c][who]["common_part"].mean() / x[c][who]["error"].mean() for c in ("low", "alike")]
        w, r = words(low, alike, *shares), v[who]
        rng = np.random.default_rng(1)
        z = np.quantile([rng.choice(x["low"][who]["error"], 20).mean() / rng.choice(x["alike"][who]["error"], 20).mean() for _ in range(5000)], (0.05, 0.95))
        near = abs(low / alike / r["ratio"] - 1) < 1e-7 and all(abs(s - r[c]["common_share"]) < 1e-6 for s, c in zip(shares, ("low", "alike"))) and all(abs(a / b - 1) < 0.1 for a, b in zip(z, r["band"]))
        good.append(near and (w == r["reading"] if w in ("holds", "no verdict", "undecided") else w in r["reading"]))
        print(f"{who}: low {low:.5f} over alike {alike:.5f} = {low / alike:.3f} (own draws {z[0]:.2f} to {z[1]:.2f}), common question's share {shares[0]:.3f} and {shares[1]:.3f}: {w}{'' if good[-1] else '   NOT as in f7-verdicts.json'}")
    print("the second count agrees" if all(good) else "FAIL: the two counts differ")
    return all(good)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["test"]):
        sys.exit(__doc__)
    C.begin("recount")
    with C.lock(20):
        fine = test() if sys.argv[1:] else main()
    sys.exit(not fine)
