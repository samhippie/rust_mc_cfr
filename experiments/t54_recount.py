"""Topic 54, second count: every count, the verdict and the errors once more from the kept policies

    python experiments/t54_recount.py         compares with results/t54-runs.csv and t54-cells.csv; writes nothing

Shares no code with t54_tables.py, t54_runs.py or the trainer: plain Python, the payoff table typed in again, NashConv from the answers at the doors instead of a walk through the game file.
"""
import array
import csv
import math
import os

CELLS, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t54/cells/", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "")
DOORS = {"h020": [0.2], "three-h020": [0.1, 0.2, 0.4]}                      # h of each A door


def read(cell):
    """[pass][seed] -> (the visitor's chances by door, [(opens, refuses) by door]), B last: the network after passes 1 to 1,000, then the averaged weights after passes 200 to 1,000"""
    x, doors = array.array("d"), len(DOORS[cell]) + 1
    with open(CELLS + cell + ".f64", "rb") as f:
        x.frombytes(f.read())
    actions = doors + 2
    size, out = (doors + 1) * actions, []
    assert len(x) == 1801 * 20 * size
    for i in range(0, len(x), size):
        go = list(x[i + 2:i + actions])
        guard = [(x[i + d * actions], x[i + d * actions + 1]) for d in range(1, doors + 1)]
        rest = [*x[i:i + 2], *(y for d in range(1, doors + 1) for y in x[i + d * actions + 2:i + (d + 1) * actions])]
        assert abs(sum(go) - 1) < 1e-5 and all(abs(a + b - 1) < 1e-5 for a, b in guard) and not any(rest)
        out.append((go, guard))
    out = [out[k:k + 20] for k in range(0, len(out), 20)]
    return out[:1000], out[1000:]


def error(p, hs):
    """What both could win by a best answer, added: the visitor takes the best door, the guard gives the least at each"""
    go, guard = p
    gets = [0.2 * a + (0.2 + h) * b for h, (a, b) in zip(hs, guard)] + [guard[-1][0] - guard[-1][1]]
    return max(gets) - sum(g * min(0.2, 0.2 + h) for g, h in zip(go, hs)) + go[-1]


def main():
    runs = {(r["cell"], int(r["seed"])): r for r in csv.DictReader(open(RESULTS + "t54-runs.csv"))}
    table, bad, worst, opened = {r["cell"]: r for r in csv.DictReader(open(RESULTS + "t54-cells.csv"))}, [], 0.0, []
    at = [t for t in range(201, 1001) if t % 7 == 0 or t % 100 == 0]
    for cell, hs in DOORS.items():
        net, avg = read(cell)
        n, errors, soft_errors = dict.fromkeys(("opened_600", "opened_1000", "over_at_1000", "every_pass", "average_600", "average_1000"), 0), [], []
        for s in range(20):
            b = lambda t: net[t - 1][s][1][-1][0]
            hit, soft = [t for t in at if b(t) > 0.6], [t for t in at if avg[t - 200][s][1][-1][0] > 0.6]
            passes = sum(b(t) > 0.6 for t in range(201, 1001))
            stop = next(t for t in range(1, 1001) if 50000 * net[t - 1][s][0][-1] < 1)
            for k, yes in zip(n, (hit and hit[0] <= 600, hit, b(1000) > 0.6, passes, soft and soft[0] <= 600, soft)):
                n[k] += bool(yes)
            errors.append(sum(error(net[t - 1][s], hs) for t in at) / len(at)); soft_errors.append(sum(error(avg[t - 200][s], hs) for t in at) / len(at))
            r, to = runs[cell, s + 1], hit[0] if hit else 1000
            if [int(r[k]) for k in ("opened", "opened_average", "visits_end", "passes_over_60", "until")] != [hit[0] if hit else 0, soft[0] if soft else 0, stop, passes, to]:
                bad.append((cell, s + 1))
            odds = lambda t, d: math.log(net[t - 1][s][1][d][0] / net[t - 1][s][1][d][1])
            a = lambda t: sum(odds(t, d) for d in range(len(hs))) / len(hs)
            for mine, name in ((errors[-1], "error"), (soft_errors[-1], "error_average"), (b(stop), "b_then"), (b(200), "b_200"), (b(1000), "b_1000"), (max(map(b, at)), "b_highest"), (a(stop), "a_from"), (a(to), "a_to"), (odds(stop, -1), "b_from"), (odds(to, -1), "b_to")):
                worst = max(worst, abs(mine - float(r[name])) / max(1e-6, abs(mine)))
        r = table[cell]
        if any(int(r[k]) != v for k, v in n.items()):
            bad.append((cell, "counts"))
        for mine, name in ((errors, "error"), (soft_errors, "error_average")):
            worst = max(worst, abs(sum(mine) / 20 / float(r[name]) - 1))
        opened.append(n["opened_1000"])
        print(cell, n, f"error {sum(errors) / 20:.5f}, averaged weights {sum(soft_errors) / 20:.5f}")
    print("P1:", ["holds" if k >= 10 else "against" if k <= 3 else "between the lines" for k in opened], "| the topic", "ends" if max(opened) <= 3 else "goes on")
    print("counts and passes the same in every run and in the table" if not bad else f"DIFFERENT: {bad}", f"| the other numbers differ by at most {worst:.0e} of themselves")


if __name__ == "__main__":
    main()
