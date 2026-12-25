"""Follow-up F2, step 2, second count: all six lines from the kept policies of both programs and the game files alone

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f2_recount.py        compares with results/f2-verdicts.json, f2-scores.csv.gz and f2-by-pass.csv at the end; writes nothing there

Shares no code with f2_score.py, f2_verdict.py, f1_learn.py, topic 55's scripts or either trainer. Game, best answers, visits and safe places are those of f1_recount.py: a best answer is found on the list of the
game's ends, no tree is walked. Bands: all 92,378 ways to draw ten games with replacement, no random numbers. The lines are written out here once more from the plan.
"""
import csv
import gzip
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import f1_recount as R                                                      # sets idle priority and processor 20
import numpy as np

HOME, STAGE = R.DATA / "f2", (960, 980, 1000)
FOLDER = dict(old=R.DATA / "t55/parts", new=HOME / "runs")


def main():
    began = time.time()
    seeds = [int(r["seed"]) for r in csv.DictReader(open(R.RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    assert all((FOLDER["new"] / f"{s}-{a}{x}").exists() for s in seeds for a in "abd" for x in (".f64", ".json"))
    err, put, folds = {}, {}, {}
    for s in seeds:
        g = R.Ends(s)
        right = np.fromfile(R.DATA / f"t55/exact/{s}.f64").reshape(g.n, R.A)
        for run, folder in FOLDER.items():
            for a in "abd":
                q = {(r, t): x for (who, r, t), x in R.kept(folder / f"{s}-{a}", g.n).items() if who == "net"}
                assert len(q) == 28 and all(abs(x.sum(1) - 1).max() < 1e-5 and not x[~g.legal].any() for x in q.values())
                seen = {k: g.visits(x) for k, x in q.items()}
                rare = np.median([seen[r, t] for r in (1, 2) for t in (800, 900, 1000)], 0) < 1
                for (r, t), x in q.items():
                    err[run, a, s, r, t] = g.error(x)
                    put[run, a, s, r, t] = g.error(np.where(rare[:, None], right, x))
                for r in (1, 2):
                    few = np.exp(np.mean([np.log(np.maximum(seen[r, t], 1e-9)) for t in range(300, 1001, 100)], 0)) < 0.1
                    for t in (100, 500, 1000):
                        for low in (True, False):
                            c = folds.setdefault((run, a, t, low), [0.0, 0])
                            c[0] += q[r, t][g.safe & (few == low), 0].sum()
                            c[1] += int((g.safe & (few == low)).sum())
    print(f"{len(err)} policies scored ({time.time() - began:.0f} s)")
    level = lambda run, a, runs=(1, 2): np.array([sum(math.log(sum(err[run, a, s, r, t] for t in STAGE) / 3) for r in runs) / len(runs) for s in seeds])       # noqa: E731
    hole = lambda run, a, runs=(1, 2), t=1000: np.array([sum(math.log(err[run, a, s, r, t] / put[run, a, s, r, t]) for r in runs) / len(runs) for s in seeds])   # noqa: E731

    def six(runs=(1, 2)):
        new = {a: level("new", a, runs) for a in "abd"}
        return {"1": hole("new", "a", runs), "2": new["d"] - new["a"], "3": new["b"] - new["a"]} | {f"4{a}": new[a] - level("old", a, runs) for a in "abd"}

    def word(k, v, low, high):
        if k == "1":
            yes, no = v >= 1.5, v <= 1.2
        elif k in "23":
            yes, no = v <= 0.67 and high < 1, v >= 0.87 and low > 0.67
        else:
            yes, no = low <= 1 <= high, not low <= 1 <= high and max(v, 1 / v) > 1.25
        return "agrees" if yes else "doesn't" if no else "between"
    rows, chance = R.ways()
    mine = {}
    for k, x in six().items():
        two = R.band(x, rows, chance)
        mine[k] = math.exp(x.mean()), two, word(k, math.exp(x.mean()), *two)
    words = {k: w for k, (_, _, w) in mine.items()}
    no = [k for k in words if words[k] == "doesn't"]
    whole = "twice" if set(words.values()) == {"agrees"} else "seeds" if no == ["4a"] else "stop" if no else "open"

    # only now the stored numbers are opened
    said, ok = json.loads((R.RESULTS / "f2-verdicts.json").read_text()), []
    for k, (v, two, w) in mine.items():
        x = said["lines"][k]
        ok.append(abs(v / x["value"] - 1) < 1e-9 and max(abs(math.log(p / q)) for p, q in zip(two, x["band"])) < 0.03 and w == x["verdict"])
        print(f"{k:3} {v:.4f} ({two[0]:.3f} to {two[1]:.3f}), {w}; stored {x['value']:.4f} ({x['band'][0]:.3f} to {x['band'][1]:.3f}), {x['verdict']}: {'agrees' if ok[-1] else 'DIFFERS'}")
    ok.append(whole == said["all"])
    print(f"all together: {whole}, stored {said['all']}")
    for i, s in enumerate(seeds):
        ok.append(all(abs(math.exp(np.delete(x, i).mean()) / said["less"][k][str(s)] - 1) < 1e-9 for k, x in six().items()))
    for r in (1, 2):
        ok.append(all(abs(math.exp(x.mean()) / said["seeds"][str(r)][k]["value"] - 1) < 1e-9 for k, x in six((r,)).items()))
    print(f"one game left out, seeds apart: {'agree' if all(ok[-12:]) else 'DIFFER'}")
    for run in FOLDER:
        for a in "abd":
            d = level(run, a, (1,)) - level(run, a, (2,)), hole(run, a, (1,)) - hole(run, a, (2,))
            far = [f(x) for x in d for f in (lambda x: math.sqrt((x ** 2).mean()), lambda x: abs(x).mean())]
            n = sum(math.log(err[run, a, s, r, 1000] / put[run, a, s, r, 1000]) >= math.log(1.5) for s in seeds for r in (1, 2))
            ok.append(all(abs(p - q) < 1e-9 for p, q in zip(far, said["apart"][f"{run} {a}"])) and n == said["open"][f"{run} {a}"] and abs(math.exp(hole(run, a).mean()) / said["holes"][f"{run} {a}"][0] - 1) < 1e-9 and abs(math.exp(level(run, a).mean()) / said["stage"][f"{run} {a}"] - 1) < 1e-9)
    print(f"stages, hole factors, open runs and the spread between seeds, six arms: {'agree' if all(ok[-6:]) else 'DIFFER'}")
    worst, count = 0.0, 0
    for x in csv.DictReader(gzip.open(R.RESULTS / "f2-scores.csv.gz", "rt")):
        k = x["run"], x["arm"], int(x["game"]), int(x["seed"]), int(x["t"])
        count += 1
        worst = max(worst, abs(err[k] / float(x["as_is"]) - 1), abs(put[k] / float(x["exact"]) - 1))
    ok.append(count == len(err) and worst < 1e-9)
    print(f"{count} stored rows: errors off by at most {worst:.0e}")
    by = {(x["run"], x["arm"], int(x["t"])): x for x in csv.DictReader(open(R.RESULTS / "f2-by-pass.csv"))}
    far = max(abs(c[0] / c[1] - float(by[k[:3]]["fold_under_0_1" if k[3] else "fold_from_0_1"])) for k, c in folds.items())
    ok.append(far < 1e-12)
    print(f"folds at passes 100, 500 and 1,000: off by at most {far:.0e}")
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} comparisons agree; {time.process_time():.0f} core-seconds")
    (HOME / "verdict/cpu" / f"{int(began)}-recount.json").write_text(json.dumps(dict(what="recount", cpu=time.process_time())))
    return all(ok)


if __name__ == "__main__":
    sys.exit(not main())
