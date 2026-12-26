"""Topic 70: the whole way from the program's output to the verdict, on made-up output                      (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t70_rehearse.py FOLDER          FOLDER: an empty temporary one

For each scenario it writes output files as the lab's program would for every run of the plan, with errors made up so that each number of the lines is known beforehand, on this side or that of a bound. Then
t70_runs.read, t70_count.judge and the separate t70_recount.py have to find these numbers and the right row. No real run is read.
"""
import json
import shutil
import sys
from pathlib import Path

import t70_core as C
import t70_count as N
import t70_recount as O
import t70_runs as R

import pandas as pd

E = 1e-6
HOLDS = dict(B=0.75 - E, C=0.75 - E, A=0.85 - E, one=2.0, full_C=1.0 + E, rise=1.1)              # every over one on B, C and the chains; one over full on the chains; the better way over full on C
SCENES = {"1": dict(one=0.8 / 0.85), "1, P2 between": dict(A=0.85 + E, one=0.9), "3": dict(A=1.15 + E, one=0.8 - E), "2": dict(one=(1.25 + E) / (0.85 - E)), "2, P2 between": dict(A=1.15 - E, one=1.25 + E),
          "4": dict(A=1.15 + E, one=1.25 + E), "P3 between, P2 holds": dict(one=1.01), "P3 between": dict(A=1.2, one=0.8 + E), "5": dict(B=0.95 + E), "6": dict(C=0.75 + E), "6, P1 without a verdict": dict(rise=1 - E),
          "1, clash": dict(one=0.8 - E, A=0.85 - E, late=2.0), "3, clash": dict(one=0.8 - E, A=1.15 + E, late=0.5)}
# amendment 17: full passes' error over f at the works of the short timing only -> P3 by the long timing, f, P3 by the short one, what counts
TIMINGS = {"1": (("holds", 1.01, "between", "between"), ("holds", 1.7, "against", "between"), ("holds", 0.9, "holds", "holds")), "2": (("against", 0.99, "between", "between"), ("against", 0.5, "holds", "between"), ("against", 1.1, "against", "against"))}


def text(j, x):
    """The program's lines for one run: an error that hangs on the way, the game and the seed, and on the work only for the rise"""
    rows = ["run_id,game,engine,rule,estimator,batch,seed,steps,touches,seconds,nash_conv,nash_conv_last,value,nc_mode"]
    way, part, size = j["way"], j["part"], 1 + sum(map(ord, j["key"])) % 7
    sampled = way in C.SAMPLED or way == "control"
    for seed, luck in ((1, 2.0), (2, 0.5), (3, 3.0), (4, 1 / 3)) if sampled else ((0, 1.0),):
        for t in sorted({t for t in j["marks"].values() if t >= 1}):
            if sampled:
                # `late`: every move's error at the works that belong to a time and aren't its 3, 10 or 30, so that equal time and equal work can differ
                late = x.get("late", 1) if part == "A" and t not in [j["marks"].get(m) for m in ("w3", "w10", "w30")] else 1
                e = {"one": 1.0, "control": 0.6, "every": x[part] * late}[way] * (x["rise"] if way == "every" and part == "B" and t > 70 * j["nodes"] else 1)
                each = {"one": 7, "every": 20, "control": 20}[way] if part != "A" else 20
                touches, steps = t + seed - 1, (t + seed - 1) // each
            else:
                better = min(1.0, x[part])
                e = {"A": 1 / x["one"], "C": better / x["full_C"], "B": 0.1}[part]
                touches, steps = 2 * t * j["nodes"], t
            rows.append(f"0,{j['game']},lab,r,e,b,{seed},{steps},{touches},0.1,{0.01 * size * luck * e!r},0.5,0.0,plain")
    return "\n".join(rows) + "\n"


def main(folder):
    home, results, long = C.HOME, C.RESULTS, folder / "long"
    shutil.copytree(home / "time", long / "time")
    if not list(home.glob("time/chain-9_*_l0.json")):                       # no long runs yet: made-up ones for one tree, so that their way is rehearsed, too
        for w, ns in (("one", (80, 70, 60)), ("every", (50, 40, 41)), (R.rules()["chains"], (15, 17, 16))):
            C.write(long / f"time/chain-9_{w}_l0.json", json.dumps([[[10 ** 7 * k, 5 * k, 0.01 * k * x * (1 + r / 100)] for k, x in zip((1, 3, 9), ns)] for r in (0, 1, 50)]))
    try:
        C.HOME = long
        js = R.jobs()
    finally:
        C.HOME = home
    print({j["way"]: j["marks"] for j in js if j["key"] == "chain-391-9"})
    used = json.loads((results / "t70-rule.json").read_text())
    for name, change in SCENES.items():
        x, f = HOLDS | change, folder / name.replace(",", "").replace(" ", "-")
        (f / "results").mkdir(parents=True)
        shutil.copy(results / "t70-games.csv", f / "results")
        # amendment 12, on the side: in scene 1 the used chains' better way is made the one that doesn't reach 0.8
        C.write(f / "results/t70-rule.json", json.dumps(used))
        shutil.copytree(long / "time", f / "time")
        try:
            C.HOME, C.RESULTS = f, f / "results"
            for j in js:
                p = R.file(j)
                C.write(p, text(j, x))
                C.write(p.with_suffix(".json"), json.dumps(j))
            C.table(f / "results/t70-readings.csv", [r for j in js for r in R.read(j)])
            d = N.load()
            first = "every" if x["A"] * x.get("late", 1) < 1 else "one"
            found, _ = N.judge(d, first)
            other, _ = N.judge(d, {"one": "every", "every": "one"}[first])
            found["by_passes"] = N.by_passes(d)
            for by_long, k, by_short, counts in TIMINGS.get(name, ()):
                z = d.copy()
                z.loc[(z.way == "full") & (z.part == "A") & z.mark.isin(N.SHORT), "nash_conv"] /= k
                z, _ = N.judge(z, first)
                assert (z["P3_long_timing"], z["P3_short_timing"], z["P3"]) == (by_long, by_short, counts), z
                print(f"  amendment 17: {by_long} by the long timing, {by_short} by the short one: {z['P3']} -> row {z['row']}")
            C.write(f / "results/t70-verdicts.json", json.dumps(found))
        finally:
            C.HOME, C.RESULTS = home, results
        v = found["numbers"]
        assert found["row"] == name, (name, found)
        want = {"P1 B": x["B"], "P1 C": x["C"], "P2": x["A"], "P3 one": x["one"], "P3 every": x["one"] * x["A"] * x.get("late", 1), f"P3 on C, {found['better_on_C']}": x["full_C"]}
        assert all(abs(v[k] / w - 1) < 1e-9 for k, w in want.items()), (v, want)
        if found["P3"] == "holds":
            assert (other["P3"] == "between") == (max(v["P3 one"], v["P3 every"]) > 0.8), other
        O.HOME, O.RESULTS = f.as_posix(), (f / "results").as_posix()
        try:
            O.main()
        except SystemExit as e:
            assert not e.code
        print(f"scene '{name}': {found['P1']}, {found['P2']}, {found['P3']} -> row {found['row']}: {found['says']}; with the other way as the used chains' better one P3 is '{other['P3']}'", flush=True)
        shutil.rmtree(f)
    shutil.rmtree(long)


if __name__ == "__main__":
    C.begin("rehearsal")
    with C.lock(60):
        main(Path(sys.argv[1]))
