"""Topics 71 and 72: the exact and the sampled rule on the fresh games            (C:/Users/Sam/.venvs/cfr-lab)

    python t71_solve.py time          both on the used game leduc:ranks=4:cap=1, and the price for all
    python t71_solve.py run TOPIC     what is missing -> HOME/solved/GAME.csv, and all together -> results/TOPIC-solved.csv
    python t71_solve.py again TOPIC N    the first N games once more, compared letter by letter but for the seconds

EXACT. UC on three copies of a game (payoffs times 1 + k * 1e-10, k = 1, 2, 3), up to LIMIT passes. The errors are read every 2% of the passes from pass 10 on (117 a factor of ten). SOLVED at the first reading where the
better of the answer and the last strategy is at 1e-11 of the payoff range or less. A game's passes are the median of its copies; a copy that isn't solved enters at LIMIT. `open5000`: the median copy isn't solved by pass 5,000.
SAMPLED. One path (`one`) and every move (`every`), as in topic 70: rule dcfr:2:0.5:1, batch 1000/hold:10, 10^7 nodes, seeds 1 to 4. The average strategy's NashConv over the range, not below 1e-12. A game's error is the geometric mean of
the four.
"""

import csv
import io
import math
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C
import t71_games as G
import t72_core as K

LIMIT, SOLVED, FLOOR, NODES = 50_000, 1e-11, 1e-12, 10_000_000
COLUMNS = ("rule", "copy", "steps", "touches", "nash_conv", "nash_conv_last", "seconds")


def solve(game, range_, out):
    rows = []
    for k in (1, 2, 3):
        text = C.program("run", "--games", f"{game}+scale:{1 + k * 1e-10:.10f}", "--algos", C.UC, "--est", "full", "--steps", LIMIT, "--first", 10, "--points", 117, "--stop", repr(SOLVED * range_), "--jobs", 1)
        new = {r["steps"]: r for r in G.csv_rows(text)}                      # a restart check counts as a pass, so two readings can fall on the same one; then they are the same
        rows += [dict(r, rule="UC", copy=k) for r in new.values()]
    for way, est in C.SAMPLED.items():
        text = C.program("run", "--games", game, "--algos", C.RULE, "--est", est, "--batch", C.BATCH, "--seeds", "1-4", "--touches", NODES, "--first", NODES, "--points", 1, "--jobs", 1)
        new = [dict(r, rule=way, copy=r["seed"]) for r in G.csv_rows(text)]
        assert [r["copy"] for r in new] == ["1", "2", "3", "4"] and all(int(r["touches"]) >= NODES for r in new)
        rows += new
    C.table(out, rows, COLUMNS)


def read(path, range_):
    """One game's numbers"""
    rows, out = C.rows_of(path), {}
    for k in (1, 2, 3):
        d = [(int(r["steps"]), min(float(r["nash_conv"]), float(r["nash_conv_last"])) / range_) for r in rows if (r["rule"], r["copy"]) == ("UC", str(k))]
        assert d and [s for s, _ in d] == sorted({s for s, _ in d})
        out[f"passes{k}"] = next((s for s, x in d if x <= SOLVED), "")
        assert out[f"passes{k}"] != "" or d[-1][0] >= LIMIT, (path, k, d[-1])
        out[f"end{k}"] = d[-1][1]
    each = sorted(LIMIT if out[f"passes{k}"] == "" else out[f"passes{k}"] for k in (1, 2, 3))
    out |= dict(passes=each[1], unsolved=int(sum(out[f"passes{k}"] == "" for k in (1, 2, 3)) >= 2), open5000=int(each[1] > 5000))
    for way in C.SAMPLED:
        x = [max(float(r["nash_conv"]) / range_, FLOOR) for r in rows if r["rule"] == way]
        assert len(x) == 4
        out |= {f"{way}{s}": v for s, v in enumerate(x, 1)} | {way: math.exp(sum(map(math.log, x)) / 4)}
    return out


def games(topic):
    """[(what names the row, the game, its range)]"""
    rows = C.rows_of(G.TABLE if topic == "t71" else K.TABLE)
    keys = ("pair", "seed", "mode") if topic == "t71" else ("kind", "seed")
    return [({k: r[k] for k in keys}, r["game"], float(r["range"])) for r in rows if r["dropped"] == ""]


def file(game, folder="solved"):
    return C.HOME / folder / f"{C.file_of(game)}.csv"


def run(topic):
    all_ = games(topic)
    todo = [(g, r) for _, g, r in all_ if not file(g).exists()]
    C.turns(todo, lambda j: solve(*j, file(j[0])), 8)
    rows = [dict(key, game=g, range=r, **read(file(g), r)) for key, g, r in all_]
    C.table(C.RESULTS / f"{topic}-solved.csv", rows)
    print(f"{len(rows)} games solved -> results/{topic}-solved.csv")


def again(topic, n):
    ok = []
    drop = lambda p: [{k: v for k, v in r.items() if k != "seconds"} for r in C.rows_of(p)]      # noqa: E731
    for _, g, r in games(topic)[:int(n)]:
        with C.lock(20):
            solve(g, r, file(g, "again"))
        ok.append(drop(file(g, "again")) == drop(file(g)))
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)} games the same, every reading")
    return all(ok)


def time_():
    """On used games, with the readings of the real runs"""
    import time
    for g, range_ in ((G.BASE, 14.0), (K.CARDS.format(1, 3), 14.0), ("liars-dice:4", 2.0), ("goofspiel:4:info=winners", 2.0)):
        with C.lock(20), tempfile.TemporaryDirectory(dir=C.HOME) as d:
            a = C.JOB.seconds()
            solve(g, range_, Path(d) / "x.csv")
            x = read(Path(d) / "x.csv", range_)
            print(f"{g}: {C.JOB.seconds() - a:.1f} core-seconds; UC {x['passes']} passes, one path {x['one']:.1e}, every move {x['every']:.1e}", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(time=time_, run=run, again=again)
    if what not in stages:
        sys.exit(__doc__)
    C.use(rest[0] if rest else "t71")
    C.begin(f"solve {what} {' '.join(rest)}")
    sys.exit(stages[what](*rest) is False)
