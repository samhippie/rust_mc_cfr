"""Topic 53: the runs of parts 2 and 3

    python experiments/t53_runs.py time      the smallest and the largest game of each family with all their parts: seconds, and a price for the rest. Prints no result
    python experiments/t53_runs.py main      all other games of part 2, then part 3's
    python experiments/t53_runs.py again     one network and one table of each family once more, each in a process of its own, compared bit for bit
    python experiments/t53_runs.py status

Plan and amendments: research_topics_6/53-hard-for-every-player.md in claude-scratch. Games: t53_games.py. Learner: t53_learn.py with the pinned trainer. A job is one game with all its parts in one
process: the exact update, the network, the table (not in part 3), holes, and the errors without folds and of uniform play. HOME/parts/GAME-net.csv (readings), .f64 and .json (policies after every
100th pass, of the last weights and of the averaged ones). What is there isn't made again, so every call can be ended and repeated.

SETTINGS. net: two layers of 64, pull 0.1, a copy after every 100th pass, 50,000 games and 32 steps a pass, rate 0.001 falling to a tenth. table: the same with rate 0.003333. Seeds 1 and 2 side by
side, 1,000 passes, averaged weights (0.99, from pass 200) beside both.

PROCESSES. Idle priority, one thread and one core each, no graphics card. Two at a time, or as many as T53_MOST says (only after the coordinating session's yes); one while another session trains: a Python process whose
command line names randbats9 or pokesim-learner, or a training log that is still being written. Before each job this is looked at. Nothing starts that would probably cross 2 core-hours for parts 2
and 3 together, the choice of the games included.
"""

import json
import msvcrt
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import t53_games as S                                                       # first

import numpy as np
import pandas as pd

G, HOME, LEARN = S.G, S.HOME, S.LEARN
PARTS, EXACT, HOLES, BESIDE, SIGNS, AGAIN, JOBS = (HOME / x for x in ("parts", "exact", "holes", "beside", "signs", "again", "jobs"))
SEEDS, PASSES, GAMES = (1, 2), 1000, 50_000
AVG = "avg:0.99,avg_from:200"
SETTINGS = {"net": f"games:{GAMES},{AVG}", "table": f"kind:table,games:{GAMES},{AVG}"}
MOST = int(os.environ.get("T53_MOST", 2))
CORES = tuple(map(int, os.environ["T53_CORES"].split(","))) if "T53_CORES" in os.environ else (*S.CORES, 16, 18)
FIRST_GUESS = 400                                                           # core-seconds of a job before any is timed


def stem(game, what, folder=PARTS):
    return folder / f"{S.file_of(game)}-{what}"


def train(game, what, folder=PARTS):
    p = stem(game, what, folder)
    return dict(name=p.name, kind="train", out=str(p) + ".csv", args=[str(p), str(S.json_of(game)), str(EXACT / S.file_of(game)) + ".pt", ",".join(map(str, SEEDS)), PASSES, f"{what}={SETTINGS[what]}"])


def job(game, table, card):
    """All parts of one game. card: ranks, rounds and cap of a poker game"""
    f, path = S.file_of(game), str(S.json_of(game))
    whats = ("net", "table") if table else ("net",)
    exact = dict(name=f"{f}-exact", kind="exact", out=str(EXACT / f) + ".csv", args=[str(EXACT / f), path])
    holes = [dict(name=f"{f}-{w}-holes", kind="holes", out=str(HOLES / f"{f}-{w}.csv"), args=[str(HOLES / f"{f}-{w}.csv"), path, str(EXACT / f) + ".pt", GAMES, str(stem(game, w))]) for w in whats]
    beside = dict(name=f"{f}-beside", kind="beside", out=str(BESIDE / f"{f}.csv"), args=[str(BESIDE / f"{f}.csv"), path, *([w, str(stem(game, w))] for w in whats)])
    sign = [dict(name=f"{f}-signs", kind="one_sign", out=str(SIGNS / f"{f}.json"), args=[str(SIGNS / f"{f}.json"), path, str(EXACT / f), card])] if card else []
    return [exact, *(train(game, w) for w in whats), *holes, beside, *sign]


def card_of(rules):
    import re
    return {k: int(re.search(rf"\b{k}: (\d+)", rules)[1]) for k in ("ranks", "rounds", "cap")} if "ranks" in rules else None


def games(part=None):
    """[(part, family, nodes, game, its parts)]"""
    out = [(2, r.family, r.nodes, r.game, job(r.game, True, card_of(r.rules))) for r in pd.read_csv(S.TABLE).itertuples()]
    if S.CHOSEN.exists() and len(c := pd.read_csv(S.CHOSEN)) >= S.ENOUGH:
        out += [(3, "signs", r.nodes, r.game, job(r.game, False, None)) for r in c.itertuples()]
    return [x for x in out if part in (None, x[0])]


def missing(parts):
    return [p for p in parts if not os.path.exists(p["out"])]


# ---------------------------------------------------------------- the price


def took():
    f = HOME / "took.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["part", "family", "nodes", "game", "cpu", "wall", "whole"])


def price(x, d):
    """Core-seconds of one game: a straight line in the nodes through the family's finished whole games. Part 3's have no table: 0.7 of a signal game's"""
    part, family, nodes, *_ = x
    d = d[(d.whole == True) & (d.family == ("signal" if part == 3 else family)) & (d.part == 2)]             # noqa: E712
    if not len(d):
        return FIRST_GUESS
    if d.nodes.nunique() > 1:
        slope, level = np.polyfit(d.nodes.astype(float), d.cpu.astype(float), 1)
        y = max(level + slope * nodes, d.cpu.min() / 2)
    else:
        y = d.cpu.mean()
    return y * (0.7 if part == 3 else 1)


# ---------------------------------------------------------------- the machine


def allowed():
    import t51_runs as R
    if there := R.trainers():
        return 1, f"a process of another session trains ({', '.join(map(str, there))})"
    if (p := R.log()) is not None:
        return 1, f"the training {p.parent.name} logs"
    return MOST, "nobody else trains"


def run(todo, meter, most=None):
    """The games in their order. True if all their parts are there"""
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    for f in (PARTS, EXACT, HOLES, BESIDE, SIGNS, AGAIN, JOBS):
        f.mkdir(parents=True, exist_ok=True)
    running, why, d, last, looked, n, said = {}, None, took(), 0.0, 0.0, 0, None
    queue = [x for x in todo if missing(x[4])]
    while queue or running:
        for name, (p, x, begun, core, whole) in list(running.items()):
            if p.poll() is None:
                continue
            text = p.communicate()
            del running[name]
            if p.returncode or missing(x[4]):
                why = f"{name} failed: {text[0][-300:]} {text[1][-900:]}"
                continue
            row = dict(part=x[0], family=x[1], nodes=x[2], game=x[3], cpu=float(text[0].rsplit("cpu ", 1)[1]), wall=round(time.time() - begun, 1), whole=whole)
            row |= {"s_" + (k := q.split()[1]).rsplit("-", 1)[1]: float(q.split()[2]) for q in text[0].splitlines() if q.startswith("part ") and not q.split()[1].endswith("-holes")}
            d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
            d.to_csv(HOME / "took.csv", index=False)
            print(f"  {time.strftime('%H:%M:%S')} {x[1]} {x[2]} nodes: {row['cpu']:.0f} core-seconds; {len(queue)} waiting, {S.spent() / 60:.1f} core-minutes in all", flush=True)
        if time.time() - last > 5:
            meter.write()
            last = time.time()
        if time.time() - looked > 20 or queue and len(running) < n:
            n, text = allowed()
            looked = time.time()
            if text != said:
                said = text
                print(f"  {time.strftime('%H:%M:%S')} {text}: {n} at a time", flush=True)
            n = min(n, most or n)
        if why and not running:
            break
        if not why and queue and len(running) < n:
            x = queue[0]
            end = S.spent() + sum(max(0, price(y, d) - (time.time() - b)) for _, y, b, _, _ in running.values()) + price(x, d)
            if end > S.MOST:
                why = f"{x[3]} would probably cross {S.MOST / 3600:g} core-hours ({end / 60:.0f} core-minutes)"
                continue
            queue.pop(0)
            core = next(c for c in CORES if c not in [y[3] for y in running.values()])
            f = JOBS / f"{S.file_of(x[3])}{'-again' if x[0] == 0 else ''}.json"
            f.write_text(json.dumps(x[4]))
            whole = len(missing(x[4])) == len(x[4])
            p = subprocess.Popen([G.TORCH, "-B", "-W", "ignore", str(LEARN), "work", str(f)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=S.IDLE, env=environ | dict(T51_CORE=str(core)))
            running[f.stem] = p, x, time.time(), core, whole
            continue
        time.sleep(0.5)
    meter.write()
    there = sum(not missing(x[4]) for x in todo)
    print(f"{there} of {len(todo)} games there, {S.spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return there == len(todo)


# ---------------------------------------------------------------- stages


def forecast(d):
    return sum(price(x, d) for x in games() if missing(x[4]))


def time_(meter):
    x = games(2)
    ends = [y for f in S.FAMILIES for y in (min((z for z in x if z[1] == f), key=lambda z: z[2]), max((z for z in x if z[1] == f), key=lambda z: z[2]))]
    if run(ends, meter):
        d = took()
        print(d.drop(columns=["game", "whole"]).to_string(index=False))
        print(f"the rest would take {forecast(d) / 3600:.2f} core-hours, in all {(S.spent() + forecast(d)) / 3600:.2f} with the {S.spent() / 3600:.2f} that are spent")


def main(meter):
    if len(took()) < 2 * len(S.FAMILIES):
        raise SystemExit("`time` comes first")
    order = sorted(games(2), key=lambda x: -x[2]) + games(3)                # the dearest first, so that two processes end together
    if order[-1][0] == 2:
        print("part 3 has no games")
    run(order, meter)


def again(meter):
    """The middle game of each family: network and table alone, in a process of their own"""
    todo = []
    for f in S.FAMILIES:
        x = sorted((z for z in games(2) if z[1] == f), key=lambda z: z[2])[S.QUOTA // 2]
        todo += [(0, f, x[2], x[3], [train(x[3], w, AGAIN)]) for w in (("net", "table") if f == "duel" else ("net",) if f == "signal" else ("table",))]
    for x in todo:                                                          # one after the other: two jobs of one game would share a file
        run([x], meter)
        new = x[4][0]["out"][:-4]
        old = str(PARTS / os.path.basename(new))
        lines = [[y.rsplit(",", 1)[0] for y in open(f + ".csv")] for f in (new, old)]                        # the last column is the time
        same = lines[0] == lines[1], open(new + ".f64", "rb").read() == open(old + ".f64", "rb").read()
        print(f"{os.path.basename(new)}: {len(lines[0]) - 1} lines {'the same bit for bit' if same[0] else 'NOT the same'}, policies {'the same bit for bit' if same[1] else 'NOT the same'}", flush=True)


def status():
    x = games()
    print(f"{sum(not missing(y[4]) for y in x)} of {len(x)} games, {S.spent() / 60:.1f} core-minutes, still {forecast(took()) / 60:.0f}; {allowed()[1]}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("time", "main", "again", "status"):
        sys.exit(__doc__)
    G.idle()
    if what == "status":
        sys.exit(status())
    S.pin(*CORES[:MOST])
    HOME.mkdir(exist_ok=True)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    {"time": time_, "main": main, "again": again}[what](S.Meter(what))
