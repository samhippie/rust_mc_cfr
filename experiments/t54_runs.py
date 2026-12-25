"""Topic 54: does a small network lose a right answer that nobody tests any more? The runs

    python experiments/t54_runs.py time        twenty runs of the pilot's cell for 20 passes: seconds a run. Kept nowhere, prints no result
    python experiments/t54_runs.py pilot       the cell h020. Then t54_tables.py pilot, which says how it goes on
    python experiments/t54_runs.py three       the version with three doors of kind A, only if the pilot opened at most 3
    python experiments/t54_runs.py again       both cells once more, compared bit for bit
    python experiments/t54_runs.py status

The pilot opened 1 of 20 and three doors 3 of 20. Both are at most 3, so by the plan the topic ended there: the ten other cells were never run and have no command here.

Plan and amendments: research_topics_6/54-the-guard-who-forgets.md in claude-scratch. Games: t54_games.py. Trainer: t45_learn.py through t54_learn.py; topic 45's network, 50,000 games and
32 steps a pass, 1,000 passes, seeds 1 to 20 side by side in one process, averaged weights (0.99 from pass 200) beside. A CELL is HOME/cells/NAME.csv with .f64 and .json. Finished cells
aren't made again, so every call can be ended and repeated.

PROCESSES. Idle priority, one thread and one core each (logical processors 16 and 18), no graphics card. Two at a time, one while another session trains: a Python process that names its
folders, or a training log that still grows (topic 51's look at the machine, asked before every start). Nothing starts that would probably cross 1.2 core-hours, tests included.
"""

import json
import msvcrt
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t54_games as S
import t51_runs as R                                                        # only its look at the machine; nothing of topic 51 is written

HOME, ROOT, TORCH = S.HOME, R.S.ROOT, R.G.TORCH
CELLS, AGAIN, LEARN = HOME / "cells", HOME / "again", ROOT / "experiments/t54_learn.py"
SEEDS, PASSES, AVG, CORES = ",".join(map(str, range(1, 21))), 1000, "avg:0.99,avg_from:200", (16, 18)
MOST, FIRST_GUESS = 1.2 * 3600, 240                                         # core-seconds
PILOT, THREE = {"h020": ("h020", "")}, {"three-h020": ("three-h020", "")}   # name: (game, settings beside the usual ones)


class Meter(R.G.Meter):
    """Core-seconds of this process and everything it starts, in this topic's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    """Every call of this driver, and tests.json: core-seconds of the tests, entered by hand"""
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def allowed():
    """Two processes, or one while another session trains; and why"""
    there, log = R.trainers(), R.log()
    return (1, f"another session trains ({', '.join(map(str, there)) or log.parent.name})") if there or log else (2, "nobody else trains")


def arguments(name, game, settings, folder, passes=PASSES):
    return [folder / name, S.path(game), SEEDS, passes, f"{name}={','.join(filter(None, [settings, AVG]))}"]


def run(cells, folder, meter, passes=PASSES):
    folder.mkdir(parents=True, exist_ok=True)
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    running, said, why, took = {}, None, None, HOME / "took.json"
    while True:
        for name, (p, begun, _) in list(running.items()):
            if p.poll() is None:
                continue
            text = p.communicate()
            del running[name]
            if p.returncode or not (folder / f"{name}.csv").exists():
                why = f"{name} failed: {text[0][-300:]} {text[1][-900:]}"
                continue
            cpu = float(text[0].rsplit("cpu ", 1)[1])
            print(f"  {name}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
            if passes == PASSES:
                old = json.loads(took.read_text()) if took.exists() else {}
                took.write_text(json.dumps(old | {name: cpu}))
        meter.write()
        left = [c for c in cells if not (folder / f"{c}.csv").exists() and c not in running]
        if (why or not left) and not running:
            break
        if left and not why:
            n, text = allowed()
            if (n, text) != said:
                said = n, text
                print(f"  {time.strftime('%H:%M:%S')} {text}: at most {n} of ours", flush=True)
            if len(running) < n:
                price = max([FIRST_GUESS, *(json.loads(took.read_text()).values() if took.exists() else ())]) * passes / PASSES
                if spent() + price * (len(running) + 1) > MOST:
                    why = f"{left[0]} would probably cross {MOST / 3600:g} core-hours"
                    continue
                core = next(c for c in CORES if c not in [x[2] for x in running.values()])
                game, settings = cells[left[0]]
                p = subprocess.Popen([TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, arguments(left[0], game, settings, folder, passes))], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     creationflags=0x40, env=environ | dict(T54_CORE=str(core)))
                running[left[0]] = p, time.time(), core
                continue
        time.sleep(2)
    print(f"{sum((folder / f'{c}.csv').exists() for c in cells)} of {len(cells)} cells there, {spent() / 60:.1f} core-minutes in all; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return not why


def again(meter):
    run(PILOT | THREE, AGAIN, meter)
    for name in PILOT | THREE:
        a, b = (([x.rsplit(",", 1)[0] for x in open(f / f"{name}.csv")], (f / f"{name}.f64").read_bytes()) for f in (CELLS, AGAIN))
        print(f"{name}: {len(a[0]) - 1} readings {'the same bit for bit' if a[0] == b[0] else 'NOT the same'}, {len(a[1]) // 8:,} stored numbers {'the same bit for bit' if a[1] == b[1] else 'NOT the same'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("time", "pilot", "three", "again", "status"):
        sys.exit(__doc__)
    if what == "status":
        sys.exit(f"{len(list(CELLS.glob('*.csv')))} cells, {spent() / 60:.1f} core-minutes; {allowed()[1]}")
    R.G.idle()
    HOME.mkdir(parents=True, exist_ok=True)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time
    except OSError:
        sys.exit("another call of this driver is running")
    m = Meter(what)
    if what == "time":
        (HOME / "timing/h020.csv").unlink(missing_ok=True)
        run(PILOT, HOME / "timing", m, 20)
    elif what == "again":
        again(m)
    elif what == "three" and json.loads((HOME / "go.json").read_text())["go"] != "try three doors" and not (CELLS / "three-h020.csv").exists():
        sys.exit("the pilot hasn't asked for it")
    else:
        run(PILOT if what == "pilot" else THREE, CELLS, m)
