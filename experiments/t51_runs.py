"""Topic 51: what makes a game hard for a small network? The runs

    python experiments/t51_runs.py time        one part of each kind on the first draw, one after the other: seconds, and a price for the whole. Prints no result
    python experiments/t51_runs.py first       the first five draws in all arms
    python experiments/t51_runs.py spreads     from them ONLY the spreads between draws that the plan asks for, and whether to go on
    python experiments/t51_runs.py rest        the others; only if `spreads` said so
    python experiments/t51_runs.py holes       hole factors of all network runs (t51_learn.py)
    python experiments/t51_runs.py again       one part of each learner once more, compared bit for bit
    python experiments/t51_runs.py status

With `v1` behind the command it is the first, stopped version (t51_games.py). Plan and amendments: research_topics_5/51-what-makes-a-game-hard-for-a-network.md in claude-scratch. Games: t51_games.py. Trainer: t45_learn.py through t51_learn.py, 1,000 passes,
seeds 1 and 2 side by side, averaged weights beside every run. Tables and verdicts: t51_tables.py. A part is one arm on one game: HOME/parts/SEED-CARDS-RAISES-ARM.csv
(readings), .f64 and .json (policies after every 100th pass, of the network and of its averaged weights). Finished parts aren't made again, so every call can be ended and repeated.

ARMS. `practice`: 43 games an infoset and pass (GAMES). `table`: the same with a table. `games`: 61,920 games (first version 50,000) on the three smaller shapes; on the largest
`practice` stands for it.
`plain` and `share`: the largest shape with a pull of 0.027, the second with 5% uniform play in the copy. The exact update for lag, holes and exact play always has the pull 0.1.

PROCESSES. All at idle priority, one thread and one core each (without that two parts were each 40% slower than one alone), no graphics card. At most two until 03:25, then four, but two again while the ML session's training logs or something else on this
machine uses more than two cores, and while a Python process of the ML session is there (its command line names randbats9 or pokesim-learner), logging or not. A training without a level: nothing starts until ours have ended and it has done six more iterations, whose median is its level. If the median
of its last six is more than 5% above that, the driver stops. It also stops if the next part would probably cross 4 core-hours.
"""

import ctypes
import json
import msvcrt
import os
import subprocess
import sys
import time
from ctypes import wintypes

import t51_games as S                                                       # first

import numpy as np
import pandas as pd

G, HOME, RESULTS, SHAPES = S.G, S.HOME, S.RESULTS, S.SHAPES
LEARN, PARTS, EXACT, HOLES, AGAIN = S.ROOT / "experiments/t51_learn.py", HOME / "parts", HOME / "exact", HOME / "holes", HOME / "again"
GAMES = S.PRACTICE
LARGEST, SMALLER, SEEDS, PASSES, FIRST = (5, 3), [(3, 1), (5, 1), (3, 3)], (1, 2), 1000, 5
AVG = "avg:0.99,avg_from:200"
ARMS = {"practice": SHAPES, "table": SHAPES, "games": SMALLER, "plain": [LARGEST], "share": [LARGEST]}
CORES = (16, 18, 20, 22)                                                    # logical processors, each on a core of its own
EARLY = (3, 25)                                                             # until then two processes


def games_of(arm, shape):
    return S.EQUAL if arm == "games" else GAMES[shape]


def settings(arm, shape):
    return {"practice": "", "table": "kind:table,", "games": "", "plain": "alpha:0.027,", "share": "alpha:0.027,share:0.05,"}[arm] + f"games:{games_of(arm, shape)},{AVG}"


def stem(seed, shape, arm, folder=PARTS):
    return folder / f"{seed}-{shape[0]}-{shape[1]}-{arm}"


def exact_of(seed, shape):
    return EXACT / f"{seed}-{shape[0]}-{shape[1]}"


def jobs(seeds, folder=PARTS, only=None):
    """(finished file, kind, arguments): a draw's exact updates, then its parts, the dearest first"""
    out = []
    for s in seeds:
        out += [(exact_of(s, k).with_suffix(".csv"), ("exact", k), ("exact", exact_of(s, k), S.json_of(s, k)), None) for k in reversed(SHAPES)]
        for arm in ("practice", "plain", "share", "table", "games"):
            for k in reversed(ARMS[arm]):
                if only is None or (arm, k) in only:
                    p = stem(s, k, arm, folder)
                    out.append((p.with_suffix(".csv"), (arm, k), ("train", p, S.json_of(s, k), exact_of(s, k).with_suffix(".pt"), ",".join(map(str, SEEDS)), PASSES, f"{arm}={settings(arm, k)}"), exact_of(s, k).with_suffix(".csv")))
    return out


# ---------------------------------------------------------------- the machine


def log():
    """The log of the ML session's training if its last line isn't older than 3 minutes or 4 iterations"""
    logs = sorted(S.G.RUNS.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime)
    if logs and (lines := logs[-1].read_text().splitlines()):
        return logs[-1] if time.time() - logs[-1].stat().st_mtime < max(180, 4 * json.loads(lines[-1]).get("iter_s", 0)) else None


def iterations(p):
    return [x["iter_s"] for x in map(json.loads, p.read_text().splitlines()) if "iter_s" in x]


class Snapshot(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD), ("parent", wintypes.DWORD),
                ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("name", ctypes.c_wchar * 260)]


def processes():
    """{pid: (parent, name)} of everything that runs; only a look"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype, k.CreateToolhelp32Snapshot.argtypes = ctypes.c_void_p, [wintypes.DWORD, wintypes.DWORD]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Snapshot)]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    h, x, out = k.CreateToolhelp32Snapshot(2, 0), Snapshot(size=ctypes.sizeof(Snapshot)), {}
    more = k.Process32FirstW(h, ctypes.byref(x))
    while more:
        out[x.pid] = x.parent, x.name.lower()
        more = k.Process32NextW(h, ctypes.byref(x))
    k.CloseHandle(h)
    assert os.getpid() in out
    return out


LINES, THEIRS = {}, ("randbats9", "pokesim-learner")                       # the second one covers pokesim-learner-recipes


def trainers(match=THEIRS):
    """Python processes that aren't this driver's and whose command line names the ML session's folders: {pid: command line}. A command line is asked for once a process"""
    now = processes()

    def ours(pid):
        seen = set()
        while pid in now and pid not in seen:
            if pid == os.getpid():
                return True
            seen.add(pid)
            pid = now[pid][0]
        return False
    others = [p for p, (_, name) in now.items() if name.startswith("py") and not ours(p)]
    for p in [p for p in LINES if p not in others]:
        del LINES[p]
    if new := [p for p in others if p not in LINES]:
        ask = "Get-CimInstance Win32_Process -Filter '" + " or ".join(f"ProcessId={p}" for p in new) + "' | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
        text = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ask], capture_output=True, text=True, creationflags=S.IDLE).stdout
        LINES.update({int(a): b.replace("\\", "/").lower() for a, _, b in (x.partition("\t") for x in text.splitlines()) if a.strip().isdigit()})
    return {p: LINES[p] for p in others if any(m in LINES.get(p, "") for m in match)}


class Machine:
    """How many processes of ours may run now, and why none may"""

    def __init__(self, meter):
        self.meter, self.stop, self.alone, self.said, self.others, self.look, self.there = meter, None, None, None, 0.0, 0.0, {}
        self.mark = time.time(), self.busy(), meter.seconds()

    @staticmethod
    def busy():
        a = [wintypes.FILETIME() for _ in range(3)]
        assert ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, a))
        idle, kernel, user = ((x.dwHighDateTime << 32) + x.dwLowDateTime for x in a)
        return (kernel + user - idle) / 1e7

    def tell(self, text):
        if text != self.said:
            self.said = text
            print(f"  {time.strftime('%H:%M:%S')} {text}", flush=True)

    def allowed(self, running):
        now = time.time(), self.busy(), self.meter.seconds()
        if now[0] - self.mark[0] > 30:                                      # what others use, over the last half minute
            self.others = ((now[1] - self.mark[1]) - (now[2] - self.mark[2])) / (now[0] - self.mark[0])
            self.mark = now
        if now[0] - self.look > 25:
            self.look, self.there = now[0], trainers()
        if (p := log()) is not None:
            file = HOME / "levels.json"
            levels, name, x = json.loads(file.read_text()) if file.exists() else {}, p.parent.name, iterations(p)
            if name not in levels:
                if running:
                    self.alone = None
                    self.tell(f"the training {name} has no level: waiting for our parts to end")
                elif self.alone is None or self.alone[0] != name:
                    self.alone = name, len(x) + 1                          # the iteration under way had us in it
                    self.tell(f"taking the level of {name} from its next six iterations")
                elif len(x) >= self.alone[1] + 6:
                    levels[name] = float(np.median(x[self.alone[1]:]))
                    file.write_text(json.dumps(levels))
                    self.begun = name, len(x)
                    self.tell(f"level of {name}: {levels[name]:.2f} s from {x[self.alone[1]:]}")
                return 0
            if getattr(self, "begun", ("", 0))[0] != name:
                self.begun = name, len(x)
            if len(x) >= self.begun[1] + 6 and np.median(x[-6:]) > 1.05 * levels[name]:
                self.stop = f"the training {name} is slow: {x[-6:]}, without us {levels[name]:.2f}"
                return 0
            self.tell(f"the training {name} logs: two processes")
            return 2
        if time.localtime()[3:5] < EARLY:
            return 2
        if self.there:
            self.tell(f"a process of the ML session is there without a log yet ({', '.join(map(str, self.there))}): two processes")
            return 2
        if self.others > 2:
            self.tell(f"others use {self.others:.1f} cores: two processes")
            return 2
        self.tell("nobody else trains: four processes")
        return 4


def took():
    """Core-seconds of the finished parts by kind"""
    f = HOME / "took.csv"
    d = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["kind", "cards", "raises", "part", "cpu", "wall"])
    return d


def price(kind, d):
    x = d[(d.kind == kind[0]) & (d.cards == kind[1][0]) & (d.raises == kind[1][1])].cpu
    if len(x):
        return float(x.mean())
    if kind[0] == "holes":
        return 8
    return {(3, 1): 3, (3, 3): 5, (5, 1): 5, (5, 3): 20}[kind[1]] if kind[0] == "exact" else {(3, 1): 40, (5, 1): 55, (3, 3): 60, (5, 3): 130}[kind[1]]


def run(todo, meter, most=None):
    """The jobs in their order, as many at a time as Machine allows. True if all are there"""
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    machine, running, why, d, last = Machine(meter), {}, None, took(), 0.0
    for f in (PARTS, EXACT, HOLES, AGAIN):
        f.mkdir(parents=True, exist_ok=True)
    while True:
        for out, (p, kind, begun, _) in list(running.items()):
            if p.poll() is None:
                continue
            text = p.communicate()
            del running[out]
            if p.returncode or not out.exists():
                why = f"{out.stem} failed: {text[0][-300:]} {text[1][-900:]}"
                continue
            cpu = float(text[0].rsplit("cpu ", 1)[1])
            row = dict(kind=kind[0], cards=kind[1][0], raises=kind[1][1], part=out.stem, cpu=cpu, wall=round(time.time() - begun, 1))
            d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
            d.to_csv(HOME / "took.csv", index=False)
        if time.time() - last > 5:
            meter.write()
            last = time.time()
        n = min(machine.allowed(len(running)), most or 9)
        why = why or machine.stop
        left = [j for j in todo if not j[0].exists() and j[0] not in running]
        ready = [j for j in left if j[3] is None or j[3].exists()]
        if (why or not left) and not running:
            break
        if not why and ready and len(running) < n:
            out, kind, args, _ = ready[0]
            end = S.spent() + sum(max(0, price(k, d) - (time.time() - b)) for _, k, b, _ in running.values()) + price(kind, d)
            if end > S.MOST:
                why = f"{out.stem} would probably cross {S.MOST / 3600:g} core-hours ({end / 60:.0f} core-minutes)"
                continue
            core = next(c for c in CORES if c not in [x[3] for x in running.values()])
            p = subprocess.Popen([G.TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=S.IDLE, env=environ | dict(T51_CORE=str(core)))
            running[out] = p, kind, time.time(), core
            continue
        time.sleep(0.5)
    meter.write()
    there = sum(j[0].exists() for j in todo)
    print(f"{there} of {len(todo)} parts there, {S.spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return there == len(todo)


# ---------------------------------------------------------------- stages


def forecast(d, seeds):
    return sum(price(j[1], d) for j in jobs(seeds) if not j[0].exists())


def time_(meter):
    s = S.draws()[0]
    done = run(jobs([s]), meter, most=1)
    d = took()
    print(d.groupby(["kind", "cards", "raises"]).agg(cpu=("cpu", "mean"), wall=("wall", "mean"), n=("cpu", "size")).to_string())
    if done:
        print(f"the other draws would take {forecast(d, S.draws()) / 3600:.2f} core-hours, in all {(S.spent() + forecast(d, S.draws())) / 3600:.2f} with what is spent")


def first(meter):
    run(jobs(S.draws()[:FIRST]), meter)


def spreads():
    import t51_tables as T
    T.spreads(S.draws()[:FIRST])


def rest(meter):
    if not (HOME / "go.json").exists() or not json.loads((HOME / "go.json").read_text())["go"]:
        raise SystemExit("`spreads` hasn't said that the rest may run")
    run(jobs(S.draws()), meter)


def holes(meter):
    """One process a draw; its last file marks it as done"""
    HOLES.mkdir(parents=True, exist_ok=True)
    todo = []
    for s in S.draws():
        x = [[str(HOLES / f"{s}-{k[0]}-{k[1]}-{arm}.csv"), str(S.json_of(s, k)), str(exact_of(s, k).with_suffix(".pt")), games_of(arm, k), str(stem(s, k, arm))] for arm in ("practice", "games", "plain", "share") for k in ARMS[arm]]
        (HOLES / f"{s}.json").write_text(json.dumps(x))
        todo.append((HOLES / f"{s}-5-3-share.csv", ("holes", LARGEST), ("many", HOLES / f"{s}.json"), PARTS / f"{s}-5-3-share.csv"))
    run(todo, meter)


def again(meter):
    """One part of the network and one of the table once more"""
    s = S.draws()[FIRST - 1]
    todo = [j for j in jobs([s], AGAIN, only=[("share", LARGEST), ("table", (3, 3)), ("games", (3, 1))]) if j[1][0] != "exact"]
    run(todo, meter)
    for out, *_ in todo:
        old = PARTS / out.name
        lines = [[x.rsplit(",", 1)[0] for x in open(f)] for f in (out, old)]
        same = [lines[0] == lines[1], out.with_suffix(".f64").read_bytes() == old.with_suffix(".f64").read_bytes()]
        print(f"{out.stem}: {len(lines[0]) - 1} lines {'the same bit for bit' if same[0] else 'NOT the same'}, policies {'the same bit for bit' if same[1] else 'NOT the same'}")


def status():
    d, todo = took(), jobs(S.draws())
    print(f"{sum(j[0].exists() for j in todo)} of {len(todo)} parts, {S.spent() / 60:.1f} core-minutes, still {forecast(d, S.draws()) / 60:.0f}; training: {log().parent.name if log() else 'none'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("time", "first", "spreads", "rest", "holes", "again", "status"):
        sys.exit(__doc__)
    G.idle()
    if what in ("status", "spreads"):
        sys.exit({"status": status, "spreads": spreads}[what]())
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    {"time": time_, "first": first, "rest": rest, "holes": holes, "again": again}[what](S.Meter(what))
