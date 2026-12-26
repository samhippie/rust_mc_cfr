"""Topic 70, "When does sampling pay at all?": what its scripts share                                      (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan and amendments: research_topics_9/70-when-does-sampling-pay.md in claude-scratch. Everything runs at idle priority on logical processor 20, one process at a time, under the exclusive lock on byte 0 of
lock20. Nothing computes in a quiet time (quiet_6v6.py) or while HOME/STOP is there, and nothing starts that would run into one. Core-seconds are counted in HOME/cpu.jsonl: each script's own and those of the
programs it started. At MOST the scripts refuse to go on.

WORDS. Work: nodes visited over the tree's nodes. A traversal (`steps` of a sampled run) is one player's. An iteration of full passes (`steps` of a full run) is a pass for each player, so its work is 2.
`seconds`: the program's own clock round its steps alone; making the solver, reading strategies and scoring are left out (src/lab/runner.rs, lab_curve). A checkpoint only reads: average_strategy and
current_strategy take the solver as &self, so one more doesn't change a run (t70_runs.py same compares it).
A MARK is what a reading is for: w3 = work 3, T10 = the time in which one path reaches work 10. A sampled run is read at the first traversal at or past the mark's nodes, full passes after the last whole iteration
that fits. Nothing is interpolated.
A HOLD: ten traversals of a player in a row, after which its strategy moves. A reading of a sampled way with fewer than 10 holds a player doesn't count (amendment 8).
"""

import atexit
import contextlib
import csv
import ctypes
import datetime
import hashlib
import io
import json
import math
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["JOBS"] = "1"
import quiet_6v6

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DATA = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, LOCK = DATA / "t70", DATA / "lock20"
LAB = DATA / "t35/bin/lab-2982ba6+t35.exe"                                 # topic 35's stored program; only called
CORE, IDLE, MOST = 20, 0x40, 0.8 * 3600                                    # core-seconds; 0.4 core-hours are planned
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed

SAMPLED = {"one": "os:0.6+even:all/predict", "every": "es+even:opp/predict"}
RULE, BATCH = "dcfr:2:0.5:1", (1000, 10)
FULL = {"DCFR": "dcfr", "PDCFR+": "pdcfr+", "half": "pdcfr+/guess:cur:1:0.5"}
FLOOR, HOLDS = 1e-12, 10


# ---------------------------------------------------------------- the machine


def quiet(seconds=0.0):
    if (HOME / "STOP").exists():
        return "STOP is there"
    return quiet_6v6.busy(seconds)


def leave_if_quiet(seconds=0.0):
    if why := quiet(seconds):
        print(f"{datetime.datetime.now():%H:%M:%S}: {why}; what is finished stays, start me again later", flush=True)
        sys.exit(3)


def settle():
    """This process and what it starts: idle priority, logical processor 20"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = [ctypes.c_void_p], ctypes.c_uint32
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    me = k.GetCurrentProcess()
    assert k.SetPriorityClass(me, IDLE) and k.SetProcessAffinityMask(me, 1 << CORE) and k.GetPriorityClass(me) == IDLE


_noted = 0.0


def note(what, more=0.0):
    """Adds this process's core-seconds since the last note, and `more` (of a program it started), to the count"""
    global _noted
    now = time.process_time()
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / "cpu.jsonl", "a") as f:
        f.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), what=what, cpu=round(now - _noted + more, 3))) + "\n")
    _noted = now


def spent():
    f = HOME / "cpu.jsonl"
    return sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0.0


def begin(what):
    """Every computing script's first call"""
    leave_if_quiet(30)
    settle()
    if spent() > MOST:
        sys.exit("STOP: 0.8 core-hours are used up")
    atexit.register(lambda: note(what))


_held = False


@contextlib.contextmanager
def lock(seconds):
    """The exclusive lock on byte 0 of lock20, for work of about `seconds`; waits for it"""
    global _held
    if spent() + time.process_time() - _noted + seconds > MOST:
        sys.exit("STOP: this would cross 0.8 core-hours")
    if _held:
        leave_if_quiet()
        yield
        return
    with open(LOCK, "a+b") as f:
        while True:
            leave_if_quiet(1.5 * seconds)
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(1)
        _held = True
        try:
            yield
        finally:
            _held = False
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(1.2)                                                         # so that another one waiting for it gets a turn


@contextlib.contextmanager
def alone(seconds):
    """lock20 and then lock22, so that nothing else of the lab's computes: for timing"""
    with lock(seconds), open(DATA / "lock22", "a+b") as f:
        while True:
            leave_if_quiet(1.5 * seconds)
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def turns(jobs, do, each, part=50, lock=lock):
    """Jobs one after the other, the lock let go every `part` seconds; `each`: a job's seconds, a number or a function; lock=alone for timing"""
    long, n, jobs = each if callable(each) else lambda j: each, 0, list(jobs)
    while jobs:
        with lock(max(part, long(jobs[0]))):
            begun = time.time()
            while jobs and (time.time() - begun < part):
                leave_if_quiet(1.5 * long(jobs[0]))
                do(jobs.pop(0))
                n += 1
        print(f"  {time.strftime('%H:%M:%S')} {n} done, {len(jobs)} to go, {spent():.0f} core-seconds in all", flush=True)


def program(*args, what="program"):
    """Runs the lab's stored program -> its output. Its core-seconds go to the count; `program.memory` is its largest working set in bytes, `program.cpu` its core-seconds"""
    assert not any(h in str(a) for a in args for h in HELD)
    p = subprocess.Popen([str(LAB), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=IDLE)
    out, err = p.communicate()
    if p.returncode:
        raise SystemExit(f"{args}: {err.decode(errors='replace')[-800:]}")
    t, k = [ctypes.c_ulonglong() for _ in range(4)], ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    assert k.GetProcessTimes(int(p._handle), *map(ctypes.byref, t))
    m = (ctypes.c_size_t * 10)()                                            # PROCESS_MEMORY_COUNTERS: size and faults in the first 8 bytes, then the largest working set
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    ctypes.cast(m, ctypes.POINTER(ctypes.c_uint32))[0] = 72
    k.K32GetProcessMemoryInfo(int(p._handle), m, 72)
    program.cpu, program.memory = (t[2].value + t[3].value) / 1e7, m[1]
    note(what, program.cpu)
    return out.decode()


def write(path, text):
    """In one step, so that a file that is there is whole"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def table(path, rows, columns=None):
    out = io.StringIO()
    w = csv.DictWriter(out, columns or list(rows[0]), extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(path, out.getvalue())


# ---------------------------------------------------------------- games


def size(stages):
    """Nodes of a chain game"""
    s = 1
    for _ in range(stages):
        s = 1 + 2 * (1 + 2 * s)
    return 1 + 4 * s


def chain(draw, stages, folder=None):
    """The lab's name of a chain game; writes its tree if it isn't there (topic 44's own code)"""
    p = (folder or HOME / "trees") / f"chain-{draw}-{stages}.tree"
    if not p.exists():
        sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")
        import chain as pilot
        p.parent.mkdir(parents=True, exist_ok=True)
        pilot.write(p.with_suffix(".tmp"), pilot.moves(draw), stages)
        p.with_suffix(".tmp").replace(p)
    return f"file:{p.as_posix()}"


def tree(path):
    """A tree file's nodes (kind, edges, infoset, value), children, chances, players"""
    import numpy as np
    b = Path(path).read_bytes()
    assert b[:8] == b"CFRTREE1"
    k, n, m, i = map(int, np.frombuffer(b, "<u8", 4, 8))
    rec = np.frombuffer(b, np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]), n, 40 + k)
    at = 40 + k + 17 * n
    return rec, np.frombuffer(b, "<u4", m, at), np.frombuffer(b, "<f8", m, at + 4 * m), np.frombuffer(b, "u1", i, at + 12 * m)


def tree_hash(path):
    """t25_curve.tree_id's hash, without its lists: (kind, first edge, edges, infoset) and value of each node, children, chances"""
    import numpy as np
    rec, ch, pr, _ = tree(path)
    e = rec["e"].astype(np.int64)
    first = np.concatenate([[0], np.cumsum(e)[:-1]])
    a = np.stack([rec["k"].astype(np.int64), first, e, rec["i"].astype(np.int64)], axis=1)
    return hashlib.sha256(a.tobytes() + rec["v"].astype("<f8").tobytes() + ch.astype(np.int64).tobytes() + pr.astype("<f8").tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- runs


def marks_of(way, nodes, works, times, speed):
    """{mark: target}: nodes for a sampled way, iterations for full passes. `speed`: ns a node of one path and of this way, a number or one for each T; T marks need it"""
    out, at = {}, lambda w, t: speed[w].get(t, speed[w][min(speed[w])]) if isinstance(speed[w], dict) else speed[w]        # T1 takes T3's
    for w in works:
        out[f"w{w:g}"] = w * nodes if way in SAMPLED or way == "control" else w / 2
    for t in times:
        w = t * at("one", t) / at(way, t)                                   # the work of this way in the time in which one path reaches work t
        out[f"T{t:g}"] = w * nodes if way in SAMPLED or way == "control" else w / 2
    return {k: (math.ceil(x) if way in SAMPLED or way == "control" else math.floor(x + 1e-9)) for k, x in out.items()}


def options(way, targets, batch=BATCH, seeds="1-4", scoring="precise"):
    """The program's options for one way with a checkpoint at each target"""
    t = sorted({x for x in targets if x >= 1})
    assert t, targets
    est = {**SAMPLED, "control": SAMPLED["every"]}
    if way in est:
        head = ["--algos", RULE, "--est", est[way], "--batch", f"{batch[0]}/hold:{batch[1]}", "--seeds", seeds, "--touches", t[-1]]
    else:
        head = ["--algos", FULL[way], "--est", "full", "--steps", t[-1]]
    return [*head, "--first", t[-1], "--points", 1, *(["--at", ",".join(map(str, t[:-1]))] if t[:-1] else []), "--jobs", 1, "--nc", scoring]


def rows_of(text):
    return list(csv.DictReader(x for x in text.splitlines() if x and not x.startswith("#")))


def readings(rows, way, marks, nodes, hold=BATCH[1]):
    """One row a seed and mark. A target below one step has no reading. `holds`: a player's, None for full passes; `counts`: whether amendment 8 lets the reading count"""
    out = []
    for seed in sorted({r["seed"] for r in rows}, key=int):
        own = sorted((r for r in rows if r["seed"] == seed), key=lambda r: int(r["touches"]))
        for m, target in marks.items():
            if target < 1:
                continue
            sampled = way in SAMPLED or way == "control"
            r = next((r for r in own if int(r["touches" if sampled else "steps"]) >= target), None)
            assert r is not None, (way, m, target)
            steps, touches = int(r["steps"]), int(r["touches"])
            assert sampled or (steps == target and touches == 2 * steps * nodes)
            holds = steps // (2 * hold) if sampled else None
            out.append(dict(way=way, seed=int(seed) if sampled else 0, mark=m, target=target, steps=steps, touches=touches, work=touches / nodes, holds=holds, counts=int(not sampled or holds >= HOLDS),
                            nash_conv=float(r["nash_conv"]), nash_conv_last=float(r["nash_conv_last"]), seconds=float(r["seconds"])))
    return out
