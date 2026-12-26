"""Topic 67, "The smallest games in which a player fails": what its scripts share. Plain Python, so that both environments can import it

Everything runs at idle priority on logical processor 20, one process at a time, under the exclusive lock on byte 0 of lock20. Nothing computes in a quiet time (HOME/quiet.txt) or while HOME/STOP is there, and nothing starts that would run into one.
Core-seconds are counted in HOME/cpu.jsonl: each script's own and those of the programs it started. At MOST the scripts refuse to go on.
"""

import atexit
import contextlib
import ctypes
import datetime
import json
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

import quiet_6v6

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DATA = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, LOCK = DATA / "t67", DATA / "lock20"
LAB = DATA / "t35/bin/lab-2982ba6+t35.exe"                                 # topic 35's stored program; only called
CORE, IDLE, MOST = 20, 0x40, 0.9 * 3600                                    # core-seconds; about 0.45 core-hours are planned
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed


def windows():
    """Quiet times, one a line in HOME/quiet.txt: `2026-12-26 07:00 2026-12-26 08:00`. A line is over early if it touches a window of quiet_6v6.py whose verdict is there"""
    f = HOME / "quiet.txt"
    out = [(datetime.datetime.fromisoformat(x[:16]), datetime.datetime.fromisoformat(x[17:33])) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    return [(a, b) for a, b in out if not any(a < d and c < b and quiet_6v6.verdict(check) for _, check, c, d in quiet_6v6.WINDOWS)]


def quiet(seconds=0.0, now=None):
    """Why nothing may compute now or for the next `seconds` (with half a minute to spare), or None: HOME/STOP, the 6v6 run's own signs and times (quiet_6v6.py), or a line of quiet.txt"""
    now = now or datetime.datetime.now()
    if (HOME / "STOP").exists():
        return "STOP is there"
    if why := quiet_6v6.busy(seconds, now):
        return why
    return next((f"quiet.txt: {a:%H:%M} to {b:%H:%M}" for a, b in windows() if now < b and now + datetime.timedelta(seconds=seconds + 30) > a), None)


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
    """Every script's first call: priority, processor, the clock, the budget, and the count at its end"""
    leave_if_quiet(30)
    settle()
    if spent() > MOST:
        sys.exit("STOP: 0.9 core-hours are used up")
    atexit.register(lambda: note(what))


def room(seconds):
    """Refuses work of about `seconds` core-seconds that would cross the limit"""
    if spent() + time.process_time() - _noted + seconds > MOST:
        sys.exit("STOP: this would cross 0.9 core-hours")


_held = False


@contextlib.contextmanager
def lock(seconds):
    """The exclusive lock on byte 0 of lock20, for work of about `seconds`. Inside another one of this process it does nothing but look at the budget"""
    global _held
    room(seconds)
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


def program(*args, text=False):
    """Runs the lab's stored program at idle priority -> (core-seconds, its output if `text`)"""
    p = subprocess.Popen([str(LAB), *map(str, args)], stdout=subprocess.PIPE if text else subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=IDLE)
    out, err = p.communicate()
    if p.returncode:
        raise SystemExit(f"{args}: {err.decode(errors='replace')[-800:]}")
    t = [ctypes.c_ulonglong() for _ in range(4)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    assert k.GetProcessTimes(int(p._handle), *map(ctypes.byref, t))
    return (t[2].value + t[3].value) / 1e7, out.decode() if text else None


def write(path, text):
    """In one step, so that a file that is there is whole"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
