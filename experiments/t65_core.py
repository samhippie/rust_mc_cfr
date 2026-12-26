"""Topics 65 and 66 (claude-scratch/research_topics_8): what their scripts share. Logical processor 22 at idle priority with the lock on it, the quiet hours, the count of core-seconds

The quiet times are those of quiet_6v6.py. A file HOME/stop ends a script before its next turn.

    with C.job(HOME, "what"):          counts this process's core-seconds (and those of programs run through `program`) into HOME/cpu.jsonl, also if it fails
        with C.turn(HOME, seconds):    waits for lock22 and refuses to begin what would run into the quiet hours or what comes after the topic's limit of core-seconds. Longer work is cut into turns
"""

import contextlib
import ctypes
import datetime
import json
import msvcrt
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

from quiet_6v6 import busy

sys.dont_write_bytecode = True
os.environ |= dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
T65, T66, LOCK = DATA / "t65", DATA / "t66", DATA / "lock22"
CORE, IDLE = 22, 0x40
MOST = 0.3 * 3600                                                           # core-seconds, for each of the two topics
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed
CHILDREN = [0.0]

_k = ctypes.WinDLL("kernel32", use_last_error=True)
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes, _k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, wintypes.DWORD], [ctypes.c_void_p, ctypes.c_size_t]
_k.GetPriorityClass.argtypes, _k.GetPriorityClass.restype = [ctypes.c_void_p], wintypes.DWORD
_k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4


def settle():
    me = _k.GetCurrentProcess()
    assert _k.SetPriorityClass(me, IDLE) and _k.SetProcessAffinityMask(me, 1 << CORE) and _k.GetPriorityClass(me) == IDLE


def leave_if_quiet(seconds):
    if why := busy(seconds):
        raise SystemExit(f"{datetime.datetime.now():%H:%M:%S} {why}: not starting")


def cpu():
    return time.process_time() + CHILDREN[0]


def spent(home):
    f = home / "cpu.jsonl"
    return sum(json.loads(x)["cpu"] for x in open(f)) if f.exists() else 0.0


@contextlib.contextmanager
def job(home, what):
    settle()
    leave_if_quiet(5)
    home.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        with open(home / "cpu.jsonl", "a") as f:
            f.write(json.dumps(dict(at=time.strftime("%d. %H:%M:%S"), what=what, cpu=round(cpu(), 2))) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {what}: {cpu():.1f} core-seconds, {spent(home):.0f} of {MOST:.0f} for the topic", flush=True)


@contextlib.contextmanager
def turn(home, seconds):
    if (home / "stop").exists():
        raise SystemExit(f"{home / 'stop'} is there: stopping")
    if spent(home) + cpu() + seconds > MOST:
        raise SystemExit(f"{spent(home) + cpu():.0f} core-seconds are used and this could take {seconds:.0f} more: over the limit of {MOST:.0f}")
    leave_if_quiet(seconds)
    with open(LOCK, "a+b") as f:
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.5)
                leave_if_quiet(seconds)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(0.3)                                                         # so that another topic gets its turn


def count_child(p):
    t = [ctypes.c_ulonglong() for _ in range(4)]
    assert _k.GetProcessTimes(int(p._handle), *map(ctypes.byref, t))
    CHILDREN[0] += (t[2].value + t[3].value) / 1e7


def program(*args):
    """Runs a program (idle, on the same processor by inheritance) and counts its core-seconds"""
    p = subprocess.Popen([*map(str, args)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=IDLE)
    text = p.communicate()[1]
    count_child(p)
    if p.returncode:
        raise SystemExit(f"{args}: {text.decode(errors='replace')[-800:]}")


def committed(path):
    """Whether git's last commit holds this file exactly as it is now (asks only, changes nothing)"""
    ask = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True).returncode                      # noqa: E731
    return ask("ls-files", "--error-unmatch", str(path)) == 0 and ask("diff", "--quiet", "HEAD", "--", str(path)) == 0
