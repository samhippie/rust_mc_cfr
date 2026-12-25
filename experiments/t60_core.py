"""Topic 60, part C: what its scripts share. Logical processor 22 at idle priority, the lock on it, the quiet hours, and the count of core-seconds

`turn(seconds)` is a context: it waits for the lock on lock22 (another topic uses the same processor) and refuses to begin what would run into the quiet hours. Work longer than about a minute is cut into
several turns by its caller.
"""

import contextlib
import ctypes
import datetime
import json
import msvcrt
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, LOCK = DATA / "t60", DATA / "lock22"
LAB = DATA / "t35/bin/lab-2982ba6+t35.exe"                                 # topic 35's program, the one its confirmation used
CORE, IDLE = 22, 0x40
QUIET = (datetime.datetime(2026, 12, 25, 15, 15), datetime.datetime(2026, 12, 25, 16, 45))
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed


def settle():
    """This process and what it starts: idle priority, logical processor 22"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = [ctypes.c_void_p], ctypes.c_uint32
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    me = k.GetCurrentProcess()
    assert k.SetPriorityClass(me, IDLE) and k.SetProcessAffinityMask(me, 1 << CORE) and k.GetPriorityClass(me) == IDLE


def quiet(seconds=60):
    """Whether something that begins now and takes this long touches the quiet hours"""
    now = datetime.datetime.now()
    return now < QUIET[1] and now + datetime.timedelta(seconds=seconds) > QUIET[0]


@contextlib.contextmanager
def turn(seconds=60):
    if quiet(seconds):
        raise SystemExit("quiet hours: not starting")
    with open(LOCK, "a+b") as f:
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.5)
                if quiet(seconds):
                    raise SystemExit("quiet hours: not starting") from None
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(0.3)                                                         # so that the other one gets its turn


def cpu():
    """Core-seconds of this process and of the finished ones it started and waited for (JOBS adds those by hand)"""
    return time.process_time()


def note(what, seconds):
    """Adds core-seconds to this topic's count"""
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / "cpu.jsonl", "a") as f:
        f.write(json.dumps(dict(at=time.strftime("%H:%M:%S"), what=what, cpu=round(seconds, 2))) + "\n")


def spent():
    f = HOME / "cpu.jsonl"
    return sum(json.loads(x)["cpu"] for x in open(f)) if f.exists() else 0.0
