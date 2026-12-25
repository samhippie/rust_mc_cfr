"""Topic 61, "What keeps a rare answer: pull, input or opponent?": what its scripts share. Plain Python, so that both environments can import it

Logical processor 20 at idle priority, one thread, one process at a time, and once topic 64 is finished a second one on processor 22 with lock22. Other topics use these processors, too: everything over
5 seconds takes the exclusive lock on byte 0 of its processor's lock file (`turn`) and lets it go after a part of about a minute. Nothing runs in the quiet hours (QUIET, 2026-12-25 15:15 to 16:20 were the
first): `turn(seconds)` ends the program if what is about to begin could reach into them.
"""

import contextlib
import csv
import ctypes
import datetime
import json
import msvcrt
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
CORE, IDLE = int(os.environ.get("T61_CORE", 20)), 0x40                      # 22 for a second driver, see t61_runs.py
assert CORE in (20, 22)
HOME, BIN, LOCK, T55 = DATA / "t61", DATA / "t61/bin", DATA / f"lock{CORE}", DATA / "t55"
TORCH = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
TABLE = RESULTS / "t61-games.csv"
QUIET = [(datetime.datetime(2026, 12, d, *a), datetime.datetime(2026, 12, e, *b)) for d, a, e, b in ((25, (20, 15), 25, (21, 15)), (26, (1, 50), 26, (2, 45)), (26, (7, 0), 26, (8, 0)))]
AROUND = datetime.timedelta(minutes=10)                                     # nothing runs from 10 minutes before to 10 minutes after each
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed
ENVIRON = dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", T51_CORE=str(CORE))
MOST = 3.3 * 3600                                                           # core-seconds for the topic (amendment 15)
INFOSETS, GAMES, PASSES = 1160, 49_880, 1000
KEPT = sorted({*range(100, 1001, 100), 460, 480, 960, 980})
STAGE, JUDGED = (960, 980, 1000), (800, 900, 1000)
BEGUN = time.time()


def settle():
    """This process and what it starts: idle priority, one logical processor, one thread"""
    os.environ |= ENVIRON
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes, k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, wintypes.DWORD], [ctypes.c_void_p, ctypes.c_size_t]
    assert k.SetPriorityClass(k.GetCurrentProcess(), IDLE) and k.SetProcessAffinityMask(k.GetCurrentProcess(), 1 << CORE)


def quiet(seconds, now=None):
    """The quiet hours, their margin included, that something would touch that begins now and takes this long; else None"""
    now = now or datetime.datetime.now()
    end = now + datetime.timedelta(seconds=seconds)
    return next(((a - AROUND, b + AROUND) for a, b in QUIET if now < b + AROUND and end > a - AROUND), None)


def leave_if_quiet(seconds):
    """A quarter more than the work should take, and half a minute, have to fit in before the quiet hours"""
    if found := quiet(1.25 * seconds + 30):
        raise SystemExit(f"{datetime.datetime.now():%H:%M:%S} quiet hours from {found[0]:%H:%M} to {found[1]:%H:%M}: stopping here, start me again afterwards")


@contextlib.contextmanager
def turn(seconds=60):
    """The lock, for work that takes about `seconds`"""
    with open(LOCK, "a+b") as f:
        while True:
            leave_if_quiet(seconds)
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
    time.sleep(1.5)                                                         # so that the other one, which looks every half second, gets its turn


class Turns:
    """The lock kept over several short pieces of work, for up to about 50 seconds: `with TURNS.piece(seconds):`, and `TURNS.end()` when there is nothing more to do"""

    def __init__(self):
        self.held = None

    @contextlib.contextmanager
    def piece(self, seconds):
        if self.held and time.time() - self.begun + seconds > 60:
            self.end()
        if self.held is None:
            self.held, self.begun = turn(seconds), time.time()
            try:
                self.held.__enter__()
            except BaseException:
                self.held = None
                raise
            self.begun = time.time()
        leave_if_quiet(seconds)
        yield

    def end(self):
        if self.held:
            held, self.held = self.held, None
            held.__exit__(None, None, None)


def in_turns(jobs, work, each):
    """work(job) for every job, of about `each` seconds; the lock is kept for up to 50 seconds at a time"""
    jobs = list(jobs)
    while jobs:
        with turn(max(50, each)):
            begun = time.time()
            while jobs and time.time() - begun + each < 50 + each / 2:
                work(jobs.pop(0))


class Meter:
    """Core-seconds of this process and everything it starts from now on, in HOME/cpu, one file a call"""

    def __init__(self, what):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
        k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        self.job = k.CreateJobObjectW(None, None)
        assert self.job and k.AssignProcessToJobObject(self.job, k.GetCurrentProcess()), ctypes.get_last_error()
        self.what, self.file = what, HOME / "cpu" / f"{int(time.time())}-{os.getpid()}.json"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        import atexit
        atexit.register(self.write)

    def seconds(self):
        x = (ctypes.c_longlong * 6)()
        assert self.k.QueryInformationJobObject(self.job, 1, x, ctypes.sizeof(x), None), ctypes.get_last_error()
        return (x[0] + x[1]) / 1e7

    def write(self):
        self.file.write_text(json.dumps(dict(what=self.what, start=BEGUN, wall=time.time() - BEGUN, cpu=self.seconds())))


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def held(game):
    return any(game == h or game.startswith((h + ":", h + "+")) for h in HELD)


def name_of(seed):
    return f"signal:seed={seed}:ranks=5:cap=3:suits=1:rounds=2:independent=0"


def json_of(seed, folder="games", home=HOME):
    """folder: games, or games-s and games-w, the same games with two more inputs"""
    return home / folder / f"signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"


def draws(table=TABLE):
    """The ten seeds, in their order"""
    s = [int(r["seed"]) for r in csv.DictReader(open(table)) if r["dropped"] == ""]
    assert len(s) == 10
    return s
