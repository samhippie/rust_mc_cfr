"""Topic 64, "Practice too thin for a table" (pilot): what its scripts share. Plain Python, so that both environments can import it

Logical processor 22 at idle priority, one thread, one process at a time, everything over 5 seconds under the exclusive lock on byte 0 of lock22 (`turn`). Nothing runs from 15:15 to 16:45 on 2026-12-25:
`turn(seconds)` ends the program if what is about to begin could reach into it (twice the time it should take, and half a minute, have to fit in). After topic 61's t61_core.py.

GAMES. Poker with ordered cards, two rounds of betting, one raise a round, cards dealt with replacement; a pair beats a high card. `thick`: 5 ranks, 50,000 games a pass. `thin`: 20 ranks, 2,000 games a pass.
"""

import contextlib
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
HOME, BIN, LOCK, PINNED = DATA / "t64", DATA / "t64/bin", DATA / "lock22", DATA / "t55/bin"
TORCH, PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe", "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
CORE, IDLE = 22, 0x40
QUIET = (datetime.datetime(2026, 12, 25, 15, 15), datetime.datetime(2026, 12, 25, 16, 45))
ENVIRON = dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", T51_CORE=str(CORE), JOBS="1")
MOST = 0.7 * 3600                                                           # core-seconds for the 48 runs and their scores

BETS = ("1-1", "1-2", "2-4")                                                # a settled one is replaced, thick and thin alike, by the next of SPARE (amendment 8)
SPARE = ("1-4", "3-3")
KINDS = {"thick": (5, 320, 50_000), "thin": (20, 4_880, 2_000)}             # ranks, places, games a pass
PLAYERS, PULLS, SEEDS, PASSES = ("net", "table"), (0.045, 0.1), (1, 2), 1000
SLOW = "slow"                                                               # the control without a line (amendment 9): the thin table once more, at the network's rate
STAGE = (960, 980, 1000)
KEPT = sorted({*range(100, 1001, 100), 460, 480, 960, 980})
BEGUN = time.time()


def settle():
    """This process and what it starts: idle priority, logical processor 22, one thread"""
    os.environ |= ENVIRON
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes, k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, wintypes.DWORD], [ctypes.c_void_p, ctypes.c_size_t]
    assert k.SetPriorityClass(k.GetCurrentProcess(), IDLE) and k.SetProcessAffinityMask(k.GetCurrentProcess(), 1 << CORE)


def leave_if_quiet(seconds):
    now = datetime.datetime.now()
    if now < QUIET[1] and now + datetime.timedelta(seconds=2 * seconds + 30) > QUIET[0]:
        raise SystemExit(f"{now:%H:%M:%S} quiet hours from 15:15 to 16:45: stopping here, start me again afterwards")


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
    time.sleep(1.2)                                                         # so that another one, which looks every half second or second, gets its turn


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


# ---------------------------------------------------------------- the games


def bets():
    """The three bet sizes that count, once t64_games.py has looked at them"""
    f = HOME / "bets.json"
    return tuple(json.loads(f.read_text())) if f.exists() else BETS


def game_of(kind, bet, suits=1):
    """The lab's text. Cards come back into the deck and places see ranks only, so two suits only double every card: one suit gives the same game with an eighth of the ends"""
    return f"leduc:ranks={KINDS[kind][0]}:suits={suits}:rounds=2:cap=1:independent=1:ante=1:bets={bet}"


def json_of(kind, bet, folder="games"):
    return HOME / folder / f"{kind}_{bet.replace('-', '_')}.json"


def exact_of(kind, bet):
    """.f64 (places x actions, doubles), .json, and .pt in the form the trainer reads"""
    return HOME / "exact" / f"{kind}_{bet.replace('-', '_')}"


def variant(kind, player, pull, touch=None):
    """The trainer's settings. `touch` (only what was drawn) in the thin games alone; the thick ones run on the pinned way"""
    touch = kind == "thin" if touch is None else touch
    return f"{player}=" + {"net": "", "table": "kind:table,", SLOW: "kind:table,rate:0.001,"}[player] + f"alpha:{pull},share:0.05,games:{KINDS[kind][2]},avg:0.99,avg_from:200" + (",touch:1" if touch else "")


def stem_of(kind, bet, player, pull, folder="parts"):
    return HOME / folder / f"{kind}-{bet.replace('-', '_')}-{player}-{str(pull).replace('.', 'p')}"
