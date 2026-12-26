"""Topics 71, "Does it cost more when a card can turn the winner?", and 72, "Networks on dice and bidding games": what their scripts share. Plain Python, so that both environments can import it

Plans and amendments: research_topics_9/71-a-card-that-turns-the-winner.md and 72-networks-beyond-cards.md in claude-scratch. `use("t72")` changes HOME, MOST and the count of core-seconds to topic 72's; without it they are topic 71's.
Everything runs at idle priority on one logical processor, one process at a time, under the exclusive lock on byte 0 of that processor's lock file: 20 until t70/TIMING-DONE is there, then 22. Nothing computes in a quiet time
(quiet_6v6.py) or while HOME/STOP is there, and nothing starts that would run into one. Core-seconds are counted in HOME/cpu.jsonl: each script's own and those of the programs it started. At MOST the scripts refuse to go on.

    python t71_core.py under SECONDS COMMAND ...        a build or a test under the lock, at idle priority, counted (T71_TOPIC=t72 counts it there)
    python t71_core.py spent
"""

import atexit
import contextlib
import csv
import ctypes
import datetime
import hashlib
import io
import json
import msvcrt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ |= dict(JOBS="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
import quiet_6v6

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DATA = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
TIMED = (DATA / "t70/TIMING-DONE").exists()                                # topic 70 times its runs with nothing of ours beside them; until then one process for all, on 20
CORE, IDLE = 22 if TIMED else 20, 0x40
LOCK, BIN = DATA / f"lock{CORE}", DATA / "t71/bin"
LAB, VIEWS = BIN / "lab-212e47f+turn.exe", BIN / "t29_views-212e47f+turn.exe"      # the lab at 212e47f with this topic's change
OLD_LAB, OLD_VIEWS = DATA / "t35/bin/lab-2982ba6+t35.exe", DATA / "t29/bin/t29_views-d76e79e+t29b.exe"      # topic 35's and 29's stored programs; only called
TORCH = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}      # never built, run or hashed
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"      # wiki/how-to-run.md, t42_uc.py
SAMPLED = {"one": "os:0.6+even:all/predict", "every": "es+even:opp/predict"}      # with RULE and BATCH
RULE, BATCH = "dcfr:2:0.5:1", "1000/hold:10"
BUDGET = {"t71": 0.5 * 3600, "t72": 1.6 * 3600}                            # core-seconds; 0.25 and 1.1 core-hours are planned


def use(topic):
    global TOPIC, HOME, MOST
    TOPIC, HOME, MOST = topic, DATA / topic, BUDGET[topic]


use("t71")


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
    """This process and what it starts: idle priority, one logical processor"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = [ctypes.c_void_p], ctypes.c_uint32
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    me = k.GetCurrentProcess()
    assert k.SetPriorityClass(me, IDLE) and k.SetProcessAffinityMask(me, 1 << CORE) and k.GetPriorityClass(me) == IDLE


class Children:
    """Core-seconds of this process and everything it starts, by a Windows job object"""

    def __init__(self):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
        k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        self.job = k.CreateJobObjectW(None, None)
        assert self.job and k.AssignProcessToJobObject(self.job, k.GetCurrentProcess()), ctypes.get_last_error()
        self.noted = -time.process_time()                                   # what this process used before

    def seconds(self):
        x = (ctypes.c_longlong * 6)()
        assert self.k.QueryInformationJobObject(self.job, 1, x, ctypes.sizeof(x), None), ctypes.get_last_error()
        return (x[0] + x[1]) / 1e7


JOB = WHAT = None


def note(what):
    """Adds the core-seconds since the last note, this process's and its programs', to the count -> the seconds"""
    now = JOB.seconds()
    more, JOB.noted = now - JOB.noted, now
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / "cpu.jsonl", "a") as f:
        f.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), what=what, cpu=round(more, 3))) + "\n")
    return more


def spent():
    f = HOME / "cpu.jsonl"
    return sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0.0


def begin(what):
    """Every computing script's first call"""
    global JOB, WHAT
    leave_if_quiet(30)
    settle()
    if spent() > MOST:
        sys.exit(f"STOP: the {MOST / 3600:g} core-hours of {TOPIC} are used up")
    JOB, WHAT = Children(), what
    atexit.register(lambda: note(what))


_held = False


@contextlib.contextmanager
def lock(seconds):
    """The exclusive lock, for work of about `seconds`; waits for it. Inside another one of this process it only looks at the quiet times"""
    global _held
    if spent() + JOB.seconds() - JOB.noted + seconds > MOST:
        sys.exit(f"STOP: this would cross the {MOST / 3600:g} core-hours of {TOPIC}")
    if _held:
        leave_if_quiet(seconds)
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
            note(WHAT)
            _held = False
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(1.2)                                                         # so that another one waiting for it gets a turn


class Turn:
    """The lock kept over several short pieces of work, for about 50 seconds: `piece(seconds)` before each, `end()` when there is nothing more to do"""

    def __init__(self, most=50):
        self.held, self.most = None, most

    def piece(self, seconds):
        if self.held and time.time() - self.begun + seconds > max(self.most, seconds):
            self.end()
        if not self.held:
            held = lock(max(seconds, self.most))
            held.__enter__()
            self.held, self.begun = held, time.time()
        leave_if_quiet(1.5 * seconds)

    def end(self):
        if self.held:
            held, self.held = self.held, None
            held.__exit__(None, None, None)


def turns(jobs, do, each):
    """Jobs one after the other; `each`: a job's seconds, a number or a function"""
    turn, long, jobs, last = Turn(), each if callable(each) else lambda j: each, list(jobs), time.time()
    for n, j in enumerate(jobs, 1):
        turn.piece(long(j))
        do(j)
        if n == len(jobs) or time.time() - last > 60:
            last = time.time()
            print(f"  {time.strftime('%H:%M:%S')} {n} of {len(jobs)} done, {spent() + JOB.seconds() - JOB.noted:.0f} core-seconds in all", flush=True)
    turn.end()


def program(*args, exe=None):
    """Runs the lab's program -> its output"""
    assert not any(h in str(a) for a in args for h in HELD)
    p = subprocess.run([str(exe or LAB), *map(str, args)], capture_output=True, creationflags=IDLE)
    if p.returncode:
        raise SystemExit(f"{args}: {p.stderr.decode(errors='replace')[-800:]}")
    return p.stdout.decode()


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


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def file_of(game):
    return re.sub(r"[^a-z0-9.]+", "_", game)                                # as t29_views.path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    use(os.environ.get("T71_TOPIC", "t71"))
    if sys.argv[1:] == ["spent"]:
        print(f"{spent():.0f} of {MOST:.0f} core-seconds of {TOPIC}")
    elif len(sys.argv) > 3 and sys.argv[1] == "under":
        begin(" ".join(sys.argv[3:])[:120])
        with lock(float(sys.argv[2])):
            code = subprocess.run(sys.argv[3:], creationflags=IDLE).returncode
        sys.exit(code)
    else:
        sys.exit(__doc__)
