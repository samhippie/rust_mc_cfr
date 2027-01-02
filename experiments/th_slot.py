"""Runs one command in 1 to 4 core slots (up to 4 physical cores: 12..15 of 16), so that theory work never interferes with the bot's training.

    python th_slot.py --who NAME [--most CORE_SECONDS] [--gb MEMORY] [--cores 1|2|4] -- COMMAND ...
    python th_slot.py --sum                      what was used so far, by NAME

Every computation of the theory branch that takes longer than about ten seconds goes through this (topics/theory/BRIEF.md).

- It waits until the requested number of slots are free. Each slot is one physical core: 15, 14, 13, or 12 of 16. The lab's older scripts use 10 and 11.
- The command and everything it starts share those cores, at idle priority, one BLAS/OMP thread per process, without the graphics card.
  A Windows job object holds them to it, so a script that sets its own priority or processors can't leave.
- It is ended after CORE_SECONDS (900 if not given, summed across all cores in the job) or above MEMORY (6 GB). If this runner ends, the command ends, too.
- Each run gets a line in HOME/runs.csv: when, who, core-seconds, peak memory, exit code, command.
- HOME/STOP: nothing new starts (exit code 75). HOME/STOP-NOW: what runs is ended as well. So write runs in pieces that can go on.
"""

import argparse
import csv
import ctypes
import ctypes.wintypes as W
import msvcrt
import os
import subprocess
import sys
import time

HOME = "F:/claude-hdd-scratch/theory"
SLOTS = {0: 0b11 << 30, 1: 0b11 << 28, 2: 0b11 << 26, 3: 0b11 << 24}        # physical cores 15, 14, 13, 12 (logical 30..31 down to 24..25)
COLUMNS = ["start", "end", "who", "slot", "exit", "wall_s", "core_s", "peak_mb", "command"]
k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class Basic(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", W.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", W.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]


class Extended(ctypes.Structure):
    _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class Accounting(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64), ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64), ("TotalPageFaultCount", W.DWORD),
                ("TotalProcesses", W.DWORD), ("ActiveProcesses", W.DWORD), ("TotalTerminatedProcesses", W.DWORD)]


k32.CreateJobObjectW.restype = k32.OpenProcess.restype = W.HANDLE
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, W.LPCWSTR]
k32.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]
k32.QueryInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD, ctypes.c_void_p]
k32.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
k32.TerminateJobObject.argtypes = [W.HANDLE, W.UINT]


def right(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def job_with(mask, gb):
    job, x = k32.CreateJobObjectW(None, None), Extended()
    right(job)
    x.Basic.LimitFlags = 0x10 | 0x20 | 0x200 | 0x2000                       # affinity, priority class, memory of the whole job, end with the last handle
    x.Basic.Affinity, x.Basic.PriorityClass, x.JobMemoryLimit = mask, 0x40, int(gb * 2 ** 30)
    right(k32.SetInformationJobObject(job, 9, ctypes.byref(x), ctypes.sizeof(x)))
    return job


def used(job):
    a, x = Accounting(), Extended()
    right(k32.QueryInformationJobObject(job, 1, ctypes.byref(a), ctypes.sizeof(a), None))
    right(k32.QueryInformationJobObject(job, 9, ctypes.byref(x), ctypes.sizeof(x), None))
    return (a.TotalUserTime + a.TotalKernelTime) / 1e7, x.PeakJobMemoryUsed / 2 ** 20, a.ActiveProcesses


def there(name):
    return os.path.exists(f"{HOME}/{name}")


def slot(cores=1):
    """-> (slot_label, affinity_mask, [open lock files])"""
    said = False
    while True:
        if there("STOP") or there("STOP-NOW"):
            print("th_slot: STOP is there, nothing starts", file=sys.stderr)
            sys.exit(75)
        got, files = [], []
        for k in SLOTS:
            f = open(f"{HOME}/slot-{k}.lock", "a+")
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                got.append(k)
                files.append(f)
                if len(got) == cores:
                    mask = 0
                    for idx in got:
                        mask |= SLOTS[idx]
                    return "+".join(str(idx) for idx in got), mask, files
            except OSError:
                f.close()
        for f in files:
            f.close()
        if not said:
            print(f"th_slot: waiting for {cores} free core slot(s)", file=sys.stderr, flush=True)
            said = True
        time.sleep(3)


def note(row):
    with open(f"{HOME}/runs.lock", "a+") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        new = not there("runs.csv")
        with open(f"{HOME}/runs.csv", "a", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            if new:
                w.writerow(COLUMNS)
            w.writerow(row)


def run(who, most, gb, command, cores=1):
    k, mask, held = slot(cores)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", CARGO_BUILD_JOBS=str(max(2, cores)))
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"), "1"))
    begin, job = time.time(), job_with(mask, gb)
    child = subprocess.Popen(command, env=env, creationflags=0x40 | 0x4)    # idle priority, suspended until the job has it
    right(k32.AssignProcessToJobObject(job, W.HANDLE(int(child._handle))))
    right(ctypes.WinDLL("ntdll").NtResumeProcess(W.HANDLE(int(child._handle))) == 0)
    why = ""
    while (code := child.poll()) is None:
        time.sleep(0.2 if time.time() - begin < 5 else 1)
        core, _, _ = used(job)
        why = "STOP-NOW" if there("STOP-NOW") else f"more than {most} core-seconds" if core > most else ""
        if why:
            k32.TerminateJobObject(job, 76)
            code = child.wait()
            break
    core, peak, left = used(job)
    if left:                                                                # nothing goes on after its slot is given back
        k32.TerminateJobObject(job, 77)
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    note([stamp(begin), stamp(time.time()), who, k, code, f"{time.time() - begin:.1f}", f"{core:.1f}", f"{peak:.0f}", " ".join(command)[:400]])
    print(f"th_slot: {f'ENDED, {why}; ' if why else ''}exit {code}, {core:.1f} core-seconds, {time.time() - begin:.1f} s, {peak:.0f} MB, slot {k}", file=sys.stderr, flush=True)
    for f in held:
        f.close()
    return code


def total():
    by = {}
    for r in csv.DictReader(open(f"{HOME}/runs.csv", encoding="utf-8")):
        n, s = by.get(r["who"], (0, 0.0))
        by[r["who"]] = n + 1, s + float(r["core_s"])
    for who, (n, s) in sorted(by.items()):
        print(f"{who:32}{n:6} runs{s / 3600:9.3f} core-hours")
    print(f"{'all':32}{sum(n for n, _ in by.values()):6} runs{sum(s for _, s in by.values()) / 3600:9.3f} core-hours")


if __name__ == "__main__":
    own, command = (sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else (sys.argv[1:], [])
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--who")
    a.add_argument("--most", type=float, default=900)
    a.add_argument("--gb", type=float, default=6)
    a.add_argument("--cores", type=int, default=1, choices=[1, 2, 4])
    a.add_argument("--sum", action="store_true")
    a = a.parse_args(own)
    os.makedirs(HOME, exist_ok=True)
    if a.sum:
        total()
    elif not command or not a.who:
        sys.exit(__doc__)
    else:
        sys.exit(run(a.who, a.most, min(a.gb, 12), command, cores=a.cores))
