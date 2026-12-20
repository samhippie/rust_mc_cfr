"""Shared bits for the audit scripts (results/audit-report.md)"""
import ctypes, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BIN = ROOT / "target-alt3" / "release"
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
DUELS = [f"duel:seed={s}" for s in (2, 4, 9, 10, 11, 12, 14, 16, 19, 22, 24, 27, 31, 32, 34, 35, 38, 41, 42, 44,
                                       46, 49, 51, 53, 55, 56, 57, 62, 63, 64, 65, 67, 68, 69, 70)] + [
    "duel:seed=183+noise:0.3:63", "duel:seed=383+depth:5", "duel:seed=903+drop:0.5:854", "duel:seed=932+reveal:0.7"]
CONTROLS = ["kuhn", "leduc", "kuhn:6+skew:2:422", "kuhn+skew:0.5:662", "leduc+skew:2:883+drop:0.25:838",
            "leduc+noise:0.1:953+skew:2:122", "liars-dice:sides=3:dice=1-2:wild=1", "signal:seed=5", "matrix:seed=5"]
GAMES = DUELS + CONTROLS


def lower_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL)


def run(exe, *args, out=None):
    flags = BELOW_NORMAL if os.name == "nt" else 0
    r = subprocess.run([str(exe), *map(str, args)], cwd=ROOT, creationflags=flags, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} {args}: {r.stderr[-800:]}")
    if out is not None:
        Path(out).write_text(r.stdout)
    return r.stdout
