"""Topic 80: how its scripts share the machine            (plain Python, both environments; no program)

The lab's rules are t71_core.py's: idle priority, one logical processor, one computing process at a time under that processor's lock file, core-seconds counted, nothing in a quiet time or while HOME/STOP is there.
Two processors are free for helpers, 20 and 22; `begin` takes the one nobody holds. The runs and their readings are counted in t80/cpu.jsonl, the tests in t80/tests/cpu.jsonl, outside the budget of the runs.
"""

import msvcrt
import sys
import time

sys.dont_write_bytecode = True
import t71_core as C                                                        # sets one thread, before numpy or torch is there

C.BUDGET |= {"t80": 1.4 * 3600, "t80/tests": 0.4 * 3600}
C.use("t80")
HOME, PARTS, BIN = C.HOME, C.HOME / "parts", C.HOME / "bin"
GATE_SHARE, PULLS_SHARE = 0.9 * 3600, 0.4 * 3600                           # core-seconds of the plan's two parts; a report is due before either is passed by a third


def free():
    for core in (22, 20):
        with open(C.DATA / f"lock{core}", "a+b") as f:
            try:
                for how in (msvcrt.LK_NBLCK, msvcrt.LK_UNLCK):
                    f.seek(0)
                    msvcrt.locking(f.fileno(), how, 1)
                return core
            except OSError:
                continue
    return 22


def begin(what, tests=False):
    """Every computing script's first call"""
    C.CORE = free()
    C.LOCK = C.DATA / f"lock{C.CORE}"
    if tests:
        C.use("t80/tests")
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {C.CORE}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)
