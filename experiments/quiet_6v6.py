"""Quiet times of 2026-12-26 for the other session's 6v6 run, whose Foul Play matches need the CPU for themselves (its message of 02:00). Everything here only reads.

A window begins when the checkpoint of a check appears and ends with the line "VERDICT" in the check's file. The clock times are estimates with a margin and hold beside the files: nothing begins that
would run into one of them, unless that check's verdict is already there.

    from quiet_6v6 import busy
    if why := busy(seconds): ...        why nothing may compute for that many seconds from now, or None
"""
import datetime, pathlib, sys

RUN = pathlib.Path("D:/claud-ssd-scratch/randbats9/learn/runs/diag-switch")
_at = lambda h, m: datetime.datetime(2026, 12, 26, h, m)
WINDOWS = [(("ckpt_005300.pt",), "check_005300.txt", _at(6, 35), _at(7, 50)),
           (("ckpt_007000.pt", "final.pt"), "check_007000.txt", _at(11, 55), _at(13, 10))]


def verdict(name, run=RUN):
    try:
        return "VERDICT" in (run / name).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def busy(seconds=0.0, now=None, run=RUN):
    now = now or datetime.datetime.now()
    end = now + datetime.timedelta(seconds=1.25 * seconds + 30)
    for starts, check, a, b in WINDOWS:
        if verdict(check, run):
            continue
        if any((run / s).exists() for s in starts):
            return f"{starts[0]} is there and {check} has no verdict yet"
        if now < b and end > a:
            return f"quiet from {a:%H:%M} to {b:%H:%M}"
    return None


if __name__ == "__main__":
    print(busy(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0) or "free")
