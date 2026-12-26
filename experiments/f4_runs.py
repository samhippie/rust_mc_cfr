"""Follow-up F4, "The thin table at a higher rate": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f4_runs.py tests      the clock, the lines, the settings. First of all
    python experiments/f4_runs.py run --go   the 12 base parts (table at 2 and 4 times its rate), then whatever f4_verdict.py's steps ask for, each decision written to HOME/steps.json; ends when a result stands
    python experiments/f4_runs.py again      one part once more, compared bit for bit
    python experiments/f4_runs.py status

A part is one arm with one pull on one game, seeds 1 and 2 side by side, 1,000 passes, trained and scored by t64_learn.py: HOME/parts and HOME/scores as in topic 64. What is there isn't made again. Each part takes the lock
of processor 22 for itself. Nothing starts that would probably take everything of F4 over 0.5 core-hours, or that could reach into a quiet window.
"""

import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import f4_core as C

HERE, T64 = C.T64.ROOT / "experiments", C.T64
WATCHED = ("f4_core.py", "f4_verdict.py", "f4_runs.py", "t64_core.py", "t64_learn.py", "t64_trainer.py")
SECONDS = {"table": 40, "net": 66}                                          # core-seconds of a part with its scores, from topic 64


def hashes():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in WATCHED} | {f"bin/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(T64.BIN.glob("*.py"))}


def python(exe, *args):
    return subprocess.run([exe, "-B", "-W", "ignore", *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=T64.IDLE, env=os.environ | T64.ENVIRON)


def tests():
    ok, before = True, hashes()
    for exe, script in ((T64.PYTHON, ["f4_core.py"]), (T64.PYTHON, ["f4_verdict.py", "test"]), (T64.TORCH, ["f4_tests.py"])):
        with C.turn(10):
            p = python(exe, HERE / script[0], *script[1:])
        print(p.stdout.strip() + (p.stderr[-2000:] if p.returncode else ""), flush=True)
        ok &= p.returncode == 0
    (C.HOME / "tested.json").write_text(json.dumps(dict(ok=ok, files=before)))
    print("tests: " + ("ok" if ok else "FAIL"))
    sys.exit(not ok)


def part(arm, b, a, folder="parts"):
    s = C.stem(arm, b, a, folder)
    out = C.stem(arm, b, a, "scores" if folder == "parts" else f"{folder}-scores").with_suffix(".csv")
    assert C.HOME in s.parents and C.HOME in out.parents                    # never into topic 64's data
    if not out.exists():
        for f in (s, out):
            f.parent.mkdir(parents=True, exist_ok=True)
        seconds = SECONDS[C.ARMS[arm][0]]
        if C.spent() + METER.seconds() + seconds > C.MOST:
            sys.exit(f"STOP: this would cross {C.MOST / 3600:g} core-hours; tell the lab session")
        with C.turn(seconds):
            begun = time.time()
            p = python(T64.TORCH, HERE / "t64_learn.py", "part", s, T64.json_of("thin", b), f"{T64.exact_of('thin', b)}.pt", ",".join(map(str, C.SEEDS)), C.PASSES, C.variant(arm, a), out)
        if p.returncode:
            sys.exit(f"{s.name} failed: {p.stdout[-1000:]} {p.stderr[-2500:]}")
        print(f"  {time.strftime('%H:%M:%S')} {folder}/{s.name}: {float(p.stdout.rsplit('cpu ', 1)[1]):.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
    return s


def run():
    if "--go" not in sys.argv:
        sys.exit("--go is missing")
    f = C.HOME / "tested.json"
    if not f.exists() or json.loads(f.read_text()) != dict(ok=True, files=hashes()):
        sys.exit("the tests haven't been run with these files, or not all held")
    arms, steps = list(C.FIRST), []
    while arms:
        for arm, b, a in itertools.product(arms, C.BETS, C.PULLS):
            part(arm, b, a)
        with C.turn(5):
            p = python(T64.PYTHON, HERE / "f4_verdict.py", "step")
        if p.returncode:
            sys.exit(p.stderr[-2000:])
        d = json.loads(p.stdout)
        steps.append(d)
        (C.HOME / "steps.json").write_text(json.dumps(steps, indent=1))
        print(f"{time.strftime('%H:%M:%S')} with {', '.join(d['arms'])}: ratio {d['ratio']:.3f}, " + (f"next: {d['next']}" if d["next"] else f"result: {d['result']}"), flush=True)
        arms = [d["next"]] if d["next"] else []


def again():
    x = ("t4", "1-2", 0.1)
    a, b = part(*x, folder="again"), C.stem(*x)
    same = [open(f"{a}{e}", "rb").read() == open(f"{b}{e}", "rb").read() for e in (".f64", "-seen.i64")]
    lines = [[line.rsplit(",", 1)[0] for line in open(f"{f}.csv")] for f in (a, b)]
    ok = all(same) and lines[0] == lines[1]
    print(f"{'ok  ' if ok else 'FAIL'} {a.name}: policies, visits and {len(lines[0]) - 1} readings {'the same bit for bit' if ok else 'NOT the same'}")
    sys.exit(not ok)


def status():
    print({arm: sum(C.stem(arm, b, a, "scores").with_suffix(".csv").exists() for b in C.BETS for a in C.PULLS) for arm in C.ARMS}, f"of 6 parts each; {C.spent() / 3600:.2f} of {C.MOST / 3600:g} core-hours")


if __name__ == "__main__":
    calls = dict(tests=tests, run=run, again=again, status=status)
    if len(sys.argv) < 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    C.settle()
    C.HOME.mkdir(parents=True, exist_ok=True)
    METER = C.Meter(sys.argv[1])
    try:
        calls[sys.argv[1]]()
    finally:
        METER.write()
        print(f"{METER.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - T64.BEGUN:.0f} s")
