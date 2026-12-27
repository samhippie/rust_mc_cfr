"""Topic 90, "Is a wrong guess enough to open the hole?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t90_runs.py pin       makes t90/bin with copies of everything that is imported, and their hashes. Refused once a run is there
    python experiments/t90_runs.py errors    the stored guesses' errors for all six bets -> t90/errors
    python experiments/t90_runs.py tests     tests 1 to 5 (t90_tests.py, t90_slow.py) -> t90/tests/tested.json
    python experiments/t90_runs.py time      40 passes of three arms
    python experiments/t90_runs.py run       all 42 runs, bet by bet (two pieces each). Refuses unless the tests hold; stops if the forecast crosses MOST
    python experiments/t90_runs.py again     one run once more, byte for byte -> t90/tests/again
    python experiments/t90_runs.py check
    python experiments/t90_runs.py status

What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, t90/STOP looked for before each piece, core-seconds in t90/cpu.jsonl.
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import t90_core as K

MOST = 1080
M.BUDGET["t90"] = MOST
M.use("t90")
assert M.HOME == K.HOME and M.LOCK.name == "lock22" and M.CORE == 22
HERE, BIN, PARTS, TESTED = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json"
DRAFT = M.Path("C:/Users/Sam/repos/claude-scratch/research_topics_13/candidates/c-scripts")
FILES = {n: HERE for n in ("t29_learn.py", "t84_trainer.py", "b12_lib.py", "t71_core.py", "quiet_6v6.py", "t90_core.py", "t90_exact.py", "t90_tests.py", "t90_slow.py", "t90_runs.py")} | {"pt.py": DRAFT}
BET = "1-4"                                                                 # of the tests


def pinned():
    now = dict(reversed(x.split("  ")) for x in (BIN / "sha256.txt").read_text().splitlines())
    assert set(now) == set(FILES)
    for n, h in now.items():
        assert M.sha(BIN / n) == h == M.sha(FILES[n] / n), f"{n} isn't the pinned one: pin again"
    return now


def pin():
    if PARTS.exists():
        sys.exit("there are runs already; the pinned files stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for n, d in FILES.items():
        shutil.copyfile(d / n, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(FILES)))
    pinned()


def call(what, seconds, script, *args, may_fail=False):
    """A pinned script under the lock -> whether it held; what it printed goes on"""
    pinned()
    with M.lock(seconds):
        begun = time.time()
        p = subprocess.run([sys.executable if script == "t90_slow.py" else M.TORCH, "-B", "-W", "ignore", str(BIN / script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE)
        took, used = time.time() - begun, M.note(what)
    print(p.stdout.rstrip() + (p.stderr[-2500:] if p.returncode else "") + f"\n   [{what}: {used:.1f} core-seconds, {took:.0f} s with the lock]", flush=True)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed")
    return p.returncode == 0, p.stdout, used


def errors():
    for bet in K.BETS:
        if not K.errors(bet).with_name(K.errors(bet).name + ".json").exists():
            call(f"errors {bet}", 10, "t90_exact.py", "errors", bet)


def tests():
    done = [call(f"tests {a[1]}", s, *a, may_fail=True) for s, a in ((25, ("t90_tests.py", "same", BET)), (15, ("t90_tests.py", "credit", BET)), (10, ("t90_tests.py", "cases", BET)), (30, ("t90_slow.py", "walk")), (30, ("t90_slow.py", "worths", *K.BETS)))]
    ok = all(x[0] for x in done) and not any("FAIL" in x[1] for x in done)
    M.write(TESTED, json.dumps(dict(ok=ok, bin=pinned(), log=[x[1] for x in done]), indent=1))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def there(name):
    return (PARTS / f"{name}.json").exists()


def run():
    t = json.loads(TESTED.read_text())
    but = lambda x: {n: h for n, h in x.items() if n != "t90_runs.py"}      # noqa: E731  this file only starts them
    assert t["ok"] and but(t["bin"]) == but(pinned()), "the tests come first, with these files"
    PARTS.mkdir(exist_ok=True)
    todo = []
    for bet in K.BETS:                                                      # two pieces a bet, so that nobody waits for the lock much longer than a minute
        names = [n for n, _, _ in K.runs(bet)]
        todo += [(bet, x) for x in ([n for n in part if not there(n)] for part in (names[:3], names[3:])) if x]
    took, left = [17.0], sum(len(x) for _, x in todo)                       # core-seconds a run: a guess, then the mean of what is done
    for bet, names in todo:
        each = sum(took[1:]) / len(took[1:]) if took[1:] else took[0]
        total = M.spent() + M.JOB.seconds() - M.JOB.noted + each * left + 40
        if total > MOST:
            print(f"STOP: everything together would take {total:.0f} core-seconds, over {MOST}", flush=True)
            return False
        used = call(f"runs {bet}", each * len(names), "t90_exact.py", "run", bet, PARTS, *names)[2]
        took += [used / len(names)] * len(names)
        left -= len(names)
        print(f"  {time.strftime('%H:%M:%S')} {bet}, {len(names)} runs; {M.spent():.0f} core-seconds so far, {total:.0f} forecast before them", flush=True)


def again():
    name = "thin-1_4-arm2-s2"
    folder = K.HOME / "tests/again"
    shutil.rmtree(folder, ignore_errors=True)
    call("again", 15, "t90_exact.py", "run", "1-4", folder, name)
    ok = M.sha(folder / f"{name}.f64") == M.sha(PARTS / f"{name}.f64")
    print(f"{'ok  ' if ok else 'FAIL'} {name} once more: the same bytes")
    return ok


def status():
    print(f"{sum(there(n) for b in K.BETS for n, _, _ in K.runs(b))} of 42 runs there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, errors=errors, tests=tests, time=lambda: call("time", 10, "t90_exact.py", "time", BET)[0], run=run, again=again, check=lambda: call("check", 20, "t90_slow.py", "check", may_fail=True)[0], status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] == "pin" and K.HOME.exists() and not (BIN / "t90_core.py").exists() and any(K.HOME.iterdir()):
        sys.exit(f"{K.HOME} is there already and isn't ours")
    K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
