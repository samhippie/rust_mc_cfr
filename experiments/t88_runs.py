"""Topic 88, "Step 3 in small", step A: the runs            (C:/Users/Sam/.venvs/cfr-lab). t89_runs.py uses the same functions for topic 89

    python experiments/t88_runs.py pin       t88/bin: F18's pinned files as they are, t88_core.py and t88_learn.py, with their hashes. Refused once a part is there
    python experiments/t88_runs.py tests     t88_tests.py's settings and repeat -> tests/tested.json
    python experiments/t88_runs.py run       the parts in the plan's order. Refuses unless the tests allow it
    python experiments/t88_runs.py after     what the parts hold: settings, finite numbers, visits, saved weights -> after.json
    python experiments/t88_runs.py status

Arms and files: t88_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in HOME looked for before each
piece, core-seconds of everything started in HOME/cpu.jsonl; no piece starts that could cross the core's MOST. No error of a player is printed anywhere.
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M

HERE, F18_BIN = M.ROOT / "experiments", M.DATA / "b12-f18/bin"
PART = 85                                                                   # core-seconds, on the high side


def use(core):
    global K, F, BIN, PARTS, PINNED
    K, F, BIN, PARTS = core, core.F, core.HOME / "bin", core.HOME / "parts"
    M.BUDGET[K.TOPIC], M.CORE, M.LOCK = K.MOST, 20, M.DATA / "lock20"
    M.use(K.TOPIC)
    assert M.HOME == K.HOME == F.HOME and M.LOCK.name == "lock20" and M.CORE == 20
    PINNED = {**{n: F18_BIN / n for n in hashes(F18_BIN)}, **{n: HERE / n for n in (f"{K.TOPIC}_core.py", f"{K.TOPIC}_learn.py")}}


def hashes(folder):
    return dict(reversed(x.split("  ")) for x in (folder / "sha256.txt").read_text().splitlines())


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def pinned():
    """The pinned files are what sha256.txt says, and F18's are still F18's"""
    now, theirs = hashes(BIN), hashes(F18_BIN)
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def files():
    """Every game file's hash, against F18's list"""
    now = {b: M.sha(K.game(b)) for b in F.BETS}
    theirs = {r["bets"]: r["sha" if K.TOPIC == "t88" else "old_sha"] for r in read(K.F18 / "games.json")}
    assert now == theirs, "a game file has changed since F18"
    return now


def tests_sha():
    return [M.sha(HERE / n) for n in ("t88_tests.py", "t88_runs.py", f"{K.TOPIC}_runs.py")]


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for n, source in PINNED.items():
        shutil.copyfile(source, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(PINNED)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, script, *args, may_fail=False):
    """One program with PyTorch under the lock -> what it printed, its core-seconds"""
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return (p, used) if may_fail else (p.stdout, used)


def section(name, seconds):
    p, used = call(name if name == "after" else f"tests {name}", seconds, HERE / "t88_tests.py", K.TOPIC, name, may_fail=True)
    text = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(text + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, text


def tests(more=()):
    """more: functions -> (ok, text) that need no PyTorch"""
    pinned()
    done = [section("settings", 5), section("repeat", 15)]
    for f in more:
        with M.lock(20):
            done.append(f())
            M.note("tests more")
        print(done[-1][1], flush=True)
    ok = all(x for x, _ in done)
    save(K.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def missing():
    return [x for x in K.PARTS if not (PARTS / f"{F.name(*x)}.csv").exists()]


def run():
    t = read(K.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == files() and t["tests"] == tests_sha(), "the tests come first"
    PARTS.mkdir(parents=True, exist_ok=True)
    todo = missing()
    print(f"{len(todo)} parts to do", flush=True)
    for bet, arm in todo:
        pinned()
        begun, n = time.time(), F.name(bet, arm)
        _, used = call(f"parts/{n}", PART, BIN / f"{K.TOPIC}_learn.py", "train", str(PARTS / n).replace("\\", "/"), json.dumps(K.job(bet, arm)))
        print(f"  {time.strftime('%H:%M:%S')} parts/{n}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    print(f"all {len(K.PARTS)} parts are there")


def after():
    assert not missing()
    files()
    ok, text = section("after", 25)
    save(K.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def status():
    print(f"{len(missing())} of {len(K.PARTS)} parts missing; {M.spent():.0f} core-seconds of {K.MOST}")


def main(core, doc, more=()):
    use(core)
    calls = dict(pin=pin, tests=lambda: tests(more), run=run, after=after, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(doc)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {K.TOPIC} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)


if __name__ == "__main__":
    import t88_core
    main(t88_core, __doc__)
