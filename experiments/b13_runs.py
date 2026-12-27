"""Follow-ups F21 and F22 of batch 13: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b13_runs.py b13-f21 pin       bin: topic 89's pinned files as they are, b13_core.py and b13_learn.py, with their hashes. Refused once a part is there
    python experiments/b13_runs.py b13-f21 tests     b13_tests.py section by section -> tests/tested.json
    python experiments/b13_runs.py b13-f21 run       the parts, game by game. Refuses unless the tests hold; stops after a first part that is a third dearer than expected
    python experiments/b13_runs.py b13-f21 after     what the parts hold -> after.json
    python experiments/b13_runs.py b13-f21 gates     t89_gates.py on all parts at the saved passes -> gates.jsonl. Prints how many lines there are and whether they are whole, none of the measures
    python experiments/b13_runs.py b13-f21 status
    the same with b13-f22

Arms and files: b13_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in HOME looked for before each piece,
core-seconds of everything started in HOME/cpu.jsonl, at most what M.BUDGET says below. Functions of t89_part2_runs.py. No error of a player is printed anywhere.
"""

import json
import math
import shutil
import sys
import time

sys.dont_write_bytecode = True
if len(sys.argv) != 3 or sys.argv[1] not in ("b13-f21", "b13-f22"):
    sys.exit(__doc__)
import t89_part2_runs as P                                                  # for its functions; what it says about its own topic is changed in the next lines
import b13_core as C

M, K = P.M, P.K
C.use(sys.argv[1])
M.BUDGET[C.WHICH] = {"b13-f21": 1_250, "b13-f22": 1_600}[C.WHICH]            # b13_core.py has the first ones, 1,100 and 1,400; raised by the coordinator, 2026-12-27 11:58, as parts were dearer than planned
M.use(C.WHICH)
assert M.HOME == C.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, PARTS, THEIRS = P.HERE, C.HOME / "bin", C.HOME / "parts", K.HOME / "bin"
OURS, TESTS = ("b13_core.py", "b13_learn.py"), ("b13_tests.py", "b13_runs.py", "t89_part2_runs.py", "t89_gates.py")
SECTIONS = {"b13-f21": (("settings", 10), ("branch", 20), ("start", 20)), "b13-f22": (("settings", 10), ("same", 30))}[C.WHICH]
DEAR = 4 / 3 * C.PART[C.WHICH]


def pinned():
    now, theirs = P.hashes(BIN), P.hashes(THEIRS)
    assert set(now) == set(theirs) | set(OURS) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    source = {n: THEIRS / n for n in P.hashes(THEIRS)} | {n: HERE / n for n in OURS}
    for n, s in source.items():
        shutil.copyfile(s, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(source)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def given():
    """Hashes of what the runs read: the game files, and for F21 the stored starts"""
    P.files()                                                               # topic 89's game files are the ones it checked
    out = {b: M.sha(K.game(b)) for b in C.BETS}
    if C.WHICH == "b13-f21":
        out |= {f"start {b}": M.sha(C.start(b).with_name(C.start(b).name + ".pt")) for b in C.BETS}
    return out


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def tests():
    pinned()
    done = [P.section(f"tests {x}", s, HERE / "b13_tests.py", C.WHICH, x) for x, s in SECTIONS]
    ok = all(x for x, _ in done)
    P.save(C.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), given=given(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def missing():
    return [x for x in C.parts() if not (PARTS / f"{K.name(*x)}.csv").exists()]


def run():
    t = P.read(C.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["given"] == given() and t["tests"] == tests_sha(), "the tests come first"
    PARTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(missing())} parts to do", flush=True)
    for x in missing():
        pinned()
        begun, n = time.time(), K.name(*x)
        _, used = P.call(f"parts/{n}", 1.25 * C.PART[C.WHICH], BIN / "b13_learn.py", "train", str(PARTS / n).replace("\\", "/"), json.dumps(C.job(*x)))
        print(f"  {time.strftime('%H:%M:%S')} parts/{n}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
        if x == C.parts()[0] and used > DEAR:
            sys.exit(f"STOP: the first part took {used:.0f} core-seconds, over {DEAR:.0f}: tell the coordinator")
    print(f"all {len(C.parts())} parts are there")


def after():
    assert not missing()
    given()
    ok, text = P.section("after", 25, HERE / "b13_tests.py", C.WHICH, "after", *(K.name(*x) for x in C.parts()))
    P.save(C.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def gates():
    assert not missing() and P.read(C.HOME / "after.json")["ok"]
    out, lines, want = C.HOME / "gates.jsonl", [], []
    if out.exists():
        sys.exit("gates.jsonl is there")
    for bet in C.BETS:                                                      # game by game, then pass by pass
        for t in C.SAVED[C.WHICH]:
            arms = C.ARMS[C.WHICH]
            p, _ = P.call(f"gates {bet} {t}", 6, HERE / "t89_gates.py", "parts", t, *(str(PARTS / K.name(bet, a)).replace("\\", "/") for a in arms), may_fail=True)
            if p.returncode:
                sys.exit(f"the gates failed: {p.stderr[-2000:]}")           # without what it printed: those are the measures
            lines += p.stdout.splitlines()
            want += [(K.name(bet, a), s, t, *arms[a][1:]) for a in arms for s in (1, 2)]
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    whole = [(r["part"], r["seed"], r["t"], r["lam"], r["lambda_value"]) for r in rows] == want and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k != "part"}))
    M.write(out, "".join(x + "\n" for x in lines))
    print(f"gates.jsonl: {len(rows)} lines, {'each part, pass and seed once and in order, every number finite' if whole else 'NOT whole'}")
    return whole


def status():
    print(f"{len(missing())} of {len(C.parts())} parts missing; {M.spent():.0f} core-seconds of {M.MOST}")


if __name__ == "__main__":
    calls = dict(pin=pin, tests=tests, run=run, after=after, gates=gates, status=status)
    if sys.argv[2] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[2])
    print(f"{time.strftime('%H:%M:%S')} {C.WHICH} {sys.argv[2]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[2]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
