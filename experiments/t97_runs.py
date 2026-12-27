"""Topic 97, "Must an attacker have our network?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t97_runs.py pin       t97/bin: F18's pinned files and topic 88's t88_core.py as they are, t97_core.py and t97_learn.py, with their hashes. Refused once a part is there
    python experiments/t97_runs.py tests     t97_tests.py's settings and repeat -> tests/tested.json
    python experiments/t97_runs.py run       the 12 parts, 1-2 first. Refuses unless the tests hold; stops after the first two if they cost over 100 core-seconds each
    python experiments/t97_runs.py after     what the parts hold -> after.json
    python experiments/t97_runs.py status

Functions and the machine part are t88_runs.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in t97 looked for before each piece, core-seconds of everything started in t97/cpu.jsonl,
1,300 at most. What is there isn't made again. No error of a player is printed anywhere.
"""

import json
import sys
import time

sys.dont_write_bytecode = True
import t88_runs as R
import t97_core as K

R.use(K)
M, F, DEAR = R.M, K.F, 100
R.PINNED["t88_core.py"] = K.T88.HOME / "bin/t88_core.py"
TESTS = ("t97_tests.py", "t97_runs.py", "t88_runs.py")


def pinned():
    now = R.pinned()
    assert now["t88_core.py"] == R.hashes(K.T88.HOME / "bin")["t88_core.py"]
    return now


def files():
    """Every game file's hash, against F18's list"""
    now = {b: M.sha(K.game(b)) for b in F.BETS}
    assert now == {r["bets"]: r["sha"] for r in R.read(K.F18 / "games.json")}, "a game file has changed since F18"
    return now


def tests_sha():
    return {n: M.sha(R.HERE / n) for n in TESTS}


def section(name, seconds):
    p, used = R.call(name if name == "after" else f"tests {name}", seconds, R.HERE / "t97_tests.py", name, may_fail=True)
    text = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(text + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, text


def tests():
    pinned()
    done = [section("settings", 5), section("repeat", 45)]
    ok = all(x for x, _ in done)
    R.save(K.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def run():
    t = R.read(K.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == files() and t["tests"] == tests_sha(), "the tests come first"
    R.PARTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(R.missing())} parts to do", flush=True)
    for bet, arm in R.missing():
        pinned()
        cost = [json.loads(x) for x in (K.HOME / "cpu.jsonl").read_text().splitlines()]
        cost = [x["cpu"] for x in cost if x["what"].startswith(f"parts/{F.name(K.FIRST, '')}")]
        if bet != K.FIRST and min(cost) > DEAR and not (K.HOME / "GO").exists():
            sys.exit(f"STOP: the two parts on {K.FIRST} cost {' and '.join(f'{x:.0f}' for x in cost)} core-seconds, over {DEAR} each: tell the coordinator")
        begun, n = time.time(), F.name(bet, arm)
        _, used = R.call(f"parts/{n}", R.PART, R.BIN / "t97_learn.py", "train", str(R.PARTS / n).replace("\\", "/"), json.dumps(K.job(bet, arm)))
        print(f"  {time.strftime('%H:%M:%S')} parts/{n}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    print(f"all {len(K.PARTS)} parts are there")


def after():
    assert not R.missing()
    files()
    ok, text = section("after", 30)
    R.save(K.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


if __name__ == "__main__":
    calls = dict(pin=R.pin, tests=tests, run=run, after=after, status=R.status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {K.TOPIC} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
