"""Follow-up F23 of batch 13: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b13_f23_runs.py pin       bin: topic 89's pinned files as they are, b13_f23_core.py, _trainer.py and _learn.py, with their hashes. Refused once the look has begun
    python experiments/b13_f23_runs.py tests     b13_f23_tests.py section by section -> tests/tested.json
    python experiments/b13_f23_runs.py time      40 passes of each kind on 2-2-3 -> price.json. Over 230 core-seconds a part the look is refused
    python experiments/b13_f23_runs.py look      own and ten on 2-2-3 -> look/, then what they hold -> after.json
    python experiments/b13_f23_runs.py gates     t89_gates.py on these two and on the stored A (t89/part2/look), passes 300 and 1,000 -> look/gates.jsonl. Prints none of the measures
    python experiments/b13_f23_runs.py status

There is no command for the eight bets: the coordinator reads the look first. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in b13-f23 looked for
before each piece, core-seconds of everything started in b13-f23/cpu.jsonl, 550 at most for tests and look. Functions of t89_part2_runs.py.
"""

import json
import math
import shutil
import sys
import time

sys.dont_write_bytecode = True
import t89_part2_runs as P                                                  # for its functions; what it says about its own topic is changed in the next lines
import b13_f23_core as C

M, K = P.M, P.K
TOPIC, MOST, DEAR, PASSES, KINDS = "b13-f23", 550, 230, 40, ("own", "ten")
M.BUDGET[TOPIC] = MOST
M.use(TOPIC)
assert M.HOME == C.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, LOOK, THEIRS = P.HERE, C.HOME / "bin", C.HOME / "look", K.HOME / "bin"
OURS, TESTS = ("b13_f23_core.py", "b13_f23_trainer.py", "b13_f23_learn.py"), ("b13_f23_tests.py", "b13_f23_runs.py", "t89_part2_runs.py", "t89_gates.py")
SECTIONS = (("settings", 5), ("zero", 25), ("step", 25), ("given", 25))


def pinned():
    now, theirs = P.hashes(BIN), P.hashes(THEIRS)
    assert set(now) == set(theirs) | set(OURS) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def pin():
    if LOOK.exists():
        sys.exit("the look has begun with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    source = {n: THEIRS / n for n in P.hashes(THEIRS)} | {n: HERE / n for n in OURS}
    for n, s in source.items():
        shutil.copyfile(s, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(source)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def tests():
    pinned()
    done = [P.section(f"tests {x}", s, HERE / "b13_f23_tests.py", x) for x, s in SECTIONS]
    ok = all(x for x, _ in done)
    P.save(C.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=P.files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def allowed():
    t = P.read(C.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == P.files() and t["tests"] == tests_sha(), "the tests come first"


def train(folder, kind, seconds, **other):
    folder.mkdir(parents=True, exist_ok=True)
    begun, stem = time.time(), folder / C.name(kind)
    _, used = P.call(f"{folder.name}/{stem.name}", seconds, BIN / "b13_f23_learn.py", "train", str(stem).replace("\\", "/"), json.dumps(C.job(kind) | other))
    print(f"  {time.strftime('%H:%M:%S')} {folder.name}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return used


def timing():
    allowed()
    took = {}
    for kind in KINDS:
        train(C.HOME / f"timing-{PASSES}", kind, 15, passes=PASSES, keep=[0, PASSES], save=[PASSES])
        took[kind] = P.read(C.HOME / f"timing-{PASSES}" / f"{C.name(kind)}.json")["seconds"]
    a = P.read(C.STORED.with_name(C.STORED.name + ".json"))["seconds"]
    part = {k: x * 1000 / PASSES + 2 for k, x in took.items()}
    P.save(C.HOME / "price.json", dict(passes=PASSES, seconds=took, part=part, stored_a=a))
    print(f"{PASSES} passes: " + ", ".join(f"{k} {took[k]:.2f} core-seconds, so about {part[k]:.0f} a part" for k in KINDS) + f"; the stored A took {a:.0f}" + (f". OVER {DEAR}: tell the coordinator before the look" if max(part.values()) > DEAR else ""))
    return max(part.values()) <= DEAR


def look():
    allowed()
    assert max(P.read(C.HOME / "price.json")["part"].values()) <= DEAR, "tell the coordinator the price first"
    for kind in KINDS:
        if not (LOOK / f"{C.name(kind)}.csv").exists():
            pinned()
            train(LOOK, kind, 200)
    ok, text = P.section("after", 10, HERE / "b13_f23_tests.py", "after")
    P.save(C.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def gates():
    assert P.read(C.HOME / "after.json")["ok"]
    out, lines, want = LOOK / "gates.jsonl", [], []
    if out.exists():
        sys.exit("gates.jsonl is there")
    stems = [C.STORED, *(LOOK / C.name(k) for k in KINDS)]
    for t in (300, 1000):
        p, _ = P.call(f"gates {t}", 6, HERE / "t89_gates.py", "parts", t, *(str(s).replace("\\", "/") for s in stems), may_fail=True)
        if p.returncode:
            sys.exit(f"the gates failed: {p.stderr[-2000:]}")               # without what it printed: those are the measures
        lines += p.stdout.splitlines()
        want += [(s.name, seed, t, 0.0, 0.0) for s in stems for seed in (1, 2)]
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    whole = [(r["part"], r["seed"], r["t"], r["lam"], r["lambda_value"]) for r in rows] == want and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k != "part"}))
    M.write(out, "".join(x + "\n" for x in lines))
    print(f"look/gates.jsonl: {len(rows)} lines, {'A, own and ten, each pass and seed once and in order, every number finite' if whole else 'NOT whole'}")
    return whole


def status():
    print(f"{sum((LOOK / f'{C.name(k)}.csv').exists() for k in KINDS)} of 2 parts of the look are there; {M.spent():.0f} core-seconds of {MOST}")


if __name__ == "__main__":
    calls = dict(pin=pin, tests=tests, time=timing, look=look, gates=gates, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {TOPIC} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
