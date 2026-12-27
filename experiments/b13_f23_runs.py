"""Follow-up F23 of batch 13: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b13_f23_runs.py pin       bin: topic 89's pinned files as they are, b13_f23_core.py, _trainer.py and _learn.py, with their hashes. Refused once the look has begun
    python experiments/b13_f23_runs.py tests     b13_f23_tests.py section by section -> tests/tested.json. `step` and `given` are carried over from tests/tested-first.json as long as the learner and the trainer are the ones they ran with
    python experiments/b13_f23_runs.py time      40 passes of each kind on 2-2-3 -> price.json. Over 230 core-seconds a part the look is refused, and so it is when it wouldn't fit into the limit
    python experiments/b13_f23_runs.py look      own and ten on 2-2-3 -> look/, then what they hold -> after.json
    python experiments/b13_f23_runs.py gates     t89_gates.py on these two at passes 300, 995 and 1,000 and on the stored A (t89/part2/look) at 300 and 1,000 -> look/gates.jsonl, 16 lines. Prints none of the measures
  the eight bets, only when the coordinator has read the look; KIND is own or ten, and nothing starts without it:
    python experiments/b13_f23_runs.py parts KIND           T-BET-KIND, 1,000 passes, for the eight bets -> parts/. Refused unless HOME/GO holds that kind; what is there isn't made again
    python experiments/b13_f23_runs.py parts-after KIND     what the eight hold -> parts-after.json
    python experiments/b13_f23_runs.py parts-gates KIND     the gates script on them at 300, 995 and 1,000 -> HOME/gates.jsonl, 48 lines. Prints none of the measures
    python experiments/b13_f23_runs.py status

GO is made by hand after the coordinator's word: the kind and nothing else. LIMIT, made by hand too, holds the core-seconds the coordinator allows for all of F23; without it they are the 550 for tests and look, which the eight bets don't fit in. Before each
of the eight parts the ones still to do are counted at the price of the last one, and nothing starts that wouldn't fit.
The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in b13-f23 looked for before each piece, core-seconds of everything started in b13-f23/cpu.jsonl. Functions of t89_part2_runs.py.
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
M.BUDGET[TOPIC] = float((C.HOME / "LIMIT").read_text()) if (C.HOME / "LIMIT").exists() else MOST
M.use(TOPIC)
assert M.HOME == C.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, LOOK, PARTS, THEIRS = P.HERE, C.HOME / "bin", C.HOME / "look", C.HOME / "parts", K.HOME / "bin"
OURS, TESTS = ("b13_f23_core.py", "b13_f23_trainer.py", "b13_f23_learn.py"), ("b13_f23_tests.py", "b13_f23_runs.py", "t89_part2_runs.py", "t89_gates.py")
SECTIONS, CARRIED = (("settings", 5), ("middle", 25), ("zero", 30)), ("step", "given")
LAST = {"look": (10, 10), "parts": (45, 60)}                                # core-seconds kept for the after-checks and the gates


def pinned():
    now, theirs = P.hashes(BIN), P.hashes(THEIRS)
    assert set(now) == set(theirs) | set(OURS) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def pin():
    if LOOK.exists() or PARTS.exists():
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


def carried():
    """The first tests' results that still hold: everything pinned but b13_f23_core.py (kept and saved passes alone) is what they ran with"""
    first = P.read(C.HOME / "tests/tested-first.json")
    now = pinned()
    assert first["ok"] and first["games"] == P.files() and {n for n in now if now[n] != first["bin"][n]} <= {"b13_f23_core.py"} and set(now) == set(first["bin"])
    log = [x for x in first["log"] if x.startswith(("ok   two extra steps", "ok   the games' draws"))]
    assert len(log) == len(CARRIED)
    return dict(sections=CARRIED, file="tests/tested-first.json", core=first["bin"]["b13_f23_core.py"], log=log)


def tests():
    old = carried()
    done = []
    for x, s in SECTIONS:
        done.append(P.section(f"tests {x}", s, HERE / "b13_f23_tests.py", x))
        if not done[-1][0]:
            break
    ok = len(done) == len(SECTIONS) and all(x for x, _ in done)
    P.save(C.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=P.files(), tests=tests_sha(), log=[x for _, x in done], carried=old))
    print("tests: " + ("all hold; step and given carried over from the first time" if ok else "FAIL"))
    return ok


def allowed():
    t = P.read(C.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == P.files() and t["tests"] == tests_sha(), "the tests come first"


def fits(what, parts):
    """parts: core-seconds of those still to do"""
    need = M.spent() + M.JOB.seconds() - M.JOB.noted + sum(parts) + sum(LAST[what])
    if parts and need > M.MOST:
        sys.exit(f"STOP: with {len(parts)} parts of about {parts[0]:.0f}, after-checks and gates F23 would come to {need:.0f} core-seconds, over {M.MOST:.0f}: tell the coordinator")


def train(stem, kind, bet, seconds, **other):
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = P.call(f"{stem.parent.name}/{stem.name}", seconds, BIN / "b13_f23_learn.py", "train", str(stem).replace("\\", "/"), json.dumps(C.job(kind, bet) | other))
    print(f"  {time.strftime('%H:%M:%S')} {stem.parent.name}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return used


def there(stem):
    return stem.with_name(stem.name + "-extra.csv").exists() and P.read(stem.with_name(stem.name + ".json")).get("extra", {}).get("steps") is not None      # the learner's last file


def timing():
    allowed()
    took = {}
    for kind in KINDS:
        stem = C.HOME / f"timing-{PASSES}" / C.name(kind)
        train(stem, kind, C.LOOK, 15, passes=PASSES, keep=[0, PASSES], save=[PASSES])
        took[kind] = P.read(stem.with_name(stem.name + ".json"))["seconds"]
    a = P.read(C.STORED.with_name(C.STORED.name + ".json"))["seconds"]
    part = {k: x * 1000 / PASSES + 2 for k, x in took.items()}
    P.save(C.HOME / "price.json", dict(passes=PASSES, seconds=took, part=part, stored_a=a))
    print(f"{PASSES} passes: " + ", ".join(f"{k} {took[k]:.2f} core-seconds, so about {part[k]:.0f} a part" for k in KINDS) + f"; the stored A took {a:.0f}" + (f". OVER {DEAR}: tell the coordinator before the look" if max(part.values()) > DEAR else ""))
    fits("look", list(part.values()))
    return max(part.values()) <= DEAR


def look():
    allowed()
    price = P.read(C.HOME / "price.json")["part"]
    assert max(price.values()) <= DEAR, "tell the coordinator the price first"
    for kind in KINDS:
        if not there(C.stem(kind)):
            pinned()
            fits("look", [price[k] for k in KINDS if not there(C.stem(k))])
            train(C.stem(kind), kind, C.LOOK, price[kind])
    ok, text = P.section("after", 10, HERE / "b13_f23_tests.py", "after", *(C.name(k) for k in KINDS))
    P.save(C.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def measured(out, groups):
    """t89_gates.py on groups of parts of one game each -> its lines. groups: (pass, stems)"""
    lines, want = [], []
    if out.exists():
        sys.exit(f"{out.name} is there")
    for t, stems in groups:
        p, _ = P.call(f"gates {stems[-1].name} {t}", 6, HERE / "t89_gates.py", "parts", t, *(str(s).replace("\\", "/") for s in stems), may_fail=True)
        if p.returncode:
            sys.exit(f"the gates failed: {p.stderr[-2000:]}")               # without what it printed: those are the measures
        lines += p.stdout.splitlines()
        want += [(s.name, seed, t, 0.0, 0.0) for s in stems for seed in (1, 2)]
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    whole = [(r["part"], r["seed"], r["t"], r["lam"], r["lambda_value"]) for r in rows] == want and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k != "part"}))
    M.write(out, "".join(x + "\n" for x in lines))
    print(f"{out.parent.name}/{out.name}: {len(rows)} lines, {'each part, pass and seed once and in order, every number finite' if whole else 'NOT whole'}")
    return whole


def gates():
    assert P.read(C.HOME / "after.json")["ok"]
    ours = [C.stem(k) for k in KINDS]
    return measured(LOOK / "gates.jsonl", [(300, [C.STORED, *ours]), (995, ours), (1000, [C.STORED, *ours])])


def chosen(kind):
    """The coordinator has read the look and named this kind"""
    go = C.HOME / "GO"
    if not (LOOK / "gates.jsonl").exists() or not go.exists() or go.read_text().strip() != kind:
        sys.exit(f"refused: the eight bets wait for the coordinator's word on the look (GO with `{kind}` in it)")
    other = next(k for k in KINDS if k != kind)
    assert not any(there(C.stem(other, b)) for b in K.bets()), f"parts of {other} are there; one kind alone goes on"


def parts(kind):
    chosen(kind)
    allowed()
    assert P.read(C.HOME / "after.json")["ok"]
    price = [json.loads(x)["cpu"] for x in (C.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(x)["what"] == f"look/{C.name(kind)}"][-1]
    todo = [b for b in K.bets() if not there(C.stem(kind, b))]
    print(f"{len(todo)} of {len(K.bets())} parts to do; the look's took {price:.0f}", flush=True)
    while todo:
        pinned()
        fits("parts", [price] * len(todo))
        bet = todo.pop(0)
        price = train(C.stem(kind, bet), kind, bet, 1.25 * price)
    print(f"all {len(K.bets())} parts are there")


def whole(kind):
    chosen(kind)
    assert all(there(C.stem(kind, b)) for b in K.bets()), "parts are missing"


def parts_after(kind):
    whole(kind)
    ok, text = P.section("parts-after", LAST["parts"][0], HERE / "b13_f23_tests.py", "after", *(C.name(kind, b) for b in K.bets()))
    P.save(C.HOME / "parts-after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def parts_gates(kind):
    whole(kind)
    assert P.read(C.HOME / "parts-after.json")["ok"]
    return measured(C.HOME / "gates.jsonl", [(t, [C.stem(kind, b)]) for b in K.bets() for t in C.SAVED])


def status():
    print(f"{sum(there(C.stem(k)) for k in KINDS)} of 2 parts of the look are there; eight bets: " + ", ".join(f"{k} {sum(there(C.stem(k, b)) for b in K.bets())}" for k in KINDS) + f"; {M.spent():.0f} core-seconds of {M.MOST:.0f}")


if __name__ == "__main__":
    calls, eight = dict(pin=pin, tests=tests, time=timing, look=look, gates=gates, status=status), {"parts": parts, "parts-after": parts_after, "parts-gates": parts_gates}
    what, *rest = sys.argv[1:] or [""]
    if what in eight and (len(rest) != 1 or rest[0] not in KINDS):
        sys.exit(f"refused: `{what}` needs the kind, own or ten")
    if what not in calls | eight or what in calls and rest:
        sys.exit(__doc__)
    M.begin(" ".join(sys.argv[1:]))
    print(f"{time.strftime('%H:%M:%S')} {TOPIC} {' '.join(sys.argv[1:])}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = (calls | eight)[what](*rest)
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
