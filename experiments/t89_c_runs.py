"""Topic 89, part 2, arm C: the runs            (C:/Users/Sam/.venvs/cfr-lab)

C is A with lambda 0.5 for the moves' credit and for the value's target and with 1,200 games a pass, which charges for its noise (plan, step 2; amendment 2). Runs only on the coordinator's word, after the lines of the 40 parts are read.

    python experiments/t89_c_runs.py tests     t89_c_tests.py's settings and half -> t89/c/tested.json
    python experiments/t89_c_runs.py time      40 passes of C and of A on 2-2-3, and the price that follows -> t89/c/price.json
    python experiments/t89_c_runs.py run       the eight parts T-1_1_1-C and so on -> t89/parts2. Refuses unless the tests hold and t89/c/GO is there
    python experiments/t89_c_runs.py after     what the parts hold -> t89/c/after.json
    python experiments/t89_c_runs.py gates     t89_gates.py on the eight at passes 300 and 1,000 -> t89/c/gates.jsonl; prints none of the measures
    python experiments/t89_c_runs.py status

Trainer, wrapper, games and exact play are those of the 40 parts (t89/part2/bin, unchanged: C is another job for the same files). Core-seconds and STOP are in t89/c. The limit is what topic 89 has left: 4,860 less what t89/cpu.jsonl and
t89/part2/cpu.jsonl say. Everything else as in t89_part2_runs.py, whose functions these are.
"""

import json
import math
import statistics
import sys
import time

sys.dont_write_bytecode = True
import t89_part2_runs as P

M, K = P.M, P.K
WHOLE, TOPIC, HERE = 4_860, "t89/c", P.HERE
used = lambda folder: sum(json.loads(x)["cpu"] for x in (folder / "cpu.jsonl").read_text().splitlines())      # noqa: E731
M.BUDGET[TOPIC] = WHOLE - used(K.TOP) - used(K.HOME)
M.use(TOPIC)
C, PASSES, TWO = M.HOME, 40, 170                                             # core-seconds the first two parts may take together, set by the coordinator with the go
K.ARMS["C"] = (K.ARMS["A"][0].replace("games:2000", "games:1200"), 0.5, 0.5)
STEMS = [K.name(b, "C") for b in K.bets()]
TESTS = ("t89_c_tests.py", "t89_c_runs.py", "t89_part2_tests.py", "t89_gates.py")


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def tests():
    P.pinned()
    done = [P.section(f"tests {x}", s, HERE / "t89_c_tests.py", x) for x, s in (("settings", 5), ("half", 10))]
    ok = all(x for x, _ in done)
    P.save(C / "tested.json", dict(ok=ok, bin=P.pinned(), games=P.files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def timing():
    took = {}
    for arm in ("C", "A"):
        stem = C / f"timing-{PASSES}" / K.name(K.LOOK, arm)
        stem.parent.mkdir(parents=True, exist_ok=True)
        P.call(f"timing {arm}", 10, P.BIN / "t89_part2_learn.py", "train", str(stem).replace("\\", "/"), json.dumps(K.job(K.LOOK, arm) | dict(passes=PASSES, keep=[0, PASSES], save=[PASSES])))
        took[arm] = P.read(stem.with_name(stem.name + ".json"))["seconds"]
    parts = [json.loads(x) for x in (K.HOME / "cpu.jsonl").read_text().splitlines()]
    a = [r["cpu"] for r in parts if r["what"].startswith("parts2/") and r["what"].endswith("-A")]
    each = statistics.mean(a) * took["C"] / took["A"]
    P.save(C / "price.json", dict(passes=PASSES, seconds=took, a_part=statistics.mean(a), c_part=each, eight=8 * each, left=M.MOST - M.spent()))
    print(f"{PASSES} passes on {K.LOOK}: C {took['C']:.2f}, A {took['A']:.2f} core-seconds of training. A's parts took {statistics.mean(a):.1f} each (up to {max(a):.1f}), so C's {each:.0f} and all eight {8 * each:.0f} (at A's dearest {8 * max(a) * took['C'] / took['A']:.0f}); "
          f"the topic has {M.MOST - M.spent():.0f} left")


def missing():
    return [b for b in K.bets() if not (K.PARTS / f"{K.name(b, 'C')}.csv").exists()]


def run():
    t = P.read(C / "tested.json")
    assert t["ok"] and t["bin"] == P.pinned() and t["games"] == P.files() and t["tests"] == tests_sha(), "the tests come first"
    assert (C / "GO").exists(), "C runs only on the coordinator's word"
    print(f"{len(missing())} parts to do", flush=True)
    for bet in missing():
        if bet not in K.bets()[:2] and (dear := sum(r["cpu"] for r in map(json.loads, (C / "cpu.jsonl").read_text().splitlines()) if r["what"] in [f"{K.PARTS.name}/{n}" for n in STEMS[:2]])) > TWO:
            sys.exit(f"STOP: the first two parts took {dear:.0f} core-seconds, over {TWO}: tell the coordinator")
        P.train(K.PARTS, bet, "C", 85)
    print("all 8 parts are there")


def after():
    assert not missing()
    P.files()
    ok, text = P.section("after", 15, HERE / "t89_c_tests.py", "after", str(K.PARTS).replace("\\", "/"), *STEMS)
    P.save(C / "after.json", dict(ok=ok, bin=P.pinned(), log=text))
    return ok


def gates():
    assert not missing() and P.read(C / "after.json")["ok"] and not (C / "gates.jsonl").exists()
    lines = []
    for t in (300, 1000):
        p, _ = P.call(f"gates pass {t}", 15, HERE / "t89_gates.py", "parts", t, *(str(K.PARTS / n).replace("\\", "/") for n in STEMS), may_fail=True)
        if p.returncode:
            sys.exit(f"the gates failed: {p.stderr[-2000:]}")               # without what it printed: those are the measures
        lines += p.stdout.splitlines()
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    whole = [(r["part"], r["seed"], r["t"], r["lam"], r["lambda_value"]) for r in rows] == [(n, s, t, 0.5, 0.5) for t in (300, 1000) for n in STEMS for s in (1, 2)] \
        and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k != "part"}))
    M.write(C / "gates.jsonl", "".join(x + "\n" for x in lines))
    print(f"gates.jsonl: {len(rows)} lines, {'each pass, part and seed once and in order, every number finite' if whole else 'NOT whole'}")
    return whole


def status():
    print(f"{len(missing())} of 8 parts missing; {M.spent():.0f} core-seconds of the {M.MOST:.0f} the topic has left for C")


if __name__ == "__main__":
    calls = dict(tests=tests, time=timing, run=run, after=after, gates=gates, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {TOPIC} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far, {M.MOST:.0f} left for C at most", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
