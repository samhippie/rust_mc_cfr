"""Topic 84, "Creep and repair": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t84_runs.py pin       t84/bin: the trainer (as t45_learn.py), t84_core.py, t84_learn.py and F14's other files, with their hashes. Refused once a trunk, a timing or a part is there
    python experiments/t84_runs.py tests     t84_tests.py's sections, and between them the trunks they need, each against its stored part -> tests/tested.json. Then the other P trunks
    python experiments/t84_runs.py time      20 passes of every arm on 1-2, and the price of everything -> price.json
    python experiments/t84_runs.py run       the branches in the plan's order. Refuses unless tests, trunks and price allow it
    python experiments/t84_runs.py finite    whether any part or trunk has a number that isn't finite
    python experiments/t84_runs.py settings  whether every part there has the plan's settings, passes, start and kept policies
    python experiments/t84_runs.py long      amendment 2: KS1, stays and N for 1,000 passes on all six games -> t84/long, each checked against its branch of 300 passes (t84_repeat.py). Stops at the first that doesn't repeat it
    python experiments/t84_runs.py status

Arms and files: t84_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, t84/STOP looked for before each piece,
core-seconds of everything started in t84/cpu.jsonl. No error of a branch is printed anywhere, and nobody has to look at the timing runs' readings.
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import t84_core as K

BEFORE, ASK, MOST = 1_080, 3_600, 4_500                                     # core-seconds: until the branches begin; over which price the coordinator is asked before they do; the end of everything
M.BUDGET["t84"] = BEFORE if sys.argv[1:] and sys.argv[1] in ("pin", "tests", "time") else ASK if sys.argv[1:] == ["run"] else MOST      # MOST minus ASK was kept for four fresh bets; amendment 2 gives it to `long`
M.use("t84")
assert M.HOME == K.HOME
HERE, BIN = M.ROOT / "experiments", K.HOME / "bin"
PINNED = {"t45_learn.py": HERE / "t84_trainer.py", "t84_core.py": HERE / "t84_core.py", "t84_learn.py": HERE / "t84_learn.py", **{n: K.F14 / "bin" / n for n in ("t29_learn.py", "t46_learn.py", "t51_learn.py")}}
PARTS = K.HOME / "parts"


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def beside(stem, end):
    return stem.with_name(stem.name + end)


def pinned():
    """The pinned files are what sha256.txt says, and F14's are still F14's"""
    now = dict(reversed(x.split("  ")) for x in (BIN / "sha256.txt").read_text().splitlines())
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items())
    old = dict(reversed(x.split("  ")) for x in (K.F14 / "bin/sha256.txt").read_text().splitlines())
    assert all(now[n] == old[n] for n in ("t29_learn.py", "t46_learn.py", "t51_learn.py"))
    return now


def pin():
    if any((K.HOME / x).exists() for x in ("trunks", "timing-20", "parts")):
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


def train(stem, seconds, job):
    if beside(stem, ".csv").exists():
        return
    pinned()
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = call(f"{stem.parent.name}/{stem.name}", seconds, BIN / "t84_learn.py", "train", stem, json.dumps(job))
    print(f"  {time.strftime('%H:%M:%S')} {stem.parent.name}/{stem.name}, {job['passes']} passes: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def job_of(bet, arm, passes=K.LONG):
    which = K.ARMS[arm][0]
    return dict(bet=bet, variant=K.text(arm), passes=passes, start=str(K.trunk(bet, which)).replace("\\", "/") if which else None, keep=[t for t in K.KEPT_BRANCH if t <= passes], save=[t for t in K.SAVED_BRANCH if t <= passes])


# ---------------------------------------------------------------- trunks and tests


def trunk(bet, which):
    """A trunk once more, against its stored part: policies, visits, readings and, where they were kept, the last weights"""
    a, b = K.HOME / "trunks" / K.name(bet, which), K.stored(bet, which)
    train(a, 75, dict(bet=bet, variant=K.TRUNKS[which], passes=K.FULL, start=None, keep=K.KEPT, save=[K.FULL]))
    same = {e: beside(a, e).read_bytes() == beside(b, e).read_bytes() for e in (".f64", "-seen.i64")}
    lines = [[x.rsplit(",", 1)[0] for x in beside(f, ".csv").read_text().splitlines()] for f in (a, b)]      # without the last column, the time it took
    index = [read(beside(f, ".json"))["index"] for f in (a, b)]
    weights = "no weights were stored"
    if beside(b, ".pt").exists():
        said, _ = call(f"weights of {a.name}", 3, HERE / "t84_tests.py", "weights", a, b)
        weights = "last weights, latest and averaged, " + said.strip()
    ok = all(same.values()) and lines[0] == lines[1] and index[0] == index[1] and "NOT" not in weights
    text = (f"{'ok  ' if ok else 'FAIL'} trunk {which} on {bet} against {b.parent.parent.name}/parts/{b.name}, both seeds, {K.FULL} passes: {len(index[0])} kept policies {'bit for bit' if same['.f64'] else 'NOT the same'}, "
            f"visits {'the same' if same['-seen.i64'] else 'NOT the same'}, {len(lines[0]) - 1} readings {'the same' if lines[0] == lines[1] else 'NOT the same'}, {weights}")
    print(text, flush=True)
    return ok, text


def tests():
    log, good = [], []

    def section(name, seconds):
        p, used = call(f"tests {name}", seconds, HERE / "t84_tests.py", name, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        good.append(p.returncode == 0)
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)

    def again(bet, which):
        ok, text = trunk(bet, which)
        log.append(text)
        good.append(ok)

    def stop():
        if not all(good):
            save(K.HOME / f"tests/failed{time.strftime('-%H%M%S') if (K.HOME / 'tests/failed.json').exists() else ''}.json", dict(bin=pinned(), log=log))      # an older one stays
            sys.exit("a test failed; nothing more is run")
    pinned()
    for name, seconds in (("settings", 5), ("off", 40), ("steps", 25)):
        section(name, seconds)
    stop()
    for x in (("1-2", "P"), ("1-4", "P"), ("1-4", "KS")):
        again(*x)
        stop()
    for name, seconds in (("n0", 20), ("luck", 40), ("touch", 60)):
        section(name, seconds)
    stop()
    for bet in ("1-1", "2-4", "3-3", "2-2"):
        again(bet, "P")
        stop()
    section("start", 25)
    stop()
    save(K.HOME / "tests/tested.json", dict(ok=True, bin=pinned(), tests=M.sha(HERE / "t84_tests.py"), log=log))
    print("tests and trunks: all hold")


# ---------------------------------------------------------------- price


def parts():
    few = read(K.HOME / "price.json")["n0_on"]
    return [(b, a) for a in K.FIRST + K.THEN for b in K.BETS if a != "N0" or b in few]


def missing():
    return [x for x in parts() if not (PARTS / f"{K.name(*x)}.csv").exists()]


def cpu_of(what):
    return [json.loads(x)["cpu"] for x in (K.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(x)["what"] == what][-1]


def time_():
    """A branch: what a program needs beside the training, and 15 times the training of 20 passes. The same sum for a trunk's 1,000 passes is read against the trunk itself"""
    each, start = {}, {}
    for arm in K.ARMS:
        stem = K.HOME / "timing-20" / K.name("1-2", arm)
        train(stem, 30 if arm == "N0" else 10, job_of("1-2", arm, 20))
        each[arm] = read(beside(stem, ".json"))["seconds"]
        start[arm] = cpu_of(f"timing-20/{stem.name}") - each[arm]
    price = {a: start[a] + K.LONG / 20 * each[a] for a in each}
    long = read(beside(K.trunk("1-2", "P"), ".json"))["seconds"]
    n0 = price["N0"] / 2                                                    # a run: one seed
    n0_on = list(K.BETS) if n0 <= 120 else list(K.FEWER)
    total = sum(price[a] * (len(n0_on) if a == "N0" else 6) for a in price)
    used = M.spent() + M.JOB.seconds() - M.JOB.noted
    save(K.HOME / "price.json", dict(price=price, twenty_passes=each, beside=start, n0_a_run=n0, n0_on=n0_on, branches=total, used=used, everything=used + total))
    print("core-seconds a part of 300 passes, both seeds: " + ", ".join(f"{a} {x:.1f}" for a, x in price.items()))
    print("core-seconds a run (one seed) of 300 passes: " + ", ".join(f"{a} {price[a] / 2:.1f}" for a in ("P1", "G", "N0")) + f"; N0 on {', '.join(n0_on)}")
    print(f"check: P1's 20 passes make {50 * each['P1']:.1f} for 1,000, the trunk P on 1-2 took {long:.1f}")
    print(f"branches {total:.0f}, used so far {used:.0f}, together {used + total:.0f} core-seconds = {(used + total) / 3600:.2f} core-hours: {'go on' if used + total <= ASK else 'OVER, stop and tell'}")


# ---------------------------------------------------------------- the branches


def ready():
    t, p = read(K.HOME / "tests/tested.json"), read(K.HOME / "price.json")
    assert t["ok"] and t["bin"] == pinned() and t["tests"] == M.sha(HERE / "t84_tests.py"), "the tests come first"
    assert p["everything"] <= ASK, "over the limit: the coordinator has to be asked"
    return p


def run():
    price, todo = ready()["price"], missing()
    print(f"{len(todo)} parts to do", flush=True)
    for bet, arm in todo:
        train(PARTS / K.name(bet, arm), 1.2 * price[arm], job_of(bet, arm))
    print(f"all {len(parts())} parts are there")


LONGER = [(b, a) for a in ("KS1", "stays", "N") for b in K.BETS]
KEPT_LONG, SAVED_LONG = sorted({0, *range(100, 1001, 100), 260, 280, 290, 960, 980, 990}), [K.LONG, K.FULL]


def long():
    ready()
    said, price = K.HOME / "tests/long.json", read(K.HOME / "price.json")
    done = read(said) if said.exists() else {}
    each = {a: price["beside"][a] + K.FULL / 20 * price["twenty_passes"][a] for a in ("KS1", "stays", "N")}
    todo = [x for x in LONGER if K.name(*x) not in done]
    print(f"{len(todo)} parts to do, about {sum(each[a] for _, a in todo):.0f} core-seconds", flush=True)
    for bet, arm in todo:
        n = K.name(bet, arm)
        train(K.HOME / "long" / n, 1.15 * each[arm], job_of(bet, arm) | dict(passes=K.FULL, keep=KEPT_LONG, save=SAVED_LONG))
        p, _ = call(f"repeat {n}", 5, HERE / "t84_repeat.py", *(str(K.HOME / x / n).replace("\\", "/") for x in ("long", "parts")), may_fail=True)
        print(f"    {n} up to pass 300: {p.stdout.strip()}{p.stderr[-2000:]}", flush=True)
        if p.returncode:
            sys.exit("this part doesn't repeat its branch of 300 passes; nothing more is run")
        done[n] = p.stdout.strip()
        save(said, done)
    print(f"all {len(LONGER)} long parts are there and repeat the first 300 passes")


def settings():
    """Read from the files of the parts themselves"""
    bad = []
    for bet, arm in parts():
        stem = PARTS / K.name(bet, arm)
        m, want = read(beside(stem, ".json")), job_of(bet, arm)
        rows, steps = beside(stem, ".csv").read_text().splitlines(), beside(stem, ".steps.csv").read_text().splitlines()
        index = [[w, s, t] for w in ("net", "avg") for t in K.KEPT_BRANCH for s in K.SEEDS]
        sizes = beside(stem, ".f64").stat().st_size == 8 * len(index) * m["infosets"] * m["actions"] and (arm == "N0") != beside(stem, "-seen.i64").exists()
        ok = (m["variant"], m["passes"], m["start"]) == (want["variant"], want["passes"], want["start"]) and m["index"] == index and m["start_off"] == (0.0 if want["start"] else None) and m["game"] == K.game(bet).stem and sizes and len(steps) == 1 + 2 * K.LONG and len(rows) == 1 + 2 * 45
        if not ok:
            bad.append(stem.name)
    print(f"{len(parts()) - len(bad)} of {len(parts())} parts have the plan's settings, passes, start and kept policies" + "".join(f"; NOT {x}" for x in bad))
    return not bad


def finite():
    names = [PARTS / K.name(*x) for x in parts()] + [K.HOME / "long" / K.name(*x) for x in LONGER if (K.HOME / "long" / f"{K.name(*x)}.csv").exists()] + sorted({p.with_suffix("") for p in (K.HOME / "trunks").glob("*.pt")})
    said, _ = call("finite", 40, BIN / "t84_learn.py", "finite", *names)
    print(said.splitlines()[0])
    return said.startswith("not finite: 0 of")


def status():
    print(f"{len(parts()) - len(missing())} of {len(parts())} parts there; {M.spent():.0f} core-seconds of {MOST}; {sum((K.HOME / 'long' / f'{K.name(*x)}.csv').exists() for x in LONGER)} of {len(LONGER)} long parts")


if __name__ == "__main__":
    calls = dict(pin=pin, tests=tests, time=time_, run=run, long=long, finite=finite, settings=settings, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
