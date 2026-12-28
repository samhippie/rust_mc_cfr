"""Follow-up F31 of batch 15, "Is it the pull or its even share that helps?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b15_f31_run.py pin             b15-f31/bin: the rivals' pinned trainer files as they are, b15_f31_learn.py beside them. Stays as it is once a part is there
    python experiments/b15_f31_run.py tests [CORE]    b15_f31_tests.py for both kinds of game, and a short part of each through the whole way -> tests/tested.json
    python experiments/b15_f31_run.py train CORE      the parts that are missing, on logical processor CORE (20 or 22); two processes may share them. Refused without HOME/GO-f31, which the coordinator makes, and before the tests hold
    python experiments/b15_f31_run.py check [CORE]    what finished parts hold. Reads no error
    python experiments/b15_f31_run.py left | status

Arms, parts and files: b15_f31_core.py. The machine part is b14_run.py's (its docstring says how): idle priority, one thread, lock20 or lock22 held only while something computes, claims, one count of core-seconds, one process a part, STOP in b15-f31 looked for before each part and once a pass.
At most 1,900 core-seconds in all, 400 of them for tests and checks; no part starts that could cross it.
"""

import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
import b15_f31_core as Q                                                    # before b14_run.py: it moves HOME and the lists
import b14_run as R

K, M, HOME, GO = Q.K, Q.M, Q.HOME, Q.HOME / "GO-f31"
assert R.HOME == HOME == M.HOME and R.TESTED.parent.parent == HOME
R.same_kind = lambda a, b: a[:4] == b[:4]                                   # poker, dice and thin poker each have their price
SCRIPT = R.HERE / "b15_f31_tests.py"


def make(what, family, stem, job, seconds):
    """One part in a process of its own, made in work-CORE; its files go to their place when all are there, the .csv last"""
    R.pinned(family)
    work = HOME / f"work-{M.CORE}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, cpu = R.child(f"{what}/{stem.name}", seconds, K.bin_of(family) / "b15_f31_learn.py", K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    m, ends = K.read(work / f"{stem.name}.json"), Q.ends(family)
    assert {x.name for x in work.iterdir()} == {stem.name + e for e in ends} and all(m[k] == job[k] for k in ("arm", "rival", "differs", "file", "variant", "passes")), f"{stem.name}: files or settings aren't what was asked for"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in ends:
        os.replace(work / (stem.name + e), K.with_end(stem, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {cpu:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


R.make = make


def section(what, seconds, *args):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of tests and checks ({now:.0f} so far): tell the coordinator")
    p, cpu = R.child(what, seconds, SCRIPT, *args)
    out = p.stdout.rstrip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{cpu:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def short(what, game, arm):
    """100 passes of a part through `make`, with averaged weights from pass 50 on"""
    family, stem, job = K.FAMILY[what], HOME / "tests" / f"short-{Q.stem(what, game, arm).name}", Q.job(what, game, arm) | dict(passes=100)
    job["variant"] = job["variant"].replace("avg_from:200", "avg_from:50")
    for e in Q.ends(family):
        K.with_end(stem, e).unlink(missing_ok=True)
    make("tests", family, stem, job, 10)
    return section("tests, short part", 6, "short", what, stem.name, json.dumps(job))


def tests():
    bins, jobs = {w: R.pinned(f) for w, f in K.FAMILY.items()}, {w: R.jobs_of(w) for w in K.ARMS}
    for what in K.ARMS:
        t = (K.read(R.TESTED) if R.TESTED.exists() else {}).get(what, {})
        if t.get("ok") and (t["bin"], t["jobs"], t["tests"]) == (bins[what], jobs[what], M.sha(SCRIPT)):
            print(f"tests of {what}: hold since {t['at']}, nothing of it has changed", flush=True)
            continue
        done = [section(f"tests {what} {name}", seconds, name, what) for name, seconds in (("rivals", 45), ("reference", 25))]
        done.append(short(what, *dict(f31s=(("K3", 67190), "B"), f31t=("1-1", "A"))[what]))
        ok, all_ = all(x for x, _ in done), K.read(R.TESTED) if R.TESTED.exists() else {}
        M.write(R.TESTED, json.dumps(all_ | {what: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bins[what], jobs=jobs[what], tests=M.sha(SCRIPT), log=[x for _, x in done])}, indent=1))
        print(f"tests of {what}: {'all hold' if ok else 'FAIL'}; {R.early():.0f} core-seconds for tests so far", flush=True)
    return all(K.read(R.TESTED)[w]["ok"] for w in K.ARMS)


def go():
    if not GO.exists():
        sys.exit("refused: the training waits for the coordinator's GO-f31")


def train():
    for what in K.ARMS:
        R.allowed(what)
    for what in K.ARMS:
        R.train(what)


def check():
    return all([section(f"check {what}", 25, "check", what)[0] for what in K.ARMS])


def status():
    tested = K.read(R.TESTED) if R.TESTED.exists() else {}
    for what in K.ARMS:
        print(f"{what}: {len(K.parts(what)) - len(R.missing(what))} of {len(K.parts(what))} parts; tests {'hold' if tested.get(what, {}).get('ok') else 'missing or failed'}")
    print(f"GO-f31 {'is' if GO.exists() else 'is not'} there, STOP {'is' if (HOME / 'STOP').exists() else 'is not'}; {M.spent():.0f} of {K.MOST} core-seconds")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what not in ("pin", "tests", "train", "check", "left", "status") or rest not in ([], ["20"], ["22"]) or what in ("pin", "left", "status") and rest or what == "train" and not rest:
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(dict(left=R.left, status=status)[what]())
    if what == "train":
        go()                                                                # refused before anything is started or counted
    M.CORE = int(rest[0]) if rest else 22
    M.LOCK = M.DATA / f"lock{M.CORE}"
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} b15-f31 {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = dict(pin=R.pin, tests=tests, train=train, check=check)[what]()
    sys.exit(good is False)
