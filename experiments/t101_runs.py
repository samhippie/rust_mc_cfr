"""Topic 101, "Who decides where a shared move goes?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t101_runs.py pin                    t101/bin/96/bin: topic 96's pinned files as they are, t101_learn.py and t101_core.py, with bin/sha256.txt. Stays as it is once a part is there
    python experiments/t101_runs.py games old|fresh [CORE] the files of 1-2, or of the six bets: built, checked, unsettled or not, used or not -> games/looked.json. What is there isn't made again
    python experiments/t101_runs.py tests [CORE]           t101_tests.py's sections on 1-2 and short parts of all arms through the whole way -> tests/tested.json
    python experiments/t101_runs.py train t101-1 CORE      phase 1 of the six bets. Refused without HOME/GO-t101-1, which the coordinator makes, and before the tests hold
    python experiments/t101_runs.py draw [CORE]            t101/sets.json and phase 2's 48 game files, once phase 1 is whole, and both checked by a second route. What is there is drawn again and has to be the same
    python experiments/t101_runs.py train t101-2 CORE      phase 2: seven arms a bet, one bet after the other. Refused without HOME/GO-t101-2, before the tests hold and before the draw
    python experiments/t101_runs.py check t101-1|t101-2 [CORE]      what finished parts hold. Reads no error, lead or rise
    python experiments/t101_runs.py left | status

CORE is 20 or 22 (22 if it isn't said). The machine part is b14_run.py's (its docstring says how): idle priority, one thread, lock20 or lock22 held only while something computes, two processes may share a training, claims, one count of core-seconds, one process a part, STOP in t101 looked for before
each part and once a pass. At most 1,800 core-seconds in all, 600 of them for games, tests, draws and checks; no part starts that could cross it.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t101_core as Q                                                       # before b14_run.py: it moves HOME and the lists
import b14_run as R
import t101_games as G

K, M, HOME = Q.K, Q.M, Q.HOME
assert R.HOME == HOME == M.HOME and R.TESTED.parent.parent == HOME
ENDS = (".f64", "-seen.i64", ".pt", ".json", "-steps.csv", ".csv")
SECTIONS = (("files", 25, False), ("lot", 15, False), ("gate", 30, False), ("stored", 40, True), ("loud", 40, True), ("seeds", 25, True), ("settings", 30, True))      # name, core-seconds at most, with PyTorch
R.same_kind = lambda a, b: a.split("-")[-1] == b.split("-")[-1]             # parts of one arm cost the same


def call(what, seconds, exe, script, *args):
    """One program under the lock -> how it ended, its core-seconds"""
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of games, tests, draws and checks ({now:.0f} so far): tell the coordinator")
    with M.lock(seconds):
        p = subprocess.run([exe, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    out = p.stdout.rstrip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def make(what, family, stem, job, seconds):
    """One part in a process of its own, made in work-CORE; its files go to their place when all are there, the .csv last"""
    R.pinned(family)
    work = HOME / f"work-{M.CORE}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, cpu = R.child(f"{what}/{stem.name}", seconds, K.bin_of(family) / "t101_learn.py", K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    stems = Q.by_seed(stem)
    assert {x.name for x in work.iterdir()} == {x.name + e for x in stems for e in ENDS} and not [x for r, one in enumerate(stems) for x in Q.differs(K.read(work / f"{one.name}.json"), job, r)], f"{stem.name}: files or settings aren't what was asked for"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in ENDS:                                                          # both seeds' .csv last
        for one in stems:
            os.replace(work / (one.name + e), K.with_end(one, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {cpu:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def jobs_of(what):
    """Without the hashes of the files: phase 2's are only there after the draw, and the training compares them itself"""
    return hashlib.sha256(json.dumps([[p["stem"].name, {k: v for k, v in p["job"].items() if k != "sha"}] for p in K.parts(what)]).encode()).hexdigest()


R.make, R.jobs_of = make, jobs_of


def games(which):
    f = HOME / "games" / "looked.json"
    done = K.read(f) if f.exists() else {}
    bets = {"old": (Q.OLD,), "fresh": Q.BETS}[which]
    for bet in bets:
        if bet in done:
            G.whole(Q.plain(bet), Q.fee(bet))
        else:
            with M.lock(30):
                done[bet] = G.build(bet)
                used = M.note(f"games {bet}")
            M.write(f, json.dumps(done, indent=0))
            print(f"  built {bet}: {used:.0f} core-seconds", flush=True)
    if which == "fresh" and any("used_as" not in done[b] for b in bets):
        with M.lock(60):
            found, by = G.seen_before(bets)
            used = M.note("games, used or not")
        for b in bets:
            done[b]["used_as"] = found[b]
        M.write(f, json.dumps(done, indent=0))
        print(f"  looked for them in {by['tables']} tables with {by['trees']:,} trees and {by['names']:,} names, and among {len(by['files'])} stored files of thin poker ({', '.join(by['files'])}); {used:.0f} core-seconds")
    for bet in bets:
        r = done[bet]
        print(f"  {bet}: {r['places']:,} places, {r['raise']:,} with a raise, {r['ends']:,} ends, off the rules by {r['off_rules']:.0e}, payoffs {r['payoffs']}; plain CFR's last strategy after 5,000 passes {r['cfr_last']:.1e} of the range: {'unsettled' if r['unsettled'] else 'SETTLED'}"
              + (f"; {'used: ' + ', '.join(r['used_as']) if r['used_as'] else 'new by tree, name and content'}" if "used_as" in r else ""))
    return all(done[b]["unsettled"] and not done[b].get("used_as") for b in bets)


def short(arm):
    """A few passes of an arm on 1-2 through `make`"""
    stem, job = Q.stem(Q.OLD, arm, "tests"), Q.job(Q.OLD, arm) | dict(passes=25, keep=[0, 25])
    for one in Q.by_seed(stem):
        for e in ENDS:
            K.with_end(one, e).unlink(missing_ok=True)
    make("tests", "96", stem, job, 8)
    ok = K.there(stem, "96") and not (HOME / f"work-{M.CORE}").exists()
    line = f"{'ok  ' if ok else 'FAIL'} the whole way: 25 passes of {stem.name}: {', '.join(x.name for x in Q.by_seed(stem))}, each with {', '.join(ENDS)}"
    print(line, flush=True)
    return ok, line


def tests():
    bin_, jobs, script = R.pinned("96"), {w: jobs_of(w) for w in K.ARMS}, R.HERE / "t101_tests.py"
    done = [call("tests draw", 20, sys.executable, R.HERE / "t101_draw.py", "old")]
    done += [call(f"tests {name}", seconds, M.TORCH if torch else sys.executable, script, name) for name, seconds, torch in SECTIONS]
    done += [short(arm) for arm in ("One", *Q.ARMS)]
    done += [call("tests readers", 20, sys.executable, script, "readers")]
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps({w: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=j, tests=M.sha(script), log=[x for _, x in done]) for w, j in jobs.items()}, indent=1))
    print(f"tests: {'all hold' if ok else 'FAIL'}; {R.early():.0f} core-seconds for games and tests so far", flush=True)
    return ok


def draw():
    assert not R.missing(Q.ONE), "phase 1 comes first"
    if not check(Q.ONE):
        return False
    return call("draw", 60, sys.executable, R.HERE / "t101_draw.py", "fresh")[0] and call("check of the draw", 45, sys.executable, R.HERE / "t101_tests.py", "drawn")[0]


def check(what):
    return call(f"check {what}", 25, M.TORCH, R.HERE / "t101_tests.py", "check", what)[0]


def train(what):
    if what == Q.TWO:
        assert not [p["stem"].name for p in K.parts(what) if None in p["job"]["sha"].values()], "the draw comes first"
    R.train(what)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    core = rest.pop() if rest and rest[-1] in ("20", "22") else None
    fine = dict(pin=not rest and not core, games=rest in (["old"], ["fresh"]), tests=not rest, train=len(rest) == 1 and rest[0] in K.ARMS and core, draw=not rest, check=len(rest) == 1 and rest[0] in K.ARMS, left=not rest and not core, status=not rest and not core)
    if not fine.get(what):
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(getattr(R, what)())
    if what == "train":
        R.go(rest[0])
    M.CORE = int(core or 22)
    M.LOCK = M.DATA / f"lock{M.CORE}"
    M.begin(" ".join([what, *rest]))
    print(f"{time.strftime('%H:%M:%S')} t101 {' '.join([what, *rest])}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = {"pin": R.pin, "games": games, "tests": tests, "train": train, "draw": draw, "check": check}[what](*rest)
    sys.exit(good is False)
