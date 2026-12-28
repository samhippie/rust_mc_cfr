"""Follow-up F28 of batch 14: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b14_run28.py pin               b14/bin/96: topic 96's pinned files as they are and b14_learn96.py, with bin/96/sha256.txt. Stays as it is once a part is there
    python experiments/b14_run28.py games             Neutral's game files for 1-2 (tests) and the six bets -> b14/games. What is there isn't made again
    python experiments/b14_run28.py tests [CORE]      b14_tests28.py's sections, and a short part of either arm through the whole way -> tests/tested-f28.json. At most 120 core-seconds
    python experiments/b14_run28.py train f28 CORE    the twelve parts, both arms of a bet one after the other, on logical processor 20 or 22; two processes may share them. Refused without HOME/GO-f28 and before the tests hold
    python experiments/b14_run28.py check f28 [CORE]  what finished parts hold, against topic 96's stored ones. Reads no error
    python experiments/b14_run28.py left | status     of all four follow-ups

b14_run.py does the work (its docstring says how): locks, claims, count, budget, one process a part, STOP. Only its list of follow-ups is longer here, and F28 has its own list of hashes and its own record of tests, so that nothing F25 to F27 train from is written to.
In cpu.jsonl its parts begin with `train f28/`, which b14_run.py doesn't take for tests.
"""

import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
import b14_core28 as Q
import b14_run as R

K, M, HOME = Q.K, R.M, R.HOME
R.SHA, R.TESTED = HOME / "bin/96/sha256.txt", HOME / "tests/tested-f28.json"
ENDS = (".f64", "-seen.i64", ".pt", ".json", ".csv")
MOST, SECTIONS = 120, (("neutral", 30), ("quiet", 35))
M.note = lambda what: R.note(f"train {what}" if what.startswith("f28/") else what)


def make(what, family, stem, job, seconds):
    """b14_run.py's `make` with topic 96's list of files: made in work-28-CORE, moved when all are there, the .csv last"""
    R.pinned(family)
    work = HOME / f"work-28-{M.CORE}"                                       # not b14_run.py's: a training on this processor has made its own before it waits for the lock
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, cpu = R.child(f"{what}/{stem.name}", seconds, K.bin_of(family) / "b14_learn96.py", K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    m = K.read(work / f"{stem.name}.json")
    assert {x.name for x in work.iterdir()} == {stem.name + e for e in ENDS} and all(m[k] == job[k] for k in ("arm", "step", "rival", "differs", "variant", "passes", "seeds", "start")) and m["file"] == job["game"] and m["start_off"] == 0, f"{stem.name}: files or settings aren't what was asked for"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in ENDS:
        os.replace(work / (stem.name + e), K.with_end(stem, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {cpu:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


R.make = make


def games():
    import t96_games as G
    with M.lock(40):
        lines = Q.hashes(Q.OLD) if (Q.GAMES / "sha256.txt").exists() else {}
        for bet in (Q.OLD, *Q.BETS):
            to, sha = Q.game(bet, "neutral"), Q.hashes(bet)
            if to.name in lines and to.exists():
                assert M.sha(to) == lines[to.name], f"{to.name} has changed"
                continue
            assert all(M.sha(f) == sha[f.name] for f in (Q.plain(bet), Q.marks(bet)))
            tenth = set(G.read(Q.marks(bet))["tenth"])
            G.save(to, G.changed(G.read(Q.plain(bet)), lambda i: Q.GIFT if i in tenth else 0.0))      # the way t96_games.py makes the other three
            lines[to.name] = M.sha(to)
            print(f"  {to.name}: {lines[to.name]}", flush=True)
        M.write(Q.GAMES / "sha256.txt", "".join(f"{h}  {n}\n" for n, h in sorted(lines.items()) if n.endswith("-neutral.json")))
        M.note("tests f28 games")


def used():
    return sum(r["cpu"] for r in R.entries() if r["what"].startswith("tests f28"))


def fits(seconds):
    if used() + seconds > MOST:
        sys.exit(f"STOP: this could cross the {MOST} core-seconds of F28's tests ({used():.0f} so far): tell the coordinator")


def section(name, seconds, *args):
    p, cpu = R.child(name, seconds, R.HERE / "b14_tests28.py", *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{cpu:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def short(arm):
    """20 passes on 1-2 through b14_run.py's `make`"""
    stem, job = HOME / "tests" / f"thin-1_2-f0p3-{arm}", Q.job(Q.OLD, arm) | dict(passes=20, keep=[0, 20])
    for f in stem.parent.glob(stem.name + "[-.]*"):
        f.unlink()
    make("tests f28", "96", stem, job, 8)
    m = K.read(stem.with_name(stem.name + ".json"))
    ok = K.there(stem, "96") and m["start_off"] == 0 and m["silent"] == ({"Quiet": len(set(K.read(Q.marks(Q.OLD))["raise"])) - len(K.read(Q.marks(Q.OLD))["tenth"]), "Neutral": None}[arm]) and m["file"] == job["game"]
    line = f"{'ok  ' if ok else 'FAIL'} the whole way: 20 passes of {stem.name}: {', '.join(sorted(f.name[len(stem.name):] for f in stem.parent.glob(stem.name + '[-.]*')))}; the start is phase 1's play, off by {m['start_off']:g}; silent places: {m['silent']}"
    print(line, flush=True)
    return ok, line


def tests():
    bin_, jobs = R.pinned("96"), R.jobs_of("f28")
    fits(5)
    with M.lock(75):                                                        # one turn for all: beside other trainings each wait for the lock is a whole part
        done = []
        for name, seconds in SECTIONS:
            fits(seconds)
            done.append(section(f"tests f28 {name}", seconds, name))
        for arm in K.ARMS["f28"]:
            fits(8)
            done.append(short(arm))
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps(dict(f28=dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(R.HERE / "b14_tests28.py"), log=[x for _, x in done])), indent=1))
    print(f"tests of f28: {'all hold' if ok else 'FAIL'}; {used():.0f} core-seconds of {MOST}", flush=True)
    return ok


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    core = rest.pop() if rest and rest[-1] in ("20", "22") else None
    fine = dict(pin=not rest and not core, games=not rest and not core, tests=not rest, train=rest == ["f28"] and core, check=rest == ["f28"], left=not rest and not core, status=not rest and not core)
    if not fine.get(what):
        sys.exit(__doc__)
    if what in ("left", "status"):
        if what == "status":
            print("(whether the tests hold is right here for f28 alone; b14_run.py knows the others)")
        sys.exit(getattr(R, what)())
    if what == "train":
        R.go("f28")
    M.CORE = int(core or 20)
    M.LOCK = M.DATA / f"lock{M.CORE}"
    M.begin("train f28" if what == "train" else "check f28" if what == "check" else f"tests f28 {what}")
    print(f"{time.strftime('%H:%M:%S')} b14 {what} f28, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = {"pin": lambda: R.pin("96"), "games": games, "tests": tests, "train": lambda: R.train("f28"), "check": lambda: section("check f28", 25, "check")[0]}[what]()
    sys.exit(good is False)
