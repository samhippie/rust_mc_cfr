"""Follow-up F29 of batch 15: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b15_f29_run.py pin             b15-f29/bin/T/bin: t103's pinned files as they are and b15_f29_learn.py; hashes in b15-f29/bin/sha256.txt
    python experiments/b15_f29_run.py tests [CORE]    b15_f29_tests.py section by section and a short part through the whole way -> tests/tested.json
    python experiments/b15_f29_run.py train CORE      the parts that are missing, on logical processor CORE (20 or 22); two processes may share them. Refused without HOME/GO-f29, which the coordinator makes, and before the tests hold
    python experiments/b15_f29_run.py check [CORE]    what the parts hold. Reads no error
    python experiments/b15_f29_run.py left | status

Arms, parts and files: b15_f29_core.py. b14_run.py does the work (its docstring says how); what it knows of its own follow-ups is replaced below, in this process alone.
CORE-SECONDS: 1,700 at most in all, tests and checks 150 of them; no part starts that would cross it. No error or level of any player is read or printed anywhere here.
"""

import json
import sys
import time

sys.dont_write_bytecode = True
import b15_f29_core as K
import b14_run as R

M, HOME, HERE = K.M, K.HOME, R.HERE
R.K, R.HOME, R.SHA, R.TESTED = K, HOME, HOME / "bin/sha256.txt", HOME / "tests/tested.json"
M.use("b15-f29")
WHAT = "f29"
SECTIONS = (("jobs", 8), ("repeat", 35), ("arms", 12))


def wanted(family):
    """t103's pinned files, by the list t103 keeps of them"""
    return {n.split("/")[-1]: h for n, h in R.hashes(K.K103.HOME / "bin/sha256.txt").items()}


R.wanted = wanted


def files():
    """t103's games are the ones it checked"""
    rows = {r["bets"]: r["sha"] for r in K.read(K.K103.HOME / "games.json")}
    assert rows == {b: M.sha(K.job(b, "R60")["game"]) for b in K.BETS}, "a game file of t103 has changed"


def section(what, seconds, *args):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of tests and checks ({now:.0f} so far): tell the coordinator")
    p, used = R.child(what, seconds, HERE / "b15_f29_tests.py", *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def short():
    """20 passes of K60 on F18's 1-4 through b14_run.py's `make`, and what the coordinator's libraries read of it"""
    import numpy as np
    import b12_lib
    import b13_lib
    game = K.text(K.K103.F18 / "games/thin_1_4.json")
    stem, job = HOME / "tests/thin-1_4-K60", K.job("1-3", "K60") | dict(game=game, exact=K.text(K.F.exact("1-4")), passes=20, keep=[0, 10, 20], save=[10, 20])
    for e in (".f64", ".json", ".csv", ".pt", "-seen.i64"):
        K.with_end(stem, e).unlink(missing_ok=True)
    R.make("tests", "T", stem, job, 8)
    with M.lock(5):
        g = b12_lib.Game(game)
        o, kept = b12_lib.plays(K.text(stem), g)
        x, off = np.array(json.load(open(game))["inputs"], float), 0.0
        for t in (10, 20):
            w = b13_lib.weights(K.text(stem), t)
            for r, s in enumerate((1, 2)):
                off = max(off, abs(b13_lib.net(g, x, w, r)[0] - kept["net", s, t]).max())
        m = K.read(K.with_end(stem, ".json"))
        M.note("tests short")
    same = set(m) == set(K.read(K.with_end(K.rival("1-3"), ".json")))
    ok = off < 2e-5 and same and (m["lambda"], m["lambda_value"], m["coin"], o["rate"], o["clip"], o["brake"], o["rounds"]) == (0.6, 0.6, 0, 0.003, 0, 4, 2) and not (HOME / f"work-{M.CORE}").exists()
    text = f"{'ok  ' if ok else 'FAIL'} the whole way: 20 passes of K60 on 1-4 made in a folder of its own and moved; b13_lib.py reads the weights at both saved passes, their play is the kept one to {off:.0e}; the .json has t103's fields"
    print(text, flush=True)
    return ok, text


def tests():
    bin_, jobs = R.pinned("T"), R.jobs_of(WHAT)
    files()
    (HOME / "tests").mkdir(exist_ok=True)
    done = [section(f"tests {x}", s, x) for x, s in SECTIONS] + [short()]
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps({WHAT: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(HERE / "b15_f29_tests.py"), log=[x for _, x in done])}, indent=1))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def train():
    files()
    R.train(WHAT)


def check():
    return section("check", 25, "check")[0]


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    calls = dict(pin=lambda: R.pin("T"), tests=tests, train=train, check=check, left=R.left, status=R.status)
    core = int(rest.pop()) if rest and rest[-1] in ("20", "22") else 20 if what != "train" else None
    if what not in calls or core is None or rest:
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(calls[what]())
    if what == "train":
        R.go(WHAT)                                                          # refused before anything is started or counted
    M.CORE, M.LOCK = core, M.DATA / f"lock{core}"
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} b15-f29 {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
