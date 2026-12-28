"""Topic 100: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t100_run.py pin             t100/bin/T/bin: topic 94's pinned files as they are, b14_learn.py as F25 pinned it, t100_learn.py; hashes in t100/bin/sha256.txt. Stays as it is once a part is there
    python experiments/t100_run.py games [CORE]    2-3-2, 3-1-1, 3-1-2 and 3-2-2 by topic 94's own program: used, settled, rules, exact play -> t100/games, exact, games.json. What is there isn't made again
    python experiments/t100_run.py tests [CORE]    t100_tests.py section by section, a short part through the whole way, exact worths and gap against b12_lib.py and b13_lib.py, prices -> tests/tested.json
    python experiments/t100_run.py train CORE      the parts that are missing, on logical processor CORE (20 or 22); two processes may share them. Refused without HOME/GO-t100, which the coordinator makes, and before the tests hold
    python experiments/t100_run.py check [CORE]    what the parts hold. Reads no error
    python experiments/t100_run.py left | status

Arms, parts and files: t100_core.py. b14_run.py does the work (its docstring says how): locks lock20 and lock22, claims, one count of core-seconds, budget, one process a part, STOP. What it knows of its own follow-ups is replaced below, in this process alone.
CORE-SECONDS: 3,240 at most in all, games, tests and checks 500 of them; no part starts that would cross it together with the one another process is making. No error or level of any player is read or printed anywhere here.
"""

import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
if sys.argv[1:2] == ["games"]:
    import t94_runs as G94                                                  # its own imports have to come before t94_core.py moves the HOMEs
import t100_core as K
import b14_run as R

M, HOME, HERE, C94 = K.M, K.HOME, R.HERE, K.C94
R.K, R.HOME, R.SHA, R.TESTED = K, HOME, HOME / "bin/sha256.txt", HOME / "tests/tested.json"
M.use("t100")
WHAT = "t100"
SECTIONS = (("jobs", 8), ("plain", 45), ("taught", 45), ("credit", 40), ("dice", 25))
ENDS = (".f64", "-seen.i64", ".pt", ".csv", "-credit.csv", "-extra.csv", ".json")


def make(what, family, stem, job, seconds):
    """b14_run.py's `make` with our files: one part in a process of its own; its files go to their place when all are there, the .json last"""
    R.pinned(family)
    files()
    work = HOME / f"work-{M.CORE}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, used = R.child(f"{what}/{stem.name}", seconds, K.bin_of(family) / "t100_learn.py", K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    ends = [e for e in ENDS if e != "-extra.csv" or job["extra"]]
    m = K.read(work / f"{stem.name}.json")
    assert {x.name for x in work.iterdir()} == {stem.name + e for e in ends} and all(m[k] == job[k] for k in ("arm", "credit", "stop", "step", "rival", "differs", "variant", "passes", "lambda", "lambda_value")) and m["file"] == job["game"], f"{stem.name}: files or settings aren't what was asked for"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in ends:
        os.replace(work / (stem.name + e), K.with_end(stem, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


R.make = make


# ---------------------------------------------------------------- the four fresh bets


def games():
    """Topic 94's `check_games`; its own eight bets count as used, too, here"""
    before, theirs = G94.used_before, C94.HOME

    def used():
        trees, names = before()
        assert all(C94.lab_name(b) in names for b in (*K.STORED, *C94.USED)), "topic 94's bets aren't among the used ones"
        return trees, names
    G94.used_before, C94.HOME = used, HOME                                  # it leaves out the list that lies in HOME: ours, not topic 94's
    try:
        rows, good = G94.check_games(K.FRESH, HOME, 4, "games")
    finally:
        G94.used_before, C94.HOME = before, theirs
    print(f"{len(good)} of 4 can be used: {', '.join(good)}")
    files()
    return tuple(good) == K.FRESH


def files():
    """The fresh bets' files are the ones that were checked"""
    rows = {r["bets"]: r for r in K.read(HOME / "games.json")}
    assert set(rows) == set(K.FRESH) and all(not r["used"] and not r["settled"] and r["errors_off"] < 1e-12 and M.sha(HOME / "games" / f"{C94.file(b)}.json") == r["sha"] and M.sha(HOME / "exact" / f"{C94.file(b)}.f64") == r["exact_sha"] and (HOME / "exact" / f"{C94.file(b)}.pt").exists() for b, r in rows.items()), "the fresh bets come first"


# ---------------------------------------------------------------- tests


def section(what, seconds, *args):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of games, tests and checks ({now:.0f} so far): tell the coordinator")
    p, used = R.child(what, seconds, HERE / "t100_tests.py", *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def line(ok, text):
    text = f"{'ok  ' if ok else 'FAIL'} {text}"
    print(text, flush=True)
    return bool(ok), text


def by_library():
    """t100_learn.py's worths of six stored plays against b12_lib.py's"""
    import numpy as np
    import b12_lib
    out = HOME / "tests/worths.f64"
    ok, text = section("tests worths", 20, "worths", K.text(out))
    with M.lock(10):
        g = b12_lib.Game(K.text(K.top(K.LOOK) / "games" / f"{C94.file(K.LOOK)}.json"))
        _, kept = b12_lib.plays(K.text(K.rival(K.LOOK)), g)
        ours, off, n = np.fromfile(out).reshape(6, g.n), np.zeros((2, 2)), 0
        for x, (t, s) in zip(ours, [(t, s) for t in (100, 300, 1000) for s in (1, 2)]):
            q = kept["net", s, t]
            W, vis = g.worths(q)
            miss = abs(x - (W * q).sum(1) / q.sum(1))
            for p in (0, 1):
                for e, here in enumerate((g.free, ~g.free)):
                    off[e, p] = max(off[e, p], miss[here & (g.seat == p)].max())
            n += g.n
        M.note("tests library")
    return line(ok and off.max() < 1e-6, f"worths by b12_lib.py: {n:,} places of six stored plays of topic 94's L75 on 2-2-3 (passes 100, 300, 1,000, both seeds): off by at most {off[0, 0]:.0e} and {off[0, 1]:.0e} at the two seats' choices, {off[1, 0]:.0e} and {off[1, 1]:.0e} at their empty places")[0], text


def short():
    """XV up to pass 20 through `make`, and what the coordinator's libraries read of it"""
    import csv
    import numpy as np
    import b12_lib
    import b13_lib
    stem, job = HOME / "tests" / C94.name(K.LOOK, "XV"), K.job(K.LOOK, "XV") | dict(stop=20, keep=[0, 10, 20], save=[20])
    for e in ENDS:
        K.with_end(stem, e).unlink(missing_ok=True)
    make("tests", "T", stem, job, 12)
    with M.lock(10):
        g = b12_lib.Game(job["game"])
        o, kept = b12_lib.plays(K.text(stem), g)
        x, w = np.array(json.load(open(job["game"]))["inputs"], float), b13_lib.weights(K.text(stem), 20)
        with open(K.with_end(stem, "-credit.csv"), newline="") as f:
            rows = {(int(r["t"]), int(r["seed"])): r for r in csv.DictReader(f)}
        follows, off = np.flatnonzero([u >= 0 and g.free[u // g.A] for u in g.before]), [0.0, 0.0]
        for r, s in enumerate((1, 2)):
            q, own = b13_lib.net(g, x, w, r)
            W, vis = g.worths(q)
            gap = (vis[follows] @ (own[follows] - (W[follows] * q[follows]).sum(1)) ** 2 / vis[follows].sum()) ** 0.5
            off = [max(off[0], abs(q - kept["net", s, 20]).max()), max(off[1], abs(float(rows[20, s]["gap"]) / gap - 1))]
        M.note("tests short")
    return line(off[0] < 2e-5 and off[1] < 1e-4 and len(rows) == 40 and sum(r["gap"] != "" for r in rows.values()) == 4 and not (HOME / f"work-{M.CORE}").exists(),
                f"the whole way: 20 passes of XV on 2-2-3 made in a folder of its own and moved ({', '.join(e for e in ENDS)}); b13_lib.py reads the weights, their play is the kept one to {off[0]:.0e}, and the gap in -credit.csv is t100_recount.py's own to {off[1]:.0e} of itself")


def prices(plain):
    """What a part of 300 passes costs, from 30 passes of every arm and the 300 of X in `plain`"""
    ok, text = section("tests price", 40, "price")
    took = json.loads(text.splitlines()[-1])
    whole = float(plain.split(" core-seconds of training")[0].split()[-1])
    part = {a: took[a] * whole / took["X"] + 3 for a in K.ARM}              # 3: starting PyTorch, reading and writing
    total = sum(part[p["job"]["arm"]] for p in K.parts())
    M.write(HOME / "price.json", json.dumps(dict(thirty=took, x_300=whole, part=part, all=total), indent=1))
    return line(ok, "a part costs about " + ", ".join(f"{a} {x:.0f}" for a, x in part.items()) + f" core-seconds; the {len(K.parts())} parts {total:.0f} ({total / 3600:.2f} core-hours)")


def tests(*some):
    """some: single sections while the tests are written; only a run of all of them counts"""
    bin_, jobs = R.pinned("T"), R.jobs_of(WHAT)
    files()
    (HOME / "tests").mkdir(exist_ok=True)
    done = {x: section(f"tests {x}", s, x) for x, s in SECTIONS if not some or x in some}
    if not some or "library" in some:
        done["library"] = by_library()
    if not some or "short" in some:
        done["short"] = short()
    if not some or "price" in some:
        done["price"] = prices(done["plain"][1])
    ok = all(x for x, _ in done.values())
    if not some:
        M.write(R.TESTED, json.dumps({WHAT: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(HERE / "t100_tests.py"), log=[x for _, x in done.values()])}, indent=1))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def pin():
    R.pin("T")
    theirs = R.hashes(K.F25 / "bin/sha256.txt")
    assert all(M.sha(K.bin_of("T") / n.split("/")[-1]) == h for n, h in theirs.items() if n.startswith("T/")), "not the files F25's L75-V was trained with"


def train():
    files()
    R.train(WHAT)


def check():
    return section("check", 60, "check")[0]


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    calls = dict(pin=pin, games=games, tests=tests, train=train, check=check, left=R.left, status=R.status)
    core = int(rest.pop()) if rest and rest[-1] in ("20", "22") else 20 if what != "train" else None
    if what not in calls or core is None or rest and what != "tests":
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(calls[what]())
    if what == "train":
        R.go(WHAT)                                                          # refused before anything is started or counted
    M.CORE, M.LOCK = core, M.DATA / f"lock{core}"
    M.begin(f"{what} {' '.join(rest)}".strip())
    print(f"{time.strftime('%H:%M:%S')} t100 {what} {' '.join(rest)}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what](*rest)
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
