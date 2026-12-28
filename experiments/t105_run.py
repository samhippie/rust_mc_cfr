"""Topic 105: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t105_run.py pin             t105/bin/T/bin: t103's pinned files as they are, t105_learn.py and t105_trainer.py; hashes in t105/bin/sha256.txt
    python experiments/t105_run.py games [CORE]    the ten bets with empty moves by b12_f18_games.py: rules, and the error of even play and of a random policy with and without empty moves (only how far the two are apart) -> t105/games, games.json
    python experiments/t105_run.py tests [CORE]    t105_tests.py section by section, and a short part of every arm through the whole way -> tests/tested.json
    python experiments/t105_run.py train CORE      the parts that are missing, bet by bet, on logical processor CORE (20 or 22); two processes may share them. Refused without HOME/GO-t105, which the coordinator makes, and before the tests hold
    python experiments/t105_run.py check [CORE]    what the parts hold. Reads no error
    python experiments/t105_run.py left | status

Arms, parts and files: t105_core.py. b14_run.py does the work (its docstring says how); what it knows of its own follow-ups is replaced below, in this process alone.
CORE-SECONDS: 5,760 at most in all, games, tests and checks 500 of them; no part starts that would cross it. Once a special part has taken over 105, no other starts: the coordinator decides, and goes on by making HOME/GO-t105-dear. No error or level of any player is read or printed anywhere here.
"""

import json
import sys
import time

sys.dont_write_bytecode = True
import t105_core as K
import b14_run as R

M, HOME, HERE = K.M, K.HOME, R.HERE
R.K, R.HOME, R.SHA, R.TESTED = K, HOME, HOME / "bin/sha256.txt", HOME / "tests/tested.json"
M.use("t105")
WHAT, SCRIPT = "t105", HERE / "t105_tests.py"
CHILDREN = (("jobs", 10), ("repeat", 25), ("given", 40), ("foes", 40), ("batch", 40), ("gone", 25))      # with PyTorch; core-seconds at most
HERE_TOO = (("exact", 60), ("counts", 60))                                  # with numpy, from what the ones above have written


def wanted(family):
    """t103's pinned files, by the list t103 keeps of them"""
    return {n.split("/")[-1]: h for n, h in R.hashes(K.K103.HOME / "bin/sha256.txt").items()}


R.wanted, R.same_kind, make = wanted, lambda a, b: a.rsplit("-", 1)[1] == b.rsplit("-", 1)[1], R.make


def careful(what, family, stem, job, seconds):
    """R.make, but nothing more is trained once a special part was dearer than the plan allows"""
    dear = [r for r in R.entries() if r["what"].startswith(f"{WHAT}/") and not r["what"].split(" [")[0].endswith("-U") and r["cpu"] > K.DEAR]
    if what == WHAT and dear and not (HOME / "GO-t105-dear").exists():
        sys.exit(f"STOP: {dear[0]['what']} took {dear[0]['cpu']:.0f} core-seconds, over {K.DEAR}: tell the coordinator")
    make(what, family, stem, job, seconds)


R.make = careful


def games():
    import numpy as np
    import b12_f18_games as G
    F = G.K
    F.HOME, F.old_game, F.game = HOME, K.plain, K.game
    out = []
    for bet in K.BETS:
        with M.lock(15):
            if not F.game(bet).exists():
                G.build(bet)
            r = G.check(bet)
            old, new = G.b12_lib.Game(K.plain(bet)), G.b12_lib.Game(K.game(bet))      # same_errors wants stored plays, and there are none for these bets
            assert new.free[:G.N].all() and not new.free[G.N:].any()
            chance = np.where(old.ok, np.random.default_rng(105).exponential(size=old.ok.shape), 0)
            r["errors_off"] = max(float(abs(old.loss(q)[0] - new.loss(G.extended(q))[0])) for q in (old.ok / old.ok.sum(1, keepdims=True), chance / chance.sum(1, keepdims=True)))
            assert r["errors_off"] < 1e-12
            out.append(r | dict(source=K.text(K.plain(bet)), sha=M.sha(K.game(bet)), old_sha=M.sha(K.plain(bet))))
            M.note(f"games {bet}")
        print("  " + ", ".join(f"{k} {v:.0e}" if isinstance(v, float) else f"{k} {v}" for k, v in out[-1].items() if "sha" not in k), flush=True)
    M.write(HOME / "games.json", json.dumps(out, indent=1))


def files():
    rows = {r["bets"]: r["sha"] for r in K.read(HOME / "games.json")}
    assert rows == {b: M.sha(K.game(b)) for b in K.BETS}, "`games` comes first"


def room(what, seconds):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of games, tests and checks ({now:.0f} so far): tell the coordinator")


def section(what, seconds, *args):
    room(what, seconds)
    p, used = R.child(what, seconds, SCRIPT, *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def section_here(what, seconds):
    import t105_tests as T
    room(what, seconds)
    before = len(T.LINES)
    with M.lock(seconds):
        T.SECTIONS[what]()
        used = M.note(f"tests {what}")
    lines = T.LINES[before:]
    print("\n".join(lines) + f"   [{used:.1f} core-seconds]", flush=True)
    return not any(x.startswith("FAIL") for x in lines), "\n".join(lines)


def short():
    """40 passes of every arm on F18's 1-4 through b14_run.py's `make`, what the coordinator's libraries read of them, and what they cost"""
    import numpy as np
    import b12_lib
    import b13_lib
    from t105_tests import short_job
    off, seconds, fine = 0.0, {}, True
    for arm in K.SPAR:
        stem, job = HOME / f"tests/thin-1_4-{arm}", short_job(arm)
        for e in (".f64", ".json", ".csv", ".pt", "-seen.i64"):
            K.with_end(stem, e).unlink(missing_ok=True)
        room(f"short {arm}", 10)
        R.make("tests", "T", stem, job, 10)
        with M.lock(5):
            g = b12_lib.Game(job["game"])
            o, kept = b12_lib.plays(K.text(stem), g)
            x, m = np.array(json.load(open(job["game"]))["inputs"], float), K.read(K.with_end(stem, ".json"))
            for r, s in enumerate((1, 2)):
                off = max(off, abs(b13_lib.net(g, x, b13_lib.weights(K.text(stem), 40), r)[0] - kept["net", s, 40]).max())
            seconds[arm] = m["seconds"]
            fine = fine and set(m) == set(K.read(K.with_end(K.K103.HOME / "parts/thin-1_3-S-l60", ".json"))) and (m["lambda"], m["lambda_value"], m["coin"], o["rounds"], o["alpha"], o["share"], o["spar"], o["spar_by"]) == (0.6, 0.6, 0, 2, 0.045, 0.05, *{"U": (0, ""), "B": (0.25, "best"), "L25": (0.25, "look"), "L5": (0.05, "look"), "O": (0.25, "odd")}[arm])
            M.note(f"tests short {arm}")
    ok = off < 2e-5 and fine and not (HOME / f"work-{M.CORE}").exists()
    text = f"{'ok  ' if ok else 'FAIL'} the whole way: 40 passes of all five arms on 1-4, each made in a folder of its own and moved; b13_lib.py reads the weights, their play is the kept one to {off:.0e}; the .json has t103's fields and the arm's settings"
    text += "\n     price of these 40 passes, learning alone, core-seconds: " + ", ".join(f"{a} {x:.2f} ({x / seconds['U']:.2f} of U)" for a, x in seconds.items())
    print(text, flush=True)
    return ok, text


def tests():
    bin_, jobs = R.pinned("T"), R.jobs_of(WHAT)
    files()
    (HOME / "tests").mkdir(exist_ok=True)
    done = [section(f"tests {x}", s, x) for x, s in CHILDREN] + [section_here(x, s) for x, s in HERE_TOO] + [short(), section("tests short", 15, "short")]
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps({WHAT: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(SCRIPT), log=[x for _, x in done])}, indent=1))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def train():
    files()
    R.train(WHAT)


def check():
    return section("check", 100, "check")[0]


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    calls = dict(pin=lambda: R.pin("T"), games=games, tests=tests, train=train, check=check, left=R.left, status=R.status)
    core = int(rest.pop()) if rest and rest[-1] in ("20", "22") else 20 if what != "train" else None
    if what not in calls or core is None or rest:
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(calls[what]())
    if what == "train":
        R.go(WHAT)                                                          # refused before anything is started or counted
    M.CORE, M.LOCK = core, M.DATA / f"lock{core}"
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} t105 {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
