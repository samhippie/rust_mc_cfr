"""Topic 103: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t103_run.py pin             t103/bin/T/bin: topic 94's pinned files as they are, b14_learn.py as F25 pinned it, t103_learn.py; hashes in t103/bin/sha256.txt
    python experiments/t103_run.py games [CORE]    the eight bets with empty moves by b12_f18_games.py: rules, and the error of stored plays with and without empty moves (only how far the two are apart) -> t103/games, games.json
    python experiments/t103_run.py tests [CORE]    t103_tests.py section by section and a short part through the whole way -> tests/tested.json
    python experiments/t103_run.py train CORE      the parts that are missing, on logical processor CORE (20 or 22); two processes may share them. Refused without HOME/GO-t103, which the coordinator makes, and before the tests hold
    python experiments/t103_run.py check [CORE]    what the parts hold. Reads no error
    python experiments/t103_run.py left | status

Arms, parts and files: t103_core.py. b14_run.py does the work (its docstring says how); what it knows of its own follow-ups is replaced below, in this process alone.
CORE-SECONDS: 900 at most in all, games, tests and checks 150 of them; no part starts that would cross it. No error or level of any player is read or printed anywhere here.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t103_core as K
import b14_run as R

M, HOME, HERE = K.M, K.HOME, R.HERE
R.K, R.HOME, R.SHA, R.TESTED = K, HOME, HOME / "bin/sha256.txt", HOME / "tests/tested.json"
M.use("t103")
WHAT = "t103"
SECTIONS = (("jobs", 6), ("repeat", 30), ("credit", 10))


def games():
    import b12_f18_games as G
    F = G.K
    F.HOME, F.old_game, F.game = HOME, lambda bet: K.plain(bet)[0], lambda bet: HOME / "games" / f"{K.file(bet)}.json"
    F.stored = lambda bet, recipe: K.BETS[bet] / "parts" / f"thin-{bet.replace('-', '_')}-{recipe}"
    out = []
    for bet, home in K.BETS.items():
        with M.lock(15):
            if not F.game(bet).exists():
                G.build(bet)
            r = G.check(bet)
            r["policies"], r["errors_off"] = G.same_errors(bet, [("E" if home == K.T86 else "new", ("net", s, t)) for s, t in ((1, 100), (2, 1000))])
            assert r["errors_off"] < 1e-12
            out.append(r | dict(source=K.text(K.plain(bet)[0]), sha=M.sha(F.game(bet)), old_sha=M.sha(K.plain(bet)[0])))
            M.note(f"games {bet}")
        print("  " + ", ".join(f"{k} {v:.0e}" if isinstance(v, float) else f"{k} {v}" for k, v in out[-1].items() if "sha" not in k), flush=True)
    M.write(HOME / "games.json", json.dumps(out, indent=1))


def files():
    rows = {r["bets"]: r["sha"] for r in K.read(HOME / "games.json")}
    assert rows == {b: M.sha(HOME / "games" / f"{K.file(b)}.json") for b in K.BETS}, "`games` comes first"


def section(what, seconds, *args):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of games, tests and checks ({now:.0f} so far): tell the coordinator")
    p, used = R.child(what, seconds, HERE / "t103_tests.py", *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def short():
    """20 passes on F18's 1-4 through b14_run.py's `make`, and what the coordinator's libraries read of it"""
    import numpy as np
    import b12_lib
    import b13_lib
    game = K.text(K.F18 / "games/thin_1_4.json")
    stem, job = HOME / "tests/thin-1_4-S-l60", K.job("1-3", "S-l60") | dict(game=game, exact=K.text(K.F.exact(K.OLD)), passes=20, keep=[0, 20], save=[20])
    for e in (".f64", ".json", ".csv", ".pt", "-seen.i64"):
        K.with_end(stem, e).unlink(missing_ok=True)
    R.make("tests", "T", stem, job, 8)
    with M.lock(5):
        g = b12_lib.Game(game)
        o, kept = b12_lib.plays(K.text(stem), g)
        x, off = np.array(json.load(open(game))["inputs"], float), 0.0
        for r, s in enumerate((1, 2)):
            off = max(off, abs(b13_lib.net(g, x, b13_lib.weights(K.text(stem), 20), r)[0] - kept["net", s, 20]).max())
        m = K.read(K.with_end(stem, ".json"))
        M.note("tests short")
    ok = off < 2e-5 and (m["lambda"], m["lambda_value"], m["coin"], o["rounds"], m.get("extra")) == (0.6, 0.6, 0, 2, None) and not (HOME / f"work-{M.CORE}").exists()
    text = f"{'ok  ' if ok else 'FAIL'} the whole way: 20 passes on 1-4 made in a folder of its own and moved; b13_lib.py reads the weights, their play is the kept one to {off:.0e}; the .json has what t103_recount.py asks for"
    print(text, flush=True)
    return ok, text


def tests():
    bin_, jobs = R.pinned("T"), R.jobs_of(WHAT)
    files()
    (HOME / "tests").mkdir(exist_ok=True)
    done = [section(f"tests {x}", s, x) for x, s in SECTIONS] + [short()]
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps({WHAT: dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(HERE / "t103_tests.py"), log=[x for _, x in done])}, indent=1))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def pin():
    R.pin("T")
    theirs = R.hashes(K.B14.HOME / "bin/sha256.txt")
    assert all(M.sha(K.bin_of("T") / n.split("/")[-1]) == h for n, h in theirs.items() if n.startswith("T/")), "not the files F25 trained with"


def train():
    files()
    R.train(WHAT)


def check():
    return section("check", 20, "check")[0]


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    calls = dict(pin=pin, games=games, tests=tests, train=train, check=check, left=R.left, status=R.status)
    core = int(rest.pop()) if rest and rest[-1] in ("20", "22") else 20 if what != "train" else None
    if what not in calls or core is None or rest:
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(calls[what]())
    if what == "train":
        R.go(WHAT)                                                          # refused before anything is started or counted
    M.CORE, M.LOCK = core, M.DATA / f"lock{core}"
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} t103 {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
