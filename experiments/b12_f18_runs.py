"""Follow-up F18 of batch 12, "Do the three hold when credit is the network's own guess?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b12_f18_runs.py pin      b12-f18/bin: topic 84's trainer files as they are, b12_f18_core.py and b12_f18_learn.py, with their hashes. Refused once something counts that was trained with them
    python experiments/b12_f18_runs.py games    the six files with empty moves, each checked against the old file and the rules (b12_f18_games.py) -> games.json
    python experiments/b12_f18_runs.py tests    b12_f18_games.py's two comparisons with stored play, then b12_f18_tests.py section by section -> tests/tested.json
    python experiments/b12_f18_runs.py time     40 passes of each arm on 1-4, and the price of everything -> price.json. Over 60 core-seconds a run the control S-l95 is left out
    python experiments/b12_f18_runs.py run      the parts, game by game. Refuses unless tests and price allow it
    python experiments/b12_f18_runs.py after    what the parts hold: settings, finite numbers, visits, last weights -> after.json
    python experiments/b12_f18_runs.py status

Arms and files: b12_f18_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, b12-f18/STOP looked for before each
piece, core-seconds of everything started in b12-f18/cpu.jsonl, 2,000 at most. No error of a player is printed anywhere.
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import b12_f18_core as K

MOST, DEAR, SHORT = 2_000, 60, 40                                           # core-seconds: the end of everything; a run over which the control is left out. Passes of a timing
M.BUDGET["b12-f18"], M.CORE, M.LOCK = MOST, 20, K.DATA / "lock20"
M.use("b12-f18")
assert M.HOME == K.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, PARTS = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts"
OLD = ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py")
PINNED = {**{n: K.T84 / "bin" / n for n in OLD}, **{n: HERE / n for n in ("b12_f18_core.py", "b12_f18_learn.py")}}
EXPECTED = {(0.0, "S"): 0.239, (0.0, "KS"): 0.257, (0.95, "S"): 0.942, (0.95, "KS"): 0.943}      # the coordinator's count of the result's weight (b12_f18_credit.py)


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def beside(stem, end):
    return stem.with_name(stem.name + end)


def pinned():
    """The pinned files are what sha256.txt says, and topic 84's are still topic 84's"""
    now, theirs = (dict(reversed(x.split("  ")) for x in (d / "sha256.txt").read_text().splitlines()) for d in (BIN, K.T84 / "bin"))
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == theirs[n] for n in OLD)
    return now


def pin():
    if any((K.HOME / x).exists() for x in ("timing-40", "parts")):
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


def games():
    import b12_f18_games as G
    out = []
    for bet in K.BETS:
        with M.lock(20):
            if not K.game(bet).exists():
                G.build(bet)
            out.append(G.check(bet) | dict(sha=M.sha(K.game(bet)), old_sha=M.sha(K.old_game(bet))))
            M.note(f"game {bet}")
        print("  " + ", ".join(f"{k} {v:.0e}" if isinstance(v, float) else f"{k} {v}" for k, v in out[-1].items() if "sha" not in k), flush=True)
    save(K.HOME / "games.json", out)


def files():
    return {r["bets"]: r["sha"] for r in read(K.HOME / "games.json")}


def same_files():
    assert files() == {b: M.sha(K.game(b)) for b in K.BETS}, "a game file has changed"


def tests():
    import b12_f18_games as G
    pinned()
    same_files()
    log, good = [], []

    def line(ok, text):
        log.append(f"{'ok  ' if ok else 'FAIL'} {text}")
        good.append(bool(ok))
        print(log[-1], flush=True)

    with M.lock(60):
        count, off = 0, 0.0
        for bet in K.BETS:
            n, x = G.same_errors(bet, [(r, (w, s, t)) for r in ("S", "KS") for w, s, t in ([("net", 1, 100), ("net", 2, 1000), ("avg", 1, 1000)] if bet == "1-4" else [("net", 1, 1000)])])
            count, off = count + n, max(off, x)
        line(off < 1e-12, f"errors, b12_lib.py: {count} stored policies of the six games (6 of 1-4): NashConv in the new file off by at most {off:.0e} of the range")
        M.note("tests errors")
        got = G.credit()
        line(all(abs(got[k][0] - x) < 0.00051 and got[k][1] == 12 for k, x in EXPECTED.items()), "weight of the result over the real choices, from the new files, means over six games and two seeds: "
             + ", ".join(f"{r} at lambda {lam:g} {got[lam, r][0]:.4f} (expected {x})" for (lam, r), x in EXPECTED.items()))
        M.note("tests weight")
    for name, seconds in (("settings", 5), ("repeat", 40), ("credit", 15), ("errors", 40), ("empty", 20)):
        p, used = call(f"tests {name}", seconds, HERE / "b12_f18_tests.py", name, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        good.append(p.returncode == 0)
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
    save(K.HOME / "tests/tested.json", dict(ok=all(good), bin=pinned(), games=files(), tests=[M.sha(HERE / n) for n in ("b12_f18_tests.py", "b12_f18_games.py")], log=log))
    print("tests: " + ("all hold" if all(good) else "FAIL"))
    return all(good)


def train(stem, seconds, job):
    if beside(stem, ".csv").exists():
        return
    pinned()
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = call(f"{stem.parent.name}/{stem.name}", seconds, BIN / "b12_f18_learn.py", "train", str(stem).replace("\\", "/"), json.dumps(job))
    print(f"  {time.strftime('%H:%M:%S')} {stem.parent.name}/{stem.name}, {job['passes']} passes: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def cpu_of(what):
    return [json.loads(x)["cpu"] for x in (K.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(x)["what"] == what][-1]


def time_():
    """A part: what the program needs beside the training, and 25 times the training of 40 passes. The averaged weights are there from the first pass here, from pass 200 in the runs: a little on the high side"""
    price, each = {}, {}
    for arm in K.ARMS:
        stem = K.HOME / "timing-40" / K.name("1-4", arm)
        j = K.job("1-4", arm)
        train(stem, 15, j | dict(variant=j["variant"].replace("avg_from:200", "avg_from:0"), passes=SHORT, keep=[0, SHORT], save=[SHORT]))
        each[arm] = read(beside(stem, ".json"))["seconds"]
        price[arm] = cpu_of(f"timing-40/{stem.name}") - each[arm] + K.PASSES / SHORT * each[arm]
    run = {a: price[a] / len(K.ARMS[a][2]) for a in price}
    arms = [a for a in K.ARMS if a != "S-l95" or max(run.values()) <= DEAR]
    used = M.spent() + M.JOB.seconds() - M.JOB.noted
    total = sum(price[a] for a in arms) * len(K.BETS)
    save(K.HOME / "price.json", dict(price=price, forty_passes=each, a_run=run, arms=arms, parts=total, used=used, everything=used + total))
    print("core-seconds a part of 1,000 passes: " + ", ".join(f"{a} {x:.1f}" for a, x in price.items()) + "; a run (one seed): " + ", ".join(f"{a} {x:.1f}" for a, x in run.items()))
    print("the control S-l95 " + ("stays" if "S-l95" in arms else f"is LEFT OUT: a run is over {DEAR}"))
    print(f"{len(arms) * len(K.BETS)} parts {total:.0f}, used so far {used:.0f}, together {used + total:.0f} core-seconds: {'go on' if used + total <= MOST else 'OVER, stop and tell'}")


def arms():
    return read(K.HOME / "price.json")["arms"]


def missing():
    return [x for x in K.PARTS if x[1] in arms() and not (PARTS / f"{K.name(*x)}.csv").exists()]


def run():
    t, p = read(K.HOME / "tests/tested.json"), read(K.HOME / "price.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == files() and t["tests"] == [M.sha(HERE / n) for n in ("b12_f18_tests.py", "b12_f18_games.py")], "the tests come first"
    assert p["everything"] <= MOST, "over the limit: the coordinator has to be told"
    same_files()
    todo = missing()
    print(f"{len(todo)} parts to do", flush=True)
    for bet, arm in todo:
        train(PARTS / K.name(bet, arm), 1.1 * p["price"][arm], K.job(bet, arm))
    print(f"all {len(K.PARTS) - 6 * (3 - len(arms()))} parts are there")


def after():
    assert not missing()
    same_files()
    p, used = call("after", 40, HERE / "b12_f18_tests.py", "after", *arms(), may_fail=True)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "") + f"   [{used:.1f} core-seconds]")
    save(K.HOME / "after.json", dict(ok=p.returncode == 0, bin=pinned(), log=p.stdout.strip()))
    return p.returncode == 0


def status():
    print(f"{len(missing()) if (K.HOME / 'price.json').exists() else 'all'} parts missing; {M.spent():.0f} core-seconds of {MOST}")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, time=time_, run=run, after=after, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
