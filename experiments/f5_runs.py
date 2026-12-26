"""Follow-up F5: the runs

    python experiments/f5_runs.py prepare    topic 61's pinned trainer copied to f5/bin, exact play in the form in which the trainer reads it (f5_games.py first)
    python experiments/f5_runs.py same       topic 61's stored run of arm a on its first game: passes 1 to 200 of the same 1,000 through this driver, kept policies compared bit for bit; its stored scores for that
                                             game letter by letter with this follow-up's scorer
    python experiments/f5_runs.py checks     what `alpha` means in a duel and in topic 61's game (f5_learn.py pull); the scorer against dropped_moves.py and f5_recount.py on stored policies of two used duels
    python experiments/f5_runs.py time       a few passes of a network and a table on every game: the price of everything. Prints no result
    python experiments/f5_runs.py all        the runs, game by game: a, b, ta, tb; then their scores. Refuses unless `same`, `checks` and f5_tables.py test have passed. Prints no result
    python experiments/f5_runs.py again      one part of each arm once more, compared bit for bit
    python experiments/f5_runs.py status

A part is one arm on one game, seeds 1 and 2 side by side, 1,000 passes: HOME/parts/SEED-ARM.csv (readings; written last), .f64 and .json (kept policies); HOME/scores/SEED-ARM.csv. What is there isn't made again, so
every call can be ended and repeated. One process works at a time, under lock22 (t61_core.turn), which also ends the driver before the quiet hours: a part begins only if twice its time, a quarter more and half a
minute fit in before them. Nothing starts that would probably cross 1.0 core-hours.
"""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

LEARN = C.ROOT / "experiments/f5_learn.py"
CFR = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
T61 = F.DATA / "t61"
PINNED = ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py")
TOOK = F.HOME / "took.json"
GUESS = dict(a=95, b=95, ta=45, tb=45)


def took():
    return json.loads(TOOK.read_text()) if TOOK.exists() else {}


def price(seed, arm):
    """Core-seconds of a part: of the other pull if it is there, else from `time`, else a guess"""
    x, other = took(), dict(a="b", b="a", ta="tb", tb="ta")[arm]
    return x.get(f"parts/{seed}-{other}") or x.get(f"time/{seed}-{'table' if arm[0] == 't' else 'net'}") or GUESS[arm]


def call(what, seconds, *args, python=C.TORCH, script=LEARN):
    """One process under the lock; its processor time is written down. Its own output isn't shown"""
    if C.spent() + seconds > F.MOST:
        raise SystemExit(f"STOP: {what} would probably cross {F.MOST / 3600:g} core-hours ({C.spent() / 60:.0f} core-minutes are spent)")
    alone = args[0] == "train"                                              # it takes and gives back the lock itself
    if alone:
        TURNS.end()
        C.leave_if_quiet(2 * seconds)                                       # the other one that uses the lock can double the time
    with contextlib.nullcontext() if alone else TURNS.piece(seconds):
        begun = time.time()
        p = subprocess.run([str(python), "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON | dict(T61_LOCK="1" if alone else "0"))
    if p.returncode:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    if "cpu " in p.stdout:
        TOOK.write_text(json.dumps(took() | {what: float(p.stdout.rsplit("cpu ", 1)[1])}, indent=0))
    METER.write()
    if alone:
        print(f"  {time.strftime('%H:%M:%S')} {what}: {took()[what]:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
    return p.stdout


def passed(name, good):
    (F.HOME / f"{name}.json").write_text(json.dumps(dict(go=bool(good), at=time.strftime("%Y-%m-%d %H:%M:%S"))))


def said(name):
    f = F.HOME / f"{name}.json"
    return f.exists() and json.loads(f.read_text())["go"]


def prepare():
    F.BIN.mkdir(parents=True, exist_ok=True)
    sums = {}
    for n in PINNED:
        if not (F.BIN / n).exists():
            shutil.copyfile(T61 / "bin" / n, F.BIN / n)
        one, two = (hashlib.sha256((d / n).read_bytes()).hexdigest() for d in (F.BIN, T61 / "bin"))
        assert one == two, n
        sums[n] = one
    (F.BIN / "sha256.txt").write_text("".join(f"{x} *{n}\n" for n, x in sums.items()))
    for s in F.draws():
        if not (F.EXACT / f"{s}.pt").exists():
            call(f"exact/{s}", 6, "exact", F.EXACT / f"{s}.f64", F.json_of(s), F.EXACT / f"{s}.pt")
    print(f"{len(sums)} pinned files as in topic 61, {len(list(F.EXACT.glob('*.pt')))} games ready")


def kept(stem):
    """[who, seed, pass] -> the bytes of that policy"""
    m, x = json.load(open(f"{stem}.json")), open(f"{stem}.f64", "rb").read()
    k = 8 * m["infosets"] * m["actions"]
    assert len(x) == k * len(m["index"])
    return {tuple(i): x[k * n:k * (n + 1)] for n, i in enumerate(m["index"])}


def same():
    seed, folder = 68386, F.HOME / "same"                                   # the first of topic 61's ten
    folder.mkdir(exist_ok=True)
    game, exact, old, new = C.json_of(seed, home=T61), T61 / f"exact/{seed}.pt", T61 / f"parts/{seed}-a", folder / f"{seed}-a"
    assert game.exists() and exact.exists()
    text = json.load(open(f"{old}.json"))["variant"]
    ok = [text == F.variant("a")]
    if not new.with_suffix(".csv").exists():
        call(f"same/{new.name}", 25, "train", new, game, exact, "1,2", F.PASSES, F.variant("a"), 200)
    a, b = kept(new), kept(old)
    want = {k for k in b if k[2] <= 200}
    ok += [set(a) == want and len(want) == 6, all(a[k] == b[k] for k in want)]
    print(f"{'ok  ' if all(ok) else 'FAIL'} topic 61's {old.name}, passes 1 to 200 again: {sum(a[k] == b[k] for k in want)} of {len(want)} kept policies ({sum(len(a[k]) // 8 for k in want):,} numbers) bit for bit; its settings `{text}` "
          f"{'are' if ok[0] else 'are NOT'} this follow-up's arm a")
    call(f"same/score-{seed}", 4, "score", folder / f"{seed}-a-scores.csv", game, exact, old)
    x, y = ([r.split(",") for r in f.read_text().splitlines()] for f in (folder / f"{seed}-a-scores.csv", T61 / f"scores/{seed}-a.csv"))
    i, j = ([h.index(c) for c in ("who", "seed", "t", "as_is", "exact", "rare", "rare_now")] for h in (x[0], y[0]))
    rows = [[r[n] for n in i] == [q[n] for n in j] for r, q in zip(x, y)]
    ok.append(all(rows) and len(x) == len(y))
    print(f"{'ok  ' if ok[-1] else 'FAIL'} its stored scores with this follow-up's scorer: {sum(rows) - 1} of {len(y) - 1} rows letter by letter (error, the same with exact play at rare places, rare places)")
    passed("same", all(ok))
    sys.exit(not all(ok))


def checks():
    out = call("checks/pull", 40, "pull", F.DATA / "t52/games/duel_seed_46681.json", F.DATA / "t52/games/duel_seed_54335.json", C.json_of(68386, home=T61))
    ok = [out.count("ok  ") == 6 and "FAIL" not in out]
    print(out.rsplit("cpu ", 1)[0].strip())
    recount, folder = C.ROOT / "experiments/f5_recount.py", F.HOME / "checks"
    call("checks/make", 5, "make", python=CFR, script=recount)
    for s in (3035, 1938):
        call(f"checks/exact-{s}", 5, "exact", folder / f"{s}-right.f64", F.DATA / f"t56/games/duel_seed_{s}.json", folder / f"{s}-right.pt")
        call(f"checks/score-{s}", 5, "score", folder / f"{s}.csv", F.DATA / f"t56/games/duel_seed_{s}.json", folder / f"{s}-right.pt", folder / s.__str__())
    out = call("checks/compare", 15, "compare", python=CFR, script=recount)
    print(out.strip())
    ok.append(out.count("ok  ") > 0 and "FAIL" not in out)
    passed("checks", all(ok))
    sys.exit(not all(ok))


def time_():
    """From 14 and 42 passes, so that the start of the learner falls out; two readings, or six, are in them"""
    names, cost = F.draws(), {}
    variants = [F.variant(a).replace(f"{a}=", f"{n}=") for a, n in (("a", "net"), ("ta", "table"))]
    for s in names:
        x = {}
        for passes in (14, 42):
            out = F.HOME / f"timing/{s}-{passes}.json"
            out.parent.mkdir(exist_ok=True)
            if not out.exists():
                call(f"timing/{s}-{passes}", 12, "time", out, "1,2", passes, f"{s}={F.json_of(s)}={F.EXACT / f'{s}.pt'}", "--", *variants)
            x[passes] = {k: v * passes for k, v in json.loads(out.read_text()).items()}
        for k in x[14]:
            cost[f"time/{k}"] = x[14][k] + (x[42][k] - x[14][k]) / 28 * (F.PASSES - 14) + 3
    TOOK.write_text(json.dumps(took() | cost, indent=0))
    for s in names:
        print(f"  {s}: network {cost[f'time/{s}-net']:.0f}, table {cost[f'time/{s}-table']:.0f} core-seconds a part")
    left = [(s, a) for s in names for a in F.ARMS if not (F.PARTS / f"{s}-{a}.csv").exists()]
    runs, repeat, rest, spent = sum(price(s, a) for s, a in left), sum(price(s, a) for s, a in zip(names[2:], F.ARMS)), 40 * 3 + 60, C.spent()
    print(f"spent {spent / 60:.1f} core-minutes, {len(left)} parts {runs / 60:.1f}, one of each arm again {repeat / 60:.1f}, scores and tables {rest / 60:.1f}: together {(spent + runs + repeat + rest) / 3600:.2f} core-hours")


def all_():
    if missing := [x for x in ("same", "checks", "tables-test") if not said(x)]:
        sys.exit(f"these come first: {missing}")
    F.PARTS.mkdir(exist_ok=True), F.SCORES.mkdir(exist_ok=True)
    for s in F.draws():
        for a in F.ARMS:
            if not (F.PARTS / f"{s}-{a}.csv").exists():
                call(f"parts/{s}-{a}", price(s, a), "train", F.PARTS / f"{s}-{a}", F.json_of(s), F.EXACT / f"{s}.pt", "1,2", F.PASSES, F.variant(a))
    for s in F.draws():
        for a in F.ARMS:
            if not (F.SCORES / f"{s}-{a}.csv").exists():
                call(f"scores/{s}-{a}", 4, "score", F.SCORES / f"{s}-{a}.csv", F.json_of(s), F.EXACT / f"{s}.pt", F.PARTS / f"{s}-{a}")
    status()


def again():
    if waiting := [f"{s}-{a}" for s in F.draws() for a in F.ARMS if not (F.SCORES / f"{s}-{a}.csv").exists()]:
        sys.exit(f"first the parts themselves: {waiting[:5]}")
    F.AGAIN.mkdir(exist_ok=True)
    ok = []
    for s, arm in zip(F.draws()[2:], F.ARMS):
        new, old = F.AGAIN / f"{s}-{arm}", F.PARTS / f"{s}-{arm}"
        if not new.with_suffix(".csv").exists():
            call(f"again/{s}-{arm}", price(s, arm), "train", new, F.json_of(s), F.EXACT / f"{s}.pt", "1,2", F.PASSES, F.variant(arm))
        a, b = ([x.rsplit(",", 1)[0] for x in open(f"{f}.csv")] for f in (new, old))      # without the last column, the time
        x, y = kept(new), kept(old)
        ok.append(a == b and x == y and len(a) > 100 and len(x) == 54)     # 14 passes of the learner itself, 13 of its averaged weights, two seeds
        print(f"  {'ok  ' if ok[-1] else 'FAIL'} {new.name}: {len(a) - 1} readings {'the same' if a == b else 'NOT the same'}, {len(x)} kept policies {'the same' if x == y else 'NOT the same'}", flush=True)
    print(f"{sum(ok)} of {len(ok)} the same bit for bit")
    sys.exit(not all(ok))


def status():
    print({a: sum((F.SCORES / f"{s}-{a}.csv").exists() for s in F.draws()) for a in F.ARMS}, f"games scored; {C.spent() / 3600:.2f} of {F.MOST / 3600:g} core-hours")


if __name__ == "__main__":
    calls = dict(prepare=prepare, same=same, checks=checks, time=time_, all=all_, again=again, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    C.settle()
    METER, TURNS = C.Meter(sys.argv[1]), C.Turns()
    try:
        calls[sys.argv[1]]()
    finally:
        TURNS.end()
        METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
