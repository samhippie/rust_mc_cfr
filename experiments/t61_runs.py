"""Topic 61, "What keeps a rare answer: pull, input or opponent?": the runs

    python experiments/t61_runs.py prepare   exact play in the form in which the trainer reads it (t61_games.py and t61_inputs.py first)
    python experiments/t61_runs.py off       the trainer with its additions off: topic 55's arm a on one game and arm d on another, compared with the stored runs bit for bit
    python experiments/t61_runs.py tests     t61_tests.py, section by section
    python experiments/t61_runs.py old       topic 55's runs a, b and d through this topic's scorer, against its own scores letter by letter; for t61_tables.py check
    python experiments/t61_runs.py time      twenty and sixty passes of each kind of arm on the first game: seconds for a whole run, and a price for everything. Prints no result
    python experiments/t61_runs.py a         arm a on all ten games, and its scores. Then t61_tables.py stop
    python experiments/t61_runs.py rest      only if `stop` said go: b, s, x, x20 game by game, then the tables ta and tb
    python experiments/t61_runs.py w         only if `t61_tables.py p2` said that P2 holds
    python experiments/t61_runs.py again     one run of each arm once more, compared bit for bit
    python experiments/t61_runs.py foes      the attacker's score with players for which it is known: the learner itself wins 0, a perfect answer wins NashConv
    python experiments/t61_runs.py status

Plan and amendments: research_topics_7/61-what-keeps-a-rare-answer.md in claude-scratch. Seeds 1 and 2 side by side, 1,000 passes. A part is one arm on one game: HOME/parts/SEED-ARM.csv (readings; written
last), .f64 and .json (kept policies), with -foe.f64 and .json for an attacker's; HOME/scores/SEED-ARM.csv, SEED-ARM-foe.csv and SEED-price.csv. What is there isn't made again, so every call can be ended and
repeated. Each part runs under the lock of its processor (t61_core.turn), which also ends the driver before the quiet hours. With T61_CORE=22 in the environment a second driver can do `rest`, `w` or
`again` at the same time, from the last game to the first; it starts nothing while a script of topic 64 runs. A part that one driver has begun is locked for the other (HOME/claims). Nothing starts that would probably cross 3.3 core-hours.
"""

import contextlib
import csv
import json
import msvcrt
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t61_core as C

LEARN, SCORE, TESTS = (C.ROOT / "experiments" / f"t61_{x}.py" for x in ("learn", "score", "tests"))
PARTS, SCORES, EXACT, OLD, AGAIN = (C.HOME / x for x in ("parts", "scores", "exact", "old", "again"))
BOT, FOE = "alpha:0.045,share:0.05", "foe:0.25,foe_even:{},foe_rate:0.0003,foe_rounds:4,foe_ent:0.003,foe_every:200"
ARMS = {"a": BOT, "b": "alpha:0.1,share:0.05", "s": BOT, "x": f"{BOT},{FOE.format(0)}", "x20": f"{BOT},{FOE.format(0.2)}", "w": BOT, "ta": f"kind:table,{BOT}", "tb": "kind:table,alpha:0.1,share:0.05"}
EVEN = {"x": 0, "x20": 0.2}
FOLDER = {"s": "games-s", "w": "games-w"}                                   # the same games with two more inputs
GUESS = {"a": 95, "b": 95, "s": 95, "w": 95, "x": 260, "x20": 260, "ta": 60, "tb": 60}      # core-seconds of a part (both seeds) before one is timed


def variant(arm):
    return f"{arm}={ARMS[arm]},games:{C.GAMES},avg:0.99,avg_from:200"


def took(own=False):
    files = [C.HOME / (f"took-{c}.json" if c != 20 else "took.json") for c in ([C.CORE] if own else (20, 22))]
    out = {}
    for f in files:
        for _ in range(20):                                                 # the other driver may be writing it
            try:
                out |= json.loads(f.read_text()) if f.exists() else {}
                break
            except ValueError:
                time.sleep(0.2)
    return out


def price(kind):
    x = [v for k, v in took().items() if k.split("|")[0] == kind]
    return sum(x) / len(x) if x else GUESS.get(kind, 8)


def call(kind, what, script, *args, seconds=None):
    """One process under the lock; its processor time is written down. Its own output isn't shown"""
    seconds = seconds or price(kind)
    if C.spent() + seconds > C.MOST:
        raise SystemExit(f"STOP: {what} would probably cross {C.MOST / 3600:g} core-hours ({C.spent() / 60:.0f} core-minutes are spent)")
    wait_for_64()
    alone = script == LEARN and args[0] == "train"                          # it takes and gives back the lock itself
    if alone:
        TURNS.end()
        C.leave_if_quiet(seconds)
    with contextlib.nullcontext() if alone else TURNS.piece(seconds):
        begun = time.time()
        p = subprocess.run([C.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON | dict(T61_LOCK="1" if alone else "0"))
    if p.returncode:
        raise SystemExit(f"{what} failed: {p.stdout[-600:]} {p.stderr[-1500:]}")
    cpu = float(p.stdout.rsplit("cpu ", 1)[1])
    (C.HOME / ("took.json" if C.CORE == 20 else f"took-{C.CORE}.json")).write_text(json.dumps(took(own=True) | {f"{kind}|{what}": cpu}, indent=0))
    METER.write()
    if script == LEARN:
        print(f"  {time.strftime('%H:%M:%S')} {what}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
    return p.stdout


def wait_for_64():
    """Processor 22 is topic 64's as long as one of its scripts runs"""
    while C.CORE == 22:
        ask = "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*t64_*' }).Count"
        n = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True, creationflags=C.IDLE).stdout.strip()
        if n == "0":
            return
        C.leave_if_quiet(60)
        time.sleep(30)


@contextlib.contextmanager
def claimed(name):
    """True if the other driver isn't at it"""
    (C.HOME / "claims").mkdir(exist_ok=True)
    with open(C.HOME / "claims" / name, "a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def shared(*groups):
    """score(seed, arm) for all jobs, group by group, the second driver from each group's end; what is missing afterwards is still the other's"""
    jobs = [j for g in groups for j in g]
    for s, arm in jobs if C.CORE == 20 else [j for g in groups for j in g[::-1]]:
        wait_for_64()
        with claimed(f"{s}-{arm}") as mine:
            if mine:
                score(s, arm)
    return [f"{s}-{arm}" for s, arm in jobs if not (SCORES / f"{s}-{arm}.csv").exists()]


def prices(name, arms):
    for s in C.draws():
        if not (out := SCORES / f"{s}-{name}.csv").exists():
            call("score", out.stem, SCORE, "price", out, C.json_of(s), EXACT / f"{s}.pt", *(f"{x}={PARTS / f'{s}-{x}'}" for x in arms))


def train(seed, arm, folder=PARTS, passes=C.PASSES, kind=None):
    stem = folder / f"{seed}-{arm}"
    if not stem.with_suffix(".csv").exists():
        folder.mkdir(parents=True, exist_ok=True)
        call(kind or arm, f"{folder.name}/{stem.name}", LEARN, "train", stem, C.json_of(seed, FOLDER.get(arm, "games")), EXACT / f"{seed}.pt", "1,2", passes, variant(arm), seconds=None if kind is None else 60)
    return stem


def score(seed, arm):
    out, stem = SCORES / f"{seed}-{arm}.csv", train(seed, arm)
    SCORES.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        call("score", out.stem, SCORE, "runs", out, C.json_of(seed), EXACT / f"{seed}.pt", stem)
    if arm in EVEN and not (foe := SCORES / f"{seed}-{arm}-foe.csv").exists():
        call("score", foe.stem, SCORE, "foe", foe, C.json_of(seed), stem, EVEN[arm])


def prepare():
    for s in C.draws():
        if not (EXACT / f"{s}.pt").exists():
            call("exact", f"exact/{s}", LEARN, "exact", EXACT / f"{s}.f64", C.json_of(s), EXACT / f"{s}.pt")
    print(f"{len(list(EXACT.glob('*.pt')))} games ready")


def same(new, old):
    """Readings without the last column (the time), and the kept policies, bit for bit; an attacker's too"""
    a, b = ([x.rsplit(",", 1)[0] for x in open(f"{f}.csv")] for f in (new, old))
    ends = [e for e in ("", "-foe") if os.path.exists(f"{old}{e}.f64")]
    x, y = ([open(f"{f}{e}.f64", "rb").read() for e in ends] for f in (new, old))
    index = [json.load(open(f"{f}.json"))["index"] for f in (new, old)]
    ok = a == b and x == y and index[0] == index[1]
    print(f"  {'ok  ' if ok else 'FAIL'} {new.name}: {len(a) - 1} readings {'the same' if a == b else 'NOT the same'}, {sum(map(len, y)) // 8:,} numbers of kept policies {'the same' if x == y else 'NOT the same'}", flush=True)
    return ok


def off():
    """Topic 55's own command, its exact play included, with this topic's trainer"""
    ok, folder = [], C.HOME / "off"
    folder.mkdir(exist_ok=True)
    seeds = C.draws(C.RESULTS / "t55-games.csv")
    for seed, arm in ((seeds[1], "a"), (seeds[4], "d")):
        stem = folder / f"{seed}-{arm}"
        text = json.loads((C.T55 / f"parts/{seed}-{arm}.json").read_text())["variant"]
        if not stem.with_suffix(".csv").exists():
            call("a", f"off/{stem.name}", LEARN, "train", stem, C.json_of(seed, home=C.T55), C.T55 / f"exact/{seed}.pt", "1,2", C.PASSES, text)
        ok.append(same(stem, C.T55 / f"parts/{seed}-{arm}"))
    print("additions off: " + ("ok" if all(ok) else "FAIL"))
    sys.exit(not all(ok))


def tests():
    ok = True
    for part, seconds in (("settings", 5), ("counts", 30), ("slow", 90), ("blind", 90), ("restarts", 40)):
        with C.turn(seconds):
            p = subprocess.run([C.TORCH, "-B", "-W", "ignore", str(TESTS), part, *map(variant, ARMS)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
        print(p.stdout.strip() + (p.stderr[-1500:] if p.returncode else ""), flush=True)
        ok &= p.returncode == 0
    print("tests: " + ("ok" if ok else "FAIL"))
    sys.exit(not ok)


def old():
    """The scorer on topic 55's stored runs, with topic 55's exact play (OLD) and, beside it for a and d, with this topic's kind (OLD-uc)"""
    n = None
    for seed in C.draws(C.RESULTS / "t55-games.csv"):
        path = C.json_of(seed, home=C.T55)
        if not (out := OLD / f"{seed}-price.csv").exists():
            OLD.mkdir(exist_ok=True)
            call("score", f"old/{out.stem}", SCORE, "price", out, path, C.T55 / f"exact/{seed}.pt", *(f"{x}={C.T55 / f'parts/{seed}-{x}'}" for x in "abd"))
        if not (uc := C.HOME / f"exact55/{seed}.pt").exists():
            call("exact", f"exact55/{seed}", LEARN, "exact", uc.with_suffix(".f64"), path, uc)
        for arm in "abd":
            for folder, exact in ((OLD, C.T55 / f"exact/{seed}.pt"), (C.HOME / "old-uc", uc)):
                folder.mkdir(exist_ok=True)
                if (folder == OLD or arm != "b") and not (out := folder / f"{seed}-{arm}.csv").exists():
                    call("score", f"{folder.name}/{out.stem}", SCORE, "runs", out, path, exact, C.T55 / f"parts/{seed}-{arm}")
            lines, stored = ((x.read_text().splitlines()) for x in (OLD / f"{seed}-{arm}.csv", C.T55 / f"scores/{seed}-{arm}.csv"))
            k = len(stored[0].split(","))
            if [",".join(x.split(",")[:k]) for x in lines] != stored:
                sys.exit(f"FAIL: {seed}-{arm} isn't scored as in topic 55")
            n = (n or 0) + len(stored) - 1
    print(f"ok: {n} rows of 30 parts as in topic 55's own scores, letter by letter")


def time_():
    """Two lengths, so that the start-up falls out"""
    seed, whole = C.draws()[0], {}
    for arm in ("a", "s", "x", "x20", "ta"):
        cpu = {}
        for passes in (20, 60):
            (C.HOME / f"timing-{passes}/{seed}-{arm}.csv").unlink(missing_ok=True)
            train(seed, arm, C.HOME / f"timing-{passes}", passes, kind="timing")
            cpu[passes] = took()[f"timing|timing-{passes}/{seed}-{arm}"]
        a_pass = (cpu[60] - cpu[20]) / 40
        whole[arm] = cpu[20] + a_pass * (C.PASSES - 20)
        print(f"  {arm}: {1000 * a_pass / 2:.1f} ms a pass and run, so about {whole[arm] / 2:.0f} s a run", flush=True)
    ten = {a: 10 * whole[{"b": "a", "w": "s", "tb": "ta"}.get(a, a)] for a in ARMS}
    print("ten games, both seeds, in core-minutes: " + ", ".join(f"{a} {x / 60:.0f}" for a, x in ten.items()) + f"; together {sum(ten.values()) / 3600:.2f} core-hours, without w {(sum(ten.values()) - ten['w']) / 3600:.2f}. "
          f"Spent so far {C.spent() / 3600:.2f} (choice of games, tests, timing). Scores about {price('score') * 10 * 11 / 3600:.2f}. Limit {C.MOST / 3600:g}")


def said(what):
    f = C.HOME / f"{what}.json"
    return f.exists() and json.loads(f.read_text())["go"]


def a():
    tested()
    for s in C.draws():
        score(s, "a")
    print("arm a: ten games trained and scored; now t61_tables.py stop")


def tested():
    if not said("tables-tested"):
        sys.exit("t61_tables.py test and check come first")


def rest():
    if not said("stop"):
        sys.exit("t61_tables.py stop hasn't said that the other arms run")
    if open_ := shared([(s, arm) for s in C.draws() for arm in ("b", "s", "x", "x20")], [(s, arm) for arm in ("ta", "tb") for s in C.draws()]):
        sys.exit(f"the other driver is still at {open_}")
    if C.CORE == 20:
        prices("price", ("a", "b", "s", "x", "x20"))
    print("all arms but w trained and scored")


def w():
    if not said("p2"):
        sys.exit("t61_tables.py p2 hasn't said that w runs")
    if open_ := shared([(s, "w") for s in C.draws()]):
        sys.exit(f"the other driver is still at {open_}")
    if C.CORE == 20:
        prices("price-w", ("a", "w"))
    print("w trained and scored")


def foes():
    """No arm of this topic: topic 55's arm b plays, against itself and against a perfect answer to it"""
    import array
    import t61_recount as R
    seed, folder, ok = C.draws(C.RESULTS / "t55-games.csv")[0], C.HOME / "foes", []
    folder.mkdir(exist_ok=True)
    with TURNS.piece(20):
        game, stem = R.Game(C.json_of(seed, home=C.T55)), folder / f"{seed}-b"
        d = R.policies(C.T55 / f"parts/{seed}-b", game)
        for name in ("b.f64", "b.json"):
            (folder / f"{seed}-{name}").write_bytes((C.T55 / f"parts/{seed}-{name}").read_bytes())
        keys = [(s, t) for s in (1, 2) for t in (100, 1000)]
        both = {"self": [d[k] for k in keys], "best": [game.answer(d[k]) for k in keys]}
    for name, x in both.items():
        for e in (".f64", ".json"):
            (folder / f"{name}{e}").write_bytes(stem.with_suffix(e).read_bytes())
        (folder / f"{name}-foe.f64").write_bytes(b"".join(array.array("d", p.ravel()).tobytes() for p in x))
        (folder / f"{name}-foe.json").write_text(json.dumps(dict(game=C.name_of(seed), infosets=game.n, actions=game.A, index=[["foe", s, t] for s, t in keys])))
        call("score", f"foes/{name}", SCORE, "foe", folder / f"{name}.csv", C.json_of(seed, home=C.T55), folder / name, 0.2)
        for r, k in zip(csv.DictReader(open(folder / f"{name}.csv")), keys):
            best, policy, played = (float(r[c]) for c in ("best", "policy", "played"))
            mixed = 0.8 * both[name][keys.index(k)] + 0.2 * game.even
            ok += [abs(best - game.error(d[k])) < 1e-12, abs(policy - (0 if name == "self" else best)) < 1e-12, abs(played - game.wins(mixed, d[k])) < 1e-12, played < policy]
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)}: the learner itself wins 0, a perfect answer NashConv, and with 20% even play as much as the second script counts")
    sys.exit(not all(ok))


def again():
    if waiting := [f"{s}-{x}" for s in C.draws() for x in ARMS if (x != "w" or said("p2")) and not (SCORES / f"{s}-{x}.csv").exists()]:
        sys.exit(f"first the parts themselves: {waiting[:5]}")
    jobs = [(s, arm) for s, arm in zip(C.draws()[2:], ARMS) if (PARTS / f"{s}-{arm}.csv").exists()]
    for s, arm in jobs if C.CORE == 20 else jobs[::-1]:
        wait_for_64()
        with claimed(f"again-{s}-{arm}") as mine:
            if mine:
                train(s, arm, AGAIN)
    if open_ := [f"{s}-{arm}" for s, arm in jobs if not (AGAIN / f"{s}-{arm}.csv").exists()]:
        sys.exit(f"the other driver is still at {open_}")
    ok = [same(AGAIN / f"{s}-{arm}", PARTS / f"{s}-{arm}") for s, arm in jobs]
    print(f"{sum(ok)} of {len(ok)} the same bit for bit")


def status():
    print({x: sum((SCORES / f"{s}-{x}.csv").exists() for s in C.draws()) for x in ARMS}, f"games scored; {C.spent() / 3600:.2f} of {C.MOST / 3600:g} core-hours")


if __name__ == "__main__":
    calls = dict(prepare=prepare, off=off, tests=tests, old=old, time=time_, a=a, rest=rest, w=w, again=again, foes=foes, status=status)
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
