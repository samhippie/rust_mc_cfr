"""Topic 95, "What sets the highest rate a network bears?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t95_runs.py pin            t95/bin: F18's pinned t29, t45, t46 and t51_learn.py as they are, t95_core.py, t95_trainer.py, t95_learn.py, with their hashes. Refused once something but the tests was trained
    python experiments/t95_runs.py tests          t95_tests.py's settings and training -> tests/tested.json
    python experiments/t95_runs.py look           2-2-3 (used before): players and branches -> look/, and what the files hold -> look.json. Calm's twelve runs of the first look (look/branches-look1, made with bin-look1) against the sixteen of now
    python experiments/t95_runs.py games          the four bets by topic 89's way: not used, not settled, file built and held against the rules -> games.json. Needs the tests
    python experiments/t95_runs.py run            the four bets' players and branches. Refused unless HOME/GO is there, made by hand after the coordinator's word
    python experiments/t95_runs.py long BORDER    base from pass 301 to 1,000 with the usual fall at half and twice BORDER, a rate valid in pass 301, and at the recipe's own rate
    python experiments/t95_runs.py after          what the four bets' files hold -> after.json
    python experiments/t95_runs.py status

What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20 (the first tests and the first look were on 22), STOP in t95 looked for before each piece, core-seconds of
everything started in t95/cpu.jsonl, 2,160 at most. Functions of t89_part2_runs.py. No gain, KL or error is printed anywhere.
"""

import csv
import io
import json
import math
import shutil
import sys
import time

sys.dont_write_bytecode = True
import t89_part2_runs as P                                                  # for its functions; what it says about its own topic is changed in the next lines
import t95_core as C

M, K = P.M, P.K
M.BUDGET[C.TOPIC], M.CORE, M.LOCK = C.MOST, 20, M.DATA / "lock20"
M.use(C.TOPIC)
assert M.HOME == C.HOME and M.MOST == 2160
HERE, BIN, F18_BIN = P.HERE, C.HOME / "bin", K.F18 / "bin"
OLD, OURS = ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py"), ("t95_core.py", "t95_trainer.py", "t95_learn.py")
TESTS = ("t95_tests.py",)                                                   # with the pinned files what the tests' result hangs on
SECONDS = {"base": 30, "wide": 130, "calm": 60, "few": 20}                  # on the high side, for the lock


def pinned():
    now, theirs = P.hashes(BIN), P.hashes(F18_BIN)
    assert set(now) == {*OLD, *OURS} and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == theirs[n] for n in OLD)
    return now


def pin():
    if (C.HOME / "players").exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    source = {n: F18_BIN / n for n in OLD} | {n: HERE / n for n in OURS}
    for n, s in source.items():
        shutil.copyfile(s, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(source)))
    pinned()
    old, new = K.HOME / "games" / f"{C.file(C.LOOK)}.json", C.game(C.LOOK)
    new.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(old, new)
    assert M.sha(new) == next(r["sha"] for r in P.read(K.HOME / "games.json") if r["bets"] == C.LOOK)
    print((BIN / "sha256.txt").read_text(), end="")


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def tests():
    pinned()
    (C.HOME / "tests").mkdir(exist_ok=True)
    done = [P.section(f"tests {x}", s, HERE / "t95_tests.py", x) for x, s in (("settings", 5), ("training", 200))]
    ok = all(x for x, _ in done)
    P.save(C.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), look=M.sha(C.game(C.LOOK)), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def allowed():
    t = P.read(C.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["look"] == M.sha(C.game(C.LOOK)) and t["tests"] == tests_sha(), "the tests come first"


def train(phase, bet, setting, seconds, border=None):
    stem = C.stem(phase, bet, setting)
    if stem.with_name(stem.name + ".csv").exists():
        return
    pinned()
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = P.call(f"{phase}/{stem.name}", seconds, BIN / "t95_learn.py", "train", json.dumps(C.job(phase, bet, setting, border)))
    print(f"  {time.strftime('%H:%M:%S')} {phase}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def void(bet):
    """The plan's rule: a player's latest play at pass 300 with over half of even play's error leaves the bet out. -> which ones, no number"""
    out = []
    for x in C.PLAYERS:
        stem = C.stem("players", bet, x)
        for r in csv.DictReader(io.StringIO(stem.with_name(stem.name + ".csv").read_text())):
            if (r["who"], r["t"]) == ("net", "300") and float(r["error"]) > float(r["even"]) / 2:
                out.append(f"{x} seed {r['seed']}")
    return out


def bet_(bet):
    for x in C.PLAYERS:
        train("players", bet, x, SECONDS[x])
    if v := void(bet):
        print(f"  {bet} VOID: over half of even play's error at pass 300: {', '.join(v)}. No branches; tell the coordinator before a spare is taken", flush=True)
        return False
    for x in C.VARIANTS:
        train("branches", bet, x, SECONDS[x])
    return True


def look():
    allowed()
    bet_(C.LOOK)
    ok, text = P.section("look after", 15, HERE / "t95_tests.py", "after", C.LOOK)
    good, more = P.section("look sixteen", 10, HERE / "t95_tests.py", "sixteen")
    P.save(C.HOME / "look.json", dict(ok=ok and good, bin=pinned(), log=[text, more]))
    return ok and good


def games():
    allowed()
    import t89_part2_games as G
    import t25_curve
    M.settle()                                                              # should one of the lab's modules have moved this process
    theirs = P.read(K.HOME / "games.json")                                  # topic 89's nine games aren't in the lab's tables
    K.HOME = C.HOME                                                         # where topic 89's functions write: plain and games
    tree = lambda name: t25_curve.tree_id(name)[0][:16]                     # noqa: E731
    with M.lock(30):
        trees, names = P.used_ones()
        trees, names = trees | {r["tree"]: r["game"] for r in theirs}, names | {r["game"] for r in theirs}
        assert tree("leduc") in trees and "leduc" in names and tree(K.lab_name(C.LOOK)) in trees, "a used game isn't found"
        print(f"{len(trees)} used trees and {len(names)} used names; plain leduc and topic 89's 2-2-3 are found among them", flush=True)
        M.note("games used")
    rows = P.read(C.HOME / "games.json") if (C.HOME / "games.json").exists() else []
    for bet in C.BETS:
        if any(r["bets"] == bet for r in rows):
            continue
        name = K.lab_name(bet)
        with M.lock(25):
            h = tree(name)
            r = dict(bets=bet, game=name, tree=h, used=trees.get(h) or (name if name in names else ""), settled=G.settled(bet))
            if not (r["used"] or r["settled"]):
                G.build(bet)
                r |= G.check(bet)
                assert K.game(bet) == C.game(bet)
                r["sha"] = M.sha(C.game(bet))
            M.note(f"games {bet}")
        rows.append(r)
        P.save(C.HOME / "games.json", rows)
        print(f"{bet}: {'used: ' + r['used'] if r['used'] else 'settled' if r['settled'] else 'neither used nor settled'}" + (f"; {r['choices']} choices + {r['after_round_1']} + {r['after_round_2']} empty, {r['ends']} ends ({r['folds']} by a fold), {r['inputs']} inputs; "
              f"off the rules by {r['off_rules']:.0e}, chances of even play off 1 by {r['chances_off']:.0e}" if "sha" in r else ""), flush=True)
    bad = [r["bets"] for r in rows if "sha" not in r]
    print("all four can be used" if not bad else f"{', '.join(bad)} can't be used: tell the coordinator")
    return not bad


def ready():
    allowed()
    rows = {r["bets"]: r for r in P.read(C.HOME / "games.json")}
    assert set(rows) == set(C.BETS) and all(M.sha(C.game(b)) == r["sha"] for b, r in rows.items())
    if not (C.HOME / "GO").exists():
        sys.exit("refused: the four bets wait for the coordinator's `start` (GO)")


def run():
    ready()
    assert P.read(C.HOME / "look.json")["ok"] and P.read(C.HOME / "look.json")["bin"] == pinned()
    good = [bet_(bet) for bet in C.BETS]
    print(f"players and branches of {sum(good)} of 4 bets are there")
    return all(good)


def long(border):
    ready()
    border = float(border)
    assert math.isfinite(border) and 1e-5 < border < 0.1, "a rate, valid in pass 301"
    for bet in C.BETS:
        train("long", bet, "twice", 120, border)                            # one program writes all three; `twice` last
    print("the long check is there")


def after():
    ok, text = P.section("after", 45, HERE / "t95_tests.py", "after", *C.BETS)
    P.save(C.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def status():
    there = lambda phase, bets, xs: sum(C.stem(phase, b, x).with_name(C.stem(phase, b, x).name + ".csv").exists() for b in bets for x in xs)      # noqa: E731
    print(f"look: {there('players', [C.LOOK], C.PLAYERS)} of 2 players, {there('branches', [C.LOOK], C.VARIANTS)} of 4 branches; four bets: {there('players', C.BETS, C.PLAYERS)} of 8, {there('branches', C.BETS, C.VARIANTS)} of 16, long {there('long', C.BETS, C.LONGS)} of 12; {M.spent():.0f} core-seconds of {M.MOST}")


if __name__ == "__main__":
    calls = dict(pin=pin, tests=tests, look=look, games=games, run=run, long=long, after=after, status=status)
    what, *rest = sys.argv[1:] or [""]
    if what not in calls or len(rest) != (what == "long"):
        sys.exit(__doc__)
    M.begin(" ".join(sys.argv[1:]))
    print(f"{time.strftime('%H:%M:%S')} {C.TOPIC} {' '.join(sys.argv[1:])}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what](*rest)
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
