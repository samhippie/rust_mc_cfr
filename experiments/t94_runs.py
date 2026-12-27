"""Topic 94, "Does better credit still pay under a battle's luck?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t94_runs.py pin            t94/bin: F23's pinned files as they are, t94_core.py, t94_trainer.py and t94_learn.py, with their hashes. Refused once the look has begun
    python experiments/t94_runs.py tests          t94_tests.py section by section -> tests/tested.json
    python experiments/t94_runs.py try-games      the way of `games` on 2-2-3 (used before) in tests/games, against topic 89's stored files
    python experiments/t94_runs.py try-gates      t94_gates.py on topic 89's stored players: against plain Python and beside the coordinator's sampled prices -> tests/gates-tried.json
    python experiments/t94_runs.py time           40 passes of L0, V and R on 2-2-3, pull 0.1 -> price.json, each arm's price
    python experiments/t94_runs.py look           L0, L75 and V whole on 2-2-3, pull 0.1 -> look/
    python experiments/t94_runs.py after look     what these three hold -> look/after.json;  `after parts` the same for the fresh bets -> parts-after.json
    python experiments/t94_runs.py gates look     t94_gates.py on them -> look/gates.jsonl, and what it finds;  `gates parts` -> gates.jsonl, no measure printed
  the fresh bets:
    python experiments/t94_runs.py games          topic 89's check for used and settled bets, files and exact play for eight of them -> games.json, chosen.json. Refused without HOME/GAMES-GO
    python experiments/t94_runs.py parts          eight arms, bet by bet -> parts/. Refused unless HOME/PULL (0.1 or 0.045) and HOME/GO, both made by hand, hold the same pull
    python experiments/t94_runs.py status

What is there isn't made again. HOME/STOP is looked for before each piece and once a pass; a part stopped midway leaves nothing and is made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20,
core-seconds of everything started in t94/cpu.jsonl. At most 7,920 in all, and 750 for all that isn't the fresh bets' (their entries begin with `fresh`). Before each part the ones still to do are counted at their arm's last price, and nothing starts that wouldn't fit. No error of a player is printed anywhere.
Functions of t89_part2_runs.py.
"""

import json
import math
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
import t89_part2_runs as P                                                  # for its functions; what it says about its own topic is changed in the next lines
import t94_core as C

M, K = P.M, C.K
ALL, EARLY, DEAR, PASSES = 7_920, 750, 230, 40
M.BUDGET[C.TOPIC], M.CORE, M.LOCK = ALL, 20, M.DATA / "lock20"
M.use(C.TOPIC)
assert M.HOME == C.HOME and P.K is K and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, THEIRS = P.HERE, C.HOME / "bin", M.DATA / "b13-f23/bin"
OURS, TESTS = ("t94_core.py", "t94_trainer.py", "t94_learn.py"), ("t94_tests.py",)
SECTIONS = (("settings", 45), ("repeat", 60), ("rounds", 10), ("coin", 25))
RESERVE = {"look": 25, "parts": 160}                                        # core-seconds kept for the after-checks and the gates
FRESH = ("games", "parts", "after parts", "gates parts")


def early():
    f = C.HOME / "cpu.jsonl"
    return sum(r["cpu"] for r in map(json.loads, f.read_text().splitlines()) if not r["what"].startswith("fresh")) if f.exists() else 0.0


def pinned():
    now, theirs = P.hashes(BIN), P.hashes(THEIRS)
    assert set(now) == set(theirs) | set(OURS) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def pin():
    if (C.HOME / "look").exists() or (C.HOME / "parts").exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    source = {n: THEIRS / n for n in P.hashes(THEIRS)} | {n: HERE / n for n in OURS}
    for n, s in source.items():
        shutil.copyfile(s, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(source)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def used_files():
    """Topic 89's files of the bets the tests and the look use, as topic 89 had them"""
    now = {r["bets"]: r["sha"] for r in P.read(M.DATA / "t89/part2/games.json") if r["bets"] in (C.LOOK, "1-1-1")}
    assert len(now) == 2 and all(M.sha(C.game(b)) == h for b, h in now.items())
    return now


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def section(what, seconds, script, *args):
    if not what.startswith("fresh") and early() + M.JOB.seconds() - M.JOB.noted + seconds > EARLY:
        sys.exit(f"STOP: {what} would cross the {EARLY} core-seconds of tests and look: tell the coordinator")
    return P.section(what, seconds, script, *args)


def tests(*some):
    """some: single sections while the tests are written; only a run of all of them counts"""
    pinned()
    done = [section(f"tests {x}", s, HERE / "t94_tests.py", x) for x, s in SECTIONS if not some or x in some]
    ok = all(x for x, _ in done)
    if not some:
        P.save(C.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=used_files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def allowed():
    f = C.HOME / "tests/tested.json"
    t = P.read(f) if f.exists() else dict(ok=False)
    assert t["ok"] and t["bin"] == pinned() and t["games"] == used_files() and t["tests"] == tests_sha(), "the tests come first"


def there(stem, job=None):
    """A finished part; with its job: made with this job's settings"""
    f = stem.with_name(stem.name + ".json")
    m = P.read(f) if f.exists() else {}
    if "arm" not in m:
        return False
    assert job is None or (m["variant"], m["lambda"], m["lambda_value"], m["arm"], m["file"], m["passes"]) == tuple(job[k] for k in ("variant", "lambda", "lambda_value", "arm", "game", "passes")), f"{stem.name} is there with other settings"
    return True


def train(stem, job, seconds, fresh=False):
    pinned()
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    p, used = P.call(f"{'fresh ' * fresh}{stem.parent.name}/{stem.name}", seconds, BIN / "t94_learn.py", "train", C.text(stem), json.dumps(job), may_fail=True)
    if p.returncode == 3:
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was written, start me again later")
    if p.returncode or not there(stem, job):
        sys.exit(f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    print(f"  {time.strftime('%H:%M:%S')} {stem.parent.name}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return used


def fits(what, needed):
    """needed: core-seconds of the parts still to do"""
    now, most = (early(), EARLY) if what == "look" else (M.spent(), ALL)
    need = now + M.JOB.seconds() - M.JOB.noted + sum(needed) + RESERVE[what]
    if needed and need > most:
        sys.exit(f"STOP: with {len(needed)} parts of {min(needed):.0f} to {max(needed):.0f}, after-checks and gates {what} would come to {need:.0f} core-seconds, over {most}: tell the coordinator")


def timing():
    allowed()
    took = {}
    for arm in ("L0", "V", "R"):
        stem = C.HOME / f"timing-{PASSES}" / C.name(C.LOOK, arm)
        job = C.job(C.LOOK, arm, 0.1) | dict(passes=PASSES, keep=[0, PASSES], save=[PASSES])
        fits("look", [20])
        train(stem, job, 20)
        took[arm] = P.read(stem.with_name(stem.name + ".json"))["seconds"]
    part = {a: took[a if a in took else "L0"] * 1000 / PASSES + 2 for a in C.ARMS}
    P.save(C.HOME / "price.json", dict(passes=PASSES, seconds=took, part=part))
    print(f"{PASSES} passes: " + ", ".join(f"{a} {x:.2f} core-seconds" for a, x in took.items()) + "; so a part costs about " + ", ".join(f"{a} {x:.0f}" for a, x in part.items()) + f"; one bet {sum(part.values()):.0f}, eight {8 * sum(part.values()):.0f}" + (f". OVER {DEAR}: tell the coordinator before the look" if max(part.values()) > DEAR else ""))
    fits("look", [part[a] for a in C.LOOKED if not there(C.stem(C.LOOK, a))])
    return max(part.values()) <= DEAR


def price():
    """Each arm's last price of a whole part, or what 40 passes foretell"""
    part = P.read(C.HOME / "price.json")["part"]
    assert max(part.values()) <= DEAR, "tell the coordinator the price first"
    for r in map(json.loads, (C.HOME / "cpu.jsonl").read_text().splitlines()):
        what = r["what"].removeprefix("fresh ")
        if what.startswith(("look/T-", "parts/T-")) and r["cpu"] > 0.6 * part[arm := what.split("-", 2)[2]]:      # less than that was stopped midway
            part[arm] = r["cpu"]
    return part


def look():
    allowed()
    for arm in C.LOOKED:
        if not there(C.stem(C.LOOK, arm), job := C.job(C.LOOK, arm, 0.1)):
            part = price()
            fits("look", [part[a] for a in C.LOOKED if not there(C.stem(C.LOOK, a))])
            used = train(C.stem(C.LOOK, arm), job, 1.2 * part[arm])
            if used > DEAR:
                sys.exit(f"STOP: a part of {arm} took {used:.0f} core-seconds, over {DEAR}: tell the coordinator")
    print("the look's three parts are there")


def stems(which):
    return [C.stem(C.LOOK, a) for a in C.LOOKED] if which == "look" else [C.stem(b, a) for b in C.bets() for a in C.ARMS]


def after(which):
    todo = stems(which)
    assert all(there(s) for s in todo), "parts are missing"
    ok, text = section("after look" if which == "look" else "fresh after parts", 10 if which == "look" else 80, HERE / "t94_tests.py", "after", *map(C.text, todo))
    P.save(C.HOME / ("look/after.json" if which == "look" else "parts-after.json"), dict(ok=ok, bin=pinned(), log=text))
    return ok


def gates(which):
    """The look's measures are printed, the fresh bets' only written"""
    assert P.read(C.HOME / ("look/after.json" if which == "look" else "parts-after.json"))["ok"]
    tried = P.read(C.HOME / "tests/gates-tried.json")
    assert tried["ok"] and tried["gates"] == M.sha(HERE / "t94_gates.py"), "`try-gates` first"
    out, lines, want = C.HOME / ("look/gates.jsonl" if which == "look" else "gates.jsonl"), [], []
    if out.exists():
        sys.exit(f"{out.name} is there")
    todo = stems(which)
    size = len(C.LOOKED if which == "look" else C.ARMS)
    for i in range(0, len(todo), size):
        some = todo[i:i + size]
        p, _ = P.call(f"{'' if which == 'look' else 'fresh '}gates {some[0].name}", 15, HERE / "t94_gates.py", "parts", *map(C.text, some), may_fail=True)
        if p.returncode:
            sys.exit(f"the gates failed: {p.stderr[-2000:]}")
        lines += p.stdout.splitlines()
        want += [(s.name, t, seed) for s in some for t in C.SAVED for seed in C.SEEDS]
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    whole = [(r["part"], r["t"], r["seed"]) for r in rows] == want and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k not in ("part", "arm")}))
    M.write(out, "".join(x + "\n" for x in lines))
    print(f"{C.text(out)}: {len(rows)} lines, {'each part, pass and seed once and in order, every number finite' if whole else 'NOT whole'}")
    if which == "look":
        for r in rows:
            print(f"  {r['part']} pass {r['t']:4d} seed {r['seed']}: price 0.6 over 0 {r['price']['0.6/0']:.3f} (no coin {r['price_bare']['0.6/0']:.3f}), 0.95 over 0.75 {r['price']['0.95/0.75']:.3f} (no coin {r['price_bare']['0.95/0.75']:.3f}); a result scatters by {r['scatter']:.3f} (no coin {r['scatter_bare']:.3f}); "
                  f"guesses off by {r['guesses']['all']:.4f}")
    return whole


# ---------------------------------------------------------------- the fresh bets


def used_before():
    """Every game used so far: topic 89's way (the lab's tables, the topics' lists), and the games.json of the topics that keep one. -> trees, names"""
    trees, names = P.used_ones()
    for f in [*M.DATA.glob("*/games.json"), M.DATA / "t89/part2/games.json"]:
        x = P.read(f)
        for r in x if isinstance(x, list) and f.parent != C.HOME else []:
            if isinstance(r, dict) and isinstance(r.get("game"), str):
                names.add(r["game"])
                if r.get("tree"):
                    trees.setdefault(r["tree"][:16], r["game"])
    return trees, names


def check_games(bets, folder, count, label):
    """Topic 89's `games`: is it used, is it settled; if neither, its file, the rules, exact play -> rows. Ends when `count` can be used"""
    import t89_part2_games as Q
    import t25_curve
    M.settle()                                                              # should one of the lab's modules have moved this process
    K.HOME = folder                                                         # where topic 89's functions write: plain, games, exact
    tree = lambda name: t25_curve.tree_id(name)[0][:16]                     # noqa: E731
    with M.lock(30):
        trees, names = used_before()
        assert tree("leduc") in trees and "leduc" in names and all(tree(K.lab_name(b)) in trees and K.lab_name(b) in names for b in (*C.USED, "2-2-4", "2-3-3", "1-4-4", "2-4-4")), "a used game isn't found"
        print(f"{len(trees)} used trees and {len(names)} used names; plain leduc, topic 89's nine bets and topic 95's four are found among them both ways", flush=True)
        M.note(f"{label} used")
    rows, good = P.read(folder / "games.json") if (folder / "games.json").exists() else [], []
    for bet in bets:
        if len(good) == count:
            break
        r = next((r for r in rows if r["bets"] == bet), None)
        if r is None:
            name = K.lab_name(bet)
            with M.lock(25):
                h = tree(name)
                r = dict(bets=bet, game=name, tree=h, used=trees.get(h) or (name if name in names else ""), settled=Q.settled(bet))
                if not (r["used"] or r["settled"]) or bet == C.LOOK:
                    Q.build(bet)
                    r |= Q.check(bet)
                    Q.solve(bet)
                    P.call(f"{label} exact {bet}", 5, BIN / "t94_learn.py", "exact", C.text(folder), bet)
                    r["policies"], r["errors_off"] = Q.same_errors(bet)
                    assert r["errors_off"] < 1e-12
                    r["sha"], r["exact_sha"] = M.sha(K.game(bet)), M.sha(K.exact(bet).with_suffix(".f64"))
                M.note(f"{label} {bet}")
            rows.append(r)
            P.save(folder / "games.json", rows)
        good += [bet] if not (r["used"] or r["settled"]) else []
        print(f"{bet}: {'used: ' + r['used'] if r['used'] else 'settled' if r['settled'] else 'neither used nor settled'}" + (f"; {r['choices']} choices + {r['after_round_1']} + {r['after_round_2']} empty, {r['ends']} ends ({r['folds']} by a fold), {r['inputs']} inputs; "
              f"off the rules by {r['off_rules']:.0e}, chances of even play off 1 by {r['chances_off']:.0e}, errors of {r['policies']} drawn or fixed policies with and without empty moves off by {r['errors_off']:.0e}" if "sha" in r else ""), flush=True)
    return rows, good


def try_games():
    allowed()
    folder = C.HOME / "tests/games"
    rows, _ = check_games([C.LOOK], folder, 1, "tests games")
    ok = [M.sha(folder / x / f"{C.file(C.LOOK)}{e}") == M.sha(M.DATA / "t89/part2" / x / f"{C.file(C.LOOK)}{e}") for x, e in (("games", ".json"), ("exact", ".f64"))]
    r = rows[0]
    good = all(ok) and r["used"] == K.lab_name(C.LOOK) and not r["settled"]
    print(f"{'ok  ' if good else 'FAIL'} the way of `games` on 2-2-3: found as used, not settled, and its game file and exact play are {'topic 89s byte for byte' if all(ok) else 'NOT topic 89s'}")
    P.save(C.HOME / "tests/games-tried.json", dict(ok=good, rows=rows))
    return good


def try_gates():
    ok, text = section("tests gates", 25, HERE / "t94_gates.py", "try")
    P.save(C.HOME / "tests/gates-tried.json", dict(ok=ok, gates=M.sha(HERE / "t94_gates.py"), log=text))
    return ok


def games():
    allowed()
    if not (C.HOME / "GAMES-GO").exists():
        sys.exit("refused: the fresh bets wait for HOME/GAMES-GO")
    assert P.read(C.HOME / "tests/games-tried.json")["ok"], "`try-games` first"
    rows, eight = check_games([*C.FRESH, *C.SPARE], C.HOME, 8, "fresh games")
    if len(eight) < 8:
        print("eight bets aren't to be had: tell the coordinator")
        return False
    P.save(C.HOME / "chosen.json", dict(bets=eight, passed_over=[r["bets"] for r in rows if r["used"] or r["settled"]]))
    print("the eight: " + ", ".join(eight))


def by_hand():
    """The pull, when PULL and GO, both made by the coordinator, agree on it"""
    pull, go = ((C.HOME / n).read_text().strip() if (C.HOME / n).exists() else None for n in ("PULL", "GO"))
    if go != pull or pull not in {f"{x:g}" for x in C.RECIPES}:
        sys.exit(f"refused: the fresh bets wait for the coordinator: PULL holds {pull or 'nothing'}, GO {go or 'nothing'}; both must hold the same pull, 0.1 or 0.045")
    return float(pull)


def parts():
    pull = by_hand()
    allowed()
    assert P.read(C.HOME / "look/after.json")["ok"] and (C.HOME / "look/gates.jsonl").exists(), "the look comes first"
    rows = {r["bets"]: r for r in P.read(C.HOME / "games.json")}
    bets = C.bets()
    assert len(set(bets)) == 8 and all(b in (*C.FRESH, *C.SPARE) and not rows[b]["used"] and not rows[b]["settled"] and M.sha(C.game(b)) == rows[b]["sha"] for b in bets)
    jobs = [(C.stem(b, a), C.job(b, a, pull)) for b in bets for a in C.ARMS]
    todo = [(s, j) for s, j in jobs if not there(s, j)]
    print(f"pull {pull:g}; {len(todo)} of {len(jobs)} parts to do", flush=True)
    while todo:
        part = price()
        fits("parts", [part[j["arm"]] for _, j in todo])
        stem, job = todo.pop(0)
        used = train(stem, job, 1.25 * part[job["arm"]], fresh=True)
        if used > DEAR:
            sys.exit(f"STOP: {stem.name} took {used:.0f} core-seconds, over {DEAR}: tell the coordinator")
    print(f"all {len(jobs)} parts are there")


def status():
    chosen = C.bets() if (C.HOME / "chosen.json").exists() else []
    print(f"look: {sum(there(s) for s in stems('look'))} of 3 parts; fresh bets: {', '.join(chosen) or 'not looked at'}; {sum(there(s) for s in stems('parts')) if chosen else 0} of 64 parts; STOP {'is' if (C.HOME / 'STOP').exists() else 'is not'} there; {early():.0f} core-seconds of {EARLY} for tests and look, {M.spent():.0f} of {ALL} in all")


if __name__ == "__main__":
    calls = {"pin": pin, "tests": tests, "try-games": try_games, "try-gates": try_gates, "time": timing, "look": look, "games": games, "parts": parts, "status": status, "after": after, "gates": gates}
    what, *rest = sys.argv[1:] or [""]
    if what not in calls or (rest not in (["look"], ["parts"]) if what in ("after", "gates") else rest and what != "tests"):
        sys.exit(__doc__)
    called = " ".join(sys.argv[1:])
    if called == "parts":
        by_hand()                                                           # refused before anything is started or counted
    M.begin(f"{'fresh ' * (called in FRESH)}{called}")
    print(f"{time.strftime('%H:%M:%S')} {C.TOPIC} {called}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far, {early():.0f} of them for tests and look", flush=True)
    good = calls[what](*rest)
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
