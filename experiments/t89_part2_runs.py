"""Topic 89, "How long should credit wait for the result?", part 2: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t89_part2_runs.py pin      t89/part2/bin: F18's pinned files as they are, t89_part2_core.py and t89_part2_learn.py, with their hashes. Refused once something was trained with them
    python experiments/t89_part2_runs.py games    the look's bet, then the plan's in their order until eight are neither settled nor used: files, rules, exact play, errors with and without empty moves -> games.json, chosen.json
    python experiments/t89_part2_runs.py tests    t89_part2_tests.py section by section, the chain at lambda 0, t89_gates.py on F18's players -> tests/tested.json
    python experiments/t89_part2_runs.py look     A and D on 2-2-3 -> look/, what they hold, the chain for these players, and their shares of even play's error, the only errors printed anywhere
    python experiments/t89_part2_runs.py run      the 40 parts, game by game -> t89/parts2. Refuses unless the tests hold, the look is there and HOME/GO is (made by hand when the coordinator has seen the look)
    python experiments/t89_part2_runs.py after    what the parts hold -> after.json
    python experiments/t89_part2_runs.py gates    t89_gates.py on all parts at passes 300 and 1,000 -> gates.jsonl. Prints how many lines there are and whether they are whole, none of the measures
    python experiments/t89_part2_runs.py status

Arms, bets and files: t89_part2_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, STOP in t89/part2 looked for before
each piece, core-seconds of everything started in t89/part2/cpu.jsonl. Tests and look had 300 core-seconds (284 used). After the look the coordinator set 3,300 for all of part 2 (a part costs 71; 3,400 from the after-checks on, when parts had become dearer), and a stop when the first game's five parts
come to more than 390.
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import t89_part2_core as K

ALL, DEAR, GAME, GATES = 3_400, 65, 390, 100                                # core-seconds: everything; a part whose price is to be told first; the first game's five parts; the gates
TOPIC = "t89/part2"
M.BUDGET[TOPIC], M.CORE, M.LOCK = ALL, 20, M.DATA / "lock20"
M.use(TOPIC)
assert M.HOME == K.HOME == K.F.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, F18_BIN, LOOKED = M.ROOT / "experiments", K.HOME / "bin", K.F18 / "bin", K.HOME / "look"
OURS = ("t89_part2_core.py", "t89_part2_learn.py")
TESTS = ("t89_part2_tests.py", "t89_part2_games.py", "t89_part2_runs.py", "t89_gates.py")


def hashes(folder):
    return dict(reversed(x.split("  ")) for x in (folder / "sha256.txt").read_text().splitlines())


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def pinned():
    now, theirs = hashes(BIN), hashes(F18_BIN)
    assert set(now) == set(theirs) | set(OURS) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == h for n, h in theirs.items())
    return now


def pin():
    if K.PARTS.exists() or LOOKED.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    source = {n: F18_BIN / n for n in hashes(F18_BIN)} | {n: HERE / n for n in OURS}
    for n, s in source.items():
        shutil.copyfile(s, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(source)))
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


def section(what, seconds, script, *args):
    p, used = call(what, seconds, script, *args, may_fail=True)
    text = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(text + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, text


def used_ones():
    """Trees and names of every game used so far: the lab's result tables, every topic's lists of used trees and chosen games"""
    trees, names = {}, set()
    for f in [*M.RESULTS.rglob("*.csv"), *M.DATA.glob("*/used-trees.csv"), *M.DATA.glob("*/chosen.csv")]:
        with open(f, encoding="utf-8", errors="replace", newline="") as x:
            rows = csv.DictReader(line for line in x if not line.startswith("#"))
            if "game" in (rows.fieldnames or []):
                for r in rows:
                    names.add(r["game"])
                    if r.get("tree"):
                        trees.setdefault(r["tree"][:16], r["game"])
    return trees, names


def games():
    import t89_part2_games as G
    import t25_curve
    M.settle()                                                              # should one of the lab's modules have moved this process
    tree = lambda name: t25_curve.tree_id(name)[0][:16]                     # noqa: E731
    with M.lock(30):
        trees, names = used_ones()
        assert tree("leduc") in trees and "leduc" in names, "a used game isn't found"
        print(f"{len(trees)} used trees and {len(names)} used names; plain leduc is found among them both ways", flush=True)
        M.note("games used")
    rows, eight = read(K.HOME / "games.json") if (K.HOME / "games.json").exists() else [], []
    for bet in (K.LOOK, *K.ORDER, *K.SPARE):
        r = next((r for r in rows if r["bets"] == bet), None)
        if len(eight) == 8:
            break
        if r is None:
            name = K.lab_name(bet)
            with M.lock(25):
                h = tree(name)
                r = dict(bets=bet, game=name, tree=h, used=trees.get(h) or (name if name in names else ""), settled=G.settled(bet))
                if not (r["used"] or r["settled"]) or bet == K.LOOK:
                    G.build(bet)
                    r |= G.check(bet)
                    G.solve(bet)
                    call(f"games exact {bet}", 5, BIN / "t89_part2_learn.py", "exact", bet)
                    r["policies"], r["errors_off"] = G.same_errors(bet)
                    assert r["errors_off"] < 1e-12
                    r["sha"] = M.sha(K.game(bet))
                M.note(f"games {bet}")
            rows.append(r)
            save(K.HOME / "games.json", rows)
        if bet != K.LOOK and not (r["used"] or r["settled"]):
            eight.append(bet)
        print(f"{bet}: {'used: ' + r['used'] if r['used'] else 'settled' if r['settled'] else 'neither used nor settled'}" + (f"; {r['choices']} choices + {r['after_round_1']} + {r['after_round_2']} empty, {r['ends']} ends ({r['folds']} by a fold), "
              f"{r['inputs']} inputs; off the rules by {r['off_rules']:.0e}, chances of even play off 1 by {r['chances_off']:.0e}, errors of {r['policies']} policies off by {r['errors_off']:.0e}" if "sha" in r else ""), flush=True)
    assert len(eight) == 8, "eight bets aren't to be had: tell the coordinator"
    save(K.HOME / "chosen.json", dict(bets=eight, passed_over=[r["bets"] for r in rows if r["bets"] != K.LOOK and (r["used"] or r["settled"])]))
    print("the eight: " + ", ".join(eight))


def files():
    now = {r["bets"]: r["sha"] for r in read(K.HOME / "games.json") if "sha" in r}
    assert all(M.sha(K.game(b)) == h for b, h in now.items()) and {*K.bets(), K.LOOK} <= set(now)
    return now


def tests_sha():
    return {n: M.sha(HERE / n) for n in TESTS}


def chain(bet, stems=()):
    import t89_part2_games as G
    M.settle()
    with M.lock(10):
        out = G.chain(bet, stems)
        M.note(f"chain {bet}")
    text = "\n".join(f"     {bet}, {who}: at lambda 0 the result weighs {x['result']:.3f}, {x['links']:.2f} guesses handed on a choice (first choices {x['links_first']:.2f}), {x['choices']:.2f} choices a seat" for who, x in out.items())
    print(text, flush=True)
    return out, text


def tests():
    pinned()
    script, done = HERE / "t89_part2_tests.py", []
    done.append(section("tests settings", 5, script, "settings"))
    done.append(section("tests errors", 10, script, "errors", K.LOOK, *K.bets()[:2]))
    done.append(section("tests mixture", 15, script, "mixture"))
    done.append(section("tests repeat", 30, script, "repeat"))
    even, text = chain(K.LOOK)
    x = even["even play"]
    done.append((0.35 <= x["result"] <= 0.45 and 1.5 <= x["links"] <= 1.9, text))
    print(f"{'ok  ' if done[-1][0] else 'FAIL'} the chain under even play, against draft a's 0.40 and 1.7 (taken as 0.35 to 0.45 and 1.5 to 1.9)", flush=True)
    done.append(section("tests gates", 60, HERE / "t89_gates.py", "try"))
    ok = all(x for x, _ in done)
    save(K.HOME / "tests/tested.json", dict(ok=ok, bin=pinned(), games=files(), tests=tests_sha(), log=[x for _, x in done]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def allowed():
    t = read(K.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == files() and t["tests"] == tests_sha(), "the tests come first"


def train(folder, bet, arm, seconds):
    n = K.name(bet, arm)
    if (folder / f"{n}.csv").exists():
        return None
    folder.mkdir(parents=True, exist_ok=True)
    pinned()
    begun = time.time()
    _, used = call(f"{folder.name}/{n}", seconds, BIN / "t89_part2_learn.py", "train", str(folder / n).replace("\\", "/"), json.dumps(K.job(bet, arm)))
    print(f"  {time.strftime('%H:%M:%S')} {folder.name}/{n}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return used


def look():
    allowed()
    price = [train(LOOKED, K.LOOK, a, 80) for a in ("A", "D")]
    names = [K.name(K.LOOK, a) for a in ("A", "D")]
    ok, text = section("look after", 10, HERE / "t89_part2_tests.py", "after", str(LOOKED).replace("\\", "/"), *names)
    _, more = chain(K.LOOK, [LOOKED / n for n in names])
    good, shares = section("look shares", 5, HERE / "t89_part2_tests.py", "shares")
    save(K.HOME / "look.json", dict(ok=ok and good, price=price, log=[text, more, shares], bin=pinned()))
    if None not in price:
        print(f"price: {max(price):.1f} core-seconds a part at most, so 40 parts come to about {20 * sum(price):.0f}" + (f"; over {DEAR}: tell the price first" if max(price) > DEAR else ""))
    return ok and good


def missing():
    return [x for x in K.parts() if not (K.PARTS / f"{K.name(*x)}.csv").exists()]


def run():
    allowed()
    assert (K.HOME / "GO").exists() and read(K.HOME / "look.json")["ok"], "the look goes to the coordinator first"
    todo = missing()
    print(f"{len(todo)} parts to do", flush=True)
    first = [f"{K.PARTS.name}/{K.name(K.bets()[0], a)}" for a in K.ARMS]
    for bet, arm in todo:
        if bet != K.bets()[0] and (dear := sum(r["cpu"] for r in map(json.loads, (K.HOME / "cpu.jsonl").read_text().splitlines()) if r["what"] in first)) > GAME:
            sys.exit(f"STOP: the first game's five parts took {dear:.0f} core-seconds, over {GAME}: tell the coordinator")
        train(K.PARTS, bet, arm, 85)
    print(f"all {len(K.parts())} parts are there")


def after():
    assert not missing()
    files()
    ok, text = section("after", 60, HERE / "t89_part2_tests.py", "after", str(K.PARTS).replace("\\", "/"), *(K.name(*x) for x in K.parts()))
    save(K.HOME / "after.json", dict(ok=ok, bin=pinned(), log=text))
    return ok


def gates():
    assert not missing() and read(K.HOME / "after.json")["ok"]
    files()
    out = K.HOME / "gates.jsonl"
    if out.exists():
        sys.exit("gates.jsonl is there")
    lines, took, stems = [], 0.0, [str(K.PARTS / K.name(*x)).replace("\\", "/") for x in K.parts()]
    for n, some in enumerate(stems[i:i + 5] for i in range(0, 40, 5)):      # game by game
        for t in (300, 1000):
            p, used = call(f"gates {n + 1} of 8, pass {t}", 15, HERE / "t89_gates.py", "parts", t, *some, may_fail=True)
            if p.returncode:
                sys.exit(f"the gates failed: {p.stderr[-2000:]}")           # without what it printed: those are the measures
            lines += p.stdout.splitlines()
            took += used
        if took * 8 / (n + 1) > GATES:
            sys.exit(f"STOP: the gates would take {took * 8 / (n + 1):.0f} core-seconds, over {GATES}: tell the coordinator")
    rows = [json.loads(x) for x in lines]
    numbers = lambda x: [z for v in x.values() for z in (numbers(v) if isinstance(v, dict) else [v])]      # noqa: E731
    want = [(K.name(b, a), s, t, *K.ARMS[a][1:]) for i in range(0, 40, 5) for t in (300, 1000) for b, a in K.parts()[i:i + 5] for s in (1, 2)]
    whole = [(r["part"], r["seed"], r["t"], r["lam"], r["lambda_value"]) for r in rows] == want and all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in numbers({k: v for k, v in r.items() if k != "part"}))
    M.write(out, "".join(x + "\n" for x in lines))
    print(f"gates.jsonl: {len(rows)} lines, {'each part, pass and seed once and in order, every number finite' if whole else 'NOT whole'}; {took:.0f} core-seconds")
    return whole


def status():
    print(f"{len(missing()) if (K.HOME / 'chosen.json').exists() else 'all'} of 40 parts missing; {M.spent():.0f} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, look=look, run=run, after=after, gates=gates, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {TOPIC} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
