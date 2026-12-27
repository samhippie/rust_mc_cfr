"""Topic 93, "Do the three remedies work in dice with little practice?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t93_runs.py pin       makes t93 (refused if someone else's is there); t93/bin: F14's trainer and the wrappers of topics 87 and 85 and of F19 as they are, t93_core.py and t93_learn.py, with their hashes, and the lab's program for the tables
    python experiments/t93_runs.py games     the six fresh games (t93_games.py) -> chosen.csv, games.csv, games, exact
    python experiments/t93_runs.py tests     stored runs again, settings, rules -> tests/tested.json
    python experiments/t93_runs.py run       the 18 parts in their order; after each the price is worked out again. Refuses unless the tests hold; stops if everything would pass MOST
    python experiments/t93_runs.py tables    even play on both scales, then the tables' 12 calls and what can be checked without reading an error
    python experiments/t93_runs.py check     every part: files, settings, kept passes, games played, finite, last weights and those of pass 300
    python experiments/t93_runs.py status

What is there isn't made again. Most of it is b12_f19_runs.py with its names turned to t93; the machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, t93/STOP looked for
before each piece, core-seconds of everything started in t93/cpu.jsonl. No error of a run is printed anywhere.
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
import b12_f19_runs as R                                                    # while F19's HOME still stands; it writes nothing when it is imported
import t71_core as M
import t93_core as K                                                        # from here on everything is in t93

T, MOST = K.T, 1_200                                                        # core-seconds, games, tests and tables included; there everything stops and the coordinator is told
M.BUDGET["t93"], M.CORE, M.LOCK = MOST, K.CORE, T.C.LOCK
M.use("t93")
assert M.HOME == K.HOME == T.HOME == R.T.HOME and M.LOCK.name == "lock22" and M.CORE == 22
BIN, PARTS, TESTED, CALLS = K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json", K.HOME / "calls.txt"
R.K, R.MOST, R.BIN, R.PARTS, R.TESTED = K, MOST, BIN, PARTS, TESTED
R.FROM, R.OURS = R.FROM | {"b12_f19_core.py": K.F19 / "bin"}, ("t93_core.py", "t93_learn.py")
R.PRICE = {"dice-S": 41, "dice-RS": 41, "dice-KS": 44}                      # core-seconds a part until one of its kind is there: topic 86's dice, and a guess for the brake from F19's
TABLE_PRICE, OLD_LAB = {"one-plain": 11, "every-even": 5}, K.DATA / "t35/bin" / K.LAB


def pin():
    R.pin()
    shutil.copyfile(OLD_LAB, BIN / K.LAB)
    M.write(BIN / "sha256-lab.txt", f"{M.sha(BIN / K.LAB)}  {K.LAB}\n")
    program()
    print((BIN / "sha256-lab.txt").read_text(), end="")


def program():
    """The pinned program of the lab, still topic 35's"""
    assert M.sha(BIN / K.LAB) == (BIN / "sha256-lab.txt").read_text().split()[0] == M.sha(OLD_LAB)
    return BIN / K.LAB


def call(what, seconds, *args, may_fail=False):
    """t93_learn.py under the lock -> what it printed, its core-seconds"""
    with M.lock(seconds):
        R.pinned()
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "t93_learn.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return p, used


R.call = call


def games():
    import t93_games as G
    if not K.CHOSEN.exists():
        G.choose()
    M.turns([g for g in K.fresh() if not T.exact_file(g).with_suffix(".json").exists()], G.make, 9)
    for g in K.fresh():
        if not T.exact_file(g).exists():
            call(f"exact {T.file_of(g)}", 4, "exact", T.exact_file(g).with_suffix(""), T.game_file(g))
    with M.lock(25):
        G.check()


def tests():
    """Topic 86's dice run A (pull 0.09, rate 0.002, clip 0.2) and F19's KS on a signal game, each from its own folder; the settings; the rules"""
    import t93_games as G
    dice, signal, passes = "liars_dice_4_skew_0.5_57482_noise_0.02_57482", "signal_seed_34245_ranks_5_cap_3_suits_1_rounds_2_independent_0", {"dice": 300, "signal": 100}
    said = lambda path: json.loads(path.read_text())["variant"]             # noqa: E731
    jobs = [("again", 14, (K.HOME / "tests/again", K.T86 / f"games/{dice}.json", K.T86 / f"exact/{dice}.pt", said(K.T86 / f"parts/{dice}-A.json"), passes["dice"], K.T86 / f"parts/{dice}-A")),
            ("again", 7, (K.HOME / "tests/again", K.F19 / f"games/{signal}.json", K.F19 / f"exact/{signal}.pt", said(K.F19 / f"parts/{signal}-KS.json"), passes["signal"], K.F19 / f"parts/{signal}-KS")),
            ("settings", 3, ())]
    ok, log = [], []
    for what, seconds, args in jobs:
        p, used = call(f"tests {what}", seconds, what, *args, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
        ok.append(p.returncode == 0)
    with M.lock(15):
        ok.append(G.rules())
        print(f"   [{M.note('tests rules'):.1f} core-seconds]", flush=True)
    M.write(TESTED, json.dumps(dict(ok=all(ok), bin=R.pinned(), chosen=M.sha(K.CHOSEN), log=log, rules=ok[-1]), indent=1))
    print("tests: " + ("all hold" if all(ok) else "FAIL"))
    return all(ok)


# ---------------------------------------------------------------- the parts


def forecast():
    """F19's, with the tables that are still to come -> everything in core-seconds, each kind's price, the parts to do"""
    total, each, todo = R.forecast()
    return total + sum(TABLE_PRICE[a] for g in K.fresh() for a in K.TABLES if not K.raw(g, a).exists()) + 10, each, todo


def run():
    t = R.read(TESTED)
    assert t["ok"] and t["bin"] == R.pinned() and t["chosen"] == M.sha(K.CHOSEN), "the tests come first"
    PARTS.mkdir(exist_ok=True)
    total, each, todo = forecast()
    print(f"{len(todo)} parts to do, {total:.0f} core-seconds with everything", flush=True)
    for x in todo:
        if total > MOST:
            print(f"STOP: everything together would take {total:.0f} core-seconds, over {MOST}", flush=True)
            return False
        begun = time.time()
        _, used = call(f"parts/{x['name']}", each[x["kind"]], "train", PARTS / x["name"], T.game_file(x["game"]), T.exact_file(x["game"]), "1,2", 1000, K.text(x["arm"]))
        total, each, _ = forecast()
        print(f"  {time.strftime('%H:%M:%S')} {x['name']}: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} so far, {total:.0f} with everything", flush=True)
    print(f"all {len(K.parts())} parts are there")


# ---------------------------------------------------------------- the tables


def lab(what, seconds, *args):
    """The pinned program under the lock -> what it wrote, its core-seconds"""
    with M.lock(seconds):
        text = M.program(*args, exe=program())
        used = M.note(what)
    with open(CALLS, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"# {what}\n{subprocess.list2cmdline([str(BIN / K.LAB), *map(str, args)])}\n")
    return text, used


def rows(text):
    return list(csv.DictReader(x for x in text.splitlines() if x and not x.startswith("#")))


def words(game, arm, unit, targets, seeds="1-4"):
    """F20's command line"""
    return ["run", "--games", game, "--algos", K.RULE, "--est", K.TABLES[arm], "--batch", K.BATCH, "--seeds", seeds, unit, targets[-1], "--first", targets[-1], "--points", 1, *(["--at", targets[0]] if targets[1:] else []), "--jobs", 1, "--nc", "precise"]


def reached(game, arm):
    """[(seed, traversals, nodes)] of a file, in order; the other columns are dropped here"""
    return sorted((int(r["seed"]), int(r["steps"]), int(r["touches"])) for r in rows(K.raw(game, arm).read_text(encoding="utf-8")))


def target(game):
    """The nodes that one path had after 2 million traversals, mean over its seeds"""
    n = [t for _, s, t in reached(game, "one-plain") if s == K.READ[0]]
    assert len(n) == 4
    return int(sum(n) / 4 + 0.5)


def scales():
    """Even play's error by the lab's program, over the payoff range, and by the trainer. Plain CFR's average after one full pass is even play"""
    p, _ = call("tables even", 5, "even", *(T.game_file(g) for g in K.fresh()))
    ours = {x.split()[1]: float(x.split()[2]) for x in p.stdout.splitlines() if x.startswith("even ")}
    off = []
    for r in M.rows_of(K.HOME / "games.csv"):
        g, wide = r["game"], float(r["range"])
        text, _ = lab(f"tables even {g}", 1, "run", "--games", g, "--algos", "cfr", "--est", "full", "--steps", 1, "--points", 1, "--jobs", 1, "--nc", "precise")
        x = [float(y["nash_conv"]) / wide for y in rows(text) if y["steps"] == "1"]
        assert len(x) == 1
        off.append(abs(x[0] / ours[T.game_file(g).stem] - 1))
        print(f"  even play, {g}: {x[0]:.15g} by the lab's program over the range {wide:.6g}, {ours[T.game_file(g).stem]:.15g} by the trainer")
    ok = len(off) == K.WANTED and max(off) < 1e-13
    print(f"{'ok  ' if ok else 'FAIL'} one scale: even play's error agrees to {max(off):.1e} of itself in {len(off)} games", flush=True)
    return ok


def tables():
    ok = [scales()]
    for g in K.fresh():
        for a in K.TABLES:
            if not K.raw(g, a).exists():
                text, used = lab(f"raw/{K.raw(g, a).stem}", TABLE_PRICE[a], *words(g, a, *(("--steps", K.READ) if a == "one-plain" else ("--touches", (target(g),)))))
                M.write(K.raw(g, a), text)
                print(f"  {time.strftime('%H:%M:%S')} {K.raw(g, a).stem}: {used:.1f} core-seconds, {M.spent():.0f} in all", flush=True)

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    whole, nodes, past = [], {a: [] for a in K.TABLES}, []
    for g in K.fresh():
        one, every = reached(g, "one-plain"), reached(g, "every-even")
        whole.append([x[:2] for x in one] == [(s, n) for s in (1, 2, 3, 4) for n in K.READ] and [s for s, _, _ in every] == [1, 2, 3, 4] and all(len({x[2] for x in one if x[1] == n}) == 4 for n in K.READ) and len({x[1:] for x in every}) == 4
                     and all(math.isfinite(float(r[k])) and r["game"] == g and r["algo" if "algo" in r else "rule"] == K.RULE and r["estimator"] == K.TABLES[a] for a in K.TABLES for r in rows(K.raw(g, a).read_text(encoding="utf-8")) for k in ("nash_conv", "nash_conv_last")))
        past.append((min(x[2] - target(g) for x in every), max(x[2] - target(g) for x in every)))
        nodes["one-plain"] += [n / s for _, s, n in one]
        nodes["every-even"] += [n / s for _, s, n in every]
        print(f"  {g}: one path {target(g):,} nodes after 2 million traversals; every move {min(x[1] for x in every):,} to {max(x[1] for x in every):,} traversals, {past[-1][0]} to {past[-1][1]} nodes past that")
    say("the tables' rows", all(whole) and min(a for a, _ in past) >= 0, f"in {sum(whole)} of {len(whole)} games four seeds that differ, finite, one path read after exactly 2 and 4 million traversals, every move at or past its nodes; nodes a traversal: "
        + ", ".join(f"{a} {min(x):.2f} to {max(x):.2f}" for a, x in nodes.items()))
    g, bare = K.fresh()[0], lambda text: [{k: v for k, v in r.items() if k not in ("run_id", "seconds")} for r in rows(text) if r["seed"] == "1"]      # noqa: E731
    for a, unit, aim in (("one-plain", "--steps", K.READ[:1]), ("every-even", "--touches", (target(g),))):
        text, _ = lab(f"tables again {a}", 2, *words(g, a, unit, aim, "1"))
        kept = [r for r in bare(K.raw(g, a).read_text(encoding="utf-8")) if a != "one-plain" or r["steps"] == str(K.READ[0])]
        say(f"{a} again", len(kept) == 1 and bare(text) == kept, f"seed 1 of the first game alone{', in a run that ends at 2 million,' if a == 'one-plain' else ''} gives the same row but for run_id and seconds")
    return all(ok)


def check():
    return R.check()


def status():
    print(f"{sum(map(R.there, K.parts()))} of {len(K.parts())} parts, {sum(K.raw(g, a).exists() for g in K.fresh() for a in K.TABLES)} of {len(K.TABLES) * K.WANTED} tables there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, run=run, tables=tables, check=check, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] != "pin":
        assert (BIN / "sha256.txt").exists(), "pin comes first"
    elif K.HOME.exists() and not (BIN / "t93_core.py").exists():
        sys.exit(f"{K.HOME} is there already and isn't ours: stop and tell the coordinator")
    else:
        K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
