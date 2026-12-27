"""Follow-up F14 of batch 11, "Which remedy survives thin practice?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b11_f14_runs.py pin      b11-f14/bin: topic 64's trainer files as they are, b11_f14_trainer.py as t45_learn.py, and the scripts that call it, with their hashes. Refused once something was trained with them
    python experiments/b11_f14_runs.py tests    a stored thin run given again to the last bit, then b11_f14_tests.py section by section -> tests/tested.json
    python experiments/b11_f14_runs.py games    the fresh bet sizes: files, checks, unsettled or not, exact play (t64_games.py's functions) -> fresh.json, games.csv
    python experiments/b11_f14_runs.py time     60 passes of each new arm on 1-2, and the price of everything
    python experiments/b11_f14_runs.py look     R, RS, K and KS on 1-2, and whether training breaks. Prints only that word for each; the numbers go to look.json
    python experiments/b11_f14_runs.py run      all other parts, each with its scores. Refuses unless tests, price and look allow it
    python experiments/b11_f14_runs.py finite   whether any part has a number that isn't finite
    python experiments/b11_f14_runs.py status

Plan and arms: b11_f14_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, b11-f14/STOP looked for before each piece,
core-seconds of everything started in b11-f14/cpu.jsonl. No error of a run that counts is printed anywhere.

BREAKS (fixed before the first run): a number that isn't finite, or topic 64's stage error (latest weights, mean of passes 960, 980 and 1,000, then the geometric mean of the two seeds) over twice that of the stored P on the same bet size.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import b11_f14_core as K
from t64_core import KEPT, PASSES, SEEDS, STAGE

ASK, MOST = 4_320, 4_680                                                    # core-seconds: over the first the coordinator is told before the runs start, the second ends everything
M.BUDGET["b11-f14"] = MOST
M.use("b11-f14")
assert M.HOME == K.HOME
HERE, BIN, TESTS = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "tests"
PINNED = {"t29_learn.py": K.OLDER / "bin/t29_learn.py", "t46_learn.py": K.OLDER / "bin/t46_learn.py", "t51_learn.py": K.OLDER / "bin/t51_learn.py", "t45_learn.py": HERE / "b11_f14_trainer.py",
          **{n: HERE / n for n in ("t64_core.py", "t64_learn.py", "b11_f14_core.py", "b11_f14_learn.py")}}
PARTS, SCORES = K.HOME / "parts", K.HOME / "scores"
PART = 75                                                                   # core-seconds, on the high side, until `time` has measured


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def pinned():
    """The pinned files are what sha256.txt says, and topic 64's are still topic 64's"""
    now = dict(reversed(x.split("  ")) for x in (BIN / "sha256.txt").read_text().splitlines())
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items())
    old = dict(reversed(x.split("  ")) for x in (K.OLDER / "bin/sha256.txt").read_text().splitlines())
    assert all(now[n] == old[n] for n in ("t29_learn.py", "t46_learn.py", "t51_learn.py"))
    return now


def call(what, seconds, script, *args, may_fail=False):
    """One program with PyTorch under the lock -> what it printed, its core-seconds"""
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return (p, used) if may_fail else (p.stdout, used)


def train(bet, arm, folder="parts", passes=PASSES):
    """One part, and its scores if it has kept policies"""
    n = K.name(bet, arm)
    stem, short = K.HOME / folder / n, passes < KEPT[0]
    out = (SCORES if folder == "parts" else K.HOME / f"{folder}-scores") / f"{n}.csv"
    done = stem.with_name(n + ".csv") if short else out
    if done.exists():
        return stem
    pinned()
    for f in (stem, out):
        f.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = call(f"{folder}/{n}, {passes} passes", 15 if short else PART, BIN / "b11_f14_learn.py", "train" if short else "part", stem, K.game(bet), K.exact(bet), ",".join(map(str, SEEDS)), passes, K.text(arm), *([] if short else [out]))
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{n}, {passes} passes: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return stem


def pin():
    if any((K.HOME / x).exists() for x in ("parts", "tests", "timing-60")):
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for n, source in PINNED.items():
        shutil.copyfile(source, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(PINNED)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


# ---------------------------------------------------------------- tests


def again():
    """S on 1-2 once more, the way of the parts that count, against topic 64's stored files"""
    a, n = train("1-2", "S", "tests"), K.older("1-2", "S")
    b = K.OLDER / "parts" / n
    same = {e: open(f"{a}{e}", "rb").read() == open(f"{b}{e}", "rb").read() for e in (".f64", "-seen.i64")}
    lines = [[x.rsplit(",", 1)[0] for x in open(f"{f}.csv").read().splitlines()] for f in (a, b)]      # without the last column, the time it took
    scores = [open(f).read() for f in (K.HOME / f"tests-scores/{a.name}.csv", K.OLDER / f"scores/{n}.csv")]
    index = [read(f.with_name(f.name + ".json"))["index"] for f in (a, b)]
    ok = all(same.values()) and lines[0] == lines[1] and scores[0] == scores[1] and index[0] == index[1]
    print(f"{'ok  ' if ok else 'FAIL'} t64/parts/{n} again, both seeds, 1,000 passes: {len(index[0])} kept policies {'bit for bit' if same['.f64'] else 'NOT the same'}, visits {'the same' if same['-seen.i64'] else 'NOT the same'}, "
          f"{len(lines[0]) - 1} readings {'the same' if lines[0] == lines[1] else 'NOT the same'}, {len(scores[0].splitlines()) - 1} scores {'the same' if scores[0] == scores[1] else 'NOT the same'} letter by letter", flush=True)
    return ok


def tests():
    ok, log = [again()], []
    for section, seconds in ((("settings",), 5), (("cards", "F"), 20), (("cards", "K"), 20), (("touch", "F"), 30), (("touch", "K"), 30), (("loss", "F"), 20), (("loss", "K"), 20)):
        p, used = call("tests " + " ".join(section), seconds, HERE / "b11_f14_tests.py", *section, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        print(log[-1] + f"   [{used:.0f} core-seconds]", flush=True)
        ok.append(p.returncode == 0)
    save(TESTS / "tested.json", dict(ok=all(ok), bin=pinned(), tests=M.sha(HERE / "b11_f14_tests.py"), log=log))
    print("tests: " + ("all hold" if all(ok) else "FAIL"))
    return all(ok)


# ---------------------------------------------------------------- the fresh bet sizes


def games():
    """t64_games.py's own functions, with HOME in b11-f14: the file, every check, plain CFR's last strategy after 5,000 passes, and exact play for those that are kept"""
    import pandas as pd
    import t64_games as G
    from t64_core import exact_of
    chosen, rows = [], []
    for bet in K.LIST:
        if len(chosen) == K.FRESH:
            break
        kept = K.HOME / "looked" / f"thin_{bet.replace('-', '_')}.json"
        if not kept.exists():
            with M.lock(30):
                G.write("thin", bet)
                r = G.check("thin", bet)
                r["cfr_last"] = G.last_error("thin", bet)
                r["unsettled"] = r["cfr_last"] > 1e-12
                save(kept, r)
        r = read(kept)
        rows.append(r)
        if not r["unsettled"]:
            print(f"  {bet} is settled ({r['cfr_last']:.1e}) and left out", flush=True)
            continue
        if not exact_of("thin", bet).with_suffix(".json").exists():
            with M.lock(40):
                G.solve("thin", bet)
        if not K.exact(bet).exists():
            pinned()
            call(f"exact {bet}", 8, BIN / "b11_f14_learn.py", "exact", exact_of("thin", bet), K.game(bet))
        r |= dict(exact_error=read(exact_of("thin", bet).with_suffix(".json"))["file"])
        chosen.append(bet)
    assert len(chosen) == K.FRESH, "too few unsettled bet sizes"
    save(K.HOME / "fresh.json", chosen)
    pd.DataFrame(rows).to_csv(K.HOME / "games.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def parts():
    """The look first, then the old bet sizes, then the fresh ones"""
    fresh = read(K.HOME / "fresh.json")
    look = [(K.LOOK, a) for a in K.NEW]
    return look + [x for x in [(b, a) for b in K.OLD for a in K.PULL if a not in ("P", "S")] + [(b, a) for b in fresh for a in K.PULL] if x not in look]


def missing():
    return [x for x in parts() if not (SCORES / f"{K.name(*x)}.csv").exists()]


# ---------------------------------------------------------------- price, look, run


def time_():
    each = {}
    whole = next(json.loads(x)["cpu"] for x in (K.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(x)["what"] == f"tests/{K.name('1-2', 'S')}, {PASSES} passes")
    for arm in ("S", "F", *K.NEW):
        n = K.name(K.LOOK, arm)
        train(K.LOOK, arm, "timing-60", 60)
        last = (K.HOME / "timing-60" / f"{n}.csv").read_text().splitlines()[-1]
        each[arm] = 2 * float(last.rsplit(",", 1)[1]) / 60                  # the last column: the training's core-seconds a run
    price = {a: whole + (PASSES * (each[a] - each["S"])) for a in each}     # the whole part S from the first test, with its scores, and what the arm's passes cost more or less
    price["P"] = price["S"]
    todo = missing()
    total = sum(price[a] for _, a in todo)
    everything = M.spent() + M.JOB.seconds() - M.JOB.noted + total
    save(K.HOME / "price.json", dict(price=price, everything=everything, parts=len(todo)))
    print("milliseconds a pass, two runs side by side: " + ", ".join(f"{a} {1000 * x:.0f}" for a, x in each.items()))
    print("core-seconds a part with its scores: " + ", ".join(f"{a} {x:.0f}" for a, x in price.items()))
    print(f"{len(todo)} parts: {total:.0f} core-seconds; with what is spent {everything:.0f}, {everything / 3600:.2f} core-hours. To be told from {ASK}, hard stop at {MOST}: {'OVER, stop and tell' if everything > ASK else 'go on'}")
    return everything <= ASK


def ready():
    t = read(TESTS / "tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["tests"] == M.sha(HERE / "b11_f14_tests.py"), "the tests come first"
    assert read(K.HOME / "price.json")["everything"] <= ASK, "over the limit: the coordinator has to be told"


def stage(path):
    """Topic 64's stage error of a part from its scores -> {seed: mean of the three passes}"""
    rows = [r for r in M.rows_of(path) if r["who"] == "net" and int(r["t"]) in STAGE]
    assert len(rows) == 2 * len(STAGE)
    return {s: math.fsum(float(r["error"]) for r in rows if int(r["seed"]) == s) / len(STAGE) for s in SEEDS}


def finite(names):
    said, _ = call("finite", 5 + len(names), BIN / "b11_f14_learn.py", "finite", *(PARTS / n for n in names))
    return said.splitlines()[0]


def look():
    ready()
    level = lambda x: math.exp(sum(map(math.log, x.values())) / len(x))     # noqa: E731
    p, words = stage(K.OLDER / "scores" / f"{K.older(K.LOOK, 'P')}.csv"), {}
    for arm in K.NEW:
        n = K.name(K.LOOK, arm)
        train(K.LOOK, arm)
        good = finite([n]).startswith("not finite: 0 of 1")
        x = stage(SCORES / f"{n}.csv")
        ok = good and all(map(math.isfinite, x.values())) and level(x) <= 2 * level(p)
        words[arm] = dict(word="holds" if ok else "breaks", finite=good, stage=x, stored_p=p)
        print(f"{arm}: {words[arm]['word']}", flush=True)
    save(K.HOME / "look.json", words)
    return all(w["word"] == "holds" for w in words.values())


def run():
    ready()
    words = read(K.HOME / "look.json")
    assert set(words) == set(K.NEW) and all(w["word"] == "holds" for w in words.values()), "the look comes first, and all four have to hold"
    todo = missing()
    print(f"{len(todo)} parts to do", flush=True)
    for x in todo:
        train(*x)
    print(f"all {len(parts())} parts are there")


def status():
    done = [x for x in parts() if (SCORES / f"{K.name(*x)}.csv").exists()]
    print(f"{len(done)} of {len(parts())} parts there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, tests=tests, games=games, time=time_, look=look, run=run, status=status, finite=lambda: print(finite([K.name(*x) for x in parts()])))
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
