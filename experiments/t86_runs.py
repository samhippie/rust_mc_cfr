"""Topic 86, "Pull times hold: are they one dial?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t86_runs.py pin      makes t86 (refused if someone else's is there); t86/bin: F14's trainer files and t87_core.py, t87_learn.py as they are, t86_core.py and t86_learn.py, with their hashes. Refused once a part is there
    python experiments/t86_runs.py games    the eight fresh games (t86_games.py) -> chosen.csv, games.csv, parts.csv, games, exact
    python experiments/t86_runs.py tests    a stored part of F14 again to pass 100, every arm's settings, `every`, `share` and the pull by the trainer's own numbers, touch:0 against touch:1 -> tests/tested.json
    python experiments/t86_runs.py time     40 passes of the first part of each family, and the price of everything -> price.json
    python experiments/t86_runs.py run      all 36 parts in their order; after each the price is worked out again. Refuses unless the tests hold and the price fits; stops if a run takes over LONG or everything would pass MOST
    python experiments/t86_runs.py check    every part: files, settings, kept passes, games played, finite, last weights; E and B the same to pass 100
    python experiments/t86_runs.py status

Plan and parts: t86_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, t86/STOP looked for before each piece,
core-seconds of everything started in t86/cpu.jsonl. No error of a run is printed anywhere.
"""

import array
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import t86_core as K

MOST, LONG = 4_140, 55                                                      # core-seconds: everything, games and tests included; one run, half a part
M.BUDGET["t86"], M.CORE, M.LOCK = MOST, K.CORE, K.C.LOCK
M.use("t86")
assert M.HOME == K.HOME and M.LOCK.name == "lock22" and M.CORE == 22
HERE, BIN, PARTS, TESTED, PRICE = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json", K.HOME / "price.json"
FROM = {**{n: K.F14 / "bin" for n in ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py", "t64_core.py", "t64_learn.py", "b11_f14_core.py", "b11_f14_learn.py")},
        **{n: K.C.DATA / "t87/bin" for n in ("t87_core.py", "t87_learn.py")}}
OURS = ("t86_core.py", "t86_learn.py")
SHORT = 40                                                                  # passes of a timing


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def hashes(path):
    return dict(reversed(x.split("  ")) for x in path.read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, F14's and topic 87's are still theirs, and ours are what stands in experiments"""
    now = hashes(BIN / "sha256.txt")
    assert set(now) == {*FROM, *OURS} and all(M.sha(BIN / n) == h for n, h in now.items())
    assert all(now[n] == hashes(d / "sha256.txt")[n] for n, d in FROM.items()) and all(now[n] == M.sha(HERE / n) for n in OURS)
    return now


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(exist_ok=True)
    for n, d in FROM.items():
        shutil.copyfile(d / n, BIN / n)
    for n in OURS:
        shutil.copyfile(HERE / n, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted((*FROM, *OURS))))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, *args, may_fail=False):
    """t86_learn.py under the lock -> what it printed, its core-seconds"""
    pinned()
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "t86_learn.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return p, used


def games():
    import t86_games as G
    for b in K.BETS:
        G.poker(b)
    if not K.CHOSEN.exists():
        G.choose()
    assert M.HOME == K.HOME and M.CORE == 22 and M.LOCK.name == "lock22"
    M.turns([g for g in K.fresh() if not K.exact_file(g).with_suffix(".json").exists()], G.make, 14)
    for g in K.order():
        if not K.exact_file(g).exists():
            call(f"exact {K.file_of(g)}", 8, "exact", K.exact_file(g).with_suffix(""), K.game_file(g))
    with M.lock(40):
        G.check()


# ---------------------------------------------------------------- tests


def tests():
    ok, log, t64 = [], [], K.C.DATA / "t64"
    first = {f: next(g for g in K.order() if K.family_of(g) == f) for f in K.FAMILIES}
    r = K.F14 / "parts/thin-1_4-R"
    jobs = [("again", 20, (K.HOME / "tests/again", K.F14 / "games/thin_1_4.json", K.F14 / "exact/thin_1_4.pt", read(r.with_name(r.name + ".json"))["variant"], 100, r)),
            ("settings", 5, ()),
            ("hold", 90, (t64 / "games/thick_1_2.json", t64 / "exact/thick_1_2.pt", 410))]
    jobs += [("touch", 15, (K.game_file(first[f]), K.exact_file(first[f]), 10, a)) for f in ("signal", "dice") for a in ("A", "B2")]
    for what, seconds, args in jobs:
        p, used = call(f"tests {what}", seconds, what, *args, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
        ok.append(p.returncode == 0)
    save(TESTED, dict(ok=all(ok), bin=pinned(), chosen=M.sha(K.CHOSEN), log=log))
    print("tests: " + ("all hold" if all(ok) else "FAIL"))
    return all(ok)


# ---------------------------------------------------------------- price and runs


def there(x, folder=PARTS):
    return (folder / f"{x['name']}.csv").exists()


def train(x, seconds, folder=PARTS, passes=K.PASSES):
    folder.mkdir(exist_ok=True)
    return call(f"{folder.name}/{x['name']}", seconds, "train", folder / x["name"], K.game_file(x["game"]), K.exact_file(x["game"]), ",".join(map(str, x["seeds"])), passes, K.text(x["arm"]))[1]


def noted(folder):
    """What parts or timings took, from cpu.jsonl"""
    rows = [json.loads(y) for y in (K.HOME / "cpu.jsonl").read_text().splitlines()]
    return {y["what"].split("/")[1]: y["cpu"] for y in rows if y["what"].startswith(folder.name + "/")}


def forecast():
    """Everything together, in core-seconds: spent, and for every part still to do the mean of its family's finished parts, or else what the timing says; 25 for `check`"""
    took, price, todo = noted(PARTS), read(PRICE)["price"], [x for x in K.parts() if not there(x)]
    done = {}
    for x in K.parts():
        if there(x):
            done.setdefault(x["family"], []).append(took[x["name"]])
    each = {k: sum(done[k]) / len(done[k]) if k in done else p for k, p in price.items()}
    return M.spent() + M.JOB.seconds() - M.JOB.noted + sum(each[x["family"]] for x in todo) + 25, each, todo


def fits(total, each):
    """Says so if the coordinator has to be told first"""
    long = {k: x for k, x in each.items() if x / 2 > LONG}
    if long or total > MOST:
        print(f"STOP and tell: everything {total:.0f} of {MOST} core-seconds; families with runs over {LONG}: {long or 'none'}", flush=True)
    return not long and total <= MOST


def time_():
    folder, price = K.HOME / f"timing-{SHORT}", {}
    for x in {x["family"]: x for x in reversed(K.parts())}.values():        # the first part of each family
        if not there(x, folder):
            train(x, 10, folder, SHORT)
        whole = noted(folder)[x["name"]]
        passes = 2 * float((folder / f"{x['name']}.csv").read_text().splitlines()[-1].rsplit(",", 1)[1])      # the last column alone: core-seconds of the training, a run
        price[x["family"]] = whole - passes + passes * K.PASSES / SHORT
    save(PRICE, dict(price=price))
    total, _, todo = forecast()
    print("core-seconds a part (two runs side by side): " + ", ".join(f"{k} {p:.0f}" for k, p in price.items()))
    print(f"{len(todo)} parts to do; everything together {total:.0f} of {MOST}, {total / 3600:.2f} core-hours", flush=True)
    return fits(total, price)


def run():
    t = read(TESTED)
    assert t["ok"] and t["bin"] == pinned() and t["chosen"] == M.sha(K.CHOSEN), "the tests come first"
    total, each, todo = forecast()
    print(f"{len(todo)} parts to do, {total:.0f} core-seconds with everything", flush=True)
    for x in todo:
        if not fits(total, each):
            return False
        begun = time.time()
        used = train(x, each[x["family"]])
        total, each, _ = forecast()
        print(f"  {time.strftime('%H:%M:%S')} {x['name']}: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} so far, {total:.0f} with everything", flush=True)
    print(f"all {len(K.parts())} parts are there")


def check():
    ok, pairs, first100 = [], [], {}
    for x in filter(there, K.parts()):
        n, m, g, S = x["name"], read(PARTS / f"{x['name']}.json"), read(K.game_file(x["game"])), x["seeds"]
        NI, A = len(g["player"]), g["actions"]
        same = m["settings"] == K.plan(x["arm"]) and m["passes"] == 1000 and m["game"] == K.game_file(x["game"]).stem and (m["infosets"], m["actions"]) == (NI, A)
        kept = m["index"] == [[who, s, t] for who in ("net", "avg") for t in (100, 200, 300, 400, 500, 600, 700, 800, 900, 920, 960, 980, 1000) if who == "net" or t >= 200 for s in S]
        sizes = (PARTS / f"{n}.f64").stat().st_size == 8 * NI * A * len(m["index"]) and (PARTS / f"{n}.pt").exists()
        seen = array.array("q", (PARTS / f"{n}-seen.i64").read_bytes())
        first = [i for i in range(NI) if g["player"][i] == 0 and g["before"][i] < 0]      # player 1 begins every game, once
        played = len(seen) == 13 * 2 * NI and all(sum(seen[(a * 2 + r) * NI + i] for i in first) == 2_000 * t for a, t in enumerate(K.KEPT) for r in (0, 1))
        ok.append(same and kept and sizes and played)
        pairs += [PARTS / n, K.game_file(x["game"])]
        with open(PARTS / f"{n}.f64", "rb") as f:                           # the policies after passes 100 and 200, both seeds
            first100[x["game"], x["arm"], S] = [f.read(16 * NI * A) for _ in range(2)]
        if not ok[-1]:
            print(f"FAIL {n}: settings {same}, kept {kept}, sizes {sizes}, games {played}")
    print(f"{sum(ok)} of {len(K.parts())} parts are there and whole: settings one by one as in the hand-written list, latest and averaged policies kept at the 13 passes, player 1's first places visited once a game", flush=True)
    pair = [(first100[g, "E", (1, 2)], first100[g, "B", (1, 2)]) for g in K.order() if (g, "E", (1, 2)) in first100 and (g, "B", (1, 2)) in first100]
    alike = sum(a[0] == b[0] and a[1] != b[1] for a, b in pair)
    print(f"{'ok  ' if alike == len(pair) else 'FAIL'} E and B differ in `every` alone: in {alike} of {len(pair)} games their policies are bit for bit the same after pass 100 and no longer after pass 200", flush=True)
    p, _ = call("check", 25, "check", *pairs, may_fail=True)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
    return all(ok) and len(ok) == len(K.parts()) and alike == len(pair) and p.returncode == 0


def status():
    print(f"{sum(map(there, K.parts()))} of {len(K.parts())} parts there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, time=time_, run=run, check=check, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] != "pin":
        assert (BIN / "sha256.txt").exists(), "pin comes first"
    elif K.HOME.exists() and not (BIN / "t86_core.py").exists():
        sys.exit(f"{K.HOME} is there already and isn't ours: stop and tell the coordinator")
    else:
        K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
