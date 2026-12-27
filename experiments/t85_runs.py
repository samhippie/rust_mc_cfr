"""Topic 85, "Thin practice or the kind of game?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t85_runs.py pin      makes t85 (refused if someone else's is there); t85/bin: F14's trainer files and t87_core.py, t87_learn.py as they are, t85_core.py and t85_learn.py, with their hashes. Refused once a part is there
    python experiments/t85_runs.py games    the eight fresh games (t85_games.py) -> chosen.csv, games.csv, games, exact
    python experiments/t85_runs.py tests    settings, a stored KS part of F14 again to pass 100, touch:0 against touch:1 on the first signal and the first Leduc game -> tests/tested.json
    python experiments/t85_runs.py time     40 passes of the first part of each kind, and the price of everything -> price.json
    python experiments/t85_runs.py run      all 44 parts in the plan's order; after each the price is worked out again. Refuses unless the tests hold and the price fits; stops if everything would pass MOST
    python experiments/t85_runs.py check    every part: files, settings, kept passes, games played, finite, last weights
    python experiments/t85_runs.py status

Plan and parts: t85_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, t85/STOP looked for before each piece,
core-seconds of everything started in t85/cpu.jsonl. No error of a run is printed anywhere.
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
import t85_core as K
from t64_core import KEPT, PASSES, SEEDS

MOST = 4_320                                                                # core-seconds, games and tests included
M.BUDGET["t85"], M.CORE, M.LOCK = MOST, K.CORE, K.C.LOCK
M.use("t85")
assert M.HOME == K.HOME and M.LOCK.name == "lock20" and M.CORE == 20
HERE, BIN, PARTS, TESTED, PRICE = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json", K.HOME / "price.json"
F14, T64 = K.Q.F14, K.Q.OLDER
FROM = {**{n: F14 / "bin" for n in ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py", "t64_core.py", "t64_learn.py", "b11_f14_core.py", "b11_f14_learn.py")}, **{n: K.T87 / "bin" for n in ("t87_core.py", "t87_learn.py")}}
OURS = ("t85_core.py", "t85_learn.py")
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
    """t85_learn.py under the lock -> what it printed, its core-seconds"""
    pinned()
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "t85_learn.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return p, used


def games():
    import t85_games as G
    if not K.CHOSEN.exists():
        G.choose()
    assert M.HOME == K.HOME
    M.turns([g for g in K.fresh() if not K.exact_file(g).with_suffix(".json").exists()], G.make, 14)
    for g in K.fresh():
        if not K.exact_file(g).exists():
            call(f"exact {K.file_of(g)}", 8, "exact", K.exact_file(g).with_suffix(""), K.game_file(g))
    with M.lock(20):
        G.check()


# ---------------------------------------------------------------- tests


def settings():
    """Before a run: our words against the hand-written list as earlier topics' parts wrote their settings down (same trainer; topic 64's had no `turned` and `brake` yet), and between our own parts"""
    def stored(path, arm, games, touch, words):
        old, want = read(path), K.plan(arm, games, touch)
        return {"turned": 0.0, "brake": 0.0} | old["settings"] == want and old["passes"] == PASSES and (old["variant"] == words)
    ok = {}
    for b in K.BETS:
        u = b.replace("-", "_")
        ok[f"S many {b}"] = stored(T64 / f"parts/thick-{u}-net-0p1.json" if b in K.Q.OLD else K.T87 / f"parts/many-{u}-S.json", "S", 50_000, 0, K.text("S", 50_000, 0))
        ok[f"S few {b}"] = stored(K.T87 / f"parts/few-{u}-S.json", "S", 2_000, 1, K.text("S", 2_000, 1))
        ok[f"KS thin {b}"] = stored(F14 / f"parts/thin-{u}-KS.json", "KS", 2_000, 1, K.text("KS", 2_000, 1))
    a, b = K.plan("S", 1, 0), K.plan("KS", 1, 0)
    apart = {k: (a[k], b[k]) for k in a if a[k] != b[k]} == dict(rate=(0.001, 0.003), clip=(0.2, 0.0), brake=(0.0, 4.0))
    kinds = sorted({(x["kind"], x["games"], x["touch"], x["arm"]) for x in K.parts()})
    print(f"{'ok  ' if all(ok.values()) and apart else 'FAIL'} settings: {sum(ok.values())} of {len(ok)} stored parts (S with 5 ranks at 50,000 and 2,000 games, KS with 20 ranks) have our words and the hand-written list, all {len(a)} settings; "
          f"S and KS differ in rate, clip and brake alone; kinds, games, touch: {', '.join(f'{k} {n} {t}' for k, n, t, _ in kinds)}", flush=True)
    return all(ok.values()) and apart


def tests():
    ok, log = [settings()], []
    first = [next(g for g in K.fresh() if K.family_of(g) == f) for f in K.THIN]
    jobs = [("again", 20, (K.HOME / "tests/again", T64 / "games/thin_1_2.json", T64 / "exact/thin_1_2.pt", K.text("KS", 2_000, 1), 100, F14 / "parts/thin-1_2-KS"))]
    jobs += [("touch", 40, (K.game_file(g), K.exact_file(g), 10, K.text(a, K.THICK, 1))) for g in first for a in K.ARMS]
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


def train(x, seconds, folder=PARTS, passes=PASSES):
    folder.mkdir(exist_ok=True)
    return call(f"{folder.name}/{x['name']}", seconds, "train", folder / x["name"], K.game_file(x["game"]), K.exact_file(x["game"]), ",".join(map(str, SEEDS)), passes, K.text(x["arm"], x["games"], x["touch"]))[1]


def noted(folder):
    """What parts or timings took, from cpu.jsonl"""
    rows = [json.loads(y) for y in (K.HOME / "cpu.jsonl").read_text().splitlines()]
    return {y["what"].split("/")[1]: y["cpu"] for y in rows if y["what"].startswith(folder.name + "/")}


def forecast():
    """Everything together, in core-seconds: spent, and for every part still to do the mean of its kind's finished parts, or else what the timing says; 15 for `check`"""
    took, price, todo = noted(PARTS), read(PRICE)["price"], [x for x in K.parts() if not there(x)]
    done = {}
    for x in K.parts():
        if there(x):
            done.setdefault(x["kind"], []).append(took[x["name"]])
    each = {k: sum(done[k]) / len(done[k]) if k in done else p for k, p in price.items()}
    return M.spent() + M.JOB.seconds() - M.JOB.noted + sum(each[x["kind"]] for x in todo) + 15, each, todo


def time_():
    folder, price = K.HOME / f"timing-{SHORT}", {}
    for x in {x["kind"]: x for x in reversed(K.parts())}.values():          # the first part of each kind
        if not there(x, folder):
            train(x, 10, folder, SHORT)
        whole = noted(folder)[x["name"]]
        passes = 2 * float((folder / f"{x['name']}.csv").read_text().splitlines()[-1].rsplit(",", 1)[1])      # the last column alone: core-seconds of the training, a run
        price[x["kind"]] = whole - passes + passes * PASSES / SHORT
    save(PRICE, dict(price=price))
    total, _, todo = forecast()
    print("core-seconds a part: " + ", ".join(f"{k} {p:.0f}" for k, p in sorted(price.items())))
    print(f"{len(todo)} parts to do; everything together {total:.0f} of {MOST}, {total / 3600:.2f} core-hours: {'OVER, stop and tell' if total > MOST else 'go on'}", flush=True)
    return total <= MOST


def run():
    t = read(TESTED)
    assert t["ok"] and t["bin"] == pinned() and t["chosen"] == M.sha(K.CHOSEN), "the tests come first"
    total, each, todo = forecast()
    print(f"{len(todo)} parts to do, {total:.0f} core-seconds with everything", flush=True)
    for x in todo:
        if total > MOST:
            print(f"STOP: everything together would take {total:.0f} core-seconds, over {MOST}", flush=True)
            return False
        begun = time.time()
        used = train(x, each[x["kind"]])
        total, each, _ = forecast()
        print(f"  {time.strftime('%H:%M:%S')} {x['name']}: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} so far, {total:.0f} with everything", flush=True)
    print(f"all {len(K.parts())} parts are there")


def check():
    ok, pairs = [], []
    for x in filter(there, K.parts()):
        n, m, g = x["name"], read(PARTS / f"{x['name']}.json"), read(K.game_file(x["game"]))
        NI, A = len(g["player"]), g["actions"]
        same = m["settings"] == K.plan(x["arm"], x["games"], x["touch"]) and m["passes"] == PASSES and m["game"] == K.game_file(x["game"]).stem and (m["infosets"], m["actions"]) == (NI, A)
        kept = m["index"] == [[who, s, t] for who in ("net", "avg") for t in KEPT if who == "net" or t >= 200 for s in SEEDS]
        sizes = (PARTS / f"{n}.f64").stat().st_size == 8 * NI * A * len(m["index"]) and (PARTS / f"{n}.pt").exists()
        seen = array.array("q", (PARTS / f"{n}-seen.i64").read_bytes())
        first = [i for i in range(NI) if g["player"][i] == 0 and g["before"][i] < 0]      # player 1 begins every game, once
        played = len(seen) == len(KEPT) * len(SEEDS) * NI and all(sum(seen[(a * len(SEEDS) + r) * NI + i] for i in first) == x["games"] * t for a, t in enumerate(KEPT) for r in range(len(SEEDS)))
        ok.append(same and kept and sizes and played)
        pairs += [PARTS / n, K.game_file(x["game"])]
        if not ok[-1]:
            print(f"FAIL {n}: settings {same}, kept {kept}, sizes {sizes}, games {played}")
    print(f"{sum(ok)} of {len(K.parts())} parts are there and whole: settings one by one as in the hand-written list, policies kept at {len(KEPT)} passes, player 1's first places visited once a game", flush=True)
    p, _ = call("check", 20, "check", *pairs, may_fail=True)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
    return all(ok) and len(ok) == len(K.parts()) and p.returncode == 0


def status():
    print(f"{sum(map(there, K.parts()))} of {len(K.parts())} parts there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, time=time_, run=run, check=check, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] != "pin":
        assert (BIN / "sha256.txt").exists(), "pin comes first"
    elif K.HOME.exists() and not (BIN / "t85_core.py").exists():
        sys.exit(f"{K.HOME} is there already and isn't ours: stop and tell the coordinator")
    else:
        K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
