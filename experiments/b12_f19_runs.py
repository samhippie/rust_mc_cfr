"""Follow-up F19 of batch 12, "What keeps thin cards from going bad?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b12_f19_runs.py pin      makes b12-f19 (refused if someone else's is there); bin: F14's trainer files, topic 87's and 85's scripts as they are, b12_f19_core.py and b12_f19_learn.py, with their hashes. Refused once a part is there
    python experiments/b12_f19_runs.py games    the eight fresh games (b12_f19_games.py) -> chosen.csv, games.csv, games, exact
    python experiments/b12_f19_runs.py tests    topic 85's thin-S and thin-KS on signal 81978 again to pass 100; settings; clip and brake both act in RSB -> tests/tested.json
    python experiments/b12_f19_runs.py run      all 32 parts in the plan's order. Refuses unless the tests hold and all 16 parts of F17 are there; after each part the price of everything is worked out, and at MOST it stops
    python experiments/b12_f19_runs.py check    every part: files, settings, kept passes, games played, finite, last weights
    python experiments/b12_f19_runs.py status

Plan and parts: b12_f19_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, b12-f19/STOP looked for before each piece,
core-seconds of everything started in b12-f19/cpu.jsonl. No error of a run is printed anywhere.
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
import b12_f19_core as K
from t64_core import KEPT, PASSES, SEEDS

T, MOST = K.T, 1_700                                                        # core-seconds, games and tests included; there everything stops and the coordinator is told
M.BUDGET["b12-f19"], M.CORE, M.LOCK = MOST, K.CORE, T.C.LOCK
M.use("b12-f19")
assert M.HOME == K.HOME == T.HOME and M.LOCK.name == "lock22" and M.CORE == 22
HERE, BIN, PARTS, TESTED = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json"
FROM = {**{n: K.F14 / "bin" for n in ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py", "t64_core.py", "t64_learn.py", "b11_f14_core.py", "b11_f14_learn.py")}, **{n: K.T85 / "bin" for n in ("t87_core.py", "t87_learn.py", "t85_core.py", "t85_learn.py")}}
OURS = ("b12_f19_core.py", "b12_f19_learn.py")
PRICE = {"signal-S": 45, "signal-RS": 45, "signal-KS": 48, "signal-RSB": 50, "leduc-S": 34, "leduc-RS": 34, "leduc-KS": 37, "leduc-RSB": 38}      # core-seconds a part until one of its kind is there: topic 85's, and guesses from them


def read(path):
    return json.loads(path.read_text())


def hashes(folder):
    return dict(reversed(x.split("  ")) for x in (folder / "sha256.txt").read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, F14's and topic 85's are still theirs, and ours are what stands in experiments"""
    now = hashes(BIN)
    assert set(now) == {*FROM, *OURS} and all(M.sha(BIN / n) == h for n, h in now.items())
    assert all(now[n] == hashes(d)[n] for n, d in FROM.items()) and all(now[n] == M.sha(HERE / n) for n in OURS)
    return now


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(exist_ok=True)
    for n, d in (FROM | dict.fromkeys(OURS, HERE)).items():
        shutil.copyfile(d / n, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted((*FROM, *OURS))))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, *args, may_fail=False):
    """b12_f19_learn.py under the lock -> what it printed, its core-seconds"""
    pinned()
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "b12_f19_learn.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return p, used


def games():
    import b12_f19_games as G
    if not T.CHOSEN.exists():
        G.choose()
    M.turns([g for g in T.fresh() if not T.exact_file(g).with_suffix(".json").exists()], G.G.make, 14)
    for g in T.fresh():
        if not T.exact_file(g).exists():
            call(f"exact {T.file_of(g)}", 8, "exact", T.exact_file(g).with_suffix(""), T.game_file(g))
    with M.lock(25):
        G.G.check()
    assert {p.name for p in (K.HOME / "games").iterdir()} == {T.game_file(g).name for g in T.fresh()}


def tests():
    old = lambda bet, end, folder: K.T85 / folder / f"{bet}{end}"           # noqa: E731
    signal, leduc = "signal_seed_81978_ranks_5_cap_3_suits_1_rounds_2_independent_0", "leduc_bets_2_4_noise_0.1_93043"      # topic 85's, used ones
    jobs = [("again", 12, (K.HOME / "tests/again", old(signal, ".json", "games"), old(signal, ".pt", "exact"), K.text(a, 2_000), 100, old(signal, f"-thin-{a}", "parts"))) for a in ("S", "KS")]
    jobs += [("settings", 4, ())]
    jobs += [("both", 12, (old(g, ".json", "games"), old(g, ".pt", "exact"), "5,20,100", K.text(a, n))) for g, n in ((signal, 2_000), (leduc, 400)) for a in ("RSB", "RS")]
    ok, log = [], []
    for what, seconds, args in jobs:
        p, used = call(f"tests {what}", seconds, what, *args, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
        ok.append(p.returncode == 0)
    M.write(TESTED, json.dumps(dict(ok=all(ok), bin=pinned(), log=log), indent=1))
    print("tests: " + ("all hold" if all(ok) else "FAIL"))
    return all(ok)


# ---------------------------------------------------------------- the parts


def there(x):
    return (PARTS / f"{x['name']}.csv").exists()


def forecast():
    """Everything together, in core-seconds: spent, and for every part still to do the mean of its kind's finished parts, or else PRICE; 10 for `check` -> that, each kind's price, the parts to do"""
    took = {y["what"].removeprefix("parts/"): y["cpu"] for y in map(json.loads, (K.HOME / "cpu.jsonl").read_text().splitlines()) if y["what"].startswith("parts/")}
    each, all_ = {}, K.parts()
    for k, guess in PRICE.items():
        done = [took[x["name"]] for x in all_ if x["kind"] == k and there(x)]
        each[k] = sum(done) / len(done) if done else guess
    todo = [x for x in all_ if not there(x)]
    return M.spent() + M.JOB.seconds() - M.JOB.noted + sum(each[x["kind"]] for x in todo) + 10, each, todo


def run():
    t, f17 = read(TESTED), len(list((K.F17 / "parts").glob("thin-*.pt")))
    assert t["ok"] and t["bin"] == pinned(), "the tests come first"
    if f17 < 16:
        print(f"F17 goes first: {f17} of its 16 parts are there")
        return False
    PARTS.mkdir(exist_ok=True)
    total, each, todo = forecast()
    print(f"{len(todo)} parts to do, {total:.0f} core-seconds with everything", flush=True)
    for x in todo:
        if total > MOST:
            print(f"STOP: everything together would take {total:.0f} core-seconds, over {MOST}", flush=True)
            return False
        begun = time.time()
        _, used = call(f"parts/{x['name']}", each[x["kind"]], "train", PARTS / x["name"], T.game_file(x["game"]), T.exact_file(x["game"]), ",".join(map(str, SEEDS)), PASSES, K.text(x["arm"], x["games"]))
        total, each, _ = forecast()
        print(f"  {time.strftime('%H:%M:%S')} {x['name']}: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} so far, {total:.0f} with everything", flush=True)
    print(f"all {len(K.parts())} parts are there")


def check():
    ok, pairs = [], []
    for x in filter(there, K.parts()):
        n, m, g = x["name"], read(PARTS / f"{x['name']}.json"), read(T.game_file(x["game"]))
        NI, A = len(g["player"]), g["actions"]
        same = m["settings"] == K.plan(x["arm"], x["games"]) and m["passes"] == PASSES and m["game"] == T.game_file(x["game"]).stem and (m["infosets"], m["actions"]) == (NI, A)
        kept = m["index"] == [[who, s, t] for who in ("net", "avg") for t in KEPT if who == "net" or t >= 200 for s in SEEDS]
        sizes = (PARTS / f"{n}.f64").stat().st_size == 8 * NI * A * len(m["index"]) and (PARTS / f"{n}.pt").exists()
        seen = array.array("q", (PARTS / f"{n}-seen.i64").read_bytes())
        first = [i for i in range(NI) if g["player"][i] == 0 and g["before"][i] < 0]      # player 1 begins every game, once
        played = len(seen) == len(KEPT) * len(SEEDS) * NI and all(sum(seen[(a * len(SEEDS) + r) * NI + i] for i in first) == x["games"] * t for a, t in enumerate(KEPT) for r in range(len(SEEDS)))
        ok.append(same and kept and sizes and played)
        pairs += [PARTS / n, T.game_file(x["game"])]
        if not ok[-1]:
            print(f"FAIL {n}: settings {same}, kept {kept}, sizes {sizes}, games {played}")
    print(f"{sum(ok)} of {len(K.parts())} parts are there and whole: settings one by one as in the hand-written list, policies kept at {len(KEPT)} passes, player 1's first places visited once a game", flush=True)
    p, _ = call("check", 10, "check", *pairs, may_fail=True)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
    return all(ok) and len(ok) == len(K.parts()) and p.returncode == 0


def status():
    print(f"{sum(map(there, K.parts()))} of {len(K.parts())} parts there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, run=run, check=check, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] != "pin":
        assert (BIN / "sha256.txt").exists(), "pin comes first"
    elif K.HOME.exists() and not (BIN / "b12_f19_core.py").exists():
        sys.exit(f"{K.HOME} is there already and isn't ours: stop and tell the coordinator")
    else:
        K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
