"""Topic 87, "Few games or many places?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t87_runs.py pin      makes t87 (refused if someone else's is there); t87/bin: F14's trainer files as they are, t87_core.py and t87_learn.py, with their hashes. Refused once a part is there
    python experiments/t87_runs.py games    bet sizes 1-4, 3-3 and 2-2 with 5 ranks: files, checks, unsettled or not, exact play (t64_games.py's functions) -> looked, games.csv
    python experiments/t87_runs.py tests    settings, a stored thick part again to pass 100, only what was drawn against the old way -> tests/tested.json
    python experiments/t87_runs.py run      the first part of each kind, the price of everything, then all others. Refuses unless the tests hold; stops if everything would pass MOST
    python experiments/t87_runs.py check    every part: files, settings, kept passes, games played, finite, last weights
    python experiments/t87_runs.py status

Plan and parts: t87_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 20, one process at a time under the exclusive lock on lock20, t87/STOP looked for before each piece,
core-seconds of everything started in t87/cpu.jsonl. No error of a run is printed anywhere.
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
import t87_core as K
from t64_core import KEPT, PASSES, SEEDS

MOST = 1_440                                                                # core-seconds, games and tests included
M.BUDGET["t87"], M.CORE, M.LOCK = MOST, K.CORE, K.C.LOCK
M.use("t87")
assert M.HOME == K.HOME and M.LOCK.name == "lock20"
HERE, BIN, PARTS, TESTED = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", K.HOME / "tests/tested.json"
UNCHANGED = ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py", "t64_core.py", "t64_learn.py", "b11_f14_core.py", "b11_f14_learn.py")
OURS = ("t87_core.py", "t87_learn.py")
GUESS = {"few": 40, "many": 60}                                             # core-seconds a part, on the high side


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def hashes(path):
    return dict(reversed(x.split("  ")) for x in path.read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, F14's are still F14's, and ours are what stands in experiments"""
    now, f14 = hashes(BIN / "sha256.txt"), hashes(K.F14 / "bin/sha256.txt")
    assert set(now) == {*UNCHANGED, *OURS} and all(M.sha(BIN / n) == h for n, h in now.items())
    assert all(now[n] == f14[n] for n in UNCHANGED) and all(now[n] == M.sha(HERE / n) for n in OURS)
    return now


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(exist_ok=True)
    for n in UNCHANGED:
        shutil.copyfile(K.F14 / "bin" / n, BIN / n)
    for n in OURS:
        shutil.copyfile(HERE / n, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted((*UNCHANGED, *OURS))))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, *args, may_fail=False):
    """t87_learn.py under the lock -> what it printed, its core-seconds"""
    pinned()
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "t87_learn.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return p, used


def games():
    """As b11_f14_runs.games, for 5 ranks and without a spare for a settled one"""
    import pandas as pd
    import t64_games as G
    from t64_core import exact_of
    rows = []
    for bet in K.NEW:
        kept = K.HOME / "looked" / f"thick_{bet.replace('-', '_')}.json"
        if not kept.exists():
            with M.lock(15):
                G.write("thick", bet)
                r = G.check("thick", bet)
                r["cfr_last"] = G.last_error("thick", bet)
                r["unsettled"] = r["cfr_last"] > 1e-12
                save(kept, r)
        r = read(kept)
        print(f"  {bet}: {'unsettled' if r['unsettled'] else 'SETTLED, tell the coordinator'}, plain CFR's last strategy {r['cfr_last']:.3g} of the range", flush=True)
        if not exact_of("thick", bet).with_suffix(".json").exists():
            with M.lock(15):
                G.solve("thick", bet)
        if not K.exact(bet).exists():
            call(f"exact {bet}", 8, "exact", exact_of("thick", bet), K.game(bet))
        x = read(exact_of("thick", bet).with_suffix(".json"))
        rows.append(r | dict(exact_error=x["file"], exact_passes=x["passes"]))
    pd.DataFrame(rows).to_csv(K.HOME / "games.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return all(r["unsettled"] for r in rows)


# ---------------------------------------------------------------- tests


def settings():
    """Before a run: our words against the plan's settings as topic 64's parts, trained with the same trainer, wrote theirs down. `turned` and `brake` came later and are off"""
    ok = []
    for bet in K.OLD:
        for arm in K.PULL:
            old = read(K.older(bet, arm).with_name(K.older(bet, arm).name + ".json"))
            want = {k: v for k, v in K.plan("many", arm).items() if k not in ("turned", "brake")}
            few = {k: (want[k], v) for k, v in K.plan("few", arm).items() if k in want and want[k] != v}
            ok.append(old["settings"] == want and old["variant"] == K.text("many", arm) and old["passes"] == PASSES and few == dict(games=(50_000, 2_000), touch=(0, 1)))
    print(f"{'ok  ' if all(ok) else 'FAIL'} settings: `many` has all settings and the very words of the {len(ok)} stored thick network parts; `few` differs from them in games (2,000) and touch (1) alone", flush=True)
    return all(ok)


def tests():
    ok, log = [settings()], []
    for what, seconds, args in (("again", 12, (K.HOME / "tests/again", K.game("1-2"), K.exact("1-2"), K.text("many", "S"), 100, K.older("1-2", "S"))),
                                ("touch", 15, (K.game("1-2"), K.exact("1-2"), 20, K.text("few", "P")))):
        p, used = call(f"tests {what}", seconds, what, *args, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
        ok.append(p.returncode == 0)
    save(TESTED, dict(ok=all(ok), bin=pinned(), log=log))
    print("tests: " + ("all hold" if all(ok) else "FAIL"))
    return all(ok)


# ---------------------------------------------------------------- the parts


def there(x):
    return (PARTS / f"{K.name(*x)}.csv").exists()


def train(x):
    """-> its core-seconds, from cpu.jsonl if it was there"""
    kind, bet, arm = x
    n, begun = K.name(*x), time.time()
    if there(x):
        return next(json.loads(y)["cpu"] for y in (K.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(y)["what"] == f"parts/{n}")
    PARTS.mkdir(exist_ok=True)
    _, used = call(f"parts/{n}", GUESS[kind], "train", PARTS / n, K.game(bet), K.exact(bet), ",".join(map(str, SEEDS)), PASSES, K.text(kind, arm))
    print(f"  {time.strftime('%H:%M:%S')} parts/{n}: {used:.0f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)
    return used


def run():
    t = read(TESTED)
    assert t["ok"] and t["bin"] == pinned(), "the tests come first"
    looked = [read(K.HOME / "looked" / f"thick_{b.replace('-', '_')}.json") for b in K.NEW]
    assert all(r["unsettled"] for r in looked), "a bet size is settled: the coordinator decides"
    first = {kind: next(x for x in K.PARTS if x[0] == kind) for kind in K.GAMES}
    each = {kind: train(x) for kind, x in first.items()}
    todo = [x for x in K.PARTS if not there(x)]
    total = M.spent() + M.JOB.seconds() - M.JOB.noted + sum(each[x[0]] for x in todo) + 10      # 10 for `check`
    print(f"core-seconds a part: few {each['few']:.0f}, many {each['many']:.0f}; {len(todo)} parts to do, everything together {total:.0f} of {MOST}: {'OVER, stop and tell' if total > MOST else 'go on'}", flush=True)
    if total > MOST:
        return False
    for x in todo:
        train(x)
    print(f"all {len(K.PARTS)} parts are there")


def check():
    ok = []
    for x in filter(there, K.PARTS):
        kind, bet, arm = x
        n = K.name(*x)
        m, g = read(PARTS / f"{n}.json"), read(K.game(bet))
        same = m["settings"] == K.plan(kind, arm) and m["variant"] == K.text(kind, arm) and m["passes"] == PASSES and m["game"] == f"thick_{bet.replace('-', '_')}" and (m["infosets"], m["actions"]) == (320, 3)
        kept = m["index"] == [[who, s, t] for who in ("net", "avg") for t in KEPT if who == "net" or t >= 200 for s in SEEDS]
        sizes = (PARTS / f"{n}.f64").stat().st_size == 8 * 320 * 3 * len(m["index"]) and (PARTS / f"{n}.pt").exists()
        seen = array.array("q", (PARTS / f"{n}-seen.i64").read_bytes())
        first = [i for i in range(320) if g["player"][i] == 0 and g["before"][i] < 0]      # player 1 moves first, once a game
        played = len(seen) == len(KEPT) * len(SEEDS) * 320 and all(sum(seen[(a * len(SEEDS) + r) * 320 + i] for i in first) == K.GAMES[kind] * t for a, t in enumerate(KEPT) for r in range(len(SEEDS)))
        ok.append(same and kept and sizes and played)
        if not ok[-1]:
            print(f"FAIL {n}: settings {same}, kept {kept}, sizes {sizes}, games {played}")
    print(f"{sum(ok)} of {len(K.PARTS)} parts are there and whole: settings one by one as planned, policies kept at {len(KEPT)} passes, first places visited once a game (2,000 and 50,000 a pass)", flush=True)
    p, used = call("check", 10, "check", *(PARTS / K.name(*x) for x in K.PARTS if there(x)), may_fail=True)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
    return all(ok) and len(ok) == len(K.PARTS) and p.returncode == 0


def status():
    print(f"{sum(map(there, K.PARTS))} of {len(K.PARTS)} parts there; {M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, run=run, check=check, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] != "pin":
        assert (BIN / "sha256.txt").exists(), "pin comes first"
    elif K.HOME.exists() and not (BIN / "t87_core.py").exists():
        sys.exit(f"{K.HOME} is there already and isn't ours: stop and tell the coordinator")
    else:
        K.HOME.mkdir(exist_ok=True)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
