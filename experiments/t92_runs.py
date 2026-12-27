"""Topic 92, "Which build of a value guesses right where play hardly goes?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t92_runs.py pin          t92/bin: everything that is run or imported, with its hashes. Refused once a value is there
    python t92/bin/t92_runs.py packs            what the teaching reads and what is exact (t92_games.py), the stored players' guesses and the fresh games -> packs, truth, own, fresh
    python t92/bin/t92_runs.py tests [NAME ...] t92_tests.py -> tests/tested.json (only if all are run)
    python t92/bin/t92_runs.py rate             the choice of the rate -> rate.json
    python t92/bin/t92_runs.py price            timing and the choice between both seeds and seed 1 alone -> price.json
    python t92/bin/t92_runs.py run              the values, player by player
    python t92/bin/t92_runs.py after            checks of the finished values -> after.json
    python t92/bin/t92_runs.py status

What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22 for about 100 seconds at a time, t92/STOP looked for before each piece, core-seconds in
t92/cpu.jsonl, 2,160 at most. Nothing here works out the share of the hole for a newly taught value.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t92_core as K

M, HERE, BIN = K.M, Path(__file__).resolve().parent, K.HOME / "bin"
OURS = ("t92_core.py", "t92_games.py", "t92_learn.py", "t92_probe.py", "t92_tests.py", "t92_runs.py")
EXPERIMENTS = Path("C:/Users/Sam/repos/rust_mc_cfr-lab/experiments")
FROM = {n: EXPERIMENTS / n for n in (*OURS, "t71_core.py", "quiet_6v6.py")} | {n: K.F18 / "bin" / n for n in ("t29_learn.py", "t45_learn.py")} | {"vlib.py": Path("C:/Users/Sam/repos/claude-scratch/research_topics_13/candidates/b-scripts/vlib.py")}
ALL = 1_900                                                                 # core-seconds: a forecast over this means seed 1 alone


def read(path):
    return json.loads(path.read_text())


def pin():
    assert not (K.HOME / "values").exists() and not (K.HOME / "rate").exists(), "values were taught with the pinned files; they stay"
    BIN.mkdir(parents=True, exist_ok=True)
    for n, source in FROM.items():
        shutil.copyfile(source, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(FROM)))
    print((BIN / "sha256.txt").read_text(), end="")


def pinned():
    now = dict(reversed(x.split("  ")) for x in (BIN / "sha256.txt").read_text().splitlines())
    assert set(now) == set(FROM) and all(M.sha(BIN / n) == h for n, h in now.items())
    return now


def torch(*args):
    """t92_learn.py, which takes the lock itself and counts its own core-seconds: this process must not hold it, nor count them again"""
    code = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(BIN / "t92_learn.py"), *map(str, args)], creationflags=M.IDLE).returncode
    if code:
        sys.exit(code)


def packs():
    import t92_games as G
    turn = M.Turn(K.TURN)
    for bet in K.BETS:
        todo = [p for p in K.PLAYERS if p["bet"] == bet and not (K.HOME / "truth" / f"{p['name']}.npz").exists()]
        if todo:
            turn.piece(8)
            g = G.Game(bet)
            G.common(g)
            for p in todo:
                G.pack(g, p)
            print(f"  {time.strftime('%H:%M:%S')} {bet}: {len(todo)} players", flush=True)
    turn.end()


def tests(*names):
    import t92_tests as T
    turn = M.Turn(K.TURN)
    for n in names or T.BEFORE:
        turn.piece(20)
        T.BEFORE[n]()
        print(f"     [{n}: {M.note('tests ' + n):.1f} core-seconds]", flush=True)
    turn.end()
    if not names:
        M.write(K.HOME / "tests/tested.json", json.dumps(dict(ok=all(T.OK), tests=len(T.OK), bin=pinned(), log=T.LOG), indent=1))
    print(f"tests: {sum(T.OK)} of {len(T.OK)} hold")
    return all(T.OK)


def tested():
    t = read(K.HOME / "tests/tested.json")
    assert t["ok"] and t["bin"] == pinned(), "the tests come first"


def players():
    return read(K.HOME / "price.json")["players"]


def after():
    import t92_tests as T
    with M.lock(30):
        T.after(players())
    M.write(K.HOME / "after.json", json.dumps(dict(ok=all(T.OK), bin=pinned(), log=T.LOG)))
    return all(T.OK)


def status():
    print(f"{len(list((K.HOME / 'values').glob('*-*.pt')))} values there; {M.spent():.0f} of {K.MOST} core-seconds")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what == "pin":
        pin()
        sys.exit()
    if what not in ("packs", "own", "tests", "rate", "price", "run", "after", "status"):
        sys.exit(__doc__)
    assert HERE == BIN.resolve(), "run the pinned copy in t92/bin"
    pinned()
    print(f"{time.strftime('%H:%M:%S')} {what}; {M.spent():.0f} core-seconds so far", flush=True)
    if what in ("rate", "price", "run", "own"):                             # the torch side's own work: this process only waits
        if what == "own":
            torch("own", *(p["name"] for p in K.PLAYERS))
        else:
            tested()
        if what == "rate":
            torch("rate")
        if what == "price":
            torch("price")
            x = read(K.HOME / "price.json")
            done = M.spent()
            whole = x["a_player"] * len(K.PLAYERS)
            x["players"] = len(K.PLAYERS) if whole <= ALL and done + whole <= K.MOST else len(K.PLAYERS) // 2
            x["forecast"] = dict(all_168=whole, seed_1_84=whole / 2, spent=done)
            M.write(K.HOME / "price.json", json.dumps(x, indent=1))
            print(f"  all 168 values {whole:.0f} core-seconds, seed 1 alone (84) {whole / 2:.0f}, spent {done:.0f} -> the first {x['players']} players")
        if what == "run":
            torch("run", players())
        good = True
    else:
        M.begin(what)
        good = globals()[what](*rest)
    print(f"{time.strftime('%H:%M:%S')} {M.spent():.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
