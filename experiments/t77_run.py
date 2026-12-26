"""Topic 77: checks and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t77_run.py pin                 this folder's t77_learn.py -> t77/bin, with the hashes. Refused once anything has been trained
    python t77_run.py check               the loop with played games, arm P, against topic 72's stored network and table on a K1 game, bit for bit; the exact way against topic 76's P; the seats of PT
    python t77_run.py gate                GL's table on its first game. S3L's waits for the agreed game
    python t77_run.py main ARM WHO [HOW]  the parts that are missing. ARM: S3, S1, GL, S3L. WHO: net, table. HOW: P (as planned), PT, PL. Prints no result

A PART is one learner on one game, all seeds side by side: HOME/parts/GAME-WHO-HOW.*, in topic 76's form. 1,000 passes, PT and PL 2,000. Rate 0.001, a table 0.003333; seeds 1 to 3, GL 1 and 2.
"""

import ctypes
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t77_core as K                                                        # first: it sets the processor
from t77_core import C

BIN = C.HOME / "bin"
HOWS = {"P": ("arm:P", 1000), "PT": ("arm:PT,every:200,avg_from:400", 2000), "PL": ("arm:P,every:200,avg_from:400", 2000)}
SEEDS = {"GL": (1, 2)}
PRICE = {"S3": (55, 30), "S1": (45, 25), "S3L": (75, 40), "GL": (75, 32)}      # core-seconds of a network's and a table's part, guesses; replaced by the ones measured


def stem(game, who, how, folder="parts"):
    return C.HOME / folder / f"{C.file_of(game)}-{who}-{how}"


def there(s):
    return s.with_name(s.name + ".csv").exists()


def price(arm, who, how):
    f = C.HOME / "took.jsonl"
    same = [r["cpu"] / r["passes"] * HOWS[how][1] for r in map(json.loads, f.read_text().splitlines()) if (r["arm"], r["who"]) == (arm, who)] if f.exists() else []
    return same[-1] if same else PRICE[arm][who == "table"] * HOWS[how][1] / 1000


def learner():
    os.environ["T51_CORE"] = str(C.CORE)
    for line in (BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert C.sha(BIN / name) == h, name
    sys.path.insert(0, str(BIN))
    import t77_learn as T
    assert Path(T.__file__).resolve().parent == BIN.resolve()
    return T


TURN = C.Turn()


def pause(t):
    if TURN.held and time.time() - TURN.begun > 55:
        TURN.end()
        TURN.piece(50)


def train(T, arm, game, pull, who, how):
    s = stem(game, who, how)
    if there(s):
        return
    s.parent.mkdir(parents=True, exist_ok=True)
    TURN.piece(price(arm, who, how))
    begun, wall, (text, passes) = time.process_time(), time.time(), HOWS[how]
    T.train(str(s), str(K.file(game)), list(SEEDS.get(arm, (1, 2, 3))), passes, f"{text},alpha:{pull}," + ("table:1,rate:0.003333" if who == "table" else "rate:0.001"), pause)
    took = time.process_time() - begun
    C.note(f"parts/{s.name}")
    with open(C.HOME / "took.jsonl", "a") as f:
        f.write(json.dumps(dict(arm=arm, who=who, how=how, passes=passes, cpu=round(took, 1), part=s.name)) + "\n")
    print(f"  {time.strftime('%H:%M:%S')} {arm} {who} {how} {s.name[:40]}: {took:.0f} core-seconds, {time.time() - wall:.0f} s", flush=True)


def pin():
    if (C.HOME / "parts").exists():
        sys.exit("something has been trained with the pinned files; they stay")
    for name in ("t29_learn.py", "t45_learn.py"):
        assert C.sha(BIN / name) == C.sha(C.BIN / name), name
    shutil.copyfile(Path(__file__).resolve().parent / "t77_learn.py", BIN / "t77_learn.py")
    C.write(BIN / "sha256.txt", "".join(f"{C.sha(BIN / n)} *{n}\n" for n in ("t29_learn.py", "t45_learn.py", "t77_learn.py")))
    print((BIN / "sha256.txt").read_text(), end="")


def kept(s):
    j, b = json.loads(Path(f"{s}.json").read_text()), Path(f"{s}.f64").read_bytes()
    n = 8 * j["infosets"] * j["actions"]
    return {tuple(k): b[i * n:(i + 1) * n] for i, k in enumerate(j["index"])}


def check():
    import torch
    T, ok = learner(), []
    raw = lambda p: ctypes.string_at(p.contiguous().data_ptr(), 8 * p.numel())      # noqa: E731

    def same(name, path, old, seeds, passes, text):
        keep, avg = {}, {}
        T.learn(T.L.Game(str(path)), seeds, passes, T.options(text), keep, avg, pause=pause)
        new = {(w, s, t): raw(p[r]) for w, x in (("net", keep), ("avg", avg)) for t, p in x.items() for r, s in enumerate(seeds)}
        old = {k: v for k, v in kept(old).items() if k[2] <= passes}
        good = [new.get(k) == v for k, v in old.items()]
        ok.append(all(good) and len(good) > 0)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: {sum(good)} of {len(good)} kept policies bit for bit", flush=True)
    import t72_core
    C.use("t77")
    game = t72_core.chosen("K1")[-1][2]
    where = C.DATA / "t72"
    for who, text in (("net", "arm:P,rate:0.001"), ("table", "arm:P,table:1,rate:0.003333")):
        old = where / "parts" / f"{C.file_of(game)}-{who}"
        o = json.loads(Path(f"{old}.json").read_text())["settings"]
        assert (o["alpha"], o["share"], o["games"], o["avg"], o["avg_from"], o["noise"], o["every"], o["end"]) == (0.045, 0.05, 49_880, 0.99, 200, 1, 100, 0.1) and abs(o["rate"] - (0.001 if who == "net" else 0.003333)) < 1e-12
        TURN.piece(40)
        same(f"played games, {who}, topic 72's K1 game {game.rsplit(':', 1)[1]}", where / "games" / f"{C.file_of(game)}.json", old, [1, 2], 1000, text)
    # PT with played games: the resting seat gets no visits; what it learns from is the same games
    g = T.L.Game(str(K.file(K.chosen("S3")[0][2])))
    seen, own = [], T.L.loss_of

    def spy(game, model, old, reference, spread, alpha, up, down, visits_, returns):
        seen.append([float(visits_[0, game.player == p].sum()) for p in (0, 1)])
        return own(game, model, old, reference, spread, alpha, up, down, visits_, returns)
    T.L.loss_of = spy
    moved = []
    T.learn(g, [1], 2, T.options("arm:PT"), {}, {}, moved=moved)
    T.L.loss_of = own
    odd, even = [sum(x) for x in zip(*seen[:16])], [sum(x) for x in zip(*seen[32:48])]
    ok.append(len(seen) == 64 and odd == [3 * 49_880, 0] and even == [0, 3 * 49_880] and len(moved) == 2)
    print(f"{'ok  ' if ok[-1] else 'FAIL'} PT, one round of pass 1 and of pass 2: {odd} and {even} decisions of seats 1 and 2, three for each of 49,880 games")
    # a table's resting seat stands still but for Adam's momentum
    moved = []
    T.learn(T.L.Game(str(K.file(K.chosen("S3")[0][2]))), [1], 1, T.options("arm:PT,table:1,rate:0.003333"), {}, {}, moved=moved)
    ok.append(moved[0][2] > 0 and moved[0][3] == 0)
    print(f"{'ok  ' if ok[-1] else 'FAIL'} PT as a table, pass 1: the learning seat moves {moved[0][2]:.4f}, the resting one {moved[0][3]:.4f}")
    TURN.end()
    print(f"{sum(ok)} of {len(ok)} hold; {C.spent():.0f} core-seconds")
    return all(ok)


def gate():
    T = learner()
    r = next(r for r in K.rows() if r["arm"] == "GL")
    train(T, "GL", r["game"], r["pull"], "table", "P")


def main(arm, who, how="P"):
    T, todo = learner(), [r for r in K.rows() if r["arm"] == arm]
    assert (C.HOME / "LINES").exists(), "the lines have to be written and tested first"
    for r in todo:
        train(T, arm, r["game"], r["pull"], who, how)
    print(f"{arm} {who} {how}: all {len(todo)} parts are there; {C.spent():.0f} core-seconds", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(pin=pin, check=check, gate=gate, main=main)
    if what not in stages:
        sys.exit(__doc__)
    if what == "pin":
        sys.exit(pin())
    C.begin(f"{what} {' '.join(rest)}".strip())
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
