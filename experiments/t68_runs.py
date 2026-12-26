"""Topic 68: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t68_runs.py freeze    the trainer and what it imports -> HOME/bin with their hashes; refuses once a part is there
    python experiments/t68_runs.py tests [NAME ...]   t68_tests.py on the frozen trainer, and the scorer against two others (`scorer`, t68_score.py check)
    python experiments/t68_runs.py old       topic 52's stored networks through this topic's scorer -> results/t68-old.csv, and whether they give 0.027 and 0.082
    python experiments/t68_runs.py time      a few rounds of every setting on the first game of each family: the price of everything. Prints no result
    python experiments/t68_runs.py networks  the 144 networks, game by game. Prints no result. Refuses unless tests, old and t68_tables.py test have passed. If both processors are free it may be started
                                             twice, with T68_CORE=20 and T68_CORE=22: a part belongs to the first that locks its claim, and the lock ends with its process. Once four games are
                                             done it begins no other game if the networks would come to more than 1.1 core-hours
    python experiments/t68_runs.py scores    every kept policy scored -> results/t68-scores.csv. Refuses unless all networks are there; takes the tables that are there
    python experiments/t68_runs.py again     one part of each disguise once more, compared bit for bit
    python experiments/t68_runs.py tables    last, after `again`: the tables beside `one`, game by game, a game only if both its pulls still fit under 1.5 core-hours; then `scores` and t68_tables.py tables once more
    python experiments/t68_runs.py status

A part is HOME/parts/GAME-DISGUISE-PULL.csv (written last), .f64, .json and .pt. What is there isn't made again, so every call can be ended and repeated. One process works at a time on a processor, under its lock, which is
given back after each part. Nothing begins that could reach into the quiet times (t68_core.turn) or would probably cross 1.5 core-hours.
"""

import contextlib
import hashlib
import json
import msvcrt
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t68_core as K
from t68_core import C

EXPERIMENTS = C.ROOT / "experiments"
CFR = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
PINNED = ("t29_learn.py", "t45_learn.py", "t52_learn.py", "t68_learn.py")
TOOK, PRICE, CLAIMS = K.HOME / "took", K.HOME / "price.json", K.HOME / "claims"
STRETCH = (20, 80)                                                         # rounds of the time test: what the longer one takes more is 60 rounds
AGAIN = ((2, "one", "045"), (3, "64", "100"), (4, "new", "045"))            # game (from 0), disguise, pull
FIRST, BRAKE = 4, 1.1 * 3600                                               # after this many games the networks' price is looked at
AFTER = 60                                                                 # core-seconds kept free behind the tables: their scores and the tables' file


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    """The hashes noted at the freeze still hold"""
    f = K.BIN / "sha256.txt"
    if not f.exists():
        raise SystemExit("`freeze` comes first")
    for line in f.read_text().splitlines():
        h, n = line.split(" *")
        assert digest(K.BIN / n) == h, f"{n} isn't the frozen one"


def python(which, script, *args, seconds, what, lock=True):
    """One process under the lock; returns its output and its processor time"""
    if C.spent() + seconds > K.MOST:
        raise SystemExit(f"STOP: {what} would probably cross {K.MOST / 3600:g} core-hours ({C.spent() / 3600:.2f} are spent)")
    with C.turn(seconds) if lock else contextlib.nullcontext():
        p = subprocess.run([str(which), "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
    METER.write()
    if p.returncode and "cpu " not in p.stdout:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    text, cpu = p.stdout.rsplit("cpu ", 1)
    return text.strip(), float(cpu), p.returncode


def learn(stem, game, seeds, text, stop, seconds, what):
    frozen()
    stem.parent.mkdir(parents=True, exist_ok=True)
    return python(C.TORCH, K.BIN / "t68_learn.py", "run", stem, K.json_of(game), seeds, K.ROUNDS, text, stop, seconds=seconds, what=what)[1]


def freeze():
    if K.PARTS.exists() and any(K.PARTS.iterdir()):
        raise SystemExit("parts are there: the trainer stays as it is")
    K.BIN.mkdir(parents=True, exist_ok=True)
    assert digest(EXPERIMENTS / "t52_learn.py") == digest(K.DATA / "t56/bin/t52_learn.py") or subprocess.run(["git", "-C", str(C.ROOT), "diff", "--quiet", "HEAD", "--", "experiments/t52_learn.py"]).returncode == 0
    lines = []
    for n in PINNED:
        shutil.copyfile(EXPERIMENTS / n, K.BIN / n)
        lines.append(f"{digest(K.BIN / n)} *{n}\n")
    (K.BIN / "sha256.txt").write_text("".join(lines))
    K.say("tests", False)
    print("".join(lines).strip())


def tests(*only):
    """All of them, or only those named; what held is noted with the hash of the trainer"""
    frozen()
    note = K.HOME / "tests-held.json"
    held = json.loads(note.read_text()) if note.exists() else {}
    for name, seconds in dict(sure=10, play=10, stored=60, many=45, pull=200, table=35, files=40, scorer=30).items():
        if only and name not in only:
            continue
        which, script, args = (CFR, "t68_score.py", ["check"]) if name == "scorer" else (C.TORCH, "t68_tests.py", [name])
        text, cpu, code = python(which, EXPERIMENTS / script, *args, seconds=seconds, what=f"test {name}")
        print(f"{text}   [{cpu:.0f} core-seconds]", flush=True)
        held[name] = dict(held=code == 0, trainer=digest(K.BIN / "t68_learn.py"), at=time.strftime("%Y-%m-%d %H:%M:%S"))
        note.write_text(json.dumps(held, indent=1))
    good = {n: held.get(n, {}).get("held", False) and held[n]["trainer"] == digest(K.BIN / "t68_learn.py") for n in ("sure", "play", "stored", "many", "pull", "table", "files", "scorer")}
    K.say("tests", all(good.values()))
    print("all tests hold with the frozen trainer" if all(good.values()) else f"NOT all tests hold: {[n for n, x in good.items() if not x]}")


def old():
    out = K.RESULTS / "t68-old.csv"
    if not out.exists():
        _, cpu, code = python(CFR, EXPERIMENTS / "t68_score.py", "old", out, seconds=30, what="old")
        assert code == 0
        print(f"[{cpu:.0f} core-seconds]")
    import pandas as pd
    d = pd.read_csv(out, dtype={"disguises": str})
    d["family"] = d.game.str.split("_").str[0]
    whole = d[d.disguises != "every fourth"]
    t = whole.groupby(["family", "wear", "who"])[["err", "open", "hidden", "strict", "always", "mean_hidden"]].mean().round(4)
    t["over 0.02"] = whole.assign(x=whole.hidden > 0.02).groupby(["family", "wear", "who"]).x.sum()
    print(t.to_string())
    print("every fourth disguise only, as the analysis session's script takes them:")
    print(d[d.disguises == "every fourth"].groupby(["family", "wear", "who"])[["hidden", "strict"]].mean().round(4).to_string())
    x = whole[(whole.family == "signal") & (whole.who == "avg")].groupby("wear").hidden.mean()
    good = round(x["one"], 3) == 0.027 and round(x["new"], 3) == 0.082
    K.say("old", good)
    print(f"{'ok  ' if good else 'FAIL'} signal, averaged weights: one {x['one']:.4f} (0.027), new {x['new']:.4f} (0.082)")


def price(game, wear):
    """Core-seconds of a part: the mean of the finished ones of its family and disguise, else from the time test"""
    x = [float(f.read_text()) for f in TOOK.glob(f"{K.family(game)}*-{wear}-*")]
    return sum(x) / len(x) if x else json.loads(PRICE.read_text())[f"{K.family(game)}-{wear}"]


def time_():
    found = {}
    for g in K.games()[:2]:
        for w in K.WEARS:
            x = [learn(K.TIMES / f"{K.file_of(g)}-{w}-{n}", g, "1", K.settings(w, "045"), n, 15, f"time {w}") for n in STRETCH]
            each = (x[1] - x[0]) / (STRETCH[1] - STRETCH[0])
            found[f"{K.family(g)}-{w}"] = 2 * K.ROUNDS * each + x[0] - STRETCH[0] * each + 2      # two seeds, the start, the kept policies
            print(f"  {K.family(g)} {w}: {1000 * each:.1f} ms a round, about {found[f'{K.family(g)}-{w}']:.0f} core-seconds a part", flush=True)
    PRICE.write_text(json.dumps(found, indent=1))
    prices()


def prices():
    left = sum(price(g, w) for g, w, p in K.networks() if not done(g, w, p))
    tables = sum(price(g, w) for g, w, p in K.tables() if not done(g, w, p))
    again = sum(price(K.games()[n], w) for n, w, p in AGAIN if not done(K.games()[n], w, p, K.AGAIN))
    print(f"spent {C.spent() / 3600:.3f} core-hours, networks left {left / 3600:.3f} (all networks {projected() / 3600:.3f}), three parts again {again / 3600:.3f}, tables left {tables / 3600:.3f}")


done = K.there


def projected():
    """Core-seconds of all networks: what the finished parts took and what the others will probably take"""
    return sum(float((TOOK / K.stem(*x).name).read_text()) if (TOOK / K.stem(*x).name).exists() else price(*x[:2]) for x in K.networks())


def runaway(g):
    """Before a part of game g: the first four games are done, g hasn't begun, and the networks would cost more than 1.1 core-hours"""
    first = K.games()[:FIRST]
    begun = any((CLAIMS / K.stem(*x).name).exists() for x in K.networks() if x[0] == g)
    return all(done(*x) for x in K.networks() if x[0] in first) and not begun and projected() > BRAKE


def took(name, cpu):
    """Written in one step, as another driver may read it"""
    new = K.HOME / f"took-{os.getpid()}"
    new.write_text(str(cpu))
    os.replace(new, TOOK / name)


@contextlib.contextmanager
def claim(name):
    """True if no other driver has this part; the system frees the lock when a process ends"""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    with open(CLAIMS / name, "a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def networks():
    for n in ("tests", "old", "tables-test"):
        if not K.said(n):
            raise SystemExit(f"`{n}` hasn't passed")
    TOOK.mkdir(parents=True, exist_ok=True)
    for g, w, p in K.networks():
        name = K.stem(g, w, p).name
        if done(g, w, p):
            continue
        if runaway(g):
            raise SystemExit(f"STOP before {g}: the networks would come to {projected() / 3600:.2f} core-hours")
        with claim(name) as mine:
            if not mine or done(g, w, p):
                continue
            begun = time.time()
            cpu = learn(K.stem(g, w, p), g, K.SEEDS, K.settings(w, p), 0, price(g, w), name)
            took(name, cpu)
            print(f"{time.strftime('%H:%M:%S')} {name}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
    status()


def tables():
    """After the verdicts and `again`; one process is enough"""
    if not K.VERDICTS.exists() or not all(done(K.games()[n], w, p, K.AGAIN) for n, w, p in AGAIN):
        raise SystemExit("verdicts and `again` come first")
    for g in K.games():
        left = [(g, "table", p) for p in K.PULLS if not done(g, "table", p)]
        need = sum(price(*x[:2]) for x in left)
        if left and C.spent() + 1.1 * need + AFTER > K.MOST:
            print(f"no table for {g} and the games after it: {C.spent():.0f} core-seconds are spent, two parts take about {need:.0f}, {AFTER} stay free for the scores")
            break
        for x in left:
            name = K.stem(*x).name
            cpu = learn(K.stem(*x), g, K.SEEDS, K.settings("table", x[2]), 0, price(g, "table"), name)
            took(name, cpu)
            print(f"{time.strftime('%H:%M:%S')} {name}: {cpu:.0f} core-seconds", flush=True)
    print(f"{len(K.tabled())} of {len(K.games())} games have a table")
    status()


def scores():
    text, cpu, code = python(CFR, EXPERIMENTS / "t68_score.py", "all", seconds=60, what="scores", lock=False)      # it takes the lock itself
    assert code == 0, text
    print(text, f"[{cpu:.0f} core-seconds]")


def again():
    good = []
    for n, w, p in AGAIN:
        g = K.games()[n]
        assert done(g, w, p), (g, w, p)
        if not done(g, w, p, K.AGAIN):
            learn(K.stem(g, w, p, K.AGAIN), g, K.SEEDS, K.settings(w, p), 0, price(g, w), f"again {w}")
        a, b = (str(K.stem(g, w, p, f)) for f in (K.PARTS, K.AGAIN))
        same = [open(a + e, "rb").read() == open(b + e, "rb").read() for e in (".f64", ".csv", ".json")]
        good.append(all(same))
        print(f"{'ok  ' if all(same) else 'FAIL'} {K.stem(g, w, p).name}: {os.path.getsize(a + '.f64') // 8:,} probabilities, readings and index {'the same bit for bit' if all(same) else f'NOT the same {same}'}", flush=True)
    print(f"{sum(good)} of {len(good)} the same")


def status():
    print(f"{sum(done(*x) for x in K.networks())} of {len(K.networks())} parts with networks, {sum(done(*x) for x in K.tables())} of {len(K.tables())} with tables, {C.spent() / 3600:.2f} of {K.MOST / 3600:g} core-hours")
    if PRICE.exists():
        prices()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 or sys.argv[1:2] == ["tests"] else ""
    stages = dict(freeze=freeze, tests=tests, old=old, time=time_, networks=networks, scores=scores, again=again, tables=tables, status=status)
    if what not in stages:
        sys.exit(__doc__)
    C.settle()
    METER = C.Meter(f"runs {what}")
    stages[what](*sys.argv[2:])
    METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {C.spent() / 3600:.2f} core-hours in all, {time.time() - C.BEGUN:.0f} s")
