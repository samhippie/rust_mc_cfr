"""Topic 69, "Luck or shared inputs?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t69_runs.py freeze           topic 61's trainer from t61/bin and t69_learn.py -> HOME/bin with their hashes; refuses once a part is there
    python experiments/t69_runs.py tests [NAME ...]  t69_tests.py on the frozen trainer, and `check` of the scorer
    python experiments/t69_runs.py known            amendment 7: gone, turned and back in arm a of topic 61's ten games
    python experiments/t69_runs.py time [ARM ...]  20 and 60 passes of each arm on 68386 (of the arms named: 60 and 200): the price of everything. Prints no result
    python experiments/t69_runs.py first            arm a on 68386, compared with topic 61's stored run bit for bit (28 and 32 dropped moves), then on the first three fresh games. Afterwards t69_verdict.py stop
    python experiments/t69_runs.py rest             the other network parts, game by game. Refuses unless `stop` said go on. With T69_CORE=20 and T69_CORE=22 it may run twice: a part belongs to the driver that locks its claim
    python experiments/t69_runs.py tables           the table on the five fresh games, last
    python experiments/t69_runs.py again            one part of each arm once more, bit for bit (arm a: its run on 68386 is topic 61's once more)
    python experiments/t69_runs.py status           what is there, what is spent, and the forecast

Runs start only once HOME/go.json says so (the coordinator's word, noted by `go`). A part is HOME/parts/SEED-ARM.csv (written last), .f64, .json and .pt, then HOME/scores/SEED-ARM.csv and SEED-ARM-moves.csv. What is there isn't
made again, so every call can be ended and repeated. Each part runs under the lock of its processor, nothing begins that could reach into the quiet times or would probably cross 0.8 core-hours, and a file HOME/stop ends the driver
before its next piece. None of the calls after `time` prints a result, except `first` (dropped moves of 68386).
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
import t69_core as K
from t69_core import C

EXPERIMENTS = C.ROOT / "experiments"
CFR = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
PINNED = {"t29_learn.py": K.T61 / "bin/t29_learn.py", "t45_learn.py": K.T61 / "bin/t45_learn.py", "t69_learn.py": EXPERIMENTS / "t69_learn.py"}
STRETCH, LONG = (20, 60), (60, 200)
SECONDS = dict(separate=15, product=30, weight=25, stored=20, check=3)
AGAIN = {"exact": 1, "own": 2, "ta": 3}                                     # arm -> which of the fresh games, from 0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    f = K.BIN / "sha256.txt"
    if not f.exists():
        raise SystemExit("`freeze` comes first")
    for line in f.read_text().splitlines():
        h, n = line.split(" *")
        assert digest(K.BIN / n) == h, f"{n} isn't the frozen one"
    return digest(f)


def freeze():
    if K.PARTS.exists() and any(K.PARTS.iterdir()):
        raise SystemExit("parts are there: the trainer stays as it is")
    assert digest(K.T61 / "bin/t45_learn.py") == digest(EXPERIMENTS / "t61_trainer.py")
    K.BIN.mkdir(parents=True, exist_ok=True)
    for n, p in PINNED.items():
        shutil.copyfile(p, K.BIN / n)
    text = "".join(f"{digest(K.BIN / n)} *{n}\n" for n in PINNED)
    (K.BIN / "sha256.txt").write_text(text)
    print(text.strip())


def python(which, script, *args, seconds, what, may_fail=False):
    """One process under a lock -> its output and its processor time"""
    if K.spent() + seconds > K.MOST:
        raise SystemExit(f"STOP: {what} would probably cross {K.MOST / 3600:g} core-hours ({K.spent() / 3600:.3f} are spent)")
    with K.turn(seconds):
        p = subprocess.run([str(which), "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
    METER.write()
    if p.returncode and not (may_fail and "cpu " in p.stdout):
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    text, cpu = p.stdout.rsplit("cpu ", 1)
    return text.strip(), float(cpu), p.returncode


def tests(*only):
    mark, note = frozen(), K.HOME / "tests-held.json"
    held = json.loads(note.read_text()) if note.exists() else {}
    for n in only or SECONDS:
        which, script = (CFR, "t69_score.py") if n == "check" else (C.TORCH, "t69_tests.py")
        text, cpu, code = python(which, EXPERIMENTS / script, n, seconds=SECONDS[n], what=f"test {n}", may_fail=True)
        print(f"{text}   [{cpu:.0f} core-seconds]", flush=True)
        held[n] = dict(held=code == 0, trainer=mark, at=time.strftime("%Y-%m-%d %H:%M:%S"))
        note.write_text(json.dumps(held, indent=1))
    missing = [n for n in SECONDS if not (held.get(n, {}).get("held") and held[n]["trainer"] == mark)]
    K.say("tests", not missing)
    print("all tests hold with the frozen trainer" if not missing else f"NOT all tests hold: {missing}")


def known():
    text, cpu, _ = python(CFR, EXPERIMENTS / "t69_score.py", "known", seconds=20, what="known")
    print(text, f"[{cpu:.0f} core-seconds]")


def learn(stem, seed, arm, seconds, stop=0):
    frozen()
    stem.parent.mkdir(parents=True, exist_ok=True)
    return python(C.TORCH, K.BIN / "t69_learn.py", stem, K.json_of(seed), K.SEEDS, K.PASSES, K.variant(arm), stop, seconds=seconds, what=stem.name)[1]


def time_(*arms):
    """Two lengths of a run of 1,000 passes, so that the start falls out. Files of so short a run hold no policy. `time ARM` measures one arm again over a longer stretch (LONG): with an input for each place, most of the
    optimizer's running means belong to places that are hardly visited, and numbers that die out can slow a processor down after some 30 passes"""
    f = K.HOME / "price.json"
    found = json.loads(f.read_text()) if arms else {}
    for arm in arms or K.ARMS:
        short, long = LONG if arms else STRETCH
        x = [learn(K.TIMES / f"{K.OLD}-{arm}-{n}", K.OLD, arm, 25, n) for n in (short, long)]
        each = (x[1] - x[0]) / (long - short)
        found[arm] = x[0] + each * (K.PASSES - short)
        print(f"  {arm}: {1000 * each:.1f} ms a pass for both seeds, about {found[arm]:.0f} core-seconds a part", flush=True)
    f.write_text(json.dumps(found, indent=1))
    status()


def price(arm):
    """Core-seconds of a part: the mean of the finished ones, else from the time test; for arm a before that topic 61's"""
    x = [float(f.read_text()) for f in K.TOOK.glob(f"*-{arm}")]
    return sum(x) / len(x) if x else json.loads((K.HOME / "price.json").read_text())[arm]


def forecast():
    """Core-seconds in the end: spent, parts left, their scores (2 each), parts again, the second count, verdicts and tables"""
    parts = [x for x in K.networks() + K.tables() if not K.there(*x)]
    more = [a for a, k in AGAIN.items() if not K.there(K.fresh()[k], a, K.AGAIN)]
    return K.spent(), sum(price(a) + 2 for _, a in parts), sum(price(a) for a in more), 60


@contextlib.contextmanager
def claim(name):
    """True if no other driver has this part; the system frees the lock when a process ends"""
    K.CLAIMS.mkdir(parents=True, exist_ok=True)
    with open(K.CLAIMS / name, "a+b") as f:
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


def ready():
    for n in ("go", "tests", "verdict-test", "recount-test"):
        if not K.said(n):
            raise SystemExit(f"`{n}` hasn't been said")
    if (x := sum(forecast())) > K.AIM:
        raise SystemExit(f"STOP: the forecast is {x / 3600:.3f} core-hours, above {K.AIM / 3600:g}. The coordinator decides")


def part(seed, arm):
    """Train it, then score it. Prints times only"""
    name = f"{seed}-{arm}"
    with claim(name) as mine:
        if not mine:
            return
        if not os.path.exists(f"{K.source(seed, arm)}.csv"):                # the table on 68386 is topic 61's. In the run of 2026-12-26 this asked for a part of our own, and trained it once more
            begun = time.time()
            cpu = learn(K.stem(seed, arm), seed, arm, price(arm))
            K.TOOK.mkdir(parents=True, exist_ok=True)
            new = K.HOME / f"took-{os.getpid()}"
            new.write_text(str(cpu))
            os.replace(new, K.TOOK / name)
            print(f"{time.strftime('%H:%M:%S')} {name}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
        if not (K.SCORES / f"{name}.csv").exists():
            K.SCORES.mkdir(parents=True, exist_ok=True)
            python(CFR, EXPERIMENTS / "t69_score.py", "part", K.SCORES / name, K.json_of(seed), K.source(seed, arm), seed, arm, seconds=3, what=f"score {name}")


def as_in_61():
    """Arm a on 68386 against topic 61's stored part: policies of every 100th pass as bytes, readings as text"""
    import csv
    new, old, read = K.stem(K.OLD, "a"), K.stem(K.OLD, "a", K.T61 / "parts"), []
    for f in (new, old):
        m, x = json.load(open(f"{f}.json")), open(f"{f}.f64", "rb").read()
        size = 8 * m["infosets"] * m["actions"]
        read.append(({tuple(k): x[j * size:(j + 1) * size] for j, k in enumerate(m["index"])}, [[r[c] for c in ("seed", "t", "level", "norm_bites", "moved20", "spread", "average")] for r in csv.DictReader(open(f"{f}.csv"))]))
    (p, r), (q, s) = read
    good = len(p) == 38 and all(x == q[k] for k, x in p.items()) and r == s and len(r) > 200
    n = [int(float(x["drop"])) for x in csv.DictReader(open(K.SCORES / f"{K.OLD}-a.csv")) if (x["who"], x["t"]) == ("net", str(K.LAST))]
    print(f"{'ok  ' if good and n == [28, 32] else 'FAIL'} arm a on {K.OLD} against topic 61's: {len(p)} policies and {len(r)} readings {'the same bit for bit' if good else 'NOT the same'}; dropped moves {n}")
    return good and n == [28, 32]


def first():
    ready()
    part(K.OLD, "a")
    if not as_in_61():
        raise SystemExit("arm a isn't topic 61's: stopping")
    for s in K.fresh()[:3]:
        part(s, "a")
    print("now t69_verdict.py stop")


def rest():
    ready()
    if not K.said("stop"):
        raise SystemExit("t69_verdict.py stop hasn't said go on")
    for s, arm in K.networks():
        part(s, arm)
    status()


def tables():
    ready()
    if missing := [f"{s}-{a}" for s, a in K.networks() if not K.there(s, a)]:
        raise SystemExit(f"networks first: {missing}")
    part(K.OLD, "ta")                                                       # only its scores: the policies are topic 61's
    for s, arm in K.tables():
        part(s, arm)
    status()


def again():
    good = [as_in_61()]
    for arm, k in AGAIN.items():
        s = K.fresh()[k]
        assert K.there(s, arm), (s, arm)
        if not K.there(s, arm, K.AGAIN):
            learn(K.stem(s, arm, K.AGAIN), s, arm, price(arm))
        a, b = (str(K.stem(s, arm, f)) for f in (K.PARTS, K.AGAIN))
        same = [open(a + e, "rb").read() == open(b + e, "rb").read() for e in (".f64", ".csv", ".json")]
        good.append(all(same))
        print(f"{'ok  ' if all(same) else 'FAIL'} {s}-{arm}: {os.path.getsize(a + '.f64') // 8:,} probabilities, readings and index {'the same bit for bit' if all(same) else f'NOT the same {same}'}", flush=True)
    print(f"{sum(good)} of {len(good)} the same")


def go():
    K.say("go", True)
    print("noted: the runs may begin")


def status():
    x = forecast()
    print(f"{sum(K.there(*p) for p in K.networks())} of {len(K.networks())} network parts, {sum(K.there(*p) for p in K.tables())} of {len(K.tables())} tables. Core-hours: spent {x[0] / 3600:.3f}, parts left {x[1] / 3600:.3f}, three parts again {x[2] / 3600:.3f}, "
          f"counts {x[3] / 3600:.3f}; in the end about {sum(x) / 3600:.3f} (forecast at most {K.AIM / 3600:g}, stop {K.MOST / 3600:g})")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 or sys.argv[1:2] in (["tests"], ["time"]) else ""
    stages = dict(freeze=freeze, tests=tests, known=known, time=time_, go=go, first=first, rest=rest, tables=tables, again=again, status=status)
    if what not in stages:
        sys.exit(__doc__)
    C.settle()
    METER = K.Meter(f"runs {what}")
    stages[what](*sys.argv[2:])
    METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {K.spent() / 3600:.3f} core-hours in all, {time.time() - C.BEGUN:.0f} s")
