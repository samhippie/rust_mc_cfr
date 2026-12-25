"""Topic 64, "Practice too thin for a table" (pilot): the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t64_runs.py prepare   t64/bin (topic 55's trainer, t45_learn.py replaced by t64_trainer.py) and exact play as the trainer reads it. t64_games.py first
    python experiments/t64_runs.py tests     t64_tests.py, section by section, and t64_verdict.py test
    python experiments/t64_runs.py time      20 and 60 passes of each kind of run on bets 1-2, the scoring of kept policies, and the price of all 48. Prints no result
    python experiments/t64_runs.py run --go  stage 2: what is missing of the 24 parts and of the control's 6, each with its scores; refuses unless the tests held
    python experiments/t64_runs.py again     one part of each kind once more, compared bit for bit
    python experiments/t64_runs.py status

Plan and amendments: research_topics_7/64-practice-too-thin.md in claude-scratch. A part is one player with one pull on one game, seeds 1 and 2 side by side, 1,000 passes: HOME/parts/KIND-BETS-PLAYER-PULL.csv and
what stands in t64_learn.py; HOME/scores/ the same name. What is there isn't made again. One process at a time, each part under the lock of processor 22, which also ends the driver before the quiet hours.
Nothing starts that would probably take the runs and their scores over 0.7 core-hours.
"""

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t64_core as C

HERE = C.ROOT / "experiments"
LEARN, TESTS = HERE / "t64_learn.py", HERE / "t64_tests.py"
FILES = {"t29_learn.py": C.PINNED / "t29_learn.py", "t46_learn.py": C.PINNED / "t46_learn.py", "t51_learn.py": C.PINNED / "t51_learn.py", "t45_learn.py": HERE / "t64_trainer.py"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def took():
    f = C.HOME / "took.json"
    return json.loads(f.read_text()) if f.exists() else {}


def note(key, x):
    (C.HOME / "took.json").write_text(json.dumps(took() | {key: x}, indent=0))


def parts():
    """The thin games first, because the line rests on them, bet size by bet size; the control without a line last"""
    return [(k, b, p, a) for k in ("thin", "thick") for b in C.bets() for p in C.PLAYERS for a in C.PULLS] + [("thin", b, C.SLOW, a) for b in C.bets() for a in C.PULLS]


def name(kind, bet, player, pull):
    return C.stem_of(kind, bet, player, pull).name


def price(kind, player):
    """Core-seconds of a part and its scores, from `time`"""
    return took()["price"][f"{kind}-{'table' if player == C.SLOW else player}"]


def call(what, seconds, script, *args):
    with C.turn(seconds):
        begun = time.time()
        p = subprocess.run([C.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
    if p.returncode:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    METER.write()
    return p.stdout, time.time() - begun


def train(kind, bet, player, pull, folder="parts", passes=C.PASSES, more="", seconds=None):
    stem = C.stem_of(kind, bet, player, pull, folder)
    out = C.HOME / ("scores" if folder == "parts" else f"{folder}-scores") / f"{stem.name}.csv"
    if not out.exists():
        for f in (stem, out):
            f.parent.mkdir(parents=True, exist_ok=True)
        text = C.variant(kind, player, pull) + more
        short = passes < C.KEPT[0]                                          # nothing kept, so nothing to score: only for `time`
        said, wall = call(f"{folder}/{stem.name}", seconds or price(kind, player), LEARN, "train" if short else "part", stem, C.json_of(kind, bet), f"{C.exact_of(kind, bet)}.pt", ",".join(map(str, C.SEEDS)), passes, text, *([] if short else [out]))
        cpu = float(said.rsplit("cpu ", 1)[1])
        note(f"{folder}/{stem.name}/{passes}", cpu)
        print(f"  {time.strftime('%H:%M:%S')} {folder}/{stem.name}, {passes} passes: {cpu:.0f} core-seconds, {wall:.0f} s", flush=True)
    return stem


def prepare():
    C.BIN.mkdir(parents=True, exist_ok=True)
    frozen = (C.HOME / "parts").exists()
    for f, source in FILES.items():
        if (C.BIN / f).exists() and sha(C.BIN / f) == sha(source):
            continue
        assert not frozen, f"{f} is not what the parts were trained with"
        shutil.copyfile(source, C.BIN / f)
    (C.BIN / "sha256.txt").write_text("".join(f"{sha(C.BIN / f)}  {f}\n" for f in sorted(FILES)))
    for kind, bet in itertools.product(C.KINDS, C.bets()):
        if not (stem := C.exact_of(kind, bet)).with_suffix(".pt").exists():
            call(f"exact {kind} {bet}", 8, LEARN, "exact", stem, C.json_of(kind, bet))
    print((C.BIN / "sha256.txt").read_text() + f"{len(list((C.HOME / 'exact').glob('*.pt')))} games ready")


def tests():
    ok, now = True, {f: sha(C.BIN / f) for f in FILES}
    for section, seconds in ((("settings",), 5), (("off", "net"), 25), (("off", "table"), 25), (("touch", "thick", "net"), 20), (("touch", "thick", "table"), 20), (("touch", "thin", "net"), 30),
                             (("touch", "thin", "table"), 30), (("scores",), 40)):
        with C.turn(seconds):
            p = subprocess.run([C.TORCH, "-B", "-W", "ignore", str(TESTS), *section], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
        print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""), flush=True)
        ok &= p.returncode == 0
    p = subprocess.run([C.PYTHON, "-B", str(HERE / "t64_verdict.py"), "test"], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON)
    print(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""), flush=True)
    ok &= p.returncode == 0
    (C.HOME / "tested.json").write_text(json.dumps(dict(ok=ok, bin=now, verdict=sha(HERE / "t64_verdict.py"), core=sha(HERE / "t64_core.py"))))
    print("tests: " + ("ok" if ok else "FAIL"))
    sys.exit(not ok)


def time_():
    """Two lengths, so that the start-up falls out. The averaged weights run along from the first pass here, from pass 200 in the real runs, so the price is a little high"""
    prices, runs = {}, {}
    for kind, player in itertools.product(C.KINDS, C.PLAYERS):
        cpu = {}
        for passes in (20, 60):
            for f in (C.HOME / f"timing-{passes}", C.HOME / f"timing-{passes}-scores"):
                (f / f"{name(kind, '1-2', player, 0.045)}.csv").unlink(missing_ok=True)
            train(kind, "1-2", player, 0.045, f"timing-{passes}", passes, ",avg_from:0", 30)
            cpu[passes] = took()[f"timing-{passes}/{name(kind, '1-2', player, 0.045)}/{passes}"]
        a_pass = (cpu[60] - cpu[20]) / 40
        runs[kind, player] = cpu[20] + a_pass * (C.PASSES - 20)
        print(f"  {kind} {player}: {1000 * a_pass / 2:.1f} ms a pass and run, so about {runs[kind, player] / 2:.0f} core-seconds a run", flush=True)
    # what the kept passes add: kept policies, their readings and scores; 14 passes, 2 seeds, the last 13 with averages. Timed on the short thin part of the scoring test, which has 4 of them
    stem = C.HOME / "scoring/short"
    said, _ = call("scoring", 20, LEARN, "score", stem, C.json_of("thin", "2-4"), f"{C.exact_of('thin', '2-4')}.pt", C.HOME / "scoring/timed.csv")
    scoring = float(said.rsplit("cpu ", 1)[1])
    for kind, player in runs:
        prices[f"{kind}-{player}"] = runs[kind, player] + (scoring * 54 / 4 if kind == "thin" else 3)
    note("price", prices)
    total = sum(price(k, p) for k, _, p, _ in parts())
    print(f"scoring four policies of the thin game: {scoring:.1f} core-seconds with the start; allowed for it {scoring * 54 / 4:.0f} a thin part")
    print("24 parts and the control's 6, 60 runs, in core-minutes: " + ", ".join(f"{k} {6 * x / 60:.1f}" for k, x in prices.items()) + f"; together {total / 3600:.2f} core-hours. Limit {C.MOST / 3600:g}. Spent on games, tests and timing {C.spent() / 3600:.2f}")


def tested():
    f = C.HOME / "tested.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    if not d.get("ok") or d["bin"] != {f: sha(C.BIN / f) for f in FILES} or d["verdict"] != sha(HERE / "t64_verdict.py") or d.get("core") != sha(HERE / "t64_core.py"):
        sys.exit("the tests haven't been run with this trainer and these lines, or not all held")


def run():
    if "--go" not in sys.argv:
        sys.exit("--go is missing: stage 2 needs the lab session's word")
    tested()
    todo = [x for x in parts() if not (C.HOME / "scores" / f"{name(*x)}.csv").exists()]
    print(f"{len(todo)} parts to do, about {sum(price(k, p) for k, _, p, _ in todo) / 60:.0f} core-minutes", flush=True)
    for x in todo:
        used = sum(v for k, v in took().items() if k.startswith("parts/"))
        if used + price(x[0], x[2]) > C.MOST:
            sys.exit(f"STOP: this would cross {C.MOST / 3600:g} core-hours for the runs and their scores ({used / 3600:.2f} so far)")
        train(*x)
    print(f"all {len(parts())} parts trained and scored; {sum(v for k, v in took().items() if k.startswith('parts/')) / 3600:.2f} core-hours for them")


def again():
    ok = []
    for x in (("thin", "2-4", "net", 0.1), ("thin", "1-1", "table", 0.045), ("thick", "1-2", "net", 0.045), ("thick", "2-4", "table", 0.1), ("thin", "2-4", C.SLOW, 0.045)):
        a, b = train(*x, folder="again"), C.stem_of(*x)
        files = [f"{a}{e}" for e in (".f64", "-seen.i64")]
        same = [open(f, "rb").read() == open(f.replace(str(a), str(b)), "rb").read() for f in files]
        lines = [[line.rsplit(",", 1)[0] for line in open(f"{f}.csv")] for f in (a, b)]
        ok.append(all(same) and lines[0] == lines[1])
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {a.name}: policies, visits and {len(lines[0]) - 1} readings {'the same bit for bit' if ok[-1] else 'NOT the same'}")
    sys.exit(not all(ok))


def status():
    done = [x for x in parts() if (C.HOME / "scores" / f"{name(*x)}.csv").exists()]
    print(f"{len(done)} of {len(parts())} parts there; {C.spent() / 3600:.2f} core-hours for everything, {sum(v for k, v in took().items() if k.startswith('parts/')) / 3600:.2f} for the runs")


if __name__ == "__main__":
    calls = dict(prepare=prepare, tests=tests, time=time_, run=run, again=again, status=status)
    if len(sys.argv) < 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    C.settle()
    METER = C.Meter(sys.argv[1])
    try:
        calls[sys.argv[1]]()
    finally:
        METER.write()
        print(f"{METER.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
