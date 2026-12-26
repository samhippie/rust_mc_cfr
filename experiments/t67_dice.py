"""Topic 67, part 2: how small can a dice game be that stalls the sampled rule? The runs                (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t67_dice.py names      no result: are the copies' names unused? Searches the used-games pages and every file in results
    python experiments/t67_dice.py info       size of the 18 games -> results/t67-dice-games.csv
    python experiments/t67_dice.py time       seed 1 of the plain games and of one copy each, kept, and a price for the rest
    python experiments/t67_dice.py run        what is missing of the 144 runs -> results/t67-dice.csv
    python experiments/t67_dice.py again      two runs once more, compared bit for bit but for the time

GAMES. liars-dice:S for S = 4, 3, 2, plain and with +mistake:100:0.5:SEED, seeds 63001 to 63005. RUNS (amendment 7): topic 35's stored program, rule dcfr:2:0.5:1, batch 1000/hold:10, sampling seeds 1 to 4, one path or every move
of one player, one run a seed, read at 10^4, 10^4.5 ... 10^8 nodes. One file a run in HOME/dice; what is there isn't made again.
"""

import csv
import gzip
import re
import sys
import time

import t67_core as C

RULE, BATCH, EST = "dcfr:2:0.5:1", "1000/hold:10", {"one": "os:0.6+even:all/predict", "every": "es+even:opp/predict"}
SIDES, COPIES, SEEDS = (4, 3, 2), (63001, 63002, 63003, 63004, 63005), (1, 2, 3, 4)
MARKS = [round(10 ** (4 + k / 2)) for k in range(9)]
KEEP = ["game", "way", "seed", "reading", "target", "touches", "steps", "seconds", "nash_conv", "nash_conv_last", "value"]
PAGES = "C:/Users/Sam/repos/claude-scratch/wiki/games"
PART = 50                                                                  # seconds after which the lock is let go


def game(sides, copy=None):
    return f"liars-dice:{sides}" + (f"+mistake:100:0.5:{copy}" if copy else "")


GAMES = [game(s, c) for s in SIDES for c in (None, *COPIES)]
JOBS = [(g, w, s) for g in GAMES for s in SEEDS for w in EST]
assert len(GAMES) == 18 and len(JOBS) == 144 and len(MARKS) == 9 and not C.HELD & set(GAMES)


def names():
    """Any game with one of the five numbers, and any dice game with a loss of 100"""
    from pathlib import Path
    number, dice, found, near, files = re.compile(rb"[A-Za-z0-9:+=.\-]*6300[1-5](?![0-9])[A-Za-z0-9:+=.\-]*"), re.compile(rb"liars-dice[A-Za-z0-9:+=.\-]*mistake:100[A-Za-z0-9:+=.\-]*"), {}, set(), 0
    with C.lock(60):
        for p in [*Path(PAGES).glob("used-games*.md"), *(x for x in C.RESULTS.rglob("*") if x.is_file() and x.suffix not in (".png",) and not x.name.startswith("t67"))]:
            text = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
            files += 1
            for x in number.findall(text):
                if b":" in x:                                               # a number inside a name, not a count or a decimal
                    found.setdefault(x.decode(), set()).add(p.name)
            near |= {x.decode() for x in dice.findall(text)}
    print(f"{files} files searched. Names with 63001 to 63005: {({k: sorted(v)[:3] for k, v in found.items()}) or 'none'}")
    print("dice games with a loss of 100 in them:", sorted(near) or "none")
    clash = [k for k in found if "mistake" in k and "liars-dice" in k]
    C.write(C.HOME / "names.txt", "free\n" if not clash else f"used: {clash}\n")
    print("the 15 copies are unused" if not clash else f"USED: {clash}. Stop")


def free():
    f = C.HOME / "names.txt"
    if not f.exists() or f.read_text().strip() != "free":
        sys.exit("run `names` first; it has to say that the copies are unused")


def info():
    free()
    rows, took = [], 0.0
    with C.lock(10):
        for g in GAMES:
            sec, text = C.program("info", g, text=True)
            took += sec
            head, line = [x.split(", ") if ", " in x else x.split(",") for x in text.strip().splitlines()[:2]]
            rows.append(dict(zip(head, line)))
    C.note("info", took)
    with open(C.RESULTS / "t67-dice-games.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(*[", ".join(r.values()) for r in [dict(zip(rows[0], rows[0])), *rows]], sep="\n")


def file(job, folder="dice"):
    g, way, seed = job
    return C.HOME / folder / f"{g.replace(':', '-').replace('+', '_')}_{way}_{seed}.csv"


def one(job, folder="dice"):
    """One run, one file; its core-seconds, 0 if it was there"""
    g, way, seed = job
    out = file(job, folder)
    if out.exists():
        return 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    part.unlink(missing_ok=True)
    sec, _ = C.program("run", "--games", g, "--algos", RULE, "--est", EST[way], "--batch", BATCH, "--touches", MARKS[-1], "--first", MARKS[0], "--points", 2, "--seeds", seed, "--jobs", 1, "--out", part)
    read(part, job)
    part.replace(out)
    C.note(f"{folder}/{out.stem}", sec)
    return sec


def read(path, job):
    """The nine readings of one run, checked: the right game, rule, seed, one row for every mark, none before it"""
    g, way, seed = job
    rows = [r for r in csv.DictReader(open(path, newline="")) if not r["run_id"].startswith("#")]
    rows.sort(key=lambda r: int(r["touches"]))
    assert len(rows) == 9 and all(r["game"] == g and r["estimator"] == EST[way] and int(r["seed"]) == seed and r["rule"].startswith(RULE) and "predict" not in r["rule"] for r in rows), (path, len(rows), rows[0])
    for k, (r, m) in enumerate(zip(rows, MARKS)):
        assert m <= int(r["touches"]) and (k == 8 or int(r["touches"]) < MARKS[k + 1]), (path, m, r["touches"])
        r.update(way=way, reading=k + 1, target=m)
    return rows


def work(jobs, each=8.0):
    """In turns of under a minute, so that another one waiting for the lock gets it"""
    jobs, took, n = [j for j in jobs if not file(j).exists()], {}, 0
    while jobs:
        with C.lock(PART + each):
            begun = time.time()
            while jobs and time.time() - begun < PART:
                C.leave_if_quiet(2 * each)
                took[jobs[0]] = one(jobs[0])
                jobs.pop(0)
                n += 1
        print(f"  {time.strftime('%H:%M:%S')} {n} done, {len(jobs)} to go, {C.spent() / 60:.1f} core-minutes in all", flush=True)
    return took


def timed():
    free()
    first = [(game(s, c), w, 1) for s in SIDES for c in (None, COPIES[0]) for w in EST]
    work(first)
    cost = {j: float(read(file(j), j)[-1]["seconds"]) for j in first}
    for (g, w, _), s in cost.items():
        print(f"{s:6.1f} s  {g} {w}")
    total = sum(s * 4 * (1 if "+" not in g else 5) for (g, _, _), s in cost.items())
    print(f"all 144 runs: about {total / 3600:.3f} core-hours; spent so far {C.spent() / 3600:.3f}")


def run():
    free()
    work(JOBS)
    with open(C.RESULTS / "t67-dice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KEEP, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for j in JOBS:
            w.writerows(read(file(j), j))
    print(f"t67-dice.csv: {len(JOBS)} runs, {9 * len(JOBS)} rows; {C.spent() / 3600:.3f} core-hours in all")


def again():
    ok = []
    for j in ((game(4, COPIES[1]), "one", 3), (game(3), "every", 2)):
        with C.lock(20):
            one(j, "dice-again")
        a, b = ([{k: v for k, v in r.items() if k != "seconds"} for r in read(file(j, f), j)] for f in ("dice", "dice-again"))
        ok.append(a == b)
        print(f"{'ok  ' if a == b else 'FAIL'} {j}: nine readings {'the same bit for bit' if a == b else 'NOT the same'} but for the time")
    sys.exit(not all(ok))


if __name__ == "__main__":
    stages = dict(names=names, info=info, time=timed, run=run, again=again)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(f"dice {sys.argv[1]}")
    stages[sys.argv[1]]()
