"""Follow-up F3 of batch 7, "Which attacker finds the faults of a network that stands still?": the runs

    python experiments/f3_runs.py tests      f3_tests.py, section by section (exact, same, counts, learns; dropped has no line)
    python experiments/f3_runs.py all        game by game: the targets (topic 61's arm a again, compared with its stored runs bit for bit), then the five attackers. Prints times and prices, no result
    python experiments/f3_runs.py again      two parts once more, compared bit for bit
    python experiments/f3_runs.py starts     amendment 16: `fresh` twice more against each target, only after f3_starts.py's test
    python experiments/f3_runs.py starts-again   one part of that once more, compared bit for bit, the weights too
    python experiments/f3_runs.py status

Plan and amendments: research_topics_7/follow-ups.md in claude-scratch. HOME is F:/claude-hdd-scratch/rust_mc_cfr-lab/f3: targets/SEED.csv, .f64, .json (as topic 61's parts) and .pt (weights after passes 100 and
1,000, written last); parts/SEED-ARM.f64 and .json (the attackers' policies after passes 10, 25, 50, 100, 200, both seeds). What is there isn't made again. Processor 20 under its lock, which the trainer gives back
every 50 seconds; nothing starts that wouldn't end before the quiet hours, or that would probably cross 1.0 core-hours.
"""

import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import f3_core as F
import t61_runs as R                                                        # for `same`

C, HERE = F.C, F.C.ROOT / "experiments"
TOOK = F.HOME / "took.json"
GUESS = {"target": 86, "attack": 175, "again": 40, "test": 90, "starts": 66}


def price(kind):
    x = [v for k, v in (json.loads(TOOK.read_text()) if TOOK.exists() else {}).items() if k.split("|")[0] == kind]
    return sum(x) / len(x) if x else GUESS[kind]


def call(kind, what, script, *args, show=False):
    seconds = price(kind)
    if C.spent() + seconds > C.MOST:
        raise SystemExit(f"STOP: {what} would probably cross {C.MOST / 3600:g} core-hours ({C.spent() / 60:.1f} core-minutes are spent)")
    C.leave_if_quiet(seconds)
    begun = time.time()
    p = subprocess.run([C.TORCH, "-B", "-W", "ignore", str(HERE / script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, env=os.environ | C.ENVIRON | dict(T61_LOCK="1"))
    if p.returncode:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    cpu = float(p.stdout.rsplit("cpu ", 1)[1])
    TOOK.write_text(json.dumps((json.loads(TOOK.read_text()) if TOOK.exists() else {}) | {f"{kind}|{what}": cpu}, indent=0))
    METER.write()
    print(p.stdout.strip() if show else f"  {time.strftime('%H:%M:%S')} {what}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)


def tests():
    for part in ("exact", "same", "counts", "learns", "dropped"):
        call("test", part, "f3_tests.py", part, show=True)


def all_():
    for folder in (F.TARGETS, F.PARTS):
        folder.mkdir(parents=True, exist_ok=True)
    for s in C.draws():
        stem, old = F.TARGETS / f"{s}", F.T61 / f"parts/{s}-a"
        if not (F.TARGETS / f"{s}.pt").exists():
            call("target", f"target {s}", "f3_learn.py", "target", stem, C.json_of(s, home=F.T61), F.T61 / f"exact/{s}.pt")
        new, was = (json.loads(open(f"{x}.json").read()) for x in (stem, old))
        if not R.same(stem, old) or new != was:
            raise SystemExit(f"STOP: target {s} isn't topic 61's run")
        if missing := [a for a in F.ARMS if not (F.PARTS / f"{s}-{a}.json").exists()]:
            call("attack", f"attackers {s}", "f3_learn.py", "attack", F.PARTS, s, C.json_of(s, home=F.T61), f"{stem}.pt", *missing)
        if s == C.draws()[0]:
            print(f"  price: {(C.spent() + 9 * (price('target') + price('attack'))) / 3600:.2f} core-hours for all runs, tests included", flush=True)
    print("ten games: targets and attackers are there")


def again():
    F.AGAIN.mkdir(exist_ok=True)
    games, ok = C.draws(), []
    for s, arm in ((games[2], "copy+odd"), (games[6], "fresh")):
        if not (F.AGAIN / f"{s}-{arm}.json").exists():
            call("again", f"again {s}-{arm}", "f3_learn.py", "attack", F.AGAIN, s, C.json_of(s, home=F.T61), F.TARGETS / f"{s}.pt", arm)
        a, b = ((x / f"{s}-{arm}.f64").read_bytes() for x in (F.PARTS, F.AGAIN))
        ok.append(a == b and len(a) == 8 * 10 * 1160 * 3)
        print(f"  {'ok  ' if ok[-1] else 'FAIL'} {s}-{arm}: {len(a) // 8:,} numbers {'the same' if a == b else 'NOT the same'} bit for bit")
    sys.exit(not all(ok))


def starts():
    if not json.loads((F.HOME / "starts-tested.json").read_text())["go"]:
        sys.exit("f3_starts.py test comes first")
    F.STARTS.mkdir(exist_ok=True)
    for s in C.draws():
        if missing := [p for p in F.PAIRS if not (F.STARTS / f"{s}-{p}.json").exists()]:
            call("starts", f"starts {s}", "f3_learn.py", "starts", F.STARTS, s, C.json_of(s, home=F.T61), F.TARGETS / f"{s}.pt", *missing)
    print(f"{len(list(F.STARTS.glob('*.json')))} of {10 * len(F.PAIRS)} parts are there")


def starts_again():
    s, pair = C.draws()[1], F.PAIRS[1]
    folder = F.AGAIN / "starts"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / f"{s}-{pair}.json").exists():
        call("again", f"again starts {s}-{pair}", "f3_learn.py", "starts", folder, s, C.json_of(s, home=F.T61), F.TARGETS / f"{s}.pt", pair)
    same = {e: (F.STARTS / f"{s}-{pair}{e}").read_bytes() == (folder / f"{s}-{pair}{e}").read_bytes() for e in (".f64", ".pt")}
    print(f"  {'ok  ' if all(same.values()) else 'FAIL'} {s}-{pair}: bit for bit the same: {same}")
    sys.exit(not all(same.values()))


def status():
    print(f"{sum((F.TARGETS / f'{s}.pt').exists() for s in C.draws())} targets, {len(list(F.PARTS.glob('*.json')))} of {10 * len(F.ARMS)} attackers; {C.spent() / 3600:.2f} of {C.MOST / 3600:g} core-hours")


if __name__ == "__main__":
    calls = {"tests": tests, "all": all_, "again": again, "starts": starts, "starts-again": starts_again, "status": status}
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    C.settle()
    METER = C.Meter(sys.argv[1])
    calls[sys.argv[1]]()
    METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
