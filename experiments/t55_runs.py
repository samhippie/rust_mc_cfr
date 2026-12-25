"""Topic 55: do small networks lose right answers at the 6v6 bot's training setting, and do odd opponents or a wider network help? The runs

    python experiments/t55_runs.py check     a stored run of topic 51's first version once more with the pinned trainer, compared bit for bit
    python experiments/t55_runs.py tests     t55_tests.py: the scoring on topic 51's stored runs, the deals and settings of the five arms
    python experiments/t55_runs.py a         arm a on all ten games. Then t55_tables.py first, which gives its hole factor and says whether d and e run
    python experiments/t55_runs.py bc        arms b and c, in any case
    python experiments/t55_runs.py time      thirty passes of arm e on the first game: seconds, and a price for d and e. Prints no result
    python experiments/t55_runs.py de        arms d and e, only if `first` said so
    python experiments/t55_runs.py again     one run of each arm that ran once more, compared bit for bit
    python experiments/t55_runs.py status

Plan and amendments: research_topics_6/55-does-the-bots-setting-unlearn.md in claude-scratch. Games: t55_games.py. Trainer: the pinned t45_learn.py through t55_learn.py; layers of 64, 49,880 games and 32 steps a pass,
rate 0.001 falling to a tenth, 1,000 passes, a copy after every 100th, seeds 1 and 2 side by side, averaged weights (0.99 from pass 200) beside. A part is one arm on one game:
HOME/parts/SEED-ARM.csv (readings) with .f64 and .json (kept policies), and HOME/scores/SEED-ARM.csv. What is there isn't made again, so every call can be ended and repeated.

PROCESSES. Idle priority, one thread and one core each (logical processors 16 and 18, or those T55_CORES names, by the coordinating session's word), no graphics card. Two at a time, or one
while another session trains: a Python process whose command line names randbats9 or pokesim-learner, or a training log that is still being written. This is looked at before every start. Nothing
starts that would probably cross 2.5 core-hours, everything of the topic included.
"""

import json
import msvcrt
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t55_games as S                                                       # first

HOME, LEARN = S.HOME, S.ROOT / "experiments/t55_learn.py"
PARTS, EXACT, SCORES, AGAIN, CHECK = (HOME / x for x in ("parts", "exact", "scores", "again", "check"))
SEEDS, PASSES, AVG = "1,2", 1000, "avg:0.99,avg_from:200"
ARMS = {"a": "alpha:0.045,share:0.05", "b": "alpha:0.1,share:0.05", "c": "alpha:0.1", "d": "alpha:0.045,share:0.05,odd:0.25", "e": "alpha:0.045,share:0.05,width:256"}
CORES = S.CORES
GUESS = {"exact": 25, "score": 10, "e": 400}                                # core-seconds of a part before any is timed; 100 for the other arms


def job(kind, out, args, needs=()):
    return dict(kind=kind, out=out, args=args, needs=needs)


def exact(seed):
    return job("exact", EXACT / f"{seed}.csv", ["exact", EXACT / str(seed), S.json_of(seed)])


def variant(arm):
    return f"{arm}={ARMS[arm]},games:{S.GAMES},{AVG}"


def train(seed, arm, folder=PARTS, passes=PASSES):
    return job(arm, folder / f"{seed}-{arm}.csv", ["train", folder / f"{seed}-{arm}", S.json_of(seed), EXACT / f"{seed}.pt", SEEDS, passes, variant(arm)], (EXACT / f"{seed}.csv",))


def score(seed, arm):
    return job("score", SCORES / f"{seed}-{arm}.csv", ["score", SCORES / f"{seed}-{arm}.csv", S.json_of(seed), EXACT / f"{seed}.pt", PARTS / f"{seed}-{arm}"], (PARTS / f"{seed}-{arm}.csv",))


def jobs(arms):
    seeds = S.draws()
    return [exact(s) for s in seeds] + [f(s, a) for a in arms for s in seeds for f in (train, score)]


# ---------------------------------------------------------------- the machine


def allowed():
    import t51_runs as R                                                    # only its look at the machine
    if there := R.trainers():
        return 1, f"a process of another session trains ({', '.join(map(str, there))})"
    if (p := R.log()) is not None:
        return 1, f"the training {p.parent.name} logs"
    return len(CORES), "nobody else trains"


def took():
    f = HOME / "took.json"
    return json.loads(f.read_text()) if f.exists() else {}


def price(kind, passes=PASSES):
    x = [v for k, v in took().items() if k.split("|")[0] == kind]
    return (sum(x) / len(x) if x else GUESS.get(kind, 100)) * passes / PASSES


def run(todo, meter, passes=PASSES):
    """The jobs in their order. True if all are there"""
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    running, why, said, last = {}, None, None, 0.0
    for j in todo:
        j["out"].parent.mkdir(parents=True, exist_ok=True)
    while True:
        for out, (p, j, begun, _) in list(running.items()):
            if p.poll() is None:
                continue
            text = p.communicate()
            del running[out]
            if p.returncode or not out.exists():
                why = f"{out.stem} ({j['kind']}) failed: {text[0][-300:]} {text[1][-1200:]}"
                continue
            cpu = float(text[0].rsplit("cpu ", 1)[1])
            if passes == PASSES:
                (HOME / "took.json").write_text(json.dumps(took() | {f"{j['kind']}|{out.parent.name}/{out.stem}": cpu}, indent=0))
            if j["kind"] not in ("exact", "score"):
                print(f"  {time.strftime('%H:%M:%S')} {out.stem}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
        if time.time() - last > 5:
            meter.write()
            last = time.time()
        left = [j for j in todo if not j["out"].exists() and j["out"] not in running]
        if (why or not left) and not running:
            break
        ready = [j for j in left if all(n.exists() for n in j["needs"])]
        if ready and not why and len(running) < len(CORES):
            n, text = allowed()
            if (n, text) != said:
                said = n, text
                print(f"  {time.strftime('%H:%M:%S')} {text}: at most {n} of ours", flush=True)
            if len(running) < n:
                j = ready[0]
                meter.write()
                end = S.spent() + sum(max(0, price(x["kind"], passes) - (time.time() - b)) for _, x, b, _ in running.values()) + price(j["kind"], passes)
                if end > S.MOST:
                    why = f"{j['out'].stem} would probably cross {S.MOST / 3600:g} core-hours ({end / 60:.0f} core-minutes)"
                    continue
                core = next(c for c in CORES if c not in [x[3] for x in running.values()])
                p = subprocess.Popen([S.TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, j["args"])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=S.IDLE, env=environ | dict(T51_CORE=str(core)))
                running[j["out"]] = p, j, time.time(), core
                continue
        time.sleep(1)
    meter.write()
    there = sum(j["out"].exists() for j in todo)
    print(f"{there} of {len(todo)} parts there, {S.spent() / 60:.1f} core-minutes in all, {time.time() - S.G.BEGUN:.0f} s; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return there == len(todo)


# ---------------------------------------------------------------- stages


def same(new, old, passes=None):
    """Readings without the last column (the time), and the kept policies; `passes`: only these of the new ones, in the old one's order"""
    a, b = ([x.rsplit(",", 1)[0] for x in open(f"{f}.csv")] for f in (new, old))
    m, k = (json.load(open(f"{f}.json")) for f in (new, old))
    size = 8 * m["infosets"] * m["actions"]
    x, y = (open(f"{f}.f64", "rb").read() for f in (new, old))
    pick = [i for i, (_, _, t) in enumerate(m["index"]) if passes is None or t in passes]
    policies = b"".join(x[i * size:(i + 1) * size] for i in pick) == y and [m["index"][i] for i in pick] == k["index"] and len(y) == len(pick) * size
    print(f"{new.name}: {len(a) - 1} readings {'the same bit for bit' if a == b else 'NOT the same'}, {len(pick)} kept policies ({len(y) // 8:,} numbers) {'the same bit for bit' if policies else 'NOT the same'}", flush=True)
    return a == b and policies


def check(meter):
    """Topic 51's first draw of its first version, arm `share`, through this topic's own file"""
    seed, old = 46302, S.OLD / "parts/46302-5-3-share"
    settings = json.load(open(f"{old}.json"))["variant"]
    assert settings == "share=alpha:0.027,share:0.05,games:49880,avg:0.99,avg_from:200", settings
    j = job("check", CHECK / f"{old.name}.csv", ["train", CHECK / old.name, S.json_of(seed, S.OLD), S.OLD / f"exact/{seed}-5-3.pt", SEEDS, PASSES, settings])
    if run([j], meter) and not same(CHECK / old.name, old, range(100, 1001, 100)):
        sys.exit("STOP: the pinned trainer doesn't give topic 51's run")


def tests(meter):
    p = subprocess.run([S.TORCH, "-B", "-W", "ignore", str(LEARN.with_name("t55_tests.py")), *map(variant, ARMS)], creationflags=S.IDLE, env=os.environ | dict(T51_CORE=str(CORES[0]), CUDA_VISIBLE_DEVICES="-1"))
    meter.write()
    sys.exit(p.returncode)


def go():
    f = HOME / "go.json"
    return f.exists() and json.loads(f.read_text())["go"]


def time_(meter):
    s, passes = S.draws()[0], 30
    j = train(s, "e", HOME / "timing", passes)
    j["out"].unlink(missing_ok=True)
    before = meter.seconds()
    if run([j], meter, passes):
        cpu = meter.seconds() - before
        whole = {a: sum(price(a) if a != "e" else cpu * PASSES / passes for s in S.draws() if not (PARTS / f"{s}-{a}.csv").exists()) for a in "de"}
        print(f"arm e, both seeds: {cpu:.0f} core-seconds for {passes} passes with the start-up, so at most {cpu * PASSES / passes:.0f} a game; d and e at most {sum(whole.values()) / 60:.0f} core-minutes, {S.spent() / 60:.0f} are spent of {S.MOST / 60:.0f}")


def again(meter):
    """Another game for every arm"""
    todo = [train(s, a, AGAIN) for s, a in zip(S.draws()[2::2] + S.draws()[1:2], ARMS) if (PARTS / f"{s}-{a}.csv").exists()]
    if run(todo, meter):
        ok = [same(AGAIN / j["out"].stem, PARTS / j["out"].stem) for j in todo]
        print(f"{sum(ok)} of {len(ok)} the same bit for bit")


def status():
    print({a: sum((SCORES / f"{s}-{a}.csv").exists() for s in S.draws()) for a in ARMS}, f"games scored; {S.spent() / 60:.1f} core-minutes; {allowed()[1]}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("check", "tests", "a", "bc", "time", "de", "again", "status"):
        sys.exit(__doc__)
    S.G.idle()
    if what == "status":
        sys.exit(status())
    if what in ("time", "de") and not go():
        sys.exit("t55_tables.py first hasn't said that d and e may run")
    S.pin(*CORES)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    m = S.Meter(what)
    {"check": check, "tests": tests, "time": time_, "again": again}.get(what, lambda m: run(jobs(what), m))(m)
