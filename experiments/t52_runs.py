"""Topic 52: does training advice turn around when positions never come back? The runs

    python experiments/t52_runs.py test        t52_tests.py
    python experiments/t52_runs.py time        40 rounds of every kind on the first check's two games -> seconds a round, and a price for the whole topic. Prints no result
    python experiments/t52_runs.py check       the first check: 24 parts. Then t52_tables.py check
    python experiments/t52_runs.py control     one pass and four, trunks on the first ten games. Then t52_tables.py control
    python experiments/t52_runs.py first       the main part on the first five games; prints ONLY the spread of P1's difference between them, and whether to go on
    python experiments/t52_runs.py rest        the main part on the others; only if `first` said so
    python experiments/t52_runs.py merged      both seeds' kept policies averaged
    python experiments/t52_runs.py again       one part of each kind once more, compared bit for bit
    python experiments/t52_runs.py status

Plan and amendments: research_topics_5/52-disguises.md in claude-scratch. Games: t52_games.py. Trainer: t52_learn.py. Verdicts: t52_tables.py. Seeds 1 and 2, one after the other in one part.

A PART is one kind of run on one game: HOME/parts/GAME-{new|one}-gGAMES-wWIDTH-pPASSES-{trunk|branches|merged}.csv, with .pt, .f64 and .json beside it. Finished parts aren't made again,
so every call can be ended and repeated. The control's trunks with one pass are the main part's trunks of those games.

PROCESSES. As in topic 51, with its code (t51_runs.Machine): idle priority, one thread and one core each, no graphics card; four at most, two while the ML session's training logs, one of its
Python processes is there or others use more than two cores. A training without a level: nothing starts until ours have ended and it has done six more iterations. If the median of its last
six is more than 5% above its level, the driver stops. It also stops if the next part would probably cross 3.5 core-hours.
"""

import json
import msvcrt
import os
import subprocess
import sys
import time

import t52_games as S                                                       # first
import t51_runs as R                                                        # its rules for the machine; nothing of topic 51 is written

import pandas as pd

G, HOME, ROOT = S.G, S.HOME, S.ROOT
R.HOME, R.EARLY = HOME, (0, 0)
LEARN, TESTS, PARTS, AGAIN, TIMES = ROOT / "experiments/t52_learn.py", ROOT / "experiments/t52_tests.py", HOME / "parts", HOME / "again", HOME / "times"
SEEDS, ROUNDS, FIRST, CONTROL = "1,2", 800, 5, 10
SETTINGS = [(g, w) for g in (250, 1000, 4000) for w in (64, 256)]           # games a round, width
WEARS = {"new": 0, "one": 1}


def chosen():
    """The check's setting, written by t52_tables.py check"""
    return tuple(json.loads((HOME / "choice.json").read_text())["setting"])


def stem(game, wear, setting, passes, what, folder=PARTS):
    return folder / f"{S.json_of(game).stem}-{wear}-g{setting[0]}-w{setting[1]}-p{passes}-{what}"


def text(wear, setting, passes, gauge=0):
    return f"games:{setting[0]},width:{setting[1]},passes:{passes},one:{WEARS[wear]},gauge:{gauge}"


def trunk(game, wear, setting, passes, gauge=0, folder=PARTS, rounds=ROUNDS, seeds=SEEDS):
    p = stem(game, wear, setting, passes, "trunk", folder)
    return p.with_suffix(".csv"), (("gauge" if gauge else "trunk"), wear, *setting, passes), ("trunk", p, S.json_of(game), seeds, rounds, text(wear, setting, passes, gauge)), None


def branches(game, wear, setting, folder=PARTS):
    p, t = stem(game, wear, setting, 1, "branches", folder), stem(game, wear, setting, 1, "trunk")
    return p.with_suffix(".csv"), ("branches", wear, *setting, 1), ("branches", p, S.json_of(game), t.with_suffix(".pt"), SEEDS, text(wear, setting, 1)), t.with_suffix(".csv")


def merged(game, wear, setting):
    p, b = stem(game, wear, setting, 1, "merged"), stem(game, wear, setting, 1, "branches")
    return p.with_suffix(".csv"), ("merged", wear, *setting, 1), ("merged", p.with_suffix(".csv"), S.json_of(game), b), b.with_suffix(".csv")


def check_jobs():
    return [trunk(g, w, s, 4, gauge=1) for s in reversed(SETTINGS) for w in WEARS for g in reversed(S.FIRST)]


def control_jobs(setting):
    return [trunk(g, w, setting, p) for g in S.games()[:CONTROL] for p in (4, 1) for w in WEARS]


def main_jobs(setting, games):
    return [job for g in games for w in WEARS for job in (trunk(g, w, setting, 1), branches(g, w, setting))]


def took():
    f = HOME / "took.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["kind", "wear", "games", "width", "passes", "part", "cpu", "wall"])


def price(kind, d):
    """Core-seconds of a part of this kind: the mean of the finished ones, else from `time`"""
    what, wear, games, width, passes = kind
    x = d[(d.kind == what) & (d.wear == wear) & (d.games == games) & (d.width == width) & (d.passes == passes)].cpu
    if len(x):
        return float(x.mean())
    if what in ("merged", "time"):
        return 5
    per = json.loads((HOME / "price.json").read_text())
    a, b = (per[f"{wear}-{games}-{width}-{p}"] for p in (passes, 1))
    return 4 + 2 * (600 if what == "branches" else ROUNDS) * a + (2 * 10 * 15 * b if what == "gauge" else 0)


def run(todo, meter, most=None, timed=False):
    """The jobs in their order, as many at a time as Machine allows. True if all are there"""
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    machine, running, why, d, last = R.Machine(meter), {}, None, took(), 0.0
    for f in (PARTS, AGAIN, TIMES):
        f.mkdir(parents=True, exist_ok=True)
    while True:
        for out, (p, kind, begun, _) in list(running.items()):
            if p.poll() is None:
                continue
            said = p.communicate()
            del running[out]
            if p.returncode or not out.exists():
                why = f"{out.stem} failed: {said[0][-300:]} {said[1][-900:]}"
                continue
            row = dict(zip(("kind", "wear", "games", "width", "passes"), kind)) | dict(part=out.stem, cpu=float(said[0].rsplit("cpu ", 1)[1]), wall=round(time.time() - begun, 1))
            d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
            d.to_csv(HOME / "took.csv", index=False)
        if time.time() - last > 5:
            meter.write()
            last = time.time()
        n = min(machine.allowed(len(running)), most or 9)
        why = why or machine.stop
        left = [j for j in todo if not j[0].exists() and j[0] not in running]
        ready = [j for j in left if j[3] is None or j[3].exists()]
        if (why or not left) and not running:
            break
        if not why and ready and len(running) < n:
            out, kind, args, _ = ready[0]
            end = S.spent() + (0 if timed else sum(max(0, price(k, d) - (time.time() - b)) for _, k, b, _ in running.values()) + price(kind, d))
            if end > S.MOST:
                why = f"{out.stem} would probably cross {S.MOST / 3600:g} core-hours ({end / 60:.0f} core-minutes)"
                continue
            core = next(c for c in R.CORES if c not in [x[3] for x in running.values()])
            p = subprocess.Popen([G.TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=S.IDLE, env=environ | dict(T52_CORE=str(core)))
            running[out] = p, kind, time.time(), core
            continue
        time.sleep(0.3)
    meter.write()
    there = sum(j[0].exists() for j in todo)
    print(f"{there} of {len(todo)} parts there, {S.spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return there == len(todo)


# ---------------------------------------------------------------- stages


def test(meter):
    p = subprocess.run([G.TORCH, "-B", "-W", "ignore", str(TESTS)], text=True, capture_output=True, creationflags=S.IDLE)
    print(p.stdout[-9000:], p.stderr[-2000:])


def time_(meter):
    """One seed, 40 rounds and 80, so that starting up falls out; four processes as in the real runs"""
    todo = [(*trunk(g, w, s, p, folder=TIMES / str(n), rounds=n, seeds="1")[:1], ("time", w, *s, p), *trunk(g, w, s, p, folder=TIMES / str(n), rounds=n, seeds="1")[2:]) for s in SETTINGS for w in WEARS for g in S.FIRST for p in (4, 1) for n in (40, 80)]
    for n in (40, 80):
        (TIMES / str(n)).mkdir(parents=True, exist_ok=True)
    before = took()
    if not run(todo, meter, timed=True):
        return
    d = took().iloc[len(before):] if len(took()) > len(before) else took()[took().kind == "time"]
    d = d[d.kind == "time"].assign(game=lambda x: x.part.str.split("-(?:new|one)-", regex=True).str[0])
    assert len(d) == len(todo)
    each = d.groupby(["game", "wear", "games", "width", "passes"], sort=False).cpu.agg(lambda x: max((x.iloc[1] - x.iloc[0]) if x.iloc[1] > x.iloc[0] else x.iloc[0] - x.iloc[1], 1e-4) / 40)
    mean = each.groupby(["wear", "games", "width", "passes"]).mean()
    (HOME / "price.json").write_text(json.dumps({"-".join(map(str, k)): v for k, v in mean.items()}, indent=1))
    print((mean * 1000).round(1).unstack(["wear", "passes"]).to_string(), "\nmilliseconds a round, mean of the two games")
    prices()


def prices():
    e = took().iloc[0:0]
    check = sum(price(j[1], e) for j in check_jobs() if not j[0].exists())
    print(f"spent {S.spent() / 3600:.2f} core-hours, the rest of the check {check / 3600:.2f}")
    for s in SETTINGS:
        k = lambda what, w, p: price((what, w, *s, p), e)
        control = sum(CONTROL * (k("trunk", w, 4) + k("trunk", w, 1)) for w in WEARS)
        rest = sum(CONTROL * k("trunk", w, 1) + 2 * CONTROL * k("branches", w, 1) for w in WEARS)
        print(f"  {s[0]} games, width {s[1]}: control {control / 3600:.2f}, main part {rest / 3600:.2f}, whole topic {(S.spent() + check + control + rest) / 3600:.2f}")


def check(meter):
    run(check_jobs(), meter)


def control(meter):
    run(control_jobs(chosen()), meter)


def allowed(what):
    f = HOME / f"{what}.json"
    if not f.exists() or not json.loads(f.read_text())["go"]:
        raise SystemExit(f"`{what}` hasn't said that this may run")


def first(meter):
    allowed("control")
    if run(main_jobs(chosen(), S.games()[:FIRST]), meter):
        import t52_tables
        t52_tables.spread()


def rest(meter):
    allowed("control"), allowed("spread")
    run(main_jobs(chosen(), S.games()), meter)


def merged_(meter):
    run([merged(g, w, chosen()) for g in S.games() for w in WEARS], meter)


def again(meter):
    """One part of each kind once more: a gauge run, a trunk with four passes, branches with each kind of disguise"""
    s, g = chosen(), S.games()[FIRST - 1]
    todo = [trunk(S.FIRST[0], "new", s, 4, gauge=1, folder=AGAIN), trunk(g, "new", s, 4, folder=AGAIN), trunk(g, "new", s, 1, folder=AGAIN), branches(g, "new", s, folder=AGAIN), branches(g, "one", s, folder=AGAIN)]
    todo = [j for j in todo if (PARTS / j[0].name).exists()]
    run(todo, meter)
    for out, *_ in todo:
        old = PARTS / out.name
        same = [open(out).read() == open(old).read(), out.with_suffix(".f64").read_bytes() == old.with_suffix(".f64").read_bytes()]
        print(f"{out.stem}: {len(open(out).readlines()) - 1} lines {'the same bit for bit' if same[0] else 'NOT the same'}, policies {'the same bit for bit' if same[1] else 'NOT the same'}")


def status():
    d = took()
    print(d.groupby(["kind", "wear", "games", "width", "passes"]).agg(parts=("cpu", "size"), cpu=("cpu", "mean"), wall=("wall", "mean")).round(1).to_string())
    print(f"{S.spent() / 60:.1f} core-minutes; training: {R.log().parent.name if R.log() else 'none'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = {"test": test, "time": time_, "check": check, "control": control, "first": first, "rest": rest, "merged": merged_, "again": again}
    if what not in (*stages, "status", "prices"):
        sys.exit(__doc__)
    G.idle()
    if what in ("status", "prices"):
        sys.exit({"status": status, "prices": prices}[what]())
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    stages[what](S.Meter(what))
