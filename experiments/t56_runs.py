"""Topic 56, step 1: eight recipes, eight games, two seeds. The runs

    python experiments/t56_runs.py test       t56_tests.py, the trainer against those of topics 45 and 52, then t56_tables_tests.py, the analysis on made-up numbers
    python experiments/t56_runs.py time       the largest game of each family in recipes 1 and 4, one seed, 50 rounds and 150: seconds a round, and a price for all runs. Prints no result
    python experiments/t56_runs.py run --go   the 128 runs. Then t56_tables.py tables and t56_recount.py
    python experiments/t56_runs.py again      two runs once more, compared bit for bit
    python experiments/t56_runs.py status

Plan and amendments: research_topics_6/56-how-many-games-for-a-verdict.md in claude-scratch. Games: t56_games.py. Trainer: t56_learn.py with the pinned files in HOME/bin; layers of 64, 4,000 games a
round, 800 rounds, a copy after every 10th, the rate falling to a tenth, seeds 1 and 2 one after the other. A PART is one recipe on one game, both seeds: HOME/parts/GAME-rRECIPE.csv (readings), .f64
and .json (kept policies). What is there isn't made again, so every call can be ended and repeated.

PROCESSES. Idle priority, one thread and one logical processor each, no graphics card. As many as T56_CORES names processors (22 if it names none), or T56_BESIDE of them (1 if it isn't set) while
another session trains: a Python process whose command line names randbats9 or pokesim-learner, or a training log that is still being written. None while a training of topic 55 runs. This is looked
at before every start. Nothing starts that would probably cross 2.5 core-hours, everything of step 1 included.
QUIET. Nothing of ours runs in these windows. A part that wouldn't end two minutes before one, by the longest one of its kind so far and a fifth more, isn't started: the driver stops and says so.
A file HOME/stop ends it too, after the parts that run then.
"""

import json
import msvcrt
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t56_games as S                                                       # first
from t56_tables import RECIPES

import pandas as pd

HOME, LEARN = S.HOME, S.ROOT / "experiments/t56_learn.py"
PARTS, AGAIN, TIMES = HOME / "parts", HOME / "again", HOME / "timing"
SEEDS, ROUNDS, TIMED = "1,2", 800, (50, 150)
CORES = tuple(map(int, os.environ.get("T56_CORES", "22").split(",")))
QUIET = [("2026-12-25 09:20", "2026-12-25 11:20"), ("2026-12-25 15:15", "2026-12-25 16:45")]
TESTS = "duel_seed_9554.json,signal_seed_1809.json", "duel_seed_46681.json,signal_seed_39950.json"      # used games of topics 53 and 52


def part(game, recipe, folder=PARTS):
    return folder / f"{S.json_of(game).stem}-r{recipe}"


def settings(recipe):
    return "pull:{:g},passes:{},rate:{:g},share:{:g}".format(*RECIPES[recipe - 1])


def job(game, recipe, folder=PARTS, seeds=SEEDS, rounds=ROUNDS):
    p = part(game, recipe, folder)
    return dict(kind="p" + str(RECIPES[recipe - 1][1]), out=p.with_suffix(".csv"), args=["train", p, S.json_of(game), seeds, rounds, settings(recipe)])


def allowed():
    import t51_runs as R                                                    # only its look at the machine
    beside = min(len(CORES), int(os.environ.get("T56_BESIDE", "1")))
    there = R.trainers((*R.THEIRS, "t55_learn.py train"))
    if other := [p for p, line in there.items() if "t55_learn.py train" in line]:
        return 0, f"topic 55 trains ({', '.join(map(str, other))})"
    if there:
        return beside, f"a process of another session trains ({', '.join(map(str, there))})"
    if (p := R.log()) is not None:
        return beside, f"the training {p.parent.name} logs"
    return len(CORES), "nobody else trains"


def quiet(seconds):
    """Why something that takes this long may not start now, or None"""
    now = time.time()
    for a, b in QUIET:
        begin, end = (time.mktime(time.strptime(x, "%Y-%m-%d %H:%M")) for x in (a, b))
        if now < end and now + seconds > begin - 120:
            return f"quiet from {a[11:]} to {b[11:]}, and this could take {seconds:.0f} s"


def longest(kind):
    """Seconds by the clock a part of this kind may take"""
    x = [v["wall"] for v in took().values() if v["kind"] == kind]
    return 1.2 * max(x) if x else 200


def took():
    f = HOME / "took.json"
    return json.loads(f.read_text()) if f.exists() else {}


def price(kind):
    """Core-seconds of a part: the mean of the finished ones, else a guess"""
    x = [v["cpu"] for v in took().values() if v["kind"] == kind]
    return sum(x) / len(x) if x else {"p1": 30, "p4": 100}[kind]


def run(todo, meter, real=True):
    """The jobs in their order. True if all are there"""
    environ = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    running, why, said, last, seconds = {}, None, None, 0.0, {}
    for j in todo:
        j["out"].parent.mkdir(parents=True, exist_ok=True)
    while True:
        for out, (p, j, begun, _) in list(running.items()):
            if p.poll() is None:
                continue
            text = p.communicate()
            del running[out]
            if p.returncode or not out.exists():
                why = f"{out.stem} failed: {text[0][-300:]} {text[1][-1200:]}"
                continue
            cpu = seconds[out] = float(text[0].rsplit("cpu ", 1)[1])
            if real:
                (HOME / "took.json").write_text(json.dumps(took() | {f"{out.parent.name}/{out.stem}": dict(kind=j["kind"], cpu=cpu, wall=round(time.time() - begun, 1))}, indent=0))
                print(f"  {time.strftime('%H:%M:%S')} {out.stem}: {cpu:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)
        if time.time() - last > 5:
            meter.write()
            last = time.time()
        left = [j for j in todo if not j["out"].exists() and j["out"] not in running]
        if (why or not left) and not running:
            break
        if left and not why and (HOME / "stop").exists():
            why = f"asked to by {HOME / 'stop'}"
        if left and not why and len(running) < len(CORES) and (rest := quiet(longest(left[0]["kind"]))):
            why = f"{left[0]['out'].stem} isn't started: {rest}"
        if left and not why and len(running) < len(CORES):
            n, text = allowed()
            if (n, text) != said:
                said = n, text
                print(f"  {time.strftime('%H:%M:%S')} {text}: at most {n} of ours", flush=True)
            if len(running) < n:
                j = left[0]
                meter.write()
                end = S.spent() + sum(max(0, price(x["kind"]) - (time.time() - b)) for _, x, b, _ in running.values()) + price(j["kind"])
                if end > S.MOST:
                    why = f"{j['out'].stem} would probably cross {S.MOST / 3600:g} core-hours ({end / 60:.0f} core-minutes)"
                    continue
                core = next(c for c in CORES if c not in [x[3] for x in running.values()])
                p = subprocess.Popen([S.TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, j["args"])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=S.IDLE, env=environ | dict(T56_CORE=str(core)))
                running[j["out"]] = p, j, time.time(), core
                continue
        time.sleep(1 if running else 10)                                    # without a part of ours it waits for topic 55
    meter.write()
    there = sum(j["out"].exists() for j in todo)
    print(f"{there} of {len(todo)} parts there, {S.spent() / 60:.1f} core-minutes in all, {time.time() - S.G.BEGUN:.0f} s; " + (f"stopped: {why}" if why else "all done"), flush=True)
    return seconds if there == len(todo) else None


def main_jobs():
    """Game by game, duel and signal in turn, the dear recipes first"""
    g = S.games()
    return [job(x, r) for k in range(4) for x in (g[k], g[k + 4]) for r in (3, 4, 7, 8, 1, 2, 5, 6)]


# ---------------------------------------------------------------- stages


def test(meter):
    for python, script, args in ((S.TORCH, "t56_tests.py", TESTS), (sys.executable, "t56_tables_tests.py", ())):
        p = subprocess.run([python, "-B", "-W", "ignore", str(LEARN.with_name(script)), *args], creationflags=S.IDLE, env=os.environ | dict(T56_CORE=str(CORES[0]), CUDA_VISIBLE_DEVICES="-1"))
        meter.write()
        if p.returncode:
            sys.exit(f"{script} failed")


def time_(meter):
    t = pd.read_csv(S.TABLE)
    largest = [t[t.family == f].sort_values(["infosets", "nodes"]).game.iloc[-1] for f in S.FAMILIES]
    todo = [job(g, r, TIMES / str(n), "1", n) for g in largest for r in (1, 4) for n in TIMED]
    for j in todo:
        j["out"].unlink(missing_ok=True)
    cpu = run(todo, meter, real=False)
    if cpu is None:
        return
    whole = {}
    for g in largest:
        for r in (1, 4):
            a, b = (cpu[part(g, r, TIMES / str(n)).with_suffix(".csv")] for n in TIMED)
            each = (b - a) / (TIMED[1] - TIMED[0])
            whole[g, r] = ROUNDS * each, a - TIMED[0] * each               # one run, and starting up
            print(f"{g}, recipe {r}: {1000 * each:.1f} ms a round, so {ROUNDS * each:.0f} core-seconds a run; {a - TIMED[0] * each:.1f} to start up")
    # 64 parts with two runs each; a family's games are priced as its largest one
    total = sum(4 * 4 * (2 * run_ + start) for run_, start in whole.values())
    print(f"all 128 runs: {total / 3600:.2f} core-hours at most (every game priced as its family's largest); {total / 60 / 2:.0f} minutes with two processes, {total / 60 / 4:.0f} with four; spent so far {S.spent() / 3600:.2f} of {S.MOST / 3600:g}")


def main(meter):
    if "--go" not in sys.argv:
        sys.exit("the runs wait for the coordinating session's go: --go")
    run(main_jobs(), meter)


def again(meter):
    todo = [job(S.games()[1], 5, AGAIN), job(S.games()[5], 8, AGAIN)]       # a duel with one pass, a signal game with four
    if run(todo, meter):
        for j in todo:
            old, new = PARTS / j["out"].name, j["out"]
            same = [a.with_suffix(x).read_bytes() == b.with_suffix(x).read_bytes() for a, b in ((new, old),) for x in (".csv", ".f64", ".json")]
            print(f"{new.stem}: readings, kept policies and their list {'the same bit for bit' if all(same) else f'NOT the same: {same}'} ({len(new.read_text().splitlines()) - 1} readings, {new.with_suffix('.f64').stat().st_size // 8:,} numbers)")


def status(_=None):
    d = pd.DataFrame(took().values())
    if len(d):
        print(d.groupby("kind").agg(parts=("cpu", "size"), cpu=("cpu", "mean"), wall=("wall", "mean")).round(1).to_string())
    print(f"{sum(j['out'].exists() for j in main_jobs())} of 64 parts there, {S.spent() / 60:.1f} core-minutes; {allowed()[1]}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = {"test": test, "time": time_, "run": main, "again": again}
    if what not in (*stages, "status"):
        sys.exit(__doc__)
    S.G.idle()
    if what == "status":
        sys.exit(status())
    if rest := quiet(90):
        sys.exit(f"nothing is started: {rest}")
    S.pin(*CORES)
    HOME.mkdir(exist_ok=True)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    stages[what](S.Meter(what))
