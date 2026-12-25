"""Topic 56, step 2: the eight recipes on eight small games, with many games a round and with few. The runs

    python experiments/t56_small_runs.py test       a run of step 1 once more through this step's trainer file, bit for bit; the analysis on made-up numbers (t56_small_tables_tests.py)
    python experiments/t56_small_runs.py time       one game of each family in recipes 1 and 4, both kinds, one seed, 50 rounds and 150: a price for all runs. Prints no result
    python experiments/t56_small_runs.py run --go   the 256 runs. Then t56_small_tables.py tables and t56_small_recount.py
    python experiments/t56_small_runs.py again      two parts once more, compared bit for bit
    python experiments/t56_small_runs.py status

Plan and amendments 17 to 26: research_topics_6/56-how-many-games-for-a-verdict.md in claude-scratch. Games, games a round and the early round: t56_small_games.py. A PART is one recipe on one game in one
kind, seeds 1 and 2: HOME/small/GAME-{many|few}-rRECIPE.csv, .f64 and .json. The driver, with its rules for processes and quiet windows, is that of t56_runs.py; T56_CORES and T56_BESIDE mean the same.
Nothing starts that would probably cross 4.5 core-hours for both steps.
"""

import msvcrt
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import t56_runs as R                                                        # first
import t56_small_games as Z
import pandas as pd

S, HOME = R.S, R.HOME
S.MOST = 4.5 * 3600
R.LEARN = HOME / "bin/t56_small_learn.py"                                   # the pinned copy
assert R.LEARN.read_bytes() == (S.ROOT / "experiments/t56_small_learn.py").read_bytes(), "the trainer file isn't the pinned one"
PARTS, AGAIN, TIMES, SAME = HOME / "small", HOME / "small-again", HOME / "small-timing", HOME / "small-same"
KINDS = ("many", "few")


def table():
    """Of every small game: games a round of each kind, and the early round of `many`"""
    d = pd.read_csv(Z.KINDS)
    return {r["game"]: dict(many=4000, few=int(r["few"]), early=int(r["early"])) for r in d[d["size"] == "small"].to_dict("records")}


def part(game, kind, recipe, folder=PARTS):
    return folder / f"{S.json_of(game).stem.replace('.', 'p')}-{kind}-r{recipe}"      # no other dot in the name, or with_suffix would cut there


def job(game, kind, recipe, folder=PARTS, seeds=R.SEEDS, rounds=R.ROUNDS):
    p, t = part(game, kind, recipe, folder), table()[game]
    return dict(kind=f"{kind}-p{R.RECIPES[recipe - 1][1]}", out=p.with_suffix(".csv"),
                args=["train", p, S.json_of(game), seeds, rounds, f"{R.settings(recipe)},games:{t[kind]}", t["early"] if kind == "many" else 0])


def price(kind):
    x = [v["cpu"] for v in R.took().values() if v["kind"] == kind]
    return sum(x) / len(x) if x else 70 if kind.endswith("p4") else 20


R.price = price


def main_jobs():
    """Game by game, duel and signal in turn"""
    g = Z.games()
    return [job(x, k, r) for i in range(4) for x in (g[i], g[i + 4]) for k in KINDS for r in (3, 4, 7, 8, 1, 2, 5, 6)]


# ---------------------------------------------------------------- stages


def test(meter):
    g, r = S.games()[1], 5                                                  # a duel of step 1, one pass
    p = R.part(g, r, SAME)
    p.parent.mkdir(exist_ok=True)
    env = os.environ | dict(T56_CORE=str(R.CORES[0]), CUDA_VISIBLE_DEVICES="-1")
    subprocess.run([S.TORCH, "-B", "-W", "ignore", str(R.LEARN), "train", str(p), str(S.json_of(g)), R.SEEDS, str(R.ROUNDS), R.settings(r) + ",games:4000", "0"], check=True, stdout=subprocess.DEVNULL, creationflags=S.IDLE, env=env)
    same = [p.with_suffix(x).read_bytes() == R.part(g, r).with_suffix(x).read_bytes() for x in (".csv", ".f64")]
    print(f"{p.name} of step 1 through this step's file: readings and policies {'the same bit for bit' if all(same) else f'NOT the same {same}'}", flush=True)
    q = subprocess.run([sys.executable, "-B", str(S.ROOT / "experiments/t56_small_tables_tests.py")], creationflags=S.IDLE)
    meter.write()
    sys.exit(not all(same) or q.returncode)


def time_(meter):
    t = pd.read_csv(Z.TABLE)
    largest = [t[t.family == f].sort_values(["infosets", "nodes"]).game.iloc[-1] for f in S.FAMILIES]
    todo = [job(g, k, r, TIMES / str(n), "1", n) for g in largest for k in KINDS for r in (1, 4) for n in R.TIMED]
    for j in todo:
        j["out"].unlink(missing_ok=True)
    cpu = R.run(todo, meter, real=False)
    if cpu is None:
        return
    total = 0
    for g in largest:
        for k in KINDS:
            for r in (1, 4):
                a, b = (cpu[part(g, k, r, TIMES / str(n)).with_suffix(".csv")] for n in R.TIMED)
                each = (b - a) / (R.TIMED[1] - R.TIMED[0])
                start = a - R.TIMED[0] * each
                total += 4 * 4 * (2 * R.ROUNDS * each + start)
                print(f"{g}, {k}, recipe {r}: {1000 * each:.1f} ms a round, so {R.ROUNDS * each:.0f} core-seconds a run; {start:.1f} to start up")
    print(f"all 256 runs: {total / 3600:.2f} core-hours, every game priced as the one of its family with the most places; {total / 60 / 2:.0f} minutes with two processes; spent so far {S.spent() / 3600:.2f} of {S.MOST / 3600:g} for both steps")


def main(meter):
    if "--go" not in sys.argv:
        sys.exit("--go is missing")
    R.run(main_jobs(), meter)


def again(meter):
    g = Z.games()
    todo = [job(g[2], "few", 8, AGAIN), job(g[4], "many", 5, AGAIN)]        # a duel with four passes, a signal game with one
    if R.run(todo, meter):
        for j in todo:
            old, new = PARTS / j["out"].name, j["out"]
            same = [new.with_suffix(x).read_bytes() == old.with_suffix(x).read_bytes() for x in (".csv", ".f64", ".json")]
            print(f"{new.stem}: readings, kept policies and their list {'the same bit for bit' if all(same) else f'NOT the same: {same}'} ({len(new.read_text().splitlines()) - 1} readings, {new.with_suffix('.f64').stat().st_size // 8:,} numbers)")


def status(_=None):
    print(f"{sum(j['out'].exists() for j in main_jobs())} of 128 parts there, {S.spent() / 60:.1f} core-minutes; {R.allowed()[1]}; {R.quiet(90) or 'not quiet'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = {"test": test, "time": time_, "run": main, "again": again}
    if what not in (*stages, "status"):
        sys.exit(__doc__)
    S.G.idle()
    if what == "status":
        sys.exit(status())
    if rest := R.quiet(90):
        sys.exit(f"nothing is started: {rest}")
    S.pin(*R.CORES)
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time, step 1's included
    except OSError:
        sys.exit("another call of this driver is running")
    stages[what](S.Meter("small " + what))
