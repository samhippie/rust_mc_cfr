"""E12: the open questions after E11

big      Do restarts help big games later on? E11's six games of 0.3 to 8.4 million nodes, run
         5 to 25 times longer than E11's 2,000 iterations, with every restart check logged.
chaos    Can a bad restart be predicted? First, how far a run's result moves under a tiny
         perturbation alone: `/initial:F` with F a few parts in 10^12 below 1 scales the
         regrets once, after the first iteration. `pdcfr+` and the restart rule, four
         perturbations each, on the 192 mixed games at 5,000 iterations.
caps     Then each restart's own effect: the restart rule with `/cap:K` stops after K
         restarts, so cap K against cap K - 1 is restart K's effect when it is the last.
         Every K up to the uncapped run's count, on the 192 mixed games at 5,000 iterations,
         with every check logged.
triggers Is there a version without exact checks? With full passes, restarts from the average
         decided by the regret bound (`/trigger:bound`) or on a doubling schedule
         (`/trigger:double`), against exact checks without extrapolation (which no cheap
         trigger can vouch for), on the 192 mixed games at 5,000 iterations.
sampled  And under sampling: the recommended sampled rule, `dcfr:2:0.5:1/predict` with outcome
         sampling, the predictive baseline and batch 1,000, against the same with restarts
         from the average decided by exact checks (each costs two passes over the tree,
         counted in the nodes budget) or by doubling. E5's 16-game panel, seeds 1-5, 10^8
         nodes.
long     Why do some flat games resist restarts? The 14 of E11's 69 stalled games that
         neither restart rule solves by 50,000 iterations, run to a million: `pdcfr+` and
         the restart rule, two at a time.
rescale  A try at the freeze a restart caused on liar's dice with two dice against one (see
         big): the restart rule with `/rescale`, on that game to 20,000 iterations with
         every check logged, and on the 192 mixed games at 5,000.
unfloored  Is the floor what makes PDCFR+'s last iterate cycle on the hard games? PDCFR+'s
         exponents without the floor, negative regrets discounted with beta 0.5, 0 or not at
         all, on the 14 hard games to 100,000 iterations.
mass     Restarts with a larger regret sum (a smaller step), against the cycle: the restart
         rule with `/mass:K` for K = 1.5, 3 and 10 on the 14 hard games to 100,000
         iterations, every check logged, and with K = 3 on the 192 mixed games at 5,000;
         then the same with the mass only where the iterate is R times worse than the
         candidate (`/mass:3:100`, `/mass:10:100`, `/mass:3:30`), and the first and last of
         those on the 192 mixed games.
halfpredict  PDCFR+ with half its prediction (`guess:cur:1:0.5`), alone and under the
         restart rule, on the 14 hard games to 100,000 iterations and on the 192 mixed
         games at 5,000; then the restart rule with half the prediction and `/mass:3:100`
         together, the same way; the restart rule with 0, 1/8, 1/4 and 3/4 of the
         prediction and `pdcfr+` with 0 and 1/4 of it on the 192 mixed games; `pdcfr+`
         and the restart rule with half the prediction, and the restart rule with a
         quarter (half A's choice), on E11's 69 stalled games to 50,000 iterations; and
         the last on the 14 hard games to 100,000.

bigscale The six big games as in `big`, with the scaled predictions: the restart rule with a
         quarter and with half of the prediction, and `pdcfr+` with half.

    python experiments/e12.py big|chaos|caps|triggers|sampled|long|rescale|unfloored|mass|halfpredict|bigscale

Each part appends to its own results/e12-*.csv (and results/e12-*-events.csv) and skips runs
it already holds. `lab` runs below normal priority. With LAB set to a built `lab`, that one
is used and nothing is built (for when another run holds target/release/lab).
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

BASE = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10"
CHOSEN = BASE + "/sparse"
# (games, iterations): a budget per group, the largest games given the fewest
BIG = [(["liars-dice:sides=8", "goofspiel:6:order=fixed"], {"liars-dice:sides=8": 10_000, "goofspiel:6:order=fixed": 5_000}),
       (["leduc:ranks=10", "liars-dice:dice=2-1:sides=4", "leduc:ranks=13", "liars-dice:sides=7"],
        {"leduc:ranks=10": 50_000, "liars-dice:dice=2-1:sides=4": 50_000, "leduc:ranks=13": 20_000, "liars-dice:sides=7": 20_000})]
PERTURBATIONS = ["0.999999999999", "0.999999999998", "0.999999999997", "0.999999999996"]
TRIGGERS = ["pdcfr+/restart-avg:0.5:1.5/sparse", "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound",
            "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:double", "pdcfr+/restart-avg:0.5:1.5/trigger:bound"]
# E11's stalled games that neither restart rule brings to 1e-13 of the range by 50,000
# iterations (analysis/e12_resist.py's stalled()), smallest first
HARD = ["duel:seed=53", "leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=30", "leduc:bets=2-2", "signal:seed=34",
        "leduc+noise:0.1:953+skew:2:122", "duel:seed=27", "signal:seed=9", "signal:seed=63", "signal:seed=5", "duel:seed=51",
        "signal:seed=890+skew:1:891", "signal:seed=19"]
# the scaled predictions on the big games: the restart rule with a quarter and a half of
# the prediction, and `pdcfr+` with half
SCALED = ["pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse",
          "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "pdcfr+/guess:cur:1:0.5"]
SAMPLED_BASE = "dcfr:2:0.5:1/predict"
SAMPLED = [SAMPLED_BASE, SAMPLED_BASE + "/restart-avg:0.5:1.5", SAMPLED_BASE + "/restart-avg:0.5:1.5/trigger:double"]


def lab(games, rules, steps, out, jobs, events=None, background=False):
    args = [e5.LAB, "run", "--jobs", str(jobs), "--games", ",".join(games), "--algos", ",".join(rules),
            "--est", "full", "--steps", str(steps), "--points", "4", "--out", str(out)]
    if events:
        args += ["--events", str(events)]
    if background:
        return subprocess.Popen(args, stdout=subprocess.DEVNULL, cwd=ROOT)
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def chunks(games, size=24):
    for start in range(0, len(games), size):
        yield games[start:start + size], min(start + size, len(games))


def big(rules=("pdcfr+", BASE, CHOSEN), name="e12-big"):
    """Each run on its own (a budget per game), four at a time, longest first; each writes
    its own part files, merged at the end"""
    import queue
    import threading
    budgets = {}
    for _, group in BIG:
        budgets.update(group)
    # millions of node visits, roughly: the order to start them in
    nodes = {"liars-dice:sides=8": 8.4, "goofspiel:6:order=fixed": 2.7, "liars-dice:sides=7": 1.6, "leduc:ranks=13": 1.2,
             "leduc:ranks=10": 0.52, "liars-dice:dice=2-1:sides=4": 0.33}
    runs = sorted(((g, r) for g in budgets for r in rules), key=lambda gr: -nodes[gr[0]] * budgets[gr[0]])
    parts = RESULTS / f"{name}-parts"
    parts.mkdir(exist_ok=True)
    todo = queue.Queue()
    for i, run in enumerate(runs):
        todo.put((i, run))

    def worker():
        while True:
            try:
                i, (game, rule) = todo.get_nowait()
            except queue.Empty:
                return
            lab([game], [rule], budgets[game], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
            print(f"  {game} {rule}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(int(e5.JOBS))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [(f"{name}.csv", ".csv"), (f"{name}-events.csv", "-events.csv")]:
        lines = []
        for i in range(len(runs)):
            path = parts / f"{i}{suffix}"
            if path.exists():
                text = path.read_text().splitlines()
                lines += text[1:] if lines else text
        (RESULTS / out).write_text("\n".join(lines) + "\n")


def chaos():
    games = sorted(e5.mixed_games().index)
    rules = [f"pdcfr+/initial:{f}" for f in PERTURBATIONS] + [f"{CHOSEN}/initial:{f}" for f in PERTURBATIONS]
    for chunk, done in chunks(games):
        lab(chunk, rules, 5000, RESULTS / "e12-chaos.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)


def caps():
    import pandas as pd
    games = sorted(e5.mixed_games().index)
    # how many restarts each game's uncapped run makes (E11's runs, logged again here)
    for chunk, done in chunks(games):
        lab(chunk, [CHOSEN], 5000, RESULTS / "e12-caps.csv", e5.JOBS, events=RESULTS / "e12-caps-events.csv")
        print(f"  uncapped: {done} of {len(games)} games", flush=True)
    events = pd.read_csv(RESULTS / "e12-caps-events.csv")
    events = events[events.rule == CHOSEN]
    counts = events[events.kind.isin(["average", "extrapolated"])].groupby("game").size().reindex(games, fill_value=0)
    # one lab call per cap, over the games that restarted at least that often
    for k in range(0, int(counts.max()) + 1):
        todo = [g for g in games if counts[g] >= k]
        for chunk, done in chunks(todo):
            lab(chunk, [f"{CHOSEN}/cap:{k}"], 5000, RESULTS / "e12-caps.csv", e5.JOBS, events=RESULTS / "e12-caps-events.csv")
        print(f"  cap {k}: {len(todo)} games", flush=True)


def triggers():
    games = sorted(e5.mixed_games().index)
    for chunk, done in chunks(games):
        lab(chunk, TRIGGERS, 5000, RESULTS / "e12-triggers.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)


def sampled():
    panel, _ = e5.panel_and_held_out()
    args = [e5.LAB, "run", "--jobs", str(e5.JOBS), "--games", ",".join(panel), "--algos", ",".join(SAMPLED), "--est", "os/predict",
            "--batch", "1000", "--seeds", "1-5", "--touches", "100000000", "--points", "2", "--out", str(RESULTS / "e12-sampled.csv")]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
    # seed 1 again with every check logged, for the restart counts (to its own file, so the
    # runs above aren't skipped; it should match them exactly)
    args = [e5.LAB, "run", "--jobs", str(e5.JOBS), "--games", ",".join(panel), "--algos", ",".join(SAMPLED[1:]), "--est", "os/predict",
            "--batch", "1000", "--seeds", "1", "--touches", "100000000", "--points", "2", "--out", str(RESULTS / "e12-sampled-logged.csv"),
            "--events", str(RESULTS / "e12-sampled-events.csv")]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def long():
    lab(HARD, ["pdcfr+", CHOSEN], 1_000_000, RESULTS / "e12-long.csv", 2)


def rescale():
    lab(["liars-dice:dice=2-1:sides=4"], [CHOSEN + "/rescale"], 20_000, RESULTS / "e12-rescale-big.csv", 1,
        events=RESULTS / "e12-rescale-big-events.csv")
    games = sorted(e5.mixed_games().index)
    for chunk, done in chunks(games):
        lab(chunk, [CHOSEN + "/rescale"], 5000, RESULTS / "e12-rescale.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)


def unfloored():
    lab(HARD, ["dcfr:2.3:0.5:5/predict", "dcfr:2.3:0:5/predict", "dcfr:2.3:-:5/predict"], 100_000, RESULTS / "e12-unfloored.csv", 3)


def mass():
    lab(HARD, [f"{CHOSEN}/mass:{k}" for k in ("1.5", "3", "10")], 100_000, RESULTS / "e12-mass-hard.csv", 3,
        events=RESULTS / "e12-mass-hard-events.csv")
    games = sorted(e5.mixed_games().index)
    for chunk, done in chunks(games):
        lab(chunk, [CHOSEN + "/mass:3"], 5000, RESULTS / "e12-mass.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)
    lab(HARD, [f"{CHOSEN}/mass:{k}" for k in ("3:100", "10:100", "3:30")], 100_000, RESULTS / "e12-mass-cond-hard.csv", 3,
        events=RESULTS / "e12-mass-cond-hard-events.csv")
    for chunk, done in chunks(games):
        lab(chunk, [CHOSEN + "/mass:3:30", CHOSEN + "/mass:3:100"], 5000, RESULTS / "e12-mass-cond.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)


def halfpredict():
    rules = ["pdcfr+/guess:cur:1:0.5", "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse"]
    lab(HARD, rules, 100_000, RESULTS / "e12-halfpredict-hard.csv", 3)
    games = sorted(e5.mixed_games().index)
    for chunk, done in chunks(games):
        lab(chunk, rules, 5000, RESULTS / "e12-halfpredict.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)
    both = ["pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100"]
    lab(HARD, both, 100_000, RESULTS / "e12-combined-hard.csv", 3)
    for chunk, done in chunks(games):
        lab(chunk, both, 5000, RESULTS / "e12-combined.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)
    scales = [f"pdcfr+/guess:cur:1:{k}/restart-avg:0.5:1.5/extrapolate:10:10/sparse" for k in ("0.25", "0.75", "0.125", "0")]
    for chunk, done in chunks(games):
        lab(chunk, scales, 5000, RESULTS / "e12-halfscale.csv", e5.JOBS)
        lab(chunk, ["pdcfr+/guess:cur:1:0.25", "pdcfr+/guess:cur:1:0"], 5000, RESULTS / "e12-scale-plain.csv", e5.JOBS)
        print(f"  {done} of {len(games)} games", flush=True)
    import e11
    lab(e11.stuck_games(), rules, 50_000, RESULTS / "e12-halflong.csv", e5.JOBS)
    quarter = ["pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse"]
    lab(e11.stuck_games(), quarter, 50_000, RESULTS / "e12-quarterlong.csv", e5.JOBS)
    lab(HARD, quarter, 100_000, RESULTS / "e12-quarter-hard.csv", 3)


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if os.environ.get("LAB"):
        e5.LAB = os.environ["LAB"]
    else:
        subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    if part == "big":
        big()
    elif part == "chaos":
        chaos()
    elif part == "caps":
        caps()
    elif part == "triggers":
        triggers()
    elif part == "sampled":
        sampled()
    elif part == "long":
        long()
    elif part == "rescale":
        rescale()
    elif part == "unfloored":
        unfloored()
    elif part == "mass":
        mass()
    elif part == "halfpredict":
        halfpredict()
    elif part == "bigscale":
        big(SCALED, "e12-bigscale")
    else:
        raise SystemExit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
