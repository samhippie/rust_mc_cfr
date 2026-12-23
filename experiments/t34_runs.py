"""Topic 34: every draw spread evenly, and the strategy held still for H traversals per player

    python experiments/t34_runs.py tune       half B's 80 games with a chance share, 8 seeds: both of the lab's sampled rules with
                                              independent draws, +even:each, and +even:all with every H of HOLDS
    python experiments/t34_runs.py fresh      P1, P2, P2r, P3: topic 33's 194 games, 16 seeds; H from CHOSEN
    python experiments/t34_runs.py rare       P4: the 29 games whose median chance node is visited under 10 times in 10^6 nodes, 32 seeds
    python experiments/t34_runs.py kinds      E4's test on the fresh games: plain CFR, 5,000 full passes; a last iterate under 10^-12 of the
                                              payoff range means a pure equilibrium -> results/t34-kinds.csv
    python experiments/t34_runs.py short      added after seeing `fresh`: every draw spread with little or no hold, 8 seeds, on the fresh games
    python experiments/t34_runs.py budgets    a dozen of the fresh games at 10^6 and 10^8 nodes

Each writes results/t34-WHAT.csv.gz: the run CSV's columns at the end of the budget, with `config` naming the configuration. A
finished game and configuration is kept in HOME/runs and not run again. JOBS runs at a time at most (default 6), at idle priority. Before
each game `room` looks at how fast the learner's training on this machine is going, and takes fewer or waits when it has slowed down.
"""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = int(os.environ.get("JOBS", 6))                                       # before the imports: n16_runs sets it

import t27_noise
import t27_runs
import t33_runs

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t34")
LAB = HOME / "bin" / "lab-302d1a1+t34.exe"
LOGS = Path("C:/Users/Sam/repos/pokesim-learner/learn/runs")                # read only
LIMIT = 25.4                                                               # seconds an iteration of the training may take
LOAD = dict(jobs=JOBS, seen=0.0)
OLD, REC = "dcfr:2:0.5:1", "dcfr:2:0.5:1/predict"                          # E4's default, and the rule recommended since E5
HOLDS = [1, 10, 25, 100, 250, 1000]
CHOSEN = {OLD: 250, REC: 1000}                                             # from `tune` (results/t34-tables.md), set before `fresh`
OS = "os:0.6{}/predict"


def training():
    """The slower run's median over its last 4 iterations in seconds, or None if nothing has trained in the last 5 minutes"""
    out = []
    for p in LOGS.glob("*/log.jsonl"):
        if time.time() - p.stat().st_mtime < 300:
            at = [json.loads(x)["secs"] for x in p.read_text(encoding="utf-8").splitlines()[-5:]]
            out += [statistics.median(b - a for a, b in zip(at, at[1:]))] if len(at) == 5 else []
    return max(out, default=None)


def room():
    """How many runs at a time the training leaves room for: two fewer after each look above LIMIT, and none below 2 until it is back"""
    if time.time() - LOAD["seen"] > 110:                                   # 4 iterations and a bit
        now = training()
        while now and now > LIMIT:
            if LOAD["jobs"] > 2:
                LOAD["jobs"] -= 2
                print(f"  training at {now:.1f} s an iteration: {LOAD['jobs']} runs at a time", flush=True)
                break
            print(f"  training at {now:.1f} s an iteration: waiting", flush=True)
            time.sleep(110)
            now = training()
        LOAD["seen"] = time.time()
    return LOAD["jobs"]


def lab(game, config, nodes, seeds):
    """config: (rule, estimator, batch label)"""
    rule, est, batch = config
    key = hashlib.md5(" ".join(map(str, (game, rule, est, batch, nodes, seeds))).encode()).hexdigest()
    out = HOME / "runs" / key[:2] / f"{key}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        part.unlink(missing_ok=True)
        subprocess.run([str(LAB), "run", "--games", game, "--algos", rule, "--est", est, "--batch", batch, "--touches", str(nodes), "--first",
                        str(nodes), "--seeds", f"1-{seeds}", "--jobs", str(room()), "--out", str(part)],
                       check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
        part.replace(out)
    d = pd.read_csv(out)
    return d.sort_values("steps").groupby("seed", as_index=False).last().assign(config=" ".join(config), budget=nodes)


def held(h):
    return "1000" if h == 1 else f"1000/hold:{h}"


def tune():
    configs = []
    for rule in (REC, OLD):
        configs += [(rule, OS.format(""), "1000"), (rule, OS.format("+even:each"), "1000")]
        configs += [(rule, OS.format("+even:all"), held(h)) for h in HOLDS]
    return [(g, c, 10_000_000, 8) for g in t27_runs.half_b().index for c in configs]


def fresh_games():
    g = t33_runs.games()
    return g[g["set"] == "main"].game.tolist()


def fresh():
    """16 seeds where a verdict needs the configuration, 8 for those shown beside it"""
    configs = {("cfr", "es", "1"): 8, ("cfr", "es+even:each", "1"): 16, ("cfr", "es+even:opp", "30/hold:30"): 16}
    for rule in (REC, OLD):
        h = CHOSEN[rule]
        configs[rule, OS.format(""), "1000"] = configs[rule, OS.format("+even:each"), "1000"] = 16
        configs[rule, OS.format("+even:all"), held(h)] = 16
        configs.setdefault((rule, OS.format(""), held(h)), 16 if rule == OLD else 8)
    return [(g, c, 10_000_000, n) for g in fresh_games() for c, n in configs.items()]


def kinds():
    out = HOME / "kinds.csv"
    games = fresh_games()
    if not out.exists():
        subprocess.run([str(LAB), "run", "--games", ",".join(games), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", str(room()), "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
    d = pd.read_csv(out, comment="#").sort_values("steps").groupby("game").last()
    d["range"] = [float(np.ptp(t.value[t.kind == 0])) for t in map(t27_noise.tree_of, d.index)]
    d["last"] = d.nash_conv_last / d.range
    d["pure"] = d["last"] < 1e-12
    d[["steps", "nash_conv", "nash_conv_last", "range", "last", "pure"]].reset_index().to_csv(RESULTS / "t34-kinds.csv", index=False)
    print(f"kinds: {len(d)} games, {d.pure.sum()} pure, {d.seconds.sum() / 3600:.3f} core-hours")


def short():
    configs = [(rule, OS.format("+even:all"), held(h)) for rule, h in ((REC, 1), (OLD, 1), (OLD, 10))]
    return [(g, c, 10_000_000, 8) for g in fresh_games() for c in configs]


def rare_games():
    s = pd.read_csv(RESULTS / "t34-shares.csv")
    return s[(s.reach_chance > 1e-9) & (s.reach_visits_median < 100)].game.tolist()          # visits are for 10^7 nodes


def rare():
    configs = [("cfr", e, "1") for e in ("es", "es+common", "es+even:each", "es+even:each:depth", "es+even:opp:depth")]
    configs += [(REC, OS.format(e), "1000") for e in ("", "+common", "+even:each", "+even:each:depth", "+even:all:depth")]
    return [(g, c, 1_000_000, 32) for g in rare_games() for c in configs]


def dozen():
    """Three per family, at the quarter points of their sizes"""
    s = pd.read_csv(RESULTS / "t34-shares.csv").set_index("game").loc[fresh_games()]
    family = t33_runs.games().set_index("game").family
    out = []
    for _, x in s.groupby(family.reindex(s.index)):
        x = x.sort_values(["nodes"], kind="stable")
        out += [x.index[round(q * (len(x) - 1))] for q in (.25, .5, .75)]
    return out


def budgets():
    configs = [(REC, OS.format(""), "1000"), (REC, OS.format("+even:each"), "1000"), (REC, OS.format("+even:all"), held(CHOSEN[REC])),
               ("cfr", "es", "1"), ("cfr", "es+even:each", "1"), ("cfr", "es+even:opp", "30/hold:30")]
    return [(g, c, n, s) for n, s in ((1_000_000, 16), (100_000_000, 4)) for g in dozen() for c in configs]


if __name__ == "__main__":
    stages = dict(kinds=kinds, tune=tune, fresh=fresh, short=short, rare=rare, budgets=budgets)
    if len(sys.argv) < 2 or set(sys.argv[1:]) - set(stages):
        sys.exit(__doc__)
    for what in sys.argv[1:]:
        if what == "kinds":
            kinds()
            continue
        jobs, rows, start = stages[what](), [], time.time()
        for k, job in enumerate(jobs):
            rows.append(lab(*job))
            if k % 200 == 199:
                print(f"  {what}: {k + 1} of {len(jobs)}, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
        d = pd.concat(rows)
        d.to_csv(RESULTS / f"t34-{what}.csv.gz", index=False)
        print(f"{what}: {len(d)} runs, {d.seconds.sum() / 3600:.2f} core-hours", flush=True)
