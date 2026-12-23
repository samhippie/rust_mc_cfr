"""Topic 33 (one kick on ordinary games): UCF with every regret sum multiplied once by 10

    python experiments/t33_runs.py ucf      UCF on tie-breaking copies 1 to 4 of the new games -> results/t33-ucf.csv.gz
    python experiments/t33_runs.py rest     UCF on copies 1 and 2 of the rest of topic 25's list, if P4 needs more games -> t33-rest.csv.gz
    python experiments/t33_runs.py kicks [ARM ...]   the kicks and late KEEP on copies 3 and 4 -> t33-kicks.csv.gz
    python experiments/t33_runs.py stuck [ARM ...]   UCF and the arms on copies 3 and 4 of the stuck games found by `rest` -> t33-stuck.csv.gz
    python experiments/t33_runs.py two      the two unsolved games, copies 6 to 10 -> t33-two.csv.gz, t33-track.csv.gz

Games: topic 25's list (results/t25-games.csv), on which no rule was run before: all duels, signal games and liar's dice and the first
40 Leduc games (set "main"), the first 10 of each other family ("other"), and the rest. A copy: every payoff times its own 1 + 1e-13 u,
u uniform in -1..1 (the seed is the copy's number), as in topic 21. NashConv is raw; the tables divide by the range and cut it.
Arms: "kick" = by 10 after iteration 5,000; "kick 1000"; "late KEEP" = growth from iteration 5,000, every one kept. For the two games also
"back" = the kick and every sum times 0.1 after iteration 6,000, and "back where left" = there times g'/(10 g), with g the infoset's pace
product in the kicked run and g' in the run without a kick. Parts are kept, so a stopped run goes on where it was.
"""
import hashlib
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import t21_half
import t21_runs
from t21_runs import LOW, ROOT, RULES, UCF

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t33")
PARTS = HOME / "parts"
LAB = t21_half.LAB
RUN = str(HOME / "bin" / "t21_run-dc5229b+t33.exe")
JOBS = int(os.environ.get("JOBS", 10))
AT = "1000,2000,3000,5000,7000,10000,14000,20000,35000,50000"
KICK = {"kick": ["--kick", "all", "5000", "10"], "kick 1000": ["--kick", "all", "1000", "10"], "back": ["--kick", "all", "5000", "10", "--kick", "all", "6000", "0.1"]}
MAIN = ["duel", "signal", "liars-dice"]


def games():
    d = pd.read_csv(ROOT / "results" / "t25-games.csv")
    main = d.family.isin(MAIN) | ((d.family == "leduc") & (d.groupby("family").cumcount() < 40))
    other = ~d.family.isin(MAIN + ["leduc"]) & (d.groupby("family").cumcount() < 10)
    return d.assign(set=np.where(main, "main", np.where(other, "other", "rest")))


def run(tree, arm, stem, extra=()):
    """One run's NashConv at the budgets AT"""
    if arm in RULES:
        p = subprocess.run([LAB, "run", "--jobs", "1", "--games", f"file:{tree}", "--algos", RULES[arm], "--est", "full", "--steps", AT.split(",")[-1], "--at", AT], capture_output=True, text=True, creationflags=LOW)
        if p.returncode:
            raise RuntimeError(f"{tree} {arm}: {p.stderr[-400:]}")
        d = pd.read_csv(io.StringIO(p.stdout), comment="#")
        # `lab run` prints more budgets than those asked for
        return d.assign(budget=d.steps)[["budget", "nash_conv", "nash_conv_last"]]
    p = subprocess.run([RUN, f"file:{tree}", UCF, AT, "1", str(stem), *KICK.get(arm, []), *map(str, extra)], capture_output=True, text=True, creationflags=LOW)
    if p.returncode:
        raise RuntimeError(f"{tree} {arm}: {p.stderr[-400:]}")
    d = pd.read_csv(f"{stem}.csv")
    for end in (".csv", ".bin"):
        Path(f"{stem}{end}").unlink()
    return d[["budget", "steps", "nash_conv", "nash_conv_last", "restarts"]]


def part(name, seed, arm):
    return PARTS / f"{hashlib.sha256(name.encode()).hexdigest()[:16]}-{seed}-{arm.replace(' ', '_')}.csv"


def one(job):
    name, seed, arms = job
    todo = [a for a in arms if not part(name, seed, a).exists()]
    if todo:
        stem = HOME / "trees" / f"{hashlib.sha256(name.encode()).hexdigest()[:16]}-{seed}-{os.getpid()}"
        tree = stem.with_suffix(".tree")
        span = t21_half.copy(name, seed, tree)
        for a in todo:
            t = time.time()
            d = run(tree, a, HOME / "runs" / f"{stem.name}-{a.replace(' ', '_')}")
            f = part(name, seed, a)
            d.assign(game=name, seed=seed, rule=a, range=span, wall=time.time() - t).to_csv(f.with_suffix(".part"), index=False)
            f.with_suffix(".part").replace(f)
        tree.unlink()
    return [pd.read_csv(part(name, seed, a)) for a in arms]


def stage(out, d, seeds, arms):
    t = time.time()
    d = d.sort_values("nodes", ascending=False)                                       # the slow ones first
    jobs = [(g, s, arms) for g in d.game for s in seeds]
    with ThreadPoolExecutor(JOBS) as pool:
        r = pd.concat([x for y in pool.map(one, jobs) for x in y], ignore_index=True)
    r = r.merge(d[["game", "family", "set"]], on="game")
    r.to_csv(ROOT / "results" / f"t33-{out}.csv.gz", index=False)
    print(f"{out}: {len(jobs) * len(arms)} runs, {time.time() - t:.0f} s here, {r.groupby(['game', 'seed', 'rule']).wall.first().sum() / 3600:.2f} core-hours", flush=True)


def level(d, cut=1e-13):
    """The score: the better of the answer and the last iterate, over the range, not below the cut"""
    return np.log10(np.maximum(np.minimum(d.nash_conv, d.nash_conv_last) / d.range, cut))


def at(d, budget):
    """Every run's row at a budget: the first one at or past it (a restart check may step over it)"""
    x = d[(d.budget >= budget) & (d.budget < budget + 6)].sort_values("budget")
    return x.drop_duplicates(["game", "seed", "rule"])


def stuck(d):
    """The games where UCF's copies 1 and 2 are both above 1e-8 of the range at 50,000"""
    x = at(d[(d.rule == "UCF") & d.seed.isin([1, 2])], 50000)
    low = x.assign(level=level(x)).groupby("game")["level"].min()
    return low[low > -8].index


def two():
    """The two unsolved games: the arms, and what the pace has done by iteration 6,000"""
    rows, tracks = [], []

    def go(job):
        g, s = job
        tree = t21_runs.tree(g, s)
        nodes = np.memmap(tree, np.uint8, "r")
        n = np.frombuffer(nodes[8:24].tobytes(), "<u8")
        v = np.frombuffer(nodes[40 + int(n[0]):40 + int(n[0]) + 17 * int(n[1])].tobytes(), np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]))
        ends = v["v"][v["k"] == 0]
        out, pace = [], {}
        for arm in ("none", "kick", "kick 1000", "back", "back where left"):
            stem = HOME / "runs" / f"{g}-{s}-{arm}".replace(" ", "_")
            extra = ["--track", 5000, "0,1000,1001,2000,5000"]
            if arm == "back where left":
                f = Path(f"{stem}.txt")
                f.write_text(" ".join(repr(float(x)) for x in pace["none"][1] / (10 * pace["kick"][1])))
                extra = [*KICK["kick"], "--kickby", f, 6000, *extra]
            d = run(tree, arm, stem, extra)
            b = np.fromfile(f"{stem}.track.bin", "<f8").reshape(5, 2, -1)
            pace[arm] = b[:, 1]
            out.append((d.assign(game=g, seed=s, rule=arm, range=ends.max() - ends.min()), b))
        base = out[0][1][:, 0]
        for (d, b), arm in zip(out, pace):
            on = (base > 0) & (b[:, 0] > 0)
            for k, o in enumerate((0, 1000, 1001, 2000, 5000)):
                q = np.log10(b[k, 0][on[k]] / base[k][on[k]])
                tracks.append({"game": g, "seed": s, "rule": arm, "offset": o, "low": np.quantile(q, .1), "median": np.median(q), "high": np.quantile(q, .9), "below_half": (q < np.log10(.5)).mean(), "above_twice": (q > np.log10(2)).mean()})
            rows.append(d)

    with ThreadPoolExecutor(JOBS) as pool:
        list(pool.map(go, [(g, s) for g in t21_runs.GAMES for s in (6, 7, 8, 9, 10)]))
    pd.concat(rows).to_csv(ROOT / "results" / "t33-two.csv.gz", index=False)
    pd.DataFrame(tracks).sort_values(["game", "seed", "rule", "offset"]).to_csv(ROOT / "results" / "t33-track.csv.gz", index=False)


if __name__ == "__main__":
    for x in ("parts", "trees", "runs"):
        (HOME / x).mkdir(parents=True, exist_ok=True)
    what, arms, d = sys.argv[1], sys.argv[2:], games()
    if what == "ucf":
        stage("ucf", d[d.set != "rest"], (1, 2, 3, 4), ["UCF"])
    elif what == "rest":
        stage("rest", d[d.set == "rest"], (1, 2), ["UCF"])
    elif what == "kicks":
        stage("kicks", d[d.set != "rest"], (3, 4), arms or ["kick", "late KEEP", "kick 1000"])
    elif what == "stuck":
        stage("stuck", d[d.game.isin(stuck(pd.read_csv(ROOT / "results" / "t33-rest.csv.gz")))], (3, 4), ["UCF", *(arms or ["kick", "late KEEP", "kick 1000"])])
    else:
        two()
