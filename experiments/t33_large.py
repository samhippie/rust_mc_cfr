"""Topic 33, the large-game test: UCF with every regret sum multiplied by 10 after iteration 1,000, on the four large Leduc games

    python experiments/t33_large.py run     -> results/t33-large.csv.gz
    python experiments/t33_large.py table   -> results/t33-large.md

As topic 20's test of /fitskip (t20_fitskip.py, part `big4`): the same games, copies 11 to 15 (the game scaled by 1 + i 1e-10), a budget every
250 iterations and an end at the first one where the better of the answer and the last iterate is below 1e-12. UCF's runs are topic 20's stored
ones; `table` first checks that every kicked run equals its UCF run bit for bit at the budgets before the kick.
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t34_runs
from n16_runs import UCF, scaled
from t34_runs import RESULTS, room, training

BIG4 = {"leduc:ranks=6:suits=4": 30_000, "leduc:ranks=9+mistake:10:0.5": 100_000, "leduc:ranks=10:independent=1": 50_000, "leduc:ranks=10:table=7": 50_000}   # t20_fitskip.py
COPIES = range(11, 16)
HOME = t34_runs.HOME.parent / "t33" / "large"
STORED = t34_runs.HOME.parent / "t20" / "parts" / "big4"
RUN = str(t34_runs.HOME.parent / "t33" / "bin" / "t21_run-e06fd16+t33stop.exe")
KICK = 1000


def wait():
    """Nothing starts while the training on this machine is slower than usual, whatever slows it"""
    while (now := training()) and now > 24.7:
        time.sleep(45)


def one(job):
    game, k, steps = job
    part = HOME / f"{list(BIG4).index(game)}-{k}.csv"
    if not part.exists():
        wait()
        stem = HOME / f"{part.stem}-run"
        start = time.time()
        p = subprocess.run([RUN, scaled(game, k), UCF, ",".join(map(str, range(250, steps + 1, 250))), "1", str(stem), "--kick", "all", str(KICK), "10", "--stop", "1e-12"], capture_output=True, text=True, creationflags=0x40)
        stem.with_suffix(".bin").unlink(missing_ok=True)
        if p.returncode:
            raise RuntimeError(f"{job}: {p.stderr[-400:]}")
        d = pd.read_csv(stem.with_suffix(".csv"))
        d.assign(game=game, copy=k, seconds=time.time() - start).to_csv(part.with_suffix(".tmp"), index=False)
        part.with_suffix(".tmp").replace(part)
        stem.with_suffix(".csv").unlink()
        print(f"  {game} {k}: {min(d.nash_conv.iloc[-1], d.nash_conv_last.iloc[-1]):.1e} at {d.steps.iloc[-1]}, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
    return pd.read_csv(part)


def run():
    HOME.mkdir(parents=True, exist_ok=True)
    wait()
    jobs = [(g, k, s) for g, s in sorted(BIG4.items(), key=lambda x: -x[1]) for k in COPIES]
    with ThreadPoolExecutor(room()) as pool:
        d = pd.concat(pool.map(one, jobs), ignore_index=True)
    d[["game", "copy", "budget", "steps", "checks", "restarts", "nash_conv", "nash_conv_last", "seconds"]].to_csv(RESULTS / "t33-large.csv.gz", index=False)
    print(f"{d.groupby(['game', 'copy']).seconds.first().sum() / 3600:.2f} core-hours")


def stored():
    """Topic 20's UCF runs as `lab` wrote them"""
    rows, i = [], 0
    for g in BIG4:                                                                            # the order of t20_fitskip.tasks_of("big4"): UCF, then /fitskip
        for k in COPIES:
            d = pd.read_csv(STORED / f"{i}.csv")
            assert set(d.game) == {scaled(g, k)} and set(d.rule) == {UCF}
            rows.append(d.assign(game=g, copy=k))
            i += 2
    return pd.concat(rows, ignore_index=True)


def ends(d):
    """Per run: where it ended, and the score there (log10 of the better NashConv, not below 1e-12)"""
    x = d.sort_values("steps").groupby(["game", "copy"]).last()
    best = np.minimum(x.nash_conv, x.nash_conv_last)
    return pd.DataFrame({"end": x.steps, "score": np.log10(np.maximum(best, 1e-12)), "solved": best < 1e-12})


def table():
    new, old = pd.read_csv(RESULTS / "t33-large.csv.gz"), stored()
    new["iterations"], new["steps"] = new.steps, new.steps + new.checks                       # `lab run` counts the restart checks in its steps
    out = ["# Topic 33: the kick at 1,000 on the four large Leduc games", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    a = new[new.iterations < KICK].set_index(["game", "copy", "steps"])[["nash_conv", "nash_conv_last"]]
    b = old.drop_duplicates(["game", "copy", "steps"]).set_index(["game", "copy", "steps"])[["nash_conv", "nash_conv_last"]]
    both = a.join(b.add_suffix("_ucf"), how="left")
    same = (both.nash_conv == both.nash_conv_ucf) & (both.nash_conv_last == both.nash_conv_last_ucf)
    out += [f"**Same run before the kick?** {same.sum()} of {len(both)} budgets reached before iteration {KICK} equal UCF's stored runs in every bit (both NashConvs), in {both.groupby(level=['game', 'copy']).ngroups} runs.", ""]
    n, u = ends(new), ends(old)
    out += ["| Game | Solved: kick | UCF | Median score: kick | UCF | Ended at: kick | UCF | Time, kick over UCF |", "|---|---|---|---|---|---|---|---|"]
    f = lambda x: " ".join(f"{v:,}" for v in x)  # noqa: E731
    behind = []
    for g in BIG4:
        x, y = n.loc[g], u.loc[g]
        behind.append(x.score.median() - y.score.median())
        out.append(f"| `{g}` | {x.solved.sum()} of 5 | {y.solved.sum()} of 5 | {x.score.median():.1f} | {y.score.median():.1f} | {f(x.end)} | {f(y.end)} | {np.exp(np.log(x.end / y.end).mean()):.2f} |")
    solved, time_ = n.solved.sum(), np.exp(np.log(n.end / u.end).mean())
    out += ["", f"- **K1** {'holds' if max(behind) <= 3 else 'fails'}: the kick's median is at most {max(behind):+.1f} orders behind UCF's (pass line: 3).",
            f"- **K2** {'holds' if solved >= 16 else 'fails' if solved <= 12 else 'neither way'}: solved copies, kick {solved} of 20, UCF {u.solved.sum()}.",
            f"- **K3** {'holds' if time_ <= 1.25 else 'fails' if time_ > 1.5 else 'neither way'}: iterations to the end, kick over UCF, {time_:.2f} (geometric mean over 20 pairs).", "",
            "Copies not solved: " + ("; ".join(f"`{g}` {k}: {r} 10^{s:.1f}" for r, e in (("kick", n), ("UCF", u)) for (g, k), s in e[~e.solved].score.items()) or "none") + "."]
    (RESULTS / "t33-large.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
