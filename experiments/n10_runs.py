"""Next-rule experiment B (topic 10): GTPOOL on the wider sets, a coin in place of its test, and its
growth on the half-prediction rules

    python experiments/n10_runs.py PART [PART ...]
    python experiments/n10_runs.py p            # after gtlong and gthalfb: results/n10-p.csv, n10-own-signal.tsv
    python experiments/n10_runs.py merge PART [PART ...]
    python experiments/n10_runs.py count PART [PART ...]

Binary (pinned on F:): lab-33aca84+n10.exe, 33aca84 plus the opt-in /pacegrowcoin and `lab run --growth`
(lab-33aca84+n10.diff next to it); existing rules unchanged against lab-33aca84.exe
(results/n10-defaults.txt). Every run is one full-pass `lab run --jobs 1` process, 4 checkpoints a
decade, precise scoring, with a --growth log where the rule has /pacegrowtest.

Copies: the game scaled by K = 1 + k 1e-10, k = 0, 1, -1, 2, -2 (experiments/n16_runs.py).

Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse, G = /pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double):
  UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  GTPOOL   UCF with G before the restarts
  RANDOM   GTPOOL with /pacegrowcoin:P:SEED: each growth kept with probability P, all else the same.
           P per game: GTPOOL's kept / decided there at the same budget, pooled over its copies, to 4
           decimals; 0.7 where it decided fewer than 20. SEED 1-5 for k = 0, 1, -1, 2, -2.
  OWN      GTPOOL with /pacegrowcoin:P:SEED:own: P per infoset, GTPOOL's pooled share there where at
           least 5 growths were decided, the game's P elsewhere. SEED 11-15.
  NEW, NEWCF   experiment A's rules (n16_runs.py); NEW+G, NEWCF+G with G before the restarts

Parts (budget; copies):
  gtlong      GTPOOL on the 69, 50,000: 5 copies on the 61 and on goofspiel:4:order=random:info=winners:
              payoff=points (one of the 12), 3 on the other 7 of the heavy 8. Follow-up 1's 80 runs are
              rerun among them, for the growth counts and as the reproduction check
  gthalfb     GTPOOL on half B, 5,000: 5 copies
  randlong    RANDOM on the same games and copies as gtlong
  randhalfb   RANDOM on half B, 5,000: 5 copies
  own         OWN on the two growth games and signal:seed=34, 50,000: 5 copies
  base        NEW and NEWCF, k = 2 and -2, on the one of the 15 where experiment A has 3 copies
  combo       NEWCF+G on the 15 (the growth games, signal:seed=34, the 12), 50,000: 5 copies
  combonew    NEW+G on the same
  diag        GTPOOL, RANDOM, OWN and UCF, unshifted, on the three named games: a --diag log every 1,000
              iterations, summed up into results/n10-diag-pace.csv (not run unless a claim needs it)

At most JOBS (10) processes, fewer when the machine is busy (rep_shift.allowed()), below-normal priority.
Resumable: a finished run is skipped, and a run's files get their final names only when it ends. While
F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/STOP exists, no new run starts and the driver ends.
Parts on F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/parts/<part>/; merged into results/n10-<part>.csv, with the
growth logs' per-run sums in n10-<part>-growth.csv and their per-infoset rows in n10-<part>-infosets.csv
(each with a .csv.gz copy).
"""

import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("n16_runs_for_n10", ROOT / "experiments" / "n16_runs.py")
nr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nr)  # also puts experiments/ on sys.path
rep_shift = nr.rep_shift

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/n10")
BIN = str(HOME / "bin" / "lab-33aca84+n10.exe")
PARTS = HOME / "parts"
STOP = HOME / "STOP"
BELOW_NORMAL = 0x00004000

G = "/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double"
UCF, NEW, NEWCF = nr.UCF, nr.NEW, nr.NEWCF


def with_growth(rule, coin=""):
    return rule.replace("/restart-avg", G + coin + "/restart-avg", 1)


GTPOOL, NEWG, NEWCFG = with_growth(UCF), with_growth(NEW), with_growth(NEWCF)
NAMES = {UCF: "UCF", GTPOOL: "GTPOOL", NEW: "NEW", NEWCF: "NEWCF", NEWG: "NEW+G", NEWCFG: "NEWCF+G"}
COIN = re.compile(r"/pacegrowcoin:([0-9.]+):(\d+)(:own)?")
SEEDS = {0: 1, 1: 2, -1: 3, 2: 4, -2: 5}
FALLBACK, LEAST, LEAST_OWN = 0.7, 20, 5

GROW2 = ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
S34 = "signal:seed=34"
GOOF = "goofspiel:4:order=random:info=winners:payoff=points"
FROZEN12 = ["duel:seed=10", "duel:seed=24", "duel:seed=27", "duel:seed=35", "duel:seed=55", "duel:seed=56", "duel:seed=64", "duel:seed=68",
            "duel:seed=9", GOOF, "signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "signal:seed=554+mistake:30:1:257"]
FIFTEEN = GROW2 + [S34] + FROZEN12
NAMED = GROW2 + [S34]


def name_of(rule):
    """GTPOOL's coin variants by name whatever their P and seed; other rules by NAMES"""
    m = COIN.search(rule)
    if m:
        return "OWN" if m.group(3) else "RANDOM"
    return NAMES.get(rule, nr.RULE_NAMES.get(rule, rule))


def copies69(game):
    return nr.ks(3 if game in nr.heavy8() and game != GOOF else 5)


def p_table():
    d = pd.read_csv(nr.result_file("n10-p.csv"))
    return {(r.set, r.game): r.P for r in d.itertuples()}


def coin(p, seed, own=False):
    return f"/pacegrowcoin:{p:g}:{seed}" + (":own" if own else "")


def tasks_of(part):
    """(game string, rule, steps) per process"""
    if part == "gtlong":
        return [(nr.scaled(g, k), GTPOOL, 50_000) for g in nr.stalled() for k in copies69(g)]
    if part == "gthalfb":
        return [(nr.scaled(g, k), GTPOOL, 5000) for g in nr.halves()[1] for k in nr.ks(5)]
    if part == "randlong":
        p = p_table()
        return [(nr.scaled(g, k), with_growth(UCF, coin(p[("69", g)], SEEDS[k])), 50_000) for g in nr.stalled() for k in copies69(g)]
    if part == "randhalfb":
        p = p_table()
        return [(nr.scaled(g, k), with_growth(UCF, coin(p[("half B", g)], SEEDS[k])), 5000) for g in nr.halves()[1] for k in nr.ks(5)]
    if part == "own":
        p = p_table()
        return [(nr.scaled(g, k), with_growth(UCF, coin(p[("69", g)], 10 + SEEDS[k], True)), 50_000) for g in NAMED for k in nr.ks(5)]
    if part == "base":
        return [(nr.scaled(GOOF, k), r, 50_000) for r in (NEW, NEWCF) for k in (2, -2)]
    if part in ("combo", "combonew"):
        return [(nr.scaled(g, k), NEWCFG if part == "combo" else NEWG, 50_000) for g in FIFTEEN for k in nr.ks(5)]
    if part == "diag":
        p = p_table()
        return [(g, r, 50_000) for g in NAMED for r in (UCF, GTPOOL, with_growth(UCF, coin(p[("69", g)], 1)), with_growth(UCF, coin(p[("69", g)], 11, True)))]
    raise SystemExit(f"unknown part {part}\n{__doc__}")


def path(part, i, ext):
    d = PARTS / part
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{i}.{ext}"


def done_already(part, i, task):
    p = path(part, i, "csv")
    if not p.exists():
        return False
    d = pd.read_csv(p)
    return len(d) > 0 and d.game.iloc[0] == task[0] and d.rule.iloc[0] == task[1] and d.steps.max() >= task[2]


def run_parts(parts_given):
    """every part's runs in one pool, longest first (nodes x steps); each part merged at the end"""
    size = nr.sizes()
    jobs = [(part, i, t) for part in parts_given for i, t in enumerate(tasks_of(part))]
    jobs.sort(key=lambda j: -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2])
    lock = threading.Lock()
    state = {"running": 0, "done": 0, "failed": 0}
    limit, stamp, start = [rep_shift.allowed(0)], [time.time()], time.time()

    def worker(part, i, task):
        gs, rule, steps = task
        files = {k: path(part, i, k + ".tmp") for k in ("csv", "growth.csv", "diag.csv")}
        for f in files.values():
            f.unlink(missing_ok=True)
        args = [BIN, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps), "--points", "4",
                "--out", str(files["csv"])]
        if "/pacegrowtest" in rule:
            args += ["--growth", str(files["growth.csv"])]
        if rule.count(":own/"):
            args += ["--pace-signal", str(RESULTS / "n10-own-signal.tsv")]
        if part == "diag":
            args += ["--diag", str(files["diag.csv"]), "--diag-every", "1000"]
        t0 = time.time()
        r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=ROOT,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        with lock:
            state["running"] -= 1
            if r.returncode != 0 or not files["csv"].exists() or files["csv"].stat().st_size < 200:
                state["failed"] += 1
                print(f"  FAILED {part} {i}: {gs} {rule}: {r.stderr.strip()[:300]}", flush=True)
                return
            for k in ("growth.csv", "diag.csv", "csv"):  # the run's rows last: they mark it finished
                if files[k].exists():
                    files[k].replace(path(part, i, k))
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {part}: {gs} {name_of(rule)} {time.time() - t0:.1f}s", flush=True)

    threads = []
    for part, i, task in jobs:
        if done_already(part, i, task):
            with lock:
                state["done"] += 1
            continue
        while not STOP.exists():
            if time.time() - stamp[0] > 120:
                with lock:
                    running = state["running"]
                limit[0] = rep_shift.allowed(running)
                stamp[0] = time.time()
            with lock:
                if state["running"] < limit[0]:
                    state["running"] += 1
                    break
            time.sleep(0.5)
        if STOP.exists():
            print("STOP: no new runs", flush=True)
            break
        th = threading.Thread(target=worker, args=(part, i, task))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    for part in parts_given:
        merge(part)
    print(f"all: {time.time() - start:.0f}s, {state['failed']} failed", flush=True)


def write(d, name):
    out = RESULTS / name
    d.to_csv(out, index=False)
    nr.gzip_copy(out)


def merge(part):
    tasks = tasks_of(part)
    have = [i for i, t in enumerate(tasks) if done_already(part, i, t)]
    if not have:
        print(f"{part}: nothing yet", flush=True)
        return
    r = pd.concat([pd.read_csv(path(part, i, "csv")) for i in have], ignore_index=True)
    write(r, f"n10-{part}.csv")
    logs = [pd.read_csv(path(part, i, "growth.csv"), dtype={"infoset": str}) for i in have if path(part, i, "growth.csv").exists()]
    if logs:
        g = pd.concat(logs, ignore_index=True)
        g["arm"] = g.rule.map(name_of)
        write(g[g.infoset == "all"].drop(columns=["infoset", "run_id"]).rename(columns={"block": "grew"}), f"n10-{part}-growth.csv")
        each = g[g.infoset != "all"].drop(columns=["run_id", "rule", "steps"])
        each["held"] = each.held.map("{:.4g}".format)
        write(each, f"n10-{part}-infosets.csv")
    if part == "diag":
        write(pd.concat([diag_summary(path(part, i, "diag.csv"), tasks[i]) for i in have], ignore_index=True), "n10-diag-pace.csv")
    print(f"{part}: {len(have)} of {len(tasks)} runs, {r.groupby(['game', 'rule']).seconds.max().sum() / 3600:.2f} process-hours of solving", flush=True)


def diag_summary(p, task):
    """per run, over the samples of the second half (iterations above 25,000): S, g, pace and guess scale"""
    d = pd.read_csv(p, usecols=["step", "infoset", "pace", "scale", "sum", "g"])
    late = d[d.step > d.step.max() / 2]
    return pd.DataFrame([{"game": task[0], "rule": task[1], "arm": name_of(task[1]), "samples": len(late), "infosets": late.infoset.nunique(),
                          "late_sum_median": late["sum"].median(), "late_g_median": late.g.median(), "late_pace_median": late.pace.median(),
                          "late_pace_mean_log10": __import__("numpy").log10(late.pace).mean(),
                          "late_scale_zero_share": (late.scale == 0).mean()}])


def make_p():
    """P per game from GTPOOL's logged counts, and OWN's per-infoset values as a --pace-signal file"""
    rows = []
    for part, name, games in (("gtlong", "69", nr.stalled()), ("gthalfb", "half B", nr.halves()[1])):
        g = pd.read_csv(nr.result_file(f"n10-{part}-growth.csv"))
        g["base"] = g.game.str.split(r"\+scale:", regex=True).str[0]
        for game in games:
            x = g[g.base == game]
            kept, undone = int(x.kept.sum()), int(x.undone.sum())
            few = kept + undone < LEAST
            share = kept / (kept + undone) if kept + undone else float("nan")
            rows.append({"set": name, "game": game, "copies": len(x), "grown": int(x.grown.sum()), "kept": kept, "undone": undone, "share": share,
                         "P": FALLBACK if few else round(share, 4), "fallback": few})
    p = pd.DataFrame(rows)
    write(p, "n10-p.csv")
    print(p.groupby("set").agg(games=("game", "size"), fallback=("fallback", "sum"), kept=("kept", "sum"), undone=("undone", "sum")).to_string())
    i = pd.read_csv(nr.result_file("n10-gtlong-infosets.csv"))
    i["base"] = i.game.str.split(r"\+scale:", regex=True).str[0]
    i = i[i.base.isin(NAMED)].groupby(["base", "infoset"])[["kept", "undone"]].sum().reset_index()
    i = i[i.kept + i.undone >= LEAST_OWN]
    with open(RESULTS / "n10-own-signal.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("game\tinfoset\tP\n")
        for g in NAMED:
            x = i[i.base == g]
            print(f"{g}: {len(x)} infosets with their own P, median {(x.kept / (x.kept + x.undone)).median():.3f}")
            for k in nr.ks(5):
                for r in x.itertuples():
                    f.write(f"{nr.scaled(g, k)}\t{r.infoset}\t{r.kept / (r.kept + r.undone):.4f}\n")


def main():
    rep_shift.lower_priority()
    if sys.argv[1:2] == ["merge"]:
        for part in sys.argv[2:]:
            merge(part)
    elif sys.argv[1:2] == ["p"]:
        make_p()
    elif sys.argv[1:2] == ["count"]:
        for part in sys.argv[2:]:
            t = tasks_of(part)
            print(part, len(t), "runs", sum(done_already(part, i, x) for i, x in enumerate(t)), "done")
    else:
        run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
