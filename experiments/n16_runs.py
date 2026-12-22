"""Next-rule experiment A (topic 16): UCF's gain and pace, with undo, on the half-prediction base

    python experiments/n16_runs.py PART [PART ...]
    python experiments/n16_runs.py merge PART [PART ...]
    python experiments/n16_runs.py count PART [PART ...]

Binary (pinned on F:, so later builds can't change it under a run):
  lab-461bc3c+n16.exe        461bc3c plus the opt-in flag /gainp:M:C:times (lab-461bc3c+n16.diff next
                             to it); existing rules unchanged against lab-461bc3c.exe
                             (results/n16-defaults.txt)
  audit_shift-461bc3c+n16.exe  the same source's examples/audit_shift.rs (the re-check's shifted copies,
                             plain scoring; and `pacemin`)
Every `lab run` is one full-pass `lab run --jobs 1` process, 4 checkpoints a decade, scored with the
default (precise) NashConv unless the task says plain (the reproduction checks of plain-scored copies).

Rounding copies are the game scaled by K (`+scale:K`), K = 1 + k 1e-10 for k = 0, 1, -1, 2, -2 (topic
15's and 16's copies; exact in real arithmetic for every rule here, experiments/rep_shift.py's docstring).

Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  STEP4   pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10       topic 16's ladder step 4
  RS      pdcfr+ + T                                                     R/sparse
  UNDO    pdcfr+/gainp:10:0.6/pace:0.1:undo + T
  UCF     pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  NEW     STEP4 + /gainp:10:0.6/pace:0.1:undo (the solver's reading: the guess's scale is the smaller
          of 0.5 and the gain's hold C/g - 1/2), in the lab's label order
  NEWCF   NEW + /pacecap:100:0.001
  NEWX, NEWXCF   the same with /gainp:10:0.6:times (the scale is 0.5 times the hold)

Sets: half A and half B of the 192 (Random(7) over the sorted 192; experiments/t16_literature.py's
halves()), E11's 69 stalled games (the 61 and the heavy 8 of experiments/rep_shift.py), topic 16's
held-out report games (results/f16-heldout-games.csv, role report), E12's 14 hard games.

Parts (budget; copies):
  check     reproduction checks of every reused rule's copies with this binary (see CHECKS below)
  undo61    UNDO on the unshifted 61 at 50,000, --nc plain with a --diag log every 1,000 iterations
            (the pace product per infoset), against the re-check's shift-0 copy on every game
  screen    half A, 5,000: NEW and NEWX, 5 copies (the composition reading)
  halfb     half B, 5,000: NEW, NEWCF 5 copies; STEP4 copies k = -1, 2, -2 (k = 0, 1 are topic 16's)
  long69    the 69, 50,000: NEW, NEWCF 5 copies on the 61, 3 on the heavy 8; STEP4 copies k = 1, -1, 2, -2
            on the 61 (k = 0 is topic 16's; on the two signal games k = 0, 1) and k = 1, -1 on the heavy 8
  heldout   the 20 held-out report games, 50,000 (read at 5,623 too): NEW, NEWCF, UNDO, STEP4 5 copies
  long69x   the 61, 50,000: NEW under the reading not chosen on half A (NEWX if min was chosen), 5 copies
            (the heavy 8 left out: every arm is at the rel2 floor in every copy on 7 of them; its cap twin left
            out for the budget)
  three     R/sparse's three changes from STEP4 one at a time (full prediction, /sparse, check growth 1.5),
            2 copies, on the 20 of the 69 where some existing copy of STEP4, R/sparse, UNDO or UCF is
            above the rel2 floor (the four stall games among them; the other 49 are at the floor in every copy).
            Not run this round, for the budget: three4 and three3b instead
  three4    the same on the four stall games only, 50,000
  three3b   the same on half B's three stall games, 5,000
  diag      NEW, NEWCF and UCF unshifted on `duel:seed=24` and `leduc:bets=2-2` at 50,000, --nc plain with a --diag
            log every 1,000 iterations (pace product, guess scale and gain, to explain NEW's stalls)
  unit30    signal:seed=5 at 50,000, 5 copies: STEP4 and R/sparse with half prediction, each with and
            without /unit:30 (topic 09's open question)
  hard      the 14 hard at 100,000: NEW, NEWCF 5 copies

Processes: at most JOBS (10), fewer when the machine is busy (experiments/rep_shift.py's allowed()), all
at below-normal priority. Parts on F:/claude-hdd-scratch/rust_mc_cfr-lab/n16/parts/<part>/; merged into
results/n16-<part>.csv (and .csv.gz); audit_shift output into results/n16-<part>-chaos.csv.
"""

import os
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/n16/bin")
BIN = str(PIN / "lab-461bc3c+n16.exe")
SHIFT = str(PIN / "audit_shift-461bc3c+n16.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/n16/parts")
BELOW_NORMAL = 0x00004000
os.environ.setdefault("JOBS", "10")

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
STEP4 = "pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10"
RS = "pdcfr+" + T
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
NEW = "pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5/extrapolate:10:10"
NEWCF = "pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5/extrapolate:10:10"
NEWX = NEW.replace("gainp:10:0.6", "gainp:10:0.6:times")
NEWXCF = NEWCF.replace("gainp:10:0.6", "gainp:10:0.6:times")
# R/sparse's three changes from STEP4, one at a time
FULLPRED = "pdcfr+/restart-avg:0.5/extrapolate:10:10"
SPARSE = STEP4 + "/sparse"
GROW15 = "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10"
RSHALF = "pdcfr+/guess:cur:1:0.5" + T
RULE_NAMES = {STEP4: "STEP4", RS: "R/sparse", UNDO: "UNDO", UCF: "UCF", NEW: "NEW", NEWCF: "NEWCF", NEWX: "NEWX", NEWXCF: "NEWXCF",
              FULLPRED: "STEP4 full prediction", SPARSE: "STEP4 /sparse", GROW15: "STEP4 growth 1.5", RSHALF: "R/sparse half prediction",
              STEP4 + "/unit:30": "STEP4 /unit:30", RSHALF + "/unit:30": "R/sparse half prediction /unit:30"}
FOUR = ["signal:seed=5", "signal:seed=63", "leduc+skew:2:883+drop:0.25:838", "signal:seed=890+skew:1:891"]
THREE_B = ["signal:seed=29", "signal:seed=43", "signal:seed=44"]
SIGNALS = ["signal:seed=9", "signal:seed=554+mistake:30:1:257"]


def ks(n):
    """the first n of k = 0, 1, -1, 2, -2, ..."""
    out = [0]
    j = 1
    while len(out) < n:
        out += [j, -j]
        j += 1
    return out[:n]


def scale_of(k):
    return "1" if k == 0 else str(Decimal(1) + Decimal(k) * Decimal("1E-10"))


def scaled(game, k):
    s = scale_of(k)
    return game if s == "1" else f"{game}+scale:{s}"


def halves():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t16_driver", ROOT / "experiments" / "t16_literature.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.halves()


def stalled():
    import e11
    return list(e11.stuck_games())


def heavy8():
    return rep_shift.stalled_split()[1]


def result_file(name):
    """results/NAME, or its .gz copy when the raw file (gitignored) is not there"""
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def heldout_report():
    d = pd.read_csv(result_file("f16-heldout-games.csv"))
    return list(d[d.role == "report"].game)


def hard14():
    import e12
    return list(e12.HARD)


def floor_saturated():
    """the 69's games where every existing copy of STEP4, R/sparse, UNDO and UCF is at the rel2 floor
    (topic 16's ladder data, analysis/f16_ladder.py's assembly)"""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("f16_ladder_mod", ROOT / "analysis" / "f16_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "analysis"))
    spec.loader.exec_module(mod)
    sys.path.remove(str(ROOT / "analysis"))
    d = mod.assemble(mod.new_runs("f16-long69.csv", 50_000), mod.reused_69())
    d = d[d.step.isin([4, 5, 6, 7])]
    at = (d["rel2"] - np.log10(2e-15 * d["range"])) < 1e-9
    return sorted(set(d.game) - set(d[~at].game))


# reproduction checks: (game string, rule, steps, mode) with mode precise | plain (lab run --nc plain) |
# chaos (audit_shift's five shifted copies, plain). Chosen so each reused rule has at least two copies
# checked, on games where rounding matters (sensitive games) and cheap ones.
def checks():
    t = []
    # the 61's re-check copies (audit_shift, five shifts, plain) for UCF and UNDO; R/sparse's two lab-run copies
    for g in ("duel:seed=27", "leduc:bets=2-2"):
        t += [(g, UCF, 50_000, "chaos"), (g, UNDO, 50_000, "chaos")]
    for g in ("duel:seed=27", "leduc:bets=2-2"):
        t += [(scaled(g, k), RS, 50_000, "plain") for k in ks(2)]
    # the heavy 8: recorded runs (E19 UCF, E17 UNDO, E11 R/sparse) and rep2's scaled copies, on the cheapest heavy game
    hg = "goofspiel:5:order=fixed:info=winners:payoff=points"
    t += [(scaled(hg, k), r, 50_000, "plain") for r in (UCF, UNDO) for k in (0, 1)]
    t += [(hg, RS, 50_000, "plain")]
    # topic 15's precise R/sparse copies on the two signal games, topic 16's STEP4 on the 69 (precise)
    t += [(scaled("signal:seed=9", k), STEP4, 50_000, "precise") for k in ks(2)]
    t += [(scaled("signal:seed=554+mistake:30:1:257", 0), STEP4, 50_000, "precise")]
    t += [(scaled(g, k), RS, 50_000, "precise") for g in SIGNALS for k in ks(2)]
    # half B: the re-check's rep-mixed (audit_shift, 5,000) and topic 16's STEP4 (precise, scaled)
    a, b = halves()
    for g in ("duel:seed=56", "signal:seed=29"):
        t += [(g, r, 5000, "chaos") for r in (UCF, UNDO, RS)]
        t += [(scaled(g, k), STEP4, 5000, "precise") for k in ks(2)]
    # held-out report games: topic 16's UCF and R/sparse copies (precise)
    for g in heldout_report()[:2]:
        t += [(scaled(g, k), r, 50_000, "precise") for r in (UCF, RS) for k in ks(2)]
    return t


def tasks_of(part):
    """(game string, rule, steps, mode) per process"""
    if part == "check":
        return checks()
    if part == "diag":
        return [(g, r, 50_000, "plain-diag") for g in ("duel:seed=24", "leduc:bets=2-2") for r in (NEW, NEWCF, UCF)]
    if part == "undo61":
        st, heavy = stalled(), heavy8()
        return [(g, UNDO, 50_000, "plain-diag") for g in st if g not in heavy]
    a, b = halves()
    if part == "screen":
        return [(scaled(g, k), r, 5000, "precise") for g in a for r in (NEW, NEWX) for k in ks(5)]
    if part == "halfb":
        t = [(scaled(g, k), r, 5000, "precise") for g in b for r in (NEW, NEWCF) for k in ks(5)]
        t += [(scaled(g, k), STEP4, 5000, "precise") for g in b for k in ks(5)[2:]]
        return t
    if part in ("long69", "long69x"):
        st, heavy = stalled(), heavy8()
        pair = (NEW, NEWCF) if part == "long69" else chosen_other()[:1]
        t = []
        for g in (st if part == "long69" else [g for g in st if g not in heavy]):
            n = 3 if g in heavy else 5
            t += [(scaled(g, k), r, 50_000, "precise") for r in pair for k in ks(n)]
            if part == "long69":
                have = 2 if g in SIGNALS else 1
                t += [(scaled(g, k), STEP4, 50_000, "precise") for k in ks(3 if g in heavy else 5)[have:]]
        return t
    if part == "heldout":
        return [(scaled(g, k), r, 50_000, "precise") for g in heldout_report() for r in (NEW, NEWCF, UNDO, STEP4) for k in ks(5)]
    if part in ("three", "three4", "three3b"):
        games = {"three4": FOUR, "three3b": THREE_B}.get(part) or [g for g in stalled() if g not in floor_saturated()]
        steps = 5000 if part == "three3b" else 50_000
        return [(scaled(g, k), r, steps, "precise") for g in games for r in (FULLPRED, SPARSE, GROW15) for k in ks(2)]
    if part == "unit30":
        return [(scaled("signal:seed=5", k), r, 50_000, "precise") for r in (STEP4 + "/unit:30", RSHALF, RSHALF + "/unit:30")
                for k in ks(5)]
    if part == "hard":
        return [(scaled(g, k), r, 100_000, "precise") for g in hard14() for r in (NEW, NEWCF) for k in ks(5)]
    raise SystemExit(f"unknown part {part}")


def chosen_other():
    """the composition reading not chosen on half A (results/n16-chosen.txt, written by analysis/n16_tables.py)"""
    c = dict(line.split("=", 1) for line in (RESULTS / "n16-chosen.txt").read_text().split())
    return (NEWX, NEWXCF) if c["reading"] == "min" else (NEW, NEWCF)


def sizes():
    s = rep_shift.sizes()
    p = result_file("f16-heldout-games.csv")
    if p.exists():
        d = pd.read_csv(p)
        s.update(dict(zip(d.game, d.nodes)))
    return s


def run_parts(parts_given):
    """every part's runs in one pool, longest first (nodes x steps); each part merged at the end"""
    size = sizes()
    jobs = []
    for part in parts_given:
        for i, task in enumerate(tasks_of(part)):
            jobs.append((part, i, task))
    weight = {"chaos": 5.0}
    jobs.sort(key=lambda j: -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2] * weight.get(j[2][3], 1.0))
    lock = threading.Lock()
    state = {"running": 0, "done": 0, "failed": 0}
    limit = [rep_shift.allowed(0)]
    stamp = [time.time()]
    start = time.time()

    def path(part, i, ext):
        d = PARTS / part
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{i}.{ext}"

    def done_already(part, i, task):
        p = path(part, i, "csv")
        if not p.exists():
            return False
        d = pd.read_csv(p, comment="#")
        return len(d) > 0 and d.game.iloc[0] == task[0] and d.rule.iloc[0] == task[1]

    def worker(part, i, task):
        gs, rule, steps, mode = task
        tmp, out = path(part, i, "tmp"), path(part, i, "csv")
        if tmp.exists():
            tmp.unlink()
        t0 = time.time()
        flags = BELOW_NORMAL if os.name == "nt" else 0
        if mode == "chaos":
            with open(tmp, "w", encoding="utf-8") as f:
                r = subprocess.run([SHIFT, "chaos", str(steps), "1", rule, gs], stdout=f, stderr=subprocess.PIPE, text=True, cwd=ROOT,
                                   creationflags=flags)
        else:
            args = [BIN, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps), "--points", "4",
                    "--out", str(tmp)]
            if mode.startswith("plain"):
                args += ["--nc", "plain"]
            if mode == "plain-diag":
                args += ["--diag", str(path(part, i, "diag.csv")), "--diag-every", "1000"]
            r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=ROOT, creationflags=flags)
        with lock:
            state["running"] -= 1
            if r.returncode != 0:
                state["failed"] += 1
                print(f"  FAILED {part} {i}: {gs} {rule}: {r.stderr.strip()[:300]}", flush=True)
                return
            if mode == "chaos":
                with open(tmp, "a", encoding="utf-8") as f:
                    f.write(f"#wall,{time.time() - t0:.3f}\n")
            if mode == "plain-diag":
                summarize_diag(path(part, i, "diag.csv"), path(part, i, "pace.csv"), gs, rule)
            tmp.replace(out)
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {part}: {gs} {RULE_NAMES.get(rule, rule)} {mode} {time.time() - t0:.1f}s", flush=True)

    threads = []
    for part, i, task in jobs:
        if done_already(part, i, task):
            with lock:
                state["done"] += 1
            continue
        while True:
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
        th = threading.Thread(target=worker, args=(part, i, task))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    for part in parts_given:
        merge(part)
    print(f"all: {time.time() - start:.0f}s, {state['failed']} failed", flush=True)


def summarize_diag(diag, out, gs, rule):
    """the --diag log's pace products (per infoset, every 1,000 iterations) -> one row: the smallest
    product, where and when, and how many samples fall below 1e-100 and 1e-200; the log is then deleted
    (it can be hundreds of MB)"""
    d = pd.read_csv(diag, usecols=["step", "restarts", "infoset", "pace", "scale", "g"])
    j = d.pace.idxmin()
    row = {"game": gs, "rule": rule, "min_pace": d.pace.min(), "at_step": int(d.step[j]), "infoset": int(d.infoset[j]),
           "below_1e-100": int((d.pace < 1e-100).sum()), "at_or_below_1e-200": int((d.pace <= 1e-200).sum()),
           "samples": len(d), "infosets": d.infoset.nunique(), "restarts_last": int(d.restarts.max())}
    # the second half of the run: how much the guess is held and how slow the pace is
    late = d[d.step > d.step.max() / 2]
    row.update({"late_scale_zero_share": float((late.scale == 0).mean()), "late_scale_median": float(late.scale.median()),
                "late_scale_mean": float(late.scale.mean()), "late_pace_median": float(late.pace.median()),
                "late_pace_min": float(late.pace.min()), "late_pace_below_1e-3_share": float((late.pace < 1e-3).mean()),
                "late_g_median": float(late.g.median())})
    pd.DataFrame([row]).to_csv(out, index=False)
    diag.unlink()


def merge(part):
    tasks = tasks_of(part)
    d = PARTS / part
    runs, chaos = [], []
    for i, (gs, rule, steps, mode) in enumerate(tasks):
        p = d / f"{i}.csv"
        if not p.exists():
            continue
        if mode == "chaos":
            x = pd.read_csv(p, comment="#")
            wall = [line for line in p.read_text().splitlines() if line.startswith("#wall")]
            x["steps"] = steps
            x["wall"] = float(wall[0].split(",")[1]) if wall else float("nan")
            chaos.append(x)
        else:
            runs.append(pd.read_csv(p))
    if runs:
        out = RESULTS / f"n16-{part}.csv"
        r = pd.concat(runs, ignore_index=True)
        r.to_csv(out, index=False)
        gzip_copy(out)
        print(f"{part}: {len(runs)} lab runs, wrote {out.name} ({len(r)} rows), "
              f"{r.groupby(['game', 'rule']).seconds.max().sum() / 3600:.2f} process-hours of solving", flush=True)
    paces = [pd.read_csv(d / f"{i}.pace.csv") for i in range(len(tasks)) if (d / f"{i}.pace.csv").exists()]
    if paces:
        out = RESULTS / f"n16-{part}-pace.csv"
        pd.concat(paces, ignore_index=True).to_csv(out, index=False)
        gzip_copy(out)
    if chaos:
        out = RESULTS / f"n16-{part}-chaos.csv"
        c = pd.concat(chaos, ignore_index=True)
        c.to_csv(out, index=False)
        gzip_copy(out)
        print(f"{part}: {len(chaos)} audit_shift processes, wrote {out.name} ({len(c)} rows), "
              f"{c.groupby(['game', 'rule']).wall.first().sum() / 3600:.2f} process-hours", flush=True)
    print(f"{part}: {len(runs) + len(chaos)} of {len(tasks)} processes", flush=True)


def gzip_copy(path):
    """results/X.csv -> results/X.csv.gz, rewritten only when the contents changed"""
    import gzip
    import shutil
    packed = Path(str(path) + ".gz")
    if packed.exists():
        with gzip.open(packed, "rb") as old:
            if old.read() == Path(path).read_bytes():
                return
    with open(path, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)


def main():
    rep_shift.lower_priority()
    if sys.argv[1:2] == ["merge"]:
        for part in sys.argv[2:]:
            merge(part)
        return
    if sys.argv[1:2] == ["count"]:
        size = sizes()
        for part in sys.argv[2:]:
            t = tasks_of(part)
            w = {"chaos": 5}
            print(part, len(t), "processes", f"{sum(size.get(g.split('+scale')[0], 0) * 2 * s * w.get(m, 1) for g, _, s, m in t):.3g} touches")
        return
    run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
