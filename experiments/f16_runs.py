"""Topic 16 follow-ups: the `lab run` batches

    python experiments/f16_runs.py PART [PART ...]
    python experiments/f16_runs.py merge PART [PART ...]

Binary (pinned on F:, so later builds can't change it under a run):
  lab-6c633a7+f16.exe   6c633a7 plus this round's modifiers (/chop:K:reach, /mi:...:reach,
                        /restart-avg:F/fresh, /wlit:LAMBDA; lab-6c633a7+f16.diff next to it);
                        existing rules unchanged against lab-6c633a7.exe (results/f16-defaults.txt)
Every run is one full-pass `lab run --jobs 1` process, 4 checkpoints a decade, scored with the
default (precise) NashConv.

Rounding copies are the game scaled by K (`+scale:K`), exact in real arithmetic for every rule here
(experiments/rep_shift.py's docstring). K = 1 + k 1e-10 for k = 0, 1, -1, 2, -2, ... (topic 15's
copies: 2 copies are K = 1 and 1 + 1e-10, 5 copies add 1 - 1e-10 and 1 +- 2e-10).

Sets: half A and half B of the 192 mixed games (experiments/t16_literature.py's halves(): Random(7)
over the sorted 192), E11's 69 stalled games (the 61 and the 8 heavy ones of experiments/rep_shift.py),
and follow-up 3's held-out games (results/f16-heldout-games.csv, fixed before any run on them).

Rules:
  follow-up 1's ladder (steps 5-7 are reused runs; see analysis/f16_ladder.py)
    1 pcfr+/restart-avg:0.5                                   Restarted PCFR+ at 1/2, kept mass
    2 pdcfr+/restart-avg:0.5
    3 pdcfr+/guess:cur:1:0.5/restart-avg:0.5                  plus half prediction
    4 pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10
  follow-up 2
    (a) wpcfr+/apc:9/wlit:20   APDCFR+ with the weight on R in the prediction step as printed, against
        wpcfr+/apc:9 (the lab's reading, topic 16's APDCFR+) and pcfr+/apc:5 (APCFR+), the same copies
    (b) pcfr+/restart-avg:0.5/fresh   Restarted PCFR+ with a fresh-state restart, against step 1
  follow-up 5 (reach-scaled floors: the payoff range times the infoset's counterfactual reach)
    screen on half A: pcfr+/mi:ETA:reach and pcfr+/mi:ETA:local:reach for ETA 1, 100, 10000;
    pcfr+/chop:K:reach for K 0.001, 0.01, 0.1
    half B: the chosen ones (results/f16-fu5-chosen.txt, written by analysis/f16_floors.py from the
    screen), MI at ETA 1 with reach, the last-pass versions (mi:...:rel, chop:K) at the same levels,
    and PCFR+

Parts (budget; copies):
  fu2a     half B, 5,000; the three APC rules, 2 copies
  halfb    half B, 5,000; ladder steps 1-4 and the fresh restart, 2 copies
  long69   the 69, 50,000; step 1 and the fresh restart 2 copies, steps 2-4 1 copy (2 on the two signal
           games); step 1 and the fresh restart 5 copies on signal:seed=9 and signal:seed=554+mistake:30:1:257
  fu5a     half A, 5,000; the nine screen rules, 2 copies
  fu5b     half B, 5,000; follow-up 5's report rules, 2 copies
  ho-time  held-out games, 50,000: UCF on the largest game of each family (timing, before the rest)
  hos      held-out screen games (10), 50,000: each published rule's main parameter at 3 values
           (HELDOUT_SCREEN: Restarted PCFR+'s fraction 0.25, 1/e, 1/2; SAPCFR+-with-PDCFR+'s-discount's
           theta 1/6, 1/3, 2/3; APCFR+'s alpha_max 3, 5, 9), UCF and R/sparse; 2 copies
  hor      held-out report games (20), 50,000: UCF 5 copies; R/sparse, Restarted PCFR+ at 1/2 and 1/e,
           SAPCFR+ with PDCFR+'s discount (theta 1/3), APCFR+ (alpha_max 5) and the screen's choices
           (results/f16-ho-chosen.txt) 2 copies

Processes: at most JOBS (8), fewer when the machine is busy (experiments/rep_shift.py's allowed()),
all at below-normal priority. Parts on F:/claude-hdd-scratch/rust_mc_cfr-lab/f16/parts/<part>/;
merged into results/f16-<part>.csv (and .csv.gz).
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

PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f16/bin")
BIN = str(PIN / "lab-6c633a7+f16.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f16/parts")
BELOW_NORMAL = 0x00004000
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RS = "pdcfr+" + T
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
STEPS = {
    1: "pcfr+/restart-avg:0.5",
    2: "pdcfr+/restart-avg:0.5",
    3: "pdcfr+/guess:cur:1:0.5/restart-avg:0.5",
    4: "pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10",
    5: RS,
    6: UNDO,
    7: UCF,
}
FRESH = "pcfr+/restart-avg:0.5/fresh"
WLIT = "wpcfr+/apc:9/wlit:20"
APDCFR = "wpcfr+/apc:9"
APCFR = "pcfr+/apc:5"
SIGNALS = ["signal:seed=9", "signal:seed=554+mistake:30:1:257"]
FU5_SCREEN = [f"pcfr+/mi:{e}:reach" if e != "1" else "pcfr+/mi:reach" for e in ("1", "100", "10000")] + \
             [f"pcfr+/mi:{e}:local:reach" if e != "1" else "pcfr+/mi:local:reach" for e in ("1", "100", "10000")] + \
             [f"pcfr+/chop:{k}:reach" for k in ("0.001", "0.01", "0.1")]
# follow-up 3's published rules (topic 16's strings) and the screen of each one's main parameter
THIRD = "0.3333333333"
HELDOUT_RULES = {"UCF": UCF, "RS": RS, "RPCFR_HALF": "pcfr+/restart-avg:0.5", "RPCFR_E": "pcfr+/restart-avg:0.3679",
                 "SAPDCFR": f"pdcfr+/guess:cur:1:{THIRD}", "APCFR": APCFR}
HELDOUT_SCREEN = {"fraction": ["pcfr+/restart-avg:0.25", "pcfr+/restart-avg:0.3679", "pcfr+/restart-avg:0.5"],
                  "theta": ["pdcfr+/guess:cur:1:0.1666666667", f"pdcfr+/guess:cur:1:{THIRD}", "pdcfr+/guess:cur:1:0.6666666667"],
                  "alpha_max": ["pcfr+/apc:3", "pcfr+/apc:5", "pcfr+/apc:9"]}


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


def fu5_report_rules():
    """follow-up 5's half-B rules from results/f16-fu5-chosen.txt (mi=ETA, mi_local=ETA, chop=K)"""
    c = dict(line.split("=") for line in (RESULTS / "f16-fu5-chosen.txt").read_text().split())

    def mi(eta, local, scale):
        return "pcfr+/mi" + ("" if eta == "1" else f":{eta}") + (":local" if local else "") + f":{scale}"
    rules = ["pcfr+", mi("1", False, "reach"), mi(c["mi"], False, "reach"), mi(c["mi_local"], True, "reach"), f"pcfr+/chop:{c['chop']}:reach",
             mi("1", True, "rel"), mi(c["mi"], False, "rel"), mi(c["mi_local"], True, "rel"), f"pcfr+/chop:{c['chop']}"]
    return list(dict.fromkeys(rules))


def heldout():
    """(screen games, report games) from results/f16-heldout-games.csv"""
    d = pd.read_csv(RESULTS / "f16-heldout-games.csv")
    return list(d[d.role == "screen"].game), list(d[d.role == "report"].game)


def heldout_chosen():
    """the screen's choice per parameter (results/f16-ho-chosen.txt, written by analysis/f16_heldout.py)"""
    return dict(line.split("=", 1) for line in (RESULTS / "f16-ho-chosen.txt").read_text().split())


def heldout_tasks(part):
    screen, report = heldout()
    t = []
    if part == "hos":
        rules = list(dict.fromkeys([r for v in HELDOUT_SCREEN.values() for r in v] + [UCF, RS]))
        for g in screen:
            t += [(scaled(g, k), r, 50_000) for r in rules for k in ks(2)]
        return t
    chosen = list(heldout_chosen().values())
    rules = list(dict.fromkeys([r for name, r in HELDOUT_RULES.items() if name != "UCF"] + chosen))
    for g in report:
        t += [(scaled(g, k), UCF, 50_000) for k in ks(5)]
        t += [(scaled(g, k), r, 50_000) for r in rules for k in ks(2)]
    return t


def tasks_of(part):
    """(game string, rule, steps) per run"""
    a, b = halves()
    if part == "fu2a":
        return [(scaled(g, k), r, 5000) for g in b for r in (WLIT, APDCFR, APCFR) for k in ks(2)]
    if part == "halfb":
        return [(scaled(g, k), r, 5000) for g in b for r in (STEPS[1], FRESH, STEPS[2], STEPS[3], STEPS[4]) for k in ks(2)]
    if part == "long69":
        t = []
        for g in stalled():
            extra = 3 if g in SIGNALS else 0
            t += [(scaled(g, k), r, 50_000) for r in (STEPS[1], FRESH) for k in ks(2 + extra)]
            t += [(scaled(g, k), STEPS[s], 50_000) for s in (2, 3, 4) for k in ks(2 if g in SIGNALS else 1)]
        return t
    if part == "fu5a":
        return [(scaled(g, k), r, 5000) for g in a for r in FU5_SCREEN for k in ks(2)]
    if part == "fu5b":
        return [(scaled(g, k), r, 5000) for g in b for r in fu5_report_rules() for k in ks(2)]
    if part == "ho-time":
        d = pd.read_csv(RESULTS / "f16-heldout-games.csv")
        return [(g, UCF, 50_000) for g in d.sort_values("nodes").groupby("family").game.last()]
    if part in ("hos", "hor"):
        return heldout_tasks(part)
    raise SystemExit(f"unknown part {part}")


def sizes():
    s = rep_shift.sizes()
    p = RESULTS / "f16-heldout-games.csv"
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
    weight = {r: 1.5 for r in (STEPS[2], STEPS[3], STEPS[4], UCF, RS, WLIT, APDCFR)}
    jobs.sort(key=lambda j: -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2] * weight.get(j[2][1], 1.0))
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
        d = pd.read_csv(p)
        return len(d) > 0 and d.game.iloc[0] == task[0] and d.rule.iloc[0] == task[1]

    def worker(part, i, task):
        gs, rule, steps = task
        tmp, out = path(part, i, "tmp"), path(part, i, "csv")
        if tmp.exists():
            tmp.unlink()
        args = [BIN, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                "--points", "4", "--out", str(tmp)]
        t0 = time.time()
        r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=ROOT,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        with lock:
            state["running"] -= 1
            if r.returncode != 0:
                state["failed"] += 1
                print(f"  FAILED {part} {i}: {gs} {rule}: {r.stderr.strip()[:300]}", flush=True)
                return
            tmp.replace(out)
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {part}: {gs} {rule[:60]} {time.time() - t0:.1f}s", flush=True)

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


def merge(part):
    tasks = tasks_of(part)
    n = len(tasks)
    d = PARTS / part
    frames = [pd.read_csv(d / f"{i}.csv") for i in range(n) if (d / f"{i}.csv").exists()]
    if not frames:
        return
    runs = pd.concat(frames, ignore_index=True)
    out = RESULTS / f"f16-{part}.csv"
    runs.to_csv(out, index=False)
    gzip_copy(out)
    print(f"{part}: {len(frames)} of {n} runs, wrote {out.name} ({len(runs)} rows), "
          f"{runs.groupby('run_id').seconds.max().sum() / 3600:.2f} process-hours of solving", flush=True)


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
            print(part, len(t), "runs", f"{sum(size.get(g.split('+scale')[0], 0) * 2 * s for g, _, s in t):.3g} touches")
        return
    run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
