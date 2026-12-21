"""Topic 01 follow-up 4: E12's and E16's prototype runs of PDCFR+ again, with the lab's
discount timing

    python experiments/f01_audit.py verify                 the patched prototype against lab run and t01
    python experiments/f01_audit.py list                   the tasks, in the order `all` runs them
    python experiments/f01_audit.py task KIND ORDER GAME [ARG]   one task in this process
    python experiments/f01_audit.py all [JOBS] [KIND,...]  the tasks as subprocesses (default 8 at most)
    python experiments/f01_audit.py merge                  the parts into results/f01-audit-KIND.csv

analysis/prototype.py's `Rule(alpha=2.3)` is PDCFR+ with the prediction added before the
discount: after iteration t it plays RM+(R_t + m_t), where `lab run`'s pdcfr+ plays
RM+(d(t) R_t + m_t), d(t) = t^2.3 / (t^2.3 + 1) (src/lab/solver.rs, `set_strategies` and
`current_strategy`; experiments/t01_profiles.py's pdcfr_last). The regret recursion
R_t = max(d(t-1) R_{t-1} + r_t, 0) is the same in both. Within an iteration, the second
player responds to the first's new RM+(R_t + m_t) in both.

ORDER `lab` patches the prototype's run classes (pt.Run, e12_cycle.Predict,
e12_resist.Restricted) so that after each step both players' strategies are RM+(d(t) R + m):
the plans the next iteration plays, which is also what `lab run` reports as the last iterate.
Without a prediction (`Predict` mode none) the discount can't change the strategy and the lab
doesn't apply it first, so nothing changes. ORDER `proto` runs the prototype as it is (with
a game string carrying `+scale:K`, a rounding copy of the recorded run).

Both orders also keep the average weighted by t^5 (the lab's pdcfr+ weights its average by
t^5; the prototype's `average()` weights by t) and log its NashConv wherever a task's function
calls `average()`; the tasks' own `average` columns stay the prototype's linear average, so
they compare with the recorded ones.

Tasks call the recorded experiments' own functions with their recorded arguments:
  diagnose  e12_resist.diagnose (5,000 iterations; the 34 games of results/e12-resist.csv)
  check     e12_cycle.check at T = 20,000 (the 14 games of results/e12-cycle.csv); ARG a
            prediction mode (e12-cycle-modes.csv: theta:0.5 on its three games)
  restart   e12_cycle.restart at 20,000 with SCALES 1, 3, 10, 100 (results/e12-cycle-restart.csv)
  predict   e12_cycle.predict to 100,000, modes last, theta:0.5, mean2 (and none, which the
            order can't change, for the t^5 average) on the five games of e12-predict.csv
  oracle    e12_resist.oracle at 20,000 (the three games of results/e12-oracle.csv)
  sharpness e12_resist.sharpness (3,000 iterations; the 58 games of results/e12-sharpness.csv)
  e16study  e16_oracle.study at 20,000 (the 34 games of results/e16-oracle.csv)
  e16compare e16_oracle.compare at 20,000 (the 34 games of results/e16-oracle-compare.csv)
  settle    e12_resist.settle up to 2,000,000 (the five games of results/e12-settle.csv; the
            recorded runs were given 10,000,000, so their checkpoint grid differs: 16 a decade
            there, 17.8 here)
  collapse  (new) the first iteration, every 25 up to 20,000, at which the last iterate is
            at 1e-13 of the range; run by hand on signal:seed=7 and signal:seed=31

`all` also runs rounding copies (ORDER proto, +scale:1.0000000001) of check, predict (mode
last), diagnose and settle. As run for topic 01: `all 8`, with the three long settle copies
(leduc:cap=1, signal:seed=5, signal:seed=34) stopped for budget as they started; then
`all 6 diagnose` (the diagnose copies were added after the first pass); then
`task collapse {lab|proto} GAME` for each of the two games and their +scale copies.

Parts: F:/claude-hdd-scratch/rust_mc_cfr-lab/f01/audit/; merged into results/f01-audit-KIND.csv
with columns `order` and `copy` (the game string's +scale, or 1).
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "analysis"))
import e12_cycle  # noqa: E402
import e12_resist as er  # noqa: E402
import e16_oracle  # noqa: E402
import prototype as pt  # noqa: E402

PY = sys.executable
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f01/audit")
BELOW_NORMAL = 0x4000
ORIGINAL = {"Run": pt.Run, "Predict": e12_cycle.Predict, "Restricted": er.Restricted}
RUNS = []  # every patched run made in this process, in order


def discount(t, alpha):
    return t ** alpha / (t ** alpha + 1.0)


def patched(cls, order):
    class Audited(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.total5 = [np.zeros(tp.n) for tp in self.game.tp]
            self.avg5_log = []
            RUNS.append(self)

        def step(self):
            # both players play their plans as they stand at the start of the step (the
            # second player's are not updated before its own pass)
            w = float(self.t + 1) ** 5.0
            for p in (0, 1):
                self.total5[p] += w * self.plans[p]
            cls.step(self)
            rule = self.rule
            if order == "lab" and rule.alpha is not None and rule.predict:
                f = discount(self.t, rule.alpha)
                for p in (0, 1):
                    self.sigma[p] = self.strategy(p, [R * f for R in self.R[p]], self.m[p])
                    self.plans[p] = self.game.tp[p].plan(self.sigma[p])

        def average5(self):
            return [s / max(s[0], 1e-300) for s in self.total5]

        def average(self):
            out = cls.average(self)
            self.avg5_log.append((self.t, self.game.nash_conv(self.average5()) / self.game.range))
            return out

    Audited.__name__ = Audited.__qualname__ = f"{order}_{cls.__name__}"
    return Audited


def install(order):
    pt.Run = patched(ORIGINAL["Run"], order)
    e12_cycle.Predict = patched(ORIGINAL["Predict"], order)
    er.Restricted = patched(ORIGINAL["Restricted"], order)


def with_avg5(rows, run):
    log = dict(run.avg5_log)
    for r in rows:
        r["average5"] = log.get(r["t"], np.nan)
    return rows


def task(kind, order, game, arg=None):
    install(order)
    RUNS.clear()
    t0 = time.time()
    if kind == "diagnose":
        rows = [er.diagnose(game)]
        rows[0]["average5"] = RUNS[-1].avg5_log[-1][1] if RUNS[-1].avg5_log else np.nan
    elif kind == "check":
        mode = arg or "last"
        row = e12_cycle.check(game, 20000, mode)
        run = RUNS[-1]
        row["average5_T2"] = run.game.nash_conv(run.average5()) / run.game.range  # includes T+1 and T+2
        row["mode"] = mode
        rows = [row]
    elif kind == "restart":
        rows = e12_cycle.restart(game, 20000, (1.0, 3.0, 10.0, 100.0))
    elif kind == "predict":
        rows, _ = e12_cycle.predict(game, 100000, arg)
        rows = with_avg5(rows, RUNS[-1])
    elif kind == "oracle":
        rows = er.oracle(game, 20000)
        for k, run in zip(("support", "support+unreached", "full"), RUNS):
            with_avg5([r for r in rows if r["kind"] == k], run)
    elif kind == "sharpness":
        rows = [er.sharpness(game)]
    elif kind == "e16study":
        rows = [e16_oracle.study((game, 20000))]
    elif kind == "e16compare":
        rows = [e16_oracle.compare((game, 20000))]
    elif kind == "collapse":
        # added after the first pass: where the last iterate first reaches 1e-13 of the range,
        # every 25 iterations up to 20,000, on the games whose 5,000-iteration value moved most
        g = pt.Game(game)
        run = pt.Run(g, pt.Rule(alpha=2.3))
        rows, first = [], None
        for t in range(1, 20001):
            run.step()
            if t % 25 == 0:
                last = g.nash_conv(run.plans) / g.range
                rows.append({"game": game, "t": t, "last": last})
                if first is None and last <= 1e-13:
                    first = t
                if first and t >= first + 500:
                    break
        for r in rows:
            r["collapse"] = first if first else np.nan
    elif kind == "settle":
        rows = er.settle(game, 2_000_000)
        rows = with_avg5(rows, RUNS[-1])
    else:
        raise SystemExit(f"unknown task {kind}")
    copy = game.split("+scale:")[1] if "+scale:" in game else "1"
    for r in rows:
        r.update(order=order, copy=copy, task_arg=arg or "", task_seconds=time.time() - t0)
    return rows


# ---------------------------------------------------------------- the plan


def recorded(name):
    return pd.read_csv(RESULTS / name)


def tasks():
    """(kind, order, game, arg, recorded seconds) in the order `all` starts them: cheap first"""
    out = []
    d = recorded("e12-resist.csv")
    out += [("diagnose", "lab", g, None, s) for g, s in zip(d.game, d.seconds)]
    c = recorded("e12-cycle.csv")
    out += [("check", "lab", g, None, s) for g, s in zip(c.game, c.seconds)]
    m = recorded("e12-cycle-modes.csv")
    out += [("check", "lab", g, mode, s) for g, mode, s in zip(m.game, m["mode"], m.seconds) if mode != "none"]
    r = recorded("e12-cycle-restart.csv")
    out += [("restart", "lab", g, None, 400.0) for g in dict.fromkeys(r.game)]
    o = recorded("e12-oracle.csv")
    out += [("oracle", "lab", g, None, o[o.game == g].groupby("kind").seconds.max().sum()) for g in dict.fromkeys(o.game)]
    p = recorded("e12-predict.csv")
    secs = p.groupby(["game", "mode"]).seconds.max()
    for mode in ["last", "theta:0.5", "mean2", "none"]:
        out += [("predict", "lab", g, mode, secs.get((g, mode), 300.0)) for g in dict.fromkeys(p.game)]
    s = recorded("e12-sharpness.csv")
    out += [("sharpness", "lab", g, None, x) for g, x in zip(s.game, s.seconds)]
    e = recorded("e16-oracle.csv")
    out += [("e16study", "lab", g, None, a + b) for g, a, b in zip(e.game, e.oracle_seconds, e.lp_seconds)]
    out += [("e16compare", "lab", g, None, 2 * a) for g, a in zip(e.game, e.oracle_seconds)]
    st = recorded("e12-settle.csv")
    out += [("settle", "lab", g, None, x) for g, x in st.groupby("game").seconds.max().items()]
    # rounding copies of the recorded runs (the prototype as it is, the payoffs scaled by
    # 1 + 1e-10), to show how far the recorded numbers move without any change of rule
    out += [("check", "proto", g + "+scale:1.0000000001", None, x) for g, x in zip(c.game, c.seconds)]
    out += [("predict", "proto", g + "+scale:1.0000000001", "last", secs.get((g, "last"), 300.0)) for g in dict.fromkeys(p.game)]
    # added after the first pass: the per-game spread of `dynamics` at 5,000 iterations
    out += [("diagnose", "proto", g + "+scale:1.0000000001", None, s) for g, s in zip(d.game, d.seconds)]
    out += [("settle", "proto", g + "+scale:1.0000000001", None, x) for g, x in st.groupby("game").seconds.max().items()]
    # the long settle runs first (they set the wall time), the rounding copies of settle last
    first = [t for t in out if t[0] == "settle" and t[1] == "lab"]
    last = [t for t in out if t[0] == "settle" and t[1] == "proto"]
    return first + [t for t in out if t not in first and t not in last] + last


def safe(text):
    return "".join(ch if ch.isalnum() or ch in "-_.=" else "_" for ch in text)


def part_path(kind, order, game, arg):
    return PARTS / f"{kind}__{order}__{safe(game)}__{safe(arg or '')}.json"


def run_one(kind, order, game, arg):
    rows = task(kind, order, game, arg)
    path = part_path(kind, order, game, arg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=float), encoding="utf-8")
    tmp.replace(path)


def allowed(running, jobs):
    sys.path.insert(0, str(ROOT / "experiments"))
    import rep_shift
    load = rep_shift.cpu_load()
    other = max(0.0, load - running * 100 / 32)
    n = max(1, min(jobs, int((70 - other) / 3.2)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def run_all(jobs, kinds):
    todo = [t for t in tasks() if (not kinds or t[0] in kinds) and not part_path(*t[:4]).exists()]
    print(f"{len(todo)} tasks, recorded cost {sum(t[4] for t in todo) / 3600:.2f} process-hours", flush=True)
    lock = threading.Lock()
    state = {"running": 0, "done": 0}
    start = time.time()
    log = open(PARTS / "log.txt", "a", encoding="utf-8")

    def worker(t):
        kind, order, game, arg, _ = t
        t0 = time.time()
        cmd = [PY, str(Path(__file__).resolve()), "task", kind, order, game] + ([arg] if arg else [])
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1"},
                             creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        with lock:
            state["running"] -= 1
            state["done"] += 1
            status = "ok" if res.returncode == 0 else f"FAILED {res.returncode}: {res.stderr[-400:]}"
            line = f"{state['done']}/{len(todo)} {kind} {order} {game} {arg or ''}: {time.time() - t0:.0f}s {status}"
            print("  " + line, flush=True)
            log.write(line + "\n")
            log.flush()

    limit, stamp, threads = allowed(0, jobs), time.time(), []
    for t in todo:
        while True:
            with lock:
                running = state["running"]
            if time.time() - stamp > 120:
                limit, stamp = allowed(running, jobs), time.time()
            if running < limit:
                break
            time.sleep(1.0)
        with lock:
            state["running"] += 1
        th = threading.Thread(target=worker, args=(t,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    print(f"done in {time.time() - start:.0f}s", flush=True)


def merge():
    frames = {}
    for path in sorted(PARTS.glob("*.json")):
        kind = path.name.split("__")[0]
        frames.setdefault(kind, []).extend(json.loads(path.read_text(encoding="utf-8")))
    for kind, rows in frames.items():
        out = RESULTS / f"f01-audit-{kind}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{out.name}: {len(rows)} rows")


def verify():
    """The lab-order prototype against `lab run` and t01's pdcfr_last at 100 iterations"""
    import importlib.util
    import tempfile
    # experiments/t01_profiles.py (analysis/ has a module of the same name, earlier on the path)
    spec = importlib.util.spec_from_file_location("t01_experiment", ROOT / "experiments" / "t01_profiles.py")
    t01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t01)
    install("lab")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "runs.csv"
        subprocess.run([t01.LAB, "run", "--games", "kuhn,duel:seed=11,leduc", "--algos", "pdcfr+", "--est", "full",
                        "--steps", "100", "--jobs", "1", "--out", str(out)], check=True, capture_output=True)
        lab = pd.read_csv(out)
    for name in ["kuhn", "duel:seed=11", "leduc"]:
        g = pt.Game(name)
        for T in (10, 100):
            run = pt.Run(g, pt.Rule(alpha=2.3))
            old = ORIGINAL["Run"](g, pt.Rule(alpha=2.3))
            for _ in range(T):
                run.step()
                old.step()
            ref = lab[(lab.game == name) & (lab.steps == T)].iloc[0]
            t01x = t01.pdcfr_last(g, T)
            print(f"{name:14s} at {T:3d}: last  lab-order {g.nash_conv(run.plans):.12e}  t01 {g.nash_conv(t01x):.12e}  "
                  f"lab {ref.nash_conv_last:.12e}  prototype {g.nash_conv(old.plans):.12e}")
            print(f"{'':14s}         average5  {g.nash_conv(run.average5()):.12e}  lab {ref.nash_conv:.12e}  "
                  f"prototype's linear {g.nash_conv(old.average()):.12e}")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "task":
        e12_cycle.lower_priority()
        kind, order, game = sys.argv[2:5]
        run_one(kind, order, game, sys.argv[5] if len(sys.argv) > 5 else None)
    elif what == "list":
        for t in tasks():
            done = part_path(*t[:4]).exists()
            print(f"{'done' if done else '    '} {t[0]:10s} {t[1]:5s} {t[2]:50s} {t[3] or '':10s} {t[4]:7.0f}s")
        print(f"recorded cost {sum(t[4] for t in tasks()) / 3600:.2f} process-hours")
    elif what == "all":
        e12_cycle.lower_priority()
        PARTS.mkdir(parents=True, exist_ok=True)
        jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        kinds = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
        run_all(jobs, kinds)
        merge()
    elif what == "merge":
        merge()
    elif what == "verify":
        verify()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
