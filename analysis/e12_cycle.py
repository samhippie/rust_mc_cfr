"""Is PDCFR+'s plateau on the hard games a cycle of its last iterate, and does the
prediction cause it? (E12, on the sequence-form prototype)

    python analysis/e12_cycle.py check T NAME...
    python analysis/e12_cycle.py predict ITERATIONS MODE NAME...
    python analysis/e12_cycle.py restart T NAME...
    python analysis/e12_cycle.py model

check    PDCFR+ for T iterations, then NashConv (over the payoff range) of the iterates
         at T, T+1 and T+2, of the midpoint of T and T+1, and of the average; with how far
         the plans move from T to T+1 and from T to T+2 (L1). A cycle of period two
         moves far in one iteration and comes back in two. Writes results/e12-cycle.csv;
         with MODE=... in the environment (a prediction as for `predict`), the same for
         that prediction, into results/e12-cycle-modes.csv.
predict  PDCFR+ with another prediction: `last` (the last instantaneous regret, as
         published), `none`, `mean2` (the mean of the last two instantaneous regrets,
         which cancels a cycle of period two and nearly keeps a trend), or `theta:X` (X
         times the last). Prints the last iterate's and the average's NashConv at
         log-spaced marks, and where the better of them first reaches 1e-13 of the range.
         Appends to results/e12-predict.csv.
restart  PDCFR+ to T, then a restart as the restart rule makes it, from the average since
         the start or from the midpoint of the last two iterates, against carrying on: the
         last iterate's NashConv 0 to 3,000 iterations later. With SCALES=K,... in the
         environment, also with each infoset's regret sum times each K (larger sums take
         smaller steps). Appends to results/e12-cycle-restart.csv.
model    The cycle in a model of one infoset, with the numbers of the infoset below.

What the cycle is, on leduc+skew:2:883+drop:0.25:838 at 30,000 iterations: at one infoset
of player 2 the equilibrium plays an action 0.31% of the time. After an iteration that
doesn't play it, the action's regret is 0.0074, about what 0.31% takes against the
other action's 2.37, but the prediction adds that iteration's 0.0074 again, so the
iterate plays it 0.62%. At that share the action's regret for the iteration is -0.0081,
the floor clips its total to 0, and the next iteration doesn't play it at all. A regret
sum three times as large makes each iteration's swing small next to the regret the action
needs, and the cycle dies out (`SCALES=3 ... restart`).

The model (`model`): if the action's regret for an iteration falls by k for each unit of
share it plays, and the infoset's regrets sum to S, the share follows a linear recurrence
that diverges in a cycle of period two (until the floor stops it) when g = k/S is above
2 / (1 + 2 theta), theta being the prediction's scale: 2/3 as published, 1 with half the
prediction, 2 without any. At the infoset above g is 1.05, and the model's cycle is the
one observed, 0.62% and 0. Tripling S takes g to 0.35; a restart that keeps S keeps g.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prototype as pt  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def lower_priority():
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


class Predict(pt.Run):
    """PDCFR+ with another prediction: the published step, but with m set by `mode`"""

    def __init__(self, game, rule, mode="last"):
        self.mode = mode
        self.theta = float(mode.split(":")[1]) if mode.startswith("theta:") else 1.0
        super().__init__(game, rule)
        self.prev = [[np.zeros(len(s)) for _, s in tp.infosets] for tp in game.tp]

    def step(self):
        game, rule = self.game, self.rule
        self.t += 1
        t = self.t
        for p in (0, 1):
            g = game.gradient(p, self.plans[1 - p])
            r, _ = game.tp[p].regrets(self.sigma[p], g)
            self.sums[p] += self.plans[p]
            self.total[p] += t * self.plans[p]
            discount = rule.forget
            if rule.alpha is not None and t > 1:
                discount *= (t - 1) ** rule.alpha / ((t - 1) ** rule.alpha + 1)
            for i, ri in enumerate(r):
                self.scale[p][i] = max(self.scale[p][i], np.abs(ri).sum())
                self.R[p][i] = self.bound(self.R[p][i] * discount + ri, self.scale[p][i])
                if self.mode == "mean2":
                    self.m[p][i] = 0.5 * (ri + self.prev[p][i])
                    self.prev[p][i] = ri
                elif self.mode == "none":
                    self.m[p][i] = np.zeros_like(ri)
                else:
                    self.m[p][i] = self.theta * ri
            self.sigma[p] = self.strategy(p, self.R[p], self.m[p])
            self.plans[p] = game.tp[p].plan(self.sigma[p])
        self.count += 1


def check(name, T, mode="last"):
    g = pt.Game(name)
    run = Predict(g, pt.Rule(alpha=2.3, predict=mode != "none"), mode) if mode != "last" else pt.Run(g, pt.Rule(alpha=2.3))
    t0 = time.time()
    for _ in range(T):
        run.step()
    x = []
    for k in range(3):
        x.append([v.copy() for v in run.plans])
        if k < 2:
            run.step()
    nc = lambda plans: g.nash_conv(plans) / g.range
    mid = [(a + b) / 2 for a, b in zip(x[0], x[1])]
    # the average up to T (run.total holds T + 2 iterations now; take the two back out)
    total = [s - (T + 1) * a - (T + 2) * b for s, a, b in zip(run.total, x[1], x[2])]
    average = [s / max(s[0], 1e-300) for s in total]
    l1 = lambda a, b: float(sum(np.abs(u - v).sum() for u, v in zip(a, b)))
    row = dict(game=name, T=T, sequences=max(tp.n for tp in g.tp), last=nc(x[0]), next=nc(x[1]), after=nc(x[2]),
               midpoint=nc(mid), average=nc(average), move1=l1(x[0], x[1]), move2=l1(x[0], x[2]), seconds=time.time() - t0)
    return row if mode == "last" else {"mode": mode, **row}


def model():
    """One infoset: the rare action's regret sum x (floored at 0), the prediction theta times the
    last iteration's regret r, the share s = max(0, x + theta r) / S, and r = c - k s"""
    # leduc+skew:2:883+drop:0.25:838, player 2's infoset at 30,000 iterations: the regret for an
    # iteration at shares 0 and 0.6224%, and the sum the strategy is normalised by
    c, k = 0.007426, (0.007426 + 0.008144) / 0.006224
    S = 2.371438 + 2 * 0.007426
    g = k / S
    print(f"k {k:.3f}, S {S:.3f}, g = k/S {g:.3f}")

    def shares(theta, scale=1.0, n=400):
        x, m, out = c / k * S * scale * 1.01, 0.0, []
        for _ in range(n):
            s = max(0.0, x + theta * m) / (S * scale)
            r = c - k * s
            x, m = max(0.0, x + r), r
            out.append(s)
        return np.array(out[-50:])
    for theta in (1.0, 0.75, 0.5, 0.25, 0.0):
        x = shares(theta)
        print(f"prediction x{theta}: threshold {2 / (1 + 2 * theta):.2f}; shares at the end {x.max():.3%} and {x.min():.3%}")
    for scale in (1.5, 3.0, 10.0):
        x = shares(1.0, scale)
        print(f"regret sum x{scale:g} (g {g / scale:.2f}): shares at the end {x.max():.3%} and {x.min():.3%}")


def predict(name, iterations, mode, per_decade=8, floor=1e-13):
    g = pt.Game(name)
    rule = pt.Rule(alpha=2.3, predict=mode != "none")
    run = Predict(g, rule, mode)
    marks = set(np.unique(np.round(np.logspace(1, np.log10(iterations), int(per_decade * (np.log10(iterations) - 1)) + 1))).astype(int))
    rows, hit = [], None
    t0 = time.time()
    for t in range(1, iterations + 1):
        run.step()
        if t in marks or t == iterations:
            last = g.nash_conv(run.plans) / g.range
            avg = g.nash_conv(run.average()) / g.range
            rows.append(dict(game=name, mode=mode, t=t, last=last, average=avg))
            if min(last, avg) <= floor:
                hit = t
                break
    for row in rows:
        row["converged"] = hit
        row["seconds"] = time.time() - t0
    return rows, hit


def restart(name, T, scales=(1.0,), offsets=(0, 1, 2, 3, 5, 10, 30, 100, 300, 1000, 3000)):
    """PDCFR+ to T, then copies: one carries on, the others restart from the average since
    the start (as the restart rule would: each infoset's regret sum shared out in the
    average's proportions, prediction dropped) or from the midpoint of the last two
    iterates, with each infoset's regret sum times each of `scales`. The last iterate's
    NashConv (over the range) at `offsets` iterations later"""
    import copy
    g = pt.Game(name)
    run = pt.Run(g, pt.Rule(alpha=2.3))
    for _ in range(T - 1):
        run.step()
    before = [x.copy() for x in run.plans]
    run.step()
    runs = {"carry on": run}
    targets = [("average", [s / run.count for s in run.sums]), ("midpoint", [(a + b) / 2 for a, b in zip(before, run.plans)])]
    for (kind, target), scale in [(t, k) for k in scales for t in targets]:
        other = copy.deepcopy(run, {id(g): g})
        R, other.m = other.from_plans(target)
        other.R = [[x * scale for x in Rp] for Rp in R]
        for p in (0, 1):
            other.sigma[p] = other.strategy(p, other.R[p], other.m[p])
            other.plans[p] = g.tp[p].plan(other.sigma[p])
        runs[kind if scale == 1.0 else f"{kind} x{scale:g}"] = other
    rows = []
    for kind, r in runs.items():
        done = 0
        for k in offsets:
            while done < k:
                r.step()
                done += 1
            rows.append(dict(game=name, T=T, kind=kind, after=k, last=g.nash_conv(r.plans) / g.range))
    return rows


def append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "check":
        import os
        T, mode = int(sys.argv[2]), os.environ.get("MODE", "last")
        for name in sys.argv[3:]:
            row = check(name, T, mode)
            append(RESULTS / ("e12-cycle.csv" if mode == "last" else "e12-cycle-modes.csv"), [row])
            print(f"{name} ({mode}): last {row['last']:.2e}, next {row['next']:.2e}, after {row['after']:.2e}, midpoint {row['midpoint']:.2e}, "
                  f"average {row['average']:.2e}; moves {row['move1']:.2e} in one, {row['move2']:.2e} in two [{row['seconds']:.0f}s]", flush=True)
    elif what == "predict":
        iterations, mode = int(sys.argv[2]), sys.argv[3]
        for name in sys.argv[4:]:
            rows, hit = predict(name, iterations, mode)
            append(RESULTS / "e12-predict.csv", rows)
            line = " ".join(f"{r['t']}:{np.log10(max(min(r['last'], r['average']), 1e-17)):.1f}" for r in rows[::3])
            print(f"{name} {mode}: converged at {hit} | {line} | last {rows[-1]['last']:.1e}, average {rows[-1]['average']:.1e} "
                  f"[{rows[-1]['seconds']:.0f}s]", flush=True)
    elif what == "restart":
        import os
        T = int(sys.argv[2])
        scales = tuple(float(k) for k in os.environ.get("SCALES", "1").split(","))
        for name in sys.argv[3:]:
            rows = restart(name, T, scales)
            append(RESULTS / "e12-cycle-restart.csv", rows)
            for kind in dict.fromkeys(r["kind"] for r in rows):
                line = " ".join(f"{r['after']}:{r['last']:.1e}" for r in rows if r["kind"] == kind)
                print(f"{name} {kind}: {line}", flush=True)
    elif what == "model":
        model()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
