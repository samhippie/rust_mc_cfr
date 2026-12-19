"""E12: trend restarts, a try at skipping the plateaus of the games restarts don't solve

    python analysis/e12_trend.py ITERATIONS VARIANT GAME [GAME ...]
        VARIANT: plain (PDCFR+), raw or smoothed; set PLAIN=1 to run plain PDCFR+ first too

On a plateau PDCFR+'s iterate drifts slowly towards where it ends while NashConv barely
moves, and the run collapses to rounding error once the actions it will drop reach zero
(analysis/e12_resist.py settle). A trend restart extrapolates that drift until the first
action reaches zero and restarts there, keeping each infoset's regret sum as /restart-avg
does. Both variants check at iterations start, start * growth, ... after the last restart
(growth 1.5):

raw       start 100: the drift is between the iterate at c/2 and at c; restart when the
          extrapolated point's NashConv is at most the iterate's
smoothed  start 200: W1 and W2 are the iterate's average plans over [c/4, c/2] and [c/2, c];
          only on a plateau (W2's NashConv above half W1's), extrapolate from W2 along
          W2 - W1, and restart when that point's NashConv is at most W2's and the iterate's

Runs on analysis/prototype.py's sequence form (PDCFR+ is Rule(alpha=2.3) there). Prints, per
game, the first checkpoint whose last iterate is at 1e-13 of the payoff range, log10 of the
better of the last iterate's and the average's NashConv at 13 checkpoints, and the restarts.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prototype as pt  # noqa: E402


def candidate(old, new, frac=1.0):
    """new + s (new - old) for the largest s that keeps every sequence at least 0, times frac;
    None when nothing decreases"""
    d = [b - a for a, b in zip(old, new)]
    s = np.inf
    for x, dd in zip(new, d):
        down = dd < -1e-300
        if down.any():
            s = min(s, float(np.min(x[down] / -dd[down])))
    if not np.isfinite(s):
        return None, 0.0
    s *= frac
    return [np.maximum(x + s * dd, 0.0) for x, dd in zip(new, d)], s


class RawTrend(pt.Run):
    def __init__(self, game, rule, start=100, growth=1.5, accept=1.0, frac=1.0):
        super().__init__(game, rule)
        self.accept, self.frac = accept, frac
        self.checks_at, c = set(), start
        while c < 10 ** 9:
            self.checks_at.add(int(c))
            c *= growth
        self.since = 0
        self.snaps = {}
        self.log = []      # (t, tried, accepted)

    def restart_at(self, plans):
        self.R, self.m = self.from_plans(plans)
        for p in (0, 1):
            self.sigma[p] = self.strategy(p, self.R[p], self.m[p])
            self.plans[p] = self.game.tp[p].plan(self.sigma[p])

    def step(self):
        super().step()
        self.since += 1
        c = self.since
        if c in self.checks_at or (2 * c) in self.checks_at or (2 * c + 1) in self.checks_at:
            self.snaps[c] = [x.copy() for x in self.plans]
        if c not in self.checks_at or c // 2 not in self.snaps:
            return
        plans, _ = candidate(self.snaps[c // 2], self.plans, self.frac)
        if plans is None:
            return
        g = self.game
        ok = g.nash_conv(plans) <= self.accept * g.nash_conv(self.plans)
        self.log.append((self.t, True, ok))
        if ok:
            self.restart_at(plans)
            self.since = 0
            self.snaps = {}


class SmoothedTrend(RawTrend):
    def __init__(self, game, rule, start=200, growth=1.5, frac=1.0):
        super().__init__(game, rule, start, growth, 1.0, frac)
        self.keep_at = self.checks_at | {c // 2 for c in self.checks_at} | {c // 4 for c in self.checks_at}
        self.cum = [np.zeros(tp.n) for tp in game.tp]

    def step(self):
        pt.Run.step(self)
        self.since += 1
        c = self.since
        for p in (0, 1):
            self.cum[p] += self.plans[p]
        if c in self.keep_at:
            self.snaps[c] = [x.copy() for x in self.cum]
        if c not in self.checks_at or c // 4 not in self.snaps or c // 2 not in self.snaps:
            return
        g = self.game
        a, h, q = self.snaps[c // 4], self.snaps[c // 2], self.cum
        w1 = [(y - x) / (c // 2 - c // 4) for x, y in zip(a, h)]
        w2 = [(y - x) / (c - c // 2) for x, y in zip(h, q)]
        n1, n2 = g.nash_conv(w1), g.nash_conv(w2)
        if n2 <= 0.5 * n1:
            self.log.append((self.t, False, False))
            return
        plans, _ = candidate(w1, w2, self.frac)
        if plans is None:
            return
        ok = g.nash_conv(plans) <= min(n2, g.nash_conv(self.plans))
        self.log.append((self.t, True, ok))
        if ok:
            self.restart_at(plans)
            for p in (0, 1):
                self.cum[p][:] = 0.0
            self.since = 0
            self.snaps = {}


def trace(g, run, iterations):
    marks = set(np.unique(np.round(np.logspace(2, np.log10(iterations), 13)).astype(int)).tolist())
    line, hit = [], None
    for t in range(1, iterations + 1):
        run.step()
        if t in marks:
            last = g.nash_conv(run.plans) / g.range
            average = g.nash_conv(run.average()) / g.range
            line.append(f"{t}:{np.log10(max(min(last, average), 1e-17)):.1f}")
            if last <= 1e-13:
                hit = t
                break
    return hit, line


def main():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    iterations, variant = int(sys.argv[1]), sys.argv[2]
    make = {"plain": pt.Run, "raw": RawTrend, "smoothed": SmoothedTrend}[variant]
    for name in sys.argv[3:]:
        g = pt.Game(name)
        runs = [("pdcfr+", pt.Run)] if os.environ.get("PLAIN") and variant != "plain" else []
        for label, kind in runs + [(variant, make)]:
            t0 = time.time()
            run = kind(g, pt.Rule(alpha=2.3))
            hit, line = trace(g, run, iterations)
            extra = ""
            if kind is not pt.Run:
                tried = [e for e in run.log if e[1]]
                done = [e for e in tried if e[2]]
                extra = f" | {len(done)} restarts, {len(tried)} tried, {len(run.log)} checks; restarts at {[e[0] for e in done][:10]}"
            print(f"{name} {label}: floor at {hit} | " + " ".join(line) + extra + f" [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
