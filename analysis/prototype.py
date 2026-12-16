"""A sequence-form prototype of predictive CFR on small games, for trying update rules quickly

    python analysis/prototype.py GAME [ITERATIONS] [--restart]

Loads the game as analysis/equilibria.py does and runs full-pass, alternating CFR with a
choice of local update (see `Rule`). It works on realisation plans and the payoff matrix, so
an iteration costs microseconds on a game with a handful of infosets, and it knows the exact
equilibrium from the LP, so a run can be traced by its distance to it. Run as a script it
prints a trace of PCFR+: NashConv, distance to the equilibrium, the regrets' size and the
support, at geometrically spaced iterations. Its `pcfr+` matches `lab run`'s to rounding.
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import equilibria  # noqa: E402


class Treeplex:
    """One player's sequences: `infosets` holds (parent sequence, the actions' sequences),
    parents before children"""

    def __init__(self, sf, p):
        self.n = len(sf.seqs[p])
        owner = {s: key[0] for key, s in sf.seqs[p].items() if key is not None}

        def depth(inf):
            parent = sf.parent[p][inf]
            return 0 if parent == 0 else 1 + depth(owner[parent])

        order = sorted(sf.parent[p], key=lambda inf: (depth(inf), inf))
        self.ids = order
        self.infosets = [(sf.parent[p][inf], np.array([sf.seqs[p][(inf, k)] for k in range(sf.actions[inf])]))
                         for inf in order]

    def plan(self, sigma):
        x = np.zeros(self.n)
        x[0] = 1.0
        for (parent, seqs), s in zip(self.infosets, sigma):
            x[seqs] = x[parent] * s
        return x

    def regrets(self, sigma, g):
        """Each infoset's counterfactual regrets against the sequence utilities `g`, and the
        strategy's value"""
        u = g.copy()
        out = [None] * len(self.infosets)
        for i in range(len(self.infosets) - 1, -1, -1):
            parent, seqs = self.infosets[i]
            q = u[seqs]
            v = sigma[i] @ q
            out[i] = q - v
            u[parent] += v
        return out, u[0]

    def best(self, g):
        u = g.copy()
        for parent, seqs in reversed(self.infosets):
            u[parent] += u[seqs].max()
        return u[0]

    def behaviour(self, x):
        """The behaviour strategy of a realisation plan (uniform where it doesn't reach)"""
        out = []
        for parent, seqs in self.infosets:
            out.append(x[seqs] / x[parent] if x[parent] > 1e-300 else np.full(len(seqs), 1.0 / len(seqs)))
        return out


class Game:
    def __init__(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.bin"
            subprocess.run([equilibria.LAB, "export", name, str(path)], check=True, capture_output=True)
            tree = equilibria.load(path)
        self.name = name
        self.sf = equilibria.SequenceForm(*tree)
        self.A = self.sf.matrix(0).toarray()
        self.tp = [Treeplex(self.sf, 0), Treeplex(self.sf, 1)]
        values = [n[4] for n in tree[0] if n[0] == 0]
        self.range = max(values) - min(values)
        self._solution = None

    def gradient(self, p, other_plan):
        return self.A @ other_plan if p == 0 else -(self.A.T @ other_plan)

    def nash_conv(self, plans):
        return self.tp[0].best(self.gradient(0, plans[1])) + self.tp[1].best(self.gradient(1, plans[0]))

    def solution(self):
        """An equilibrium's realisation plans, from the LP"""
        if self._solution is None:
            self._solution = [self.sf.solve(p)[1] for p in (0, 1)]
        return self._solution


def project_simplex(v, total):
    """The nearest point to v with x >= 0 and sum x = total"""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - total
    k = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def project_band(v, low, high):
    """The nearest point to v with x >= 0 and low <= sum x <= high"""
    x = np.maximum(v, 0.0)
    s = x.sum()
    if s < low:
        return project_simplex(v, low)
    if s > high:
        return project_simplex(v, high)
    return x


@dataclass
class Rule:
    """Regret matching+ with a prediction, and what is done to the regrets after each update

    alpha:   DCFR's regret discount exponent (None for none): PDCFR+ has 2.3
    low, high: the regrets' sum is kept within [low, high] times the infoset's scale, by
             Euclidean projection (None for no bound). low = high is optimistic gradient
             ascent on the simplex with step 1 / (low * scale).
    radial:  apply the upper bound by scaling the regrets down, not by projecting
    forget:  a constant discount of the regrets each iteration (1 for none)
    restart: restart from a better point when one has NashConv at most this share of the
             NashConv at the last restart (None for never). The candidates are the average
             plan since the last restart, the extrapolation if there is one, and the
             current iterate (which only restarts the average).
    restart_sum: the regrets' sum set when restarting from a strategy, times the scale;
             None keeps each infoset's sum as it is
    extrapolate: snapshots the extrapolation is over (0 for none): the affine combination
             of them whose combined step is smallest (reduced rank extrapolation, a form of
             Anderson acceleration), exact once the dynamics are linear with few modes
    spacing: iterations between snapshots
    space:   what is extrapolated: "plan" (the realisation plans played) or "state" (the
             regrets and predictions themselves, which then carry on from the extrapolated
             values)
    average: whether the average since the last restart is a candidate
    """
    predict: bool = True
    alpha: float | None = None
    low: float | None = None
    high: float | None = None
    radial: bool = False
    forget: float = 1.0
    restart: float | None = None
    restart_sum: float | None = None
    extrapolate: int = 0
    spacing: int = 1
    space: str = "plan"
    average: bool = True
    growth: float = 1.2


class Run:
    def __init__(self, game, rule):
        self.game, self.rule = game, rule
        self.R = [[np.zeros(len(s)) for _, s in tp.infosets] for tp in game.tp]
        self.m = [[np.zeros(len(s)) for _, s in tp.infosets] for tp in game.tp]
        self.scale = [[0.0] * len(tp.infosets) for tp in game.tp]
        self.sigma = [self.strategy(p, self.R[p], self.m[p]) for p in (0, 1)]
        self.plans = [game.tp[p].plan(self.sigma[p]) for p in (0, 1)]
        self.sums = [np.zeros(tp.n) for tp in game.tp]   # of realisation plans since the restart
        self.total = [np.zeros(tp.n) for tp in game.tp]  # of realisation plans, weighted by t
        self.count = 0
        self.t = 0
        self.checks = 0     # NashConv evaluations made for restarts
        self.restarts = 0
        self.taken = {"average": 0, "extrapolation": 0, "current": 0}
        self.anchor = None  # NashConv at the last restart
        self.best = None    # the best plans evaluated, and their NashConv
        self.next_check = 1
        self.snapshots = []

    def strategy(self, p, R, m):
        out = []
        for i, (Ri, mi) in enumerate(zip(R, m)):
            v = Ri + mi if self.rule.predict else Ri
            v = self.bound(v, self.scale[p][i])
            s = np.maximum(v, 0.0)
            total = s.sum()
            out.append(s / total if total > 0 else np.full(len(s), 1.0 / len(s)))
        return out

    def bound(self, v, scale):
        rule = self.rule
        if scale <= 0 or (rule.low is None and rule.high is None):
            return np.maximum(v, 0.0)
        low = 0.0 if rule.low is None else rule.low * scale
        high = np.inf if rule.high is None else rule.high * scale
        if rule.radial:
            x = project_band(v, low, np.inf)
            s = x.sum()
            return x * (high / s) if s > high else x
        return project_band(v, low, high)

    def step(self):
        game, rule = self.game, self.rule
        self.t += 1
        t = self.t
        played = []
        for p in (0, 1):
            g = game.gradient(p, self.plans[1 - p])
            r, _ = game.tp[p].regrets(self.sigma[p], g)
            # what the player played in its pass enters the averages, as in CFR
            played.append(self.plans[p])
            self.sums[p] += self.plans[p]
            self.total[p] += t * self.plans[p]
            discount = rule.forget
            if rule.alpha is not None and t > 1:
                discount *= (t - 1) ** rule.alpha / ((t - 1) ** rule.alpha + 1)
            for i, ri in enumerate(r):
                self.scale[p][i] = max(self.scale[p][i], np.abs(ri).sum())
                self.R[p][i] = self.bound(self.R[p][i] * discount + ri, self.scale[p][i])
                self.m[p][i] = ri
            self.sigma[p] = self.strategy(p, self.R[p], self.m[p])
            self.plans[p] = game.tp[p].plan(self.sigma[p])
        self.count += 1
        if rule.extrapolate and self.count % rule.spacing == 0:
            self.snapshots.append(self.snapshot(played))
            del self.snapshots[:-(rule.extrapolate + 1)]
        if rule.restart is not None:
            self.maybe_restart()

    def snapshot(self, played):
        if self.rule.space == "plan":
            return np.concatenate(played)
        return np.concatenate(self.R[0] + self.R[1] + self.m[0] + self.m[1])

    def from_plans(self, target):
        """The state that plays `target` (per sequence, at least 0): at each infoset where
        it has any weight, its shares times the regret sum the rule sets, without a
        prediction; elsewhere the state as it is"""
        R = [[x.copy() for x in self.R[p]] for p in (0, 1)]
        m = [[x.copy() for x in self.m[p]] for p in (0, 1)]
        for p in (0, 1):
            for i, (parent, seqs) in enumerate(self.game.tp[p].infosets):
                total = target[p][seqs].sum()
                mass = self.R[p][i].sum() if self.rule.restart_sum is None else self.rule.restart_sum * self.scale[p][i]
                if total > 0 and mass > 0:
                    R[p][i] = target[p][seqs] / total * mass
                    m[p][i] = np.zeros(len(seqs))
        return R, m

    def split(self, vector, parts):
        """`vector` cut into per-infoset arrays, for each of `parts` lists of both players"""
        out, at = [], 0
        for _ in range(parts):
            for p in (0, 1):
                block = []
                for _, seqs in self.game.tp[p].infosets:
                    block.append(vector[at:at + len(seqs)])
                    at += len(seqs)
                out.append(block)
        return out

    def extrapolated(self):
        """The state at the snapshots' affine combination with the smallest combined step,
        or None with too few snapshots"""
        if len(self.snapshots) < 3:
            return None
        z = np.array(self.snapshots)
        d = np.diff(z, axis=0)
        gram = d @ d.T
        if not np.trace(gram) > 0:
            return None
        gram += 1e-10 * np.trace(gram) / len(gram) * np.eye(len(gram))
        c = np.linalg.lstsq(gram, np.ones(len(gram)), rcond=None)[0]
        if not abs(c.sum()) > 1e-300:
            return None
        point = (c / c.sum()) @ z[1:]
        if self.rule.space == "state":
            R0, R1, m0, m1 = self.split(point, 2)
            return [[np.maximum(x, 0.0) for x in R0], [np.maximum(x, 0.0) for x in R1]], [m0, m1]
        n = self.game.tp[0].n
        return self.from_plans([np.maximum(point[:n], 0.0), np.maximum(point[n:], 0.0)])

    def evaluate(self, state):
        R, m = state
        plans = [self.game.tp[p].plan(self.strategy(p, R[p], m[p])) for p in (0, 1)]
        self.checks += 1
        return self.game.nash_conv(plans), plans

    def maybe_restart(self):
        game, rule = self.game, self.rule
        if self.anchor is None:
            self.anchor = game.nash_conv(self.plans)
            self.best = ([x.copy() for x in self.plans], self.anchor)
            self.checks += 1
        if self.count < self.next_check:
            return
        self.next_check = max(self.count + 1, int(self.count * rule.growth))
        found = None  # (NashConv, plans, state, kind)
        if rule.average:
            state = self.from_plans([s / self.count for s in self.sums])
            gap, plans = self.evaluate(state)
            found = (gap, plans, state, "average")
        if rule.extrapolate:
            state = self.extrapolated()
            if state is not None:
                gap, plans = self.evaluate(state)
                if found is None or gap < found[0]:
                    found = (gap, plans, state, "extrapolation")
        if found is None or found[0] > rule.restart * self.anchor:
            return
        now = game.nash_conv(self.plans)
        self.checks += 1
        if now < found[0]:
            found = (now, self.plans, None, "current")
        gap, plans, state, kind = found
        self.taken[kind] += 1
        self.best = ([x.copy() for x in plans], gap)
        self.snapshots = []
        if state is not None:
            self.R, self.m = state
        for p in (0, 1):
            self.sigma[p] = self.strategy(p, self.R[p], self.m[p])
            self.plans[p] = game.tp[p].plan(self.sigma[p])
            self.sums[p][:] = 0.0
        self.count = 0
        self.next_check = 1
        self.anchor = gap
        self.restarts += 1

    def average(self):
        """The plans' average, weighted by the iteration"""
        return [s / max(s[0], 1e-300) for s in self.total]


def trace(game, rule, iterations, per_decade=4):
    """Rows of (t, last NashConv, average's NashConv, distance to the equilibrium, the mean of
    the regrets' sum over the scale, sequences played, checks, restarts)"""
    run = Run(game, rule)
    solution = game.solution()
    points = sorted({int(round(10 ** (k / per_decade))) for k in range(int(np.log10(iterations) * per_decade) + 1)} | {iterations})
    rows = []
    for target in points:
        while run.t + run.checks < target:
            run.step()
        dist = np.sqrt(sum(((run.plans[p] - solution[p]) ** 2).sum() for p in (0, 1)))
        sizes = [R.sum() / s for p in (0, 1) for R, s in zip(run.R[p], run.scale[p]) if s > 0]
        played = sum(int((run.plans[p] > 1e-9).sum()) for p in (0, 1))
        rows.append((run.t + run.checks, game.nash_conv(run.plans), game.nash_conv(run.average()), dist,
                     float(np.mean(sizes)) if sizes else 0.0, played, run.checks, run.restarts))
    return rows


def show(rows):
    print(f"{'t':>8} {'last':>9} {'average':>9} {'distance':>9} {'regrets':>9} {'played':>6} {'checks':>6} {'restarts':>8}")
    for t, last, avg, dist, size, played, checks, restarts in rows:
        print(f"{t:8d} {last:9.1e} {avg:9.1e} {dist:9.1e} {size:9.2e} {played:6d} {checks:6d} {restarts:8d}")


if __name__ == "__main__":
    game = Game(sys.argv[1])
    rule = Rule(restart=0.5, extrapolate=10, spacing=10) if "--restart" in sys.argv else Rule()
    show(trace(game, rule, int(sys.argv[2]) if len(sys.argv) > 2 else 10000))
