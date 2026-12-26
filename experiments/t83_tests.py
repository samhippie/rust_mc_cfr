"""Topic 83: checks of t83_core.py on USED games only (topic 72's, follow-up F5's)

    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe experiments/t83_tests.py reference      runs of t45_learn.run and t76_learn.aims -> HOME/tests, for `same`
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t83_tests.py same             the update against them, move by move
                                                                            code             worths, derivative, forecast and run 1's way of measuring against other people's code or by differences
                                                                            linear           real runs from very close to the solution against exact linear steps, on one Goofspiel, one dice and one duel; the time of a pass
"""

import ctypes
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
NOTES = "C:/Users/Sam/repos/claude-scratch"
OLD = {"goofspiel": "t72/games/goofspiel_4_info_winners_noise_0.2_57825.json", "dice": "t72/games/liars_dice_4_skew_0.5_44630_noise_0.02_44630.json", "duel": "f5/games/duel_seed_55245.json"}
SEEDS = {"goofspiel": 57825, "dice": 44630, "duel": 55245}
CASES = [(kind, step, way) for kind in OLD for step in (1.0, 0.3) for way in ("in turn", "at once")]
T, HOLD = 230, 23


def stem(kind, step, way):
    return f"tests/{kind}-{step:g}-{way.replace(' ', '-')}"


def reference():
    """In turn: t45_learn.run. At once: t76_learn.aims, played as a table, the floor of its `lift` left out"""
    import t45_learn as N
    import t76_learn as L
    import torch
    import t71_core as C
    C.use("t71")
    home = C.DATA / "t83/tests"
    home.mkdir(parents=True, exist_ok=True)
    for kind, step, way in CASES:
        g = N.L.Game(str(C.DATA / OLD[kind]))
        if way == "in turn":
            play, _, _, _ = N.run(g, eta=step, alpha=0.045, every=HOLD, passes=T)
        else:
            play = copy = g.legal.double() / g.legal.sum(1, keepdim=True)
            for t in range(1, T + 1):
                play = torch.where(g.legal, L.aims(g, play, copy.clamp_min(1e-300).log(), 0.045, step, False).exp(), 0.0)
                if t % HOLD == 0:
                    copy = play.clone()
        x = play.contiguous()
        with open(home.parent / (stem(kind, step, way) + ".f64"), "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    print(f"{len(CASES)} runs of {T} passes, a copy every {HOLD}: {time.process_time():.0f} s")


if sys.argv[1:] == ["reference"]:
    reference()
    sys.exit()

import t83_core as K
from t83_core import C

import numpy as np

OK = []


def say(name, good, text=""):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)


def game(kind, scaled=True):
    return K.Game(C.DATA / OLD[kind], scaled)


def same():
    for kind, step, way in CASES:
        g = game(kind, False)
        mine = g.table(K.run(g, g.even(), T, step, HOLD, way)["play"])
        old = np.fromfile(C.HOME / (stem(kind, step, way) + ".f64")).reshape(g.n, g.A)
        off = np.abs(mine - old).max()
        say(f"{kind}, step {step:g}, {way}", off < 1e-9, f"the play after {T} passes is off by {off:.0e} at most; it moved by {np.abs(old - g.table([t.even for t in g.seats])).max():.2f} from even play")


def by_endings(path, table, unit):
    """What seat 1 wins, ending by ending, from the file alone"""
    j = json.loads(open(path).read())
    A = j["actions"]
    slots = [[*o[0], *o[1]] for o in j["own"]]

    def value(x):
        return sum(c * v * unit * math.prod(x[m // A, m % A] for m in o) for c, v, o in zip(j["chance"], j["value"], slots))
    return value


def code():
    sys.path[:0] = [NOTES + "/research_topics_11/candidates/c-scripts", NOTES + "/research_topics_10/critic-scripts"]
    os.chdir(NOTES)                                                         # the plan's scripts look for each other from there
    import renew_circles
    import renew_forecast_core
    from k_f_chase import Game as Theirs
    rng = np.random.default_rng(1)
    for kind in OLD:
        g = game(kind)
        path = C.DATA / OLD[kind]
        x = [g.normal(p, 1.5 * rng.normal(size=t.k))[1] for p, t in enumerate(g.seats)]
        rest = K.Rest(g, [np.log(y) for y in x])
        table, value, v = g.table(x), by_endings(path, None, g.unit), g.visits(x)
        base, off, small, n = value(table), 0.0, 0.0, 0
        for p, t in enumerate(g.seats):
            for m in rng.choice(t.k, 12, replace=False):
                i, a = divmod(int(t.slot[m]), g.A)
                y = table.copy()
                y[i, a] += 0.5
                q = (value(y) - base) / (0.5 * v[p][t.at[m]]) * (1 - 2 * p)      # what seat 1 wins is linear in one chance, so the step's size doesn't matter
                off, small, n = max(off, abs(q - rest.q[p][m])), max(small, abs(q - rest.q[p][m]) * v[p][t.at[m]]), n + 1
        say(f"{kind}: worths", small < 1e-14, f"{n} moves, by a change of one chance, ending by ending: off by {off:.0e} at most, {small:.0e} times the place's visits (a difference can't be read finer at a rare place)")
        their = Theirs(path)
        their.v = their.v * g.unit
        say(f"{kind}: error", abs(their.error(table) - K.whole(g, x)) < 1e-12, f"{K.whole(g, x):.6f}, the critic's reader the same")
        logs = K.run(g, g.even(), 600, 1.0, 100, "in turn")["last"]
        y = [np.exp(z) for z in logs]
        (J, slots), (J2, slots2, _) = K.derivative(g, y), renew_circles.jac(their, g.table(y))
        say(f"{kind}: derivative", np.array_equal(slots, slots2) and np.abs(J - J2).max() < 1e-9 * np.abs(J2).max(), f"{len(slots)} moves, off by {np.abs(J - J2).max():.0e} from the plan's `jac`, whose largest entry is {np.abs(J2).max():.2f}")
    a, off = 0.045, 0.0
    for way, turn, ref in (("at once", 0, "copy"), ("in turn", 1, "copy"), ("mean", 0, "mean")):
        for h in (5 * a, 13 * a, 21 * a):
            for f in K.HOLDS:
                for even in (0, 0.05):
                    s, N, b = K.setting(h)
                    n = K.length(b, f)
                    k = K.holds(N, n, 6)
                    one, two = K.after(s, h / 2, n, k, way, even), renew_forecast_core.after(s, h / 2, n, k, turn, ref, even)
                    off = max(off, abs(one / two - 1))
    say("the forecast's one circle", off < 1e-9, f"90 settings, off by {off:.0e} from the plan's `after`")
    # run 1's measures on two matrix games, by the plan's own mock
    sys.argv = ["renew_even.py", "read"]
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        import renew_even as M
    sys.argv = ["t83_tests.py", "code"]
    off = 0.0
    for draw in range(2):
        A = rng.normal(size=(8, 8))
        A *= 2 / np.ptp(A)
        file = C.HOME / f"tests/matrix-{draw}.json"
        C.write(file, json.dumps(dict(game=f"matrix-{draw}", actions=8, player=[0, 1], before=[-1, -1], legal=[list(range(8))] * 2, chance=[1.0] * 64, value=[float(v) for v in A.reshape(-1)], own=[[[i], [8 + j]] for i in range(8) for j in range(8)])))
        g = K.Game(file)
        for way in K.WAYS:
            N, s, n, passes = 40, 0.5, 7, 240
            x = K.run(g, g.even(), passes, s, n, way, 0.05, average_from=N, looks=looks(passes, N))
            last, average = np.mean(x["errors"]), K.whole(g, x["average"])
            old = M.run(A, s, n, passes, N, way, 0.05)[:2]
            off = max(off, abs(last - old[0]), abs(average - old[1]))
    say("run 1's two errors", off < 1e-12, f"two matrix games, three ways, 5% even play: off by {off:.0e} from the plan's renew_even.py")


def looks(passes, N):
    """Ten passes over the last N (t83_run.py uses the same)"""
    return np.linspace(passes - N + 1, passes, 10).round().astype(int)


def linear():
    """The drift's end over its start, from a kick a ten-thousandth as large as the runs'. By the whole derivative and this very kick: what the code must give. By circles, all kicked alike: what the plan forecasts"""
    for kind in OLD:
        g = game(kind)
        for even in (0.0, K.EVEN):
            begun = time.process_time()
            rest, passes, before, after, good = K.solution(g, SEEDS[kind], even)
            used, J = time.process_time() - begun, K.derivative(g, rest.x)[0]
            circles = np.linalg.eigvals(J).imag
            line = K.Linear(g, rest, even)
            step, N, b = K.setting(circles.max())
            print(f"{kind}, even play {even:g}: rest point after {passes} passes, whole error {K.whole(g, rest.x):.1e}, drift before {before:.1e} and after the runs' kick {after:.1e}, {'at rest' if good else 'NOT AT REST'}; {used:.1f} s; "
                  f"chase {circles.max() / K.PULL:.2f} pulls at the {len(J)} moves asked for, {np.linalg.eigvals(line.J).imag.max() / K.PULL:.2f} at all {len(line.J)}; step {step:.3f}, N {N:.0f}, b {b:.1f}", flush=True)
            rng = np.random.default_rng(5)
            begin = [g.normal(p, z + 1e-6 * rng.normal(size=len(z)) * (x > K.LEAST_CHANCE))[0] for p, (z, x) in enumerate(zip(rest.logs, rest.x))]
            first = rest.drift([np.exp(z) for z in begin])
            for way in K.WAYS if not even else K.WAYS[:1]:
                for f in (0.4, 1.6):
                    n = K.length(b, f)
                    k = K.holds(N, n, 6)
                    begun = time.process_time()
                    x = K.run(g, begin, n * k, step, n, way, even)["last"]
                    used = time.process_time() - begun
                    base = K.Rest(g, K.run(g, rest.logs, n * k, step, n, way, even)["last"])      # where the same run goes without the kick, so that the solution's own remaining motion is taken off
                    real, want, plan = base.drift([np.exp(z) for z in x]) / first, line.ratio(line.kick(begin), step, n, k, way), K.forecast(circles, step, n, k, way, even)
                    say(f"  {way}, {f} b, hold {n}, {n * k} passes", abs(real / want - 1) < 0.02, f"measured {real:.4g}, by exact linear steps of this kick {want:.4g}, by circles kicked alike {plan:.3g}; {1000 * used / (n * k):.2f} ms a pass")


if __name__ == "__main__":
    stages = dict(same=same, code=code, linear=linear)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(f"tests {sys.argv[1]}")
    with C.lock(60):
        stages[sys.argv[1]]()
    print(f"{sum(OK)} of {len(OK)} hold; {C.spent():.0f} core-seconds in all")
    sys.exit(not all(OK))
