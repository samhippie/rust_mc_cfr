"""Tests of topic T54's code. python th54_tests.py        (used games and trial seeds only, about 15 seconds)

1. th54_run.rs against the toolkit (half prediction, and no prediction) and against the critic's own version of the pull, pass by pass, before rounding has grown.
2. Half prediction in th54_run.rs and in the lab's program: passes to 1e-6 on noisy trees.
3. A built table has the solution, the rotations and the losses that it was built for, by the exact solver."""
import importlib.util
import sys

sys.dont_write_bytecode = True

import numpy as np
import th_games as G
import th54_games as X
import th54_run as R

spec = importlib.util.spec_from_file_location("critic", X.SIDE / "critique-L/rule.py")
critic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(critic)


def apart(a, b):
    return float(np.max(np.abs(np.array(a) - b) / np.maximum(np.abs(b), 1e-6)))


def first(at, e, m=1e-6):
    e = np.array(e)
    over = np.flatnonzero(~(e <= m))
    k = over[-1] + 1 if len(over) else 0
    return at[k] if k < len(e) else at[-1] + 1


if __name__ == "__main__":
    at = list(range(1, 41))
    for name in ("kuhn", "leduc:cap=1", "signal:seed=1085003"):
        g = X.game(name, 1_049_999)
        o = R.ours(g, R.OURS | R.NONE, 40, at)
        for arm, rule in (("half", G.Rule(alpha=2.3, floor=True, theta=0.5, gamma=5)), ("none", G.Rule(alpha=2.3, floor=True, gamma=5))):
            e = []
            G.run(g, rule, 40, lambda t, s: e.append(s.errors()))
            av, last = np.array(e).T / g.range
            d = apart(o[arm]["last"], last), apart(o[arm]["average"], av)
            print(name, arm, "against the toolkit, last and average:", *(f"{x:.1e}" for x in d))
            assert max(d) < 1e-3
        for arm, c in (("pull", critic.grow), ("c23", lambda t: 23.0)):
            curves, _ = critic.pull(g, 40, at, c)
            d = [apart(o[arm][k], c) for k, c in zip(("last", "average", "third"), curves)]
            print(name, arm, "against the critic's, last, average, own clock:", *(f"{x:.1e}" for x in d))
            assert max(d) < 1e-3
    at = R.looks(10_000)
    for name in ("leduc:cap=1", "signal:seed=1085003", "signal:seed=1085004", "duel:seed=1085006", "duel:seed=1085010", "liars-dice:sides=3:dice=1-1+noise:0.01:1075419"):
        g = X.game(name, 1_049_998)
        o = R.ours(g, {k: R.OURS[k] for k in ("half", "restart")}, 10_000, at)
        for arm, r in o.items():
            k, last, av = R.lab(g, R.LAB["lab-" + arm], 10_000, at)
            best = np.minimum(r["average"], r["third"])
            print(f"{name} {arm} to 1e-6, last / average / better: here", *(first(r["at"], v) for v in (r["last"], best, np.minimum(r["last"], best))), " lab", *(first(k, v) for v in (last, av, np.minimum(last, av))))
            if name == "leduc:cap=1":
                n = [x for x in r["at"] if x <= 60]
                a = dict(zip(k, zip(last, av)))
                d = [max(abs(r["last"][i] / a[x][0] - 1), abs(best[i] / a[x][1] - 1)) for i, x in enumerate(n) if x in a]
                print("   first 60 passes, largest difference from the lab:", f"{max(d):.1e} at {len(d)} looks")
                assert max(d) < 1e-4 and len(d) > 15
    for spread, loss in ((1, 0.1), (100, 0.001)):
        g, unused = X.built(spread, loss, 9_900)
        s = G.solve(g, inner=True)
        h = G.couplings(g, g.only(s.x, s.used))
        print(f"built {spread} {loss}: value {s.value:.1e}, free {s.free}, moves used as built {[bool((u[1:] == ~n[1:]).all()) for u, n in zip(s.used, unused)]}",
              "losses", [np.round(l[n], 6).tolist() for l, n in zip(s.loss, unused)], "couplings", np.round(np.ravel(h), 4).tolist())
        assert np.allclose(h, np.geomspace(1, 1 / spread, 3), rtol=1e-4)
        assert all((u[1:] == ~n[1:]).all() for u, n in zip(s.used, unused))
    print("all fine")
