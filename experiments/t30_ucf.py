"""Topic 30, step 3 (P5, P5a, P8): UCF with and without its pace, five copies, and the closed form along both

    python experiments/t30_ucf.py run [JOBS]     examples/t30_run.rs on topic 18's 49 settled games -> parts on F:
    python experiments/t30_ucf.py collect        -> results/t30-ucf.csv (runs), t30-ucf-marks.csv (kappa, h_max, h_min at the marks)

Iterations count passes only. States are kept after iterations 10^(k/8) from 100 on. At a mark: the sums S of the positive part of
R d + scale m (what the strategy is normalised by), the closed form at the equilibrium nearest to the run's last iterate at its end,
on that iterate's support (`own`), and the same at UCF's end for the run without the pace (`ucf`). An infoset of the support whose
sum is 0 at the mark, or none, makes the reading undefined.
"""

import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402
import t19_ladder as L19  # noqa: E402
import t30_kappa as K  # noqa: E402
import t30_states as S0  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
SCRATCH = S0.SCRATCH
RUN = str(SCRATCH / "bin" / "t30_run-e1bc91c+t30.exe")
COPIES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
TAIL = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
PACE = "/pace:0.1:undo/pacecap:100:0.001"
RULES = {"pace": "pdcfr+/gainp:10:0.6" + PACE + TAIL, "off": "pdcfr+/gainp:10:0.6" + TAIL}
MARKS = sorted({int(round(10 ** (k / 8))) for k in range(16, 38)})
MOST = 50_000
BELOW_NORMAL = 0x4000


def name(game, k):
    return game if k == "1" else f"{game}+scale:{k}"


def run(out, game, k, rule, first, last, stop, marks, window, sums=None):
    """One t30_run, skipped where its files are there. sums: {infoset: value} for /sumat"""
    if Path(f"{out}.csv").exists():
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    more = []
    if sums is not None:
        Path(f"{out}.tsv").write_text("".join(f"{name(game, k)}\t{i}\t{v!r}\n" for i, v in sorted(sums.items())))
        more = [f"{out}.tsv"]
    r = subprocess.run([RUN, name(game, k), rule, str(first), str(last), repr(stop), ",".join(map(str, marks)) or "-", str(window), f"{out}", *more],
                       capture_output=True, text=True, creationflags=BELOW_NORMAL)
    if r.returncode:
        raise RuntimeError(f"{game} {rule}: {r.stderr}")


class Dump:
    """What t30_run left: curve, and per kept state scale, pace, k (per infoset of the tree), and R, m in the engine's coordinates"""

    def __init__(self, out, co, whole=True):
        n, slots, self.range, self.seconds = (f(x) for f, x in zip((int, int, float, float), Path(f"{out}.info").read_text().split()))
        assert n == co.N and slots == co.off[-1], (n, co.N, slots, co.off[-1])
        self.co, self.curve = co, pd.read_csv(f"{out}.csv")
        self.curve["best"] = self.curve[["nash_conv", "nash_conv_last"]].min(axis=1) / self.range
        self.curve["last"] = self.curve.nash_conv_last / self.range
        self.states = pd.read_csv(f"{out}.states")
        v = np.fromfile(f"{out}.bin", dtype="<f8")
        self.answer, self.final = v[-2 * slots:-slots], v[-slots:]
        v = v[:-2 * slots].reshape(len(self.states), 3 * n + 2 * slots)
        self.scale, self.pace, self.k = v[:, :n], v[:, n:2 * n], v[:, 2 * n:3 * n]
        self.instant, self.regret = v[:, 3 * n:3 * n + slots], v[:, 3 * n + slots:]

    def solved(self, level=1e-12):
        """The first scored iteration at or below the level (NaN if none)"""
        ok = self.curve[self.curve.best <= level]
        return float(ok.iteration.iloc[0]) if len(ok) else np.nan

    def z(self, i):
        th, m, R = self.co.scales(self.scale[i]), self.co.split(self.instant[i]), self.co.split(self.regret[i])
        f = t03.d(int(self.states.iteration[i]))
        return [R[p] * f + th[p] * m[p] for p in (0, 1)]

    def sums(self, i, regrets_only=False):
        px = self.co.eng.px
        return [px[p].positive_sum(v) for p, v in enumerate(self.co.split(self.regret[i]) if regrets_only else self.z(i))]

    def sigma(self, i):
        return [self.co.eng.px[p].match(v) for p, v in enumerate(self.z(i))]


def end_point(eng, sigma):
    """(support, equilibrium on it nearest to sigma, plans moved, reduced K with the game's rank)"""
    on = M.support(eng, sigma)
    ones = [np.ones(len(px.lens)) for px in eng.px]
    s, moved = M.Local(eng, on, sigma, ones).equilibrium()
    F = M.Local(eng, on, s, ones)
    (a, b), _ = K.game_rank(F)
    return F, K.Scaling(F, min(a, b)), moved


def reading(sc, S):
    own = np.concatenate([np.asarray(S[p])[sc.infs[p]] for p in (0, 1)])
    if not (own > 0).all() or sc.rank == 0:
        return np.nan, np.nan
    h = sc.svd(np.log(own))
    return h[0], h[-1]


def one(args):
    game, k = args
    d = SCRATCH / "ucf"
    done = d / f"{t03.safe(game)}__{k}.pkl"
    if done.exists():
        return args
    outs = {a: d / f"{t03.safe(game)}__{k}__{a}" for a in RULES}
    for a, rule in RULES.items():
        run(outs[a], game, k, rule, 100, MOST, 1e-13, MARKS, 1)
    eng = M.engine(game, k)
    co = L19.Coordinates(eng)
    rows, marks, ends = [], [], {}
    for a in RULES:
        x = Dump(outs[a], co)
        F, sc, moved = ends[a] = end_point(eng, co.split(x.final))
        last = x.curve.iloc[-1]
        rows.append({"game": game, "copy": k, "rule": a, "solved": x.solved(), "iterations": int(last.iteration), "checks": int(last.checks), "restarts": int(last.restarts),
                     "nc_end": last.best, "nc_end_last": last["last"], "nc_equilibrium": eng.nash_conv(F.x) / eng.range, "moved": moved, "rank": sc.rank, "mixing": sum(sc.n), "seconds": x.seconds})
        nc = np.interp(np.log(x.states.iteration), np.log(x.curve.iteration), np.log(np.maximum(x.curve.best, 1e-300)))
        for i, mark in enumerate(x.states.mark):
            if mark == 0:
                continue
            hot = ends["pace"][1]
            h, g = reading(sc, x.sums(i)), reading(hot, x.sums(i))
            named = np.concatenate([co.ids[p][sc.infs[p]] for p in (0, 1)])
            marks.append({"game": game, "copy": k, "rule": a, "mark": int(mark), "nc": np.exp(nc[i]), "h_max": h[0], "h_min": h[1], "h_max_ucf": g[0], "h_min_ucf": g[1],
                          "scale_zero_share": float((x.scale[i][named] == 0).mean()), "pace_gmean": float(np.exp(np.log(x.pace[i][named]).mean()))})
    Q.save(done, (rows, marks))
    print(game, k, " | ".join(f"{r['rule']}: solved {r['solved']:.0f} nc {r['nc_end']:.0e} rank {r['rank']}" for r in rows), flush=True)
    return args


def collect():
    parts = [pickle.load(open(f, "rb")) for f in sorted((SCRATCH / "ucf").glob("*.pkl"))]
    Q.write("t30-ucf", [y for x in parts for y in x[0]], "%.7g")
    Q.write("t30-ucf-marks", [y for x in parts for y in x[1]], "%.7g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        g = sorted(Q.settled_games().index, key=lambda g: (g not in ("signal:seed=554+mistake:30:1:257", "duel:seed=51"), g))
        Q.pooled(one, [(x, k) for k in COPIES for x in g], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        collect()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
