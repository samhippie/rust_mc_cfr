"""Topic 19: R/sparse at six prediction scales, with the map's largest singular value at each budget

    python experiments/t19_ladder.py run [JOBS]       P2, P2a, P2b: 7 games x 6 scales x 2 copies, and the 7 comparison games at scale 1
    python experiments/t19_ladder.py check            t19_state against `lab run`, and the state's coordinates against the binary's NashConv
    python experiments/t19_ladder.py collect          -> results/t19-ladder.csv, t19-ladder-flicker.csv (.csv.gz)

One run of examples/t19_state.rs per game, scale and copy, to a budget of 50,000 (iterations plus restart checks, as `lab run`
counts), read at 5,000, 20,000 and 50,000: NashConv of the answer (the better of the average and the last restart point) and of
the last iterate, and the state after each of the last passes (200 at scale 1, 16 elsewhere). Rule: pdcfr+/guess:cur:1:SCALE/
restart-avg:0.5:1.5/extrapolate:10:10/sparse. Copies: payoffs times 1 and 1.0000000001.

h_max: the closed form (t18_map.Local) at the midpoint of the last two consecutive iterates that lie in one stretch without a
restart, their mean sums; on the union of the two supports, and on the union without the flickering actions (support changed on
at least half of the last passes of that stretch, at most 40).
"""

import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402
from t19_long import prune  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t19")
STATE = str(SCRATCH / "bin" / "t19_state-b5ac33b+t19.exe")
LAB = str(SCRATCH / "bin" / "lab-b5ac33b+t19.exe")
COPIES = ["1", "1.0000000001"]
SEVEN = ["leduc+skew:2:883+drop:0.25:838", "signal:seed=63", "signal:seed=5", "signal:seed=890+skew:1:891", "signal:seed=29", "signal:seed=43", "signal:seed=44"]
# fixed in the topic file before any h_max was computed on them
AGAINST = {"leduc+skew:2:883+drop:0.25:838": "leduc", "signal:seed=63": "signal:seed=13", "signal:seed=5": "signal:seed=554+mistake:30:1:257",
           "signal:seed=890+skew:1:891": "signal:seed=6", "signal:seed=29": "signal:seed=18", "signal:seed=43": "signal:seed=12", "signal:seed=44": "signal:seed=65"}
HALF_B = ["signal:seed=29", "signal:seed=43", "signal:seed=44"]
THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
BUDGETS = [5000, 20000, 50000]
TAIL = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
BELOW_NORMAL = 0x4000
TAU = 1e-9


def rule(theta):
    return "pdcfr+" + ("" if theta == 1 else f"/guess:cur:1:{theta:g}") + TAIL


def prefix(kind, game, k, tag):
    d = SCRATCH / "states" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{t03.safe(game)}__{k}__{tag}"


def solve(out, game, k, rule_, budgets, window, signals=None):
    """One run of the state dump; skipped where its files are there"""
    if Path(f"{out}.csv").exists():
        return
    g = game if k == "1" else f"{game}+scale:{k}"
    t0 = time.time()
    tmp = f"{out}.part"
    more = []
    if signals is not None:                       # {infoset: value}
        Path(f"{out}.tsv").write_text("".join(f"{g}\t{i}\t{v!r}\n" for i, v in sorted(signals.items())))
        more = [f"{out}.tsv"]
    r = subprocess.run([STATE, g, rule_, ",".join(map(str, budgets)), str(window), tmp, *more], capture_output=True, text=True, creationflags=BELOW_NORMAL)
    if r.returncode:
        raise RuntimeError(r.stderr)
    Path(f"{out}.sec").write_text(f"{time.time() - t0:.1f}")
    Path(f"{tmp}.bin").replace(f"{out}.bin")
    Path(f"{tmp}.csv").replace(f"{out}.csv")


class Coordinates:
    """The tree's action slots against the engine's sequences"""

    def __init__(self, eng):
        self.eng = eng
        nact = {}
        for kind, first, edges, inf, value in eng.game.raw[0]:
            if kind >= 2:
                nact[inf] = edges
        self.N = max(nact) + 1
        self.off = np.concatenate([[0], np.cumsum([nact.get(i, 0) for i in range(self.N)])])
        self.slot = []
        for p in (0, 1):
            px = eng.px[p]
            s = np.zeros(px.n, dtype=np.int64)
            for key, q in eng.game.sf.seqs[p].items():
                if key is not None:
                    s[px.inv[q]] = self.off[key[0]] + key[1]
            self.slot.append(s)
        self.ids = [Q.infoset_ids(eng, p) for p in (0, 1)]

    def split(self, v):
        """Per player, a vector over the slots as the engine's arrays (entry 0, the empty sequence, 0)"""
        out = []
        for s in self.slot:
            x = v[..., s].copy()
            x[..., 0] = 0.0
            out.append(x)
        return out

    def join(self, xs):
        """The engine's behaviour strategies as one vector over the slots"""
        v = np.zeros(self.off[-1])
        for s, x in zip(self.slot, xs):
            v[s[1:]] = x[1:]
        return v

    def scales(self, v):
        """Per player, a vector over the tree's infosets as one entry per sequence"""
        out = []
        for p in (0, 1):
            x = v[..., self.ids[p]][..., self.eng.px[p].seq_inf]
            x[..., 0] = 0.0
            out.append(x)
        return out


class Window:
    """The state after each recorded pass before one budget, cut to the last stretch without a restart (`whole` keeps all)"""

    def __init__(self, out, co, budget):
        c = pd.read_csv(f"{out}.csv")
        N, slots = int(c.infosets[0]), int(c.slots[0])
        assert N == co.N and slots == co.off[-1], (N, co.N, slots, co.off[-1])
        at = 0
        for b, g in c.groupby("budget", sort=True):
            n = 3 * slots + len(g) * (N + 2 * slots)
            if b == budget:
                v = np.fromfile(f"{out}.bin", dtype="<f8", count=n, offset=8 * at)
                break
            at += n
        self.row = g.iloc[-1]
        self.answer, self.average, self.last = v[:slots], v[slots:2 * slots], v[2 * slots:3 * slots]
        s = v[3 * slots:].reshape(len(g), N + 2 * slots)
        self.recorded = len(g)
        same = (g.pass_restarts == g.pass_restarts.iloc[-1]).to_numpy()
        if same.sum() < 2:                        # a restart after the last pass or the one before: the stretch before it
            same = (g.pass_restarts == g.pass_restarts.iloc[-1 - same.sum()]).to_numpy()
        self.passes = g["pass"].to_numpy()[same]
        self.cut = int((~same).sum())
        s = s[same]
        # the state after a restart pass is the restart's, not the pass's: the pass that follows starts from it
        self.co = co
        self.theta = co.scales(s[:, :N])
        self.m = co.split(s[:, N:N + slots])
        self.R = co.split(s[:, N + slots:])

    def __len__(self):
        return len(self.passes)

    def z(self, i):
        f = t03.d(int(self.passes[i]))
        return [self.R[p][i] * f + self.theta[p][i] * self.m[p][i] for p in (0, 1)]

    def sigma(self, i):
        return [self.co.eng.px[p].match(z) for p, z in enumerate(self.z(i))]

    def sums(self, i):
        return [self.co.eng.px[p].positive_sum(z) for p, z in enumerate(self.z(i))]


def flicker(eng, w, most=40):
    """Per player, how often each action's support status changed over the stretch's last passes, and how many passes"""
    n = min(most, len(w) - 1)
    s = [w.sigma(i) for i in range(len(w) - n - 1, len(w))]
    return [sum((a[p] > TAU) != (b[p] > TAU) for a, b in zip(s[1:], s[:-1])).astype(int) if n else np.zeros(eng.px[p].n, int) for p in (0, 1)], n


def midpoint(eng, w, i=None, drop=None):
    """The closed form at the midpoint of the iterates after the stretch's passes i and i + 1 (default: its last two)"""
    i = len(w) - 2 if i is None else i
    a, b = w.sigma(i), w.sigma(i + 1)
    on = [x | y for x, y in zip(M.support(eng, a), M.support(eng, b))]
    if drop is not None:
        on = prune(eng, [x & ~y for x, y in zip(on, drop)])
    S = [(x + y) / 2 for x, y in zip(w.sums(i), w.sums(i + 1))]
    return M.Local(eng, on, [(x + y) / 2 for x, y in zip(a, b)], S)


def read(eng, co, out, budget):
    """One budget's row and its flickering actions"""
    w = Window(out, co, budget)
    r = w.row
    row = {"budget": budget, "iterations": int(r.steps), "checks": int(r.checks), "restarts": int(r.restarts), "nc_answer": r.nash_conv / r.range,
           "nc_last": r.nash_conv_last / r.range, "answer": r.answer, "range": r.range, "stretch_recorded": len(w)}
    fl, n = flicker(eng, w)
    hot = [f >= max(1, n / 2) for f in fl]
    h = np.linalg.svd(midpoint(eng, w).H, compute_uv=False)
    row.update({"h_max": h[0], "h_2": h[1], "flickering": int(sum(x.sum() for x in hot))})
    row["h_max_core"] = np.linalg.svd(midpoint(eng, w, drop=hot).H, compute_uv=False)[0] if row["flickering"] else h[0]
    rows = []
    s = [w.sigma(i) for i in range(max(0, len(w) - n - 1), len(w))]
    own = [eng.px[p].plan(s[-1][p]) for p in (0, 1)]
    for p in (0, 1):
        px = eng.px[p]
        for j in np.flatnonzero(hot[p]):
            q = np.array([x[p][j] for x in s])
            rows.append({"budget": budget, "player": p + 1, "infoset": int(co.ids[p][px.seq_inf[j]]), "action": int(j - px.starts[px.seq_inf[j]]),
                         "flips": int(fl[p][j]), "of": n, "share_max": q.max(), "share_min": q.min(), "own_reach": own[p][px.seq_parent[j]]})
    return row, rows


def one(args):
    game, k, theta = args
    out = prefix("ladder", game, k, f"{theta:g}")
    solve(out, game, k, rule(theta), BUDGETS, 200 if theta == 1 else 16)
    done = Path(f"{out}.pkl")
    if not done.exists():
        eng = M.engine(game, k)
        co = Coordinates(eng)
        rows, fl = [], []
        for b in BUDGETS:
            a, f = read(eng, co, out, b)
            head = {"game": game, "copy": k, "theta": theta}
            rows.append({**head, **a, "edge": 2 / (1 + 2 * theta), "seconds": float(Path(f"{out}.sec").read_text())})
            fl += [{**head, **x} for x in f]
        Q.save(done, (rows, fl))
        print(game, k, theta, [f"{r['nc_answer']:.1e}/{r['nc_last']:.1e} h {r['h_max']:.3f}" for r in rows], flush=True)
    return args


def tasks():
    a = [(g, k, 1.0) for k in COPIES for g in SEVEN + list(AGAINST.values())]
    return a + [(g, k, t) for t in THETAS[:-1] for k in COPIES for g in SEVEN]


def collect():
    rows, fl = [], []
    for t in tasks():
        f = Path(f"{prefix('ladder', *t[:2], f'{t[2]:g}')}.pkl")
        if f.exists():
            a, b = pickle.load(open(f, "rb"))
            rows += a
            fl += b
    Q.write("t19-ladder", rows, "%.9g")
    Q.write("t19-ladder-flicker", fl, "%.6g")


def check():
    out = []
    with tempfile.TemporaryDirectory() as d:
        for g in ("signal:seed=43", "signal:seed=63"):
            for th in (1.0, 0.7):
                solve(f"{d}/{t03.safe(g)}{th}", g, "1", rule(th), [5000, 20000], 200)
                f = f"{d}/{t03.safe(g)}{th}-lab.csv"
                subprocess.run([LAB, "run", "--games", g, "--algos", rule(th), "--est", "full", "--steps", "20000", "--at", "5000", "--jobs", "1", "--out", f],
                               check=True, capture_output=True, creationflags=BELOW_NORMAL)
                lab = pd.read_csv(f).drop_duplicates("steps").set_index("steps")
                eng = M.engine(g)
                co = Coordinates(eng)
                for b in (5000, 20000):
                    w = Window(f"{d}/{t03.safe(g)}{th}", co, b)
                    same = w.row.nash_conv == lab.nash_conv[b] and w.row.nash_conv_last == lab.nash_conv_last[b]
                    x = w.sigma(len(w) - 1)
                    v = co.join(x)
                    # the engine's own pass from every recorded state, against the next state; and the whole stretch replayed from its first
                    # state, which a chaotic orbit does not reproduce (rounding grows)
                    start = lambda i: M.Run.at(eng, [w.R[p][i] for p in (0, 1)], [w.m[p][i] for p in (0, 1)], int(w.passes[i]), th)  # noqa: E731
                    gap = lambda r, i: max(np.abs(r.sigma()[p] - w.sigma(i)[p]).max() for p in (0, 1))  # noqa: E731
                    ones, r = 0.0, start(0)
                    for i in range(1, len(w)):
                        r.step()
                        q = start(i - 1)
                        q.step()
                        ones = max(ones, gap(q, i))
                    far = gap(r, len(w) - 1)
                    nc = [eng.nash_conv([eng.px[p].plan(co.split(y)[p]) for p in (0, 1)]) / w.row.nash_conv - 1 for y in (w.answer,)][0]
                    out.append(f"{g} theta {th:g} at {b}: NashConvs {'equal to lab run to the last digit' if same else 'DIFFER from lab run'}; the last iterate from the recorded "
                               f"state against the binary's {np.abs(v - w.last).max():.1e}; the engine's single passes over the stretch's {len(w)} states {ones:.1e}, replayed from the first state {far:.1e}; "
                               f"the answer's NashConv in the engine, relative error {nc:.1e}")
                    print(out[-1], flush=True)
    (M.RESULTS / "t19-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        Q.pooled(one, tasks(), int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        collect()
    elif what == "check":
        check()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
