"""Topic 19, P4a to P4c: plain pdcfr+ on the runs that never settle, and on one that gets out

    python experiments/t19_long.py run [JOBS]     the runs: states and records on F: (parts/long), resumable by game
    python experiments/t19_long.py maps [JOBS]    h_max at the midpoints of the saved states
    python experiments/t19_long.py check          this file's pass against t18_map.Run, bit for bit
    python experiments/t19_long.py ends           where the cycle ends and where h_max crosses 2/3, on the runs that get out
    python experiments/t19_long.py collect        -> results/t19-long*.csv (.csv.gz)

The engine is topic 18's (experiments/t18_map.py `Run`, theta = 1), with three things recorded on the way:

- per action, the last pass at which its support status changed (behaviour above 1e-9, read from the strategy each
  pass starts from), and how often it changed, as topic 03 does;
- per infoset, the sums over passes of the terms of the coordinator's identity
      |R'|^2 = |R|^2 + |r|^2 - 2 theta m.r - 2 z^-.r - |u^-|^2      (R after the discount, z = R + theta m, u = R + r)
  and of |R'|^2 - |R|^2 itself, kept between checkpoints;
- at each checkpoint (16 a decade from 1,000, and every 50,000; `FINE` adds more) the state (R, m).

A window of 40 passes from each checkpoint gives the flickering actions (support changed on 20 passes or more), their
largest and smallest share, and NashConv at the checkpoint, at the next pass and at the mean of the two plans.

maps: the closed form (t18_map.Local) at the midpoint of the strategies after passes T and T + 1 with their mean sums, on
  union   every action either of the two plays (topic 18's choice at a cycle)
  core    the union without the flickering actions
  without the union without the game's one recorded cycling action (TARGET) only

ends: from the last saved state at least 8% before the pass where the run settles, every pass to 3% after it; the last pass at
  which the target's support status changes, and h_max (union) at 60 passes between, the crossing by linear interpolation
  between the last reading above 2/3 and the next. The 40 readings outside the crossing's bracket are kept as well.
"""

import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t19")
PARTS = SCRATCH / "parts"
COPIES = ["1", "1.0000000001"]
# the infoset and action topic 03 recorded as the last to change (results/t03-runs.csv): (player, infoset, action)
TARGET = {"signal:seed=63": (1, 499, 1), "signal:seed=44": (0, 104, 1), "signal:seed=9": (1, 476, 2), "signal:seed=19": (1, 454, 1),
          "leduc:bets=2-2": (1, 19, 2), "leduc+noise:0.1:953+skew:2:122": (1, 151, 2), "signal:seed=890+skew:1:891": (0, 552, 1)}
NEVER = ["signal:seed=63", "signal:seed=44", "signal:seed=9", "signal:seed=19", "leduc:bets=2-2", "leduc+noise:0.1:953+skew:2:122"]
OUT_GAME = "signal:seed=890+skew:1:891"
BUDGET = {"signal:seed=9": 1_500_000, OUT_GAME: 90_000}
FINE = {"signal:seed=9": range(1_010_000, 1_500_001, 10_000), OUT_GAME: range(1_000, 90_001, 500)}
TAU = 1e-9
TERMS = ["grow", "rr", "mr", "zr", "uu"]


def part(kind, *names):
    d = PARTS / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / ("__".join(t03.safe(str(n)) for n in names) + ".pkl")


class Watch(M.Run):
    """t18_map.Run with the records above; the arithmetic of the pass is the same"""

    def __init__(self, eng, theta=1.0):
        super().__init__(eng, theta)
        self.was = [None, None]
        self.last_flip = [np.zeros(px.n, dtype=np.int64) for px in eng.px]
        self.flips = [np.zeros(px.n, dtype=np.int64) for px in eng.px]
        self.clear()

    def clear(self):
        self.acc = [np.zeros((len(TERMS), len(px.lens))) for px in self.eng.px]

    def _watch(self, p, sig, t):
        now = sig > TAU
        if self.was[p] is not None:
            ch = np.flatnonzero(now != self.was[p])
            if len(ch):                        # sig is the strategy left by pass t - 1
                self.last_flip[p][ch] = t - 1
                self.flips[p][ch] += 1
        self.was[p] = now

    def _terms(self, p, R, m, r, new):
        red, th = self.eng.px[p].red, self.theta[p]
        z, u = R + th * m, R + r
        zm, um = np.maximum(-z, 0.0), np.maximum(-u, 0.0)
        a = np.stack([new * new - R * R, r * r, m * r * th, zm * r, um * um])[:, 1:]
        self.acc[p] += np.add.reduceat(a, red, axis=1)

    def step(self):
        eng, px = self.eng, self.eng.px
        t = self.t = self.t + 1
        if t > 1:
            f = t03.d(t - 1)
            self.R = [r * f for r in self.R]
        th = self.theta
        sig0 = px[0].match(self.R[0] + th[0] * self.m[0])
        sig1 = px[1].match(self.R[1] + th[1] * self.m[1])
        self._watch(0, sig0, t)
        self._watch(1, sig1, t)
        x1 = px[1].plan(sig1)
        r, _ = px[0].regrets(sig0, eng.gradient(0, x1))
        new = np.maximum(self.R[0] + r, 0.0)
        self._terms(0, self.R[0], self.m[0], r, new)
        self.R[0], self.m[0] = new, r
        x0 = px[0].plan(px[0].match(self.R[0] + th[0] * r))
        r, _ = px[1].regrets(sig1, eng.gradient(1, x0))
        new = np.maximum(self.R[1] + r, 0.0)
        self._terms(1, self.R[1], self.m[1], r, new)
        self.R[1], self.m[1] = new, r


def where(eng, ids, target):
    """(player, internal infoset, internal sequence) of a (player, infoset, action)"""
    p, inf, a = target
    k = int(np.flatnonzero(ids[p] == inf)[0])
    return p, k, int(eng.px[p].starts[k]) + a


def window(eng, ids, r, passes=40):
    """The flickering actions over the passes after r.t, and NashConv around it"""
    look = M.Run.at(eng, r.R, r.m, r.t, r.theta)
    sig = [look.sigma()]
    x0 = look.plans()
    for i in range(passes):
        look.step()
        sig.append(look.sigma())
        if i == 0:
            x1 = look.plans()
    rows = []
    for p in (0, 1):
        px = eng.px[p]
        s = np.stack([a[p] for a in sig])
        fl = ((s[1:] > TAU) != (s[:-1] > TAU)).sum(axis=0)
        own = px.plan(sig[0][p])
        for j in np.flatnonzero(fl >= passes // 2):
            k = px.seq_inf[j]
            rows.append({"player": p + 1, "infoset": int(ids[p][k]), "action": int(j - px.starts[k]), "flips": int(fl[j]), "share_max": s[:, j].max(),
                         "share_min": s[:, j].min(), "own_reach": own[px.parent[k]]})
    mid = [(a + b) / 2 for a, b in zip(x0, x1)]
    return rows, eng.nash_conv(x0) / eng.range, eng.nash_conv(x1) / eng.range, eng.nash_conv(mid) / eng.range


def run_one(args):
    game, k = args
    out = part("long", game, k)
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
    p, kk, j = where(eng, ids, TARGET[game])
    end = BUDGET.get(game, 1_000_000)
    marks = {t for t in t03.marks(1_000_000) if t >= 1000} | set(range(50_000, end + 1, 50_000)) | set(FINE.get(game, ())) | {end}
    r = Watch(eng)
    states, cps, flick, acc = {}, [], [], {}
    for T in sorted(t for t in marks if t <= end):
        while r.t < T:
            r.step()
        states[T] = ([a.copy() for a in r.R], [a.copy() for a in r.m])
        acc[T] = [a.copy() for a in r.acc]     # the terms' sums since the checkpoint before
        r.clear()
        w, a, b, c = window(eng, ids, r)
        S = eng.px[p].positive_sum(r.R[p])[kk]
        hit = [x for x in w if (x["player"] - 1, x["infoset"], x["action"]) == TARGET[game]]
        cps.append({"game": game, "copy": k, "T": T, "nc_T": a, "nc_next": b, "nc_mid": c, "flickering": len(w), "S_target": S, "range": eng.range,
                    "share_max": hit[0]["share_max"] if hit else np.nan, "share_min": hit[0]["share_min"] if hit else np.nan})
        flick += [{"game": game, "copy": k, "T": T, **x} for x in w]
    row = {"game": game, "copy": k, "T_end": r.t, "seconds": time.process_time() - t0}
    x = r.plans()
    who, last = [], 0
    for q in (0, 1):                             # topic 03's T_settle: tracked actions only
        px = eng.px[q]
        lf = np.where(x[q][px.seq_parent] > t03.REACHED, r.last_flip[q], 0)
        lf[0] = 0
        if lf.max() >= last:
            who = (who if lf.max() == last else []) + [f"P{q + 1}I{ids[q][px.seq_inf[i]]}" for i in np.flatnonzero(lf == lf.max())]
            last = int(lf.max())
    row.update({"t_settle": last, "last_infosets": " ".join(sorted(set(who)))})
    Q.save(out, {"row": row, "states": states, "cps": cps, "flick": flick, "acc": acc})
    print(row, flush=True)
    return args


def prune(eng, on):
    """A support without the sequences that lie below an action it leaves out"""
    out = []
    for p in (0, 1):
        px, o = eng.px[p], on[p].copy()
        for k0, k1, s0, s1, off, par in px.levels:
            up = px.seq_parent[s0:s1]
            o[s0:s1] &= (up == 0) | o[up]
        out.append(o)
    return out


def local(eng, r, drop=None):
    """The closed form at the midpoint after pass r.t and the next. drop: per player, actions to leave out of the support"""
    look = M.Run.at(eng, r.R, r.m, r.t, r.theta)
    s1, f = look.sigma(), t03.d(r.t)
    S1 = [eng.px[p].positive_sum(r.R[p] * f + r.theta[p] * r.m[p]) for p in (0, 1)]
    look.step()
    s2, f = look.sigma(), t03.d(look.t)
    S2 = [eng.px[p].positive_sum(look.R[p] * f + look.theta[p] * look.m[p]) for p in (0, 1)]
    on = [a | b for a, b in zip(M.support(eng, s1), M.support(eng, s2))]
    if drop is not None:
        on = prune(eng, [a & ~b for a, b in zip(on, drop)])
    mid = [(a + b) / 2 for a, b in zip(s1, s2)]
    return M.Local(eng, on, mid, [(a + b) / 2 for a, b in zip(S1, S2)])


def values(L):
    return np.linalg.svd(L.H, compute_uv=False)


def maps_one(args):
    game, k = args
    out = part("longmaps", game, k)
    if out.exists():
        return args
    x = pickle.load(open(part("long", game, k), "rb"))
    eng = M.engine(game, k)
    ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
    p, kk, j = where(eng, ids, TARGET[game])
    flick = pd.DataFrame(x["flick"], columns=["game", "copy", "T", "player", "infoset", "action"])
    ts = x["row"]["t_settle"]
    rows = []
    for T, (R, m) in x["states"].items():
        if game == OUT_GAME and not (T % 5000 == 0 or 0.9 * ts <= T <= 1.1 * ts):
            continue
        r = M.Run.at(eng, R, m, T)
        L = local(eng, r)
        h = values(L)
        core = [np.zeros(px.n, bool) for px in eng.px]
        for _, y in flick[flick["T"] == T].iterrows():
            q, _, i = where(eng, ids, (y.player - 1, y.infoset, y.action))
            core[q][i] = True
        hc = values(local(eng, r, core)) if any(c.any() for c in core) else h
        one = [np.zeros(px.n, bool) for px in eng.px]
        one[p][j] = True
        hw = values(local(eng, r, one))
        rows.append({"game": game, "copy": k, "T": T, "T_over_settle": T / ts, "h_max": h[0], "h_2": h[1], "h_3": h[2], "modes_above_edge": int((h > 2 / 3).sum()),
                     "h_max_core": hc[0], "h_max_without": hw[0], "support_p1": L.N[0], "support_p2": L.N[1], "target_in_support": bool(L.on[p][j])})
    Q.save(out, rows)
    print(game, k, "maps", len(rows), flush=True)
    return args


def ends():
    rows, track = [], []
    for g in ("signal:seed=9", OUT_GAME):
        for k in COPIES:
            x = pickle.load(open(part("long", g, k), "rb"))
            ts = x["row"]["t_settle"]
            eng = M.engine(g, k)
            ids = [Q.infoset_ids(eng, p) for p in (0, 1)]
            p, kk, j = where(eng, ids, TARGET[g])
            T0 = max(t for t in x["states"] if t <= 0.92 * ts)
            r = Watch(eng)
            r.R, r.m, r.t = [a.copy() for a in x["states"][T0][0]], [a.copy() for a in x["states"][T0][1]], T0
            end = min(x["row"]["T_end"], int(1.03 * ts))
            marks = sorted(set(np.linspace(T0, end, 60).astype(int)))
            hs, flips = [], []
            was = None
            for T in marks:
                while r.t < T:
                    r.step()
                h = values(local(eng, r))
                hs.append(h[0])
                track.append({"game": g, "copy": k, "T": T, "h_max": h[0], "h_2": h[1], "S_target": eng.px[p].positive_sum(r.R[p])[kk],
                              "target_last_flip": int(r.last_flip[p][j])})
            above = [i for i in range(len(marks) - 1) if hs[i] > 2 / 3 >= hs[i + 1]]
            i = above[-1] if above else None
            cross = np.nan if i is None else marks[i] + (hs[i] - 2 / 3) / (hs[i] - hs[i + 1]) * (marks[i + 1] - marks[i])
            rows.append({"game": g, "copy": k, "from": T0, "to": end, "t_settle": ts, "target_ends": int(r.last_flip[p][j]), "h_crosses": cross, "crossings": len(above),
                         "cross_over_end": cross / max(1, int(r.last_flip[p][j])), "cross_over_settle": cross / ts, "h_first": hs[0], "h_last": hs[-1]})
            print(rows[-1], flush=True)
    Q.write("t19-ends", rows, "%.9g")
    Q.write("t19-ends-track", track, "%.9g")


def check():
    for g in ("signal:seed=63", "leduc:bets=2-2"):
        eng = M.engine(g)
        a, b = Watch(eng), M.Run(eng)
        for _ in range(3000):
            a.step()
            b.step()
        same = all(np.array_equal(x, y) for x, y in zip(a.R + a.m, b.R + b.m))
        worst = 0.0
        for p in (0, 1):
            g_, rr, mr, zr, uu = a.acc[p]
            worst = max(worst, np.abs(g_ - (rr - 2 * mr - 2 * zr - uu)).max() / np.abs(g_).max())
        print(f"{g}: the pass {'bit for bit equal' if same else 'DIFFERS'}; the identity summed over 3,000 passes, largest error over the largest term {worst:.1e}")


def tasks():
    return [(g, k) for k in COPIES for g in NEVER + [OUT_GAME]]


def collect():
    got = [pickle.load(open(part("long", *t), "rb")) for t in tasks() if part("long", *t).exists()]
    Q.write("t19-long", [x["row"] for x in got])
    maps = {(y["game"], y["copy"], y["T"]): y for t in tasks() if part("longmaps", *t).exists() for y in pickle.load(open(part("longmaps", *t), "rb"))}
    rows = []
    for x in got:
        for c in x["cps"]:
            rows.append({**c, **{a: b for a, b in maps.get((c["game"], c["copy"], c["T"]), {}).items() if a not in c}})
    Q.write("t19-long-track", rows, "%.9g")
    Q.write("t19-long-flicker", [y for x in got for y in x["flick"] if y["T"] >= 10_000], "%.6g")


def main():
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if what == "run":
        Q.pooled(run_one, tasks(), jobs)
    elif what == "maps":
        Q.pooled(maps_one, [t for t in tasks() if part("long", *t).exists()], jobs)
    elif what in ("check", "ends"):
        {"check": check, "ends": ends}[what]()
        return
    elif what != "collect":
        raise SystemExit(__doc__)
    if what != "run":
        collect()


if __name__ == "__main__":
    main()
