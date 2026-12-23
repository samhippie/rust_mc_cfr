"""Topic 30, step 2 (P3): plain pdcfr+ with the regret sums set once in its settled tail

    python experiments/t30_set.py games          the 12 games by the rule in the topic file
    python experiments/t30_set.py run [JOBS]     -> parts on F:
    python experiments/t30_set.py collect        -> results/t30-set.csv, t30-set-nc.csv (.csv.gz)

Start: the first pass at or after T_settle with NashConv <= 1e-6 of the range (from the nearest state t30_states.py kept).
There the equilibrium and support are taken (`fixed_point`), and in each arm but the first every mixing infoset's regrets R (not
the last regrets m) are multiplied so that its sum has the arm's relative size and h_max is 0.60:
  untouched  nothing
  uniform    the run's own relative sums
  best       the sums nearest to the run's own with kappa within 5% of the lowest found (t30_kappa.Scaling.near)
  norm10     equal block norms, 10 half steps; norm300 the pilot's 300, run where its kappa is below the run's own
  random     log(best / own) permuted among each player's mixing infosets
Then up to 300,000 passes, or to NashConv 1e-14. slope: decades a 100,000 passes over the last 60% of the passes above 1e-14.
map_slope: the linear map's own curve over the same passes, from the run's state at the start of that window, with that state's
equilibrium and sums. rate_set: the slowest mode's rate at the sums as set.
"""

import pickle
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402
import t30_kappa as K  # noqa: E402
import t30_states as S0  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
PILOT = ["duel:seed=9", "duel:seed=64", "duel:seed=10", "duel:seed=55"]
UNSETTLED = ["goofspiel:4:info=winners+drop:0.25:997", "signal:seed=280+mistake:30:0.5:335+noise:0.03:555"]
PICK = {"duel": 4, "leduc": 3, "signal": 4, "kuhn": 1}
LEVEL, MOST = 0.60, 300_000


def family(g):
    return g.split(":")[0].split("+")[0]


def games():
    d = pd.read_csv(M.RESULTS / "t30-kappa.csv.gz", dtype={"copy": str})
    d = d[d["copy"] == "1"].set_index("game")
    d["gain"] = d.kappa_own / d.kappa_best
    rec = S0.recorded().xs("1", level="copy")
    d["tail"] = (rec.T_end - rec.t_settle).reindex(d.index)
    d = d[~d.index.isin(PILOT + UNSETTLED) & (d.gain >= 1.3) & (d["tail"] >= 1000)]
    out = []
    for f, n in PICK.items():
        a = d[[family(g) == f for g in d.index]].sort_values("gain")
        out += [a.index[i] for i in np.unique(np.round(np.linspace(0, len(a) - 1, n)).astype(int))]
    return out


def start(eng, game, k):
    rec = S0.recorded().loc[(game, k)]
    if game in M.SEVEN:
        x = pickle.load(open(Q.part("p1", game, k), "rb"))
        states = {100_000: x["state100k"], x["stateT"][0]: x["stateT"][1:]}
    else:
        states = pickle.load(open(S0.state_file(game, k), "rb"))["states"]
    t = max([x for x in states if x <= rec.t_settle], default=min(states))
    r = M.Run.at(eng, *states[t], t)
    while r.t < rec.t_settle or r.nash_conv() > 1e-6:
        r.step()
    return r


def arms(sc, own, best, seed):
    """Relative log sums per arm"""
    rng = np.random.default_rng(seed)
    d = best - own
    n0 = sc.n[0]
    out = {"uniform": own, "best": best, "norm10": sc.equal_norms(10)[0], "random": own + np.concatenate([rng.permutation(d[:n0]), rng.permutation(d[n0:])])}
    z = sc.equal_norms()[0]
    if sc.kappa(z) < sc.kappa(own):
        out["norm300"] = z
    return out


def at_level(sc, z, level):
    """The same relative sums with h_max = level"""
    return z + np.log(sc.svd(z)[0] / level)


def scaling(eng, r, on=None):
    F = M.fixed_point(eng, r.R, r.m, on=on)
    (a, b), _ = K.game_rank(F)
    return F, K.Scaling(F, min(a, b))


def one(args):
    game, k = args
    d = K.SCRATCH / "set"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{t03.safe(game)}__{k}.pkl"
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    r0 = start(eng, game, k)
    F, sc = scaling(eng, r0)
    own = sc.own(F.S)
    seed = zlib.crc32(game.encode())
    _, best, _, _ = sc.best(sc.starts(own, sc.equal_norms()[0], seed, 4 if sc.square else 11)[:1 if sc.rank > 200 else None])
    best = sc.near(own, best)
    todo = {"untouched": None, **arms(sc, own, best, seed)}
    rows, curves = [], []
    for arm, z in todo.items():
        t1 = time.process_time()
        R = [a.copy() for a in r0.R]
        if z is not None:
            z = at_level(sc, z, LEVEL)
            f = sc.full(z - own)
            for p in (0, 1):
                g = np.where(np.isnan(f[p]), 1.0, np.exp(np.nan_to_num(f[p])))
                R[p] = R[p] * g[eng.px[p].seq_inf]
        else:
            z = own
        r = M.Run.at(eng, R, r0.m, r0.t)
        h = sc.svd(z)
        rate = M.decades(M.log_modulus(h[-1]))
        slowest = M.decades(max(M.log_modulus(x) for x in h))
        # the length: known from the rate roughly, so NashConv is read about 3,000 times in all; states are kept to start the map's curve from
        ts, ncs, states, every = [], [], {}, 1
        flips = np.zeros(2, int)
        last2 = None
        while True:
            r.step()
            i = r.t - r0.t
            every = max(1, i // 1500)
            if i % every == 0 or i == MOST:
                nc = r.nash_conv()
                ts.append(i)
                ncs.append(nc)
                if len(ts) % 8 == 0:
                    states[i] = ([a.copy() for a in r.R], [a.copy() for a in r.m])
                if nc <= 1e-14 or i >= MOST:
                    break
        ts, ncs = np.array(ts), np.array(ncs)
        end = ts[-1]
        c = [t for t in states if t >= 0.4 * end]
        t2 = min(c) if c else ts[len(ts) // 2]
        w = (ts > t2) & (ncs > 1e-14)
        row = {"game": game, "copy": k, "arm": arm, "start": r0.t, "nc_start": r0.nash_conv(), "passes": int(end), "nc_end": ncs[-1], "nc_max": ncs.max(),
               "kappa_set": h[0] / h[-1], "h_max_set": h[0], "h_min_set": h[-1], "rate_min_h": rate, "rate_set": slowest,
               "log_sum_spread": float(np.sqrt(np.mean(np.concatenate([(z - own)[:sc.n[0]] - (z - own)[:sc.n[0]].mean(), (z - own)[sc.n[0]:] - (z - own)[sc.n[0]:].mean()]) ** 2))),
               "fit_from": int(t2), "fit_decades": np.nan, "slope": np.nan, "r2": np.nan}
        if w.sum() > 20:
            row["slope"], row["r2"] = M.slope(ts[w], ncs[w])
            row["fit_decades"] = np.log10(ncs[w][0] / ncs[w][-1])
        # the same support still? and the map there
        if c:
            q = M.Run.at(eng, *states[t2], r0.t + t2)
            on = M.support(eng, q.sigma())
            row["support_same"] = all(np.array_equal(a, b) for a, b in zip(on, F.on))
            G, sg = scaling(eng, q)
            hg = sg.svd(sg.own(G.S))
            row.update({"h_max_fit": hg[0], "kappa_fit": hg[0] / hg[-1], "rate_fit": M.decades(max(M.log_modulus(x) for x in hg))})
            if hg[0] < 2 / 3 and w.sum() > 20:
                G.svd()
                if G.rank == sg.rank:
                    amp, rest = G.modes(*states[t2])
                    size = (amp[:, [0, 2]] ** 2).sum(axis=1)
                    lm = [M.log_modulus(x) for x in G.h[:G.rank]]
                    row["slowest_share"] = size[int(np.argmax(lm))] / size.sum()
                    tt = ts[w]
                    tt = tt[:: max(1, len(tt) // 300)]
                    lin = G.curve(amp, rest, tt - t2)
                    ok = lin > 1e-15
                    if ok.sum() > 10:
                        row["map_slope"], row["map_r2"] = M.slope(tt[ok], lin[ok])
                        row["slope_same"], _ = M.slope(tt[ok], ncs[np.isin(ts, tt[ok])])
        # alternation at the end: supports and strategies over 6 more passes
        s = []
        for _ in range(6):
            r.step()
            s.append(np.concatenate(r.sigma()))
        d1, d2 = np.abs(s[-1] - s[-2]).max(), np.abs(s[-1] - s[-3]).max()
        row["alternates"] = bool(d1 > 1e-8 and d2 < 0.3 * d1)
        G, sg = scaling(eng, r)
        hg = sg.svd(sg.own(G.S))
        row.update({"h_max_end": hg[0], "kappa_end": hg[0] / hg[-1], "seconds": time.process_time() - t1})
        rows.append(row)
        step = max(1, len(ts) // 400)
        curves += [{"game": game, "copy": k, "arm": arm, "passes": int(a), "nc": b} for a, b in zip(ts[::step], ncs[::step])]
        print(f"{game} x{k} {arm}: kappa {row['kappa_set']:.2f} rate {slowest:.4g} slope {row['slope']:.4g} (r2 {row['r2']:.2f}) map {row.get('map_slope', np.nan):.4g} "
              f"h_max {row['h_max_set']:.3f} -> {row['h_max_end']:.3f} nc {ncs[-1]:.1e} after {end:,} [{row['seconds']:.0f}s]", flush=True)
    Q.save(out, {"rows": rows, "nc": curves, "seconds": time.process_time() - t0})
    return args


def collect():
    parts = [pickle.load(open(f, "rb")) for f in sorted((K.SCRATCH / "set").glob("*.pkl"))]
    Q.write("t30-set", [y for x in parts for y in x["rows"]], "%.9g")
    Q.write("t30-set-nc", [y for x in parts for y in x["nc"]], "%.6g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "games":
        print("\n".join(games()))
    elif what == "run":
        Q.pooled(one, [(g, k) for g in games() for k in S0.COPIES], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        collect()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
