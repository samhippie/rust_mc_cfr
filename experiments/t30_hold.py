"""Topic 30, step 4 (P4, P7, P8): regret sums held inside UCF with the pace off, from a given iteration on

    python experiments/t30_hold.py games START             the games and copies with room at START (needs t30_ucf.py)
    python experiments/t30_hold.py run START GROWTH [JOBS] [COPIES] [without WORD,...]   -> parts on F: (WORD: a game or an arm to leave out)
    python experiments/t30_hold.py collect                 -> results/t30-hold.csv, t30-hold-marks.csv, t30-hold-sums.csv

Arms, all the same run up to iteration START (GROWTH is the factor between restart checks, 1.5 or 1.1):
  off       UCF with the pace off, nothing held
  pace      UCF, its pace starting at START (/pacefrom)
  own       /sumat:START with the run's own sums at START
  best      the relative sums nearest to its own with kappa within 5% of the lowest found, at the own sums' h_max
  random    log(best / own) permuted among each player's infosets, at that h_max
  best_ucf  the relative sums of `best`, at the h_max step 3's UCF run has at START
  own_low, best_low   as `own` and `best`, at h_max 0.60, step 2's level (added after a trial on leduc:cap=1, before the runs)
Held are the mixing infosets the opponent reaches, in the equilibrium at the end of `off` (of topic 18's plain run where `off` is
not solved). An oracle: no rule can know these sums. h is read as in t30_ucf.py, on the arm's own end if solved, on `off`'s otherwise.
"""

import pickle
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t30_ucf as U  # noqa: E402
from t30_ucf import K, L19, M, Q, S0, t03  # noqa: E402
import t30_set as T  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = U.SCRATCH / "hold"
LEVEL, MOST, WINDOW = 1e-12, 50_000, 6
AFTER = [1, 10, 30, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 40000]
SUFFIXES = (".csv", ".bin", ".states", ".info", ".tsv")


def curve_nc(game, k, start):
    """NashConv / range of step 3's run without the pace, last scored at or before START (0 where it ended before)"""
    f = U.SCRATCH / "ucf" / f"{t03.safe(game)}__{k}__off"
    c, rng = pd.read_csv(f"{f}.csv"), float(Path(f"{f}.info").read_text().split()[2])
    if c.iteration.iloc[-1] < start:
        return 0.0
    c = c[c.iteration <= start].iloc[-1]
    return min(c.nash_conv, c.nash_conv_last) / rng


def tasks(start):
    """(game, copy) with room: NashConv >= 1e-9 at START, on games where at least three of the five copies have it"""
    out = []
    for g in Q.settled_games().index:
        ks = [k for k in U.COPIES if g not in T.UNSETTLED and curve_nc(g, k, start) >= 1e-9]
        out += [(g, k) for k in ks] if len(ks) >= 3 else []
    return sorted(out, key=lambda x: (x[0] not in ("duel:seed=51", "signal:seed=554+mistake:30:1:257"), U.COPIES.index(x[1]), x[0]))


def lowest(game, sc, own):
    """The best relative sums on this support, computed once per game and support"""
    f = OUT / "best" / f"{t03.safe(game)}__{zlib.crc32(np.concatenate([*sc.infs, sc.n, [sc.rank]]).astype(np.int64).tobytes())}.npy"
    if f.exists():
        return np.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    z = sc.best([own] if sc.rank > 200 else [own, sc.equal_norms(10)[0], np.zeros(len(own))])[1]
    np.save(f, z)
    return z


def ucf_level(game, k, start):
    """h_max of step 3's UCF run at its last defined mark at or before START"""
    m = pd.DataFrame(pickle.load(open(U.SCRATCH / "ucf" / f"{t03.safe(game)}__{k}.pkl", "rb"))[1])
    m = m[(m.rule == "pace") & (m["mark"] <= start) & m.h_max.notna() & (m.nc > 1e-12)]
    return (float(m.h_max.iloc[-1]), int(m["mark"].iloc[-1])) if len(m) else (np.nan, 0)


def at_marks(x, sc, F, co, start, solved, nc0):
    """Per mark after START: h_max, h_min, prediction weights, alternation, whether the support is the end's"""
    rows = []
    named = np.concatenate([co.ids[p][sc.infs[p]] for p in (0, 1)])
    nc = np.interp(np.log(x.states.iteration), np.log(x.curve.iteration), np.log(np.maximum(x.curve.best, 1e-300)))
    for mark, a in x.states.groupby("mark"):
        if mark <= start or len(a) < 3:
            continue
        i = a.index[-1]
        s = [x.sigma(j) for j in a.index[-3:]]
        sig = [np.abs(np.concatenate([s[2][p] - s[q][p] for p in (0, 1)])) for q in (0, 1)]          # [2 passes apart, 1 pass apart]
        inf = np.concatenate([co.ids[p][co.eng.px[p].seq_inf] for p in (0, 1)])
        d = [np.zeros(co.N), np.zeros(co.N)]
        for q in (0, 1):
            np.maximum.at(d[q], inf, sig[q])
        alt = (d[1][named] > 1e-12) & (d[0][named] < 0.3 * d[1][named])
        h = U.reading(sc, x.sums(i))
        on = M.support(co.eng, s[2])
        rows.append({"mark": int(mark), "iteration": int(x.states.iteration[i]), "nc": np.exp(nc[i]), "h_max": h[0], "h_min": h[1], "theta_mean": float(x.scale[i][named].mean()),
                     "theta_zero": float((x.scale[i][named] == 0).mean()), "alternating": float(alt.mean()), "same_support": all(np.array_equal(p, q) for p, q in zip(on, F.on)),
                     "before_end": bool(np.isnan(solved) or x.states.iteration[i] <= solved)})
    return rows


def one(args):
    game, k, start, growth, without = args
    tag = f"{t03.safe(game)}__{k}__{start}__{growth}"
    done = OUT / f"{tag}.pkl"
    if done.exists():
        return args
    t0, tail = time.process_time(), U.TAIL.replace(":1.5", f":{growth}")
    eng = M.engine(game, k)
    co = L19.Coordinates(eng)
    rows, marks, sums, spent = [], [], [], 0.0
    after = [start + a for a in AFTER if start + a < MOST]
    base = dict(game=game, copy=k, start=start, growth=growth)

    out = OUT / f"{tag}__off"
    U.run(out, game, k, "pdcfr+/gainp:10:0.6" + tail, start, MOST, 1e-13, [start - 5 - 6 * j for j in range(6, -1, -1)] + after, WINDOW)
    x = U.Dump(out, co)
    solved = x.solved(LEVEL)
    source = "off"
    if np.isnan(solved):
        source = "plain"
        t, R, m, _ = S0.end_state(game, "1")                 # only the strategy is used, which the copies share
        F, sc, moved = U.end_point(eng, M.Run.at(eng, R, m, t).sigma())
    else:
        F, sc, moved = U.end_point(eng, co.split(x.final))
    early = x.states[x.states.iteration <= start]
    assert early.iteration.iloc[-1] == start, early
    back = np.array([np.concatenate([S[p][sc.infs[p]] for p in (0, 1)]) for S in (x.sums(i, regrets_only=True) for i in early.index)])
    own = np.array([c[c > 0][-1] if (c > 0).any() else 0.0 for c in back.T])
    base.update({"source": source, "nc_start": float(x.curve.best.iloc[0]), "nc_equilibrium": eng.nash_conv(F.x) / eng.range, "rank": sc.rank, "square": sc.square, "mixing": sum(sc.n),
                 "own_zero_at_start": int((back[-1] == 0).sum()), "own_never": int((own == 0).sum())})
    cap = MOST if np.isnan(solved) else int(min(MOST, start + max(2000, 2 * (solved - start))))

    def add(arm, x, z, F, sc):
        s = x.solved(LEVEL)
        end = x.curve.iloc[-1]
        f, c, same = F, sc, True
        if not np.isnan(s):
            f, c, _ = U.end_point(eng, co.split(x.final))
            same = all(np.array_equal(p, q) for p, q in zip(f.on, F.on))
        h = sc.svd(z) if z is not None else [np.nan]
        rows.append({**base, "arm": arm, "solved": s, "passes": s - start, "cap": cap - start, "iterations": int(end.iteration), "nc_end": end.best, "restarts_after": int(end.restarts - x.curve.restarts.iloc[0]),
                     "h_max_set": h[0], "h_min_set": h[-1], "same_equilibrium": same, "seconds": x.seconds})
        for r in at_marks(x, c, f, co, start, s, base["nc_start"]):
            marks.append({**{q: base[q] for q in ("game", "copy", "start", "growth")}, "arm": arm, **r})

    named = np.concatenate([co.ids[p][sc.infs[p]] for p in (0, 1)])
    ok = (own > 0).all() and sc.rank > 0
    z = {"off": np.log(own) if ok else None, "pace": np.log(own) if ok else None}
    add("off", x, z["off"], F, sc)
    level, mark = ucf_level(game, k, start)
    base.update({"h_max_ucf": level, "h_max_ucf_mark": mark})
    if ok:
        o = np.log(own)
        low = lowest(game, sc, o)
        near = sc.near(o, low, rounds=4 if sc.rank > 200 and growth + str(start) != "1.55000" else 8)
        hm = sc.svd(o)[0]
        rng, d, n0 = np.random.default_rng(zlib.crc32(game.encode())), near - o, sc.n[0]
        z["own"] = o
        z["own_low"] = T.at_level(sc, o, T.LEVEL)
        if sc.kappa(o) > 1.05 * sc.kappa(low):
            z["best"] = T.at_level(sc, near, hm)
            z["best_low"] = T.at_level(sc, near, T.LEVEL)
            z["random"] = T.at_level(sc, o + np.concatenate([rng.permutation(d[:n0]), rng.permutation(d[n0:])]), hm)
            if not np.isnan(level):
                z["best_ucf"] = T.at_level(sc, near, level)
        base.update({"kappa_lowest": sc.kappa(low), "distance": sc.distance(near, o)})
        sums = [{**{q: base[q] for q in ("game", "copy", "start", "growth")}, "infoset": int(i), **{f"log_{a}": v[j] for a, v in z.items() if a not in ("off", "pace", *without)}} for j, i in enumerate(named)]
    for arm, v in z.items():
        if arm == "off" or arm in without:
            continue
        rule = f"pdcfr+/gainp:10:0.6{U.PACE}/pacefrom:{start}{tail}" if arm == "pace" else f"pdcfr+/sumat:{start}/gainp:10:0.6{tail}"
        out = OUT / f"{tag}__{arm}"
        U.run(out, game, k, rule, start, cap, 1e-13, after, WINDOW, None if arm == "pace" else {int(i): float(np.exp(q)) for i, q in zip(named, v)})
        y = U.Dump(out, co)
        # the same state at START: the curve's first row is before any difference but the hold's
        add(arm, y, v, F, sc)
    Q.save(done, {"rows": [{**base, **r} for r in rows], "marks": marks, "sums": sums, "seconds": time.process_time() - t0})
    for f in OUT.glob(f"{t03.safe(game)}__{k}__{start}__{growth}__*"):
        if f.suffix in SUFFIXES:
            f.unlink()
    r = pd.DataFrame(rows).set_index("arm")
    print(f"{game} x{k} {start} {growth} nc {base['nc_start']:.0e} from {source}: " + " | ".join(
        f"{a} {r.passes[a]:.0f} (h {r.h_max_set[a]:.2f}/{r.h_min_set[a]:.4f})" for a in r.index) + f" [{sum(r.seconds):.0f}+{time.process_time() - t0:.0f}s]", flush=True)
    return args


def collect():
    parts = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("*.pkl"))]
    Q.write("t30-hold", [y for x in parts for y in x["rows"]], "%.7g")
    Q.write("t30-hold-marks", [y for x in parts for y in x["marks"]], "%.6g")
    Q.write("t30-hold-sums", [y for x in parts for y in x["sums"]], "%.6g")
    print(f"python {sum(x['seconds'] for x in parts):.0f} s, runs {sum(y['seconds'] for x in parts for y in x['rows']):.0f} s")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "games":
        print("\n".join(" x".join(x) for x in tasks(int(sys.argv[2]))))
    elif what == "run":
        a = sys.argv[2:]
        skip = a[a.index("without") + 1].split(",") if "without" in a else []
        a = a[:a.index("without")] if "without" in a else a
        n = int(a[3]) if len(a) > 3 else 5
        Q.pooled(one, [(g, k, int(a[0]), a[1], tuple(skip)) for g, k in tasks(int(a[0])) if g not in skip and k in U.COPIES[:n]], int(a[2]) if len(a) > 2 else 6)
        collect()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
