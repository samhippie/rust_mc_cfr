"""Topic 22, step 2: how the restricted problem and the full one grow with the game

    python experiments/t22_ladder.py leduc [JOBS]    Leduc with 3 to 30 ranks (3 to 12 first, then the large ones one at a time)
    python experiments/t22_ladder.py dice [JOBS]     Liar's dice, one die each, 3 to 6 sides
    python experiments/t22_ladder.py first [JOBS]    along plain pdcfr+ in the sequence form: when is the nearest point first exact? (added after
                                                     the first rungs were in)
    python experiments/t22_ladder.py collect

Per rung: the full LP by simplex and by interior point with crossover (5 minutes at most each); the loop of t22_solve.py with the
configuration chosen on half A (chosen.txt), from UCF at work 1,000 and 5,000 (pinned binary, where it can afford it), from
pdcfr+ at 1,000 and 5,000 passes and plain CFR at 100 (this folder's sequence-form engine), from one pure profile (plain
double oracle, and with the chosen repair rule), and from a random set of the size of pdcfr+'s set at 5,000. Every solve
picks simplex under 5,000 rows and interior point above. UCF is also run on to 1e-13 on the smaller rungs. Each rung is one task,
and its parts are kept, so a stopped batch resumes. Seconds are wall clock on one thread of a machine that was doing other work.
A loop is cut once its solves have taken five times as long as the full LP (at least 60 s). From 16 ranks on, the random and plain CFR
starts are left out, and at 30 ranks plain double oracle and UCF too. (The 30-rank rung was stopped by hand after its two full
LPs, and `first` before 7 sides, to stay within the time budget.) After each start from an iterate, the nearest point
(t22_solve.nearest) is tried on the same iterate.
"""

import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t22_runs as R  # noqa: E402
import t22_solve as T  # noqa: E402

import numpy as np  # noqa: E402

LEDUC = [3, 4, 5, 6, 7, 9, 12, 16, 20, 30]
DICE = [3, 4, 5, 6]
UCF_AT = {**{("leduc", r): [1000, 5000] for r in (3, 4, 5, 6, 7, 9, 12, 16)}, ("leduc", 20): [1000],
          **{("dice", r): [1000, 5000] for r in (3, 4, 5, 6)}}
UCF_ON = {("leduc", r): n for r, n in ((3, 30000), (4, 30000), (5, 30000), (6, 30000), (7, 30000), (9, 20000))} | \
         {("dice", r): n for r, n in ((3, 30000), (4, 30000))}
LIMIT = 300.0


def name(fam, r):
    return ("leduc" if r == 3 else f"leduc:ranks={r}") if fam == "leduc" else f"liars-dice:sides={r}:dice=1-1"


def rung(job):
    fam, r = job
    g = name(fam, r)
    base = {"family": fam, "n": r, "game": g}
    G = T.Game(g)
    base.update({"sequences_full": G.sequences(), "payoff_nnz": G.A.nnz, "terminals": G.terminals})
    reader, tau, rule, fill = R.chosen()

    def done(tag):
        return R.part("ladder", fam, r, tag)

    cap = [2 * LIMIT]                                        # seconds a loop may take

    def go(tag, start, method="auto", rule_=rule, how="first"):
        """start() gives (set, fill weights, seconds spent before, extra columns)"""
        f = done(tag)
        if f.exists():
            return R.load(f)
        on, w, before, extra = start()
        t0 = time.perf_counter()
        plans, end, rec = T.loop(G, on, rule_, fill=w, how=how, method=method, stop=1e-12, lp_limit=LIMIT, time_limit=cap[0], max_rounds=1000)
        x = {"line": {**R.summary(G, rec, {**base, "start": tag, "repair": rule_}), "cfr_s": before, "loop_s": time.perf_counter() - t0, **extra},
             "rounds": [{**base, "start": tag, **{c: q.get(c) for c in ("round", "method", "nc", "rows", "cols", "nnz", "lp_seqs", "set_seqs", "support", "violated",
                                                                       "added", "clipped", "refined", "wall_s", "solver_s", "value", "status")}} for q in rec],
             "sizes": [int(o.sum()) for o in on]}
        R.save(f, x)
        y = x["line"]
        print(f"  {g} {tag}: {y['rounds']} rounds, exact {y['exact']}, sequences {y['seqs_first']} -> {y['seqs_end']} of {G.sequences()}, LPs {y['wall_s']:.2f} s, before {before:.1f} s", flush=True)
        return x

    for m in ("simplex", "ipm"):
        go("full-" + m, lambda: (T.full_set(G), None, 0.0, {}), method=m)
    value = min((done("full-" + m) for m in ("simplex", "ipm")), key=lambda f: R.load(f)["line"]["nc_end"])
    value = R.load(value)["line"]["value_end"]
    cap[0] = max(60.0, 5 * min(R.load(done("full-" + m))["line"]["wall_s"] for m in ("simplex", "ipm") if R.load(done("full-" + m))["line"]["exact"]))

    def near(tag, x, s, nc):
        """The nearest point from the iterate x (plans) with behaviours s"""
        f = R.part("ladder-near", fam, r, tag)
        if f.exists():
            return
        on = T.close(G, [v > R.chosen_nearest()[1] for v in x], prefer=s)
        y, moved, sec = T.nearest(G, on, x)
        R.save(f, {**base, "start": tag, "nc_start": nc, "nc_nearest": G.nash_conv(y), "moved": moved, "nearest_s": sec, "set_seqs": int(on[0].sum() + on[1].sum())})

    # pdcfr+ in the sequence form
    if not done("pdcfr5000").exists():
        run = T.CFR(G, "pdcfr+")
        sec = 0.0
        for t in (1000, 5000):
            t0 = time.perf_counter()
            while run.t < t:
                run.step()
            sec += time.perf_counter() - t0
            s = run.last()
            x = [G.side[p].plan(v) for p, v in enumerate(s)]
            nc = G.nash_conv(x)
            go(f"pdcfr{t}", lambda: (T.close(G, [v > tau for v in x], prefer=s), s, sec, {"nc_start": nc, "pass_ms": sec / t * 1e3}), how=fill)
            near(f"pdcfr{t}", x, s, nc)
    if not done("cfr100-last").exists() and r < 16:
        run = T.CFR(G, "cfr")
        t0 = time.perf_counter()
        while run.t < 100:
            run.step()
        sec = time.perf_counter() - t0
        s = run.last()
        x, a = [G.side[p].plan(v) for p, v in enumerate(s)], run.average()
        b = [G.side[p].behaviour(a[p], G.side[p].uniform()) for p in (0, 1)]
        go("cfr100-average", lambda: (T.close(G, [v > tau for v in a], prefer=b), b, sec, {"nc_start": G.nash_conv(a)}), how=fill)
        go("cfr100-last", lambda: (T.close(G, [v > tau for v in x], prefer=s), s, sec, {"nc_start": G.nash_conv(x)}), how=fill)
    if r < 30:
        go("oracle", lambda: (T.pure_set(G), None, 0.0, {}), rule_="path")
    go("oracle-" + rule, lambda: (T.pure_set(G), None, 0.0, {}))
    size = R.load(done("pdcfr5000"))["sizes"]
    if r < 16:
        go("random", lambda: (T.random_set(G, size, np.random.default_rng(zlib.crc32(g.encode()))), None, 0.0, {}))

    at = UCF_AT.get((fam, r), [])
    if at and not done(f"ucf{at[-1]}").exists():
        states, _ = R.ucf_states(G, g, 1.0, at, T.SCRATCH / "tmp" / f"ladder-{fam}-{r}", points=2)
        for t, s in states.items():
            x = go(f"ucf{t}", lambda: (R.start_set(G, s, reader, tau), s["sigma"], s["seconds"],
                                       {"nc_start": s["nc_run"], "passes": s["passes"]}), how=fill)
            near(f"ucf{t}", s["last"], s["sigma"], s["nc_run"])
            on = R.start_set(G, s, reader, tau)
            t0 = time.perf_counter()
            gaps, pair, n = T.holds(G, on, value, "auto")
            R.save(R.part("ladder-sides", fam, r, t), {**base, "start": f"ucf{t}", "gap_p1": gaps[0], "gap_p2": gaps[1], "nc_one_sided": pair, "seqs_one_sided": n,
                                                       "one_sided_s": time.perf_counter() - t0})
    n = UCF_ON.get((fam, r))
    f = R.part("ladder-on", fam, r)
    if n and not f.exists():
        d = T.SCRATCH / "tmp" / f"on-{fam}-{r}"
        d.mkdir(parents=True, exist_ok=True)
        c, _ = R.lab_run(g, n, [n], d, 16, ("--stop", repr(1e-13 * G.range)))
        hit = c[c.nash_conv_last <= 1e-13 * G.range]
        e = c.iloc[-1]
        R.save(f, {**base, "budget": n, "work": int(hit.steps.iloc[0]) if len(hit) else -1, "seconds": float(hit.seconds.iloc[0]) if len(hit) else np.nan,
                   "end_work": int(e.steps), "end_seconds": float(e.seconds), "nc_last_end": float(e.nash_conv_last) / G.range, "nc_answer_end": float(e.nash_conv) / G.range})
        print(f"  {g}: UCF to 1e-13: {R.load(f)}", flush=True)


FIRST_CAP = {("leduc", 30): 30_000}


def first_exact(job):
    """Plain pdcfr+ from pass 1: the nearest point is tried after 200, 250, 313, ... passes (growth 1.25) until it is exact, 60,000 passes at
    most. Everything is on this folder's engine, so passes and solves are on one clock"""
    fam, r = job
    out = R.part("ladder-first", fam, r)
    if out.exists():
        return
    g = name(fam, r)
    G = T.Game(g)
    run = T.CFR(G, "pdcfr+")
    tau = R.chosen_nearest()[1]
    rows, passes_s, tries_s, at = [], 0.0, 0.0, 200.0
    while at <= FIRST_CAP.get((fam, r), 60_000):
        t0 = time.perf_counter()
        while run.t < int(round(at)):
            run.step()
        passes_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        s = run.last()
        x = [G.side[p].plan(v) for p, v in enumerate(s)]
        on = T.close(G, [v > tau for v in x], prefer=s)
        y, moved, _ = T.nearest(G, on, x)
        nc = G.nash_conv(y)
        tries_s += time.perf_counter() - t0
        rows.append({"family": fam, "n": r, "game": g, "passes": run.t, "nc": G.nash_conv(x), "nc_nearest": nc, "moved": moved, "set_seqs": int(on[0].sum() + on[1].sum()),
                     "passes_s": passes_s, "tries_s": tries_s})
        if nc <= 1e-12:
            break
        at *= 1.25
    R.save(out, rows)
    e = rows[-1]
    print(f"  {g}: nearest point {e['nc_nearest']:.1e} at pass {e['passes']} (iterate {e['nc']:.1e}), passes {passes_s:.1f} s, tries {tries_s:.1f} s", flush=True)


def collect():
    fs = sorted((R.PARTS / "ladder-first").glob("*.pkl")) if (R.PARTS / "ladder-first").exists() else []
    if fs:
        R.write("ladder-first", sorted((q for f in fs for q in R.load(f)), key=lambda q: (q["family"], q["n"], q["passes"])))
    d = R.PARTS / "ladder"
    x = [R.load(f) for f in sorted(d.glob("*.pkl"))]
    lines = sorted((y["line"] for y in x), key=lambda l: (l["family"], l["n"], l["start"]))
    R.write("ladder", lines)
    R.write("ladder-rounds", sorted((q for y in x for q in y["rounds"]), key=lambda q: (q["family"], q["n"], q["start"], q["round"])), 8)
    for k in ("ladder-sides", "ladder-on", "ladder-near"):
        fs = sorted((R.PARTS / k).glob("*.pkl")) if (R.PARTS / k).exists() else []
        if fs:
            R.write(k, sorted((R.load(f) for f in fs), key=lambda l: (l["family"], l["n"])))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    T.lower_priority()
    if what == "leduc":
        small = [("leduc", r) for r in LEDUC if r <= 12]
        R.pool_run(rung, small[::-1], jobs)
        R.pool_run(rung, [("leduc", r) for r in LEDUC if r > 12], 1)
    elif what == "dice":
        R.pool_run(rung, [("dice", r) for r in DICE], jobs)
    elif what == "first":
        R.pool_run(first_exact, [("leduc", r) for r in LEDUC[::-1]] + [("dice", r) for r in DICE[::-1]], jobs)
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
