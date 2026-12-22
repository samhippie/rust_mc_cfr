"""Topic 22: the starts and the loops behind P1 to P3

    python experiments/t22_runs.py starts [JOBS]   UCF's strategies at 1,000, 5,000 and 20,000 (pinned binary) and CFR's -> F:
    python experiments/t22_runs.py tune [JOBS]     half A only: reader x threshold x repair x fill, from UCF at 5,000
    python experiments/t22_runs.py loops [JOBS]    the chosen configuration from every start, on all 58 games
    python experiments/t22_runs.py first [JOBS]    how early along UCF the nearest point is exact (copy 1)
    python experiments/t22_runs.py ddcheck [JOBS]  final strategies scored in double-double
    python experiments/t22_runs.py collect         parts on F: -> results/t22-*.csv and .csv.gz

Games: topic 03's 58 stalled games with an LP (results/t03-runs.csv.gz). Halves: random.Random(7) on the sorted list, the
first 29 are half A. "Unsolved at T": the median over UCF's five copies of `converged_work` in results/f03-ucf-runs.csv.gz
is above T (48, 24 and 11 games at 1,000, 5,000 and 20,000).

starts  UCF: `lab run` (events log, 16 checkpoints a decade) gives NashConv and seconds at work T (passes plus restart checks);
        the events give the number of passes S at that work; `lab cycle` to S writes the strategies of the last 100
        passes. Five rounding copies (payoffs times K) at 1,000 and 5,000; at 20,000 only the 11 games unsolved there.
        The last iterate's NashConv computed here must equal the run's. CFR: this folder's engine (t22_solve.CFR), passes 100, 1,000,
        5,000, 20,000, average and last iterate, one copy.
readers `last`: the last iterate's plan; `union2`: the larger of the last two iterates' plans, per sequence; `avg100`: the mean
        plan of the last 100 iterates (not the average since the last restart, which the binary does not write out).
        A sequence is in the starting set if the reader's plan is above the threshold; then t22_solve.close.
loops   see t22_solve.py. The double oracle starts from every infoset's first action. The random sets have as many sequences per
        player as UCF's set in the same game (copy 1), five seeds.
"""

import pickle
import random
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t22_solve as T  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS, SCRATCH, PARTS = T.RESULTS, T.SCRATCH, T.SCRATCH / "parts"
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
COPIES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
READERS = ["last", "union2", "avg100"]
TAUS = [1e-3, 1e-6, 1e-9]
RULES = ["path", "best", "all"]
FILLS = ["run", "first"]
CHOSEN = SCRATCH / "chosen.txt"
MAX_LOAD = 72.0


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


def part(kind, *names):
    d = PARTS / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / ("__".join(safe(n) for n in names) + ".pkl")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 2).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def pool_run(fn, todo, jobs):
    """fn over todo in `jobs` processes, each task started only while the machine is under MAX_LOAD"""
    todo = list(todo)
    t0 = time.time()
    with Pool(jobs, initializer=T.lower_priority) as pool:
        running, done = [], 0
        while todo or running:
            for r in [r for r in running if r.ready()]:
                r.get()
                running.remove(r)
                done += 1
            n = 0
            while todo and len(running) < jobs:
                if n == 0 and running and cpu_load() > MAX_LOAD:
                    break
                n += 1
                running.append(pool.apply_async(fn, (todo.pop(0),)))
            time.sleep(0.2)
    print(f"{fn.__name__}: {done} tasks, {time.time() - t0:.0f} s", flush=True)


def the58():
    d = pd.read_csv(RESULTS / "f03-ucf-runs.csv.gz", dtype={"copy": str})
    u = d[d.rule == "ucf"].assign(w=lambda x: x.converged_work.fillna(np.inf))
    med = u.groupby("game").w.median()
    games = sorted(med.index)
    assert len(games) == 58
    s = list(games)
    random.Random(7).shuffle(s)
    return med, set(s[:29])


def name_of(game, k):
    return game if k == "1" else f"{game}+scale:{k}"


# ---------------------------------------------------------------- UCF's strategies from the binary


def read_cycle(game, path):
    """`lab cycle`'s window as the last iterates (the strategy the next pass plays) over this module's sequences. The file's own
    `sigma` is the strategy at the end of the pass, before the next pass's discount; the last iterate, as `lab run` scores
    it, is the match of discount x regrets + scale x last regrets (src/lab/solver.rs current_strategy), rebuilt here"""
    a = pd.read_csv(path, usecols=["step", "infoset", "action", "sigma", "instant", "regret"])
    f = path.with_name(path.stem + ".infosets.csv")
    i = pd.read_csv(f, usecols=["step", "infoset", "scale"])
    steps = np.sort(a.step.unique())
    row = np.searchsorted(steps, a.step.values)
    n_inf = int(i.infoset.max()) + 1
    scale = np.zeros((len(steps), n_inf))
    scale[np.searchsorted(steps, i.step.values), i.infoset.values] = i.scale.values
    t = a.step.values.astype(float) ** 2.3
    v = np.maximum(a.regret.values, 0.0) * (t / (t + 1.0)) + scale[row, a.infoset.values] * a.instant.values
    out = []
    for p, sd in enumerate(game.side):
        start = np.full(max(n_inf, int(sd.ids.max()) + 1), -1, dtype=np.int64)
        start[sd.ids] = sd.start
        s = start[a.infoset.values]
        ok = s >= 0
        w = np.zeros((len(steps), sd.n))
        w[row[ok], s[ok] + a.action.values[ok]] = np.maximum(v[ok], 0.0)
        uni = sd.uniform()
        out.append(np.array([sd.behaviour(x, uni) for x in w]))
        out[-1][:, 0] = 1.0
    return steps, out


def lab_run(name, steps, at, d, points=16, engine_args=()):
    for f in ("curve.csv", "events.csv"):
        (d / f).unlink(missing_ok=True)
    subprocess.run([T.LAB, "run", "--jobs", "1", "--games", name, "--algos", UCF, "--est", "full", "--steps", str(steps), "--points", str(points),
                    "--at", ",".join(map(str, at)), "--out", str(d / "curve.csv"), "--events", str(d / "events.csv"), *engine_args],
                   check=True, capture_output=True, creationflags=T.BELOW_NORMAL)
    return pd.read_csv(d / "curve.csv"), pd.read_csv(d / "events.csv")


def ucf_states(G, name, scale, steps, d, window=100, points=16):
    """Per T in `steps`: the run's reading at work T, and the reader plans of the last iterate there"""
    d.mkdir(parents=True, exist_ok=True)
    c, ev = lab_run(name, max(steps), steps, d, points)
    out = {}
    for t in steps:
        r = c[c.steps >= t].iloc[0]
        # an event's `work` leaves out its own evaluations: one or two candidates, and one more at a restart
        e = ev[ev.work <= r.steps]
        checks = 0
        if len(e):
            x = e.iloc[-1]
            own = int(np.isfinite(x.average)) + int(np.isfinite(x.extrapolated)) + int(x.kind != "check")
            checks = int(x.work - x.step) + own
        S = int(r.steps) - checks
        w = min(window, S - 1)
        f = d / f"cycle{t}.csv"
        t0 = time.perf_counter()
        subprocess.run([T.LAB, "cycle", "--games", name, "--algos", UCF, "--steps", str(S - w), "--window", str(w), "--jobs", "1", "--out", str(f)],
                       check=True, capture_output=True, creationflags=T.BELOW_NORMAL)
        got, sig = read_cycle(G, f)
        assert got[-1] == S
        for g in (f, d / f"cycle{t}.infosets.csv"):
            g.unlink()
        plans = [np.array([G.side[p].plan(s) for s in sig[p]]) for p in (0, 1)]
        last = [plans[p][-1] for p in (0, 1)]
        nc = G.nash_conv(last)
        rng = G.range * scale
        want = float(r.nash_conv_last) / rng
        assert abs(nc - want) <= 2e-15 + 1e-7 * want, (name, t, S, nc, want)
        out[t] = {"passes": S, "work": int(r.steps), "seconds": float(r.seconds), "nc_run": float(r.nash_conv_last) / rng, "nc_answer": float(r.nash_conv) / rng,
                  "nc_here": float(nc), "nc_before": float(G.nash_conv([x[-2] for x in plans])), "cycle_s": time.perf_counter() - t0, "sigma": [sig[p][-1] for p in (0, 1)],
                  "last": last, "union2": [np.maximum(plans[p][-1], plans[p][-2]) for p in (0, 1)],
                  "avg100": [plans[p].mean(axis=0) for p in (0, 1)]}
    return out, c


def ucf_start(job):
    game, k, steps = job
    out = part("ucf", game, k)
    if out.exists():
        return
    G = T.Game(game)
    d = SCRATCH / "tmp" / f"{safe(game)}__{k}"
    states, c = ucf_states(G, name_of(game, k), float(k), steps, d)
    # against topic 03's stored run of the same copy
    old = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/ucf") / f"{game.replace(':', '_').replace('+', '_').replace('=', '-')}__ucf__{k}" / "curve.csv"
    o = pd.read_csv(old).drop_duplicates("steps").set_index("steps")
    m = c.drop_duplicates("steps").set_index("steps")
    both = m.index.intersection(o.index)
    same = int((m.loc[both, "nash_conv_last"] == o.loc[both, "nash_conv_last"]).sum())
    save(out, {"game": game, "copy": k, "states": states, "checkpoints": len(both), "same": same})
    for f in d.glob("*"):
        f.unlink()
    d.rmdir()


CFR_AT = [100, 1000, 5000, 20000]


def cfr_start(game):
    out = part("cfr", game)
    if out.exists():
        return
    G = T.Game(game)
    r = T.CFR(G, "cfr")
    states = {}
    t0 = time.process_time()
    for t in CFR_AT:
        while r.t < t:
            r.step()
        sec = time.process_time() - t0
        last, avg = r.last(), r.average()
        x = [G.side[p].plan(s) for p, s in enumerate(last)]
        uni = [sd.uniform() for sd in G.side]
        states[t] = {"seconds": sec, "last": x, "average": avg, "sigma_last": last, "sigma_average": [G.side[p].behaviour(avg[p], uni[p]) for p in (0, 1)],
                     "nc_last": G.nash_conv(x), "nc_average": G.nash_conv(avg)}
    save(out, {"game": game, "states": states})


def starts(jobs):
    med, _ = the58()
    ms = pd.read_csv(RESULTS / "f03-ucf-runs.csv.gz")
    ms = ms[ms.rule == "ucf"]
    cost = (ms.seconds / (ms.iterations + ms.checks)).groupby(ms.game).median()
    todo = [(g, k, [1000, 5000] + ([20000] if med[g] > 20000 else [])) for g in med.index for k in COPIES]
    todo.sort(key=lambda j: -cost[j[0]] * max(j[2]))
    pool_run(ucf_start, todo, jobs)
    pool_run(cfr_start, sorted(med.index, key=lambda g: -cost[g]), jobs)


# ---------------------------------------------------------------- the loops


def start_set(G, state, reader, tau, sigma="sigma"):
    return T.close(G, [state[reader][p] > tau for p in (0, 1)], prefer=state[sigma])


def summary(G, rows, extra):
    """One line per loop"""
    nc = np.array([r["nc"] for r in rows])
    ok = np.flatnonzero(nc < 1e-12)
    seqs = np.array([r["lp_seqs"] for r in rows])
    first = int(ok[0]) if len(ok) else -1
    upto = rows[:first + 1] if len(ok) else rows
    e = upto[-1]
    return {**extra, "sequences": G.sequences(), "rounds": first, "exact": bool(len(ok)), "nc_first": nc[0], "nc_end": e["nc"], "solves": len(upto),
            "seqs_first": seqs[0], "seqs_end": int(e["lp_seqs"]), "seqs_sum": int(sum(r["lp_seqs"] for r in upto)), "seqs_max": int(max(r["lp_seqs"] for r in upto)),
            "set_first": rows[0]["set_seqs"], "set_end": e["set_seqs"], "support_end": e.get("support", -1), "nnz_sum": int(sum(r["nnz"] for r in upto)),
            "rows_end": e["rows"], "cols_end": e["cols"], "nnz_end": e["nnz"], "wall_s": sum(r["wall_s"] for r in upto), "cpu_s": sum(r["cpu_s"] for r in upto),
            "value_end": e.get("value", np.nan), "clipped_max": max(r.get("clipped", np.nan) for r in upto), "unrefined": sum(not r.get("refined", False) for r in upto),
            "violated_end": e["violated"]}


def tune_one(job):
    game, k = job
    out = part("tune", game, k)
    if out.exists():
        return
    G = T.Game(game)
    s = load(part("ucf", game, k))["states"][5000]
    value = T.loop(G, T.full_set(G), max_rounds=0)[2][0]["value"]
    rows, side, seen = [], [], {}
    for reader in READERS:
        for tau in TAUS:
            on = start_set(G, s, reader, tau)
            key = b"".join(np.packbits(o).tobytes() for o in on)
            if key not in seen:                              # equal sets give equal loops
                gaps, pair, n = T.holds(G, on, value)
                x, moved, sec = T.nearest(G, on, s["last"])
                r = {"gap_p1": gaps[0], "gap_p2": gaps[1], "nc_nearest": G.nash_conv(x), "moved_nearest": moved, "nearest_s": sec, "set_seqs": int(on[0].sum() + on[1].sum())}
                w = {}
                for fill in FILLS:
                    for rule in RULES:
                        w[(rule, fill)] = T.loop(G, on, rule, fill=s["sigma"], how=fill, stop=1e-12)[2]
                seen[key] = (r, w)
            r, w = seen[key]
            side.append({"game": game, "copy": k, "reader": reader, "tau": tau, **r})
            for (rule, fill), rec in w.items():
                rows.append(summary(G, rec, {"game": game, "copy": k, "reader": reader, "tau": tau, "rule": rule, "fill": fill}))
    save(out, {"loops": rows, "sides": side})


def tune(jobs):
    _, A = the58()
    pool_run(tune_one, [(g, k) for g in sorted(A) for k in COPIES], jobs)


def chosen():
    """The first line of chosen.txt: reader, threshold, repair rule and fill of the loop"""
    reader, tau, rule, fill = CHOSEN.read_text().splitlines()[0].split()[:4]
    return reader, float(tau), rule, fill


def chosen_nearest():
    """The second line: reader and threshold for the nearest point"""
    reader, tau = CHOSEN.read_text().splitlines()[1].split()[:2]
    return reader, float(tau)


def weak_actions(G, plans, tie=1e-11):
    """Per player: actions the final strategy does not play, at infosets it reaches by its own play, whose value ties the
    best against the other's final strategy (gap at most `tie` of the range); those at infosets the opponent reaches too;
    and played actions"""
    out = []
    for p in (0, 1):
        sd = G.side[p]
        q = 1 - p
        u, V = sd.values(G.gradient(p, plans[q]))
        P = G.pattern if p == 0 else G.patternT
        reach = P @ (plans[q] > 0).astype(float)
        for k0, k1, s0, s1, off, par in reversed(sd.levels):
            reach += np.bincount(par, weights=np.add.reduceat(reach[s0:s1], off), minlength=sd.n)
        inf = sd.seq_inf[1:]
        met = np.add.reduceat(reach[1:], sd.start - 1)[inf] > 0
        own = plans[p][sd.seq_parent[1:]] > 0
        off_ = own & (plans[p][1:] <= 0)
        gap = (V[inf] - u[1:]) / G.range
        out += [int((off_ & met & (gap <= tie)).sum()), int((off_ & met).sum()), int((plans[p][1:] > 0).sum())]
    return out


def loops_one(game):
    out = part("loops", game)
    if out.exists():
        return
    med, A = the58()
    reader, tau, rule, fill = chosen()
    G = T.Game(game)
    lines, rounds, weak = [], [], []
    base = {"game": game, "half": "A" if game in A else "B"}
    final = {}

    def go(tag, on, state=None, how="first", copy="1", rule_=rule, **kw):
        plans, end, rec = T.loop(G, on, rule_, fill=state, how=how, stop=1e-12, **kw)
        lines.append(summary(G, rec, {**base, "start": tag, "copy": copy, "repair": rule_, **sec}))
        for r in rec:
            rounds.append({"game": game, "start": tag, "copy": copy, "repair": rule_, **{c: r.get(c) for c in (
                "round", "nc", "nc_restricted", "rows", "cols", "nnz", "lp_seqs", "set_seqs", "support", "violated", "added", "clipped", "refined",
                "simplex_iters", "wall_s", "cpu_s", "solver_s", "value")}})
        final[(tag, copy)] = plans
        a = weak_actions(G, plans)
        weak.append({"game": game, "start": tag, "copy": copy, "repair": rule_, "weak_p1": a[0], "off_p1": a[1], "played_p1": a[2], "weak_p2": a[3], "off_p2": a[4],
                     "played_p2": a[5]})
        return on

    sec = {"cfr_s": 0.0, "nc_start": np.nan}
    go("full", T.full_set(G))
    value = lines[-1]["value_end"]
    size = None
    sides = []

    def readings(tag, on, state, copy="1", kind="last", sigma="sigma"):
        """Does each set hold an equilibrium strategy; the point nearest to the run on the set read for it"""
        gaps, pair, n = T.holds(G, on, value)
        r2, t2 = chosen_nearest()
        on2 = start_set(G, state, r2 if kind == "last" and "union2" in state else kind, t2, sigma)
        x, moved, s = T.nearest(G, on2, state[kind])
        g2, _, _ = T.holds(G, on2, value)
        sides.append({**base, "start": tag, "copy": copy, "gap_p1": gaps[0], "gap_p2": gaps[1], "nc_one_sided": pair, "seqs_one_sided": n,
                      "nc_nearest": G.nash_conv(x), "moved_nearest": moved, "nearest_s": s, "set_nearest": int(on2[0].sum() + on2[1].sum()),
                      "near_gap_p1": g2[0], "near_gap_p2": g2[1]})

    for k in COPIES:
        st = load(part("ucf", game, k))["states"]
        for t, s in st.items():
            sec = {"cfr_s": s["seconds"], "nc_start": s["nc_run"]}
            on = go(f"ucf{t}", start_set(G, s, reader, tau), s["sigma"], fill, k)
            readings(f"ucf{t}", on, s, k)
            if k == "1" and t == 5000:
                size = [int(o.sum()) for o in on]
    c = load(part("cfr", game))["states"]
    for t, s in c.items():
        for kind in ("average", "last"):
            sec = {"cfr_s": s["seconds"], "nc_start": s["nc_" + kind]}
            on = go(f"cfr{t}-{kind}", start_set(G, s, kind, tau, "sigma_" + kind), s["sigma_" + kind], fill)
            readings(f"cfr{t}-{kind}", on, s, "1", kind, "sigma_" + kind)
    sec = {"cfr_s": 0.0, "nc_start": np.nan}
    go("oracle", T.pure_set(G), rule_="path")
    if rule != "path":
        go("oracle-" + rule, T.pure_set(G))
    import zlib
    for i in range(5):
        go("random", T.random_set(G, size, np.random.default_rng(zlib.crc32(f"{game}|{i}".encode()))), copy=str(i + 1))
    save(out, {"lines": lines, "rounds": rounds, "weak": weak, "sides": sides, "final": final})


def loops(jobs):
    med, _ = the58()
    size = pd.read_csv(RESULTS / "t03-runs.csv.gz").groupby("game").sequences.max()
    pool_run(loops_one, sorted(med.index, key=lambda g: -size[g]), jobs)


# ---------------------------------------------------------------- how early the nearest point is exact


def first_one(game):
    """UCF, copy 1: the nearest point tried after 100, 125, 156, ... passes, until it has been exact three times in a row or UCF is
    through; one `lab cycle` per try (the trajectory does not depend on where it is stopped)"""
    out = part("first", game)
    if out.exists():
        return
    med, _ = the58()
    G = T.Game(game)
    r2, t2 = chosen_nearest()
    d = SCRATCH / "tmp" / f"first-{safe(game)}"
    d.mkdir(parents=True, exist_ok=True)
    rows, streak, x = [], 0, 100.0
    while x <= 100_000 and streak < 3:
        S = int(round(x))
        f = d / "cycle.csv"
        subprocess.run([T.LAB, "cycle", "--games", game, "--algos", UCF, "--steps", str(S - 2), "--window", "2", "--jobs", "1", "--out", str(f)],
                       check=True, capture_output=True, creationflags=T.BELOW_NORMAL)
        steps, sig = read_cycle(G, f)
        plans = [[G.side[p].plan(v) for v in sig[p]] for p in (0, 1)]
        st = {"last": [plans[p][-1] for p in (0, 1)], "union2": [np.maximum(plans[p][-1], plans[p][-2]) for p in (0, 1)], "sigma": [sig[p][-1] for p in (0, 1)]}
        st["avg100"] = st["union2"]
        on = start_set(G, st, r2, t2)
        y, moved, sec = T.nearest(G, on, st["last"])
        nc, now = G.nash_conv(y), G.nash_conv(st["last"])
        rows.append({"game": game, "passes": S, "nc": now, "nc_nearest": nc, "moved": moved, "seconds": sec, "set_seqs": int(on[0].sum() + on[1].sum())})
        streak = streak + 1 if nc <= 1e-12 else 0
        x *= 1.25
    for f in d.glob("*"):
        f.unlink()
    d.rmdir()
    save(out, rows)


def first(jobs):
    med, _ = the58()
    size = pd.read_csv(RESULTS / "t03-runs.csv.gz").groupby("game").sequences.max()
    pool_run(first_one, sorted(med.index, key=lambda g: -size[g] * min(med[g], 1e5)), jobs)


# ---------------------------------------------------------------- the lab's double-double evaluator on the final strategies


def dd_one(game):
    """NashConv of the loop's final strategies from UCF at 5,000 (every copy) in double-double (topic 03's evaluator)"""
    out = part("dd", game)
    if out.exists():
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("t18_map", HERE / "t18_map.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["t18_map"] = M
    spec.loader.exec_module(M)
    sys.modules.setdefault("t03_neartie", M.t03)
    f03 = M.load_module("f03_drift", HERE / "f03_drift.py")
    G = T.Game(game)
    old = M.t03.build(game, M.t03.export(game))
    eng = M.t03.Engine(old)
    dd = f03.DDRun(eng)
    rows = []
    final = load(part("loops", game))["final"]
    for (tag, k), plans in final.items():
        if tag not in ("ucf5000", "full", "oracle"):
            continue
        xs = []
        for p in (0, 1):
            sd = G.side[p]
            o = np.zeros(sd.n)
            m = np.zeros(sd.n, dtype=np.int64)
            for key, s in old.sf.seqs[p].items():
                if key is not None:
                    m[sd.start[sd.where[key[0]]] + key[1]] = s
            o[m] = plans[p]
            xs.append(f03.dd(eng.to_internal(p, o)))
        # how far the plans are from meeting their constraints exactly
        off = 0.0
        for p in (0, 1):
            px, x = eng.px[p], xs[p][0]
            s = np.add.reduceat(x[1:], px.red)
            off = max(off, float(np.abs(s - x[px.parent]).max()))
        v = dd.nash_conv(xs)
        rows.append({"game": game, "start": tag, "copy": k, "nc_dd": float(v[0] if isinstance(v, tuple) else v) / G.range, "constraint_error": off})
    save(out, rows)


def ddcheck(jobs):
    med, _ = the58()
    pool_run(dd_one, sorted(med.index), jobs)


# ---------------------------------------------------------------- collect


def write(name, rows, digits=None):
    import gzip
    import shutil
    d = pd.DataFrame(rows)
    f = RESULTS / f"t22-{name}.csv"
    d.to_csv(f, index=False, float_format=f"%.{digits}g" if digits else None, lineterminator="\n")
    with open(f, "rb") as a, gzip.GzipFile(str(f) + ".gz", "wb", mtime=0) as b:
        shutil.copyfileobj(a, b)
    print(f"  {f.name}: {len(d)} rows", flush=True)


def collect():
    med, A = the58()
    rows = []
    for g in med.index:
        for k in COPIES:
            p = part("ucf", g, k)
            if p.exists():
                x = load(p)
                for t, s in x["states"].items():
                    rows.append({"game": g, "half": "A" if g in A else "B", "copy": k, "T": t, **{c: s[c] for c in ("passes", "work", "seconds", "nc_run", "nc_answer", "nc_here")},
                                 "checkpoints": x["checkpoints"], "same_as_f03": x["same"], "median_converged_work": med[g]})
    write("starts", rows)
    parts = sorted((PARTS / "tune").glob("*.pkl")) if (PARTS / "tune").exists() else []
    if parts:
        x = [load(p) for p in parts]
        write("tune", [r for y in x for r in y["loops"]], 8)
        write("tune-sides", [r for y in x for r in y["sides"]], 8)
    parts = sorted((PARTS / "loops").glob("*.pkl")) if (PARTS / "loops").exists() else []
    if parts:
        x = [load(p) for p in parts]
        for key in ("lines", "rounds", "weak", "sides"):
            write({"lines": "loops"}.get(key, key), [r for y in x for r in y[key]], None if key == "lines" else 8)
    parts = sorted((PARTS / "first").glob("*.pkl")) if (PARTS / "first").exists() else []
    if parts:
        write("first", [r for p in parts for r in load(p)], 8)
    parts = sorted((PARTS / "dd").glob("*.pkl")) if (PARTS / "dd").exists() else []
    if parts:
        write("dd", [r for p in parts for r in load(p)], 8)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    T.lower_priority()
    if what in ("starts", "tune", "loops", "first", "ddcheck"):
        globals()[what](jobs)
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
