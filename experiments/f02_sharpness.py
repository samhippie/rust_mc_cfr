"""Topic 02's follow-ups (results/f02-tables.md through analysis/f02_sharpness.py)

    python experiments/f02_sharpness.py curves [JOBS]    follow-up 1: run curves (`lab run`)
    python experiments/f02_sharpness.py cycle [JOBS]     follow-ups 3 and 4: `lab cycle` records
    python experiments/f02_sharpness.py drift [JOBS]     follow-up 2: plateau drift and the flat direction
    python experiments/f02_sharpness.py drift-check [JOBS]   follow-up 2's check: lab cycle against lab run
    python experiments/f02_sharpness.py drift-sign       follow-up 2: drift against the error, signed (after drift)

On the 136 LP-solvable mixed games (results/sharpness.csv), with the fixed lab binary
(target-alt2) and its default scoring (precise NashConv). Rounding copies are the game
scaled by K = 1 +- 1e-10 (and 1 +- 2e-10): exact in real arithmetic for every rule here
(experiments/rep_shift.py's argument), and the crawl test's thresholds are on probabilities.

curves (results/f02-curves.csv; parts in F:/claude-hdd-scratch/rust_mc_cfr-lab/f02/curves):
  follow-up 1. Plain `pdcfr+` (no restarts, no extrapolation) to 20,000 iterations with 200
  checkpoints a decade, `lab run --jobs 1` per game, on three copies (scale 1, 1.0000000001,
  0.9999999999); and the restart rule of P2 on the unscaled game, as a check that precise
  scoring leaves results/rep-t02-curves.csv's slopes (plain scoring) unchanged.

cycle (results/f02-crawl.csv; raw records in F:/claude-hdd-scratch/rust_mc_cfr-lab/f02/cycle,
  deleted once reduced): follow-ups 3 and 4. `lab cycle --steps 999 --window 401` under the
  three rules of P6 (E16's quarter, plain `pdcfr+`, `pdcfr+/gainp:10:0.6`), on five copies
  (scales 1, 1.0000000001, 0.9999999999, 1.0000000002, 0.9999999998). Each record is
  reduced per infoset by experiments/t02_sharpness.py's crawl test (E16's), unchanged, plus
  the regret signal follow-up 4 matches on: the median over the window's 401 iterations of
  the infoset's largest |instantaneous regret| over the payoff range, and of that over the
  infoset's positive regret sum (the step the regrets take).

drift (results/f02-plateaus.csv, f02-flat.csv, f02-drift.csv; arrays in
  F:/claude-hdd-scratch/rust_mc_cfr-lab/f02/drift): follow-up 2. On plain `pdcfr+`'s curves
  from `curves` (copies scale 1 and 1.0000000001), each game's longest plateau (see plateau);
  the iterates at its ends and three points between from `lab cycle` (two-iteration
  midpoints of the realisation plans); per player the flat direction that attains
  sharpness.py's measure (flat_direction), the same at the plateau's own NashConv level, the
  linear space of the equilibrium set's affine hull (hull_basis); and the drift's |cosine|
  with them against 1,000 random feasible directions from the plateau's start.
drift-check (results/f02-drift-check.csv): lab cycle's iterates against lab run's last iterate
  at each plateau's start.
drift-sign (results/f02-drift-sign.csv): from drift's saved midpoints, the signed cosine of the
  drift with the error at the plateau's start (the midpoint less its L1-nearest equilibrium
  point), and the error's L1 length at both ends. drift also records each player's control
  directions: the flat direction's construction for sequences drawn at random among those
  whose range grows 1e-3 to 0.1 times as fast as the fastest.
"""

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LAB = str(ROOT / "target-alt2" / "release" / "lab")
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f02")
BELOW_NORMAL = 0x4000
PLAIN = "pdcfr+"
RESTART = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
QUARTER = "pdcfr+/guess:cur:1:0.25"
GAINP = "pdcfr+/gainp:10:0.6"
CURVE_SCALES = ("1", "1.0000000001", "0.9999999999")
CYCLE_SCALES = ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998")


def results_file(name):
    """a results CSV, or its .gz copy if the raw file has been moved off"""
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def lower_priority():
    """experiments/t05_hidden.py's version (the handle typed as a pointer)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def jobs_allowed(asked):
    """at most `asked` (8), fewer if the machine is busy: 70% of 32 threads less the others' load"""
    load = cpu_load()
    n = max(1, min(asked, int((70 - load) / 3.2)))
    print(f"  load {load:.0f}%: {n} processes", flush=True)
    return n


def games_136():
    return sorted(pd.read_csv(RESULTS / "sharpness.csv").game)


def safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def game_string(game, scale):
    return game if scale == "1" else f"{game}+scale:{scale}"


# ---------------------------------------------------------------- follow-up 1: curves


def one_curve(task):
    game, rule_key, scale = task
    rule = {"plain": PLAIN, "restart": RESTART}[rule_key]
    parts = SCRATCH / "curves"
    out = parts / f"{rule_key}-{scale}-{safe(game)}.csv"
    if out.exists():
        return task, 0.0
    tmp = out.with_suffix(".tmp")
    t0 = time.time()
    subprocess.run([LAB, "run", "--jobs", "1", "--games", game_string(game, scale), "--algos", rule, "--est", "full",
                    "--steps", "20000", "--points", "200", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL,
                   cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    wall = time.time() - t0
    d = pd.read_csv(tmp)
    d.assign(game=game, scale=scale, rule_key=rule_key, wall=wall).to_csv(out, index=False, float_format="%.17g")
    tmp.unlink()
    return task, wall


def run_curves(jobs):
    (SCRATCH / "curves").mkdir(parents=True, exist_ok=True)
    games = games_136()
    tasks = [(g, "plain", s) for s in CURVE_SCALES for g in games] + [(g, "restart", "1") for g in games]
    n = jobs_allowed(jobs)
    start = time.time()
    with Pool(n, initializer=lower_priority) as pool:
        for k, (task, wall) in enumerate(pool.imap_unordered(one_curve, tasks, chunksize=1)):
            print(f"  curves {k + 1}/{len(tasks)}: {task} {wall:.1f}s", flush=True)
    frames = [pd.read_csv(SCRATCH / "curves" / f"{r}-{s}-{safe(g)}.csv", dtype={"scale": str}) for g, r, s in tasks]
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(RESULTS / "f02-curves.csv", index=False, float_format="%.17g")
    walls = d.groupby(["game", "rule_key", "scale"]).wall.first()
    print(f"curves: {len(tasks)} runs, {walls.sum() / 3600:.2f} process-hours, {time.time() - start:.0f}s wall", flush=True)


# ---------------------------------------------------------------- follow-ups 3 and 4: crawl records


_T02 = []


def t02_experiment():
    """experiments/t02_sharpness.py, by its path (analysis/ has a module of the same name)"""
    if not _T02:
        import importlib.util
        spec = importlib.util.spec_from_file_location("t02_experiment", ROOT / "experiments" / "t02_sharpness.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _T02.append(mod)
    return _T02[0]


def reduce_cycle(path, game, scale):
    """experiments/t02_sharpness.py's crawlers() (E16's test, unchanged) plus the regret signal"""
    rows = pd.DataFrame(t02_experiment().crawlers(path, game))
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "instant", "regret"])
    # the payoff range: sharpness.csv's (the unscaled game's), times the copy's scale
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    span = float(s.loc[game, "range"]) * float(scale)
    a["abs_instant"] = a.instant.abs()
    a["pos"] = a.regret.clip(lower=0.0)
    per = a.groupby(["rule", "step", "infoset"]).agg(inst=("abs_instant", "max"), inst_l1=("abs_instant", "sum"),
                                                     possum=("pos", "sum"))
    per["step_rel"] = per.inst_l1 / per.possum.where(per.possum > 0)
    med = per.groupby(["rule", "infoset"]).agg(signal=("inst", "median"), step_rel=("step_rel", "median"),
                                               possum=("possum", "median")).reset_index()
    med["signal"] = med.signal / span
    med["possum"] = med.possum / span
    rows = rows.merge(med, on=["rule", "infoset"], how="left")
    rows["scale"] = scale
    return rows


def one_cycle(task):
    game, scale = task
    raw = SCRATCH / "cycle"
    done = raw / f"{safe(game)}-{scale}.reduced.csv"
    if done.exists():
        return task, 0.0
    path = raw / f"{safe(game)}-{scale}.csv"
    t0 = time.time()
    subprocess.run([LAB, "cycle", "--games", game_string(game, scale), "--algos", f"{QUARTER},{PLAIN},{GAINP}",
                    "--steps", "999", "--window", "401", "--jobs", "1", "--out", str(path)], check=True,
                   capture_output=True, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    rows = reduce_cycle(path, game, scale)
    rows["game"] = game  # crawlers() takes the name it is given; keep the base name
    tmp = done.with_suffix(".tmp")
    rows.to_csv(tmp, index=False, float_format="%.17g")
    tmp.replace(done)
    path.unlink()
    Path(str(path)[:-4] + ".infosets.csv").unlink()
    return task, time.time() - t0


def run_cycle(jobs):
    (SCRATCH / "cycle").mkdir(parents=True, exist_ok=True)
    games = games_136()
    tasks = [(g, s) for s in CYCLE_SCALES for g in games]
    n = jobs_allowed(jobs)
    start = time.time()
    walls = []
    with Pool(n, initializer=lower_priority) as pool:
        for k, (task, wall) in enumerate(pool.imap_unordered(one_cycle, tasks, chunksize=1)):
            walls.append(wall)
            print(f"  cycle {k + 1}/{len(tasks)}: {task} {wall:.1f}s", flush=True)
    d = pd.concat([pd.read_csv(SCRATCH / "cycle" / f"{safe(g)}-{s}.reduced.csv", dtype={"scale": str}) for g, s in tasks],
                  ignore_index=True)
    d.to_csv(RESULTS / "f02-crawl.csv", index=False, float_format="%.17g")
    print(f"cycle: {len(tasks)} records, {sum(walls) / 3600:.2f} process-hours (this call), {time.time() - start:.0f}s wall",
          flush=True)


# ---------------------------------------------------------------- follow-up 2: plateau drift

DELTAS = (1e-6, 1e-5)      # sharpness.py's
DELTA_CHECK = 3e-6         # a second outer delta, for how stable the flat direction is
PLATEAU_MIN = 500          # a plateau: at least this many iterations,
PLATEAU_START = 500        # starting at or after this iteration,
PLATEAU_DROP = 0.3         # over which the running minimum of log10(last iterate's NashConv / range)
PLATEAU_LEVEL = -12.0      # falls by less than this many decades and stays above this level
SEGMENTS = 4               # the plateau's drift is also measured over this many equal parts
RANDOM = 1000              # random feasible directions per plateau
LEVEL_MIN, LEVEL_MAX = 1e-8, 1e-3  # the level variant's outer delta, clipped (tight LP tolerances are 1e-10)
CONTROL_LOW = 1e-3                 # control directions: growth from 1e-3 to 0.1 of the largest
NEAR_FLAT, NEAR_FLAT_MAX = 0.1, 20  # near-flat sequences: growth at least a tenth of the largest; at most 20 directions
UNIQUE_RATIO = 0.2         # analysis/t02_sharpness.py's unique equilibrium: width(1e-6) <= 0.2 growth


def plateau(curve, span):
    """The longest plateau of a run's last iterate (the constants above), on the curve's checkpoints:
    (t1, t2) or None. Fixed before any curve was looked at."""
    c = curve.sort_values("steps")
    steps = c.steps.to_numpy()
    y = np.log10(np.maximum(c.nash_conv_last.to_numpy() / span, 1e-16))
    run = np.minimum.accumulate(y)
    best = None
    j = 0
    idx = np.flatnonzero(steps >= PLATEAU_START)
    for a in idx:
        j = max(j, a)
        # extend j while the running minimum has fallen less than PLATEAU_DROP since a and is above the level
        while j + 1 < len(steps) and run[a] - run[j + 1] < PLATEAU_DROP and run[j + 1] > PLATEAU_LEVEL:
            j += 1
        if run[a] <= PLATEAU_LEVEL:
            continue
        if steps[j] - steps[a] >= PLATEAU_MIN and (best is None or steps[j] - steps[a] > best[1] - best[0]):
            best = (int(steps[a]), int(steps[j]))
    return best


def iterate_plans(game, name, t):
    """`pdcfr+`'s iterates at steps t and t + 1 (`lab cycle --steps t-1 --window 2`), as realisation plans per player"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "c.csv"
        subprocess.run([LAB, "cycle", "--games", name, "--algos", PLAIN, "--steps", str(t - 1), "--window", "2",
                        "--jobs", "1", "--out", str(out)], check=True, capture_output=True,
                       creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        a = pd.read_csv(out)
    plans = {}
    for step, x in a.groupby("step"):
        sig = {inf: g.sort_values("action").sigma.to_numpy() for inf, g in x.groupby("infoset")}
        plans[int(step)] = [game.tp[p].plan([sig[inf] for inf in game.tp[p].ids]) for p in (0, 1)]
    return plans


def l1_nearest(parts, value, target, fix=None):
    """argmin ||x - target||_1 over p's strategies guaranteeing at least `value`, optionally with
    fix = (s, bound, sign): sign * x_s >= sign * bound"""
    t02 = t02_experiment()
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, vstack
    A_ub2, b_ub2, A_eq, b_eq, bounds, nx = t02.with_value(parts, value)
    n = A_ub2.shape[1]
    I = csr_matrix((np.ones(nx), (np.arange(nx), np.arange(nx))), shape=(nx, n))
    T = csr_matrix((np.ones(nx), (np.arange(nx), np.arange(nx))), shape=(nx, nx))
    rows = [hstack([A_ub2, csr_matrix((A_ub2.shape[0], nx))]), hstack([I, -T]), hstack([-I, -T])]
    b = [b_ub2, target, -target]
    if fix is not None:
        s, bound, sign = fix
        r = np.zeros(n + nx)
        r[s] = -sign
        rows.append(csr_matrix(r.reshape(1, -1)))
        b.append([-sign * bound])
    A = vstack(rows).tocsr()
    A_eq2 = hstack([A_eq, csr_matrix((A_eq.shape[0], nx))]).tocsr()
    c = np.concatenate([np.zeros(n), np.ones(nx)])
    r = linprog(c, A_ub=A, b_ub=np.concatenate([np.asarray(v, float) for v in b]), A_eq=A_eq2, b_eq=b_eq,
                bounds=list(bounds) + [(0, None)] * nx, method="highs", options=t02.HIGHS)
    assert r.status == 0, r.message
    return r.x[:nx]


def tight_ranges(parts, value, tol, seqs):
    """experiments/t02_sharpness.py's ranges with tight HiGHS tolerances (1e-10), for deltas below 1e-6"""
    t02 = t02_experiment()
    from scipy.optimize import linprog
    A_ub2, b_ub2, A_eq, b_eq, bounds, nx = t02.with_value(parts, value - tol)
    out = np.zeros((nx, 2))
    for s in seqs:
        for j, sign in enumerate([1.0, -1.0]):
            c = np.zeros(A_ub2.shape[1])
            c[s] = sign
            r = linprog(c, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=t02.HIGHS)
            assert r.status == 0, r.message
            out[s, j] = sign * r.fun
    return out


def flat_direction(game, p, value, x0, deltas=DELTAS, check=True):
    """The direction that attains sharpness.py's measure for player p: the sequence s* whose
    range grows most between delta = 1e-6 and 1e-5, on its faster-growing side; x1 the point
    nearest (L1) x0 that attains the extreme at 1e-6, x2 the point nearest x1 that attains it
    at 1e-5; the direction is x2 - x1. Also the same with 3e-6 as the outer delta. With other
    deltas (the plateau's own level), the ranges use tight tolerances and there is no check."""
    t02 = t02_experiment()
    sf, span = game.sf, game.range
    parts = t02.lp_parts(sf, p, game.A)
    seqs = range(len(sf.seqs[p]))
    if deltas == DELTAS:
        r = [t02.ranges(parts, value, d * span, seqs) for d in deltas]  # sharpness.py's, as recorded
    else:
        r = [tight_ranges(parts, value, d * span, seqs) for d in deltas]
    width = [x[:, 1] - x[:, 0] for x in r]
    growth = width[1] - width[0]
    s = int(np.argmax(growth))
    hi, lo = r[1][s, 1] - r[0][s, 1], r[0][s, 0] - r[1][s, 0]
    side, sign = (1, 1.0) if hi >= lo else (0, -1.0)
    tiny = 1e-12
    x1 = l1_nearest(parts, value - deltas[0] * span, x0, (s, r[0][s, side] - sign * tiny, sign))
    x2 = l1_nearest(parts, value - deltas[1] * span, x1, (s, r[1][s, side] - sign * tiny, sign))
    x3 = x2
    if check:  # outer delta 3e-6
        ext = t02.ranges(parts, value, DELTA_CHECK * span, [s])[s, side]
        x3 = l1_nearest(parts, value - DELTA_CHECK * span, x1, (s, ext - sign * tiny, sign))
    # the near-flat directions: the same construction for every sequence whose growth is at least
    # NEAR_FLAT of the largest (at most NEAR_FLAT_MAX, by growth), with the sharpness.py deltas only
    near, margins, ctrl = [], [], []

    def build(j):
        hj, lj = r[1][j, 1] - r[0][j, 1], r[0][j, 0] - r[1][j, 0]
        sj, sgn = (1, 1.0) if hj >= lj else (0, -1.0)
        # the extremes come from default-tolerance LPs (sharpness.py's), and l1_nearest's tight
        # tolerances can find one just out of reach: back off by up to 1e-7 before giving up
        for margin in (tiny, 1e-10, 1e-9, 1e-8, 1e-7):
            try:
                y1 = l1_nearest(parts, value - deltas[0] * span, x0, (j, r[0][j, sj] - sgn * margin, sgn))
                y2 = l1_nearest(parts, value - deltas[1] * span, y1, (j, r[1][j, sj] - sgn * margin, sgn))
            except AssertionError:
                continue
            margins.append(margin)
            return y2 - y1
        return None

    if deltas == DELTAS:
        order = [int(j) for j in np.argsort(-growth, kind="stable") if growth[j] >= NEAR_FLAT * growth.max()][:NEAR_FLAT_MAX]
        for j in order:
            v = build(j)
            if v is not None:
                near.append(v)
        # the control: the same construction for as many sequences drawn at random among those whose
        # growth is between CONTROL_LOW and NEAR_FLAT of the largest (sharper, but not so sharp that
        # LP tolerances dominate the direction)
        cand = [int(j) for j in range(len(growth)) if CONTROL_LOW * growth.max() <= growth[j] < NEAR_FLAT * growth.max()]
        rng = np.random.default_rng(zlib.crc32(f"{game.name}/{p}".encode()))
        for j in rng.permutation(cand)[:len(order)]:
            v = build(int(j))
            if v is not None:
                ctrl.append(v)
    return {"seq": s, "side": "hi" if side else "lo", "growth": float(growth.max()), "width": float(width[0].max()),
            "growth_side": float(max(hi, lo)), "growth_other": float(min(hi, lo)), "d": x2 - x1, "d_check": x3 - x1,
            "x1": x1, "near": near, "near_count": int((growth >= NEAR_FLAT * growth.max()).sum()),
            "near_margin": max(margins) if margins else np.nan, "near_tried": len(order) if deltas == DELTAS else 0,
            "ctrl": ctrl, "ctrl_candidates": len(cand) if deltas == DELTAS else 0}


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def random_plans(tp, k, rng):
    out = np.empty((k, tp.n))
    for i in range(k):
        out[i] = tp.plan([rng.dirichlet(np.ones(len(seqs))) for _, seqs in tp.infosets])
    return out


def hull_basis(game, p, support):
    """An orthonormal basis (columns, over p's sequences) of the linear space of p's equilibrium
    set's affine hull: {E dx = 0, dx = 0 off star_int's support, the opponent's constraints for
    the sequences in its star_int support tight} (Goldman-Tucker; experiments/t02_sharpness.py's
    punishability_lp uses the same space)"""
    from scipy.linalg import null_space, svd
    from scipy.sparse import csr_matrix, hstack, vstack
    sf = game.sf
    o = 1 - p
    E, _, _ = sf.constraints(p)
    Fp, _, _ = sf.constraints(o)
    Ap = csr_matrix(game.A if p == 0 else -game.A.T)
    nx, nq = E.shape[1], Fp.shape[0]
    tight = (hstack([-Ap.T, Fp.T]).tocsr())[np.flatnonzero(support[o])]
    off = np.flatnonzero(~support[p])
    Z = csr_matrix((np.ones(len(off)), (np.arange(len(off)), off)), shape=(len(off), nx + nq))
    L = vstack([hstack([E, csr_matrix((E.shape[0], nq))]), Z, tight]).toarray()
    N = null_space(L, rcond=1e-10)
    if N.shape[1] == 0:
        return np.zeros((nx, 0))
    U, S, _ = svd(N[:nx], full_matrices=False)
    return U[:, S > 1e-8]


def perp(v, B):
    """v less its projection on the columns of B (orthonormal)"""
    return v - B @ (B.T @ v) if B.shape[1] else v


def drift_game(task):
    """Follow-up 2 for one game: the flat direction per player, then per copy with a plateau the
    drift of the two-iteration midpoint over it, against the flat direction and random directions"""
    name, copies = task
    t02 = t02_experiment()
    t01 = t02.t01
    raw, tree, game = t02.load(name)
    sf, span = game.sf, game.range
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game").loc[name]
    flat_rows, drift_rows = [], []
    flats, values, star_int = [], [], []
    t0 = time.time()
    tight_values = []
    for p in (0, 1):
        v, x = sf.solve(p)
        values.append(v)
        tight_values.append(t02.solve(t02.lp_parts(sf, p, game.A), t02.HIGHS)[0])
        x = t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        xi, _, _ = t01.interior(sf, p, v, x, span)
        xi = t01.clean(game.tp[p], xi, 0.0)
        star_int.append(xi)
        f = flat_direction(game, p, v, xi)
        flats.append(f)
        d = f["d"][1:]
        # infosets whose behaviour the direction changes: at least 1e-3 of the largest change
        beh1 = game.tp[p].behaviour(f["x1"])
        beh2 = game.tp[p].behaviour(f["x1"] + f["d"])
        change = np.array([np.abs(b1 - b2).max() if f["x1"][parent] > 1e-9 else 0.0
                           for (parent, _), b1, b2 in zip(game.tp[p].infosets, beh1, beh2)])
        sig_change = int((change > 1e-3 * change.max()).sum()) if change.max() > 0 else 0
        flat_rows.append({"game": name, "player": p + 1, "sequences": len(sf.seqs[p]), "seq": f["seq"], "side": f["side"],
                          "growth": f["growth"], "growth_recorded": s[f"growth_p{p + 1}"], "width": f["width"],
                          "growth_side": f["growth_side"], "growth_other": f["growth_other"],
                          "d_linf": float(np.abs(d).max()), "d_l1": float(np.abs(d).sum()),
                          "d_nonzero": int((np.abs(d) > 1e-6 * np.abs(d).max()).sum()), "d_infosets": sig_change,
                          "cos_check": cos(d, f["d_check"][1:])})
    binding = 0 if s.growth_p1 >= s.growth_p2 else 1
    unique = bool(max(s.width_p1, s.width_p2) <= UNIQUE_RATIO * max(s.growth_p1, s.growth_p2))
    support = [x > 0 for x in star_int]
    hulls = [hull_basis(game, p, support)[1:] for p in (0, 1)]  # over the sequences after the empty one
    for p in (0, 1):
        flat_rows[p]["hull_dim"] = hulls[p].shape[1]
        flat_rows[p]["d_in_hull"] = float(np.linalg.norm(flats[p]["d"][1:] - perp(flats[p]["d"][1:], hulls[p])) /
                                          np.linalg.norm(flats[p]["d"][1:]))
    saved = {f"d_p{p + 1}": flats[p]["d"] for p in (0, 1)}
    spans, spans_perp, ctrls, ctrls_perp, ctrl_first = [], [], [], [], []
    for p in (0, 1):
        V = np.column_stack([v[1:] for v in flats[p]["near"]])
        spans.append(orth(V))
        spans_perp.append(orth(np.column_stack([perp(v[1:], hulls[p]) for v in flats[p]["near"]])))
        C = np.column_stack([v[1:] for v in flats[p]["ctrl"]]) if flats[p]["ctrl"] else np.zeros((len(sf.seqs[p]) - 1, 0))
        ctrls.append(orth(C))
        ctrls_perp.append(orth(np.column_stack([perp(v[1:], hulls[p]) for v in flats[p]["ctrl"]])) if flats[p]["ctrl"]
                          else np.zeros((len(sf.seqs[p]) - 1, 0)))
        ctrl_first.append(flats[p]["ctrl"][0][1:] if flats[p]["ctrl"] else None)
        saved[f"ctrl_p{p + 1}"] = C
        flat_rows[p].update({"ctrl_candidates": flats[p]["ctrl_candidates"], "ctrl_used": len(flats[p]["ctrl"]),
                             "ctrl_dim": ctrls[p].shape[1], "ctrl_dim_perp": ctrls_perp[p].shape[1]})
        flat_rows[p].update({"near_count": flats[p]["near_count"], "near_used": len(flats[p]["near"]),
                             "near_tried": flats[p]["near_tried"], "near_margin": flats[p]["near_margin"],
                             "near_dim": spans[p].shape[1], "near_dim_perp": spans_perp[p].shape[1]})
        saved[f"near_p{p + 1}"] = V
    parts = [t02.lp_parts(sf, p, game.A) for p in (0, 1)]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    for scale, (t1, t2) in copies:
        gs = game_string(name, scale)
        points = sorted({int(round(t1 + k * (t2 - t1) / SEGMENTS)) for k in range(SEGMENTS + 1)})
        plans = {}
        for t in points:
            plans.update(iterate_plans(game, gs, t))
        mid = {t: [(plans[t][p] + plans[t + 1][p]) / 2 for p in (0, 1)] for t in points}
        # the flat direction at the plateau's own level: deltas NashConv(midpoint at t1) / range and a tenth of it
        level = float(np.clip(game.nash_conv(mid[points[0]]) / span, LEVEL_MIN, LEVEL_MAX))
        lvl = [flat_direction(game, p, tight_values[p], star_int[p], (level / 10, level), check=False) for p in (0, 1)]
        for p in (0, 1):
            saved[f"d_level_p{p + 1}_{scale}"] = lvl[p]["d"]
            for tt in points:
                saved[f"mid_p{p + 1}_{scale}_{tt}"] = mid[tt][p]
        for p in (0, 1):
            d = flats[p]["d"][1:]
            dl = lvl[p]["d"][1:]
            B = hulls[p]
            m1, m2 = mid[points[0]][p], mid[points[-1]][p]
            drift = (m2 - m1)[1:]
            # the iterate's error: the midpoint less its L1-nearest point of p's equilibrium set
            near = l1_nearest(parts[p], values[p] - 1e-9 * span, m1)
            err = (m1 - near)[1:]
            rp = random_plans(game.tp[p], RANDOM, rng)
            r = rp[:, 1:] - m1[None, 1:]
            rn = np.linalg.norm(r, axis=1)
            cr_d = np.abs(r @ d) / (rn * np.linalg.norm(d))
            cr_drift = np.abs(r @ drift) / (rn * np.linalg.norm(drift)) if np.linalg.norm(drift) > 0 else np.full(RANDOM, np.nan)
            c = abs(cos(drift, d))
            seg = []
            for a, b in zip(points[:-1], points[1:]):
                seg.append(abs(cos((mid[b][p] - mid[a][p])[1:], d)))
            seg_self = [abs(cos((mid[b][p] - mid[a][p])[1:], drift)) for a, b in zip(points[:-1], points[1:])]
            drift_rows.append({
                "game": name, "scale": scale, "player": p + 1, "binding": p == binding, "unique": unique,
                "t1": t1, "t2": t2, "sequences": len(sf.seqs[p]),
                "nc_t1": game.nash_conv(plans[points[0]]) / span, "nc_t1_next": game.nash_conv(plans[points[0] + 1]) / span,
                "nc_mid_t1": game.nash_conv(mid[points[0]]) / span, "nc_mid_t2": game.nash_conv(mid[points[-1]]) / span,
                "drift_l1": float(np.abs(drift).sum()), "drift_linf": float(np.abs(drift).max()),
                "step_l1": float(np.abs(plans[points[0] + 1][p] - plans[points[0]][p]).sum()),
                "err_l1": float(np.abs(err).sum()), "err_linf": float(np.abs(err).max()),
                "cos": c, "cos_err": abs(cos(err, d)), "cos_err_drift": abs(cos(err, drift)),
                "cos_check": abs(cos(drift, flats[p]["d_check"][1:])),
                "rand_d_median": float(np.median(cr_d)), "rand_d_p90": float(np.quantile(cr_d, 0.9)),
                "pct_vs_rand_d": float((cr_d < c).mean()),
                "rand_drift_median": float(np.nanmedian(cr_drift)),
                "rand_err_median": float(np.median(np.abs(r @ err) / (rn * np.linalg.norm(err)))) if np.linalg.norm(err) > 0 else np.nan,
                "seg_cos_median": float(np.nanmedian(seg)), "seg_cos_max": float(np.nanmax(seg)),
                "seg_self_median": float(np.nanmedian(seg_self)),
                "level": level, "lvl_seq": lvl[p]["seq"], "lvl_same_seq": lvl[p]["seq"] == flats[p]["seq"],
                "lvl_sharpness": 0.9 * level / max(lvl[p]["growth"], 1e-300),
                "cos_lvl": abs(cos(drift, dl)), "cos_lvl_d": abs(cos(dl, d)), "cos_err_lvl": abs(cos(err, dl)),
                "rand_lvl_median": float(np.median(np.abs(r @ dl) / (rn * np.linalg.norm(dl)))) if np.linalg.norm(dl) > 0 else np.nan,
                "pct_vs_rand_lvl": float((np.abs(r @ dl) / (rn * np.linalg.norm(dl)) < abs(cos(drift, dl))).mean()) if np.linalg.norm(dl) > 0 else np.nan,
                # the part of the drift that leaves the equilibrium set's affine hull, against d's
                "hull_dim": B.shape[1],
                "drift_in_hull": float(np.linalg.norm(drift - perp(drift, B)) / np.linalg.norm(drift)) if np.linalg.norm(drift) > 0 else np.nan,
                **perp_stats(drift, d, err, r, B),
                **span_stats(drift, r, spans[p], "near"),
                **span_stats(perp(drift, B), r - (r @ B) @ B.T if B.shape[1] else r, spans_perp[p], "near_perp"),
                **span_stats(drift, r, ctrls[p], "ctrl"),
                **span_stats(perp(drift, B), r - (r @ B) @ B.T if B.shape[1] else r, ctrls_perp[p], "ctrl_perp"),
                "cos_ctrl": abs(cos(drift, ctrl_first[p])) if ctrl_first[p] is not None else np.nan,
            })
    (SCRATCH / "drift").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCRATCH / "drift" / f"{safe(name)}.npz", **saved)
    return flat_rows, drift_rows, time.time() - t0


def orth(V, tol=1e-6):
    """an orthonormal basis of the columns of V (singular values above tol of the largest)"""
    if V.size == 0:
        return np.zeros((V.shape[0], 0))
    from scipy.linalg import svd
    U, S, _ = svd(V, full_matrices=False)
    return U[:, S > tol * S.max()] if S.max() > 0 else np.zeros((V.shape[0], 0))


def span_stats(v, r, S, tag):
    """the share of v's length in the span S (orthonormal columns), against random directions r"""
    nv = np.linalg.norm(v)
    if S.shape[1] == 0 or nv == 0:
        return {f"{tag}_share": np.nan, f"{tag}_rand_median": np.nan, f"{tag}_pct": np.nan}
    share = float(np.linalg.norm(S.T @ v) / nv)
    rs = np.linalg.norm(r @ S, axis=1) / np.linalg.norm(r, axis=1)
    return {f"{tag}_share": share, f"{tag}_rand_median": float(np.median(rs)), f"{tag}_pct": float((rs < share).mean())}


def perp_stats(drift, d, err, r, B):
    """|cos| of the drift's and d's parts off the hull's linear space, and the random baseline the same way"""
    dp, ddp, ep = perp(drift, B), perp(d, B), perp(err, B)
    rp = r - (r @ B) @ B.T if B.shape[1] else r
    c = abs(cos(dp, ddp))
    nd = np.linalg.norm(ddp)
    if nd == 0 or np.linalg.norm(dp) == 0:
        return {"cos_perp": np.nan, "rand_perp_median": np.nan, "pct_vs_rand_perp": np.nan, "cos_err_perp": np.nan}
    cr = np.abs(rp @ ddp) / (np.linalg.norm(rp, axis=1) * nd)
    return {"cos_perp": c, "rand_perp_median": float(np.median(cr)), "pct_vs_rand_perp": float((cr < c).mean()),
            "cos_err_perp": abs(cos(ep, ddp))}


def plateau_tasks():
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    c = pd.read_csv(results_file("f02-curves.csv"), dtype={"scale": str})
    c = c[c.rule_key == "plain"]
    out = {}
    rows = []
    for (game, scale), curve in c.groupby(["game", "scale"]):
        if scale not in ("1", "1.0000000001"):  # the plain rule's two copies
            continue
        pl = plateau(curve, s.loc[game, "range"])
        rows.append({"game": game, "scale": scale, "t1": pl[0] if pl else np.nan, "t2": pl[1] if pl else np.nan})
        if pl:
            out.setdefault(game, []).append((scale, pl))
    pd.DataFrame(rows).to_csv(RESULTS / "f02-plateaus.csv", index=False)
    return sorted(out.items(), key=lambda kv: -int(s.loc[kv[0], ["sequences_p1", "sequences_p2"]].sum()))


def check_one(task):
    """lab run's last iterate at checkpoint t (results/f02-curves.csv) against lab cycle's iterates
    at steps t and t + 1: NashConv of each pairing (Python, double precision)"""
    name, scale, t = task
    t02 = t02_experiment()
    raw, tree, game = t02.load(name)
    plans = iterate_plans(game, game_string(name, scale), t)
    out = {"game": name, "scale": scale, "t": t}
    for a in (t, t + 1):
        for b in (t, t + 1):
            out[f"nc_p1_{a - t}_p2_{b - t}"] = game.nash_conv([plans[a][0], plans[b][1]])
    return out


def run_drift_check(jobs):
    """the check for follow-up 2: lab cycle follows lab run's trajectory (at each plateau's start)"""
    c = pd.read_csv(results_file("f02-curves.csv"), dtype={"scale": str}, usecols=["game", "scale", "rule_key", "steps", "nash_conv_last"])
    c = c[c.rule_key == "plain"]
    tasks = [(g, sc, pl[0]) for g, copies in plateau_tasks() for sc, pl in copies]
    with Pool(jobs_allowed(jobs), initializer=lower_priority) as pool:
        rows = pool.map(check_one, tasks, chunksize=1)
    d = pd.DataFrame(rows)
    ref = c.rename(columns={"steps": "t"})[["game", "scale", "t", "nash_conv_last"]]
    d = d.merge(ref, on=["game", "scale", "t"], how="left")
    d.to_csv(RESULTS / "f02-drift-check.csv", index=False, float_format="%.17g")


def run_drift_sign():
    """follow-up 2's direction check, from drift's saved midpoints: the signed cosine of the drift
    with the error at the plateau's start (midpoint less its L1-nearest equilibrium point), and
    the error's L1 length at both ends, for both players and copies"""
    t02 = t02_experiment()
    d = pd.read_csv(results_file("f02-drift.csv"), dtype={"scale": str})
    rows = []
    for name, g in d.groupby("game", sort=False):
        raw, tree, game = t02.load(name)
        z = np.load(SCRATCH / "drift" / f"{safe(name)}.npz")
        for _, r in g.iterrows():
            p = int(r.player) - 1
            parts = t02.lp_parts(game.sf, p, game.A)
            v, _ = game.sf.solve(p)
            ends = sorted(int(k.rsplit("_", 1)[1]) for k in z.files if k.startswith(f"mid_p{p + 1}_{r.scale}_"))
            m1, m2 = z[f"mid_p{p + 1}_{r.scale}_{ends[0]}"], z[f"mid_p{p + 1}_{r.scale}_{ends[-1]}"]
            e1 = (m1 - l1_nearest(parts, v - 1e-9 * game.range, m1))[1:]
            e2 = (m2 - l1_nearest(parts, v - 1e-9 * game.range, m2))[1:]
            rows.append({"game": name, "scale": r.scale, "player": p + 1, "binding": r.binding, "hull_dim": r.hull_dim,
                         "cos_err_drift_signed": cos(e1, (m2 - m1)[1:]), "err_l1_start": float(np.abs(e1).sum()),
                         "err_l1_end": float(np.abs(e2).sum()), "drift_l1": float(np.abs(m2 - m1)[1:].sum())})
    pd.DataFrame(rows).to_csv(RESULTS / "f02-drift-sign.csv", index=False, float_format="%.17g")


def run_drift(jobs):
    tasks = plateau_tasks()
    print(f"drift: {len(tasks)} games with a plateau in at least one copy", flush=True)
    n = jobs_allowed(jobs)
    flat, drift, secs = [], [], 0.0
    with Pool(n, initializer=lower_priority) as pool:
        for k, (f, d, sec) in enumerate(pool.imap_unordered(drift_game, tasks, chunksize=1)):
            flat += f
            drift += d
            secs += sec
            print(f"  drift {k + 1}/{len(tasks)}: {f[0]['game']} {sec:.0f}s", flush=True)
    pd.DataFrame(flat).to_csv(RESULTS / "f02-flat.csv", index=False, float_format="%.17g")
    pd.DataFrame(drift).to_csv(RESULTS / "f02-drift.csv", index=False, float_format="%.17g")
    print(f"drift: {secs / 3600:.2f} process-hours", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    lower_priority()
    if cmd == "curves":
        run_curves(jobs)
    elif cmd == "cycle":
        run_cycle(jobs)
    elif cmd == "drift":
        run_drift(jobs)
    elif cmd == "drift-check":
        run_drift_check(jobs)
    elif cmd == "drift-sign":
        run_drift_sign()
    else:
        raise SystemExit(__doc__)
