"""Topic 91, step 1: how long the full linear program takes to an error of 1e-6 WITHOUT crossover            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t91_lp.py tests                    small games: crossover on and off, both players' strategies, the scorer against topic 03's -> t91/tests.json
    python experiments/t91_lp.py game NAME                builds the payoff table once and keeps it (t91/games), so that a solve's memory is its own
    python experiments/t91_lp.py off NAME TOL [SECONDS]   one solve by interior point, crossover off, all three tolerances at TOL -> a line in t91/solves.jsonl
    python experiments/t91_lp.py stored NAME ipm|simplex [SECONDS]      topic 22's own code as it is (tolerance 1e-10, crossover on), for today's clock
    python experiments/t91_lp.py show

Plan: research_topics_13/91-where-the-linear-program-stops.md in claude-scratch, amendment 1. The program is topic 22's (t22_solve.restricted_lp on the full set), built by the same steps; `tests` compares the two matrices.
One solve a process, one thread. The error is measured, whatever status the solver gives: player 1's weights are the primal's columns, player 2's the duals of its rows; negative entries go to 0, each infoset is
normalised, an infoset whose weights are all 0 gets even play, and NashConv over the payoff range is taken in the full game (t22_solve.Game.nash_conv). SECONDS: what the solve may take by our guess, for the budget.
The machine part is t71_core.py's: idle priority, logical processor 22, the exclusive lock on lock22, t91/STOP looked for before each piece, core-seconds in t91/cpu.jsonl. A job object keeps every process under 16 GB.
"""

import ctypes
import json
import pickle
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import t71_core as M

MOST = 500                                                                  # core-seconds in all
M.BUDGET["t91"] = MOST
M.use("t91")
assert M.LOCK.name == "lock22" and M.CORE == 22

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import t22_solve as T  # noqa: E402

T.BELOW_NORMAL = M.IDLE                                                     # topic 22 started the lab's program at a higher priority; here it is idle, too
hc = T.hc
LIMIT, GB16 = 200.0, 16 << 30
TMP = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t91"
NAMES = ("leduc", "leduc:ranks=5", "leduc:ranks=20", "leduc:ranks=30", "liars-dice:sides=6:dice=1-1")      # all used before


# ---------------------------------------------------------------- memory


class Extended(ctypes.Structure):
    _fields_ = [("times", ctypes.c_longlong * 2), ("flags", ctypes.c_uint32), ("sets", ctypes.c_size_t * 2), ("active", ctypes.c_uint32), ("affinity", ctypes.c_size_t),
                ("priority", ctypes.c_uint32), ("scheduling", ctypes.c_uint32), ("io", ctypes.c_ulonglong * 6), ("process", ctypes.c_size_t), ("job", ctypes.c_size_t), ("peak", ctypes.c_size_t * 2)]


def cap():
    """No process of ours may commit more than 16 GB: an allocation beyond that fails"""
    x, k = Extended(), M.JOB.k
    x.flags, x.process = 0x100, GB16
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    assert k.SetInformationJobObject(M.JOB.job, 9, ctypes.byref(x), ctypes.sizeof(x)), ctypes.get_last_error()


class Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "page", "page_peak")]


def memory():
    """This process's working set in GB: the largest so far, now"""
    k, x = ctypes.WinDLL("kernel32", use_last_error=True), Counters()
    x.cb = ctypes.sizeof(x)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(x), x.cb)
    return x.peak / 2**30, x.now / 2**30


# ---------------------------------------------------------------- the program


def build(game):
    """Topic 22's full program, by the steps of t22_solve.restricted_lp with every sequence allowed -> the solver's model, and what is needed to read its solution"""
    kept = T.live(game, T.full_set(game))
    (a0, i0), (a1, i1) = kept
    sd0, sd1 = game.side
    s0, s1 = np.flatnonzero(a0), np.flatnonzero(a1)
    k0, k1 = np.flatnonzero(i0), np.flatnonzero(i1)
    n0, n1, m0, m1 = len(s0), len(s1), len(k0), len(k1)
    cs0, cs1 = np.full(sd0.n, -1), np.full(sd1.n, -1)
    cs0[s0], cs1[s1] = np.arange(n0), np.arange(n1)
    ck0, ck1 = np.full(sd0.m, -1), np.full(sd1.m, -1)
    ck0[k0], ck1[k1] = np.arange(m0), np.arange(m1)
    E = sp.coo_matrix((np.concatenate([[1.0], np.ones(n0 - 1), -np.ones(m0)]),
                       (np.concatenate([[0], 1 + ck0[sd0.seq_inf[s0[1:]]], 1 + np.arange(m0)]),
                        np.concatenate([[0], np.arange(1, n0), cs0[sd0.parent[k0]]]))), shape=(1 + m0, n0))
    FT = sp.coo_matrix((np.concatenate([[1.0], np.ones(n1 - 1), -np.ones(m1)]),
                        (np.concatenate([[0], np.arange(1, n1), cs1[sd1.parent[k1]]]),
                         np.concatenate([[0], 1 + ck1[sd1.seq_inf[s1[1:]]], 1 + np.arange(m1)]))), shape=(n1, 1 + m1))
    B = game.A[s0][:, s1].tocsr()
    B.eliminate_zeros()
    f = T.SCALE / (np.abs(B.data).max() if B.nnz else 1.0)
    W = sp.vstack([sp.hstack([E, sp.csr_matrix((1 + m0, 1 + m1))]), sp.hstack([-(B.T * f), FT])]).tocsc()
    W.sort_indices()
    nrow, ncol = W.shape
    inf = hc.kHighsInf
    lp = hc.HighsLp()
    lp.num_col_, lp.num_row_ = ncol, nrow
    cost = np.zeros(ncol)
    cost[n0] = -1.0
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, np.concatenate([np.zeros(n0), np.full(1 + m1, -inf)]), np.full(ncol, inf)
    lp.row_lower_, lp.row_upper_ = np.concatenate([[1.0], np.zeros(m0), np.full(n1, -inf)]), np.concatenate([[1.0], np.zeros(m0 + n1)])
    a = lp.a_matrix_
    a.format_, a.num_col_, a.num_row_ = hc.MatrixFormat.kColwise, ncol, nrow
    a.start_, a.index_, a.value_ = W.indptr.astype(np.int32), W.indices.astype(np.int32), W.data
    return lp, dict(s0=s0, s1=s1, n0=n0, m0=m0, f=f, W=W)


def solve(game, tol, crossover="off", log=None, method="ipm"):
    """One solve -> both players' raw weights per sequence (or None) and a record. Core-seconds are this process's, all its threads"""
    c0, w0 = time.process_time(), time.perf_counter()
    lp, at = build(game)
    h = hc._Highs()
    options = dict(threads=1, parallel="off", small_matrix_value=1e-12, solver=method, run_crossover=crossover, ipm_optimality_tolerance=tol,
                   primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol, time_limit=LIMIT, log_to_console=False, output_flag=log is not None)
    if log:
        options["log_file"] = str(log)
    for k, v in options.items():
        assert h.setOptionValue(k, v) == hc.HighsStatus.kOk and h.getOptionValue(k)[1] == v, (k, v)
    h.passModel(lp)
    c1, w1 = time.process_time(), time.perf_counter()
    h.run()
    c2, w2 = time.process_time(), time.perf_counter()
    i, s = h.getInfo(), h.getSolution()
    rec = dict(game=game.name, method=method, crossover=crossover, tol=tol, rows=lp.num_row_, cols=lp.num_col_, nnz=int(at["W"].nnz), build_cpu=c1 - c0, build_wall=w1 - w0, solver_cpu=c2 - c1, solver_wall=w2 - w1,
               status=h.modelStatusToString(h.getModelStatus()), ipm_steps=int(i.ipm_iteration_count), crossover_steps=int(i.crossover_iteration_count), simplex_steps=int(i.simplex_iteration_count),
               primal_valid=bool(s.value_valid), dual_valid=bool(s.dual_valid))
    if not (s.value_valid and s.dual_valid):
        return None, rec
    z, y = np.array(s.col_value), -np.array(s.row_dual)
    raw = [np.zeros(sd.n) for sd in game.side]
    raw[0][at["s0"]], raw[1][at["s1"]] = z[:at["n0"]], y[1 + at["m0"]:]
    rec["value"] = float(z[at["n0"]] / at["f"] / game.range)
    return raw, rec


def plans_of(game, raw):
    """The two strategies as plans, and what was done to get them"""
    plans, rec = [], dict(clipped_max=0.0, clipped_sum=0.0, clipped_n=0, zero_infosets=0, zero_reached=0, moved=0.0)
    for sd, v in zip(game.side, raw):
        w = np.maximum(v, 0.0)
        total = np.add.reduceat(w[1:], sd.start - 1)
        x = sd.plan(sd.behaviour(w, sd.uniform()))
        rec["clipped_max"] = max(rec["clipped_max"], float(-min(v.min(), 0.0)))
        rec["clipped_sum"] += float((w - v).sum())
        rec["clipped_n"] += int((v < 0).sum())
        rec["zero_infosets"] += int((total <= 0).sum())
        rec["zero_reached"] += int(((total <= 0) & (x[sd.parent] > 1e-9)).sum())      # places the plan does reach although the program gave them nothing
        rec["moved"] = max(rec["moved"], float(np.abs(x - v).max()))
        plans.append(x)
    return plans, rec


def score(game, raw, rec):
    c = time.process_time()
    if raw is None:
        return None, rec | dict(error=None)
    plans, more = plans_of(game, raw)
    error = float(game.nash_conv(plans))
    return plans, rec | more | dict(error=error, score_cpu=time.process_time() - c)


# ---------------------------------------------------------------- the commands


def game_file(name):
    return M.HOME / "games" / f"{M.file_of(name)}.pkl"


def load(name):
    with open(game_file(name), "rb") as f:
        return pickle.load(f)


def make_game(name):
    assert name in NAMES
    if game_file(name).exists():
        return load(name)
    tempfile.tempdir = TMP
    with M.lock(60 if "30" in name else 20):
        before = M.JOB.seconds()
        g = T.Game(name)
        took = M.JOB.seconds() - before
        game_file(name).parent.mkdir(parents=True, exist_ok=True)
        tmp = game_file(name).with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(g, f, protocol=5)
        tmp.replace(game_file(name))
    append(dict(kind="game", game=name, cpu=took, own_cpu=g.seconds, sequences=g.sequences(), payoff_nnz=int(g.A.nnz), terminals=int(g.terminals), range=g.range, peak_gb=memory()[0]))
    return g


def append(rec):
    rec = dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), **rec)
    with open(M.HOME / "solves.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def records():
    f = M.HOME / "solves.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def off(name, tol, seconds=30.0):
    g = load(name)
    n = sum(r["kind"] == "off" and r["game"] == name and r["tol"] == tol for r in records())
    (M.HOME / "logs").mkdir(exist_ok=True)
    before = memory()[0]
    with M.lock(seconds):
        raw, rec = solve(g, tol, log=M.HOME / "logs" / f"{M.file_of(name)}-{tol:g}-{n + 1}.txt")
        peak = memory()[0]
        _, rec = score(g, raw, rec)
    append(dict(kind="off", run=n + 1, **rec, peak_gb=peak, before_gb=before))


def stored(name, method, seconds=30.0):
    """Topic 22's function itself, crossover on, its own tolerances and its refinement; the strategies completed and scored as there"""
    g = load(name)
    on = T.full_set(g)
    with M.lock(seconds):
        c = time.process_time()
        try:
            weights, kept, rec = T.restricted_lp(g, on, method, LIMIT)
        except T.LPFailed as e:
            append(dict(kind="stored", game=name, **e.args[0], error=None, cpu=time.process_time() - c, peak_gb=memory()[0]))
            return
        cpu, peak = time.process_time() - c, memory()[0]
        error = float(g.nash_conv(T.complete(g, on, weights, kept, T.first_fill(g), "first")))
    append(dict(kind="stored", game=name, **rec, cpu=cpu, error=error, peak_gb=peak))


def captured(g):
    """The matrix topic 22's own code hands to the solver: its solver object is replaced by one that keeps the model and stops"""
    kept = {}

    class Stop(Exception):
        pass

    class Fake:
        def setOptionValue(self, *_):
            pass

        def passModel(self, lp):
            kept["lp"] = lp
            raise Stop

    real, T.hc = T.hc, type("hc", (), dict(_Highs=Fake, HighsLp=hc.HighsLp, kHighsInf=hc.kHighsInf, MatrixFormat=hc.MatrixFormat))
    try:
        T.restricted_lp(g, T.full_set(g), "ipm")
    except Stop:
        pass
    finally:
        T.hc = real
    return kept["lp"]


def tests():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t18_map", M.ROOT / "experiments" / "t18_map.py")
    t18 = importlib.util.module_from_spec(spec)
    sys.modules["t18_map"] = t18
    spec.loader.exec_module(t18)
    t03 = t18.t03
    out = []

    def say(what, ok, text):
        out.append(dict(what=what, ok=bool(ok), text=text))
        print(("ok   " if ok else "FAIL ") + what + ": " + text, flush=True)

    for name in ("leduc", "leduc:ranks=5"):
        g = make_game(name)
        with M.lock(15):
            ours, theirs = build(g)[0], captured(g)
            same = all(np.array_equal(np.array(getattr(ours, k)), np.array(getattr(theirs, k))) for k in ("col_cost_", "col_lower_", "col_upper_", "row_lower_", "row_upper_"))
            same &= all(np.array_equal(np.array(getattr(ours.a_matrix_, k)), np.array(getattr(theirs.a_matrix_, k))) for k in ("start_", "index_", "value_"))
            say(f"{name} program", same, f"{ours.num_row_} rows, {ours.num_col_} columns, equal to topic 22's entry by entry: {same}")
            w, kept, rec = T.restricted_lp(g, T.full_set(g), "ipm")
            exact, value = g.nash_conv(T.complete(g, T.full_set(g), w, kept, T.first_fill(g), "first")), rec["value"]
            say(f"{name} topic 22's code", exact < 1e-15, f"error {exact:.1e}, value {value:+.15f}")
            _, r = score(g, *solve(g, 1e-10, "on"))
            say(f"{name} ours, crossover on, no refinement", r["error"] < 1e-12 and r["status"] == "Optimal", f"error {r['error']:.1e}, value off by {abs(r['value'] - value):.1e}, {r['ipm_steps']} + {r['crossover_steps']} + {r['simplex_steps']} steps, clipped {r['clipped_max']:.1e}")
            old = t03.build(name, t03.export(name))
            eng = t03.Engine(old)
            for tol in (1e-4, 1e-6, 1e-8):
                plans, r = score(g, *solve(g, tol))
                xs = []
                for p in (0, 1):
                    sd, o = g.side[p], np.zeros(g.side[p].n)
                    for key, s in old.sf.seqs[p].items():
                        o[s] = 1.0 if key is None else plans[p][sd.start[sd.where[key[0]]] + key[1]]
                    xs.append(eng.to_internal(p, o))
                other = eng.nash_conv(xs) / eng.range
                each = [g.side[p].values(g.gradient(p, plans[1 - p]))[0][0] / g.range for p in (0, 1)]      # what a best response earns against each strategy alone
                gaps = [each[0] - value, each[1] + value]                                                    # against player 2's strategy, against player 1's: both must be small by themselves
                even = g.nash_conv([plans[0], g.side[1].plan(g.side[1].uniform())])
                ok = abs(other - r["error"]) < 1e-13 and abs(sum(gaps) - r["error"]) < 1e-13 and min(gaps) > -1e-13 and r["crossover_steps"] == r["simplex_steps"] == 0 and (tol > 1e-8 or r["error"] < 1e-6) and even > 1e-3
                say(f"{name} crossover off, {tol:g}", ok, f"error {r['error']:.2e} (topic 03's scorer {other:.2e}), player 2's part {gaps[0]:.1e}, player 1's {gaps[1]:.1e}, status {r['status']}, {r['ipm_steps']} steps, "
                    f"clipped {r['clipped_max']:.1e}, places without weight {r['zero_infosets']}, value off by {abs(r['value'] - value):.1e}; player 2 at even play instead: {even:.1e}")
    M.write(M.HOME / "tests.json", json.dumps(out, indent=1))
    print("tests: " + ("all hold" if all(x["ok"] for x in out) else "FAIL"))
    return all(x["ok"] for x in out)


def show():
    for r in records():
        if r["kind"] == "game":
            print(f"{r['game']}: the table {r['cpu']:.1f} core-seconds, {r['terminals']} endings, {r['payoff_nnz']} entries, peak {r['peak_gb']:.2f} GB")
        elif r["kind"] == "off":
            print(f"{r['game']} off {r['tol']:g} #{r['run']}: build {r['build_cpu']:.2f} solver {r['solver_cpu']:.2f} (wall {r['solver_wall']:.2f}) error {r['error'] if r['error'] is None else format(r['error'], '.2e')} {r['status']} {r['ipm_steps']} steps "
                  f"clipped {r.get('clipped_max', 0):.1e} x{r.get('clipped_n')} zero {r.get('zero_infosets')}/{r.get('zero_reached')} moved {r.get('moved', 0):.1e} peak {r['peak_gb']:.2f} GB")
        else:
            print(f"{r['game']} stored {r['method']}: {r['cpu']:.2f} core-seconds, build {r['build_s']:.2f} solver {r['solver_s']:.2f} error {r['error']} {r['status']} peak {r['peak_gb']:.2f} GB")
    print(f"{M.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(tests=(tests, ()), game=(make_game, (str,)), off=(off, (str, float, float)), stored=(stored, (str, str, float)), show=(show, ()))
    if len(sys.argv) < 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    if sys.argv[1] == "show":
        sys.exit(show())
    M.HOME.mkdir(exist_ok=True)
    M.begin(" ".join(sys.argv[1:]))
    cap()
    do, kinds = calls[sys.argv[1]]
    good = do(*(k(v) for k, v in zip(kinds, sys.argv[2:])))
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} of {MOST} core-seconds", flush=True)
    sys.exit(good is False)
