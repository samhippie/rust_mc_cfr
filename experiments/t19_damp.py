"""Topic 19, P3 and P3a: half the prediction at the infosets that cycle, all of it elsewhere

    python experiments/t19_damp.py run [JOBS]    -> parts on F:
    python experiments/t19_damp.py collect       -> results/t19-damp.csv, t19-damp-sets.csv (.csv.gz)

R/sparse at scale 1 with /guessat: 0.5 at the infosets of a set, 1 elsewhere, from the first pass. Budgets: 50,000 for the four games
of the 69, 5,000 for the three of half B. The sets, read from the untouched run's window at that budget (t19_ladder.py):

fault    P3, "the infosets found in P1": alternating infosets in order of their fault on the last iterate (nearest equilibrium as
         the reference), as many as it takes for their joint swap to remove 90% of its NashConv
cycle1   P3a: every alternating infoset (t19_stall.py's rule: a support status that changes on half the passes, or a strategy that
         moves by more than 1e-6 with period 2 explaining 90% of its variance)
cycle2, cycle3   where cycle1 has not solved the game, the infosets that alternate in its run at the budget are added, and again
random1..5       as many infosets as cycle1, drawn from the played ones outside it and matched on reach (t19_stall.py)

Solved: the lower of the answer's and the last iterate's NashConv is at most 2e-13 of the range.
"""

import pickle
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t19_stall as T  # noqa: E402

import numpy as np  # noqa: E402

D, M, Q, W, t03 = T.D, T.M, T.Q, T.W, T.t03
SOLVED = 2e-13
PARTS = D.SCRATCH / "parts" / "damp"


def budget(game):
    return 5000 if game in D.HALF_B else 50000


def cycling(eng, co, w):
    alt = T.alternating(eng, T.series(eng, w))
    return sorted(int(co.ids[p][i]) for p in (0, 1) for i in np.flatnonzero(alt[p]["on"]))


def damped(game, k, name, infosets):
    out = D.prefix("damp", game, k, name)
    D.solve(out, game, k, "pdcfr+/guessat" + D.TAIL, [budget(game)], 200, signals={i: 0.5 for i in infosets})
    return out


def one(args):
    game, k = args
    PARTS.mkdir(parents=True, exist_ok=True)
    part = PARTS / f"{t03.safe(game)}__{k}.pkl"
    if part.exists():
        return args
    t0, b = time.time(), budget(game)
    eng = M.engine(game, k)
    co = D.Coordinates(eng)
    S = W.SeqForm.from_game(game if k == "1" else f"{game}+scale:{k}", D.LAB)
    w = D.Window(D.prefix("ladder", game, k, "1"), co, b)
    sets, rows, members = {}, [], []
    cyc = cycling(eng, co, w)
    last = S.normalise(w.last)
    ref = S.normalise(T.nearest(eng, co, last))
    nc = S.nash_conv(last)
    fault = S.single_swaps(last, ref)
    order = sorted(cyc, key=lambda i: -fault[i])
    mask = np.zeros(S.NI, bool)
    for i in order:
        mask[i] = True
        if S.group(last, ref, mask) >= 0.9 * nc:
            break
    sets["fault"] = sorted(np.flatnonzero(mask).tolist())
    sets["cycle1"] = cyc
    self_play, _, own = S.reaches(last)
    pool = np.flatnonzero(S.real & (own > 1e-9) & ~np.isin(np.arange(S.NI), cyc))
    rng = np.random.default_rng(zlib.crc32(f"damp|{game}|{k}".encode()))
    for i, take in enumerate(T.matched_sets(rng, self_play, pool, np.array(cyc), 5)):
        sets[f"random{i + 1}"] = sorted(take.tolist())

    def run(name):
        out = damped(game, k, name, sets[name])
        v = D.Window(out, co, b)
        best = min(v.row.nash_conv, v.row.nash_conv_last) / v.row.range
        now = cycling(eng, co, v)
        new = sorted(set(now) - set(sets[name]))
        rows.append({"game": game, "copy": k, "budget": b, "set": name, "infosets": len(sets[name]), "nc_answer": v.row.nash_conv / v.row.range,
                     "nc_last": v.row.nash_conv_last / v.row.range, "best": best, "solved": bool(best <= SOLVED), "cycling_after": len(now), "new_cycling": len(new),
                     "played": int((S.real & (own > 1e-9)).sum()), "mean_reach": float(self_play[sets[name]].mean()) if sets[name] else np.nan})
        members.extend({"game": game, "copy": k, "set": name, "infoset": i} for i in sets[name])
        return best <= SOLVED, new

    run("fault")
    for r in (1, 2, 3):
        ok, new = run(f"cycle{r}")
        if ok or not new:
            break
        if r < 3:
            sets[f"cycle{r + 1}"] = sorted(sets[f"cycle{r}"] + new)
    for i in range(5):
        run(f"random{i + 1}")
    rows[0]["seconds"] = time.time() - t0
    Q.save(part, (rows, members))
    print(game, k, {r["set"]: f"{r['infosets']}: {r['best']:.0e} (+{r['new_cycling']})" for r in rows}, f"[{time.time() - t0:.0f}s]", flush=True)
    return args


def collect():
    got = [pickle.load(open(PARTS / f"{t03.safe(g)}__{k}.pkl", "rb")) for g in D.SEVEN for k in D.COPIES if (PARTS / f"{t03.safe(g)}__{k}.pkl").exists()]
    Q.write("t19-damp", [r for g in got for r in g[0]], "%.6g")
    Q.write("t19-damp-sets", [r for g in got for r in g[1]])


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        Q.pooled(one, [(g, k) for k in D.COPIES for g in reversed(D.SEVEN)], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what != "collect":
        raise SystemExit(__doc__)
    collect()
