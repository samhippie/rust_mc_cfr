"""Topic 19, P4: three of the stalled games under R/sparse to 500,000

    python experiments/t19_p4.py run [JOBS]      -> states and parts on F:, then collect
    python experiments/t19_p4.py collect         -> results/t19-p4.csv, t19-p4-cycling.csv (.csv.gz)

One run per game and copy (examples/t19_state.rs), read at 13 budgets with the last 200 passes before each: NashConv of the answer
and of the last iterate, restarts, h_max at the midpoint (as t19_ladder.py), and at every infoset with a flickering action its sum S
(range units), so that S can be followed at the infoset that cycles last.
"""

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t19_ladder as D  # noqa: E402

import numpy as np  # noqa: E402

M, Q, t03 = D.M, D.Q, D.t03
GAMES = ["leduc+skew:2:883+drop:0.25:838", "signal:seed=63", "signal:seed=5"]
BUDGETS = [50_000, 70_000, 100_000, 125_000, 150_000, 200_000, 250_000, 300_000, 350_000, 400_000, 450_000, 499_000, 500_000]


def one(args):
    game, k = args
    out = D.prefix("p4", game, k, "1")
    D.solve(out, game, k, D.rule(1.0), BUDGETS, 200)
    part = Path(f"{out}.pkl")
    if part.exists():
        return args
    eng = M.engine(game, k)
    co = D.Coordinates(eng)
    rows, fl, sums = [], [], {}
    for b in BUDGETS:
        a, f = D.read(eng, co, out, b)
        rows.append({"game": game, "copy": k, **a, "seconds": float(Path(f"{out}.sec").read_text())})
        fl += [{"game": game, "copy": k, **x} for x in f]
        w = D.Window(out, co, b)
        sums[b] = [x / eng.range for x in ((w.sums(len(w) - 1)[p] + w.sums(len(w) - 2)[p]) / 2 for p in (0, 1))]
    at = [{int(i): j for j, i in enumerate(co.ids[p])} for p in (0, 1)]
    seen = sorted({(x["player"], x["infoset"]) for x in fl})
    cyc = {(x["budget"], x["player"], x["infoset"]) for x in fl}
    s = [{"game": game, "copy": k, "budget": b, "player": p, "infoset": i, "S": sums[b][p - 1][at[p - 1][i]], "flickers": (b, p, i) in cyc} for p, i in seen for b in BUDGETS]
    Q.save(part, (rows, fl, s))
    print(game, k, [f"{r['budget'] // 1000}k {min(r['nc_answer'], r['nc_last']):.0e} h {r['h_max']:.3f} fl {r['flickering']}" for r in rows], flush=True)
    return args


def collect():
    got = [pickle.load(open(f"{D.prefix('p4', g, k, '1')}.pkl", "rb")) for g in GAMES for k in D.COPIES if Path(f"{D.prefix('p4', g, k, '1')}.pkl").exists()]
    Q.write("t19-p4", [r for g in got for r in g[0]], "%.9g")
    Q.write("t19-p4-flicker", [r for g in got for r in g[1]], "%.6g")
    Q.write("t19-p4-cycling", [r for g in got for r in g[2]], "%.9g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        Q.pooled(one, [(g, k) for g in reversed(GAMES) for k in D.COPIES], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif what != "collect":
        raise SystemExit(__doc__)
    collect()
