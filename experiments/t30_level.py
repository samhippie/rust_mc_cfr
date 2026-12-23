"""Topic 30, after step 4 (post hoc): the same held sums at a ladder of common levels, that is of h_max

    python experiments/t30_level.py [JOBS]     -> parts on F:, results/t30-level.csv

The own and the best relative sums of t30_hold.py's main runs (start 5,000, checks a factor 1.5 apart, from
results/t30-hold-sums.csv.gz), held at h_max 0.4 to 1.8, with the same cap as there; and, on
copy 1, the 0.60 runs again without /extrapolate. mark_*: the last iterate's NashConv and the share of
held infosets with prediction weight 0, medians over the kept states.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t30_hold as H  # noqa: E402
from t30_hold import M, Q, U, t03  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHEAP = ["leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "duel:seed=56"]          # both arms, two copies
GAMES = CHEAP + ["signal:seed=34", "signal:seed=890+skew:1:891", "duel:seed=68"]    # the best sums, one copy
LEVELS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
START = 5000
OUT = U.SCRATCH / "level"


def tasks():
    kw = {"dtype": {"copy": str, "growth": str}}
    s, h = pd.read_csv(M.RESULTS / "t30-hold-sums.csv.gz", **kw), pd.read_csv(M.RESULTS / "t30-hold.csv.gz", **kw)
    s, h = (x[(x.start == START) & (x.growth == "1.5")] for x in (s, h))
    out = []
    for g in GAMES:
        for k in [k for k in U.COPIES if ((h.game == g) & (h["copy"] == k)).any()][:2 if g in CHEAP else 1]:
            a, b = s[(s.game == g) & (s["copy"] == k)], h[(h.game == g) & (h["copy"] == k) & (h.arm == "own")].iloc[0]
            for arm in ("own", "best") if g in CHEAP else ("best",):
                for level in LEVELS:
                    out.append((g, k, arm, level, int(b["cap"]), {int(i): float(np.exp(v) * b.h_max_set / level) for i, v in zip(a.infoset, a[f"log_{arm}"])}, True))
                if k == "1":
                    out.append((g, k, arm, 0.6, int(b["cap"]), {int(i): float(np.exp(v) * b.h_max_set / 0.6) for i, v in zip(a.infoset, a[f"log_{arm}"])}, False))
    return out


def one(args):
    g, k, arm, level, cap, sums, jump = args
    out = OUT / f"{t03.safe(g)}__{k}__{arm}__{level}{'' if jump else 'x'}"
    done = out.parent / f"{out.name}.pkl"
    if done.exists():
        return args
    U.run(out, g, k, f"pdcfr+/sumat:{START}/gainp:10:0.6{U.TAIL if jump else U.TAIL.replace('/extrapolate:10:10', '')}", START, START + cap, 1e-13, [START + a for a in H.AFTER if a < cap], 1, sums)
    n, _, rng, seconds = (float(v) for v in Path(f"{out}.info").read_text().split())
    c = pd.read_csv(f"{out}.csv")
    best, last = c[["nash_conv", "nash_conv_last"]].min(axis=1) / rng, c.nash_conv_last / rng
    ok = c.iteration[best <= 1e-12]
    v = np.fromfile(f"{out}.bin", dtype="<f8")
    st = pd.read_csv(f"{out}.states")
    slots = int(Path(f"{out}.info").read_text().split()[1])
    n = int(n)
    scale = v[:-2 * slots].reshape(len(st), 3 * n + 2 * slots)[:, :n][:, sorted(sums)]
    Q.save(done, {"game": g, "copy": k, "arm": arm, "level": level, "extrapolate": jump, "cap": cap, "passes": float(ok.iloc[0]) - START if len(ok) else np.nan, "nc_end": best.iloc[-1], "nc_last_median": last.median(), "nc_last_max": last.max(),
                  "theta_zero": float(np.median((scale == 0).mean(axis=1))), "restarts_after": int(c.restarts.iloc[-1] - c.restarts.iloc[0]), "seconds": seconds})
    for e in H.SUFFIXES:
        Path(f"{out}{e}").unlink(missing_ok=True)
    return args


if __name__ == "__main__":
    t03.lower_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    Q.pooled(one, tasks(), int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    import pickle
    Q.write("t30-level", [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("*.pkl"))], "%.7g")
