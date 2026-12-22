"""Topic 18's P6: does the largest singular value end just under 2/(1+2 theta) when theta changes?

    python experiments/t18_edge.py      -> results/t18-edge.csv (.csv.gz)

The seven duels from scratch, theta = 1 and 0.5, 300,000 passes, one copy. h_max is the closed form's at the end: its
equilibrium, support and sums. Also the slowest mode's rate, and the condition kappa = h_max / h_min.
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402

PASSES = 300_000


def main():
    M.t03.lower_priority()
    rows = []
    for g in M.SEVEN:
        eng = M.engine(g)
        for th in (1.0, 0.5):
            t0 = time.process_time()
            r = M.Run(eng, th)
            kept = {}
            last, change = None, 0
            while r.t < PASSES:
                r.step()
                if r.t in (1000, 10_000, 100_000, PASSES):
                    kept[r.t] = ([a.copy() for a in r.R], [a.copy() for a in r.m])
                now = [s > 1e-9 for s in r.sigma()] if r.t % 10 == 0 else last
                if last is not None and any(not np.array_equal(a, b) for a, b in zip(now, last)):
                    change = r.t
                last = now
            F = M.fixed_point(eng, *kept[PASSES], th)
            h = F.svd()
            row = {"game": g, "copy": "1", "theta": th, "threshold": 2 / (1 + 2 * th), "passes": PASSES, "nc": r.nash_conv(), "support_last_change": change,
                   "h_max": h[0], "h_min": h[-1], "over_threshold": h[0] * (1 + 2 * th) / 2, "kappa": h[0] / h[-1], "rate_slowest": M.decades(M.log_modulus(h[-1], th))}
            for t, (R, m) in kept.items():
                row[f"h_max_{t}"] = M.Local(eng, F.on, F.s, M.sums(eng, R, m, (th, th)), th).svd()[0]
            row["seconds"] = time.process_time() - t0
            rows.append(row)
            print({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) and k != "nc" else v) for k, v in row.items()}, flush=True)
    Q.write("t18-edge", rows)


if __name__ == "__main__":
    main()
