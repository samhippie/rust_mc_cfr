"""Topic 07 follow-up 4: opponent coupling weighted by where the error is

    python experiments/f07_errweight.py measure [JOBS]   per game, O weighted by reach (t07's) and by
                                                         each infoset's share of the best-response gain,
                                                         both at CFR's 100-iteration average
    python experiments/f07_errweight.py runs [JOBS]      P1's two rules (plus, pcfr+) again on the 192 at
                                                         1,000 iterations with the fixed binary: the
                                                         unscaled game and a copy scaled by 1.0000000001

The measure (fixed before any outcome was read). At CFR's 100-iteration average sigma (t07's
`cfr_average`), per player p and infoset I, O_I is t07's opponent coupling (`coupling`, same eps,
draws and seed). The infoset's share of the best-response gain is the performance-difference
term

    delta_I = pi_p^sigma(I) * (max_a Q*(I, a) - sum_a sigma(a|I) Q*(I, a)),

Q*(I, a) the counterfactual value of a with a best response below it (chance and opponent reach
included). delta_I >= 0, and summed over both players' infosets it is the profile's NashConv
(checked per game: column `delta_check`). The error-weighted O is sum delta_I O_I / sum delta_I
over the infosets t07 used (reach rho_I > 1e-9); t07's reach-weighted O is recomputed alongside
as a check against results/t07-coupling.csv.

Writes results/f07-errweight.csv and results/f07-p1-runs.csv.
"""

import importlib.util
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("t07_driver", ROOT / "experiments" / "t07_coupling.py")
t07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t07)

RESULTS = ROOT / "results"
BELOW_NORMAL = 0x00004000


def lower_priority():
    """t07's, through a name the pool's children can import"""
    t07.lower_priority()


def br_gaps(px, sigma, g):
    """Per internal infoset: max_a Q*(I, a) - sum_a sigma(a|I) Q*(I, a), with a best response
    below (counterfactual units); and the best-response value"""
    u = g.copy()
    gap = np.zeros(len(px.lens))
    for k0, k1, s0, s1, off, par in reversed(px.levels):
        seg = u[s0:s1]
        vmax = np.maximum.reduceat(seg, off)
        vsig = np.add.reduceat(sigma[s0:s1] * seg, off)
        gap[k0:k1] = vmax - vsig
        u += np.bincount(par, weights=vmax, minlength=px.n)
    return gap, u[0]


def measure_one(name):
    t07.lower_priority()
    t0 = time.time()
    try:
        g = t07.Game7(name)
        sig = t07.cfr_average(g, 100)
        cp = t07.coupling(g, sig)
        plans = [g.px[p].plan(sig[p]) for p in (0, 1)]
        nc = g.eng.nash_conv(plans)
        rows_rho, rows_del, rows_O, rows_S = [], [], [], []
        dsum = 0.0
        for p in (0, 1):
            o = 1 - p
            gap, _ = br_gaps(g.px[p], sig[p], g.eng.gradient(p, plans[o]))
            delta = plans[p][g.px[p].parent] * gap
            dsum += float(delta.sum())
            rho = cp[p]["pi"] * cp[p]["w"]
            m = rho > t07.REACHED
            rows_rho.append(rho[m])
            rows_del.append(delta[m])
            rows_O.append(cp[p]["O"][m])
            rows_S.append(cp[p]["S"][m])
        rho, delta, O, S = (np.concatenate(v) for v in (rows_rho, rows_del, rows_O, rows_S))
        delta = np.maximum(delta, 0.0)  # rounding below 0
        row = {"game": name, "nash_conv_cfr100": nc / g.range, "delta_check": dsum / nc if nc > 0 else np.nan,
               "O_reach": float((rho * O).sum() / rho.sum()), "S_reach": float((rho * S).sum() / rho.sum())}
        D = delta.sum()
        row["O_err"] = float((delta * O).sum() / D) if D > 0 else np.nan
        row["S_err"] = float((delta * S).sum() / D) if D > 0 else np.nan
        row["delta_in_set"] = D / dsum if dsum > 0 else np.nan
        # how concentrated the error is: the share of infosets carrying half the gain
        srt = np.sort(delta)[::-1]
        row["half_gain_infosets"] = int(np.searchsorted(np.cumsum(srt), 0.5 * D) + 1) if D > 0 else 0
        row["infosets_used"] = int(len(delta))
        row["seconds"] = time.time() - t0
        return row
    except Exception as exc:  # noqa: BLE001
        return {"game": name, "error": repr(exc)}


def measure(jobs):
    games = t07.mixed_games()
    rows = []
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(measure_one, games), 1):
            rows.append(row)
            print(f"  {k}/{len(games)} {row['game']} {row.get('seconds', row.get('error'))}", flush=True)
    pd.DataFrame(rows).sort_values("game").to_csv(RESULTS / "f07-errweight.csv", index=False)


def runs(jobs):
    """plus and pcfr+ at 1,000 full-pass iterations, fixed binary, precise scoring (the default):
    the game as is, and scaled by 1.0000000001 (a rounding copy)"""
    games = t07.mixed_games()
    out = RESULTS / "f07-p1-runs.csv"
    for suffix in ("", "+scale:1.0000000001"):
        names = [g + suffix for g in games]
        for start in range(0, len(names), 48):
            subprocess.run([t07.LAB, "run", "--games", ",".join(names[start:start + 48]), "--algos", "plus,pcfr+", "--est", "full",
                            "--steps", "1000", "--points", "4", "--jobs", str(jobs), "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
            print(f"  {suffix or 'unscaled'}: {min(start + 48, len(names))} of {len(names)}", flush=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t07.lower_priority()
    if part == "measure":
        measure(jobs)
    elif part == "runs":
        runs(jobs)
    else:
        sys.exit(__doc__)
    print("done", flush=True)
