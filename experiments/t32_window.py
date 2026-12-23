"""Topic 32: runs that test the dial's formula (analysis/t32_theory.py), predictions written beforehand

    python experiments/t32_window.py window   -> results/t32-window.csv: d = 0.0003, the other share from 0.03 to 0.97, prediction
          scales 0 to 1, both families, copies 1 to 3, 100,000 iterations
    python experiments/t32_window.py hold     -> results/t32-hold.csv: d = 0.001, both sums held from iteration 100 on (/sumat) at
          rho x P with three splits between the players, 100,000 iterations, copies 1 to 3
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("JOBS", "6")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "analysis")]
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rep_shift  # noqa: E402
import t32_common as C  # noqa: E402
import t32_runs as R  # noqa: E402
import t32_theory as Th  # noqa: E402


def share(fam, o, d):
    return (d, o) if fam == "x" else (o, d)


def window():
    d, tasks = 0.0003, []
    for fam in ("x", "y"):
        games = []
        for o in Th.OTHERS:
            p = f"trees/win_{fam}_{o}.tree"
            C.save(C.HOME / p, f"{fam}{o}", [[1]], [[C.square(*share(fam, o, d))]])
            games += [(p, k) for k in (1, 2, 3)]
        tasks += [(fam, th, games[i::4], i) for th in Th.THETAS for i in range(4)]
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        out = pd.concat(pool.map(lambda t: R.one(f"win_{t[0]}_{t[1]}_{t[3]}", t[2], [f"pdcfr+/guess:cur:1:{t[1]:g}"], 100_000).assign(family=t[0], th=t[1]), tasks))
    out["other"] = out.game.str.extract(r"win_._([\d.]+)\.tree")[0].astype(float)
    out["copy"] = ((out.game.str.extract(r"scale:(.*)$")[0].astype(float) - 1) * 1e10).round().astype(int)
    out.sort_values(["family", "th", "other", "copy"])[["family", "th", "other", "copy", "best", "last", "end_best"]].to_csv(C.ROOT / "results" / "t32-window.csv", index=False)


def hold():
    d, todo = 0.001, []
    for fam in ("x", "y"):
        for o in (0.4, 0.6):
            x, y = share(fam, o, d)
            raw = np.array([[1 - x - y, -y], [-x, 0.0]])
            p = f"trees/hold_{fam}_{o}.tree"
            C.save(C.HOME / p, f"{fam}{o}", [[1]], [[C.unit(raw)]])
            for th in (0.5, 1.0):
                P = (1 + 2 * th) ** 2 * (o * o + (1 - o) ** 2) / 4 / np.ptp(raw) ** 2
                todo += [(fam, o, th, rho, split, p, P) for rho in (0.5, 0.8, 0.95, 1.05, 1.2, 2.0) for split in (0.25, 1.0, 4.0)]

    def one(t):
        fam, o, th, rho, split, p, P = t
        s1 = np.sqrt(rho * P * split)
        tag = f"hold_{fam}_{o}_{th}_{rho}_{split}"
        sig, raw = C.HOME / "raw" / f"{tag}.tsv", C.HOME / "raw" / f"{tag}.csv"
        names = [f"file:{p}+scale:{1 + k * 1e-10:.10f}" for k in (1, 2, 3)]
        sig.write_text("".join(f"{g}\t{i}\t{v!r}\n" for g in names for i, v in enumerate((float(s1), float(rho * P / s1)))))
        raw.unlink(missing_ok=True)
        r = subprocess.run([C.LAB, "run", "--jobs", "1", "--games", ",".join(names), "--algos", f"pdcfr+/guess:cur:1:{th:g}/sumat:100", "--est", "full", "--steps", "100000",
                            "--at", ",".join(map(str, C.grid(100_000))), "--stop", str(C.TOL), "--pace-signal", str(sig), "--out", str(raw)], capture_output=True, text=True, cwd=C.HOME, creationflags=C.LOW)
        if r.returncode:
            raise RuntimeError(r.stderr[-500:])
        s = R.summary(pd.read_csv(raw))
        raw.unlink()
        return s.assign(family=fam, other=o, th=th, rho=rho, split=split)
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        out = pd.concat(pool.map(one, todo))
    out["copy"] = ((out.game.str.extract(r"scale:(.*)$")[0].astype(float) - 1) * 1e10).round().astype(int)
    out[["family", "other", "th", "rho", "split", "copy", "best", "last", "end_best"]].to_csv(C.ROOT / "results" / "t32-hold.csv", index=False)


if __name__ == "__main__":
    {"window": window, "hold": hold}[sys.argv[1]]()
