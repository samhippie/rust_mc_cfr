"""Topic 30: the binary with /sumat and /pacefrom gives every existing rule's output byte for byte, and t30_run is `lab run`

    python experiments/t30_defaults.py      -> results/t30-defaults.txt

Topic 19's comparison (experiments/t19_defaults.py: 5 games x 10 rules, two sampled estimators, `lab cycle`), between topic 19's
pinned binary and the new one, plus a run with --events and --sums; then examples/t30_run.rs against the new binary's `lab run`
(NashConv at the same iterations) and against topic 19's state dump.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t19_defaults as D  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = HERE.parent
OLD = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t19/bin/lab-b5ac33b+t19.exe"
STATE = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t19/bin/t19_state-b5ac33b+t19.exe"
NEW = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t30/bin/lab-e1bc91c+t30.exe"
RUN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t30/bin/t30_run-e1bc91c+t30.exe"
RULES = D.RULES + ["pdcfr+/gainp:10:0.6" + D.T, "plus", "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.1/extrapolate:10:10/sparse"]


def held():
    """Held sums from the committed file: t30_run against `lab run --pace-signal` at the same iterations"""
    kw = {"dtype": {"copy": str, "growth": str}}
    sums = pd.read_csv(ROOT / "results" / "t30-hold-sums.csv.gz", **kw)
    n = differ = 0
    with tempfile.TemporaryDirectory() as d:
        for g, start in (("leduc:cap=1", 5000), ("signal:seed=54", 2000), ("duel:seed=65", 2000)):
            a = sums[(sums.game == g) & (sums["copy"] == "1") & (sums.start == start) & (sums.growth == "1.5")]
            for arm in ("own", "best_low"):
                f, o, y = (str(Path(d) / x) for x in ("s.tsv", "x", "y.csv"))
                Path(f).write_text("".join(f"{g}\t{int(i)}\t{float(np.exp(v))!r}\n" for i, v in zip(a.infoset, a[f"log_{arm}"])))
                rule = f"pdcfr+/sumat:{start}/gainp:10:0.6{D.T}"
                subprocess.run([RUN, g, rule, str(start), str(start + 1500), "0", "-", "1", o, f], check=True, capture_output=True, creationflags=0x4000)
                c = pd.read_csv(o + ".csv", dtype=str).iloc[::10]
                at = (c.iteration.astype(int) + c.checks.astype(int)).tolist()
                Path(y).unlink(missing_ok=True)
                D.call(NEW, "run", "--games", g, "--algos", rule, "--est", "full", "--steps", str(at[-1]), "--at", ",".join(map(str, at)), "--pace-signal", f, "--jobs", "1", "--out", y)
                z = pd.read_csv(y, dtype=str).drop_duplicates("steps").set_index("steps")
                for (_, r), q in zip(c.iterrows(), at):
                    n += 1
                    differ += float(z.nash_conv[str(q)]) != float(r.nash_conv) or float(z.nash_conv_last[str(q)]) != float(r.nash_conv_last)
    return [f"t30_run against lab run --pace-signal with held sums, 3 games x 2 sets of sums: {int(differ)} of {n} common iterations differ"]


def main():
    out = [f"old {OLD}", f"new {NEW}"]
    with tempfile.TemporaryDirectory() as d:
        a, b = (D.curves(e, d, t, D.GAMES, RULES, 2000) for e, t in ((OLD, "old"), (NEW, "new")))
        out.append(f"lab run, {len(D.GAMES)} games x {len(RULES)} rules, 2,000 steps: {len(a)} rows, {'identical' if a.equals(b) else 'DIFFERENT'}")
        for est in ("es/predict", "os"):
            fs = []
            for e, t in ((OLD, "old"), (NEW, "new")):
                f = Path(d) / f"s{t}-{est[:2]}.csv"
                D.call(e, "run", "--games", "leduc,signal:seed=44", "--algos", "cfr,pdcfr+,dcfr", "--est", est, "--steps", "20000", "--jobs", "3", "--out", str(f))
                fs.append(pd.read_csv(f, dtype=str).drop(columns=["seconds"]).sort_values(["run_id", "steps"], kind="stable").reset_index(drop=True))
            out.append(f"lab run --est {est}, 2 games x 3 rules: {len(fs[0])} rows, {'identical' if fs[0].equals(fs[1]) else 'DIFFERENT'}")
        for e, t in ((OLD, "old"), (NEW, "new")):
            D.call(e, "cycle", "--games", "leduc,signal:seed=44", "--algos", ",".join(RULES[1:4]), "--steps", "500", "--window", "30", "--jobs", "3", "--out", str(Path(d) / f"c{t}.csv"))
        same = all((Path(d) / f"cold{s}").read_bytes() == (Path(d) / f"cnew{s}").read_bytes() for s in (".csv", ".infosets.csv"))
        out.append(f"lab cycle, 2 games x 3 rules: {'identical bytes' if same else 'DIFFERENT'}")
        logs = []
        for e, t in ((OLD, "old"), (NEW, "new")):
            f = [str(Path(d) / f"{x}{t}.csv") for x in ("e", "m", "r")]
            D.call(e, "run", "--games", "leduc", "--algos", RULES[3], "--est", "full", "--steps", "3000", "--jobs", "1", "--events", f[0], "--sums", f[1], "--out", f[2])
            logs.append([Path(x).read_bytes() for x in f[:2]])
        out.append(f"--events and --sums logs of UCF on leduc: {'identical bytes' if logs[0] == logs[1] else 'DIFFERENT'}")
        worst, n, wstate = 0.0, 0, 0.0
        for g in ("leduc", "duel:seed=9", "signal:seed=43"):
            for rule in (RULES[3], RULES[-3], "pdcfr+"):
                o = str(Path(d) / "x")
                subprocess.run([RUN, g, rule, "1000", "3000", "0", "2000", "3", o], check=True, capture_output=True, creationflags=0x4000)
                c = pd.read_csv(o + ".csv", dtype=str)
                at = c.iloc[::25]
                f = Path(d) / "y.csv"
                f.unlink(missing_ok=True)
                budget = (at.iteration.astype(int) + at.checks.astype(int)).tolist()
                D.call(NEW, "run", "--games", g, "--algos", rule, "--est", "full", "--steps", str(budget[-1]), "--at", ",".join(map(str, budget)), "--jobs", "1", "--out", str(f))
                y = pd.read_csv(f, dtype=str).drop_duplicates("steps").set_index("steps")
                for (_, r), q in zip(at.iterrows(), budget):
                    n += 1
                    bad = float(y.nash_conv[str(q)]) != float(r.nash_conv) or float(y.nash_conv_last[str(q)]) != float(r.nash_conv_last)
                    worst += bad
                # the state after iteration 3,000 against topic 19's dump of the old binary
                last = pd.read_csv(o + ".csv").iloc[-1]
                subprocess.run([STATE, g, rule, str(int(last.iteration + last.checks)), "1", o + "s"], check=True, capture_output=True, creationflags=0x4000)
                s = pd.read_csv(o + "s.csv").iloc[-1]
                N, M = int(s.infosets), int(s.slots)
                old = np.fromfile(o + "s.bin", dtype="<f8")[3 * M:]
                v = np.fromfile(o + ".bin", dtype="<f8")
                rec = 3 * N + 2 * M
                new = v[5 * rec:6 * rec]
                assert int(s["pass"]) == int(last.iteration) and len(v) == 6 * rec + 2 * M, (len(v), rec, M)
                wstate = max(wstate, np.abs(new[:N] - old[:N]).max(), np.abs(new[3 * N:] - old[N:]).max())
        out.append(f"t30_run against lab run, 3 games x 3 rules, NashConv of the answer and the last iterate at {n} common iterations: {int(worst)} differ")
        out.append(f"t30_run's state after iteration 3,000 against t19_state of the old binary: largest difference {wstate:.1e}")
    out += held()
    print("\n".join(out))
    (ROOT / "results" / "t30-defaults.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
