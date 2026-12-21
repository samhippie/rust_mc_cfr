"""Topic 14 follow-ups: existing rule strings behave exactly as before this round's Rust change

    python experiments/f14_defaults.py

Runs the same `lab run` (default precise scoring on both sides, --jobs 4, --events and --support)
with the binary built from f0e3a1a (lab-f0e3a1a-before.exe, md5 equal to topic 09's pinned
lab-f09.exe) and with this round's binary (lab-f14.exe: /pacefreeflip, /pacegrowoff, the gain's
:noguess flag with /apc's dR taken before a pace, /mi:...:rel), and compares the result CSVs
(every column but seconds), the events and the support logs line for line. Also `lab cycle`
under UCF on one game. Writes results/f14-defaults.txt.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/bin")
BINS = {"before": PIN / "lab-f0e3a1a-before.exe", "after": PIN / "lab-f14.exe"}
TMP = PIN / "defaults"
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
R = "pdcfr+" + T
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
RULES = ["pdcfr+", R, UNDO, f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}", UCF,
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5{T}",
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacesym{T}",
         f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/pacefreeh:0.001:20:g{T}",
         f"pdcfr+/gainp:10:0.6:mass/pace:0.1:undo{T}",
         "pcfr+/apc:5", "wpcfr+/apc:9", f"pdcfr+/apc:9{T}", "pcfr+/mi", "pcfr+/mi:local", "pcfr+/mi:10000", "pcfr+/ir",
         "pcfr+/guess:cur:1:0.3333333333"]
GAMES = ["duel:seed=51", "leduc:bets=2-2", "signal:seed=5", "liars-dice:sides=5:dice=1-1:wild=1", "kuhn", "leduc+scale:1.0000000001"]


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    lines = []
    files = {}
    for side, b in BINS.items():
        out, ev, sup = TMP / f"{side}.csv", TMP / f"{side}-events.csv", TMP / f"{side}-support.csv"
        for p in (out, ev, sup):
            if p.exists():
                p.unlink()
        subprocess.run([str(b), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", ",".join(RULES), "--est", "full",
                        "--steps", "5000", "--points", "4", "--out", str(out), "--events", str(ev), "--support", str(sup)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=0x4000)
        cyc = TMP / f"{side}-cycle.csv"
        subprocess.run([str(b), "cycle", "--games", "duel:seed=51", "--algos", UCF, "--steps", "3000", "--window", "20", "--jobs", "1",
                        "--out", str(cyc)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=0x4000)
        files[side] = (out, ev, sup, cyc, cyc.with_suffix(".infosets.csv"))
    a = pd.read_csv(files["before"][0]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    b = pd.read_csv(files["after"][0]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    same = a.equals(b)
    lines.append(f"lab run: {len(a)} rows ({a.run_id.nunique()} runs: {len(GAMES)} games x {len(RULES)} rules, 5,000 iterations); "
                 f"identical apart from seconds: {same}")
    ok = same
    for k, what in ((1, "events"), (2, "support"), (3, "cycle actions"), (4, "cycle infosets")):
        x = sorted(Path(files["before"][k]).read_text().splitlines())
        y = sorted(Path(files["after"][k]).read_text().splitlines())
        lines.append(f"{what}: {len(x)} lines; identical: {x == y}")
        ok &= x == y
    text = "\n".join(["Topic 14 follow-ups: defaults unchanged (experiments/f14_defaults.py)",
                      f"before: {BINS['before']}", f"after: {BINS['after']}", f"rules: {RULES}", f"games: {GAMES}", ""] + lines) + "\n"
    (RESULTS / "f14-defaults.txt").write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
