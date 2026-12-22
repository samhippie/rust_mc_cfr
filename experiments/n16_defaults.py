"""Next-rule experiment A: existing rules behave exactly as before this round's Rust change

    python experiments/n16_defaults.py

This round's change (F:/claude-hdd-scratch/rust_mc_cfr-lab/n16/bin/lab-461bc3c+n16.diff): the opt-in
flag `:times` on /gain and /gainp (the gain's hold multiplies the guess's scale instead of capping it;
the same with a full guess). Nothing else in the solver moves.

Runs the same commands with the binaries built from 461bc3c (lab-461bc3c.exe and
audit_shift-461bc3c.exe, target-alt2's build of the clean tree) and with this round's
(lab-461bc3c+n16.exe, audit_shift-461bc3c+n16.exe), and compares them:
  - `lab run` (--nc precise on both sides, --jobs 4, --events, --support): topic 11's panel
    (experiments/f11_defaults.py: 29 rules on 6 games) plus the rules this experiment runs that
    exist in both binaries (NEW and NEWCF in the solver's min reading, STEP4) and the gain next to
    a scaled guess in other forms (unprojected, mass, noguess with /apc); every column but seconds;
  - `lab run --diag` (which reads each infoset's guess scale) under NEW and UCF on one game;
  - `lab run` of topic 11's /pacepun and /pacegate rules with --pace-signal on two LP games;
  - `lab cycle` (no kick, no signal) under UCF and NEW on two games, line for line;
  - audit_shift chaos (five shifted copies) under UCF and UNDO on two games, line for line.
Writes results/n16-defaults.txt.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/n16/bin")
BINS = {"before": (PIN / "lab-461bc3c.exe", PIN / "audit_shift-461bc3c.exe"),
        "after": (PIN / "lab-461bc3c+n16.exe", PIN / "audit_shift-461bc3c+n16.exe")}
TMP = PIN / "defaults"
sys.path.insert(0, str(ROOT / "experiments"))
import f11_defaults  # noqa: E402

T = f11_defaults.T
UCF = f11_defaults.UCF
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
STEP4 = "pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10"
NEW = "pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5/extrapolate:10:10"
NEWCF = "pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5/extrapolate:10:10"
EXTRA = [STEP4, NEW, NEWCF,
         "pdcfr+/guess:cur:1:0.5/gain:10:0.6/pace:0.1:undo/restart-avg:0.5/extrapolate:10:10",
         "pdcfr+/guess:cur:1:0.5/gainp:10:0.6:mass/restart-avg:0.5/extrapolate:10:10",
         f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001/apc:9{T}",
         "pdcfr+/guess:cur:1:0.5/gainp:10:0.6"]
RULES = f11_defaults.RULES + EXTRA
GAMES = f11_defaults.GAMES
SWAPPED = f11_defaults.SWAPPED
GATED = UCF.replace("/restart-avg", "/pacegate/restart-avg")
LP = f11_defaults.LP
LOW = 0x4000


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    lines = []
    files = {}
    for side, (lab, shift) in BINS.items():
        out, ev, sup = TMP / f"{side}.csv", TMP / f"{side}-events.csv", TMP / f"{side}-support.csv"
        pun, diag, dout = TMP / f"{side}-signal.csv", TMP / f"{side}-diag.csv", TMP / f"{side}-diagrun.csv"
        for p in (out, ev, sup, pun, diag, dout):
            if p.exists():
                p.unlink()
        subprocess.run([str(lab), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", ",".join(RULES), "--est", "full",
                        "--steps", "5000", "--points", "4", "--nc", "precise", "--out", str(out), "--events", str(ev), "--support", str(sup)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        subprocess.run([str(lab), "run", "--jobs", "2", "--games", "leduc:bets=2-2", "--algos", f"{NEW},{UCF}", "--est", "full", "--steps", "2000",
                        "--points", "4", "--nc", "precise", "--diag", str(diag), "--diag-every", "50", "--out", str(dout)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        subprocess.run([str(lab), "run", "--jobs", "2", "--games", ",".join(LP), "--algos", f"{SWAPPED},{GATED}", "--est", "full", "--steps", "5000",
                        "--points", "4", "--nc", "precise", "--pace-signal", str(RESULTS / "t11-signals-exact.tsv"), "--out", str(pun)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        cyc = TMP / f"{side}-cycle.csv"
        subprocess.run([str(lab), "cycle", "--games", "duel:seed=51,leduc:bets=2-2", "--algos", f"{UCF},{NEW}", "--steps", "3000", "--window", "20",
                        "--jobs", "1", "--out", str(cyc)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        chaos = TMP / f"{side}-chaos.csv"
        with open(chaos, "w", encoding="utf-8") as f:
            subprocess.run([str(shift), "chaos", "5000", "2", f"{UCF};{UNDO}", ",".join(LP)], check=True, stdout=f, cwd=ROOT, creationflags=LOW)
        files[side] = (out, ev, sup, cyc, cyc.with_suffix(".infosets.csv"), chaos, pun, diag, dout)
    ok = True
    for k, what in ((0, "lab run, the panel"), (6, "lab run, /pacepun and /pacegate with --pace-signal"), (8, "lab run with --diag")):
        a = pd.read_csv(files["before"][k]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
        b = pd.read_csv(files["after"][k]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
        same = a.equals(b)
        lines.append(f"{what}: {len(a)} rows ({a.run_id.nunique()} runs); identical apart from seconds: {same}")
        ok &= same
    for k, what in ((1, "events"), (2, "support"), (7, "diag log"), (3, "cycle actions"), (4, "cycle infosets"), (5, "audit_shift chaos")):
        x = sorted(Path(files["before"][k]).read_text().splitlines())
        y = sorted(Path(files["after"][k]).read_text().splitlines())
        lines.append(f"  {what}: {len(x)} lines; identical: {x == y}")
        ok &= x == y
    text = "\n".join(["Next-rule experiment A: defaults unchanged (experiments/n16_defaults.py)",
                      f"before: {BINS['before'][0]}, {BINS['before'][1]}", f"after: {BINS['after'][0]}, {BINS['after'][1]}",
                      "lab run with --nc precise on both sides", f"panel rules ({len(RULES)}): {RULES}", f"panel games: {GAMES}",
                      f"--diag (every 50): {NEW} and {UCF} on leduc:bets=2-2 at 2,000",
                      f"--pace-signal results/t11-signals-exact.tsv: {SWAPPED} and {GATED} on {LP}",
                      f"lab cycle: UCF and NEW on duel:seed=51, leduc:bets=2-2, 3,000 + 20; audit_shift chaos 5000: UCF and UNDO on {LP}", ""]
                     + lines + [f"all identical: {ok}"]) + "\n"
    (RESULTS / "n16-defaults.txt").write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
