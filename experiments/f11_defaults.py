"""Topic 11 follow-ups: existing rules behave exactly as before this round's Rust change

    python experiments/f11_defaults.py

This round's change (F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/bin/f11-src.diff): the opt-in
modifier /pacegate (file-driven, like /pacepun), `--pace-signal` read by one function shared by
`lab run`, `lab cycle` (new there) and audit_shift (an optional sixth argument).

Runs the same commands with the binaries built from 7fc12d0 (lab-7fc12d0.exe and
audit_shift-7fc12d0.exe, target-alt2's build of the clean tree) and with this round's
(lab-f11.exe, audit_shift-f11.exe), and compares them:
  - `lab run` (--nc precise on both sides, --jobs 4, --events and --support): topic 10's panel
    (experiments/f10_defaults.py: 28 rules on 6 games) plus topic 10's /pacegrowtest; every
    column but seconds;
  - `lab run` of P3's swapped rule (/pacepun:8.85, t11-signals-exact.tsv through --pace-signal,
    whose reading this round moved into runner::load_signals) on two half-B LP games;
  - `lab cycle` (no kick, no signal) under UCF and GROW on two games, line for line;
  - audit_shift chaos (five shifted copies) under UCF on two games, line for line.
Writes results/f11-defaults.txt.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/bin")
BINS = {"before": (PIN / "lab-7fc12d0.exe", PIN / "audit_shift-7fc12d0.exe"),
        "after": (PIN / "lab-f11.exe", PIN / "audit_shift-f11.exe")}
TMP = PIN / "defaults"
sys.path.insert(0, str(ROOT / "experiments"))
import f10_defaults  # noqa: E402

T = f10_defaults.T
UCF = f10_defaults.UCF
GROW = f10_defaults.GROW
RULES = f10_defaults.RULES + [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5/pacegrowtest:20:1:5{T}"]
GAMES = f10_defaults.GAMES
SWAPPED = UCF.replace("/restart-avg", "/pacepun:8.85/restart-avg")
LP = ["duel:seed=65", "signal:seed=34"]
LOW = 0x4000


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    lines = []
    files = {}
    for side, (lab, shift) in BINS.items():
        out, ev, sup = TMP / f"{side}.csv", TMP / f"{side}-events.csv", TMP / f"{side}-support.csv"
        pun = TMP / f"{side}-pacepun.csv"
        for p in (out, ev, sup, pun):
            if p.exists():
                p.unlink()
        subprocess.run([str(lab), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", ",".join(RULES), "--est", "full",
                        "--steps", "5000", "--points", "4", "--nc", "precise", "--out", str(out), "--events", str(ev), "--support", str(sup)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        subprocess.run([str(lab), "run", "--jobs", "2", "--games", ",".join(LP), "--algos", SWAPPED, "--est", "full", "--steps", "5000",
                        "--points", "4", "--nc", "precise", "--pace-signal", str(RESULTS / "t11-signals-exact.tsv"), "--out", str(pun)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        cyc = TMP / f"{side}-cycle.csv"
        subprocess.run([str(lab), "cycle", "--games", "duel:seed=51,leduc:bets=2-2", "--algos", f"{UCF},{GROW}", "--steps", "3000", "--window", "20",
                        "--jobs", "1", "--out", str(cyc)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=LOW)
        chaos = TMP / f"{side}-chaos.csv"
        with open(chaos, "w", encoding="utf-8") as f:
            subprocess.run([str(shift), "chaos", "5000", "2", UCF, ",".join(LP)], check=True, stdout=f, cwd=ROOT, creationflags=LOW)
        files[side] = (out, ev, sup, cyc, cyc.with_suffix(".infosets.csv"), chaos, pun)
    ok = True
    for k, what in ((0, "lab run, the panel"), (6, "lab run, /pacepun with --pace-signal")):
        a = pd.read_csv(files["before"][k]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
        b = pd.read_csv(files["after"][k]).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
        same = a.equals(b)
        lines.append(f"{what}: {len(a)} rows ({a.run_id.nunique()} runs); identical apart from seconds: {same}")
        ok &= same
    for k, what in ((1, "events"), (2, "support"), (3, "cycle actions"), (4, "cycle infosets"), (5, "audit_shift chaos")):
        x = sorted(Path(files["before"][k]).read_text().splitlines())
        y = sorted(Path(files["after"][k]).read_text().splitlines())
        lines.append(f"  {what}: {len(x)} lines; identical: {x == y}")
        ok &= x == y
    text = "\n".join(["Topic 11 follow-ups: defaults unchanged (experiments/f11_defaults.py)",
                      f"before: {BINS['before'][0]}, {BINS['before'][1]}", f"after: {BINS['after'][0]}, {BINS['after'][1]}",
                      "lab run with --nc precise on both sides", f"panel rules ({len(RULES)}): {RULES}", f"panel games: {GAMES}",
                      f"/pacepun: {SWAPPED} on {LP}, --pace-signal results/t11-signals-exact.tsv",
                      f"lab cycle: UCF and GROW on duel:seed=51, leduc:bets=2-2, 3,000 + 20; audit_shift chaos 5000: UCF on {LP}", ""]
                     + lines + [f"all identical: {ok}"]) + "\n"
    (RESULTS / "f11-defaults.txt").write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
