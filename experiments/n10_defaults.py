"""Next-rule experiment B: existing rules behave exactly as before this round's Rust change

    python experiments/n10_defaults.py

This round's change (F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/bin/lab-33aca84+n10.diff): the opt-in
modifier /pacegrowcoin:P:SEED[:own] (with /pacegrowtest: a seeded coin in place of the response
test's verdict), and the opt-in log `lab run --growth FILE` (each infoset's growths started, kept,
undone). /pacegrowtest itself gains only counters.

Runs the same commands with the binaries built from 33aca84 (lab-33aca84.exe, audit_shift-33aca84.exe,
target-alt2's build of the clean tree) and with this round's (lab-33aca84+n10.exe,
audit_shift-33aca84+n10.exe), and compares them:
  - `lab run` (--nc precise on both sides, --jobs 4, --events, --support): experiment A's panel
    (experiments/n16_defaults.py: 36 rules on 6 games) plus GTPOOL, GTMEAN, GTPOOL's growth on NEWCF
    and NEW, and NEWX (/gainp:10:0.6:times); every column but seconds;
  - `lab run --diag` under GTPOOL and NEW on one game;
  - `lab run` of topic 11's /pacepun and /pacegate rules with --pace-signal on two LP games;
  - `lab cycle` under UCF, NEW, GTPOOL and GTMEAN on two games, line for line, and the summary lines
    it prints (shrinks, lifts, growths kept and undone);
  - audit_shift chaos (five shifted copies) under UCF, UNDO and GTPOOL on two games, line for line;
  - this round's binary alone: the panel's GTPOOL and GTMEAN runs with and without --growth.
Writes results/n10-defaults.txt.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/bin")
BINS = {"before": (PIN / "lab-33aca84.exe", PIN / "audit_shift-33aca84.exe"),
        "after": (PIN / "lab-33aca84+n10.exe", PIN / "audit_shift-33aca84+n10.exe")}
TMP = PIN / "defaults"
sys.path.insert(0, str(ROOT / "experiments"))
import n16_defaults as d16  # noqa: E402

T, UCF, UNDO, NEW, NEWCF = d16.T, d16.UCF, d16.UNDO, d16.NEW, d16.NEWCF
GROWTH = "/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double"
GTPOOL = UCF.replace("/restart-avg", GROWTH + "/restart-avg")
GTMEAN = UCF.replace("/restart-avg", "/pacegrow:8:10:3/pacegrowtest:10:1.5:10/restart-avg")
EXTRA = [GTPOOL, GTMEAN, NEWCF.replace("/restart-avg", GROWTH + "/restart-avg"), NEW.replace("/restart-avg", GROWTH + "/restart-avg"),
         NEW.replace("gainp:10:0.6", "gainp:10:0.6:times")]
RULES = d16.RULES + EXTRA
GAMES, SWAPPED, GATED, LP = d16.GAMES, d16.SWAPPED, d16.GATED, d16.LP
LOW = 0x4000


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    lines, files, printed = [], {}, {}
    call = dict(check=True, cwd=ROOT, creationflags=LOW)
    for side, (lab, shift) in BINS.items():
        p = {k: TMP / f"{side}-{k}.csv" for k in ("panel", "events", "support", "signal", "diag", "diagrun", "cycle", "chaos")}
        for x in p.values():
            if x.exists():
                x.unlink()
        subprocess.run([str(lab), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", ",".join(RULES), "--est", "full",
                        "--steps", "5000", "--points", "4", "--nc", "precise", "--out", str(p["panel"]), "--events", str(p["events"]),
                        "--support", str(p["support"])], stdout=subprocess.DEVNULL, **call)
        subprocess.run([str(lab), "run", "--jobs", "2", "--games", "leduc:bets=2-2", "--algos", f"{NEW},{GTPOOL}", "--est", "full", "--steps", "2000",
                        "--points", "4", "--nc", "precise", "--diag", str(p["diag"]), "--diag-every", "50", "--out", str(p["diagrun"])],
                       stdout=subprocess.DEVNULL, **call)
        subprocess.run([str(lab), "run", "--jobs", "2", "--games", ",".join(LP), "--algos", f"{SWAPPED},{GATED}", "--est", "full", "--steps", "5000",
                        "--points", "4", "--nc", "precise", "--pace-signal", str(RESULTS / "t11-signals-exact.tsv"), "--out", str(p["signal"])],
                       stdout=subprocess.DEVNULL, **call)
        r = subprocess.run([str(lab), "cycle", "--games", "duel:seed=51,leduc:bets=2-2", "--algos", f"{UCF},{NEW},{GTPOOL},{GTMEAN}", "--steps", "3000",
                            "--window", "20", "--jobs", "1", "--out", str(p["cycle"])], capture_output=True, text=True, **call)
        printed[side] = r.stdout
        with open(p["chaos"], "w", encoding="utf-8") as f:
            subprocess.run([str(shift), "chaos", "5000", "2", f"{UCF};{UNDO};{GTPOOL}", ",".join(LP)], stdout=f, **call)
        p["infosets"] = p["cycle"].with_suffix(".infosets.csv")
        files[side] = p
    ok = True

    def table(path):
        return pd.read_csv(path).drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)

    for k, what in (("panel", "lab run, the panel"), ("signal", "lab run, /pacepun and /pacegate with --pace-signal"), ("diagrun", "lab run with --diag")):
        a, b = table(files["before"][k]), table(files["after"][k])
        same = a.equals(b)
        lines.append(f"{what}: {len(a)} rows ({a.run_id.nunique()} runs); identical apart from seconds: {same}")
        ok &= same and len(a) > 0
        if k == "panel":
            for name, rule in (("GTPOOL", GTPOOL), ("GTMEAN", GTMEAN)):
                x, y = a[a.rule == rule].reset_index(drop=True), b[b.rule == rule].reset_index(drop=True)
                lines.append(f"  of which {name}: {len(x)} rows ({x.run_id.nunique()} runs); identical: {x.equals(y)}")
                ok &= x.equals(y) and x.run_id.nunique() == len(GAMES)
    for k, what in (("events", "events"), ("support", "support"), ("diag", "diag log"), ("cycle", "cycle actions"), ("infosets", "cycle infosets"),
                    ("chaos", "audit_shift chaos")):
        x = sorted(files["before"][k].read_text().splitlines())
        y = sorted(files["after"][k].read_text().splitlines())
        lines.append(f"  {what}: {len(x)} lines; identical: {x == y}")
        ok &= x == y and len(x) > 1
    same = printed["before"] == printed["after"]
    lines.append(f"  lab cycle's printed summaries: identical: {same}")
    lines += ["    " + s for s in printed["after"].splitlines() if "growth:" in s]
    ok &= same
    # the --growth log against the same runs without it, this round's binary
    g, gl = TMP / "after-growthrun.csv", TMP / "after-growth.csv"
    for x in (g, gl):
        if x.exists():
            x.unlink()
    subprocess.run([str(BINS["after"][0]), "run", "--jobs", "4", "--games", ",".join(GAMES), "--algos", f"{GTPOOL},{GTMEAN}", "--est", "full", "--steps", "5000",
                    "--points", "4", "--nc", "precise", "--growth", str(gl), "--out", str(g)], stdout=subprocess.DEVNULL, **call)
    a, b = table(files["after"]["panel"]), table(g)
    a = a[a.rule.isin([GTPOOL, GTMEAN])].reset_index(drop=True)
    same = a.equals(b)
    lines.append(f"lab run --growth against the same runs without it: {len(b)} rows ({b.run_id.nunique()} runs); identical apart from seconds: {same}")
    ok &= same
    text = "\n".join(["Next-rule experiment B: defaults unchanged (experiments/n10_defaults.py)",
                      f"before: {BINS['before'][0]}, {BINS['before'][1]}", f"after: {BINS['after'][0]}, {BINS['after'][1]}",
                      "lab run with --nc precise on both sides", f"panel rules ({len(RULES)}): {RULES}", f"panel games: {GAMES}",
                      f"GTPOOL: {GTPOOL}", f"GTMEAN: {GTMEAN}",
                      "--diag (every 50): NEW and GTPOOL on leduc:bets=2-2 at 2,000",
                      f"--pace-signal results/t11-signals-exact.tsv: {SWAPPED} and {GATED} on {LP}",
                      f"lab cycle: UCF, NEW, GTPOOL and GTMEAN on duel:seed=51, leduc:bets=2-2, 3,000 + 20; audit_shift chaos 5000: UCF, UNDO and GTPOOL on {LP}", ""]
                     + lines + [f"all identical: {ok}"]) + "\n"
    (RESULTS / "n10-defaults.txt").write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
