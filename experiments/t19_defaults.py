"""Topic 19: the binary with /guessat gives every existing rule's output byte for byte

    python experiments/t19_defaults.py      -> results/t19-defaults.txt

Runs the pinned binary (n10/bin, source 7d18106) and the new one on the same games and rules, `lab run` and `lab cycle`, and
compares the files (the `seconds` column of `lab run` left out). Then the same scale at every infoset through /guessat against
/guess:cur:1:SCALE, and a file that names one infoset with 1 against the plain rule, on two of the topic's games.
"""

import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OLD = "F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/bin/lab-33aca84+n10.exe"
NEW = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t19/bin/lab-b5ac33b+t19.exe"
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = ["pdcfr+", "pdcfr+" + T, "pdcfr+/guess:cur:1:0.5" + T, "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
         "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5" + T, "cfr", "dcfr", "pcfr+/apc:9", "pdcfr+/adapt:10", "mmd"]
GAMES = ["leduc", "signal:seed=44", "signal:seed=63", "duel:seed=9", "goofspiel:4"]


def call(exe, *args):
    r = subprocess.run([exe, *args], capture_output=True, text=True, creationflags=0x4000)
    if r.returncode:
        raise RuntimeError(r.stderr)


def curves(exe, d, tag, games, rules, steps, *more):
    f = Path(d) / f"{tag}.csv"
    call(exe, "run", "--games", ",".join(games), "--algos", ",".join(rules), "--est", "full", "--steps", str(steps), "--jobs", "3", "--out", str(f), *more)
    x = pd.read_csv(f, dtype=str).drop(columns=["seconds"])
    return x.sort_values(list(x.columns[:9]), kind="stable").reset_index(drop=True)


COLUMNS = ["game", "steps", "touches", "nash_conv", "nash_conv_last"]


def plain(x):
    """The curves without the rule's name and the run's id, in one order for either name"""
    x = x.assign(r=x.rule.str.contains("restart"), t=x.steps.astype(int))
    return x.sort_values(["game", "r", "t"], kind="stable")[COLUMNS].reset_index(drop=True)


def main():
    out = [f"old {OLD}", f"new {NEW}"]
    with tempfile.TemporaryDirectory() as d:
        a, b = (curves(e, d, t, GAMES, RULES, 2000) for e, t in ((OLD, "old"), (NEW, "new")))
        out.append(f"lab run, {len(GAMES)} games x {len(RULES)} rules, 2,000 steps: {len(a)} rows, {'identical' if a.equals(b) else 'DIFFERENT'}")
        for est in ("es/predict", "os"):
            fs = []
            for e, t in ((OLD, "old"), (NEW, "new")):
                f = Path(d) / f"s{t}-{est[:2]}.csv"
                call(e, "run", "--games", "leduc,signal:seed=44", "--algos", "cfr,pdcfr+,dcfr", "--est", est, "--steps", "20000", "--jobs", "3", "--out", str(f))
                fs.append(pd.read_csv(f, dtype=str).drop(columns=["seconds"]).sort_values(["run_id", "steps"], kind="stable").reset_index(drop=True))
            out.append(f"lab run --est {est}, 2 games x 3 rules: {len(fs[0])} rows, {'identical' if fs[0].equals(fs[1]) else 'DIFFERENT'}")
        for e, t in ((OLD, "old"), (NEW, "new")):
            call(e, "cycle", "--games", "leduc,signal:seed=44", "--algos", ",".join(RULES[1:4]), "--steps", "500", "--window", "30", "--jobs", "3", "--out", str(Path(d) / f"c{t}.csv"))
        same = all((Path(d) / f"cold{s}").read_bytes() == (Path(d) / f"cnew{s}").read_bytes() for s in (".csv", ".infosets.csv"))
        out.append(f"lab cycle, 2 games x 3 rules: {'identical bytes' if same else 'DIFFERENT'}")
        games = ["leduc+skew:2:883+drop:0.25:838", "signal:seed=63"]
        n = {g: int(pd.read_csv(ROOT / "results" / "e4-corpus.csv").set_index("game").loc[g, ["infosets_p1", "infosets_p2"]].sum()) for g in games}
        for s in ("0.5", "0.7"):
            f = Path(d) / "sig.tsv"
            f.write_text("".join(f"{g}\t{i}\t{s}\n" for g in games for i in range(n[g])))
            a = curves(NEW, d, f"all{s}", games, ["pdcfr+/guessat" + T, "pdcfr+/guessat"], 5000, "--pace-signal", str(f))
            b = curves(NEW, d, f"glob{s}", games, [f"pdcfr+/guess:cur:1:{s}" + T, f"pdcfr+/guess:cur:1:{s}"], 5000)
            x, y = plain(a), plain(b)
            out.append(f"/guessat with {s} at every infoset against /guess:cur:1:{s}, 2 games, with and without restarts, 5,000 steps: {len(x)} rows, {'identical' if x.equals(y) else 'DIFFERENT'}")
        f.write_text("".join(f"{g}\t0\t1\n" for g in games))
        a = curves(NEW, d, "one", games, ["pdcfr+/guessat" + T], 5000, "--pace-signal", str(f))
        b = curves(NEW, d, "plain", games, ["pdcfr+" + T], 5000)
        out.append(f"/guessat with 1 at one infoset and nothing elsewhere against the plain rule: {'identical' if plain(a).equals(plain(b)) else 'DIFFERENT'}")
    print("\n".join(out))
    (ROOT / "results" / "t19-defaults.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
