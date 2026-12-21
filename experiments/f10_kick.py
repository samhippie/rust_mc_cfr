"""Topic 10 follow-up 5: cycle attribution by intervention (`lab cycle --kick`)

    python experiments/f10_kick.py

Binary: this round's lab (F10_LAB, default the pinned lab-8f277c3+f10.exe). `--kick I:STEP:0.5`
halves infoset I's regrets (its sum S; its strategy is unchanged) once iteration STEP ends.

Windows (UNDO = pdcfr+/gainp:10:0.6/pace:0.1:undo + T; one `lab cycle --jobs 1` each, written to
F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/kick/<stem>.csv with <stem>-log.txt):
  leduc:ranks=9+mistake:10:0.5, unscaled and x0.9999999999 (topic 07's follow-up 2: 2098 cycles at
  theta 0 on these two trajectories, not on x1.0000000001): 990 + 70 passes, no kick, a second
  copy of that (bit-identity), a kick at 2098 after 1,000 and a kick at 307 after 1,000; and the
  same two with factor 2 (a one-time lift: topic 07's follow-up 2 asked for one at 2098).
  leduc:bets=2-2, unscaled and x1.0000000001: 9,990 + 70, no kick (twice on the unscaled), a kick
  at 254 after 10,000 and one at its partner 16 (follow-up 4) after 10,000.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("F10_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bin/lab-8f277c3+f10.exe")
OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/kick")
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
R9M = "leduc:ranks=9+mistake:10:0.5"
BETS = "leduc:bets=2-2"
WINDOWS = []
for game, tag in ((R9M, "r9m"), (f"{R9M}+scale:0.9999999999", "r9m-m")):
    WINDOWS += [(f"{tag}-none", game, 990, None), (f"{tag}-none2", game, 990, None),
                (f"{tag}-k2098", game, 990, "2098:1000:0.5"), (f"{tag}-k307", game, 990, "307:1000:0.5"),
                (f"{tag}-k2098x2", game, 990, "2098:1000:2"), (f"{tag}-k307x2", game, 990, "307:1000:2")]
for game, tag in ((BETS, "bets"), (f"{BETS}+scale:1.0000000001", "bets-s")):
    WINDOWS += [(f"{tag}-none", game, 9990, None), (f"{tag}-k254", game, 9990, "254:10000:0.5"), (f"{tag}-k16", game, 9990, "16:10000:0.5")]
WINDOWS.append(("bets-none2", BETS, 9990, None))


def one(w):
    stem, game, steps, kick = w
    out = OUT / f"{stem}.csv"
    cmd = [BIN, "cycle", "--games", game, "--algos", UNDO, "--steps", str(steps), "--window", "70", "--jobs", "1", "--out", str(out)]
    if kick:
        cmd += ["--kick", kick]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, creationflags=0x00004000)
    (OUT / f"{stem}-log.txt").write_text(" ".join(cmd) + "\n" + p.stdout + p.stderr, encoding="utf-8")
    p.check_returncode()
    print(stem, p.stdout.strip(), flush=True)


def main():
    """all windows, or those whose stems are given"""
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [w for w in WINDOWS if len(sys.argv) == 1 or w[0] in sys.argv[1:]]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
