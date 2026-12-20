"""Topic 15 P5 rerun with the fixed binary: `lab cycle` under UCF at 5,000, window 10, on E11's
69 stalled games, reduced per infoset exactly as experiments/t15_sensitive.py `cycles` does,
written to results/rep-t15-cycle.csv (the recorded results/t15-cycle.csv.gz is left alone).

    JOBS=N python experiments/rep_t15_cycle.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e11  # noqa: E402
import t15_sensitive as t15  # noqa: E402

e5.LAB = str(ROOT / "target-alt2" / "release" / "lab")
os.environ.setdefault("T15_TMP", "F:/claude-hdd-scratch/rust_mc_cfr-lab/rep")
t15.lower_priority()
t15.cycles(e11.stuck_games(), ROOT / "results" / "rep-t15-cycle.csv")
print("done", flush=True)
