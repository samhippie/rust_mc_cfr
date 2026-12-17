"""E14: the lab's full-width rules on three of pokesim's endgames, at equal work

pokesim's full-width study (pokesim-solver, docs/fullwidth-endgames.md) ran plain PDCFR+
and plain CFR for 60 to 300 s and the restart rules for 600 to 900 s, so its ranking mixes
rule and budget. Here every rule gets the same work (iterations plus restart checks):

    P      --algorithm pdcfr+
    R      --algorithm pdcfr+ --restarts            (R/sparse)
    R25    R with --predict-scale 0.25             (the quarter)
    DCFR   --algorithm dcfr                          (the crate's best rule before the lab)

on the 2v2 endgames e8, e9 and e10 (1.0 to 1.5 million infosets, 8 to 19 million nodes),
WORK each. The driver is pokesim-mccfr --full-width from an export of pokesim-solver's
branch solver-fullwidth at 2db150c (C:\\Users\\Sam\\repos\\pokesim-tabular), built against
this worktree. Four runs at a time, below normal priority, one thread each after a tree
walk on 2. Logs go to results/e14-endgames/; a run with a finished log is skipped.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e14_endgames.py
"""

import os
import queue
import subprocess
import threading
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "e14-endgames"
WORK = 3000
RULES = {"P": ["--algorithm", "pdcfr+"], "R": ["--algorithm", "pdcfr+", "--restarts"],
         "R25": ["--algorithm", "pdcfr+", "--restarts", "--predict-scale", "0.25"], "DCFR": ["--algorithm", "dcfr"]}
GAMES = ["e8", "e9", "e10"]  # largest first
JOBS = int(os.environ.get("JOBS", "4"))
BELOW_NORMAL = 0x00004000


def main():
    exe = os.environ["POKESIM"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    todo = queue.Queue()
    for game in GAMES:
        for name, flags in RULES.items():
            out = RESULTS / f"{game}-{name}.txt"
            if out.exists() and f"\n{WORK}," in out.read_text(errors="replace"):
                continue
            todo.put((game, name, flags, out))

    def worker():
        while True:
            try:
                game, name, flags, out = todo.get_nowait()
            except queue.Empty:
                return
            args = [exe, game, "--full-width", "--iterations", str(WORK), "--eval-every", "10", "--eval-growth", "1.4", "--threads", "2"] + flags
            with open(out, "w") as f:
                f.write("args: " + " ".join(args[1:]) + "\n")
                f.flush()
                subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL)
            print(f"  {game} {name}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(JOBS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
