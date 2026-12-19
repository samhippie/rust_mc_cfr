"""Topic 12: where hidden information matters in pokesim's endgames

    POKESIM=path/to/pokesim-mccfr.exe python experiments/t12_endgames.py [GAME ...]

pokesim-mccfr is repos/pokesim-tabular's full-width driver (crates/mccfr/src/fullwidth.rs),
built against this worktree into target-t12. Each endgame is solved with E17's best rule at
3,000 work, the command line of experiments/e14_endgames.py with

    --algorithm pdcfr+ --restarts --gainp 10:0.6 --pace 0.1:undo

and then, in the same process and at the best strategy the run found (64-bit, no file
round trip), `--reveal` measures what revealing hidden information would be worth to each
player: the best response in the refined game (FullWidth::revealed_best_response, this
crate's src/full_width/reveal.rs) for each kind of revelation and each depth, and per
infoset the belief entropies and local values of information (FullWidth::information).

Kinds (`Shown`): team (the deal at the root: the opponent's unseen Pokémon, moves and items),
chance (every chance outcome: the deal, rolls, hidden HP and counters), current (the
opponent's simultaneous moves, this turn's included: the player moves second),
team+current, chance+past (the lab refine's `all`) and all (perfect information, moving
second). Depths: After(D) for D = 0 .. the player's longest path of decisions, and End(H).

Writes results/t12-endgames/GAME.txt (the log), GAME-reveal.csv (one row per player, kind
and depth) and GAME-reveal.infosets.csv (per infoset reached by both players, numbered as
the solver numbers them with a tree walked on 2 threads, so E16's drift records of e10
join on `infoset`). The best strategy is also saved, as a 32-bit strategy file, to
D:\\claud-ssd-scratch\\pokesim-strategy\\t12\\GAME.strategy, so the report can be redone with
`--load-strategy FILE --iterations 0`.

Runs at most JOBS (default 3) endgames at once, at below-normal priority, 2 threads each.
"""

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "t12-endgames"
STRATEGIES = Path(os.environ.get("T12_STRATEGIES", r"D:\claud-ssd-scratch\pokesim-strategy\t12"))
WORK = int(os.environ.get("WORK", "3000"))
RULE = ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", "0.1:undo"]
GAMES = ["e8", "e9", "e10", "e2", "e7"]  # largest first
JOBS = int(os.environ.get("JOBS", "3"))
BELOW_NORMAL = 0x00004000


def main(games):
    exe = os.environ["POKESIM"]
    OUT.mkdir(parents=True, exist_ok=True)
    STRATEGIES.mkdir(parents=True, exist_ok=True)
    todo = queue.Queue()
    for game in games:
        log = OUT / f"{game}.txt"
        if log.exists() and "peak memory" in log.read_text(errors="replace"):
            print(f"  {game}: already done", flush=True)
            continue
        todo.put(game)

    def worker():
        while True:
            try:
                game = todo.get_nowait()
            except queue.Empty:
                return
            args = [exe, game, "--full-width", "--iterations", str(WORK), "--eval-every", "10", "--eval-growth", "1.4", "--threads", "2"] + RULE
            args += ["--reveal", str(OUT / f"{game}-reveal.csv"), "--save-strategy", str(STRATEGIES / f"{game}.strategy")]
            with open(OUT / f"{game}.txt", "w") as f:
                f.write("args: " + " ".join(args[1:]) + "\n")
                f.flush()
                subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL)
            print(f"  {game}: done", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(JOBS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or GAMES)
