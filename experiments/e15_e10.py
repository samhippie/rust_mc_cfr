"""E15 part 1: why pokesim's endgame e10 stalls for every PDCFR+ variant

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e15_e10.py

pokesim-mccfr is the export of pokesim-solver's solver-fullwidth branch at
repos/pokesim-tabular, built against this crate, with a cycle check added to its
full-width driver (POKESIM_CYCLE set: from where the run stops, NashConv of the iterates at
T to T+100 and of the midpoint of T and T+1, and the actions that swing with period two).

cycle-P     plain PDCFR+ to 1,000 iterations (the stall runs from about 500), then the check
cycle-R25   restarts with a quarter of the prediction to 1,000 work, then the check
P50, P25    PDCFR+ with half and a quarter of the prediction and no restarts, 3,000 work:
            E12's fix for the cycle without restarts
gain-*      The check again, with the cycle model's gain g = k/S at the swinging infosets,
            for PDCFR+ with the whole prediction, a quarter and none (scale 0), to 1,000
ONLY=a,b runs only those.
Logs in results/e15-e10/.
"""
import os
import queue
import subprocess
import threading
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "e15-e10"
BELOW_NORMAL = 0x4000
COMMON = ["--eval-every", "10", "--eval-growth", "1.4", "--threads", "2", "--algorithm", "pdcfr+"]
RUNS = {
    "cycle-P": (1000, [], True),
    "cycle-R25": (1000, ["--restarts", "--predict-scale", "0.25"], True),
    "P50": (3000, ["--predict-scale", "0.5"], False),
    "P25": (3000, ["--predict-scale", "0.25"], False),
    # with the cycle model's gain at the swinging infosets (a later build)
    "gain-P": (1000, [], True),
    "gain-P25": (1000, ["--predict-scale", "0.25"], True),
    "gain-P0": (1000, ["--predict-scale", "0"], True),
}
ONLY = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None


def main():
    exe = os.environ["POKESIM"]
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = queue.Queue()
    for name in RUNS:
        if ONLY is None or name in ONLY:
            jobs.put(name)

    def worker():
        while True:
            try:
                name = jobs.get_nowait()
            except queue.Empty:
                return
            work, flags, cycle = RUNS[name]
            log = OUT / f"{name}.txt"
            if log.exists() and ("peak memory" in log.read_text()):
                print(f"  {name}: already done", flush=True)
                continue
            args = [exe, "e10", "--full-width", "--iterations", str(work)] + COMMON + flags
            env = dict(os.environ, **({"POKESIM_CYCLE": "1"} if cycle else {}))
            with open(log, "w") as f:
                f.write("args: " + " ".join(args[1:]) + (" (POKESIM_CYCLE=1)" if cycle else "") + "\n")
                f.flush()
                subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL, env=env)
            print(f"  {name}: done", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done")


if __name__ == "__main__":
    main()
