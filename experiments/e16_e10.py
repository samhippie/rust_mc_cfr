"""E16: what pokesim e10's drift follows

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e16_e10.py

pokesim-mccfr is repos/pokesim-tabular's export of pokesim-solver's full-width driver, built
against this crate, with two checks added to the driver (crates/mccfr/src/fullwidth.rs):

POKESIM_DRIFT=W     from where the run stops (T), finds the infosets whose realisation plans
                    moved in 100 iterations and records their behaviour strategies at each of
                    W more (POKESIM_DRIFT_OUT=path: path, path.infosets.csv with their reach
                    and immediate regret, path.nashconv.csv every W/20), then tries
                    extrapolating them (analysis/e16_drift.py reads the files)
POKESIM_SHRINK=F    from T, 400 iterations find the infosets that crawl (two-iteration means
                    moved the same way over T to T+200 and T+200 to T+400, cosine above 0.9,
                    without slowing, own reach above 1e-3); their regrets and last instant
                    regrets are multiplied by F, and NashConv is printed every 100 iterations
                    to T+2,100. POKESIM_SHRINK_SET=settled shrinks as many well-reached
                    infosets that didn't move instead, `all` every infoset

Every run is PDCFR+ with a quarter of the prediction and no restarts, 1,000 iterations, then
the check. Logs in results/e16-e10/; ONLY=a,b runs only those.
"""
import os
import queue
import subprocess
import threading
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "e16-e10"
BELOW_NORMAL = 0x4000
ARGS = ["e10", "--full-width", "--iterations", "1000", "--eval-every", "1000", "--threads", "2", "--algorithm", "pdcfr+", "--predict-scale", "0.25"]
RUNS = {
    "drift-P25": {"POKESIM_DRIFT": "2000", "POKESIM_DRIFT_OUT": str(OUT / "drift-P25.csv")},
    "shrink-P25-0.1": {"POKESIM_SHRINK": "0.1"},
    "shrink-P25-0.3": {"POKESIM_SHRINK": "0.3"},
    "shrink-P25-0.1-settled": {"POKESIM_SHRINK": "0.1", "POKESIM_SHRINK_SET": "settled"},
    "shrink-P25-0.1-all": {"POKESIM_SHRINK": "0.1", "POKESIM_SHRINK_SET": "all"},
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
            log = OUT / f"{name}.txt"
            if log.exists() and "peak memory" in log.read_text():
                print(f"  {name}: already done", flush=True)
                continue
            with open(log, "w") as f:
                subprocess.run([exe] + ARGS, stdout=f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL, env=dict(os.environ, **RUNS[name]))
            print(f"  {name}: done", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(int(os.environ.get("JOBS", "3")))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done")


if __name__ == "__main__":
    main()
