"""Topic 54, exploring: the visitors who really came to door B, drawn again from each run's own random numbers            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t54_visits.py         -> results/t54-visits.csv: cell, seed, pass, visits at B in it, how often the guard opened B before and after the pass

A pass draws 50,000 numbers for its games and two shuffles, whatever the policy is, and the policy it plays is the kept one after the pass before. So nothing is trained here. Pass 1 is left
out, since the policy before it wasn't kept.
"""
import json, os, sys, time
sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread

HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t54/", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "")

if __name__ == "__main__":
    with open(RESULTS + "t54-visits.csv", "w") as f:
        f.write("cell,seed,pass,visits,open_before,open_after\n")
        for cell in ("h020", "three-h020"):
            m = json.load(open(f"{HOME}cells/{cell}.json")); game = N.L.Game(f"{HOME}games/{cell}.json")
            kept = torch.frombuffer(bytearray(open(f"{HOME}cells/{cell}.f64", "rb").read()), dtype=torch.float64).view(-1, 20, game.NI, game.A)
            at_b = torch.tensor([int(game.infosets[game.L + leaf, 0]) == game.NI - 1 for leaf in range(game.L)])
            for r, seed in enumerate(m["seeds"]):
                draw = torch.Generator().manual_seed(1000 + seed)
                for t in range(1, 1001):
                    u = torch.rand(50_000, dtype=torch.float64, generator=draw)
                    for _ in range(2): torch.randperm(50_000, generator=draw)
                    if t == 1: continue
                    ends = game.reach(game.plan(kept[t - 2, r])).cumsum(0)
                    leaves = torch.searchsorted(ends, u * ends[-1], right=True).clamp_max(game.L - 1)
                    if n := int(at_b[leaves].sum()):
                        f.write(f"{cell},{seed},{t},{n},{kept[t - 2, r, -1, 0].item():.8g},{kept[t - 1, r, -1, 0].item():.8g}\n")
    print(f"cpu {time.process_time():.2f}")
