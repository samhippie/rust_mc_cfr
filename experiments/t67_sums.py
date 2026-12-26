import sys; sys.path.insert(0, "experiments")
import csv, torch
import t67_learn as T
C, G, N, L = T.C, T.G, T.N, T.L
C.begin("why 2e-8")
p = T.TABLES[0]
stored = {(int(r["seed"]), int(r["t"])): float(r["level"]) for r in csv.DictReader(open(C.HOME/"parts"/"table-A-alike.csv", newline=""))}
with C.lock(30):
    game, exact, o = L.Game(str(G.path(p["cell"], p["common"]))), T.Exactly(p), N.options("x=" + p["settings"])[1]
    keep = {}
    # all 1000 passes' settings (the rate falls over the run), so the whole run, but few seeds
    rows, _ = N.learn(game, [1, 2], 1000, o, exact, N.mixed_infosets(game, exact[0]), keep, {}, keep_at=range(1, 1001))
raw = off = both = one = 0.0
n = 0
for (s, t), lv in stored.items():
    if s > 2: continue
    q = keep[t][s - 1]; n += 1
    raw = max(raw, abs(q.sum(1) - 1).max().item())
    a = game.nash_conv(q); z = torch.stack([1 - q[:, 1], q[:, 1]], 1)
    both = max(both, abs(a - lv)); one = max(one, abs(game.nash_conv(z) - lv))
print(n, "readings of seeds 1 and 2; the two chances' sum is off 1 by at most", raw)
print("trainer's own scorer on both chances against the stored reading:", both, "; on 1-p and p:", one)
