"""Topic 85, a diagnosis before the first run: where do touch:0 and touch:1 part in single precision?            (C:/Users/Sam/.venvs/t29-torch, under t71_core's lock)

    python t85_rounding.py GAME.json EXACT.pt NAME=SETTINGS PASSES

The largest gap of a probability / the visits that differ, pass by pass, between the four ways (d double, s single; touch 0 or 1) and against a way with the start weights moved by up to 1e-7 or 1e-10 of themselves. No error of a player.
Said on 2026-12-27 (first Leduc game with S, first signal game with KS, 49,880 games, 10 passes): d0 and d1 are the same to 2e-15; s0 and s1 part to 0.05 to 0.1, and so do s0 and s0 nudged by 1e-7, while d0 and d0 nudged stay within 3e-7
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t85/bin")
import t85_learn as D
torch, N, L, V, T, P = D.torch, D.N, D.L, D.V, D.T, D.P
path, exact, variant, last = *sys.argv[1:4], int(sys.argv[4])
policies, mixed = V.read_exact(exact, T.H.name_of(path))
o = N.options(variant)[1]
marks = list(range(1, last + 1))
def way(double, touch, push=0.0):
    learn, got = N.learn, {}
    class Until(dict):
        def __setitem__(self, t, x):
            super().__setitem__(t, x)
            if t == last: raise P.Stop
    keep, seen, start = {}, Until(), None
    net = L.Network
    class Pushed(net):
        def __init__(self, *a):
            super().__init__(*a)
            if push:
                g = torch.Generator().manual_seed(5)
                with torch.no_grad():
                    for p in self.parameters(): p.mul_(1 + push * (2 * torch.rand(p.shape, generator=g) - 1))
    L.Network = Pushed
    try: learn(L.Game(path), [1, 2], 1000, o | dict(touch=touch, double=double), policies, mixed, keep, {}, keep_at=marks, kept_seen=seen)
    except P.Stop: pass
    finally: L.Network = net
    return keep, seen
w = {"d0": way(1, 0), "d1": way(1, 1), "s0": way(0, 0), "s1": way(0, 1), "s0 pushed 1e-7": way(0, 0, 1e-7), "d0 pushed 1e-7": way(1, 0, 1e-7), "d0 pushed 1e-10": way(1, 0, 1e-10)}
for a, b in (("d0", "d1"), ("s0", "s1"), ("d0", "s0"), ("d0", "s1"), ("s0", "s0 pushed 1e-7"), ("d0", "d0 pushed 1e-7"), ("d0", "d0 pushed 1e-10")):
    for r in (0, 1):
        print(f"{a:>4} {b:<16} seed {r + 1}: " + " ".join(f"{(w[a][0][t][r] - w[b][0][t][r]).abs().max().item():.0e}/{int((w[a][1][t][r] - w[b][1][t][r]).abs().sum())}" for t in marks))
