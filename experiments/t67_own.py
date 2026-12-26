"""Topic 67, counted again by the coordinator: part 1 from the stored policies by trying all pure answers (game written down anew from the plan), part 2 from the raw files of the runs
    python experiments/t67_own.py"""
import ctypes, glob, itertools, re
ctypes.WinDLL("kernel32").SetPriorityClass(ctypes.c_void_p(-1), 0x40)
import numpy as np, pandas as pd
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t67/"; SEED = {"A": (.5, .6, 4.8e-5), "B": (.5, .6, 4.8e-5), "C": (.5, .85, 1.48e-4), "D": (.5, .6, 4.8e-3), "E": (4.8e-5, .6, .5)}; COM = {"alike": (.777, .5), "low": (1 / 15, .1)}
def pay(b, c, a, s): return s * (c + (1 - c) * a) + (1 - s) * (b * (-c + (1 - c) * a) - (1 - b) * a)      # to player 1: bluff chance b, call chance c
def err(b, c, a, s): return (np.maximum(pay(0, c, a, s), pay(1, c, a, s)) - np.minimum(pay(b, 0, a, s), pay(b, 1, a, s))) / 2
rng = np.random.default_rng(67)
for f in sorted(glob.glob(H + "parts/table-*.f64")):
    if ".avg." in f: continue
    _, cell, com = re.split(r"[\\/]", f)[-1][:-4].split("-"); k, a, s = SEED[cell]; a0, s0 = COM[com]; out = []
    for g, first in ((f, 520), (f[:-4] + ".avg.f64", 520)):
        P = np.fromfile(g).reshape(20, -1, 4); n = P.shape[1]; P = P[:, n - 1000 + first - 1:] if n >= 481 else P; assert P.shape[1] == 481
        e0, e1 = (1 - k) * err(P[..., 0], P[..., 1], a0, s0), k * err(P[..., 2], P[..., 3], a, s); e = (e0 + e1).mean(1); b = e[rng.integers(0, 20, (5000, 20))].mean(1)
        out.append("%.5f (%.5f to %.5f; seeds %.5f to %.5f), seldom part %.1e, call %.3f, call under half of right in %.0f%%" % (e.mean(), *np.quantile(b, [.05, .95]), e.min(), e.max(), e1.mean(), P[..., 3].mean(), 100 * (P[..., 3] < a / (1 + a)).mean()))
    print(cell, com, "| last:", out[0], "| averaged:", out[1])
X = []
for f in glob.glob(H + "dice/*.csv"):
    d = pd.read_csv(f); w = "one" if "_one_" in f else "every"; assert len(d) == 9, f; X += [(d.game[0], w, int(f[:-4].split("_")[-1]), j, x) for j, x in enumerate(d.sort_values("target" if "target" in d else "touches").nash_conv)]
d = pd.DataFrame(X, columns=["game", "way", "seed", "j", "nc"]); print(len(d) // 9, "runs,", d.game.nunique(), "games"); L = np.log(d.nc).groupby([d.game, d.way, d.j]).mean().unstack("way"); R = np.exp(L.one - L.every).unstack("j"); top = R.max(axis=1)
for S in (4, 3, 2):
    m = [g for g in top.index if g.startswith(f"liars-dice:{S}+")]; g = np.exp(np.log(top[m]).mean()); p = top[f"liars-dice:{S}"]; r = np.exp(np.log(R.loc[m]).mean()); print(f"S={S}: with the loss {g:.2f} (copies {sorted(top[m].round(2))}), plain {p:.2f}, times {g / p:.2f}; geometric mean of copies by reading {r.round(2).tolist()}; largest of those {r.max():.1f}")
