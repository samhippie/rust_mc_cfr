"""Topic 102, part 2, seen afterwards (no line): is the solve with a picture better than drawing by lot between the safe solve S0 and the jump on the same picture, how small would p have to be to stay safe, and what does the free half alone cost (p = 1)?
    python t102_dial_after.py solve     p = 0.1, 0.25 and 1 with the true picture F1000 (helper's solver, his tests cover it) -> t102/after/
    python t102_dial_after.py read      own count. MIX w: before the game a lot picks the jump J-F1000 with chance w, else S0; as one player (each place's play weighed by how often each of the two comes there by its own moves)"""
import json, os, sys
import numpy as np
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t102/"
if sys.argv[1] == "solve":
    import t102_dial_run as R
    for game in R.games():
        g = R.D.Game(R.K.file(game)); nets = None
        for s in R.SEEDS:
            out = R.C.Path(H + "after") / R.stem(R.D.HOME, game, s).name
            if R.there(out): continue
            nets = nets or R.networks(game, g); x, z = {}, {}
            for p in (10, 25, 100): x[f"S{p}-F1000"], z[f"S{p}-F1000"] = g.dial(nets[s, 1000], nets[3 - s, 1000], p / 100)
            out.parent.mkdir(exist_ok=True); R.save(out, x, z, game=R.K.file(game).as_posix(), arm=R.ARM, seed=s); print(out.name[:40], {k: R.settled(v)[3:] for k, v in z.items()}, flush=True)
    sys.exit()
import b12_lib as L
from t102_dial_recount import V, B, names, win, load, gm, FAMS


def own(g, q):
    """chance of a place by the seat's own moves"""
    r = np.ones(g.n)
    for k in range(1, g.step.max() + 1): at = np.flatnonzero(g.step == k); up = g.before[at]; r[at] = r[up // g.A] * q[up // g.A, up % g.A]
    return r


def mix(g, a, b, w):
    x, y = (1 - w) * own(g, a), w * own(g, b); t = x + y; return np.where(t[:, None] > 0, (x[:, None] * a + y[:, None] * b) / np.maximum(t, 1e-300)[:, None], a)


WS = np.linspace(0, 1, 21); P = ("S0", "S10-F1000", "S25-F1000", "S50-F1000", "S75-F1000", "S100-F1000", "J-F1000"); out = {}
for name, s, path, x, _ in load():
    f = H + "after/" + os.path.basename(path)[:-5] + f"-P-{s}"; j = json.load(open(f + ".json")); x = x | dict(zip(j["index"], np.fromfile(f + ".f64").reshape(len(j["index"]), *j["shape"]))); g = L.Game(path); x = {k: np.where(g.ok, q, 0) for k, q in x.items()}; base, n0 = g.loss(x["N"])[0], win(g, x["N"], x["F1000"])
    out[name, s] = [(g.loss(x[k])[0] / base, win(g, x[k], x["F1000"]) - n0) for k in P], [(lambda q: (g.loss(q)[0] / base, win(g, q, x["F1000"]) - n0))(mix(g, x["S0"], x["J-F1000"], w)) for w in WS]
    for m, w in ((out[name, s][1][0], 0), (out[name, s][1][-1], -1)): assert abs(m[0] - out[name, s][0][w][0]) < 1e-9 and abs(m[1] - out[name, s][0][w][1]) < 1e-9
for fam in FAMS:
    a, m = (np.array([[out[n, s][i] for s in (1, 2)] for n in names[fam]]) for i in (0, 1)); safe = lambda z: np.exp(np.log(z[..., 0]).mean(1)); jump = a[:, :, -1, 1].sum(); curve = np.array([(gm(safe(m[:, :, i])), m[:, :, i, 1].sum() / jump) for i in range(len(WS))])
    print(f"\n{fam}: best answer over the network's (games over 1.25), part of the jump's gain | by lot with the same gain: best answer, and by game the solve over the lot")
    for i, k in enumerate(P):
        z, h = safe(a[:, :, i]), a[:, :, i, 1].sum() / jump; w = np.interp(h, curve[:, 1], WS); lot = np.array([[np.interp(w, WS, m[n, s, :, 0]) for s in (0, 1)] for n in range(len(m))]); r = np.log(z) - np.log(lot).mean(1)
        print(f"  {k:10s} {gm(z):.3f} ({(z > 1.25).sum()}), {h:+.2f}, gain a game {a[:, :, i, 1].mean():+.4f} | lot {w:.2f}: {np.exp(np.log(lot).mean()):.3f}, solve over lot {L.text(L.band(r))}, better on {(r < 0).sum()} of 8")
    print("  the most the lot wins while a best answer wins at most the network's:", f"{np.interp(1, curve[:, 0], curve[:, 1]):.2f} of the jump's gain", "| lots", " ".join(f"{w:.2f}: {c[0]:.2f} {c[1]:+.2f}," for w, c in list(zip(WS, curve))[::4]))
