"""Topic 79, the coordinator's own code, first part: how often a move is asked, counted on stored runs before anything is run. Written from the plan's words, with its own reader of the game files (worths by differences: what the play earns
if one place always makes the move), not from draft f's or the analysis session's scripts.
    python experiments/t79_own.py asked        stored dice and cards: asked, sunk when asked, back; also with other ways to define them
    python experiments/t79_own.py stuck        what the way-back gate starts from: stuck moves of the stored last weights at pass 1,000"""
import glob, json, sys
from pathlib import Path
import numpy as np
H = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab"); GAMES = 49_880


class Game:
    def __init__(s, path):
        g = json.load(open(path)); s.n, s.A = len(g["player"]), g["actions"]; s.p = np.array(g["player"]); s.ok = np.zeros((s.n, s.A), bool)
        for i, moves in enumerate(g["legal"]): s.ok[i, moves] = True
        s.c = np.array(g["chance"], float); u = np.array(g["value"], float); s.u = 2 * u / np.ptp(u); s.own = [[list(z[p]) for z in g["own"]] for p in (0, 1)]
        depth = max(len(x) for o in s.own for x in o); s.path = np.full((2, len(s.c), depth), s.n * s.A)                       # each ending's moves of each seat, in their order; the last slot is empty
        for p in (0, 1):
            for z, x in enumerate(s.own[p]): s.path[p, z, :len(x)] = x
        assert all((s.p[np.array(x, int) // s.A] == p).all() for p in (0, 1) for x in s.own[p])
        s.two = s.ok.sum(1) > 1; s.even = s.ok / s.ok.sum(1, keepdims=True); assert abs((s.c * np.append(s.even.ravel(), 1.0)[s.path].prod((0, 2))).sum() - 1) < 1e-9      # chance stands by ending: only with the play does it sum to 1

    def look(s, q):
        """visits a game, each move's worth less the play's; both given that the place is reached"""
        f = np.append(q.ravel(), 1.0); steps = f[s.path]; reach = steps.prod(2); V, L = np.zeros(s.n), np.zeros((s.n, s.A)); W = np.zeros((s.n, s.A)); D = np.zeros((s.n, s.A))
        for p in (0, 1):
            pay = s.c * reach[1 - p] * (s.u if p == 0 else -s.u); come = s.c * reach[1 - p]
            for d in range(s.path.shape[2]):
                x = s.path[p, :, d]; on = x < s.n * s.A; before, after = steps[p, on, :d].prod(1), steps[p, on, d + 1:].prod(1); np.add.at(W.reshape(-1), x[on], pay[on] * before * after); np.add.at(D.reshape(-1), x[on], come[on] * before * after)
        visits = (D * q).sum(1); per = np.where(s.ok & (D > 0), W / np.where(D > 0, D, 1), 0)                                       # every legal move leads on, so D is the same for all of a place's moves
        return visits * GAMES, per, np.where(s.ok, per - (per * q).sum(1, keepdims=True), np.nan)


def runs(game, stem):
    m = json.load(open(f"{stem}.json")); x = np.fromfile(f"{stem}.f64").reshape(len(m["index"]), -1, game.n, game.A)[:, 0]; names = {i[0] for i in m["index"]}; last = "net" if "net" in names else "last"; out = {}
    for (who, seed, t), q in zip((i[-3:] for i in m["index"]), x):
        if who == last: out.setdefault(int(seed), {})[int(t)] = np.where(game.ok, q, 0)
    return out


def rest(game, copy, per, pull):
    z = np.where(game.ok, np.log(np.where(game.ok, .95 * copy + .05 * game.even, 1)) + per / pull, -np.inf); z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


J = lambda pattern, cut, folder: [(H / folder / (Path(f).name[:-cut] + ".json"), f[:-5]) for f in sorted(glob.glob(str(H / pattern)))]
sd = lambda f: Path(f).stem.split("_")[2]
SETS = [("dice, PPO", J("t72/parts/liars_dice_4*-net.json", 9, "t72/games"), .045), ("dice, pull 0.25", J("f8/parts/liars_dice_4*-S-net.json", 11, "t72/games"), .25), ("dice, table", J("t72/parts/liars_dice_4*-table.json", 11, "t72/games"), .045)] + [
    (f"cards, {w}", [(Path(f), str(H / f"t61/parts/{sd(f)}-{a}")) for f in sorted(glob.glob(str(H / "t61/games/*.json")))], pull) for w, a, pull in (("PPO", "a", .045), ("pull 0.1", "b", .1), ("table", "ta", .045))]
if sys.argv[1:] == ["asked"]:
    print("asked a run (runs' range); then sunk under 0.1%; then of the sunk ones back / (back + still 0.08 ahead) and of all sunk ones | other ways: asked with 0.10 and 0.05, with 1 visit, by weight (visits x lead); a RARE move whose rest rises over 1%")
    for name, files, pull in SETS:
        R, z = [], np.zeros(4)
        for path, stem in files:
            g = Game(path)
            for q in runs(g, stem).values():
                x = {t: g.look(q[t]) for t in range(100, 1001, 100)}; r = np.zeros(6); two = g.two[:, None]
                for t in range(200, 1001, 100):
                    (_, _, a), (n, per, b) = x[t - 100], x[t]; enough = two & (n >= 10)[:, None]; ask = enough & (a <= -.15) & (b >= .08); low = ask & (q[t] < 1e-3); r[:2] += ask.sum(), low.sum(); r[2] += (enough & (a <= -.10) & (b >= .05)).sum(); r[3] += (two & (n >= 1)[:, None] & (a <= -.15) & (b >= .08)).sum(); r[4] += (np.where(ask, b, 0) * n[:, None]).sum()
                    if t > 200: r[5] += (enough & (rest(g, q[t - 200], x[t - 100][1], pull) < 1e-3) & (rest(g, q[t - 100], per, pull) >= .01) & (q[t] < 1e-3)).sum()
                    if t < 1000: n2, per2, c = x[t + 100]; back = low & (q[t + 100] >= rest(g, q[t], per2, pull) / 10) & (c > 0); still = low & ~back & (c > .08); z += back.sum(), still.sum(), low.sum(), 0
                R.append(r)
        R = np.array(R); m = R.mean(0); print(f"{name:16s} {len(R):2d} runs: {m[0]:5.1f} ({R[:, 0].min():.0f} to {R[:, 0].max():.0f}), sunk {m[1]:5.1f}, back {z[0] / max(z[0] + z[1], 1):.2f} of {z[0] + z[1]:.0f}, {z[0] / max(z[2], 1):.2f} of {z[2]:.0f} | {m[2]:.1f}, {m[3]:.1f}, {m[4]:.0f}, {m[5]:.1f}")
else:
    used = ("66294", "68386")
    dice = [j for j in SETS[0][1] if used[0] not in j[1]][:4]; cards = [(Path(f), str(H / f"t69/parts/{sd(f)}-a")) for f in sorted(glob.glob(str(H / "t69/games/signal*.json"))) if used[1] not in f][:4]
    for name, files in (("dice", dice), ("cards", cards)):
        for path, stem in files:
            g = Game(path); out = []
            for q in runs(g, stem).values(): n, per, a = g.look(q[1000]); stuck = (g.two & (n >= 10))[:, None] & (a > .08) & (q[1000] < rest(g, q[1000], per, .045) / 10); out.append((int(stuck.sum()), int((stuck & (q[1000] < 1e-3)).sum()), len(set(np.nonzero(stuck)[0]))))
            print(name, Path(stem).name, "weights kept:", Path(stem + ".pt").exists(), "| by seed: stuck, of them under 0.1%, places", out, "| moves a place", round(g.ok.sum(1)[g.two].mean(), 1))
