"""Topic 82, the coordinator's recount from the kept policies, written before any fresh game was trained: the plan's words with own scorer (t79_own, t83_own, t79_recount's reading of a run).
    python experiments/t82_recount.py known            the plan's stored table (eight dice, plain network and table at 0.045)
    python experiments/t82_recount.py word [ARM]       the word for t82/parts' network (default: the first arm found at pull 0.045) against t79/parts' P and tP on the same games"""
import glob, json, os, re, sys
from pathlib import Path
ARGS, sys.argv = sys.argv[1:], [sys.argv[0], "none"]                         # the modules below read the command line when imported
import numpy as np, pandas as pd
import t79_recount as R
T, H, FLOOR = R.T, R.H, 1e-4


def sunk_only(g, q):
    """the look-ahead's jump (bar 0.08) only where the move it goes to has under 0.1%"""
    a = g.look(q)[2]; l = np.where(g.ok, a, -np.inf); b = l.argmax(1); go = g.two & (l.max(1) > .08) & (q[np.arange(g.n), b] < 1e-3); x = q.copy(); x[go] = 0; x[go, b[go]] = 1; return R.win(g, x, q)


def read(path, stem, pull=.045, foe=None):
    g = T.Game(path); s = R.policies(g, stem); P = None if foe is None else R.policies(g, foe); out = []
    for seed in sorted({k[1] for k in s}):
        end = max(k[2] for k in s if k[1] == seed); q = s.get(("avg", seed, end), s["last", seed, end]); out.append(dict(seed=seed, **R.one(g, s, seed, pull, None if P is None else P["avg", seed, 1000]), by_sunk=sunk_only(g, q)))
    return out


def word(new, old, tab):
    """games x seeds tables of (error, ahead, by_sunk)"""
    m = {k: x.groupby("game")[["error", "ahead", "by_sunk"]].mean() for k, x in (("new", new), ("old", old), ("tab", tab))}; geo = lambda a, b: np.exp(np.log(np.maximum(a, FLOOR) / np.maximum(b, FLOOR)).mean()); r = np.log(np.maximum(m["new"].ahead, FLOOR) / np.maximum(m["old"].ahead, FLOOR)); h = 2.353 * r.std(ddof=1) / 2
    look, err, tabs, by = geo(m["new"].ahead, m["old"].ahead), np.exp(np.log(m["new"].error / m["old"].error).mean()), np.exp(np.log(m["new"].error / m["tab"].error).mean()), m["new"].by_sunk.sum() / m["new"].ahead.sum()
    print(f"look-ahead's win: mean {m['new'].ahead.mean():.4f}, worst game {m['new'].ahead.max():.4f}; over the plain network's {look:.2f} ({np.exp(r.mean() - h):.2f} to {np.exp(r.mean() + h):.2f}); by sunk moves {by:.2f} | whole error over the plain network's {err:.2f}, over the table's {tabs:.2f}")
    if m["new"].ahead.mean() <= .005 and m["new"].ahead.max() <= .01 and tabs <= 2: return "none"
    if look > .5: return "the same" if by > .3 else "another"
    return "another" if err > .67 else "less"


if __name__ == "__main__":
    if ARGS[0] == "known":
        for name, tail in (("plain network", "-net"), ("table", "-table")): d = pd.DataFrame([dict(game=f, **r) for f in sorted(glob.glob(str(H / "t72/parts/liars_dice_4*-net.json"))) if os.path.exists(f[:-9] + tail + ".json") for r in read(str(H / "t72/games" / (Path(f).name[:-9] + ".json")), f[:-9] + tail)]); print(name, len(d), d.drop(columns=["game", "seed"]).mean().round(4).to_dict(), "by sunk, share", round(d.by_sunk.sum() / d.ahead.sum(), 2))
    else:
        files = sorted(glob.glob(str(H / "t82/parts/*.f64"))); arms = sorted({re.match(r"(.+?_noise_[\d.]+_\d+)-(.+)$", Path(f).stem)[2] for f in files}); arm = ARGS[1] if ARGS[1:] else arms[0]; pull = float(ARGS[2]) if ARGS[2:] else .045; print("arms:", arms, "| read:", arm, "pull", pull); rows = []
        for f in files:
            game, a = re.match(r"(.+?_noise_[\d.]+_\d+)-(.+)$", Path(f).stem).groups()
            if a != arm: continue
            for who, stem, p in ((arm, f[:-4], pull), ("P", str(H / "t79/parts" / f"{game}-P"), .045), ("tP", str(H / "t79/parts" / f"{game}-tP"), .045)): rows += [dict(who=who, game=game.split("_")[-1], **r) for r in read(str(H / "t79/games" / f"{game}.json"), stem, p, None if who == "P" else str(H / "t79/parts" / f"{game}-P"))]
        d = pd.DataFrame(rows); d.to_csv(R.OUT.with_name(f"t82-own-{arm}.csv"), index=False); print(d.drop(columns=["seed"]).groupby(["who", "game"]).mean(numeric_only=True).round(4).to_string()); w = {k: d[d.who == k] for k in (arm, "P", "tP")}; print("the word:", word(w[arm], w["P"], w["tP"])); both = w[arm].merge(w["P"], on=["game", "seed"], suffixes=("", "_P")); print("runs with a look-ahead's win over 0.01:", int((w[arm].ahead > .01).sum()), "of", len(both), "| over twice the plain network's error:", int((both.error > 2 * both.error_P).sum()))
