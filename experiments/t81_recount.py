"""Topic 81, the coordinator's recount from the kept plays, written before any fresh game was scored. Own scorer (t79_own, t83_own); the solve once more with the draft's solver (d_turn.py), which the helper's code doesn't use.
    python experiments/t81_recount.py plays FOLDER       every kept player: what a perfect answer wins from it over what it wins from the network N, and its win against the other seed's network over N's own; then the plan's lines
    python experiments/t81_recount.py solve FOLDER [TEXT]    S with exact worths solved anew from N, beside the kept S; only files whose names hold TEXT"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ARGS, sys.argv = sys.argv[1:], [sys.argv[0], "none"]                         # both modules read the command line when imported
import t79_own as G, t83_own as O
H = G.H; OUT = Path("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b11/t81-own.csv")
stem = lambda name: name.replace("-", "_").replace("+", "_").replace(":", "_").replace("=", "_")
where = {Path(f).stem: f for d in ("t72/games", "t69/games", "t61/games", "t79/games", "t81/games") for f in glob.glob(str(H / d / "*.json"))}


def win(g, q, foe):
    """q's mean result against foe, mean of both seats"""
    a, b = (np.append(x.ravel(), 1.0)[g.path].prod(2) for x in (q, foe)); return ((g.c * g.u * a[0] * b[1]).sum() - (g.c * g.u * b[0] * a[1]).sum()) / 2


def kept(folder, text=""):
    for f in sorted(glob.glob(folder + "/*.f64")):
        if text not in f: continue
        m = json.load(open(f[:-4] + ".json")); path = where.get(stem(m["game"])); yield m, path, np.fromfile(f).reshape(len(m["index"]), *m["shape"])


if __name__ == "__main__":
    what, folder, *text = ARGS
    if what == "plays":
        rows, nets, last, g = [], {}, None, None; files = list(kept(folder))
        for m, _, P in files: nets[m["game"], m["arm"], m["seed"]] = P[m["index"].index("N")]
        for m, path, P in files:
            if path != last: g, last = G.Game(path), path
            N = nets[m["game"], m["arm"], m["seed"]]; foe = nets.get((m["game"], m["arm"], 3 - m["seed"])); assert (P[m["index"].index("N")] == N).all(); e = O.best(g, np.where(g.ok, N, 0)); w = None if foe is None else win(g, N, foe)
            for who, q in zip(m["index"], P):
                q = np.where(g.ok, q, 0); assert np.abs(q.sum(1) - 1).max() < 1e-6, (m, who); rows.append(dict(family=m["family"], arm="P" if m["arm"].endswith("P") else "S", game=m["game"], seed=m["seed"], worths=m["worths"], who=who, net=e, error=O.best(g, q), gain=np.nan if foe is None else win(g, q, foe) - w))
        d = pd.DataFrame(rows); d["ratio"] = d.error / d.net; d.to_csv(OUT, index=False); d["log"] = np.log(d.ratio); d = d[d.who != "N"]
        t = d.groupby(["arm", "worths", "who", "family"]).agg(runs=("log", "size"), times=("log", lambda x: np.exp(x.mean())), over125=("ratio", lambda x: (x > 1.25).sum()), worst=("ratio", "max"), wins_more=("gain", lambda x: (x > 0).sum()), gain=("gain", "mean"))
        t["harder"] = (t.times <= .8) & (t.over125 <= 1); t["free win"] = (t.times <= 1) & (t.over125 <= 1) & (t.wins_more >= 6); print(t.round(3).to_string())
    else:
        os.chdir("C:/Users/Sam/repos/claude-scratch"); sys.path.insert(0, "research_topics_11/candidates/d-scripts"); sys.dont_write_bytecode = True; import d_turn as T
        for m, path, P in kept(folder, *text):
            if m["worths"] != "exact": continue
            g = T.Turn(path); N, S = (np.where(g.ok, P[m["index"].index(k)], 0) for k in ("N", "S")); e = g.best(N); q, gap, _ = g.solve(N, .01, "luck", True)
            print(f"{m['game'][:44]:44} {m['arm']} {m['seed']}: network {e:.4f}, kept S {g.best(S) / e:.4f}, solved anew {g.best(q) / e:.4f}, largest difference of a chance {np.abs(q - S).max():.1e}, gap {np.max(gap):.0e}", flush=True)
