"""Topic 68, counted again by the coordinator with own code: error, hidden and stricter hidden error under every disguise, from the stored policies and the game files alone. Payoffs of range 2, both seats together.
    python experiments/t68_own.py old      topic 52's signal networks (known: 0.027 and 0.082; stricter 0.081)
    python experiments/t68_own.py score    round 800 of every finished network, last and averaged weights -> HOME/own.csv. Prints no result
    python experiments/t68_own.py lines    P1 and P2. Refuses before all 144 networks are in"""
import t68_core as K
import glob, json, os, re, sys, time
import numpy as np, pandas as pd
import ctypes; ctypes.WinDLL("kernel32").SetPriorityClass(ctypes.c_void_p(-1), 0x40)
OUT = K.HOME / "own.csv"
class G:
    def __init__(s, path):
        g = json.load(open(path)); s.A, s.n = g["actions"], len(g["player"]); s.N = s.n * s.A; s.up = np.array(g["before"]); s.pl = np.array(g["player"]); v = np.array(g["value"], float); s.cv = np.array(g["chance"], float) * v * 2 / (v.max() - v.min())
        s.ok = np.zeros((s.n, s.A), bool)
        for i, l in enumerate(g["legal"]): s.ok[i, l] = True
        s.last = [np.array([o[p][-1] if o[p] else s.N for o in g["own"]]) for p in (0, 1)]; d = np.zeros(s.n, int)
        for i in range(s.n):
            b = s.up[i]
            while b >= 0: d[i] += 1; b = s.up[b // s.A]
        s.order = np.argsort(d, kind="stable"); s.sort = [np.argsort(l, kind="stable") for l in s.last]; s.cut = [np.unique(s.last[p][s.sort[p]], return_index=True) for p in (0, 1)]
    def reach(s, q):                                        # own chance of every slot, q: places x moves x disguises
        r = np.ones((s.N + 1, q.shape[2]))
        for i in s.order: r[i * s.A:i * s.A + s.A] = q[i] * (r[s.up[i]] if s.up[i] >= 0 else 1.0)
        return r
    def gains(s, q, *allow):
        r = s.reach(q); out = np.zeros((len(allow), q.shape[2]))
        for p in (0, 1):
            x = (s.cv * (1 - 2 * p))[:, None] * r[s.last[1 - p]]; base = np.zeros((s.N + 1, q.shape[2])); slot, at = s.cut[p]; base[slot] = np.add.reduceat(x[s.sort[p]], at, 0)
            for k, a in enumerate(allow):
                acc = base.copy()
                for i in s.order[::-1]:
                    if s.pl[i] == p: b = np.where(a[i], acc[i * s.A:i * s.A + s.A], -np.inf).max(0); acc[s.up[i] if s.up[i] >= 0 else s.N] += b
                out[k] += acc[s.N]
        return out
    def measure(s, x):                                      # x: disguises x places x moves
        q = np.where(s.ok, x, 0).transpose(1, 2, 0); full = np.repeat(s.ok[:, :, None], q.shape[2], 2); low = q < 1e-3; e, o, t = s.gains(q, full, full & ~low, full & ~(low.sum(2) >= .9 * q.shape[2] - 1e-9)[:, :, None])
        return dict(err=e.mean(), hidden=(e - o).mean(), strict=(e - t).mean())
def policies(stem):
    j = json.load(open(stem + ".json")); return j, np.memmap(stem + ".f64", float, "r").reshape(j["shape"])
def old():
    r = []; t0 = time.process_time()
    for f in sorted(glob.glob(str(K.T52 / "parts/signal*-g4000-w64-p1-trunk.json"))):
        name, wear = os.path.basename(f).split("-")[:2]; g = G(K.T52 / f"games/{name}.json"); j, P = policies(f[:-5])
        r += [dict(wear=wear, who=i[2], **g.measure(P[k])) for k, i in enumerate(j["index"]) if i[-1] == 800]
    print(pd.DataFrame(r).groupby(["wear", "who"]).mean().round(4))
def score():
    have = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["part"]); rows = [have]
    for f in sorted(glob.glob(str(K.PARTS / "*.csv"))):
        stem = f[:-4]; name, wear, pull = os.path.basename(stem).rsplit("-", 2)
        if wear == "table" or os.path.basename(stem) in set(have.part): continue
        with K.turn(20): g = G(K.HOME / f"games/{name}.json"); j, P = policies(stem); rows.append(pd.DataFrame([dict(part=os.path.basename(stem), game=name, wear=wear, pull=int(pull), set=i[0], who=i[1], seed=i[2], **g.measure(P[k])) for k, i in enumerate(j["index"]) if i[3] == 800]))
        pd.concat(rows).to_csv(OUT, index=False)
    print(len(pd.concat(rows)), "lines")
def lines():
    d = pd.read_csv(OUT); own = d[d.set == "own"]; assert len(own) == 288 and own.part.nunique() == 72 and d.game.nunique() == 12; fam = np.array([g.split("_")[0] for g in sorted(d.game.unique())]); rng = np.random.default_rng(6801); B = np.hstack([rng.choice(np.flatnonzero(fam == f), (20000, 6)) for f in np.unique(fam)])
    for who in ("avg", "last"):
        t = own[own.who == who].pivot_table(index="game", columns=["wear", "pull"], values=["err", "hidden", "strict"]).sort_index(); print("\n" + who, "| means\n", t.mean().unstack([0]).round(4).to_string()); b = lambda x: np.quantile(x, [.05, .95]).round(4).tolist()
        for m in ("hidden", "strict"):
            x = (t[m, "new", 45] - t[m, "64", 45]).values; lo, hi = t[m, "new", 45].values, t[m, "new", 100].values; o = (t[m, "64", 45] - t[m, "one", 45]).values
            print(f"{m}: P1 new - 64 {x.mean():+.4f} {b(x[B].mean(1))}, by family {[(f, round(x[fam == f].mean(), 4)) for f in np.unique(fam)]}, by game {x.round(3).tolist()} | P2 pull 0.1 over 0.045 {hi.mean() / lo.mean():.3f} {b(hi[B].mean(1) / lo[B].mean(1))} | 64 - one {o.mean():+.4f} {b(o[B].mean(1))}")
if __name__ == "__main__":
    if sys.argv[1] == "old":
        with K.turn(40): old()
    else: dict(score=score, lines=lines)[sys.argv[1]]()
    print("%.0f core-seconds" % time.process_time())
