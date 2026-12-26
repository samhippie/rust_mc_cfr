"""Topic 65, step 1, counted again by the coordinator with own code: scorer from the game file, ridge regression and draws (other random numbers, 2 split by place and 1 by pair). Shares with the subagent only the stored policies, the lock and the quiet hours.
    python experiments/t65_own.py        -> F:/.../t65/own.csv and the odds with bands by redrawing the 20 games"""
import t65_core as C
import glob, json, os, re, sys
import numpy as np, pandas as pd
OUT = C.T65 / "own.csv"
class G:
    def __init__(s, path):
        t = open(path).read(); g = json.JSONDecoder().raw_decode(t)[0] if t.lstrip().startswith("{") else None
        s.A, s.n, s.pl, s.up = g["actions"], len(g["player"]), np.array(g["player"]), np.array(g["before"]); N = s.N = s.n * s.A
        s.ok = np.zeros((s.n, s.A), bool)
        for i, l in enumerate(g["legal"]): s.ok[i, l] = True
        s.c, v = np.array(g["chance"], float), np.array(g["value"], float); s.v = v * 2 / (v.max() - v.min()); s.x = np.array(g["inputs"], float).reshape(s.n, -1)
        L = max(len(o) for e in g["own"] for o in e); s.w = [np.array([e[p] + [N] * (L - len(e[p])) for e in g["own"]]) for p in (0, 1)]; s.m = [np.array([len(e[p]) for e in g["own"]]) for p in (0, 1)]
        s.d = np.zeros(s.n, int)
        for i in range(s.n):
            b = s.up[i]
            while b >= 0: s.d[i] += 1; b = s.up[b // s.A]
    def best(s, q, allow):
        f = np.append(q.ravel(), 1.0); tot = 0.0
        for p in (0, 1):
            x = s.c * s.v * (1 - 2 * p) * f[s.w[1 - p]].prod(1); acc = np.zeros(s.N + 1); last = np.where(s.m[p] > 0, s.w[p][np.arange(len(x)), np.maximum(s.m[p] - 1, 0)], s.N); np.add.at(acc, last, x); root = acc[s.N]
            for d in range(s.d.max(), -1, -1):
                for i in np.flatnonzero((s.d == d) & (s.pl == p)):
                    b = max(acc[i * s.A + a] for a in range(s.A) if allow[i, a])
                    if s.up[i] < 0: root += b
                    else: acc[s.up[i]] += b
            tot += root
        return tot
    def forced(s, q):
        f = np.append(q.ravel(), 1.0); num, den, vis = np.zeros(s.N + 1), np.zeros(s.N + 1), np.zeros(s.n); R = [f[s.w[p]].prod(1) for p in (0, 1)]
        for p in (0, 1):
            for j in range(s.w[p].shape[1]):
                e = s.w[p][:, j]; k = e < s.N; after = f[s.w[p][:, j + 1:]].prod(1); m = s.c * R[1 - p] * after
                np.add.at(num, e[k], (m * s.v * (1 - 2 * p))[k]); np.add.at(den, e[k], m[k]); np.add.at(vis, e[k] // s.A, (s.c * R[0] * R[1])[k])
        with np.errstate(all="ignore"): Q = (num / den)[:-1].reshape(s.n, s.A)
        V = np.nansum(np.where(s.ok, q * np.nan_to_num(Q), 0), 1); I, a = np.nonzero(s.ok & (q < 1e-5) & (vis > 0)[:, None] & (den[:-1].reshape(s.n, s.A) > 1e-12)); return I, a, vis[I] / vis[I].sum(), Q[I, a] - V[I], V[I], q[I, a]
def ridge(X, y, Xn):
    c, d = X.mean(0), X.std(0) + 1e-9; iu = np.triu_indices(X.shape[1], 1)
    def big(Z): Z = np.clip((Z - c) / d, -4, 4).astype("f4"); return np.concatenate([np.ones((len(Z), 1), "f4"), Z, Z * Z, Z[:, iu[0]] * Z[:, iu[1]]], 1)
    M = big(X); H = (M.T @ M).astype(float); H.flat[len(H) + 1::len(H) + 1] += 300; b = np.linalg.solve(H, M.T @ y.astype("f4")); return big(Xn) @ b
def main():
    rng = np.random.default_rng(6501); rows = []
    for top, arms in (("t55", "ade"), ("t61", ("a", "s", "x", "x20"))):
        for path in sorted(glob.glob(str(C.DATA / top / "games/*.json"))):
            with C.turn(C.T65, 40):
                g, s = G(path), re.search(r"seed_(\d+)", os.path.basename(path))[1]; vary = g.x[:, g.x.std(0) > 0]
                for arm in arms:
                    j = json.load(open(C.DATA / top / f"parts/{s}-{arm}.json")); P = np.fromfile(C.DATA / top / f"parts/{s}-{arm}.f64").reshape(-1, g.n, g.A)
                    for i, q in zip(j["index"], P):
                        if not (i[-3] == "avg" and i[-1] == 1000): continue
                        e = g.best(q, g.ok); h = e - g.best(q, g.ok & (q >= 1e-3)); I, a, w, gain, V, qq = g.forced(q); sd = np.sqrt(1.15 ** 2 - (w @ gain ** 2 - (w @ gain) ** 2)); row = dict(top=top, game=s, arm=arm, seed=i[-2], error=e, hidden=h, cases=len(I), whole=-(w @ gain))
                        for name in ("place", "place2", "pair"):
                            t = np.searchsorted(np.cumsum(w) / w.sum(), rng.random(27500)); y = gain[t] + sd * rng.standard_normal(27500); X = np.column_stack([vary[I[t]], a[t][:, None] == np.arange(g.A), np.log10(np.maximum(qq[t], 1e-20)), V[t]]); X = np.column_stack([X, rng.standard_normal((27500, 39 - X.shape[1]))])
                            half = rng.random(27500) < .5 if name == "pair" else (rng.random(g.n) < .5)[I[t]]; L = []
                            for tr, te in ((half, ~half), (~half, half)): f = ridge(X[tr], y[tr], X[te]); L.append(-y[te][np.argsort(-f)[:len(f) // 10]].mean())
                            row[name] = np.mean(L)
                        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT, index=False)
def odds():
    d = pd.read_csv(OUT); d["fault"] = d.hidden > .02; r = pd.read_csv(C.RESULTS / "t65-runs.csv"); r = r[r.top != "t53"].assign(game=lambda x: x.game.str.split("_").str[2].astype(int)); m = d.merge(r, on=["top", "game", "arm", "seed"], suffixes=("", "_s"))
    print(len(d), "runs,", d.fault.sum(), "with the fault; largest difference to the subagent's: error %.1e, hidden %.1e, loss of all %.1e, cases %d; fault differs in %d" % ((m.error - m.error_s).abs().max(), (m.hidden - m.hidden_s).abs().max(), (m.whole - m.loss).abs().max(), (m.cases - m.cases_s).abs().max(), (m.fault != m.fault_s).sum()))
    s = pd.read_csv(C.RESULTS / "t65-draws.csv"); s = s[s.top != "t53"].assign(game=lambda x: x.game.str.split("_").str[2].astype(int)).merge(d[["top", "game", "arm", "seed", "fault"]], on=["top", "game", "arm", "seed"])
    mine = pd.concat([d.assign(split="place", loss=d.place), d.assign(split="place", loss=d.place2), d.assign(split="pair", loss=d.pair)]); rng = np.random.default_rng(1); names = d.top + d.game.astype(str); U = names.unique()
    for who, x in (("own draws", mine), ("subagent's draws", s)):
        for sp in ("place", "pair"):
            y = x[x.split == sp]; b = np.digitize(y.loss, [.01, .13]); key = (y.top + y.game.astype(str)).map({u: i for i, u in enumerate(U)}).values; T = np.zeros((len(U), 2, 3)); np.add.at(T, (key, y.fault.astype(int).values, b), 1)
            o = lambda t: (t[..., 1, :] / t[..., 1, :].sum(-1, keepdims=True)) / np.maximum(t[..., 0, :] / t[..., 0, :].sum(-1, keepdims=True), 1e-9); B = o(T[rng.integers(0, len(U), (10000, len(U)))].sum(1)); q = np.quantile(B, [.05, .95], 0); t = T.sum(0)
            print(f"{who:17s} {sp:5s}", *["| %.1f%% / %.1f%% = %.2f (%.2f to %.2f)" % (100 * t[1, k] / t[1].sum(), 100 * t[0, k] / t[0].sum(), o(t)[k], q[0, k], q[1, k]) for k in range(3)])
if __name__ == "__main__":
    with C.job(C.T65, "own recount"):
        if not OUT.exists(): main()
        odds()
