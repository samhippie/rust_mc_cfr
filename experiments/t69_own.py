"""Topic 69, counted again by the coordinator with own code, from the stored policies and the game files alone. Written before any result was seen. Payoffs of range 2, both seats together.
    python experiments/t69_own.py old      arm a of topic 61's ten games (known from the first count: 3,691 gone, 415 turned, 1 back; 28 and 32 dropped on 68386; hidden 0.059)
    python experiments/t69_own.py lines    P1 to P4, the table, speed. Refuses before every part of all six games is in"""
import t69_core as K
import json, sys, time
import numpy as np, pandas as pd
from t68_own import G
N = 49880
class H(G):
    def __init__(s, path):
        super().__init__(path); g = json.load(open(path)); s.c = np.array(g["chance"], float); v = np.array(g["value"], float); s.v = v * 2 / (v.max() - v.min()); s.own = g["own"]
    def up_sum(s, p, x, r, q):                              # x: leaves x policies -> for every slot of p the sum of x after it, the own chances after it in it
        acc = np.zeros((s.N + 1, x.shape[1])); np.add.at(acc, s.last[p], x)
        for i in s.order[::-1]:
            if s.pl[i] == p and s.up[i] >= 0: acc[s.up[i]] += (acc[i * s.A:i * s.A + s.A] * q[i]).sum(0)
        return acc[:s.N].reshape(s.n, s.A, -1)
    def look(s, x):                                         # x: policies x places x moves -> visits (places x policies), worth (places x moves x policies)
        q = np.where(s.ok, x, 0).transpose(1, 2, 0); r = s.reach(q); mine = np.zeros((s.n, s.A, x.shape[0])); mass = mine.copy()
        for p in (0, 1):
            w = s.c[:, None] * r[s.last[1 - p]]; here = s.pl == p
            mass[here] = s.up_sum(p, w, r, q)[here]; mine[here] = s.up_sum(p, w * (s.v * (1 - 2 * p))[:, None], r, q)[here]
        start = np.array([r[u] if u >= 0 else np.ones(x.shape[0]) for u in s.up]); any_move = np.where(s.ok[:, :, None], mass, 0).max(1)
        return N * start * any_move, np.where(s.ok[:, :, None] & (mass > 0), mine / np.where(mass > 0, mass, 1), np.nan)
def part(seed, arm, folder=None, home=None):
    stem = str(folder / f"{seed}-{arm}") if folder else str(K.source(seed, arm)); j = json.load(open(stem + ".json")); g = H(K.C.json_of(seed, home=home or (K.T61 if seed == K.OLD else K.HOME)))
    x = np.fromfile(stem + ".f64").reshape(-1, g.n, g.A); at = {tuple(i): k for k, i in enumerate(j["index"])}; assert len(at) == len(x) and f"seed={seed}:" in j["game"].replace("_seed_", ":seed=").replace("_", ":") and (arm in ("ta", "a") or arm.startswith(("common-", "each-")) or j["inputs"] == (g.n if arm == "own" else 33))
    q = np.where(g.ok, x, 0).transpose(1, 2, 0); full = np.repeat(g.ok[:, :, None], len(x), 2); e, o = g.gains(q, full, full & (q >= 1e-3)); visits, worth = g.look(x); rows, tally = [], []
    top = np.sort(np.nan_to_num(worth, nan=-9), 1); lead = (visits >= 10) & (top[:, -2] > -9) & (top[:, -1] - top[:, -2] >= .1); best = np.nan_to_num(worth, nan=-9).argmax(1); there = np.arange(g.n)
    for (who, s, t), k in at.items():
        rows.append(dict(game=seed, arm=arm, who=who, seed=s, t=t, err=e[k], open=o[k], hidden=e[k] - o[k], lead=lead[:, k].sum(), drop=(lead[:, k] & (x[k][there, best[:, k]] < 1e-3)).sum()))
        if t != 300: continue
        gone = g.ok & (x[k] < 1e-3) & (visits[:, k] >= 10)[:, None]; good = np.zeros_like(gone)
        for u in range(400, 901, 100): m = at[who, s, u]; good[there[lead[:, m]], best[lead[:, m], m]] = True
        tally.append(dict(game=seed, arm=arm, who=who, seed=s, gone=gone.sum(), turned=(gone & good).sum(), back=(gone & good & (x[at[who, s, 1000]] >= .1)).sum()))
    return pd.DataFrame(rows), pd.DataFrame(tally)
def old():
    a, b = map(pd.concat, zip(*[part(s, "a", K.T61 / "parts", K.T61) for s in (68386, 78138, 68030, 86192, 34528, 89211, 30801, 52560, 33981, 51655)]))
    z = a[(a.who == "net") & (a.t == 1000)]; print(b[b.who == "net"].groupby("game", sort=False)[["gone", "turned", "back"]].sum().T.to_string()); print(b[b.who == "net"][["gone", "turned", "back"]].sum().to_dict(), "dropped on 68386:", z[z.game == 68386]["drop"].tolist(), "of", z[z.game == 68386].lead.tolist(), "hidden %.4f open %.4f" % (z.hidden.mean(), z.open.mean()), "drop/lead", z["drop"].sum(), z.lead.sum())
def lines():
    six = K.games(); need = [(s, a) for s in six for a in K.ARMS]; assert all((K.source(s, a).parent / f"{s}-{a}.csv").exists() for s, a in need), "not all in"
    a, b = map(pd.concat, zip(*[part(*n) for n in need])); rng = np.random.default_rng(6901); a.to_csv(K.HOME / "own.csv", index=False)
    B = {n: rng.integers(n, size=(20000, n)) for n in (5, 6)}; qu = lambda x: np.nanquantile(x, [.05, .95]).round(3).tolist()
    for who in ("net", "avg"):
        z = a[a.who == who]; f = lambda col, arm, t=1000, gs=six: z[(z.arm == arm) & (z.t == t)].groupby("game")[col].mean().reindex(gs).values
        print(f"\n== {who}"); print(z[z.t == 1000].pivot_table(index="game", columns="arm", values=["hidden", "open"]).reindex(six).round(4).to_string()); print(z[z.t.isin([100, 200, 300, 500, 1000])].groupby(["arm", "t"])[["err", "open", "hidden", "lead", "drop"]].mean().round(4).to_string())
        for name, gs in (("six games", six), ("fresh", six[1:])):
            for arm in ("exact", "own", "ta"):
                x, y = f("hidden", "a", gs=gs), f("hidden", arm, gs=gs); print(f"{name}: hidden, {arm} over a {y.mean():.4f} / {x.mean():.4f} = {y.mean() / x.mean():.3f} {qu(y[B[len(gs)]].mean(1) / x[B[len(gs)]].mean(1))}; open at 1,000 over a's {f('open', arm, gs=gs).mean() / f('open', 'a', gs=gs).mean():.2f}")
        y = b[b.who == who].groupby(["arm", "game"])[["gone", "turned", "back"]].sum()
        for arm in K.ARMS: c = y.loc[arm].reindex(six); r = c.back.values[B[6]].sum(1) / np.where(c.turned.values[B[6]].sum(1) > 0, c.turned.values[B[6]].sum(1), np.nan); print(arm, c.sum().to_dict(), "share %.3f" % (c.back.sum() / max(1, c.turned.sum())), qu(r) if c.turned.sum() else "", "turned by game", c.turned.tolist(), "back", c.back.tolist())
if __name__ == "__main__":
    with K.turn(40): dict(old=old, lines=lines)[sys.argv[1]]()
    print("%.0f core-seconds" % time.process_time())
