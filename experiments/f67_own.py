"""Follow-ups F6 and F7, counted again by the coordinator with own code from the stored policies. Written before any result was seen.
    python experiments/f67_own.py f6     every rate on 68386, then the common scale (and the control) on the five fresh games over topic 69's arm a and plain table
    python experiments/f67_own.py second the same at rate 0.0333333 (follow-ups.md, last section)
    python experiments/f67_own.py f7     both networks: error over the range by the closed game tried with all pure answers, by question
    python experiments/f67_own.py old    f7's count on topic 67's stored tables (known: A alike 0.0018, A low 0.0015, D 0.0022)"""
import json, sys, time, itertools
import numpy as np, pandas as pd
import t69_own as O
K = O.K; F6, F7, T67 = (K.C.DATA / x for x in ("f6", "f7", "t67")); rng = np.random.default_rng(6701)
NEW = F6
def f6(second=None):
    rate = second or (json.load(open(F6 / "rate.json"))["rate"] if (F6 / "rate.json").exists() else None); five = K.fresh(); rows = []
    got = lambda s, arm: O.part(s, arm, (F6 if s == K.OLD else NEW) / "parts", K.T61 if s == K.OLD else K.HOME)[0]
    O.K.source = lambda s, a: (K.T61 / "parts" if (s, a) == (K.OLD, "ta") else K.HOME / "parts") / f"{s}-{a}"
    for f in sorted((F6 / "parts").glob(f"{K.OLD}-*.csv")): rows.append(got(K.OLD, f.stem.split("-", 1)[1]))
    z = pd.concat(rows); print(z[(z.t == 1000) & (z.who == "net")].groupby("arm")[["err", "open", "hidden", "lead", "drop"]].mean().round(4).to_string(), "\nchosen:", rate)
    arms = [a for a in (f"common-{rate}", f"each-{rate}") if (NEW / "parts" / f"{five[-1]}-{a}.csv").exists()]; d = pd.concat([got(s, a) for s in five for a in arms] + [O.part(s, a)[0] for s in five for a in ("a", "ta")])
    B = rng.integers(5, size=(20000, 5))
    for who in ("net", "avg"):
        x = d[(d.who == who) & (d.t == 1000)]; p = x.pivot_table(index="game", columns="arm", values=["hidden", "open", "err"]).reindex(five); print("\n" + who + "\n" + p.round(4).to_string())
        for a in arms:
            for c in ("hidden", "open"): u, v = p[c, a].values, p[c, "a"].values; print(f"{a}: {c} over a {u.mean():.4f} / {v.mean():.4f} = {u.mean() / v.mean():.3f}", np.quantile(u[B].mean(1) / v[B].mean(1), [.05, .95]).round(3).tolist(), f"over the table's {u.mean() / p[c, 'ta'].mean():.2f}" if c == "open" else "")
    g = {}
    for a in arms + ["a", "ta"]:
        n = []
        for s in five:
            stem = NEW / "parts" / f"{s}-{a}" if "-" in a else K.HOME / "parts" / f"{s}-{a}"; j = json.load(open(f"{stem}.json")); h = O.H(K.C.json_of(s, home=K.HOME)); x = np.fromfile(f"{stem}.f64").reshape(-1, h.n, h.A)
            k = [i for i, w in enumerate(j["index"]) if w[0] == "net" and w[2] == 1000]; v, _ = h.look(x[k]); low = h.ok[None] & (x[k] < 1e-3)
            for i in range(len(k)): n.append([low[i][(v[:, i] >= lo) & (v[:, i] < hi)].sum() for lo, hi in ((10, 1e9), (10, 100), (100, 1000), (1000, 1e9))])
        g[a] = np.mean(n, 0).round(1).tolist()
    print("\nmoves under 0.1% a run at places with 10 visits or more; 10 to 100; 100 to 1,000; more:", g)
CELL = dict(A=(.6, 4.8e-5, .5), D=(.6, 4.8e-3, .5)); COMMON = dict(alike=(.777, .5), low=(1 / 15, .1))
def pay(a, s, bluff, call):                                 # to player 1, one question: strong always bets
    after = lambda strong: (1 - call) * a + call * (1 if strong else -1); return s * after(1) + (1 - s) * (bluff * after(0) + (1 - bluff) * -a)
def gain(a, s, bluff, call): return (np.maximum(pay(a, s, 0, call), pay(a, s, 1, call)) - np.minimum(pay(a, s, bluff, 0), pay(a, s, bluff, 1))) / 2
def f7(home=F7, stems=("net-A-alike", "net-A-low")):
    out = {}
    for stem in stems:
        _, cell, com = stem.split("-"); a, s, w = CELL[cell]
        for kind, first in ((".f64", 1), (".avg.f64", 200)):
            q = np.fromfile(home / "parts" / (stem + kind)).reshape(20, -1, 4); q = q[:, 520 - first:]; e0, e1 = (1 - w) * gain(*COMMON[com], q[..., 0], q[..., 1]), w * gain(a, s, q[..., 2], q[..., 3]); e = (e0 + e1).mean(1); out[com, kind] = e, e0.mean()
            print(f"{stem}{kind}: error {e.mean():.4f}, seeds {e.min():.4f} to {e.max():.4f}, common question's share {e0.mean() / e.mean():.2f}, mean chances {q.mean((0, 1)).round(4).tolist()}, right {[round(x, 4) for x in (COMMON[com][1] * (1 - COMMON[com][0]) / ((1 - COMMON[com][1]) * (1 + COMMON[com][0])), 2 * COMMON[com][0] / (1 + COMMON[com][0]), s * (1 - a) / ((1 - s) * (1 + a)), 2 * a / (1 + a))]}, seeds whose mean call is under half of right {(q[..., 3].mean(1) < a / (1 + a)).sum()}")
    if home == F7:
        for kind in (".f64", ".avg.f64"): x, y = out["low", kind][0], out["alike", kind][0]; print(kind, "low over alike %.3f" % (x.mean() / y.mean()), np.quantile(x[rng.integers(20, size=(20000, 20))].mean(1) / y[rng.integers(20, size=(20000, 20))].mean(1), [.05, .95]).round(3).tolist())
if __name__ == "__main__":
    dict(f6=f6, second=lambda: (globals().update(NEW=F6 / "second"), f6("0.0333333")), f7=f7, old=lambda: f7(T67, ("table-A-alike", "table-A-low", "table-D-alike")))[sys.argv[1]](); print("%.0f core-seconds" % time.process_time())
