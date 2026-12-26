"""Topic 68: what was looked at AFTER the verdicts (no line, decides nothing), and a check of the reading's pooling            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t68_after.py            from results/t68-scores.csv, t68-reading.csv and the kept policies -> results/t68-after.json
"""

import json
import sys

sys.dont_write_bytecode = True
import t68_core as K

import numpy as np
import pandas as pd

import t65_reading as R
import t68_score as S
import t68_tables as B


def look():
    d, out = B.scores(), {}
    num = lambda x: round(float(x), 5)                                      # noqa: E731
    pick = lambda x, fam: x if fam == "all" else x[x.index.get_level_values("family") == fam]      # noqa: E731
    top = "signal:seed=92502"
    for who in ("avg", "last"):
        h = {(w, p): B.by_game(d, w, p, "hidden", who) for w in ("one", "64", "new") for p in K.PULLS}
        o = {}
        x = h["new", "045"] - h["64", "045"]
        r = B.redrawn(x)[0]
        o["P1"] = dict(redrawings_over_0005=num((r > 0.005).mean()), redrawings_over_002=num((r >= 0.02).mean()), without_top=num(x.drop(top, level="game").mean()), largest=x.abs().droplevel("family").sort_values(ascending=False).head(3).round(4).to_dict(),
                       seed_1=None, new_minus_one={f: [num(v) for v in (pick(h["new", "045"] - h["one", "045"], f).mean(), *B.band(B.redrawn(pick(h["new", "045"] - h["one", "045"], f))[0]))] for f in ("all", *K.FAMILIES)})
        s = d[(d.who == who) & (d.t == K.ROUNDS) & (d.set == "own") & (d.pull == "045")].pivot_table(index=["game", "seed"], columns="wear", values="hidden")
        o["P1"]["seed_1"] = {int(k): num(v) for k, v in (s["new"] - s["64"]).groupby("seed").mean().items()}
        for w in ("one", "64", "new"):
            a, b = h[w, "045"], h[w, "100"]
            for f in ("all", *K.FAMILIES):
                u, v = B.redrawn(pick(b, f), pick(a, f))
                with np.errstate(all="ignore"):
                    o[f"ratio 0.1 over 0.045, {w}, {f}"] = [num(pick(a, f).mean()), num(pick(b, f).mean()), num(pick(b, f).mean() / pick(a, f).mean()), *(num(z) for z in B.band(u / v))]
            y, z = a.drop(top, level="game"), b.drop(top, level="game")
            o[f"ratio 0.1 over 0.045, {w}, without {top}"] = [num(y.mean()), num(z.mean()), num(z.mean() / y.mean()), *(num(q) for q in B.band(np.divide(*B.redrawn(z, y))))]
            order = a.sort_values(ascending=False)
            o[f"share of the sum at 0.045, {w}"] = {g: num(v) for g, v in (order.droplevel("family").cumsum() / a.sum()).head(6).items()}
        out[who] = o
    y = d[(d.set == "own") & (d.wear != "table")]
    for c in ("hidden", "open", "drop", "fold"):
        t = y[y.who == "last"].pivot_table(index=["family", "wear", "pull"], columns="t", values=c, sort=False)
        out[f"{c} by round, last weights"] = {" ".join(k): [num(v) for v in row] for k, row in zip(t.index, t.to_numpy())}
    t = d[(d.set == "own") & (d.who == "avg") & (d.t == K.ROUNDS)].groupby(["family", "wear", "pull"], sort=False)[["err", "open", "hidden", "strict", "drop", "lead", "fold", "folded"]].mean()
    out["by family, averaged, round 800"] = {" ".join(k): {c: num(v) for c, v in r.items()} for k, r in t.to_dict("index").items()}
    return out, d


def readings(d):
    r = pd.read_csv(K.RESULTS / "t68-reading.csv", dtype={"pull": str})
    s = d[(d.wear == "new") & (d.set == "own") & (d.who == "avg") & (d.t == K.ROUNDS)][["game", "pull", "seed", "hidden"]]
    r = r.merge(s, on=["game", "pull", "seed"], validate="1:1")
    # the pooling once more with this topic's scorer: what all forced moves lose, weighted by visits, all 64 disguises together
    off, places = 0.0, 0
    for x in r.itertuples():
        if x.game not in ("signal:seed=92502", "leduc:bets=1-3+noise:0.1:10006"):
            continue
        g = S.Game(K.json_of(x.game))
        index, q = S.stored(K.stem(x.game, "new", x.pull))
        q = np.where(g.ok, q[index.index(["own", "avg", x.seed, K.ROUNDS])], 0).transpose(1, 2, 0)
        plans, a, b, n = [g.plan(q, p) for p in (0, 1)], 0.0, 0.0, set()
        for p in (0, 1):
            pays, there = (g.going_on(m[p] @ plans[1 - p], q, p) for m in (g.U, g.W))
            with np.errstate(all="ignore"):
                worth = np.where(g.ok[:, :, None] & (there > 1e-12), pays / there, np.nan)
            visits = plans[p][g.up] * (q * there).sum(1)
            gain = worth - (q * np.nan_to_num(worth)).sum(1, keepdims=True)
            use = g.ok[:, :, None] & (q < 1e-5) & (visits > 0)[:, None] & np.isfinite(worth) & (g.player == p)[:, None, None]
            w = np.broadcast_to(visits[:, None], q.shape)
            a, b = a - (w[use] * gain[use]).sum(), b + w[use].sum()
            n |= {(i, j) for i, j, _ in zip(*np.nonzero(use))}
        off, places = max(off, abs(a / b - x.all_lose)), places + (len(n) != x.forced)
    H = r[[f"h{k}" for k in range(12)]].to_numpy()
    ok = ~np.isnan(H[:, 0])
    mixed = [len({R.range_of(v) for v in h}) > 1 for h in H[ok]]
    out = dict(pooling_off=off, forced_counts_wrong=places, read=int(ok.sum()), halvings_in_more_than_one_range=int(np.sum(mixed)), spread_of_one_halving=float(np.sqrt(np.mean(H[ok].var(1, ddof=1)))))
    r = r[ok]
    for f in ("all", *K.FAMILIES):
        for p in (*K.PULLS, "both"):
            x = r[((r.family == f) | (f == "all")) & ((r.pull == p) | (p == "both"))]
            a, b = x[x.hidden > 0.02].tenth.to_numpy(), x[x.hidden <= 0.02].tenth.to_numpy()
            out[f"{f}, {p}"] = dict(with_fault=len(a), without=len(b), says_with=np.bincount([R.range_of(v) for v in a], minlength=3).tolist() if len(a) else [], says_without=np.bincount([R.range_of(v) for v in b], minlength=3).tolist() if len(b) else [],
                                    mean=[float(a.mean()) if len(a) else None, float(b.mean()) if len(b) else None], picks=float((a[:, None] < b).mean()) if len(a) and len(b) else None)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    K.C.settle()
    meter = K.C.Meter("after")
    with K.C.turn(20):
        out, d = look()
        out["reading"] = readings(d)
    (K.RESULTS / "t68-after.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for k, v in out.items():
        print(f"== {k}")
        for a, b in v.items():
            print(f"  {a}: {b}")
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds, {K.C.spent() / 3600:.3f} core-hours in all")
