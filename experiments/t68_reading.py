"""Topic 68, beside the lines: topic 65's reading of forced moves on the networks with `new`            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t68_reading.py price    one run of topic 52 with new disguises: what a run costs, and the pooling against t68_score.py
    python experiments/t68_reading.py main     -> results/t68-reading.csv, one line a run; can be ended and repeated
    python experiments/t68_reading.py table    what the readings say about networks whose hidden error is known

Written before a number of this topic was looked at. No line hangs on it. Model, ranges and what they say are topic 65's (t65_reading.py, results/t65-table.csv): under 0.01 speaks for the fault, 0.13 or more against it, between: nothing.
CASES as in t65_cards.py, for each of the 64 unseen disguises by itself (moves under 0.001% at places play reaches; exact gain), then pooled: a case is place, move and disguise, its weight the visits under this disguise.
PAIRS: 27,500 a run, spread 1.15, inputs those of the place that vary, the move, log10 of its chance, the place's worth, random numbers up to 39. The disguise's 16 numbers aren't among the inputs: topic 65's table was made
without them, and they wouldn't all fit for Leduc.
HALVINGS: 12 of the same pairs, a coin for each place (the same under all disguises), and the reading is their mean, because in topic 65 a single halving misled. A halving with under 1,000 pairs in a half is drawn again.
Topic 65 left out runs with under 20 forced moves (place and move, counted here once however many disguises); here they are read, too, and marked.
"""

import sys

sys.dont_write_bytecode = True
import t68_core as K

import numpy as np
import pandas as pd

import t65_cards as T                                                       # topic 65's cases, pairs and model; only called
import t65_reading as R
import t68_score as S

HALVINGS, OUT = 12, K.RESULTS / "t68-reading.csv"


def pooled(g, sets):
    """The cases of all disguises as one list like T.Cards.cases, and how many (place, move) there are"""
    parts = []
    for q in sets:
        q = np.where(g.mask, q, 0)
        I, a, _, gain, V, chance = g.cases(q)
        parts.append((I, a, g.visits(q, 1)[I], gain, V, chance))
    I, a, n, gain, V, chance = (np.concatenate(x) for x in zip(*parts))
    return (I, a, n / max(n.sum(), 1e-300), gain, V, chance), len(set(zip(I.tolist(), a.tolist())))


def one_run(g, sets, key):
    c, forced = pooled(g, sets)
    row = dict(forced=forced, all_lose=-float(c[2] @ c[3]) if forced else np.nan, good=float(c[2][c[3] > 0.05].sum()), again=0)
    rng, each = np.random.default_rng([68, 65, *key]), []
    if forced > 1:
        fill, x = T.filled(g)
        X, y, _ = T.draw(rng, c, x, fill, g.A, "place")
        # T.draw keeps the places to itself; the same draw once more gives them
        t = np.random.default_rng([68, 65, *key]).choice(len(c[0]), T.K, p=c[2])
        assert np.array_equal(X[:, :x.shape[1]], x[c[0][t]])
        place, many = c[0][t], 0
        while len(each) < HALVINGS and many < 400:
            many += 1
            second = (rng.random(len(x)) < 0.5)[place]
            if min(second.sum(), (~second).sum()) < T.HALF:
                row["again"] += 1
                continue
            each.append(R.reading(X, y, np.ones(len(y)), second, True, np.float32)[0])
    if len(each) == HALVINGS:
        row |= dict(tenth=float(np.mean(each)), low=min(each), high=max(each), says=R.SIDES[R.range_of(float(np.mean(each)))])
        row |= {f"h{k}": v for k, v in enumerate(each)}
    return row


def price():
    turns = K.C.Turns()
    for name in ("signal_seed_25080",):
        with turns.piece(20):
            begun = meter.seconds()
            stem = K.T52 / f"parts/{name}-new-g4000-w64-p1-trunk"
            index, q = S.stored(stem)
            g = T.Cards(K.T52 / f"games/{name}.json")
            k = next(k for k, i in enumerate(index) if i[-3] == "avg" and i[-2] == 1)
            e = np.mean([g.errors(np.where(g.mask, x, 0)) for x in q[k]], 0)
            m = S.measure(S.Game(K.T52 / f"games/{name}.json"), q[k])
            read = meter.seconds()
            r = one_run(g, q[k], (0, 0, 1))
            print(f"{name}, new, seed 1: whole and hidden error by topic 65's scorer {e[0]:.6f}, {e[1]:.6f}, by this topic's {m['err']:.6f}, {m['hidden']:.6f}; {read - begun:.1f} core-seconds; the reading {meter.seconds() - read:.1f}: {len([c for c in r if c[0] == 'h' and c[1:].isdigit()])} halvings, {r['forced']} forced moves, {r['again']} drawn again")
    turns.end()


def main():
    rows = pd.read_csv(OUT, dtype={"pull": str}).to_dict("records") if OUT.exists() else []
    have, turns = {(r["game"], r["pull"], r["seed"]) for r in rows}, K.C.Turns()
    assert all(K.there(*x) for x in K.networks()), "not every network is there"
    for number, game in enumerate(K.games()):
        for j, pull in enumerate(K.PULLS):
            if all((game, pull, s) in have for s in (1, 2)):
                continue
            with turns.piece(12):
                g = T.Cards(K.json_of(game))
                index, q = S.stored(K.stem(game, "new", pull))
                for seed in (1, 2):
                    rows.append(dict(game=game, family=K.family(game), pull=pull, seed=seed) | one_run(g, q[index.index(["own", "avg", seed, K.ROUNDS])], (number, j, seed)))
            pd.DataFrame(rows).to_csv(OUT, index=False)
    turns.end()
    print(f"{len(rows)} runs read")


def table():
    d = pd.read_csv(OUT, dtype={"pull": str})
    s = pd.read_csv(K.SCORES, dtype={"pull": str, "wear": str})
    s = s[(s.wear == "new") & (s.set == "own") & (s.who == "avg") & (s.t == K.ROUNDS)][["game", "pull", "seed", "hidden"]]
    d = d.merge(s, on=["game", "pull", "seed"], validate="1:1")
    d["fault"], d["enough"] = d.hidden > T.FAULT, d.forced >= T.FEW
    print(d[["game", "pull", "seed", "hidden", "forced", "all_lose", "good", "tenth", "low", "high", "says", "again"]].round(4).to_string(index=False))
    d = d.dropna(subset=["tenth"])
    for what, x in (("all that could be read", d), ("20 forced moves or more, topic 65's rule", d[d.enough])):
        for pull in (*K.PULLS, None):
            y = x if pull is None else x[x.pull == pull]
            a, b = y[y.fault], y[~y.fault]
            count = lambda z: [int((z.says == n).sum()) for n in R.SIDES]                                              # noqa: E731
            pick = np.mean((a.tenth.to_numpy()[:, None] < b.tenth.to_numpy()) + 0.5 * (a.tenth.to_numpy()[:, None] == b.tenth.to_numpy())) if len(a) and len(b) else np.nan
            print(f"{what}, pull {K.PULLS[pull] if pull else 'both'}: with the fault {len(a)}, {R.SIDES} {count(a)}, mean tenth {a.tenth.mean():.3f}; without {len(b)}, {count(b)}, {b.tenth.mean():.3f}; picks the faulty one out of a pair in {pick:.2f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("price", "main", "table"):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.C.Meter(f"reading {what}")
    globals()[what]()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds")
