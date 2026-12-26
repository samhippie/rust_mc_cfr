"""Topic 72, seen afterwards: where the hidden error sits, and how pure the networks play. No line reads any of this            (C:/Users/Sam/.venvs/cfr-lab)

    python t72_look.py            -> results/t72-look.csv, a row for a game, player and seed (averaged weights, mean of passes 800, 900, 1,000); prints means by kind

UNDER_N: the part of the hidden error that perfect answers win if, besides the moves at 0.1% or more, they may use moves under 0.1% only at places that come up less than N times a pass in the policy's own play (49,880 games).
under_1 is t71_score.py's `places`. PURE: of the decisions with a choice that come up, weighted by visits, the share where one move has 99.9% or more. FIRST_PURE: the same for the first round of play only (places without an own move before).
Goofspiel's sizes are in its own payoffs (a win is about 1), the others in payoffs of range 2.
"""

import statistics
import sys

sys.dont_write_bytecode = True
import t71_core as C
import t71_score as S
import t72_core as K

import numpy as np

UNDER = (1, 10, 100, 1000)


def look(h, g, p):
    k, ok = S.unit(g), h.ok[:, :, None]
    q, n = np.where(h.ok, p, 0)[:, :, None], g.visits(p, S.GAMES)
    low = q < S.LOW
    whole, open_, *parts = (float(x[0]) for x in h.errors(q, ok, ok & ~low, *(ok & (~low | (n < u)[:, None, None]) for u in UNDER)))
    choice = h.choice
    pure, start = np.where(h.ok, p, 0).max(1) >= 0.999, np.array(g.before) < 0
    share = lambda at: float((n * pure)[at].sum() / n[at].sum())      # noqa: E731
    return dict(hidden=k * (whole - open_), **{f"under_{u}": k * (x - open_) for u, x in zip(UNDER, parts)}, pure=share(choice), first_pure=share(choice & start))


def run():
    rows, turn = [], C.Turn()
    for kind in (*K.KINDS, K.BESIDE):
        for _, s, game in K.chosen(kind):
            turn.piece(5)
            path = str(S.G.json_of(game))
            h, g = S.S.Game(path), S.M.Game(path)
            for player in ("net", "table"):
                d = S.stored(C.HOME / "parts" / f"{C.file_of(game)}-{player}")
                for seed in K.SEEDS:
                    x = [look(h, g, d["avg", seed, t]) for t in S.READ]
                    rows.append(dict(kind=kind, seed_of=s, game=game, player=player, seed=seed, **{c: statistics.fmean(r[c] for r in x) for c in x[0]}, least=min(r["hidden"] for r in x), most=max(r["hidden"] for r in x)))
    turn.end()
    C.table(C.RESULTS / "t72-look.csv", rows)
    for kind in (*K.KINDS, K.BESIDE):
        for player in ("net", "table"):
            x = [r for r in rows if (r["kind"], r["player"]) == (kind, player)]
            print(f"{kind:3} {player:5} " + "  ".join(f"{c} {statistics.fmean(r[c] for r in x):.4g}" for c in ("hidden", *(f"under_{u}" for u in UNDER), "pure", "first_pure")))
        x = [r for r in rows if r["kind"] == kind and r["player"] == "net"]
        print("     by game, seed 1 / seed 2 (lowest to highest of the three passes): " + "; ".join(f"{a['hidden']:.3f} ({a['least']:.3f}-{a['most']:.3f}) / {b['hidden']:.3f} ({b['least']:.3f}-{b['most']:.3f})" for a, b in zip(x[::2], x[1::2])))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.use("t72")
    C.begin("look")
    run()
