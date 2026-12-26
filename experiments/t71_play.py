"""Topic 71: the right play of `real` and `blank`, and how often the pot is split            (C:/Users/Sam/.venvs/cfr-lab)

    python t71_play.py run            -> results/t71-play.csv, a row a pair; prints the means

EXACT PLAY is UC's (t51_traits.solve: the better of the answer and the last strategy at 1e-12 or after 20,000 passes); its error over the range stands in the table. A game can have several exact plays; this is one of them.
For each game of a pair, both players at exact play: `showdown` the share of deals that come to a showdown, `split` the share of all deals that end in a split pot, `turned` the share that end at a showdown where the shown card has the rank of the
lower own card (there, and only there, `real` pays the other player), `pot` the mean size of the payoff at a showdown that isn't split, in chips without the noise. `differs`: half the summed absolute difference of the two games' plays at a place,
mean over places weighted by the mean of both games' visits.
"""

import json
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import t71_core as C
import t71_games as G

import numpy as np

COLUMNS = ("showdown", "split", "turned", "pot", "value", "error")


def exact(game):
    """-> (places x kinds of moves as in the learner's file, the tree, the plain strategy by slot, NashConv over the range)"""
    import t51_traits as U
    import t71_views                                                        # noqa: F401, sets the program that exports
    import t27_noise
    t = t27_noise.tree_of(game)
    with tempfile.TemporaryDirectory(dir=C.HOME) as d:
        C.program("export", game, f"{d}/tree")
        U.S.IDLE = C.IDLE
        x, _ = U.solve(f"file:{d}/tree", d)
    assert len(x) == t.NS
    g = json.loads(G.json_of(game).read_text()) if G.json_of(game).exists() else None
    p = None
    if g:
        p = np.zeros((t.NI, g["actions"]))
        for i in range(t.NI):
            p[i, g["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
    return p, t, x, float(U.nash_conv(t, x))


def ends(plain, t, x):
    pe = t.pe(x)
    reach = t.down(pe)[plain.ends]
    assert abs(reach.sum() - 1) < 1e-9
    value, open_ = plain.real.value[plain.ends], plain.show & ~plain.split
    return dict(showdown=float(reach[plain.show].sum()), split=float(reach[plain.split].sum()), turned=float(reach[plain.turned].sum()), pot=float((reach * np.abs(value))[open_].sum() / reach[open_].sum()),
                value=float(t.up(pe, t.leaf)[0] / t.range))


def visits(t, x):
    r, at = t.down(t.pe(x)), np.flatnonzero(t.dec)
    return np.bincount(t.infoset[at], r[at], minlength=t.NI)


def run():
    rows, turn = [], C.Turn()
    turn.piece(10)
    plain = G.Plain()
    for s, real, blank in G.pairs():
        turn.piece(6)
        row, plays = dict(pair=real["pair"], seed=s), []
        for m, r in zip(G.MODES, (real, blank)):
            _, t, x, error = exact(r["game"])
            row |= {f"{k}_{m}": v for k, v in (ends(plain, t, x) | dict(error=error)).items()}
            plays.append((x, visits(t, x), t))
        (x, n, t), (y, k, _) = plays
        apart = np.bincount(t.slot_inf, np.abs(x - y), minlength=t.NI) / 2
        rows.append(row | dict(differs=float((apart * (n + k)).sum() / (n + k).sum())))
    turn.end()
    C.table(C.RESULTS / "t71-play.csv", rows)
    for c in COLUMNS:
        print(f"{c:9}" + "  ".join(f"{m} {np.mean([r[f'{c}_{m}'] for r in rows]):.4g}" for m in G.MODES))
    print(f"differs   {np.mean([r['differs'] for r in rows]):.3f}; largest error {max(r[f'error_{m}'] for r in rows for m in G.MODES):.0e} of the range")


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        sys.exit(__doc__)
    C.begin("play")
    run()
