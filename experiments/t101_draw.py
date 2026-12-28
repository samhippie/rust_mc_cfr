"""Topic 101: the draw (C:/Users/Sam/.venvs/cfr-lab). Which places win in phase 2, from phase 1's last player, by bet and seed. Started by t101_runs.py, under its lock

    python t101_draw.py fresh     the six bets -> t101/sets.json and phase 2's 48 game files, their hashes into games/sha256.txt. What is there is drawn again and has to come out the same
    python t101_draw.py old       the same for 1-2 from topic 96's stored One, for the tests -> tests/sets.json

sets.json: {bet: {seed: {heavy: places, random: places, share_of_places: {arm: share}, share_of_weight: {arm: share}, ...}}, "source": {...}}. FewHeavy wins at `heavy`, FewRandom, Loud, Pull and PullNoShare at `random`, ManyLight at every place with a raise that isn't in `heavy`, ManyRandom at every one that isn't in `random`.
Weight of a raise = visits x chance x (1 - chance). Heavy: one place after the other, odds = weight to the power 1.5 among those left, until the set holds 85% of the weight. Random: as many, evenly. Chance comes from SHA-256 of "t101 BET SEED heavy PLACE" and "t101 BET SEED random PLACE" (t101_core.py, `drawn`).
Of the player only visits and the raise's chance are used. What is printed says how the sets came out and whether raises have sunk; no lead, no error, no rise.
"""

import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import t96_games as G96
import t101_core as Q
import t101_games as G


def draw(bet):
    """-> {seed: its entry in sets.json}"""
    g, stem, out = G96.reader(Q.fee(bet)), Q.first(bet), {}
    for s in Q.SEEDS:
        at, n, p = G.visits_and_chance(g, stem, s, 300)
        w = n * p * (1 - p)
        few = Q.drawn(bet, s, dict(zip(at.tolist(), w.tolist())))
        wins = {a: np.isin(at, Q.winning(few, a, at.tolist())) for a in Q.FOUR}
        counts = (p < 0.02) & (n >= 0.5)                                    # amendment 1, point 2, but for the winners' lead, which is the reading's
        count = {a: dict(winning=int((counts & x).sum()), losing=int((counts & ~x).sum())) for a, x in wins.items()}
        both = dict(C=int((counts & ~wins["FewHeavy"] & ~wins["FewRandom"]).sum()), D=int((counts & ~wins["ManyRandom"] & ~wins["ManyLight"]).sum()))
        out[str(s)] = few | dict(raises=len(at), share_of_places={a: float(x.mean()) for a, x in wins.items()}, share_of_weight={a: float(w[x].sum() / w.sum()) for a, x in wins.items()}, under_2_percent=float((p < 0.02).mean()), median_chance=float(np.median(p)), counting=count, losing_in_both=both)
    return out


def told(bet, sets):
    for s, r in sets.items():
        a, b, c, d = r["share_of_places"], r["share_of_weight"], r["counting"], r["losing_in_both"]
        print(f"  {bet} seed {s}: the few are {len(r['heavy'])} of {r['raises']:,} places with a raise ({a['FewHeavy']:.3f}); of the weight FewHeavy {b['FewHeavy']:.3f}, FewRandom {b['FewRandom']:.3f}, ManyLight {b['ManyLight']:.3f}, ManyRandom {b['ManyRandom']:.3f} | raises under 2% at the turn {r['under_2_percent']:.2f}, median {r['median_chance']:.2%} | under 2% and "
              f"seen half a time a pass: losers of FewRandom {c['FewRandom']['losing']}, of ManyRandom {c['ManyRandom']['losing']}; losing in both of C {d['C']}, of D {d['D']}", flush=True)


def main(bets):
    G.whole(*(f(b) for b in bets for f in (Q.plain, Q.fee)))
    source = {b: {Q.K.text(f): G.M.sha(f) for e in (".f64", ".json") for f in [Q.K.with_end(Q.first(b), e)]} for b in bets}
    sets = {b: draw(b) for b in bets}
    text, to = json.dumps(sets | dict(source=source)), Q.sets(bets[0])
    if to.exists():
        assert to.read_text() == text, f"another draw than the one that is there: {to}"
    else:
        G.M.write(to, text)
    for b in bets:
        G.note(*G.drawn_files(b, sets[b]))
        told(b, sets[b])
        if (n := sum(r["losing_in_both"]["D"] for r in sets[b].values())) < 10:
            print(f"  {b}: D HAS ONLY {n} PLACES, seeds together")
    G.note(to)                                                              # last: with its hash there, the draw is whole


if __name__ == "__main__":
    assert sys.argv[1:] in (["old"], ["fresh"]), __doc__
    main(dict(old=(Q.OLD,), fresh=Q.BETS)[sys.argv[1]])
