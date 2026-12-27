"""Topic 89, "How long should credit wait for the result?", part 1: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t89_runs.py pin | tests | run | after | status        as in t88_runs.py, whose functions these are, with t89_core.py and HOME t89

One test more: the weight of the real result in the credit of a choice at lambda 0 in the plain game, for the stored S and KS (F18's count: latest play of pass 1,000, choices weighed by how often play comes to them, means over six
games and two seeds). Both means have to be 0.48 to 0.52. The band was 0.50 to 0.52 (taken as 0.495 to 0.525) and was widened on 2026-12-27 AFTER the first count had missed it (S 0.4948, KS 0.5013; tests/tested-first.json), on the
coordinator's word: b12_f18_credit.py, F18's own script, gives the same numbers, so the forecast was too narrow. The count describes stored players alone; no run of topic 89 had been trained and no error read.
"""

import json

import t88_runs as X                                                        # first: t71_core.py sets the threads before numpy is there
import t89_core as K
import numpy as np


def credit():
    out = {"S": [], "KS": []}
    for bet in K.F.BETS:
        g = json.loads(K.game(bet).read_text())
        most, slots = max(len(o) for own in g["own"] for o in own), len(g["player"]) * g["actions"]
        assert slots == 3 * K.F.PLACES
        way = np.array([[o + [slots] * (most - len(o)) for o in own] for own in g["own"]])      # ends x seats x own choices; the slot past the last one has chance 1
        there = way < slots
        last = there & (np.arange(most) == there.sum(2, keepdims=True) - 1)      # at lambda 0 only a seat's last choice is credited by the result
        for recipe, x in out.items():
            stem = K.stored(bet, recipe)
            m = json.loads(stem.with_name(stem.name + ".json").read_text())
            plays = np.memmap(f"{stem}.f64", "<f8", "r").reshape(len(m["index"]), K.F.PLACES, 3)
            for seed in (1, 2):
                q = np.append(plays[m["index"].index(["net", seed, 1000])].ravel(), 1.0)
                come = np.array(g["chance"]) * q[way].prod((1, 2))
                assert abs(come.sum() - 1) < 1e-5
                x.append(float((come * last.sum((1, 2))).sum() / (come * there.sum((1, 2))).sum()))
    mean = {r: sum(x) / len(x) for r, x in out.items()}
    ok = all(0.48 <= x <= 0.52 for x in mean.values()) and all(len(x) == 12 for x in out.values())
    return ok, f"{'ok  ' if ok else 'FAIL'} weight of the result at lambda 0, plain game: " + ", ".join(f"{r} {x:.4f} (single players {min(out[r]):.3f} to {max(out[r]):.3f})" for r, x in mean.items()) + "; expected 0.48 to 0.52"


if __name__ == "__main__":
    X.main(K, __doc__, [credit])
