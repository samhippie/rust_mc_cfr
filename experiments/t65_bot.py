"""Topic 65, step 2: the bot's stored pairs, read once with the function the cards were read with. The ML session's file is only ever opened for reading

    python experiments/t65_bot.py test     amendment 9: squares only, fitted on the first half of the games and read on the second, has to give the two known numbers of the ML session's group 7. Prints nothing else
    python experiments/t65_bot.py read     THE ONE READING -> results/t65-bot.json. Refuses unless the test held, results/t65-table.csv is committed as it stands, and nothing has been read yet

Pairs: kind 0 (a dropped switch), both rows at the forced decision A's, no failed game (reason 4). Gain = result of B minus result of A. Inputs: the 37 figures, log10 of all switches' chance (not under 10^-20), the
network's value. Weights as stored. Halves: battle under half of the games (7,000) or not. Own first choice decides, the best matchup stands beside it.
Interval: each tenth's with games as draws; the mean of two independent ones has half the root of the sum of their squares.
"""

import json
import math
import sys
import time

import t65_core as C

import numpy as np
import pandas as pd

import t65_reading as R

FILE = "D:/claud-ssd-scratch/randbats9/learn/tmp/switch.npz"
ARMS = {0: "own first choice", 1: "best matchup"}
KNOWN = {0: (-0.0725, 0.0607), 1: (-0.1411, 0.0584)}                        # gains in the second half, group 7 (amendment 9)
HELD, OUT, TABLE = C.T65 / "bot-test-held.txt", C.RESULTS / "t65-bot.json", C.RESULTS / "t65-table.csv"


def pairs(arm):
    """Inputs, gain, weight, game, mask of the second half"""
    with np.load(FILE) as z:
        m = (z["kind"] == 0) & (z["arm"] == arm) & z["same_row"] & (z["reason_a"] != 4) & (z["reason_b"] != 4)
        X = np.column_stack([z["figures"], np.log10(np.maximum(z["p_switch"], 1e-20)), z["value"]]).astype(float)[m]
        gain, w, game, games = (z["result_b"] - z["result_a"])[m].astype(float), z["weight"][m].astype(float), z["battle"][m], int(z["games"])
    assert X.shape[1] == R.INPUTS and games == 14_000
    return X, gain, w, game, game >= games // 2


def test():
    fine = True
    for arm, known in KNOWN.items():
        X, gain, w, game, second = pairs(arm)
        m, h = R.interval(gain, w, game, R.one_way(X, gain, w, ~second, products=False))
        same = abs(-m - known[0]) < 0.5e-4 + 1e-9 and abs(h - known[1]) < 0.5e-4 + 1e-9
        fine &= same
        print(f"  {ARMS[arm]:17s} gain {-m:+.4f} ± {h:.4f}, known {known[0]:+.4f} ± {known[1]:.4f}: {'the same' if same else 'NOT THE SAME'}")
    if fine:
        HELD.write_text(time.strftime("%d. %H:%M:%S\n"))
    return fine


def read():
    if not HELD.exists():
        raise SystemExit("the test hasn't held yet")
    if OUT.exists():
        raise SystemExit("the bot's pairs have been read already")
    if not C.committed(TABLE):
        raise SystemExit(f"{TABLE} isn't committed as it stands")
    t = pd.read_csv(TABLE, keep_default_na=False)
    says = t[t.says != ""].says.tolist()
    assert len(says) == 3 and t[t.says != ""].range.tolist() == list(R.RANGES)
    out = {}
    for arm in ARMS:
        X, gain, w, game, second = pairs(arm)
        m, each, rows = R.reading(X, gain, w, second)
        one = [R.interval(gain, w, game, r) for r in rows]
        h = math.hypot(one[0][1], one[1][1]) / 2
        assert math.isclose(m, (one[0][0] + one[1][0]) / 2, abs_tol=1e-9)
        out[ARMS[arm]] = dict(loss=m, half=h, fitted_first_read_second=one[0], fitted_second_read_first=one[1], pairs=len(gain), rows=[len(r) for r in rows], games=[len(np.unique(game[r])) for r in rows],
                              weight=[float(w[r].sum() / w[s].sum()) for r, s in zip(rows, (second, ~second))]) | R.verdict(m, h, says)
    OUT.write_text(json.dumps(dict(says=dict(zip(R.RANGES, says)), **out), indent=1))
    print(OUT.read_text())
    a = out[ARMS[0]]
    print(f"\nVERDICT (own first choice): the best tenth loses {a['loss']:.4f} ± {a['half']:.4f}, range '{a['range']}', which says: {a['says']}. {a['then']}" + (f". The interval crosses {a['crossed']}" if a["crossed"] else ""))
    return True


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "read"):
        sys.exit(__doc__)
    with C.job(C.T65, f"bot {what}"):
        with C.turn(C.T65, 60):
            fine = globals()[what]()
    sys.exit(not fine)
