"""Topic 92: the finished values, checked again            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t92_after.py         -> t92/after.json

The pinned t92_tests.py `after` with one line put right: it asked for 5.5 to 8.5 lessons a game, a guess of its writer; a game has about 4.9 own places. Here the number is held against the exact one of each player. The pinned files stay as they taught the
values. Then, for the STORED players of seed 1 alone, how their hole under 0.5% is spread over bets and places. Nothing here reads the hole of a newly taught value.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t92/bin")
import numpy as np
import t92_core as K
import t92_games as G
import t92_tests as T

M, N = K.M, K.PLACES


def expected(g, q):
    """Lessons a game, mean and variance: of the still play's games, of `odd`'s"""
    clean = g.luck * g.chances(q).prod((0, 2))
    n = g.on.sum((0, 2))
    out = [(float(clean @ n), float(clean @ n ** 2 - (clean @ n) ** 2))]
    ends, flag, _ = g.odd(q)
    own = 1 - flag
    after = own[:, :, ::-1].cumprod(2)[:, :, ::-1] * own.prod(2)[::-1][:, :, None] * g.on      # chance that a decision teaches, given the end
    mean = float(ends @ after.sum((0, 2)))
    return out + [(mean, float(ends @ (g.on.sum((0, 2)) * after.sum((0, 2)))))]      # the second one: an upper bound of the mean square


def main():
    usual, notes = T.say, {}
    T.say = lambda name, good, text: notes.update(text=text)                # the pinned line, without its verdict
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        T.after(12)
    T.say = usual
    counts = {}
    for part in notes["text"].split(": ", 1)[1].split(", "):
        k, a, _, b = part.rsplit(" ", 3)
        counts[k] = (int(a), int(b))
    lessons = counts.pop("lessons")
    T.say("after, all but the lessons", all(a == b for a, b in counts.values()) and counts["settings"] == (84, 84), ", ".join(f"{k} {a} of {b}" for k, (a, b) in counts.items()) + f" (the guessed bound on lessons held in {lessons[0]})")
    z, same, games, hole = [], True, 800_000, {a: [] for a in K.ARMS}
    for p in K.PLAYERS[:12]:
        g, q = G.Game(p["bet"]), G.play(p)
        did = {b: json.loads((K.HOME / "values" / f"{p['name']}-{b}.json").read_text())["lessons"] for b in K.BUILDS}
        same &= len({did[b] for b in K.BUILDS if b != "odd"}) == 1
        for (mean, var), b in zip(expected(g, q), ("on", "odd")):
            z.append((did[b] - games * mean) / math.sqrt(games * var))
        if p["bet"] == "1-1":
            print(f"     {p['name']}: {did['on'] / games:.3f} lessons a game, exact {expected(g, q)[0][0]:.3f}; odd {did['odd'] / games:.3f}, exact {expected(g, q)[1][0]:.3f}")
        truth, V = np.load(K.HOME / "truth" / f"{p['name']}.npz"), K.rows(K.HOME / "own" / p["name"])[1]["latest"]
        h, d = G.hole(g, q, V)
        move, best = np.where(g.ok, truth["move_worth"], -9), np.where(g.ok, truth["move_worth"], -9).argmax(1)
        r = np.arange(N)
        lead = move[r, best] - truth["worth"]
        w = np.sort((truth["visits"] * lead)[g.free & (lead > 0.08) & (q[r, best] < 0.005)])[::-1]
        hole[p["arm"]].append((p["bet"], h, d / h, len(w), w[:3].sum() / h, K.PULL / K.spread(p)))
    T.say("after, lessons", same and max(map(abs, z)) < 5, f"the six builds that share their games had the same number; against the exact one off by {max(map(abs, z)):.1f} standard errors at most over 12 players, `odd` too")
    for a, x in hole.items():
        t = sum(y[1] for y in x)
        print(f"     stored {a} players, seed 1: " + "; ".join(f"{b}: {h / t:.2f} of the arm's hole, {n} places (three largest {three:.2f}), no lead {s:.2f}, KL size {k:.3f}" for b, h, s, n, three, k in x))
    M.write(K.HOME / "after.json", json.dumps(dict(ok=all(T.OK), log=T.LOG), indent=1))
    print(f"{sum(T.OK)} of {len(T.OK)} hold")


if __name__ == "__main__":
    M.begin("after again")
    with M.lock(25):
        main()
    print(f"{M.spent():.0f} core-seconds in all")
