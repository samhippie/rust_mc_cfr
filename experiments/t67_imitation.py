"""Topic 67, part 1, before any training: the games' tests, the imitation in numpy of the table learner, and the calculated rest points      (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t67_imitation.py test     the closed form against dropped_moves.py's NashConv and tiny.nashconv, exact play, the counts a pass. No result
    python experiments/t67_imitation.py rest     where pull and 5% share come to rest (batch 8's rest_point.py), for every cell
    python experiments/t67_imitation.py run      the imitation: cells A to E and the control (A with *low*), 20 seeds, policy after every pass -> results/t67-imitation.csv, HOME/imitation.npz

The imitation is tiny.py of batch 7's candidates, unchanged. Its error is measured as the lines will be: whole game, over the range, mean over every pass from 520 to 1,000.
What it decides (amendments 2 and 11): A at 0.01 or less means tables, but no networks. B or C at 0.03 or more means A's table alone, and the rest of part 1 waits for an answer.
"""

import json
import sys

import t67_core as C
import t67_games as G

NOTES = "C:/Users/Sam/repos/claude-scratch/"
sys.path[:0] = [NOTES + "research_topics_7/candidates/b-scripts", NOTES + "research_topics_8/candidates/b-scripts"]
import dropped_moves as D
import numpy as np
import pandas as pd
import rest_point as R
import tiny

OWNER, S1, S2 = [0, 1, 0, 1], [-1, -1, 0, 1, 1, -1, -1, 4, 5, 5], [2, 3, -1, 2, 3, 6, 7, -1, 6, 7]
RUNS = [(c, "alike") for c in "ABCDE"] + [("A", "low")]
SEEDS, FIRST = 20, 520


def errors(cell, common, q):
    """The closed form for arrays of policies (..., 4) -> whole, common, seldom"""
    out = []
    for i, (_, a, s) in enumerate(G.questions(cell, common)):
        bluff, call = q[..., 2 * i], q[..., 2 * i + 1]
        one = s * (call + (1 - call) * a) + (1 - s) * np.maximum(-a, -call + (1 - call) * a)
        out.append((one - np.minimum(s * a + (1 - s) * (bluff * a - (1 - bluff) * a), s + (1 - s) * (-bluff - (1 - bluff) * a))) / 2)
    k0, k1 = (k for k, _, _ in G.questions(cell, common))
    return k0 * out[0] + k1 * out[1], *out


def test():
    ok = []

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    G.write()
    rng, off, tiny_off, array_off, zero, reach, split = np.random.default_rng(67), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for cell, common in G.ALL:
        g = json.loads(G.path(cell, common).read_text())
        game, chance, value = D.Game(G.path(cell, common)), np.array(g["chance"]), np.array(g["value"])
        assert abs(chance[[0, 2, 5, 7]].sum() - 1) < 1e-15 and [x[0][0] if x[0] else -1 for x in g["own"]] == S1 and [x[1][0] if x[1] else -1 for x in g["own"]] == S2 and g["player"] == OWNER
        x = np.array(G.exact(cell, common))
        policies = [x] + [np.where(rng.random(4) < 0.3, rng.integers(0, 2, 4), rng.random(4) ** rng.choice([1, 8])) for _ in range(400)]
        for i, q in enumerate(policies):
            mine = G.errors(cell, common, list(q))
            other, third = game.error(np.stack([1 - q, q], 1)), sum(tiny.nashconv(OWNER, S1, S2, chance, value, q)) / 2
            array_off = max(array_off, max(abs(a - b) for a, b in zip(errors(cell, common, q), mine)))
            if i:
                off, tiny_off = max(off, abs(mine[0] - other)), max(tiny_off, abs(mine[0] - third))
            else:
                zero = max(zero, *map(abs, (*mine, other, third)))
            for k in (0, 1):                                                # one question by itself: with exact play in the other one the game has only this one's error
                y = x.copy()
                y[2 * k:2 * k + 2] = q[2 * k:2 * k + 2]
                split = max(split, abs(game.error(np.stack([1 - y, y], 1)) - G.questions(cell, common)[k][0] * mine[1 + k]))
        n, strong, weak, bluffs = G.counts(cell)
        seen = game.visits(np.stack([1 - x, x], 1), G.GAMES)
        reach = max(reach, abs(seen[2] / weak - 1), abs(seen[3] / (strong + bluffs) - 1))
    say("exact play", zero < 1e-15, f"its error is at most {zero:.0e} by all three scorers, in all {len(G.ALL)} games")
    say("the closed form", off < 1e-15 and tiny_off < 1e-15 and array_off < 1e-15, f"off by at most {off:.0e} from dropped_moves.py and {tiny_off:.0e} from tiny.nashconv, on {400 * len(G.ALL):,} random policies; as arrays {array_off:.0e}")
    say("each question", split < 1e-15, f"share x a question's error is what the game loses with exact play in the other one, to {split:.0e}")
    # the candidate's list: chance of the strong hand (or of the question, E), 0.3 right bluffs a pass and 30 in D, and the weak hand 25,000 times a pass
    want = {"A": (1.197, 0.3), "B": (1.197, 0.3), "C": (3.691, 0.3), "D": (119.7, 30), "E": (1.197, 0.3)}
    good = all(abs(G.counts(c)[1] / s - 1) < 1e-3 and abs(G.counts(c)[3] / b - 1) < 0.01 for c, (s, b) in want.items()) and all(24_800 < G.counts(c)[2] < 24_940 for c in "ABCD")
    say("the counts", good and reach < 1e-12, "strong hands and right bluffs a pass: " + ", ".join(f"{c} {G.counts(c)[1]:.3f} and {G.counts(c)[3]:.3f}" for c in G.CELLS) + f"; visits by dropped_moves.py to {reach:.0e}")
    say("right answers", np.allclose([G.right(0.777, 0.5), G.right(1 / 15, 0.1)], [(0.8745, 0.12549), (0.125, 0.0972)], atol=1e-4), "alike: call {:.4f}, bluff {:.4f}; low: call {:.4f}, bluff {:.4f}".format(*G.right(0.777, 0.5), *G.right(1 / 15, 0.1)))
    print(f"{sum(ok)} of {len(ok)} hold")
    C.write(C.HOME / "games-tested.json", json.dumps(all(ok)))
    sys.exit(not all(ok))


def rest():
    print("cell common | seldom question at rest: call (right), bluffs a pass (right), its error | common question at rest: call, bluff, its error | whole game's error | whole game's error if the seldom call is half of right, 0")
    for cell, common in RUNS:
        pull, row = G.CELLS[cell]["pull"], []
        for k, a, s in G.questions(cell, common):
            c, b = R.rest(s, a, pull)
            row.append((k, a, s, c, b, R.err(c, b, s, a)))
        (k0, _, _, c0, b0, e0), (k1, a, s, c1, b1, e1) = row
        r = G.right(a, s)[0]
        print(f"{cell} {common:5} | {c1:.4f} ({r:.4f}) {G.GAMES * k1 * (1 - s) * b1:9.3f} ({G.counts(cell)[3]:.3f}) {e1:.2e} | {c0:.4f} {b0:.4f} {e0:.2e} | {k0 * e0 + k1 * e1:.2e} | "
              + " ".join(f"{k0 * e0 + k1 * R.err(x, b1, s, a):.3g}" for x in (r / 2, 0.0)))


def decide(a, b, c):
    """Errors of the imitation -> what runs (amendments 2 and 11)"""
    against = [n for n, x in (("B", b), ("C", c)) if x >= 0.03]
    return dict(A=a, B=b, C=c, networks=bool(a > 0.01), against_P1=bool(a <= 0.01), against_P2=against)


def run():
    assert json.loads((C.HOME / "games-tested.json").read_text())
    assert decide(0.01, 0.029, 0.029) == dict(A=0.01, B=0.029, C=0.029, networks=False, against_P1=True, against_P2=[]) and decide(0.0101, 0.03, 0.0)["networks"] and decide(1, 0.03, 0.04)["against_P2"] == ["B", "C"]
    games = [json.loads(G.path(*x).read_text()) for x in RUNS]
    with C.lock(90):
        t, q, _ = tiny.learn(OWNER, S1, S2, np.array([g["chance"] for g in games]), np.array([g["value"] for g in games]), [G.CELLS[c]["pull"] for c, _ in RUNS], 0.05 * np.ones(len(RUNS)),
                             seeds=SEEDS, passes=1000, games=G.GAMES, seed0=67, keep=1)
    assert q.shape == (1000, len(RUNS), SEEDS, 4) and (t == np.arange(1, 1001)).all()
    np.savez_compressed(C.HOME / "imitation.npz", q=q)
    rows, late, means = [], t >= FIRST, {}
    assert late.sum() == 481
    for i, (cell, common) in enumerate(RUNS):
        whole, e0, e1 = (x[late].mean(0) for x in errors(cell, common, q[:, i]))
        k0, k1 = (k for k, _, _ in G.questions(cell, common))
        call, r = q[late, i, :, 3], G.exact(cell, common)[3]
        means[cell, common] = float(whole.mean())
        rows += [dict(cell=cell, common=common, seed=s + 1, error=whole[s], common_part=k0 * e0[s], seldom_part=k1 * e1[s], call=call[:, s].mean(), low=(call[:, s] < r / 2).mean()) for s in range(SEEDS)]
        print(f"{cell} {common:5}: whole {whole.mean():.4f} (seeds {whole.min():.4f} to {whole.max():.4f}), of it seldom {k1 * e1.mean():.4f}, common {k0 * e0.mean():.4f}; call {call.mean():.3f} (right {r:.3f}), under half of right in {100 * (call < r / 2).mean():.0f}% of the readings, "
              f"{(call < r / 2).any(0).sum()} seeds; call by pass " + " ".join(f"{x}:{q[x - 1, i, :, 3].mean():.2f}" for x in range(100, 1001, 100)), flush=True)
    C.write(C.RESULTS / "t67-imitation.csv", pd.DataFrame(rows).to_csv(index=False, float_format="%.10g", lineterminator="\n"))
    d = decide(*(means[c, "alike"] for c in "ABC"))
    C.write(C.HOME / "imitation.json", json.dumps(d))
    print("networks run" if d["networks"] else "A keeps its answer (0.01 or less): all tables, no networks", "|", f"against P2 in {d['against_P2']}: A's table alone, then tell" if d["against_P2"] else "P2 isn't contradicted")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "rest", "run"):
        sys.exit(__doc__)
    C.begin(f"imitation {what}")
    with C.lock(90):
        dict(test=test, rest=rest, run=run)[what]()
