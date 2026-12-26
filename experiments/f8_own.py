"""Follow-up F8, the coordinator's own recount, written before any of its trainings. Reads only the game files and the kept policies of topic 72 and of F8; takes the perfect answers from t72_own.py, which shares no code with
t71_score, t68_score or the F8 scripts.                              python experiments/f8_own.py [made-up]          prints only

S: pull 0.25. R: a quarter of the learning rate. Each over topic 72's stored runs of the same game, geometric means. Lines and rows: research_topics_9/follow-ups.md in claude-scratch, amendments 5 to 9 and the answer to them."""
import json, sys
from pathlib import Path
import numpy as np
from t72_own import D, Tree, flat, policies

G = [f"goofspiel:4:info=winners+noise:0.2:{s}" for s in (11055, 32059, 34790, 54930, 57825, 58803, 60007, 98108)]
DICE = [f"liars-dice:4+skew:0.5:{s}+noise:0.02:{s}" for s in (33221, 37692, 44630, 54464)]
FILE = {"S": "{game}-S-{player}", "R": "{game}-R-{player}"}                    # as F8's driver names them
END = (800, 900, 1000)


def word_of_s(ratio, table):
    return "no verdict" if table > 0.3 else "cures" if ratio <= 0.25 else "doesn't" if ratio >= 0.7 else "between"


def word_of_r(ratio, at500, at1000):
    return "cures" if ratio <= 0.25 else "between" if ratio < 0.7 else "no verdict" if at1000 < 0.8 * at500 else "doesn't"


def word_of_dice(hidden, whole):
    return "doesn't" if hidden >= 0.7 or whole >= 1 else "cures" if hidden <= 0.25 and whole <= 0.7 else "between"


def row(s, r):
    return {("cures", "doesn't"): "Pulls must fit the stakes", ("doesn't", "cures"): "The steps", ("cures", "cures"): "A fault of this setting, not of networks", ("doesn't", "doesn't"): "Neither"}.get((s, r), "Sizes only, no sentence about the cause")


if sys.argv[1:] == ["made-up"]:
    assert [word_of_s(*x) for x in ((.25, .1), (.7, .1), (.5, .1), (.1, .31))] == ["cures", "doesn't", "between", "no verdict"]
    assert [word_of_r(*x) for x in ((.2, 1, 1), (.8, 1, .79), (.8, 1, .81), (.5, 1, .1))] == ["cures", "no verdict", "doesn't", "between"]
    assert [word_of_dice(*x) for x in ((.1, .7), (.1, .8), (.1, 1), (.7, .1), (.3, .5))] == ["cures", "between", "doesn't", "doesn't", "between"]
    print("as it should be"); sys.exit()

gm = lambda x: float(np.exp(np.mean(np.log(x))))
E, W, O = {}, {}, {}                                                        # whole error by pass, open error by pass, beside: mending and pure play
for game in G + DICE:
    T = Tree(D / "t72/games" / f"{flat(game)}.json"); choice = T.ok.sum(1) > 1; stored = {pl: policies(D / "t72/parts" / f"{flat(game)}-{pl}", T.n, T.A) for pl in ("net", "table")}
    sets = {("old", pl): q for pl, q in stored.items()}
    for arm, pls in (("S", ("net", "table")), ("R", ("net",))):
        for pl in pls:
            if (arm, game in DICE) != ("R", True): sets[arm, pl] = policies(D / "f8/parts" / FILE[arm].format(game=flat(game), player=pl), T.n, T.A)
    calm = np.all([np.where(T.ok, stored["table"][("avg", s, 1000)], 0).max(1) < 0.9 for s in (1, 2)], axis=0) & choice
    for (arm, pl), q in sets.items():
        for w in ("avg", "net"):
            ts = sorted({t for v, s, t in q if v == w}); e = np.array([[T.errors(q[(w, s, t)]) for t in ts] for s in (1, 2)]).mean(0); E[game, arm, pl, w], W[game, arm, pl, w] = dict(zip(ts, e[:, 0])), dict(zip(ts, e[:, 0] - e[:, 1]))
        if pl == "net":
            x = []
            for s in (1, 2):
                p, t = q[("avg", s, 1000)], stored["table"][("avg", s, 1000)]; v = T.visits(p); low = (v < 1000)[:, None]; pure = np.where(T.ok, p, 0).max(1) > 0.99
                x.append([T.errors(p)[0], T.errors(np.where(low, t, p))[0], T.errors(np.where(low, p, t))[0], (v * (pure & calm)).sum() / v[choice].sum()])
            O[game, arm] = np.mean(x, 0)
end = lambda A, *k: np.mean([A[k][t] for t in END])
for name, games in (("Goofspiel", G), ("dice", DICE)):
    print(name)
    for arm, pl in (("old", "net"), ("old", "table"), ("S", "net"), ("S", "table"), ("R", "net")):
        if name == "dice" and arm == "R": continue
        e, h = np.array([end(E, g, arm, pl, "avg") for g in games]), np.array([max(end(W, g, arm, pl, "avg"), .002) for g in games]); e0, h0 = np.array([end(E, g, "old", pl, "avg") for g in games]), np.array([max(end(W, g, "old", pl, "avg"), .002) for g in games])
        last = gm([end(E, g, arm, pl, "net") for g in games]); print(f"  {arm:3} {pl:5} whole {e.mean():.3f}, over the stored {gm(e / e0):.3f}, hidden over the stored {gm(h / h0):.3f}, last weights {last:.3f} | by game " + " ".join(f"{x:.3f}" for x in e))
        print("            passes " + " ".join(f"{t}:{np.mean([E[g, arm, pl, 'avg'][t] for g in games]):.3f}" for t in range(200, 1001, 100)))
        if pl == "net": m = np.mean([O[g, arm] for g in games], 0); print(f"            at pass 1,000: as it is {m[0]:.3f}, mended at rare places {m[1]:.3f}, at the others {m[2]:.3f}; over 99% where the stored table has no 90%: {m[3]:.3f} of the decisions")
ratio = lambda arm, games, A=E, f=0: gm([max(end(A, g, arm, "net", "avg"), f) / max(end(A, g, "old", "net", "avg"), f) for g in games]); at = lambda t: gm([E[g, "R", "net", "avg"][t] for g in G])
s, r = word_of_s(ratio("S", G), np.mean([end(E, g, "S", "table", "avg") for g in G])), word_of_r(ratio("R", G), at(500), at(1000)); d = word_of_dice(ratio("S", DICE, W, .002), ratio("S", DICE))
print(f"S {ratio('S', G):.3f}: {s}. R {ratio('R', G):.3f}: {r} (500 to 1,000: {at(500):.3f} to {at(1000):.3f}). Dice, hidden {ratio('S', DICE, W, .002):.3f}, whole {ratio('S', DICE):.3f}: {d}\n{row(s, r)}" + ("" if d == s else ". Said of Goofspiel alone, as dice disagree"))
