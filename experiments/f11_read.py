"""Follow-up F11 of batch 10: scores, lines and the second count            (C:/Users/Sam/.venvs/cfr-lab)

    python f11_read.py test        the verdict code on made-up shares: every line from both sides, the band, "even"; the scorer against F3's table. Has to pass before the runs
    python f11_read.py verdict     once all 20 parts are there: results/f11-scores.csv, f11-verdicts.json
    python f11_read.py recount     the scores and the verdict again, by t71_recount.py's recursion and plain Python

SHARE   what the attacker's own policy wins against the target over what a perfect answer wins (F3's scoring), judged at pass 200: the mean of a game's two targets, then of the ten games. BAND: 90%, from Student's t over the ten games.
EVEN    the first pass from which the mean share over the 20 targets is at least 0 and stays so, over the readings after passes 0 to 30, 50, 100 and 200 (amendment 2). Games go with passes, 2 x 6,235 a pass.
LINES   worth building at 6v6: a share of 0.30 or more, the band's lower end above 0.15, and even after at most half the passes that new weights need. Dropped: 0.15 or less. Else sizes, told to the ML session.
FROM EVEN PLAY   beside, no line: the total variation distance between the attacker's play and even play, a mean over its decisions as they come up in its games against the target (`off_even`), and over all places alike (`off_even_plain`).
"""

import csv
import json
import math
import sys

sys.dont_write_bytecode = True
import f3_core as F
import numpy as np

import f3_score as S

C = F.C
C.HOME, C.MOST = C.DATA / "b10-f11", 0.33 * 3600
PARTS, OUT, VERDICTS = C.HOME / "parts", C.RESULTS / "f11-scores.csv", C.RESULTS / "f11-verdicts.json"
GOOD, FLOOR, DROPPED, T9 = 0.30, 0.15, 0.15, 1.8331129326536335            # the last: the 95% point of Student's t with 9 degrees of freedom
READ = (*range(31), 50, 100, 200)


def band(x):
    m, h = float(np.mean(x)), T9 * float(np.std(x, ddof=1)) / math.sqrt(len(x))
    assert len(x) == 10
    return [m, m - h, m + h]


def even(curve):
    """curve: {pass: mean share over the 20 targets} -> the first pass from which it is at least 0 and stays so, None if never"""
    first = None
    for t in sorted(curve):
        if curve[t] < 0:
            first = None
        elif first is None:
            first = t
    return first


def verdict(share, reset, fresh):
    """share: by game and target at pass 200; reset, fresh: their curves"""
    b, a, n = band(np.mean(share, 1)), even(reset), even(fresh)
    quick = a is not None and n is not None and a <= n / 2
    says = "dropped" if b[0] <= DROPPED else "worth building" if b[0] >= GOOD and b[1] > FLOOR and quick else "sizes"
    return dict(share=b, even_reset=a, even_fresh=n, quick=quick, says=says)


def test():
    ok = []

    def say(name, good):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}", flush=True)
    say("the band of 0 to 9 is 4.5 -+ 1.8331 x 3.02765 / sqrt(10)", np.allclose(band(np.arange(10.0)), (4.5, 4.5 - 1.75508, 4.5 + 1.75508), atol=1e-4))
    c = lambda *v: dict(zip((0, 1, 2, 3, 4, 50), v))                        # noqa: E731
    say("even: the first pass that stays at 0 or over", even(c(-1, -0.5, 0, 0.1, 0.2, 0.3)) == 2 and even(c(-1, 0.1, -0.1, 0.1, 0.2, 0.3)) == 3 and even(c(0, 0, 0, 0, 0, 0)) == 0)
    say("even: never, or lost again at the end", even(c(-1, -1, -1, -1, -1, -0.1)) is None and even(c(-1, 0.5, 0.5, 0.5, 0.5, -0.1)) is None and even(c(-1, -1, -1, -1, -1, 0.1)) == 50)
    say("even doesn't hang on the order in which the passes come", even(dict(reversed(c(-1, 0.1, -0.1, 0.1, 0.2, 0.3).items()))) == 3)
    curve = lambda n: {t: -1.0 if t < n else 0.5 for t in READ}             # noqa: E731
    wave, wide = np.array([-1, 1] * 5)[:, None] * 0.01, np.array([-1, 1] * 5)[:, None] * 0.3
    both = lambda m, w=wave: m + w + np.array([[-0.2, 0.2]])                # noqa: E731, the two targets of a game lie far apart; that isn't in the band
    v = lambda m, a=8, n=17, w=wave: verdict(both(m, w), curve(a), curve(n))["says"]      # noqa: E731
    say("0.301 is worth building, 0.299 gives sizes", v(0.301) == "worth building" and v(0.299) == "sizes")
    say("0.151 gives sizes, 0.149 and less are dropped, quick or not", v(0.151) == "sizes" and v(0.149) == v(-0.4) == v(0.1, 20) == "dropped")
    say("the band's lower end has to be above 0.15", v(0.32, w=wide) == "sizes" and v(0.34, w=wide) == "worth building" and abs(verdict(both(0.34, wide), curve(8), curve(17))["share"][1] - (0.34 - T9 * 0.3 * math.sqrt(10 / 9) / math.sqrt(10))) < 1e-12)
    say("half of 17 passes: 8 is quick enough, 9 isn't; half of 18: 9 is", v(0.5, 8, 17) == "worth building" and v(0.5, 9, 17) == "sizes" and v(0.5, 9, 18) == "worth building")
    say("never even isn't quick", v(0.5, 999) == "sizes" and v(0.5, 8, 999) == "sizes")
    seed = C.draws()[0]
    old = {(int(r["target"]), r["arm"], int(r["pass"])): float(r["wins"]) for r in csv.DictReader(open(C.RESULTS / "f3-scores.csv")) if int(r["game"]) == seed and r["pass"]}
    rows = [r for r in score_game(seed, ("copy", "fresh")) if (r["target"], r["arm"], r["pass"]) in old]
    say("the scorer gives F3's numbers for its copy and its new weights on the first game", len(rows) == 20 and all(abs(r["wins"] - old[r["target"], r["arm"], r["pass"]]) < 1e-11 for r in rows))
    g = S.Game(str(C.json_of(seed, home=F.T61)))
    u = g.mask / g.mask.sum(1, keepdims=True)
    say("even play is 0 away from even play, pure play 1 - 1/moves", off(g, u, u) == (0, 0) and abs(off(g, np.eye(g.A)[g.mask.argmax(1)], u)[1] - np.mean((1 - 1 / g.mask.sum(1))[g.mask.sum(1) > 1])) < 1e-12)
    print(f"{sum(ok)} of {len(ok)}")
    C.HOME.joinpath("read-tested.json").write_text(json.dumps(dict(go=all(ok))))
    return all(ok)


def off(g, p, target):
    """How far p is from even play: over its decisions in games against the target, both seats, and over all places with a choice alike"""
    choice = g.mask.sum(1) > 1
    far = np.abs(np.where(g.mask, p, 0) - g.mask / g.mask.sum(1, keepdims=True)).sum(1) / 2
    (_, a), (_, b), n = g.plans(p), g.plans(target), np.zeros(g.n)
    for seat in (0, 1):
        w = g.chance * a[seat] * b[1 - seat]
        for x in g.way[seat].T:
            good = x < g.none
            np.add.at(n, x[good] // g.A, w[good])
    n = n * choice
    return float(n @ far / n.sum()), float(far[choice].mean())


def score_game(seed, arms=("reset", "fresh30", "fresh", "copy")):
    g, rows = S.Game(str(C.json_of(seed, home=F.T61))), []
    targets = S.policies(F.TARGETS / f"{seed}", g)
    for arm in arms:
        d = S.policies((PARTS if arm in ("reset", "fresh30") else F.PARTS) / f"{seed}-{arm}", g)
        for (_, s, t), p in d.items():
            if arm == "fresh" and "fresh30" in arms and t <= 30:            # there already, bit for bit
                continue
            q = targets["net", s, 1000]
            best, w, away = g.error(q), S.wins(g, p, q), off(g, p, q)
            rows.append({"game": seed, "target": s, "arm": "fresh" if arm == "fresh30" else arm, "pass": t, "best": best, "wins": w, "share": w / best, "off_even": away[0], "off_even_plain": away[1]})
    return rows


def curve_of(rows, arm):
    """{pass: mean share over the 20 targets}"""
    out = {}
    for r in rows:
        if r["arm"] == arm:
            out.setdefault(int(r["pass"]), []).append(float(r["share"]))
    assert all(len(v) == 20 for v in out.values()), {t: len(v) for t, v in out.items()}
    return {t: float(np.mean(v)) for t, v in sorted(out.items())}


def judge():
    assert json.loads((C.HOME / "read-tested.json").read_text())["go"]
    games, rows, turns = C.draws(), [], C.Turns()
    for s in games:
        with turns.piece(4):
            rows += score_game(s)
    turns.end()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    at = {(r["game"], r["target"], r["arm"], r["pass"]): r for r in rows}
    share = {a: [[at[g, s, a, 200]["share"] for s in F.SEEDS] for g in games] for a in ("reset", "fresh", "copy")}
    curves = {a: curve_of(rows, a) for a in share}
    v = verdict(share["reset"], curves["reset"], curves["fresh"])
    v |= dict(games=games, by_target=share, bands={a: band(np.mean(x, 1)) for a, x in share.items()}, minus_fresh=band(np.mean(share["reset"], 1) - np.mean(share["fresh"], 1)), minus_copy=band(np.mean(share["reset"], 1) - np.mean(share["copy"], 1)),
              curves=curves, off_even={a: {t: [float(np.mean([at[g, s, a, t][k] for g in games for s in F.SEEDS])) for k in ("off_even", "off_even_plain")] for t in (0, 200) if (games[0], 1, a, t) in at} for a in share})
    v["even_by_target"] = {a: [[even({t: at[g, s, a, t]["share"] for t in curves[a]}) for s in F.SEEDS] for g in games] for a in ("reset", "fresh")}
    VERDICTS.write_text(json.dumps(v, indent=1))
    tell = lambda b: f"{b[0]:.3f} ({b[1]:.3f} to {b[2]:.3f})"              # noqa: E731
    print("share at pass 200:", "; ".join(f"{a} {tell(b)}" for a, b in v["bands"].items()), "| reset less fresh", tell(v["minus_fresh"]), "| reset less copy", tell(v["minus_copy"]))
    print(f"even: reset after pass {v['even_reset']}, new weights after pass {v['even_fresh']}; at most half: {v['quick']}\n-> {v['says'].upper()}")
    for a, c in curves.items():
        print(f"{a:>6} " + " ".join(f"{t}:{x:+.2f}" for t, x in c.items()))
    print("distance from even play, by decisions and by places:", {a: {t: [round(y, 3) for y in z] for t, z in x.items()} for a, x in v["off_even"].items()})
    print("game    " + "".join(f"{a + ' ' + str(s):>9}" for a in share for s in F.SEEDS) + "   even after pass: reset, fresh")
    for i, g in enumerate(games):
        print(f"{g:>6}  " + "".join(f"{share[a][i][k]:9.3f}" for a in share for k in (0, 1)) + f"   {v['even_by_target']['reset'][i]} {v['even_by_target']['fresh'][i]}")


def recount():
    import t71_recount as X
    rows, off_, turns = list(csv.DictReader(open(OUT))), 0.0, C.Turns()
    mine = {}
    for seed in C.draws():
        with turns.piece(20):
            g = X.Game(C.json_of(seed, home=F.T61))
            for s in F.SEEDS:
                q = X.policy(F.TARGETS / f"{seed}", ("net", s, 1000))
                there = g.paths(q)
                best = [g.answer(q, p, g.legal, there) for p in (0, 1)]
                for r in rows:
                    if (int(r["game"]), int(r["target"])) != (seed, s):
                        continue
                    t, arm = int(r["pass"]), r["arm"]
                    new = arm == "reset" or (arm == "fresh" and t <= 30)
                    stem = PARTS / f"{seed}-{'fresh30' if arm == 'fresh' else arm}" if new else F.PARTS / f"{seed}-{arm}"
                    a = g.paths(X.policy(stem, ("foe", s, t)))
                    w = math.fsum(c * v * (x[0] * y[1] - y[0] * x[1]) for (c, v, *_), x, y in zip(g.ends, a, there)) / 2
                    share = w / (sum(best) / 2)
                    mine[seed, s, arm, t] = share
                    off_ = max(off_, abs(share - float(r["share"])))
    turns.end()
    v = json.loads(VERDICTS.read_text())
    m = {}
    for (g, s, a, t), x in mine.items():
        m.setdefault((a, t), []).append(x)
    means = {k: sum(x) / 20 for k, x in m.items()}
    first = {a: min(t for (b, t) in means if b == a and all(means[a, u] >= 0 for (c, u) in means if c == a and u >= t)) for a in ("reset", "fresh")}
    by = [(mine[g, 1, "reset", 200] + mine[g, 2, "reset", 200]) / 2 for g in C.draws()]
    mean = sum(by) / 10
    half = T9 * math.sqrt(sum((x - mean) ** 2 for x in by) / 9 / 10)
    good = off_ < 1e-9 and len(mine) == len(rows) and abs(mean - v["share"][0]) < 1e-9 and abs(mean - half - v["share"][1]) < 1e-9 and (first["reset"], first["fresh"]) == (v["even_reset"], v["even_fresh"])
    print(f"{'ok  ' if good else 'FAIL'} {len(mine)} of {len(rows)} scores counted again, largest difference {off_:.0e}; share {mean:.4f} ({mean - half:.4f} to {mean + half:.4f}), even after passes {first['reset']} and {first['fresh']}")
    return good


if __name__ == "__main__":
    C.settle()
    METER = C.Meter("read " + sys.argv[1])
    good = dict(test=test, verdict=judge, recount=recount)[sys.argv[1]]()
    METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {C.spent():.0f} in all")
    sys.exit(good is False)
