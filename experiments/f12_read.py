"""F12: scores, lines and the second count            (C:/Users/Sam/.venvs/cfr-lab)

    python f12_read.py test        the lines on made-up numbers. Has to pass before the runs
    python f12_read.py score       every kept policy of the parts that are there -> results/f12-scores.csv, in the columns of t76-scores.csv
    python f12_read.py verdict     -> results/f12-verdicts.json
    python f12_read.py recount     errors, ratios and words again, by t71_recount.py's recursion and plain Python

ERRORS as in topic 76: whole error, both seats, Goofspiel's own payoffs (a win about 1) or payoffs of range 2, the mean of passes 800, 900 and 1,000. A RATIO is the arm's over PPO's at its best rate (Goofspiel 0.01, cards 0.001) on the same
game, both seeds' mean, the averaged weights over PPO's averaged and the last over PPO's last (amendment 12); over the six games the geometric mean, with a 90% band from Student's t on the logs.
WORDS     cures: 0.4 or less in both weights. Lost: 0.75 or more in both. Swings: averaged 0.4 or less and last 0.75 or more ("averaging does instead of turns"). Else between, and that is no row: sizes.
NEAR      on cards, a ratio within 15% of a line asks for PPO at 0.01 on these games (amendment 13)
THE ROW (amendment 15)   no floor cures cards, at once is lost or swings in Goofspiel: on cards neither is the cure, exact worths are; in Goofspiel turns are needed, by a table, too. For the two cells that didn't run it is the word of the aim
          as a table. If no floor doesn't cure cards, or at once cures Goofspiel, those two cells run as well, and the plan's rows are read
"""

import json
import math
import statistics
import sys

sys.dont_write_bytecode = True
import f12_core as K                                                        # first: it sets the processor
from f12_core import C

OUT, VERDICTS = C.RESULTS / "f12-scores.csv", C.RESULTS / "f12-verdicts.json"
CURES, LOST, NEAR, T5, TINY = 0.4, 0.75, 1.15, 2.015048372669157, 1e-12      # T5: the 95% point of Student's t with 5 degrees of freedom
COLUMNS = ("err", "open", "hidden", "drop", "lead")


def over(arm, base):
    """arm, base: errors by game -> [geometric mean of the ratios, its band]"""
    x = [math.log(a / b) for a, b in zip(arm, base, strict=True)]
    m, h = statistics.fmean(x), T5 * statistics.stdev(x) / math.sqrt(len(x))
    assert len(x) == 6
    return [math.exp(m), math.exp(m - h), math.exp(m + h)]


def word(averaged, last):
    if averaged <= CURES + TINY and last <= CURES + TINY:
        return "cures"
    if averaged >= LOST - TINY and last >= LOST - TINY:
        return "lost"
    return "swings" if averaged <= CURES + TINY and last >= LOST - TINY else "between"


def near(*ratios):
    return any(line / NEAR <= x <= line * NEAR for x in ratios for line in (CURES, LOST))


def says(w):
    """w: {(arm, family): word} of what has run"""
    a, b, c, d = (w.get(k) for k in (("V-nofloor", "cards"), ("V-once", "goofspiel"), ("V-nofloor", "goofspiel"), ("V-once", "cards")))
    if c is None and d is None:
        if a != "cures" or b == "cures":
            return "against the expected row: the other two cells have to run"
        if b in ("lost", "swings"):
            return "On cards neither the floor nor the turns are the cure: exact worths are. In Goofspiel turns are needed. For no floor in Goofspiel and for at once on cards this is the word of the aim as a table, not of a network"
        return "No floor cures cards; at once lies between in Goofspiel, and no row has that: sizes"
    gone = ("lost", "swings")
    if a == c == b == d == "cures":
        return "Neither is needed: exact worths do it"
    if a == "lost" and c == "cures" and b in gone and d == "cures":
        return "Two faults. A floor for cards, turns or a stronger pull for Goofspiel"
    if (a == c == "lost" and b == d == "cures") or (b in gone and d in gone and a == c == "cures"):
        return "One fault, and that part is its cure: " + ("the floor" if a == "lost" else "the turns")
    if a == c == "cures" and d == "cures" and b in gone:
        return "On cards neither is the cure: exact worths are. In Goofspiel turns are needed, by a table, too"
    return "Sizes, by family. No sentence about the cause"


def test():
    ok = []

    def say(name, good):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}", flush=True)
    say("cures at 0.4 in both weights, lost at 0.75 in both, swings, between", [word(*x) for x in ((0.4, 0.4), (0.4, 0.41), (0.41, 0.4), (0.75, 0.75), (0.74, 0.75), (0.75, 0.74), (0.4, 0.75), (0.1, 9), (0.4, 0.74), (0.41, 0.75), (0.01, 0.01), (9, 0.1))]
        == ["cures", "between", "between", "lost", "between", "between", "swings", "swings", "between", "between", "cures", "between"])
    say("within 15% of a line, from both sides", [near(x) for x in (0.347, 0.349, 0.459, 0.461, 0.651, 0.653, 0.862, 0.863)] == [False, True, True, False, False, True, True, False] and near(0.01, 0.4) and not near(0.01, 0.01))
    x = over([1, 2, 1, 2, 1, 2], [1] * 6)
    say("the band on the logs", abs(x[0] - math.sqrt(2)) < 1e-12 and abs(math.log(x[2] / x[0]) - T5 * (math.log(2) / 2 * math.sqrt(6 / 5)) / math.sqrt(6)) < 1e-12 and abs(x[0] ** 2 - x[1] * x[2]) < 1e-12)
    say("a ratio is by game: scaling one game's errors changes nothing", all(abs(a - b) < 1e-12 for a, b in zip(over([1, 2, 3, 4, 5, 6], [2] * 6), over([10, 2, 3, 4, 5, 6], [20, 2, 2, 2, 2, 2]))))
    two = lambda a, b: says({("V-nofloor", "cards"): a, ("V-once", "goofspiel"): b})      # noqa: E731
    say("the expected row, lost or swinging, names what is the table's word", all("exact worths are" in two("cures", b) and "table" in two("cures", b) for b in ("lost", "swings")))
    say("the other two cells: no floor doesn't cure cards, or at once cures Goofspiel", all("have to run" in two(a, b) for a, b in (("lost", "lost"), ("between", "lost"), ("swings", "lost"), ("cures", "cures"))) and two("cures", "between").endswith("sizes"))
    four = lambda a, c, b, d: says({("V-nofloor", "cards"): a, ("V-nofloor", "goofspiel"): c, ("V-once", "goofspiel"): b, ("V-once", "cards"): d})      # noqa: E731
    say("the plan's rows", four("lost", "cures", "lost", "cures").startswith("Two faults") and four("lost", "lost", "cures", "cures").endswith("the floor") and four("cures", "cures", "lost", "lost").endswith("the turns") and four(*["cures"] * 4).startswith("Neither")
        and four("cures", "cures", "swings", "cures").startswith("On cards") and four("between", "cures", "lost", "cures").startswith("Sizes") and four("lost", "lost", "lost", "lost").startswith("Sizes"))
    base = ppo()
    say("PPO's errors come from topic 76's table: Goofspiel at 0.01 averaged 0.678, cards at 0.001 averaged 0.0387", abs(statistics.fmean(base["goofspiel", "avg"].values()) - 0.6782) < 1e-4 and abs(statistics.fmean(base["cards", "avg"].values()) - 0.0387) < 1e-4)
    v = {f: over([x for x in stored("V", f, "avg").values()], list(base[f, "avg"].values()))[0] for f in ("goofspiel", "cards")}
    say(f"and V over it: cards {v['cards']:.3f}, as in topic 76's verdict; Goofspiel {v['goofspiel']:.4f}", abs(v["cards"] - 0.1447) < 1e-4)
    print(f"{sum(ok)} of {len(ok)} hold")
    C.write(C.HOME / "read-tested.json", json.dumps(dict(go=all(ok))))
    return all(ok)


def pick(rows, family, arm, rate, who):
    out = {}
    for g in K.games(family):
        x = [float(r["err"]) for r in rows if (r["game"], r["arm"], float(r["rate"]), r["who"]) == (g, arm, rate, who) and int(r["t"]) in K.READ]
        assert len(x) == 6, (g, arm, rate, who, len(x))
        out[g] = statistics.fmean(x)
    return out


def ppo():
    rows = C.rows_of(C.RESULTS / "t76-scores.csv")
    return {(f, w): pick(rows, f, "P", K.BEST_P[f], w) for f in K.BEST_P for w in ("avg", "net")}


def stored(arm, family, who):
    return pick(C.rows_of(C.RESULTS / "t76-scores.csv"), family, arm, K.RATE, who)


def score():
    import t71_score as S
    rows, turn = [], C.Turn()
    for family in ("goofspiel", "cards"):
        for game in K.games(family):
            h = None
            for arm in ("V-nofloor", "V-once"):
                s = K.part(game, arm)
                if not s.with_name(s.name + ".csv").exists():
                    continue
                turn.piece(6)
                if h is None:
                    h, g = S.S.Game(str(K.file(game))), S.M.Game(str(K.file(game)))
                for (w, seed, t), p in S.stored(s).items():
                    x = S.measure(h, g, p)
                    rows.append(dict(family=family, game=game, arm=arm, rate=f"{K.RATE:g}", who=w, seed=seed, t=t, **{c: x[c] for c in COLUMNS}))
    turn.end()
    C.table(OUT, rows)
    print(f"{len(rows)} policies in {OUT.name}")


def verdict():
    rows, base, out, words = C.rows_of(OUT), ppo(), {}, {}
    for arm, family in dict.fromkeys((r["arm"], r["family"]) for r in rows):
        err = {w: pick(rows, family, arm, K.RATE, w) for w in ("avg", "net")}
        x = {w: over(list(err[w].values()), list(base[family, w].values())) for w in err}
        words[arm, family] = word(x["avg"][0], x["net"][0])
        out[f"{arm} {family}"] = dict(word=words[arm, family], averaged=x["avg"], last=x["net"], near=near(x["avg"][0], x["net"][0]) and family == "cards", over_V={w: over(list(err[w].values()), list(stored("V", family, w).values())) for w in err}, errors=err)
        print(f"\n{arm} on {family}: {words[arm, family].upper()}; averaged {x['avg'][0]:.4f} ({x['avg'][1]:.4f} to {x['avg'][2]:.4f}), last {x['net'][0]:.4f} ({x['net'][1]:.4f} to {x['net'][2]:.4f}) of PPO's" + ("; NEAR A LINE" if out[f"{arm} {family}"]["near"] else ""))
        print("  over V:", {w: [round(v, 3) for v in y] for w, y in out[f"{arm} {family}"]["over_V"].items()})
        print("     game   averaged: seeds 1 / 2      V        PPO  |  last: seeds 1 / 2        V        PPO")
        for g in K.games(family):
            line = ""
            for w in ("avg", "net"):
                one = [statistics.fmean(float(r["err"]) for r in rows if (r["game"], r["arm"], r["who"], r["seed"]) == (g, arm, w, s) and int(r["t"]) in K.READ) for s in ("1", "2")]
                line += f"   {one[0]:.4f} / {one[1]:.4f}   {stored('V', family, w)[g]:.4f}   {base[family, w][g]:.4f}"
            print(f"  {(g.split(':')[1].split('=')[1] if family == 'cards' else g.rsplit(':', 1)[1]):>7} {line}")
        for w in ("avg", "net"):
            print(f"  mean, {'averaged' if w == 'avg' else 'last'}: {statistics.fmean(err[w].values()):.4f}, V {statistics.fmean(stored('V', family, w).values()):.4f}, PPO {statistics.fmean(base[family, w].values()):.4f}; hidden "
                  f"{statistics.fmean(float(r['hidden']) for r in rows if (r['family'], r['arm'], r['who']) == (family, arm, w) and int(r['t']) in K.READ):.4f}")
    print("\nSAYS:", says(words))
    C.write(VERDICTS, json.dumps(dict(cells=out, says=says(words)), indent=1))


def recount():
    import t71_recount as X
    rows, off, turn, games, mine = C.rows_of(OUT), {}, C.Turn(), {}, {}
    for r in rows:
        turn.piece(4)
        if r["game"] not in games:
            games = {r["game"]: X.Game(K.file(r["game"]))}
        x = games[r["game"]].measure(X.policy(K.part(r["game"], r["arm"]), (r["who"], int(r["seed"]), int(r["t"]))))
        for k in COLUMNS:
            off[k] = max(off.get(k, 0.0), abs(x[k] - float(r[k])))
        if int(r["t"]) in K.READ:
            mine.setdefault((r["arm"], r["family"], r["who"]), {}).setdefault(r["game"], []).append(x["err"])
    turn.end()
    good, v, base = max(off.values()) < 1e-10, json.loads(VERDICTS.read_text())["cells"], ppo()
    print(f"{'ok  ' if good else 'FAIL'} {len(rows)} policies counted again; the largest differences: " + ", ".join(f"{k} {x:.0e}" for k, x in off.items()))
    for cell, x in v.items():
        arm, family = cell.split()
        q = [math.prod(sum(e) / len(e) / base[family, w][g] for g, e in mine[arm, family, w].items()) ** (1 / 6) for w in ("avg", "net")]
        w = "cures" if max(q) <= 0.4 else "lost" if min(q) >= 0.75 else "swings" if q[0] <= 0.4 and q[1] >= 0.75 else "between"
        same = abs(q[0] - x["averaged"][0]) < 1e-9 and abs(q[1] - x["last"][0]) < 1e-9 and w == x["word"]
        good &= same
        print(f"{'ok  ' if same else 'FAIL'} {cell}: averaged {q[0]:.4f}, last {q[1]:.4f}, {w}")
    return good


if __name__ == "__main__":
    what = (sys.argv[1:] or [""])[0]
    stages = dict(test=test, score=score, verdict=verdict, recount=recount)
    if what not in stages:
        sys.exit(__doc__)
    C.begin(f"read {what}")
    sys.exit(stages[what]() is False)
