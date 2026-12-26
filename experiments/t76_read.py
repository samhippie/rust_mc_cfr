"""Topic 76: scores of the kept policies, the lines, what stands beside them, and the second count            (C:/Users/Sam/.venvs/cfr-lab)

    python t76_read.py test        every line from both sides, the bands, "only softer", the condition for "doesn't" and the locked runs, on made-up numbers
    python t76_read.py score       every kept policy of the parts that are there, and of topic 69's stored P on cards -> results/t76-scores.csv
    python t76_read.py gate RATE   P's whole, hidden and open error for each Goofspiel game and seed, at RATE and at 0.001, and the plan's gate
    python t76_read.py look        how pure the play is beside the exact play, and the locked runs -> results/t76-look.csv. For P on Goofspiel SEEN AFTERWARDS (2026-12-26, after the first rates)
    python t76_read.py soft        "only softer": P softened until as mixed as each arm that cures -> results/t76-soft.csv
    python t76_read.py verdict     from these tables -> results/t76-verdicts.json, and the tables by game and seed
    python t76_read.py recount     errors, ratios and words again, from the raw files, by t71_recount.py's recursion and plain Python

SIZES are Goofspiel's own payoffs (a win is about 1) for Goofspiel and payoffs of range 2 for cards, both seats together. The error of a run is the mean of passes 800, 900, 1,000 (PT and PL: 1,600, 1,800, 2,000), averaged weights.
HIDDEN is what perfect answers win only with moves that the network plays under 0.1%, OPEN the rest (t71_score.py).
THE GATE: at the best rate, a plain mean of the whole errors over the six games and both seeds under 0.2 means "the fault needs luck", and the other arms aren't run on Goofspiel.

THE LINES (the plan with its amendments, the lab's proposals 10 to 15 and the answer to them; coded before any other arm than P was trained). A RATIO is the arm's error over P's on the same game, both seeds' mean; over games the
geometric mean. All limits count as reached at the value itself.
  the word        CURES at 0.4 or less, DOESN'T at 0.75 or more, else BETWEEN
  doesn't         counts only if the aim played as a table reaches 0.02 or less on every game of the family AND the arm's error is at most twice P's on four K1 games (geometric mean). Else NO VERDICT, badly tuned
  the band        the middle 90% of the geometric mean over all 6^6 ways of drawing six games again. It is given, no line reads it
  P               Goofspiel: at 0.003. Cards: topic 69's at 0.001; if an arm's ratio lies within 15% of a line (line / 1.15 to line x 1.15), P is also run at 0.01 and read at the better of the two
  V first         V cures: no word about the weighting; in Goofspiel PT runs. V doesn't: M and E run and are read over P. V between: M and E run and are read over V, by the same two limits
  PT              cures: both seats at once was the cause. Else NO VERDICT if the resting seat's play moves half as far in a pass as the learning seat's, or more. Else at 0.75 or more it is PPO's other parts
  P25             "does as well" at up to 1.25 times the curing arm's error
  only softer     P's play is softened until it is as mixed as the curing arm's; if that comes within 1.25 times the arm's error, the arm only softened. The plan leaves open how; here two ways (a share of even play; all chances to a power
                  under 1, normalised) and two counts of "mixed" (entropy over the places with a choice, by their visits in the play itself or all alike). The word goes by the way with the LEAST error, which is the hardest on the arm
CONTROLS        (points 16 and 17, set after PT cured and before they ran; Goofspiel alone) PL, "P long", is PT without the turns; "the best P" is P at the rate with the lowest geometric mean over the six games
                  PT over PL at 0.4 or less and over the best P at 0.4 or less: both seats at once is the main cause. Over PL at 0.75 or more: it was the longer, slower training. Over PL at 0.4 or less, over the best P above 0.4: the
                  turns help, how much larger steps would do as well is open. Else sizes only
LOCKED          a run whose averaged weights at the last pass give one move over 99% at every place with a choice that comes up once a pass or more. Stands beside every arm (proposal 15), no line reads it
"""

import itertools
import json
import math
import statistics
import sys

sys.dont_write_bytecode = True
import t71_core as C
import t76_run as R

TUNED = R.FIRST_TUNE["goofspiel"]                                          # P's first rates
OUT, COLUMNS, GATE = C.RESULTS / "t76-scores.csv", ("err", "open", "hidden", "drop", "lead"), 0.2
CURES, NOT, TABLE, K1, NEAR, AS_WELL, HALF, SOFT = 0.4, 0.75, 0.02, 2.0, 1.15, 1.25, 0.5, 1.25
P_RATE, SEEDS = {"goofspiel": 0.003, "cards": 0.001}, (1, 2)


def parts():
    """[(family, game, arm, rate, stem)] of all that are there, and topic 69's stored P on cards, which is P at 0.001"""
    out = []
    for f in sorted(f for f in (C.HOME / "parts").glob("*.csv") if not f.name.endswith(".moved.csv")):
        name, arm, rate = f.stem.rsplit("-", 2)
        game = json.loads(f.with_suffix(".json").read_text())["game"]
        assert C.file_of(game) == name
        out.append((R.family_of(game), game, arm, float(rate), f.with_suffix("")))
    return out + [("cards", R.SIGNAL.format(s), "P", 0.001, R.stored(s)) for s in R.CARDS]


def read_at(arm):
    return (1600, 1800, 2000) if arm in ("PT", "PL") else (800, 900, 1000)


def score():
    import t71_score as S
    rows = C.rows_of(OUT) if OUT.exists() else []
    had, turn = {(r["game"], r["arm"], float(r["rate"])) for r in rows}, C.Turn()
    for family, game, arm, rate, stem in parts():
        if (game, arm, rate) in had:
            continue
        turn.piece(6)
        path = str(R.file(game))
        h, g = S.S.Game(path), S.M.Game(path)
        for (w, s, t), p in S.stored(stem).items():
            x = S.measure(h, g, p)
            rows.append(dict(family=family, game=game, arm=arm, rate=f"{rate:g}", who=w, seed=s, t=t, **{c: x[c] for c in COLUMNS}))
    turn.end()
    C.table(OUT, rows)
    print(f"{len(rows)} policies in {OUT.name}; {C.spent():.0f} core-seconds")


def errors(rows, game, arm, rate, seed, column="err", ts=None):
    x = [float(r[column]) for r in rows if (r["game"], r["arm"], float(r["rate"]), r["who"], int(r["seed"])) == (game, arm, rate, "avg", seed) and int(r["t"]) in (ts or read_at(arm))]
    assert len(x) == len(ts or read_at(arm))
    return statistics.fmean(x)


def gate(best):
    rows, mean = C.rows_of(OUT), {}
    for rate in dict.fromkeys((float(best), 0.001)):
        print(f"P at {rate:g}")
        print(f"{'game':>8} {'seed':>4} {'whole':>8} {'hidden':>8} {'open':>8}   whole at 300, 500, 1,000")
        for g in R.games("goofspiel"):
            for s in (1, 2):
                x = [errors(rows, g, "P", rate, s, c) for c in ("err", "hidden", "open")]
                mean.setdefault(rate, []).append(x)
                print(f"{g.rsplit(':', 1)[1]:>8} {s:>4} " + " ".join(f"{v:8.4f}" for v in x) + "   " + " ".join(f"{errors(rows, g, 'P', rate, s, ts=(t,)):.3f}" for t in (300, 500, 1000)))
        print(f"{'mean':>13} " + " ".join(f"{statistics.fmean(v):8.4f}" for v in zip(*mean[rate])))
    whole = statistics.fmean(x[0] for x in mean[float(best)])
    print(f"the gate, at {float(best):g}: {whole:.4f} is " + (f"under {GATE}: the fault needs luck, the other arms aren't run on Goofspiel" if whole < GATE else f"not under {GATE}: the other arms are run"))


def exact_play(game, j):
    """UC's play as places x kinds of moves"""
    import numpy as np
    import t71_play as Y
    _, t, x, _ = Y.exact(game)
    out = np.zeros((t.NI, j["actions"]))
    for i in range(t.NI):
        out[i, j["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
    return out


def look():
    """The last pass of every part, the averaged and the last weights, beside exact play (UC) and even play. A place counts if it has a choice and comes up at least once a pass (49,880 games) in the play that is looked at.
      places, pure            how many count, and at how many of them one move has over 99%; `locked` if at all
      decisions               the share of all decisions with a choice that come up at such pure places
      exact_there             at how many of the places reached exact play, too, gives one move over 99% (its own reach isn't asked)
      hidden                  the part of the error that perfect answers win only with moves under 0.1%
      seldom_mended, rest_mended      the error left when exact play is put in at the places under one visit a pass, or at all the others
    Goofspiel alone, which has no chance moves:
      line, cards             the chance of the likeliest ending, and the cards bid there, seat 1's/seat 2's
      largest                 the largest error that any play can have: the best end for seat 1 plus the best end for seat 2; a best answer reaches either with certainty if the other seat plays into it"""
    import numpy as np
    import t71_score as S
    runs = [("first rates", TUNED, "P", R.stem(TUNED, "P", r, "rates"), r, (1,)) for r in (0.0003, 0.001, 0.003, 0.01)] + [(f, g, a, s, r, SEEDS) for f, g, a, r, s in sorted(parts(), key=lambda x: (x[0], x[1], x[2], x[3]))]
    rows, turn, last = [], C.Turn(), None
    for family, game, arm, stem, rate, seeds in runs:
        turn.piece(8)
        if game != last:
            path, last = str(R.file(game)), game
            h, g, j = S.S.Game(path), S.M.Game(path), json.loads(R.file(game).read_text())
            sure = set(j["chance"]) == {1.0}
            exact, choice = exact_play(game, j), g.mask.sum(1) > 1
            base = dict(family=family, game=game, largest=max(j["value"]) - min(j["value"]) if sure else "")

            def one(p):
                p = np.where(g.mask, p, 0)
                n, pure = g.visits(p, S.GAMES), p.max(1) > 0.99      # noqa: B023
                here, reach, few = choice & (n >= 1), g.plans(p)[1], (n < 1)[:, None]      # noqa: B023
                end = int((reach[0] * reach[1]).argmax())

                def whole(q):
                    return S.unit(g) * float(h.errors(q[:, :, None], h.ok[:, :, None])[0][0])      # noqa: B023
                return dict(error=whole(p), hidden=S.measure(h, g, p)["hidden"], seldom_mended=whole(np.where(few, exact, p)), rest_mended=whole(np.where(few, p, exact)), places=int(here.sum()), pure=int((here & pure).sum()),      # noqa: B023
                            locked=int(is_locked(int((here & pure).sum()), int(here.sum()))), decisions=float(n[choice & pure].sum() / n[choice].sum()), exact_there=int((here & (exact.max(1) > 0.99)).sum()),      # noqa: B023
                            line=float((reach[0] * reach[1]).max()) if sure else "", cards="/".join("".join(str(int(a % g.A) + 1) for a in w[end] if a < g.none) for w in g.way) if sure else "")      # noqa: B023
            rows += [dict(base, arm=w, rate="", who="", seed="", **one(p)) for w, p in (("even", g.mask / g.mask.sum(1, keepdims=True)), ("exact", exact))]
        d = S.stored(stem)
        rows += [dict(base, arm=arm, rate=f"{rate:g}", who=w, seed=s, **one(d[w, s, R.PASSES.get(arm, 1000)])) for s in seeds for w in ("avg", "net")]
    turn.end()
    C.table(C.RESULTS / "t76-look.csv", rows)
    for r in rows:
        if r["who"] != "net":
            print(f"{r['game'].split('seed=')[-1].split(':ranks')[0].rsplit(':', 1)[-1]:>6} {r['arm']:5} {r['rate']:6} {r['seed']!s:1}  error {r['error']:.4f}  pure {r['pure']:3} of {r['places']:3} places{', LOCKED' if r['locked'] else ''}, {r['decisions']:.1%} of decisions, exact play at {r['exact_there']:3}; {r['cards']} "
                  + (f"{r['line']:.3f}" if r["line"] != "" else "") + f"; hidden {r['hidden']:.3f}, exact play at seldom places leaves {r['seldom_mended']:.3f}, at the others {r['rest_mended']:.3f}")
    print(f"{C.spent():.0f} core-seconds")


# ---------------------------------------------------------------- the lines


def is_locked(pure, places):
    return places > 0 and pure == places


def gm(x):
    return math.exp(statistics.fmean(map(math.log, x)))


def band(ratios):
    """The middle 90% over every way of drawing the games again"""
    x = sorted(sum(c) for c in itertools.product([math.log(r) for r in ratios], repeat=len(ratios)))
    k = round(0.05 * (len(x) - 1))
    return math.exp(x[k] / len(ratios)), math.exp(x[len(x) - 1 - k] / len(ratios))


def over(a, b):
    """a, b: {game: error} -> the ratio, its band and the games'"""
    assert a.keys() == b.keys()
    each = [a[g] / b[g] for g in a]
    return dict(ratio=gm(each), band=band(each), games=dict(zip(a, each)), word=word(gm(each)))


def word(ratio):
    return "cures" if ratio <= CURES else "doesn't" if ratio >= NOT else "between"


def near(ratio):
    return any(line / NEAR <= ratio <= line * NEAR for line in (CURES, NOT))


def counts(said, aim, k1):
    """`doesn't` stands only if the aim is good and the arm does well where P does. aim: the table's largest error; k1: the arm's error over P's there, or None"""
    if said != "doesn't":
        return said
    return "no verdict: the aim isn't good enough" if aim is None or aim > TABLE else "doesn't, if K1 agrees" if k1 is None else "doesn't" if k1 <= K1 else "no verdict: badly tuned"


def word_pt(ratio, moved):
    if ratio <= CURES:
        return "cures"
    return "no verdict: the resting seat moves too far" if moved >= HALF else word(ratio)


def control(e):
    """e: {arm: {game: error}} with PT, PL and P at every rate as P@RATE -> what the two controls say"""
    best = min((a for a in e if a.startswith("P@")), key=lambda a: gm(e[a].values()))
    long, short = over(e["PT"], e["PL"]), over(e["PT"], e[best])
    a, b = long["word"], short["word"]
    text = ("Both seats at once is the main cause in Goofspiel" if b == "cures" else "The turns help. How much of it larger steps would do as well is open, sizes only") if a == "cures" else "It was the longer, slower training, not the turns" if a == "doesn't" else "Sizes only"
    return dict(best_P=best, PT_over_PL=long, PT_over_best_P=short, PL_over_best_P=over(e["PL"], e[best]), best_P_over_first=over(e[best], e["P@0.003"]), says=text)


ROWS = {("cures", "cures"): "The fading push, which is PPO's", ("doesn't", "cures"): "Learning by visits", ("doesn't", "doesn't"): "The network. It can't hold this play even when told the aim", ("cures", "doesn't"): "Counting places alike costs something. Show where E is off, say `the push`"}
SIZES = "Sizes only"


def says(v, m=None, e=None, pt=None, goofspiel=True):
    """The sentence of one family. v, m, e, pt: words (M's and E's over P, or over V if V lies between), None if not there"""
    if v == "cures":
        if not goofspiel:
            return "V cures: nothing about the weighting. PPO's own parts, or both seats at once"
        return {None: "V cures: nothing about the weighting. PT has to say whether it is both seats at once", "cures": "Both seats learning at once was the cause", "doesn't": "PPO's other parts (guessed worths, the clip), not the weighting"}.get(pt, f"V cures: nothing about the weighting. PT: {pt}")
    if m is None or e is None:
        return "M and E have to run"
    return ROWS.get((m, e), SIZES) + (" (M and E over V)" if v == "between" else "")


def judge(e, aim, k1, moved=None, soft=None, locked=None, goofspiel=True):
    """One family. e: {arm: {game: error}} with P and whatever is there; aim: the table's largest error; k1: {arm: ratio}; moved: PT's resting over learning; soft: {arm: least error of softened P over the arm's}"""
    out = dict(arms={})
    for a in (a for a in e if not a.startswith("P@") and a != "P"):
        x = over(e[a], e["P"])
        x["near"] = near(x["ratio"])
        x["counts"] = word_pt(x["ratio"], moved) if a == "PT" else counts(x["word"], aim, (k1 or {}).get(a))
        out["arms"][a] = x
    v, arms = out["arms"].get("V"), out["arms"]
    if v:
        read = {}
        for a in ("M", "E"):
            if a in arms:
                arms[a]["over_V"] = over(e[a], e["V"])
                read[a] = arms[a]["over_V"]["word"] if v["word"] == "between" else arms[a]["counts"]
        out["says"] = says(v["counts"] if v["word"] == "doesn't" else v["word"], read.get("M"), read.get("E"), arms["PT"]["counts"] if "PT" in arms else None, goofspiel)
    for a, x in arms.items():
        if x["word"] == "cures" and a != "P25":
            if "P25" in e:
                x["P25_over_it"] = gm([e["P25"][g] / e[a][g] for g in e[a]])
                x["P25_does_as_well"] = x["P25_over_it"] <= AS_WELL
            if soft and a in soft:
                x["softened_P_over_it"], x["only_softer"] = soft[a], soft[a] <= SOFT
    out["locked"] = locked or {}
    out["P_again"] = not goofspiel and "P@0.01" not in e and any(x["near"] for x in arms.values())
    return out


# ---------------------------------------------------------------- only softer


def soften(p, mask, way, x):
    """x from 0, the play itself, to 1, even play. `share`: that much even play mixed in; `power`: every chance to the power 1 - x, normalised"""
    import numpy as np
    if way == "share":
        return (1 - x) * p + x * mask / mask.sum(1, keepdims=True)
    q = np.where(mask, np.exp((1 - x) * np.log(np.maximum(p, 1e-300))), 0)
    return q / q.sum(1, keepdims=True)


def mixed(g, p, by):
    """The mean entropy over the places with a choice, `visits`: by their visits in this play, `alike`: each the same"""
    import numpy as np
    h, choice = -(np.where(p > 0, p, 1) * np.log(np.where(p > 0, p, 1))).sum(1), g.mask.sum(1) > 1
    w = g.visits(p, 1.0) * choice if by == "visits" else choice.astype(float)
    return float((w * h).sum() / w.sum())


def as_mixed(g, p, target, way, by):
    """-> (the softened play, x): the least softening, found by halving, that makes p as mixed as the target; p itself if it is already"""
    if mixed(g, p, by) >= target:
        return p, 0.0
    low, high = 0.0, 1.0
    for _ in range(40):
        x = (low + high) / 2
        low, high = (x, high) if mixed(g, soften(p, g.mask, way, x), by) < target else (low, x)
    return soften(p, g.mask, way, high), high


WAYS = [(w, b) for w in ("share", "power") for b in ("visits", "alike")]


def soft():
    import numpy as np
    import t71_score as S
    said, rows, turn, where = json.loads((C.RESULTS / "t76-verdicts.json").read_text()), [], C.Turn(), {(g, a, r): s for _, g, a, r, s in parts()}
    for family, f in said.items():
        for arm in (a for a, x in f["arms"].items() if x["word"] == "cures" and a != "P25"):
            for game in R.games(family):
                turn.piece(20)
                path = str(R.file(game))
                h, g = S.S.Game(path), S.M.Game(path)
                mine, base = S.stored(where[game, arm, f["rates"][arm]]), S.stored(where[game, "P", f["rates"]["P"]])
                whole = lambda q: S.unit(g) * float(h.errors(q[:, :, None], h.ok[:, :, None])[0][0])      # noqa: E731, B023
                for s in SEEDS:
                    for t, u in zip(read_at(arm), read_at("P")):
                        a, p = (np.where(g.mask, d["avg", s, k], 0) for d, k in ((mine, t), (base, u)))
                        for way, by in WAYS:
                            q, x = as_mixed(g, p, mixed(g, a, by), way, by)
                            rows.append(dict(family=family, arm=arm, game=game, seed=s, t=t, way=way, by=by, share=x, arm_mixed=mixed(g, a, by), P_mixed=mixed(g, p, by), softened=whole(q), arm_error=whole(a), P_error=whole(p)))
    turn.end()
    C.table(C.RESULTS / "t76-soft.csv", rows, ["family", "arm", "game", "seed", "t", "way", "by", "share", "arm_mixed", "P_mixed", "softened", "arm_error", "P_error"])
    for k, x in softest(rows).items():
        print(*k, "softened P over the arm: " + ", ".join(f"{w} {b} {r:.2f}" for (w, b), r in x.items()))


def softest(rows):
    """{(family, arm): {(way, by): the softened P's error over the arm's, geometric mean over games}}"""
    e = {}
    for r in rows:
        e.setdefault((r["family"], r["arm"]), {}).setdefault((r["way"], r["by"]), {}).setdefault(r["game"], []).append((float(r["softened"]), float(r["arm_error"])))
    return {k: {w: gm([sum(a for a, _ in x) / sum(b for _, b in x) for x in g.values()]) for w, g in d.items()} for k, d in e.items()}


# ---------------------------------------------------------------- all together


def gather():
    """-> {family: {(arm, rate): {game: [error of seed 1, of seed 2]}}}, k1 among them"""
    rows, out = C.rows_of(OUT), {}
    keys = dict.fromkeys((r["family"], r["game"], r["arm"], float(r["rate"])) for r in rows)
    for f, g, a, r in keys:
        out.setdefault(f, {}).setdefault((a, r), {})[g] = [errors(rows, g, a, r, s) for s in SEEDS]
    return out


def verdict():
    d, out = gather(), {}
    aim = {f: max(float(r["play"]) for r in C.rows_of(C.RESULTS / "t76-aim-own.csv") if r["family"] == f) for f in ("goofspiel", "cards", "k1")}
    looks = C.rows_of(C.RESULTS / "t76-look.csv")
    softened = softest(C.rows_of(C.RESULTS / "t76-soft.csv")) if (C.RESULTS / "t76-soft.csv").exists() else {}
    for family in ("goofspiel", "cards"):
        games = R.games(family)
        whole = {k: {g: statistics.fmean(x[g]) for g in games} for k, x in d[family].items() if all(g in x for g in games)}
        base = ("P", P_RATE[family])
        if family == "cards" and ("P", 0.01) in whole:
            base = min((base, ("P", 0.01)), key=lambda k: gm(whole[k].values()))
        e, rates = {"P": whole[base]}, {"P": base[1]}
        for (a, r), x in whole.items():
            if a == "P":
                if (a, r) != base:
                    e[f"P@{r:g}"] = x
            elif a != "PL":
                assert a not in e, f"{a} is there at two rates"
                e[a], rates[a] = x, r
        k1 = {}
        for (a, r), x in d.get("k1", {}).items():
            if a != "P" and r == rates.get(a) and len(x) == 4 and ("P", base[1]) in d["k1"]:
                k1[a] = gm([statistics.fmean(x[g]) / statistics.fmean(d["k1"]["P", base[1]][g]) for g in x])
        moved = None
        if "PT" in e:
            x = [r for g in games for r in C.rows_of(f"{R.stem(g, 'PT', rates['PT'])}.moved.csv")]
            moved = statistics.fmean(float(r["resting"]) for r in x) / statistics.fmean(float(r["learning"]) for r in x)
        locked = {f"{a}@{r:g}": sum(int(x["locked"]) for x in looks if x["family"] == family and (x["arm"], x["rate"], x["who"]) == (a, f"{r:g}", "avg")) for a, r in whole}
        out[family] = judge(e, aim[family], k1, moved, {a: min(x.values()) for (f, a), x in softened.items() if f == family}, locked, family == "goofspiel")
        out[family] |= dict(rates=rates, aim=aim[family], k1=k1, moved=moved, P_error=statistics.fmean(e["P"].values()), other_P={k: over(e["P"], x) for k, x in e.items() if k.startswith("P@")})
        if family == "goofspiel" and any(a == "PL" for a, _ in whole) and ("P", 0.01) in whole:
            out[family]["controls"] = control({"PT": e["PT"], **{"PL" if a == "PL" else f"P@{r:g}": x for (a, r), x in whole.items() if a in ("P", "PL")}})
        show(family, out[family], d[family], games)
    C.write(C.RESULTS / "t76-verdicts.json", json.dumps(out, indent=1))


def show(family, x, d, games):
    size = "in its own payoffs, a win about 1" if family == "goofspiel" else "in payoffs of range 2"
    print(f"\n{family}, whole error {size}, seeds 1 / 2")
    keys = sorted(d, key=lambda k: ("P V M E P25 PT PL".split().index(k[0]), k[1]))
    print(f"{'game':>8} " + " ".join(f"{f'{a} {r:g}':>15}" for a, r in keys))
    for g in games:
        print(f"{g.split('seed=')[-1].split(':ranks')[0].rsplit(':', 1)[-1]:>8} " + " ".join(f"{'{:.4f} / {:.4f}'.format(*d[k][g]) if g in d[k] else '-':>15}" for k in keys))
    print(f"{'mean':>8} " + " ".join(f"{statistics.fmean(e for g in d[k].values() for e in g):>15.4f}" for k in keys))
    print(f"{'locked':>8} " + " ".join(f"{x['locked'].get(f'{a}@{r:g}', '-')!s:>15}" for a, r in keys))
    for k, o in x["other_P"].items():
        print(f"  P at {x['rates']['P']:g} over {k}: {o['ratio']:.3f} ({o['band'][0]:.2f} to {o['band'][1]:.2f})")
    for a, o in x["arms"].items():
        more = ["near a line" if o["near"] else ""] + [f"{k}: {o[k]:.3f}" if isinstance(o[k], float) else f"{k}: {o[k]}" for k in ("P25_over_it", "P25_does_as_well", "softened_P_over_it", "only_softer") if k in o]
        if "over_V" in o:
            more.append(f"over V {o['over_V']['ratio']:.3f} ({o['over_V']['band'][0]:.2f} to {o['over_V']['band'][1]:.2f}): {o['over_V']['word']}")
        print(f"  {a} over P: {o['ratio']:.3f} ({o['band'][0]:.2f} to {o['band'][1]:.2f}): {o['counts']}; by game " + ", ".join(f"{v:.2f}" for v in o["games"].values()) + "".join(f"; {m}" for m in more if m))
    print(f"  the aim as a table: at most {x['aim']:.4f}" + (f"; the resting seat moves {x['moved']:.3f} times as far as the learning one" if x["moved"] is not None else "") + (f"; over P on K1: {x['k1']}" if x["k1"] else ""))
    if c := x.get("controls"):
        for k in ("PT_over_PL", "PT_over_best_P", "PL_over_best_P", "best_P_over_first"):
            print(f"  {k} (best: {c['best_P']}): {c[k]['ratio']:.3f} ({c[k]['band'][0]:.3f} to {c[k]['band'][1]:.3f}); by game " + ", ".join(f"{v:.2f}" for v in c[k]["games"].values()))
        print(f"  THE CONTROLS SAY: {c['says']}")
    print(f"  SAYS: {x.get('says', 'V has to run')}" + ("; P at 0.01 has to run" if x["P_again"] else ""))


# ---------------------------------------------------------------- made-up numbers


def test():
    import types
    import numpy as np
    ok, base = [], {"a": 0.4, "b": 1.0, "c": 2.5, "d": 0.9, "e": 1.1, "f": 0.5}

    def say(name, good):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}")
    times = lambda k: {g: k * v for g, v in base.items()}      # noqa: E731
    say("the two limits, from both sides", [word(x) for x in (0.4, 0.4001, 0.7499, 0.75, 3)] == ["cures", "between", "between", "doesn't", "doesn't"])
    say("15% around a line", [near(x) for x in (0.347, 0.348, 0.4599, 0.4601, 0.652, 0.6525, 0.8624, 0.863, 0.1)] == [False, True, True, False, False, True, True, False, False])
    say("the band of six equal ratios is the ratio", max(abs(v - 0.3) for v in band([0.3] * 6)) < 1e-12)
    # one game at e, five at 1: the mean is exp(k / 6) with k of B(6, 1/6): P(0) = .335, P(k > 2) = .062, P(k > 3) = .0087
    lo, hi = band([math.e, 1, 1, 1, 1, 1])
    say("the band of one odd game, by the binomial", abs(lo - 1) < 1e-12 and abs(hi - math.exp(3 / 6)) < 1e-9)
    two = band([0.5, 2] * 3)
    say("the band of three halves and three doubles is even around 1", abs(two[0] * two[1] - 1) < 1e-12 and abs(two[1] - 2 ** (4 / 6)) < 1e-9)      # k of B(6, 1/2): P(k = 0) = .016, P(k <= 1) = .109
    say("the ratio is a geometric mean over games", abs(over(times(0.3), base)["ratio"] - 0.3) < 1e-12 and abs(over(base | {"a": 0.8}, base)["ratio"] - 2 ** (1 / 6)) < 1e-12)
    say("`doesn't` needs the aim and K1", [counts("doesn't", *x) for x in ((0.02, 2.0), (0.0201, 1.0), (0.003, 2.01), (0.003, None), (None, 1))] == ["doesn't", "no verdict: the aim isn't good enough", "no verdict: badly tuned", "doesn't, if K1 agrees", "no verdict: the aim isn't good enough"]
        and counts("cures", 1, 9) == "cures" and counts("between", 1, 9) == "between")
    say("PT", [word_pt(*x) for x in ((0.4, 0.9), (0.41, 0.49), (0.41, 0.5), (0.75, 0.49), (0.75, 0.5))] == ["cures", "between", "no verdict: the resting seat moves too far", "doesn't", "no verdict: the resting seat moves too far"])

    def run(v, m=None, e=None, goofspiel=True, k1=1.0, aim=0.003, **more):
        arms = {"P": base, "V": times(v)} | ({"M": times(m), "E": times(e)} if m else {}) | {a: times(k) for a, k in more.items() if a in ("PT", "P25")}
        return judge(arms, aim, {a: k1 for a in arms} if k1 else {}, more.get("moved"), more.get("soft"), None, goofspiel)
    words = {(0.3, 0.3): "The fading push", (0.9, 0.3): "Learning by visits", (0.9, 0.9): "The network", (0.3, 0.9): "Counting places alike", (0.5, 0.3): SIZES, (0.3, 0.5): SIZES, (0.9, 0.5): SIZES, (0.5, 0.5): SIZES, (0.5, 0.9): SIZES}
    say("V doesn't: every pair of M and E, over P", all(run(0.9, *k)["says"].startswith(w) and "over V" not in run(0.9, *k)["says"] for k, w in words.items()))
    say("V between: every pair of M and E, over V", all(run(0.6, 0.6 * k[0], 0.6 * k[1])["says"].startswith(w) and run(0.6, 0.6 * k[0], 0.6 * k[1])["says"].endswith("over V)") for k, w in words.items()))
    say("V between, M at 0.35 of P is no cure: 0.58 of V", run(0.6, 0.35, 0.2)["says"].startswith(SIZES) and run(0.6, 0.35, 0.2)["arms"]["M"]["word"] == "cures")
    say("V cures: PT is asked for in Goofspiel, not on cards", "PT has to" in run(0.4)["says"] and "PT has" not in run(0.4, goofspiel=False)["says"] and "nothing about the weighting" in run(0.4, goofspiel=False)["says"])
    say("V cures, PT cures, doesn't, between, or its resting seat moves", run(0.2, PT=0.4, moved=0.9)["says"].startswith("Both seats") and run(0.2, PT=0.8, moved=0.1)["says"].startswith("PPO's other") and run(0.2, PT=0.5, moved=0.1)["says"].endswith("PT: between")
        and "no verdict" in run(0.2, PT=0.8, moved=0.5)["says"])
    say("M and E have to run", run(0.9)["says"] == run(0.6)["says"] == "M and E have to run")
    say("badly tuned arms give no sentence", run(0.9, 0.9, 0.9, k1=2.5)["says"] == SIZES and run(0.9, 0.9, 0.9, aim=0.03)["says"] == SIZES and run(0.9, 0.9, 0.3, k1=None)["says"] == SIZES)
    say("P25 does as well at up to 1.25 times", run(0.4, P25=0.5)["arms"]["V"]["P25_does_as_well"] and not run(0.4, P25=0.501)["arms"]["V"]["P25_does_as_well"] and "P25_over_it" not in run(0.5, P25=0.5)["arms"]["V"])
    say("only softer at up to 1.25 times", run(0.3, soft={"V": 1.25})["arms"]["V"]["only_softer"] and not run(0.3, soft={"V": 1.26})["arms"]["V"]["only_softer"])
    say("P at 0.01 is asked for on cards near a line", run(0.45, goofspiel=False)["P_again"] and not run(0.45)["P_again"] and not run(0.2, goofspiel=False)["P_again"])
    ctl = lambda pl, p3, p10, p1=2.0: control({"PT": base, "PL": times(1 / pl), "P@0.003": times(1 / p3), "P@0.01": times(1 / p10), "P@0.001": times(1 / p1)})      # noqa: E731, a ratio of PT over each
    say("the controls: every row, from both sides", [ctl(*x)["says"][:12] for x in ((0.4, 0.4, 0.3), (0.4, 0.2, 0.41), (0.76, 0.2, 0.1), (0.76, 0.2, 0.9), (0.41, 0.1, 0.1), (0.74, 0.1, 0.1), (0.39, 0.1, 0.39))]
        == ["The turns he", "The turns he", "It was the l", "It was the l", "Sizes only", "Sizes only", "The turns he"])
    say("the controls: the cause needs both at 0.4 or less", ctl(0.4, 0.2, 0.4, 0.3)["says"].startswith("Both seats") and ctl(0.4, 0.2, 0.4, 0.3)["best_P"] == "P@0.01" and ctl(0.3, 0.35, 0.1, 0.1)["best_P"] == "P@0.003")
    say("locked", is_locked(6, 6) and not is_locked(14, 22) and not is_locked(0, 0))
    # softening, on a play with four places of three moves, one of them forced
    mask = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]], bool)
    g = types.SimpleNamespace(mask=mask, visits=lambda p, n: n * np.array([1.0, p[0, 0], p[0, 1], p[0, 2]]))
    p, good = np.array([[0.999, 0.001, 0], [1, 0, 0], [1, 0, 0], [1e-9, 1 - 2e-9, 1e-9]]), []
    for way, by in WAYS:
        want, x = as_mixed(g, p, mixed(g, soften(p, mask, way, 0.3), by), way, by)
        good.append(abs(x - 0.3) < 1e-9 and np.abs(want - soften(p, mask, way, 0.3)).max() < 1e-9 and np.abs(want.sum(1) - 1).max() < 1e-12 and not want[~mask].any())
        good.append(as_mixed(g, soften(p, mask, way, 0.3), mixed(g, p, by), way, by)[1] == 0)
    say("a softened play is found again by all four ways, and one that is mixed enough stays", all(good))
    even = mask / mask.sum(1, keepdims=True)
    say("softened wholly it is even play", all(np.abs(soften(p, mask, w, 1.0) - even).max() < 1e-12 for w in ("share", "power")) and abs(mixed(g, even, "alike") - (2 * math.log(3) + math.log(2)) / 3) < 1e-12)
    rows = [dict(family="f", arm="V", way=w, by=b, game=k, softened=s * f, arm_error=f) for (w, b), s in zip(WAYS, (3, 2, 1.1, 5)) for k, f in (("a", 0.1), ("b", 0.7)) for _ in range(6)]
    say("the least of the four ways", abs(min(softest(rows)["f", "V"].values()) - 1.1) < 1e-12)
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def recount():
    """Every policy that the lines read, by the second program; then the ratios and their words once more, in logs of base 2"""
    import t71_recount as X
    rows, turn, off, n, e = C.rows_of(OUT), C.Turn(), {}, 0, {}
    for family, game, arm, rate, stem in parts():
        turn.piece(12)
        g = X.Game(R.file(game))
        first = {(int(r["seed"]), int(r["t"])): r for r in rows if (r["game"], r["arm"], float(r["rate"]), r["who"]) == (game, arm, rate, "avg")}
        for key in ((s, t) for s in SEEDS for t in read_at(arm)):
            x = g.measure(X.policy(stem, ("avg", *key)))
            e.setdefault((family, arm, rate), {}).setdefault(game, []).append(x["err"])
            n += 1
            for c in COLUMNS:
                off[c] = max(off.get(c, 0.0), abs(x[c] - float(first[key][c])))
    turn.end()
    good = [n > 0 and max(off.values()) < 1e-10]
    print(f"{'ok  ' if good[0] else 'FAIL'} {n} policies counted again; the largest differences: " + ", ".join(f"{k} {v:.0e}" for k, v in off.items()))
    for family, f in json.loads((C.RESULTS / "t76-verdicts.json").read_text()).items():
        base = e[family, "P", f["rates"]["P"]]
        for a, x in f["arms"].items():
            mine = 2 ** (sum(math.log2(sum(v) / sum(base[g])) for g, v in e[family, a, f["rates"][a]].items()) / len(base))
            says_ = "cures" if mine <= 0.4 else "doesn't" if mine >= 0.75 else "between"
            good.append(abs(mine - x["ratio"]) < 1e-9 and says_ == x["word"])
            print(f"{'ok  ' if good[-1] else 'FAIL'} {family} {a} over P: {mine:.4f}, {says_}")
    print(f"{C.spent():.0f} core-seconds")
    return all(good)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(test=test, score=score, gate=gate, look=look, soft=soft, verdict=verdict, recount=recount)
    if what not in stages:
        sys.exit(__doc__)
    if what not in ("gate", "test", "verdict"):
        C.begin(f"read {what}")
    sys.exit(stages[what](*rest) is False)
