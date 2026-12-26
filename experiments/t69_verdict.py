"""Topic 69: the verdicts on P1 to P4, what the outcome says, and the tables beside them            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t69_verdict.py test       the verdict code on made-up numbers: both sides of every line, every row of the table of outcomes
    python experiments/t69_verdict.py stop       amendment 8, once arm a is there on the first three fresh games: dropped moves over clear leads. The only number of the runs that may be looked at before all are in
    python experiments/t69_verdict.py verdicts   P1 to P4 and the outcome -> results/t69-verdicts.json. Refuses unless `test` holds and every part of all six games is scored, the tables included
    python experiments/t69_verdict.py tables     everything beside the lines -> results/t69-tables.md

Written before any run. What the counts mean stands at the top of t69_core.py, the lines and outcomes in research_topics_8/69-luck-or-shared-inputs.md in claude-scratch (as of 2026-12-26, 03:47, points 10 and 11
included).

LINES
  P1, P2   back / turned of all six games and both seeds, last weights: exact, own. Under 20 turned "too few moves"; >= 1/2 holds; <= 1/10 against; else between
  P3, P4   mean hidden error of the six games over arm a's, last weights, pass 1,000: exact, own. Arm a under 0.02 "no verdict"; <= 0.25 holds; >= 0.6 against; else between. P4 is "learned too slowly to tell", whatever the ratio,
           if own's mean open error is more than twice arm a's
OUTCOME, from P4 and P3 alone:
  own holds, exact holds       It takes both: inputs in common and luck
  own holds, exact against     Inputs in common are what the fault needs
  own against, exact holds     Luck is what it needs, and the inputs aren't what makes luck do harm
  both against                 Neither. The table clean: the later layers or the network itself. The table has the fault: the method, after all. Else: the table doesn't settle which
  anything else                size and band, and nothing is closed for the arm that has no clear verdict
P1 and P2 say whether a move that is gone comes back in that arm. If one of them contradicts its arm's P3 or P4 (one holds, the other is against), the outcome says so and nothing is closed.
The table, over the five fresh games and against arm a on the same five: CLEAN at a quarter of arm a's hidden error or less, HAS THE FAULT at 0.6 or more, between them it doesn't settle it (point 10). If arm a has under 0.02
there, the table says nothing (point 11).
Bands: 90%, 10,000 redrawings of the games with both their seeds (default_rng(69)); for P1 and P2 the sums are made anew in each redrawing.
"""

import json
import sys

sys.dont_write_bytecode = True
import t69_core as K

import numpy as np
import pandas as pd

import t69_score as S

LINES = dict(back=(0.5, 0.1), few=20, hidden=(0.25, 0.6), base=0.02, slow=2.0, table=(0.25, 0.6), stop=0.05)
ARM = dict(P1="exact", P2="own", P3="exact", P4="own")
SLOW, FEW, NONE = "learned too slowly to tell", "too few moves", "no verdict"
CLEAN, FAULT, OPEN, SILENT = "clean", "has the fault", "between", "says nothing"


def judge_back(turned, back):
    holds, against = LINES["back"]
    if turned < LINES["few"]:
        return FEW
    return "holds" if back >= holds * turned else "against" if back <= against * turned else "between"


def judge_hidden(base, value, slow=False):
    holds, against = LINES["hidden"]
    if base < LINES["base"]:
        return NONE
    if slow:
        return SLOW
    return "holds" if value <= holds * base else "against" if value >= against * base else "between"


def judge_table(base, value):
    clean, fault = LINES["table"]
    if base < LINES["base"]:
        return SILENT
    return CLEAN if value <= clean * base else FAULT if value >= fault * base else OPEN


def outcome(own, exact, table):
    """What the pair (P4, P3) says; table: judge_table's word"""
    sure = {"holds", "against"}
    if {own, exact} <= sure:
        return {("holds", "holds"): "It takes both: inputs in common and luck",
                ("holds", "against"): "Inputs in common are what the fault needs",
                ("against", "holds"): "Luck is what it needs, and the inputs aren't what makes luck do harm",
                ("against", "against"): {CLEAN: "Neither. The table is clean: the later layers or the network itself", FAULT: "Neither. The table has the fault, too: the method, after all"}.get(table, f"Neither, and the table doesn't settle which ({table})")}[own, exact]
    return "Size and band, and nothing is closed for " + " and ".join(f"{n} ({v})" for n, v in (("own", own), ("exact", exact)) if v not in sure)


def contradictions(v):
    return [f"{ARM[a]}: {a} {v[a]}, {b} {v[b]}" for a, b in (("P1", "P3"), ("P2", "P4")) if {v[a], v[b]} == {"holds", "against"}]


def band(x):
    """Something over nothing stays in as infinite; only nothing over nothing says nothing and is left out"""
    x = x[~np.isnan(x)]
    return [float(v) for v in np.quantile(x, (0.05, 0.95), method="inverted_cdf")] if len(x) else [None, None]


def redraw(n):
    return np.random.default_rng(69).integers(n, size=(10_000, n))


def by_game(d, arm, who, games, column="hidden", t=K.LAST):
    """One number a game, the mean of its two seeds"""
    x = d[(d.arm == arm) & (d.who == who) & (d.t == t) & d.game.isin(games)]
    n = x.groupby("game").agg(v=(column, "mean"), seeds=("seed", "nunique"), rows=("seed", "size")).reindex(games)
    assert (n.seeds == 2).all() and (n.rows == 2).all(), f"{arm}, {who}, pass {t}: not every game has its two seeds"
    return n.v.to_numpy()


def ratio(d, arm, who, games, column="hidden", t=K.LAST, over="a"):
    a, b = by_game(d, over, who, games, column, t), by_game(d, arm, who, games, column, t)
    pick = redraw(len(games))
    with np.errstate(all="ignore"):
        return dict(base=float(a.mean()), value=float(b.mean()), ratio=float(b.mean() / a.mean()) if a.mean() > 0 else None, band=band(b[pick].mean(1) / a[pick].mean(1)))


def back(m, arm, who, games, last=K.LATER[-1]):
    """gone, turned and back of all games together"""
    x = m[(m.arm == arm) & (m.who == who)]
    each = np.array([S.count(x[x.game == g].to_dict("records"), last) for g in games])
    pick, total = redraw(len(games)), each.sum(0)
    with np.errstate(all="ignore"):
        shares = each[pick, 2].sum(1) / each[pick, 1].sum(1)
    return dict(gone=int(total[0]), turned=int(total[1]), back=int(total[2]), share=float(total[2] / total[1]) if total[1] else None, band=band(shares), by_game=each.tolist())


def verdicts(d, m, games, who="net"):
    """d: a line a policy, m: a line a move that is gone at pass 300; games: the first is 68386 or all are fresh"""
    fresh = [g for g in games if g != K.OLD]
    r = dict(P1=back(m, "exact", who, games), P2=back(m, "own", who, games), P3=ratio(d, "exact", who, games), P4=ratio(d, "own", who, games))
    r["own's open error"] = ratio(d, "own", who, games, "open")
    slow = r["own's open error"]["value"] > LINES["slow"] * r["own's open error"]["base"]
    r["table"] = ratio(d, "ta", who, fresh)
    r["table"]["verdict"] = judge_table(r["table"]["base"], r["table"]["value"])
    r["exact's open error"] = ratio(d, "exact", who, games, "open")
    for p in ("P1", "P2"):
        r[p]["verdict"] = judge_back(r[p]["turned"], r[p]["back"])
    r["P3"]["verdict"], r["P4"]["verdict"] = judge_hidden(r["P3"]["base"], r["P3"]["value"]), judge_hidden(r["P4"]["base"], r["P4"]["value"], slow)
    v = {p: r[p]["verdict"] for p in ARM}
    r["contradictions"] = contradictions(v)
    r["outcome"] = outcome(v["P4"], v["P3"], r["table"]["verdict"]) + ("" if not r["contradictions"] else ". BUT they contradict each other (" + "; ".join(r["contradictions"]) + "): nothing is closed")
    return r


def dropping(d, games, who="net"):
    """Amendment 8's count: dropped moves, clear leads, and whether they are under 5%"""
    x = d[(d.arm == "a") & (d.who == who) & (d.t == K.LAST) & d.game.isin(games)]
    assert len(x) == 2 * len(games) and x.groupby("game").seed.nunique().eq(2).all()
    a, b = float(x["drop"].sum()), float(x["lead"].sum())
    return a, b, a < LINES["stop"] * b


def text(r):
    n = lambda x: "-" if x is None else f"{x:.3f}"                          # noqa: E731
    b = lambda x: f"({n(x[0])} to {n(x[1])})"                               # noqa: E731
    out = [f"{p} ({ARM[p]}) {r[p]['verdict']}: {r[p]['back']} of {r[p]['turned']} turned moves are back, {n(r[p]['share'])} {b(r[p]['band'])}; {r[p]['gone']} were gone at pass {K.GONE_AT}" for p in ("P1", "P2")]
    out += [f"{p} ({ARM[p]}) {r[p]['verdict']}: hidden error {r[p]['value']:.4f} over arm a's {r[p]['base']:.4f} = {n(r[p]['ratio'])} {b(r[p]['band'])}" for p in ("P3", "P4")]
    o, e, t = r["own's open error"], r["exact's open error"], r["table"]
    far = e["ratio"] is not None and not 0.5 <= e["ratio"] <= 2
    out += [f"beside P3, no line: exact's open error {e['value']:.4f} over arm a's {e['base']:.4f} = {n(e['ratio'])} {b(e['band'])}{': MORE THAN TWICE OR LESS THAN HALF, so exact also learned at another speed' if far else ', between half and twice'}",
            f"own's open error {o['value']:.4f} over arm a's {o['base']:.4f} = {n(o['ratio'])} {b(o['band'])}; more than {LINES['slow']:g} would be too slow",
            f"the table on the fresh games: hidden error {t['value']:.4f} over arm a's {t['base']:.4f} = {n(t['ratio'])} {b(t['band'])}: {t['verdict']}", f"OUTCOME: {r['outcome']}"]
    return "\n".join(out)


# ---------------------------------------------------------------- made-up numbers


GAMES = [K.OLD, 11, 12, 13, 14, 15]


def made(hidden=None, opened=None, moves=None, drop=(1, 10)):
    """Frames like the scorer's. hidden, opened: arm -> one number for all games or six; moves: arm -> (turned, back) or six of them. Everything that no verdict may look at is nonsense"""
    rng = np.random.default_rng(3)
    hidden, opened = dict(a=0.04, exact=0.04, own=0.04, ta=0.0) | (hidden or {}), dict(a=0.05, exact=0.05, own=0.05, ta=0.05) | (opened or {})
    six = lambda x: list(x) if np.ndim(x) else [x] * 6                      # noqa: E731
    rows, lines = [], []
    for arm in K.ARMS:
        for k, g in enumerate(GAMES):
            for who in ("net", "avg"):
                for t in (300, 900, 1000):
                    for s in (1, 2):
                        h, o = 9 * rng.random(2)
                        if who == "net" and t == 1000 and not (arm == "ta" and g == K.OLD):
                            h, o = six(hidden[arm])[k], six(opened[arm])[k]
                            h, o = h + (0.1 * h if s == 1 else -0.1 * h), o + (0.1 * o if s == 1 else -0.1 * o)                 # seeds differ, their mean counts
                        rows.append(dict(game=g, arm=arm, who=who, seed=s, t=t, hidden=h, open=o, err=h + o, gone=1, **{"drop": drop[0] if (arm, who, t) == ("a", "net", 1000) else 77, "lead": drop[1] if (arm, who, t) == ("a", "net", 1000) else 78}))
    for arm in ("a", "exact", "own"):
        each = (moves or {}).get(arm, (0, 0))
        for k, g in enumerate(GAMES):
            a, b = each[k] if np.ndim(each) == 2 else ((each[0] + 5 - k) // 6, (each[1] + 5 - k) // 6)
            for j in range(a):
                lines.append(dict(game=g, arm=arm, who="net", seed=1 + j % 2, place=j, move=2, good=["400", "900+1000", "500+700"][j % 3], p1000=0.1 if j < b else 0.0999))
            lines += [dict(game=g, arm=arm, who="net", seed=1, place=900 + j, move=2, good=x, p1000=0.9) for j, x in enumerate(["", "1000", "1000"])]      # gone, but no lead up to pass 900
            lines += [dict(game=g, arm=arm, who="avg", seed=1, place=j, move=2, good="400", p1000=0.9) for j in range(40)]
    return pd.DataFrame(rows).sample(frac=1, random_state=1), pd.DataFrame(lines).sample(frac=1, random_state=2)


def test():
    ok = []

    def say(name, good, more=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if more else ''}{more}")
    for p, arm in (("P1", "exact"), ("P2", "own")):
        for turned, there, want in ((20, 10, "holds"), (20, 9, "between"), (30, 3, "against"), (30, 4, "between"), (20, 2, "against"), (19, 19, FEW), (19, 0, FEW), (0, 0, FEW), (200, 100, "holds"), (200, 99, "between"), (200, 21, "between"), (200, 20, "against")):
            r = verdicts(*made(moves={arm: (turned, there)}), GAMES)[p]
            say(f"{p}, {there} of {turned}", r["verdict"] == want and (r["turned"], r["back"], r["gone"]) == (turned, there, turned + 18), r["verdict"])
    for p, arm in (("P3", "exact"), ("P4", "own")):
        for a, x, want in ((0.08, 0.0199, "holds"), (0.08, 0.02, "holds"), (0.08, 0.0201, "between"), (0.08, 0.0479, "between"), (0.08, 0.0481, "against"), (0.08, 0.3, "against"), (0.01999, 0.0, NONE), (0.01999, 0.1, NONE), (0.02001, 0.0, "holds"), (0.0, 0.0, NONE)):
            r = verdicts(*made({"a": a, arm: x}), GAMES)[p]
            say(f"{p}, {x} over {a}", r["verdict"] == want, r["verdict"])
    say("the lines' own numbers", [judge_hidden(1, x) for x in (0.25, 0.2500001, 0.5999, 0.6)] == ["holds", "between", "between", "against"] and judge_hidden(0.02, 0.0) == "holds" and [judge_back(20, x) for x in (10, 9, 2, 3)] == ["holds", "between", "against", "between"])
    for o, hidden, want in ((0.0999, 0.0, "holds"), (0.1001, 0.0, SLOW), (0.0999, 0.04, "against"), (0.1001, 0.04, SLOW)):
        r = verdicts(*made({"own": hidden}, {"own": o}), GAMES)
        say(f"P4 with own's open error {o} over 0.05, hidden {hidden}", r["P4"]["verdict"] == want and r["P3"]["verdict"] == "against", r["P4"]["verdict"])
    say("exact's open error changes nothing", verdicts(*made({"exact": 0.0}, {"exact": 0.9}), GAMES)["P3"]["verdict"] == "holds")
    # means of games, not of ratios; and one game that carries everything
    r = verdicts(*made({"a": [0.24, 0, 0, 0, 0, 0], "exact": [0.0, 0.012, 0.012, 0.012, 0.012, 0.012]}), GAMES)["P3"]
    say("P3 is a ratio of means", abs(r["ratio"] - 0.25) < 1e-9 and r["band"][1] > 1, f"{r['ratio']:.3f} {r['band']}")
    r = verdicts(*made(moves={"exact": [(30, 30), (0, 0), (0, 0), (0, 0), (0, 0), (30, 0)]}), GAMES)["P1"]
    say("P1 sums the moves of all games", r["share"] == 0.5 and r["verdict"] == "holds" and r["band"] == [0.0, 1.0], str(r["band"]))
    # every row of the table of outcomes
    for own, exact, table, want in ((0.005, 0.005, 0.0, "It takes both: inputs in common and luck"), (0.005, 0.03, 0.0, "Inputs in common are what the fault needs"), (0.03, 0.005, 0.0, "Luck is what it needs, and the inputs aren't what makes luck do harm"),
                                    (0.03, 0.03, 0.0099, "Neither. The table is clean: the later layers or the network itself"), (0.03, 0.03, 0.0101, "Neither, and the table doesn't settle which (between)"),
                                    (0.03, 0.03, 0.0239, "Neither, and the table doesn't settle which (between)"), (0.03, 0.03, 0.0241, "Neither. The table has the fault, too: the method, after all"),
                                    (0.03, 0.005, 0.04, "Luck is what it needs, and the inputs aren't what makes luck do harm"), (0.005, 0.005, 0.04, "It takes both: inputs in common and luck"),
                                    (0.015, 0.03, 0.0, "Size and band, and nothing is closed for own (between)"), (0.03, 0.015, 0.0, "Size and band, and nothing is closed for exact (between)"), (0.015, 0.015, 0.0, "Size and band, and nothing is closed for own (between) and exact (between)"),
                                    (0.015, 0.005, 0.0, "Size and band, and nothing is closed for own (between)")):
        r = verdicts(*made(dict(own=own, exact=exact, ta=table)), GAMES)
        say(f"own {own / 0.04:.3g}, exact {exact / 0.04:.3g}, table {table / 0.04:.3g} of arm a", r["outcome"] == want and not r["contradictions"], r["outcome"])
    r = verdicts(*made(dict(own=0.0, exact=0.0), {"own": 0.2}), GAMES)
    say("own too slow", r["outcome"] == f"Size and band, and nothing is closed for own ({SLOW})", r["outcome"])
    r = verdicts(*made(dict(a=0.01)), GAMES)
    say("arm a hardly has the fault", r["outcome"] == f"Size and band, and nothing is closed for own ({NONE}) and exact ({NONE})", r["outcome"])
    # the table is judged on the fresh games alone: arm a's fault only on 68386, or only there missing
    r = verdicts(*made(dict(a=[0.5, 0.01, 0.01, 0.01, 0.01, 0.01], ta=0.004)), GAMES)["table"]
    say("the table is judged by arm a on the same five games", r["verdict"] == SILENT and abs(r["base"] - 0.01) < 1e-12 and abs(r["ratio"] - 0.4) < 1e-9)
    say("the table's lines", [judge_table(1, x) for x in (0.0, 0.25, 0.2500001, 0.5999999, 0.6, 2)] == [CLEAN, CLEAN, OPEN, OPEN, FAULT, FAULT] and [judge_table(0.0199, x) for x in (0.0, 0.1)] == [SILENT] * 2 and judge_table(0.02, 0.0) == CLEAN)
    # point 11: over six games arm a has the fault, over the five fresh ones it has 0.0199 or 0.0201
    for low, table, want in ((0.0199, 0.0, SILENT), (0.0199, 0.02, SILENT), (0.0201, 0.0, CLEAN), (0.0201, 0.02, FAULT), (0.0201, 0.01, OPEN)):
        r = verdicts(*made(dict(a=[0.3] + [low] * 5, own=0.06, exact=0.06, ta=table)), GAMES)
        want2 = {CLEAN: "Neither. The table is clean: the later layers or the network itself", FAULT: "Neither. The table has the fault, too: the method, after all"}.get(want, f"Neither, and the table doesn't settle which ({want})")
        say(f"arm a {low} on the fresh games, table {table}", (r["P3"]["verdict"], r["P4"]["verdict"]) == ("against", "against") and r["table"]["verdict"] == want and r["outcome"] == want2, r["outcome"])
    for o, want in ((0.101, True), (0.099, False), (0.0251, False), (0.0249, True)):
        r = verdicts(*made({"exact": 0.0}, {"exact": o}), GAMES)
        say(f"exact's open error {o} over 0.05 is {'said' if want else 'not said'} next to P3, and P3 stays", ("ANOTHER" in text(r).upper()) == want and r["P3"]["verdict"] == "holds")
    # contradictions
    for hidden, moves, want in ((dict(exact=0.0), dict(exact=(40, 2)), ["exact: P1 against, P3 holds"]), (dict(own=0.04), dict(own=(40, 30)), ["own: P2 holds, P4 against"]), (dict(exact=0.0), dict(exact=(40, 30)), []), (dict(exact=0.0), dict(exact=(10, 0)), []), (dict(exact=0.0), dict(exact=(40, 10)), [])):
        r = verdicts(*made(hidden, moves=moves), GAMES)
        say(f"{hidden}, back {moves}", r["contradictions"] == want and ("nothing is closed" in r["outcome"]) == bool(want), str(want or "no contradiction"))
    # the stop
    for a, b, want in ((1, 20, False), (1, 21, True), (0, 5, True), (5, 21, False)):
        say(f"the stop, {a} of {b} a run", dropping(made(drop=(a, b))[0], GAMES[1:4]) == (6 * a, 6 * b, want), "stop" if want else "go on")
    d, m = made()
    for what, x in (("a missing seed", d[~((d.arm == "own") & (d.seed == 2) & (d.game == 13))]), ("a missing table", d[~((d.arm == "ta") & (d.game == 15))])):
        try:
            verdicts(x, m, GAMES)
            say(f"{what} stops it", False)
        except AssertionError:
            say(f"{what} stops it", True)
    r = verdicts(*made({"a": [0.0] + [0.04] * 5, "exact": [0.5] + [0.004] * 5}), GAMES[1:])["P3"]
    say("without 68386", r["verdict"] == "holds" and abs(r["ratio"] - 0.1) < 1e-9)
    print(f"{sum(ok)} of {len(ok)} hold")
    K.say("verdict-test", all(ok))
    return all(ok)


# ---------------------------------------------------------------- the real numbers


def frames(parts):
    d = pd.concat([pd.read_csv(K.SCORES / f"{s}-{arm}.csv") for s, arm in parts], ignore_index=True)
    m = pd.concat([pd.read_csv(K.SCORES / f"{s}-{arm}-moves.csv", dtype=dict(good=str), keep_default_na=False) for s, arm in parts], ignore_index=True)
    return d, m


def everything():
    parts = [*K.networks(), (K.OLD, "ta"), *K.tables()]
    if missing := [f"{s}-{arm}" for s, arm in parts if not (K.SCORES / f"{s}-{arm}.csv").exists()]:
        raise SystemExit(f"not before all parts are in; {len(missing)} are missing")
    d, m = frames(parts)
    d.to_csv(K.ALL, index=False, float_format="%.10g", lineterminator="\n")
    m.to_csv(K.MOVES, index=False, float_format="%.6g", lineterminator="\n")
    return d, m


def stop():
    three = K.fresh()[:3]
    d, _ = frames([(s, "a") for s in three])
    a, b, halt = dropping(d, three)
    K.say("stop", not halt)
    print(f"arm a on {three}, both seeds, last weights, pass 1,000: {a:.0f} dropped moves of {b:.0f} clear leads, {a / b:.1%}. The line is 5%: {'STOP' if halt else 'go on'}")


def show():
    if not K.said("verdict-test"):
        raise SystemExit("`test` comes first")
    d, m = everything()
    out = {name: verdicts(d, m, games, who) for name, games, who in (("lines", K.games(), "net"), ("without 68386", K.fresh(), "net"), ("averaged weights", K.games(), "avg"), ("averaged weights, without 68386", K.fresh(), "avg"))}
    K.VERDICTS.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for name, r in out.items():
        print(f"{'THE LINES (last weights, six games)' if name == 'lines' else 'beside them: ' + name}\n{text(r)}\n")


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def tables():
    d, m = everything()
    v, out = json.loads(K.VERDICTS.read_text()), ["# Topic 69: tables", "", "Made by `experiments/t69_verdict.py tables`. Errors in payoffs of range 2, both seats together. Only the first block has lines; everything below was looked at afterwards.", ""]
    for name, r in v.items():
        out += [f"## {'The lines: last weights, six games' if name == 'lines' else name[0].upper() + name[1:]}", "", "```", text(r), "```", ""]
    games, arms = K.games(), list(K.ARMS)
    names = dict(a="a", exact="exact", own="own", ta="table")
    for who, title in (("net", "last"), ("avg", "averaged")):
        out += [f"## The course, {title} weights: mean of six games and two seeds", ""]
        for column, form in (("err", "{:.4f}"), ("open", "{:.4f}"), ("hidden", "{:.4f}"), ("gone", "{:.1f}"), ("drop", "{:.1f}"), ("lead", "{:.1f}")):
            x = d[d.who == who].pivot_table(index="arm", columns="t", values=column).reindex(arms)
            out += md([dict(err="Error", open="Open error", hidden="Hidden error", gone="Moves under 0.1% at places with 10 visits", drop="Dropped moves", lead="Places with a clear lead")[column], *map(str, x.columns)], [[names[a], *(form.format(y) for y in x.loc[a])] for a in arms])
    out += ["## Speed: open error, and error, over arm a's (mean of six games)", ""]
    rows = []
    for arm in arms[1:]:
        for c, label in (("open", "open error"), ("err", "error")):
            rows.append([names[arm], label, *(f"{r['ratio']:.2f}" for t in (100, 200, 300, 400, 500, 1000) for r in [ratio(d, arm, "net", games, c, t)])])
    out += md(["Arm", "", "100", "200", "300", "400", "500", "1,000"], rows)
    out += ["## Gone at pass 300, for each game and seed, last weights", ""]
    x = d[(d.who == "net") & (d.t == K.GONE_AT)].pivot_table(index="arm", columns=["game", "seed"], values="gone").reindex(arms)[games]
    whole = x.sum(axis=1)
    out += md(["Arm", *(f"{g}, {s}" for g, s in x.columns), "all", "over a"], [[names[a], *(f"{y:.0f}" for y in x.loc[a]), f"{whole[a]:.0f}", f"{whole[a] / whole['a']:.2f}"] for a in arms])
    out += ["## Gone, turned, back", "", "Turned up to pass 900; in brackets with pass 1,000 as one more reading.", ""]
    rows = []
    for who in ("net", "avg"):
        for arm in arms:
            r, w = back(m, arm, who, games), back(m, arm, who, games, K.LAST)
            x = [y for y in m[(m.arm == arm) & (m.who == who)].to_dict("records") if S.turned(y["good"])]
            end = np.array([float(y["p1000"]) for y in x])
            rows.append([names[arm], "last" if who == "net" else "averaged", r["gone"], f"{r['turned']} ({w['turned']})", f"{r['back']} ({w['back']})", "-" if r["share"] is None else f"{r['share']:.2f} ({r['band'][0]:.2f} to {r['band'][1]:.2f})", sum(int(y["lead300"]) for y in x),
                         " / ".join(f"{int(((end >= a) & (end < b)).sum())}" for a, b in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 0.1), (0.1, 2))), "; ".join(f"{g} {a[1]}, {a[2]}" for g, a in zip(games, r["by_game"]))])
    out += md(["Arm", "Weights", "Gone", "Turned", "Back", "Share (90% band)", "Clearly better at pass 300 already", "Chance at 1,000: under 0.1% / to 1% / to 10% / above", "By game: turned, back"], rows)
    out += ["## Every game at pass 1,000, mean of two seeds: hidden error (open error), dropped of leads", ""]
    for who, title in (("net", "Last"), ("avg", "Averaged")):
        x = d[(d.who == who) & (d.t == K.LAST)].groupby(["game", "arm"])[["hidden", "open", "drop", "lead"]].mean()
        out += md([f"{title} weights", *(names[a] for a in arms)], [[g, *(f"{y['hidden']:.4f} ({y['open']:.4f}), {y['drop']:.1f} of {y['lead']:.0f}" for a in arms for y in [x.loc[(g, a)]])] for g in games])
    (K.RESULTS / "t69-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "stop", "verdicts", "tables"):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.Meter(f"verdict {what}")
    good = dict(test=test, stop=stop, verdicts=show, tables=tables)[what]()
    meter.write()
    sys.exit(good is False)
