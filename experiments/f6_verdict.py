"""Follow-up F6: the rate, the reading, and the tables beside it            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f6_verdict.py test       made-up numbers: both sides of every line, every row of the table of readings, points 8 to 10
    python experiments/f6_verdict.py verdict    the reading -> results/f6-verdicts.json, results/f6-tables.md. If the common scale holds and the control is missing, it says so and lets f6_runs.py control go

Written before any run; the split by visits was asked for with the word to start, also before any run. In both arms of this follow-up only the moves have the rate chosen, the values keep the plain table's 0.003333 (point 11). Bands, means of games and the counts are topic 69's (t69_verdict.py, t69_score.py). All of it on the five fresh games: a game is the mean of its two seeds, a ratio is one of means over the games.

READINGS, in this order. x is the common scale at the rate chosen, c the control at the same rate, a arm a, ta the plain table; last weights, pass 1,000
  open x > 2 open a                                     no verdict
  hidden x >= 0.6 hidden a, no control yet              holds, the control is due
                            open c > 2 open a           the scale isn't shown to be the cause (point 10)
                            hidden c <= 0.25 hidden a   the scale of its own protects the table
                            hidden c >= 0.6 hidden a    larger steps drop moves, nothing about the scale
                            between                     the scale isn't shown to be the cause
  hidden x <= 0.25 hidden a, gone x >= half of gone ta  the scale isn't what protects the table
                             fewer                      learned too slowly to tell
  between                                               undecided, no control
If the open error is more than twice the plain table's, the sentence of the reading says so.

BY VISITS (beside the lines, no verdict). A place's visits: its expected number in 49,880 games of the policy against itself, so every arm has its own. Its share of the open error: its player's own chance to come there x (what the best move with 0.1%
or more brings - what the policy's mix brings), the opponent and chance weighed in, both followed by such a perfect answer. These shares add up to the open error exactly. The same with all moves gives the whole error's.
"""

import json
import sys

sys.dont_write_bytecode = True
import f6_core as F
import numpy as np
import pandas as pd
import t68_score as E
import t69_score as S
import t69_verdict as V

K = F.K
LINES = dict(hidden=(0.6, 0.25), slow=2.0, moves=0.5)
NONE, DUE, SCALE, STEPS, OPEN, AGAINST, SLOW, BETWEEN = ("no verdict", "holds, the control is due", "holds: the scale of its own protects the table", "holds, but larger steps drop moves, nothing about the scale", "holds, but the scale isn't shown to be the cause",
                                                       "against: the scale isn't what protects the table", "learned too slowly to tell", "undecided, no control")


def reading(a, x, ta, c=None):
    """a, x, c: dict(open, hidden); x and ta: gone as well"""
    holds, against = LINES["hidden"]
    if x["open"] > LINES["slow"] * a["open"]:
        return NONE
    if x["hidden"] >= holds * a["hidden"]:
        if c is None:
            return DUE
        if c["open"] > LINES["slow"] * a["open"]:
            return OPEN
        return SCALE if c["hidden"] <= against * a["hidden"] else STEPS if c["hidden"] >= holds * a["hidden"] else OPEN
    if x["hidden"] <= against * a["hidden"]:
        return AGAINST if x["gone"] >= LINES["moves"] * ta["gone"] else SLOW
    return BETWEEN


def choose(found):
    """found: {rate as text: error}. -> (rates still to run, None) or ([], the rate). A run that broke down (no number) counts as the worst"""
    if missing := [r for r in F.FIRST if r not in found]:
        return missing, None
    e = {r: x if x == x else float("inf") for r, x in found.items()}
    best, tried = min(sorted(e, key=F.RATES.index), key=e.get), sorted(F.RATES.index(r) for r in e)
    i = F.RATES.index(best)
    for edge, next_ in ((tried[0], i - 1), (tried[-1], i + 1)):
        if i == edge and 0 <= next_ < len(F.RATES):
            return [F.RATES[next_]], None
    return [], best


def rates(d):
    """{rate: dict(err, open, hidden, gone)} of the runs on 68386, last weights"""
    x = d[(d.game == K.OLD) & (d.who == "net") & (d.t == K.LAST) & d.arm.str.startswith("common-")]
    assert (x.groupby("arm").seed.nunique() == 2).all() and (x.groupby("arm").size() == 2).all()
    return {arm.split("-", 1)[1]: r for arm, r in x.groupby("arm")[["err", "open", "hidden", "gone"]].mean().to_dict("index").items()}


def judge(d, rate, games, who="net"):
    """d: a line a policy, topic 69's a and ta among them"""
    arms = dict(a="a", ta="ta", x=f"common-{rate}") | ({"c": f"each-{rate}"} if (d.arm == f"each-{rate}").any() else {})
    m = {k: {c: float(V.by_game(d, arm, who, games, c).mean()) for c in ("err", "open", "hidden", "gone", "drop", "lead")} for k, arm in arms.items()}
    r = dict(reading=reading(m["a"], m["x"], m["ta"], m.get("c")), rate=rate, means=m, moves=m["x"]["gone"] / m["ta"]["gone"])
    for k in [k for k in "xc" if k in m]:
        r[k] = {c: V.ratio(d, arms[k], who, games, c) for c in ("hidden", "open", "err")}
    o = r["open over the plain table's"] = V.ratio(d, arms["x"], who, games, "open", over="ta")
    r["sentence"] = r["reading"] + (f", with an open error {o['ratio']:.1f} times the plain table's" if r["reading"] != NONE and o["value"] > 2 * o["base"] else "")
    return r


BINS = ((0, 10, "under 10"), (10, 100, "10 to 100"), (100, 1000, "100 to 1,000"), (1000, float("inf"), "over 1,000"))


def shares(h, q, allowed):
    """Each place's share of what perfect answers win with the allowed moves"""
    q, allowed, out = np.where(h.ok, q, 0)[:, :, None], allowed[:, :, None], np.zeros(h.NI)
    plans = [h.plan(q, p) for p in (0, 1)]
    for p in (0, 1):
        u = h.U[p] @ plans[1 - p]
        for places, up in reversed(h.levels[p]):
            brings = u[h.slots[places]]
            best = np.where(allowed[places], brings, -np.inf).max(1)
            out[places] = (plans[p][h.up[places]] * (best - (q[places] * brings).sum(1)))[:, 0]
            u = u + up @ best
    return out


def split(g, h, q):
    """One line a bin"""
    gone, n = S.gone(g, q)
    lead, low = S.leads(g, q), np.asarray(q) < K.LOW
    open_, whole = shares(h, q, h.ok & ~low), shares(h, q, h.ok)
    return [dict(visits=name, places=int(i.sum()), moves=int(g.mask[i].sum()), gone=int(gone[i].sum()), lead=int(lead[i].sum()), drop=int((lead & low)[i].sum()), open=float(open_[i].sum()), hidden=float((whole - open_)[i].sum()))
            for a, b, name in BINS for i in [(n >= a) & (n < b)]]


def by_visits(rate, games):
    rows = []
    for s in games:
        g, h = S.M.Game(K.json_of(s)), E.Game(K.json_of(s))
        for arm in ("a", "ta", f"common-{rate}", f"each-{rate}"):
            folder = K.PARTS if arm in ("a", "ta") else F.PARTS
            if K.there(s, arm, folder):
                d = S.stored(K.stem(s, arm, folder))
                rows += [dict(game=s, arm=arm, who=w, seed=k, **x) for w in ("net", "avg") for k in (1, 2) for x in split(g, h, d[w, k, K.LAST])]
    d = pd.DataFrame(rows)
    d.to_csv(F.VISITS, index=False, float_format="%.10g", lineterminator="\n")
    return d


def text(r):
    b = lambda z: f"{z['value']:.4f} over {z['base']:.4f} = {z['ratio']:.3f} ({z['band'][0]:.3f} to {z['band'][1]:.3f})"      # noqa: E731
    out = [f"READING: {r['sentence']}", f"common scale at rate {r['rate']}: hidden error over arm a's {b(r['x']['hidden'])}", f"  open error over arm a's {b(r['x']['open'])}, over the plain table's {b(r['open over the plain table' + chr(39) + 's'])}",
           f"  moves under 0.1% at places with 10 visits: {r['means']['x']['gone']:.1f} a run, plain table {r['means']['ta']['gone']:.1f}, arm a {r['means']['a']['gone']:.1f}: {r['moves']:.2f} of the plain table's; clear leads dropped {r['means']['x']['drop']:.1f} of {r['means']['x']['lead']:.1f}"]
    if "c" in r:
        out += [f"control, scale:each at rate {r['rate']}: hidden error over arm a's {b(r['c']['hidden'])}", f"  open error over arm a's {b(r['c']['open'])}; moves under 0.1% {r['means']['c']['gone']:.1f}, dropped {r['means']['c']['drop']:.1f} of {r['means']['c']['lead']:.1f}"]
    return "\n".join(out)


def of_rates(d):
    """What each rate gave, the choice, and what the whole error would have chosen"""
    found = rates(d)
    pick = {c: choose({r: x[c] for r, x in found.items()}) for c in ("open", "err")}
    by_whole = min(found, key=lambda r: found[r]["err"])
    same = by_whole == pick["open"][1]
    edge = pick["open"][1] in (F.RATES[0], F.RATES[-1])
    note = "" if pick["open"][1] is None else ("The whole error has its lowest value at the same rate" if same else f"THE WHOLE ERROR WOULD HAVE CHOSEN ANOTHER RATE: {by_whole}" + ("" if not pick["err"][0] else f" (and would have asked for {pick['err'][0][0]} next)")) + (". The rate chosen is the last one allowed" if edge else "")
    return found, pick["open"], note


def table_of(rows, games):
    """A made-up frame like the scorer's. rows: arm -> dict(hidden, open, gone), a number or one a game. Everything no verdict may look at is nonsense"""
    out = []
    for arm, x in rows.items():
        for k, g in enumerate([K.OLD, *games]):
            for who in ("net", "avg"):
                for t in (900, 1000):
                    for s in (1, 2):
                        v = {c: (y[max(k - 1, 0)] if isinstance(y, list) else y) * (1.1 if s == 1 else 0.9) if (who, t) == ("net", 1000) and k else 5.0 for c, y in (dict(gone=100, drop=1, lead=10) | x).items()}
                        out.append(dict(game=g, arm=arm, who=who, seed=s, t=t, err=v["open"] + v["hidden"], **v))
    return pd.DataFrame(out).sample(frac=1, random_state=1)


def test():
    ok = []

    def say(name, good, more=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if more else ''}{more}")
    games, e = [11, 12, 13, 14, 15], 1e-9
    a, ta = dict(hidden=0.08, open=0.015), dict(hidden=0.0, open=0.006, gone=90)
    x = lambda hidden, open_=0.02, gone=100: dict(hidden=hidden, open=open_, gone=gone)      # noqa: E731
    for name, arm, control, want in (
            ("open error just over twice arm a's, hidden high", x(0.08, 0.03 + e), None, NONE), ("the same, hidden 0", x(0.0, 0.03 + e), None, NONE), ("the same, between", x(0.03, 0.03 + e), None, NONE), ("the same with a clean control", x(0.08, 0.03 + e), x(0.0), NONE), ("the same, too few moves", x(0.0, 0.5, 1), None, NONE),
            ("open error just under twice", x(0.08, 0.03 - e), None, DUE), ("0.6, no control", x(0.048 + e), None, DUE), ("just under 0.6", x(0.048 - e), None, BETWEEN),
            ("0.6, control 0.25", x(0.048 + e), x(0.02 - e), SCALE), ("0.6, control just over 0.25", x(0.048 + e), x(0.02 + e), OPEN), ("control just under 0.6", x(0.08), x(0.048 - e), OPEN), ("control 0.6", x(0.08), x(0.048 + e), STEPS), ("control above arm a", x(0.08), x(0.2), STEPS),
            ("point 10: control's open error just over twice, clean", x(0.08), x(0.0, 0.03 + e), OPEN), ("point 10: the same, control 1.0", x(0.08), x(0.08, 0.03 + e), OPEN), ("point 10: just under twice, clean", x(0.08), x(0.0, 0.03 - e), SCALE), ("point 10: just under twice, 1.0", x(0.08), x(0.08, 0.03 - e), STEPS),
            ("0.25, half the moves", x(0.02 - e, gone=45 + e), None, AGAINST), ("0.25, just under half the moves", x(0.02 - e, gone=45 - e), None, SLOW), ("0, no moves at all", x(0.0, gone=0), None, SLOW), ("0, more moves than the table", x(0.0, gone=200), None, AGAINST),
            ("just over 0.25", x(0.02 + e), None, BETWEEN), ("just over 0.25, few moves", x(0.02 + e, gone=1), None, BETWEEN), ("holds with few moves: amendment 3 is for `against` alone", x(0.08, gone=1), None, DUE)):
        r = judge(table_of({"a": a, "ta": ta, "common-0.1": arm} | ({"each-0.1": control} if control else {}), games), "0.1", games)
        say(name, r["reading"] == want and ("c" in r) == bool(control), r["reading"])
    for o, hidden, want in ((0.012 + e, 0.08, True), (0.012 - e, 0.08, False), (0.012 + e, 0.0, True), (0.012 + e, 0.03, True), (0.031, 0.08, False)):
        r = judge(table_of({"a": a, "ta": ta, "common-0.1": x(hidden, o)}, games), "0.1", games)
        say(f"open error {o:.4f} over the plain table's 0.006", ("times the plain table's" in r["sentence"]) == want and r["sentence"].startswith(r["reading"]), r["sentence"])
    s, old = K.fresh()[0], pd.read_csv(K.ALL).set_index(["game", "arm", "who", "seed", "t"])
    g, h, off, same = S.M.Game(K.json_of(s)), E.Game(K.json_of(s)), 0.0, []
    for arm in ("a", "ta"):
        z, y = pd.DataFrame(split(g, h, S.stored(K.stem(s, arm))["net", 1, 1000])), old.loc[(s, arm, "net", 1, 1000)]
        off = max(off, abs(z.open.sum() - y.open), abs(z.hidden.sum() - y.hidden))
        same += [z.places.sum() == g.n, z.gone.sum() == y.gone, z.lead.sum() == y.lead, z["drop"].sum() == y["drop"], z.gone[0] == z.lead[0] == 0, z.open.min() >= 0]
    say("the split by visits adds up", off < 1e-7 and all(same), f"topic 69's {s}-a and {s}-ta, seed 1: open and hidden error off by at most {off:.0e} from its scores, counts the same")
    say("the lines' own numbers count as reached", [reading(dict(open=1, hidden=1), dict(open=2, hidden=h, gone=g), dict(gone=2)) for h, g in ((0.6, 0), (0.25, 1), (0.25, 0.99))] == [DUE, AGAINST, SLOW]
        and [reading(dict(open=1, hidden=1), dict(open=1, hidden=1), {}, dict(open=2, hidden=h)) for h in (0.25, 0.6)] == [SCALE, STEPS])
    r = judge(table_of({"a": a | dict(hidden=[0.4, 0.0, 0.0, 0.0, 0.0]), "ta": ta, "common-0.1": x([0.0, 0.05, 0.05, 0.05, 0.05])}, games), "0.1", games)
    say("a ratio of means over the games, not a mean of ratios", abs(r["x"]["hidden"]["ratio"] - 0.5) < 1e-9 and r["reading"] == BETWEEN, f"{r['x']['hidden']['ratio']:.3f} ({r['x']['hidden']['band']})")
    d = table_of({"a": a, "ta": ta, "common-0.1": x(0.08)}, games)
    try:
        judge(d[~((d.arm == "common-0.1") & (d.game == 13) & (d.seed == 2))], "0.1", games)
        say("a missing seed stops it", False)
    except AssertionError:
        say("a missing seed stops it", True)
    # the rate
    L, H, M_ = "0.0333333", "0.1", "0.01"
    for name, found, want in (("nothing yet", {}, ([M_, L, H], None)), ("one missing", {M_: 1, H: 2}, ([L], None)), ("the middle one", {M_: 2, L: 1, H: 3}, ([], L)), ("the upper edge", {M_: 3, L: 2, H: 1}, (["0.316"], None)), ("then not better", {M_: 3, L: 2, H: 1, "0.316": 2}, ([], H)), ("then better", {M_: 3, L: 2, H: 1, "0.316": 0.5}, (["1.0"], None)),
                             ("two outwards, the end", {M_: 3, L: 2, H: 1, "0.316": 0.5, "1.0": 0.1}, ([], "1.0")), ("the lower edge", {M_: 1, L: 2, H: 3}, (["0.00333333"], None)), ("lower still", {M_: 1, L: 2, H: 3, "0.00333333": 0.5}, (["0.001"], None)), ("the lower end", {M_: 1, L: 2, H: 3, "0.00333333": 0.5, "0.001": 0.1}, ([], "0.001")),
                             ("back from it", {M_: 1, L: 2, H: 3, "0.00333333": 0.5, "0.001": 0.6}, ([], "0.00333333")), ("a run that broke down", {M_: 2, L: 1, H: float("nan")}, ([], L))):
        say(f"rate, {name}", choose(found) == want, str(choose(found)))
    one = lambda found: of_rates(pd.DataFrame([dict(game=g, arm=f"common-{r}", who=w, seed=s, t=t, open=o if (g, w, t) == (K.OLD, "net", 1000) else 9.0, hidden=h, err=o + h, gone=1.0) for r, (o, h) in found.items() for g in (K.OLD, 11) for w in ("net", "avg") for s in (1, 2) for t in (900, 1000)]))      # noqa: E731
    f, pick, note = one({M_: (0.03, 0.0), L: (0.02, 0.05), H: (0.04, 0.0)})
    say("the whole error would have chosen another rate", pick == ([], L) and "ANOTHER RATE: 0.01" in note and abs(f[L]["err"] - 0.07) < 1e-12, note)
    f, pick, note = one({M_: (0.03, 0.0), L: (0.02, 0.0), H: (0.04, 0.0)})
    say("the same rate by both", pick == ([], L) and "same rate" in note, note)
    print(f"{sum(ok)} of {len(ok)} hold")
    K.say("verdict-test", all(ok))
    return all(ok)


def frame():
    mine = [pd.read_csv(f) for f in sorted(F.SCORES.glob("*.csv")) if not f.name.endswith("-moves.csv")]
    d = pd.concat(mine, ignore_index=True)
    d.to_csv(F.ALL, index=False, float_format="%.10g", lineterminator="\n")
    old = pd.read_csv(K.ALL)
    return pd.concat([old[old.arm.isin(["a", "ta"])], d], ignore_index=True)


def verdict():
    if not K.said("verdict-test"):
        raise SystemExit("`test` comes first")
    d, rate, games = frame(), F.chosen(), K.fresh()
    found, (more, pick), note = of_rates(d)
    assert not more and pick == rate, (more, pick, rate)
    out = dict(rates=found, rate=rate, note=note, lines=judge(d, rate, games), averaged=judge(d, rate, games, "avg"))
    F.VERDICTS.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    K.say("control", out["lines"]["reading"] == DUE)
    page = ["# Follow-up F6: does the step scale protect the table?", "", "Made by `experiments/f6_verdict.py verdict`. Errors in payoffs of range 2, both seats together. Only the first reading has lines; everything else stands beside it.", "", "## The reading: last weights, five fresh games", "", "```", text(out["lines"]), "```", "",
            "## Averaged weights, read the same way", "", "```", text(out["averaged"]), "```", "", f"## The rate, on {K.OLD}", "", f"Chosen by the open error: **{rate}**. {note}.", ""]
    x = d[(d.game == K.OLD) & (d.t == K.LAST)].groupby(["arm", "who"])[["err", "open", "hidden", "gone", "drop", "lead"]].mean()
    arms = [f"common-{r}" for r in F.RATES if r in found] + ["ta", "a"]
    cells = lambda y: [f"{y['err']:.4f}", f"{y['open']:.4f}", f"{y['hidden']:.4f}", f"{y['gone']:.1f}", f"{y['drop']:.1f} of {y['lead']:.1f}"]      # noqa: E731
    page += V.md(["Arm", "Weights", "Whole", "Open", "Hidden", "Moves under 0.1%", "Clear leads dropped"], [[a, dict(net="last", avg="averaged")[w], *cells(x.loc[(a, w)])] for w in ("net", "avg") for a in arms])
    arms = [a for a in (f"common-{rate}", f"each-{rate}", "ta", "a") if ((d.arm == a) & (d.game != K.OLD)).any()]
    y = by_visits(rate, games)
    y = y.groupby(["who", "arm", "visits"])[["places", "moves", "gone", "lead", "drop", "open", "hidden"]].mean()
    page += ["## By how often a place comes up: means of a run at pass 1,000, five games and two seeds", "", "Every arm by the visits under its own policy. The open and the hidden error's shares add up to the whole table's.", ""]
    for who, title in (("net", "Last"), ("avg", "Averaged")):
        page += V.md([f"{title} weights", "Visits a pass", "Places", "Legal moves", "Under 0.1%", "of the moves", "Clear leads", "Dropped", "Open error", "Hidden error"],
                     [[a, b, f"{z.places:.0f}", f"{z.moves:.0f}", *(("–", "–") if b == "under 10" else (f"{z.gone:.1f}", f"{z.gone / z.moves:.1%}")), *(("–", "–") if b == "under 10" else (f"{z.lead:.1f}", f"{z['drop']:.1f}")), f"{z.open:.4f}", f"{z.hidden:.4f}"] for a in arms for *_, b in BINS for z in [y.loc[(who, a, b)]]])
    new = d[d.game.isin(games)]
    for who, title in (("net", "last"), ("avg", "averaged")):
        page += [f"## The course, {title} weights: mean of the five games and two seeds", ""]
        for c, name, form in (("err", "Whole error", ".4f"), ("open", "Open error", ".4f"), ("hidden", "Hidden error", ".4f"), ("gone", "Moves under 0.1% at places with 10 visits", ".1f"), ("drop", "Clear leads dropped", ".1f")):
            y = new[new.who == who].pivot_table(index="arm", columns="t", values=c)
            page += V.md([name, *map(str, y.columns)], [[a, *(format(z, form) for z in y.loc[a])] for a in arms])
    page += ["## Every game and seed at pass 1,000: hidden (open), moves under 0.1%, clear leads dropped", ""]
    for who, title in (("net", "Last"), ("avg", "Averaged")):
        y = new[(new.who == who) & (new.t == K.LAST)].set_index(["game", "seed", "arm"])
        page += V.md([f"{title} weights", *arms], [[f"{g}, {s}", *(f"{z.hidden:.4f} ({z.open:.4f}), {z.gone:.0f}, {z['drop']:.0f} of {z.lead:.0f}" for a in arms for z in [y.loc[(g, s, a)]])] for g in games for s in (1, 2)])
    F.PAGE.write_text("\n".join(page), encoding="utf-8", newline="\n")
    print("\n".join(page))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "verdict"):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.Meter(f"verdict {what}")
    with K.turn(10):
        good = dict(test=test, verdict=verdict)[what]()
    meter.write()
    print(f"{meter.seconds():.1f} core-seconds")
    sys.exit(good is False)
