"""Follow-up F6 once more at rate 0.0333333: does the scale protect the table where the RARE places learned as far as the plain table's?            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f6_second.py test        the reading on made-up numbers, both sides of every line
    python experiments/f6_second.py run         the common scale at 0.0333333 on the five fresh games (f6_runs.part: seeds 1 and 2, 1,000 passes, values at 0.003333)
    python experiments/f6_second.py verdict     results/f6-second-scores.csv, -by-visits.csv, -verdict.json, -tables.md
    python experiments/f6_second.py control     the plain scale at the same rate; refuses unless the reading asks for it
    python experiments/f6_second.py recount     by f6_recount.py's counter, which shares nothing with the first count
    python experiments/f6_second.py again       the first game once more, bit for bit

Lines agreed before the runs: research_topics_8/follow-ups.md in claude-scratch, "F6 once more at rate 0.033" (2026-12-26, 04:58). The rate was chosen because on 68386 the rare places come as far as in the plain table there, not by its error.
RARE PLACES have 10 to 100 visits a pass (10 <= visits < 100) at pass 1,000, each arm by its own policy. READING, in this order, last weights, five games, two seeds:
  open error over twice arm a's                                                                no verdict
  hidden error <= 0.25 of arm a's, moves under 0.1% at rare places >= half the plain table's   against: the scale isn't what protects the table
                                   fewer                                                       learned too slowly to tell
  hidden error >= 0.6 of arm a's                                                               the control, read as in f6_verdict.py, point 10 included
  between                                                                                      undecided
That is f6_verdict.reading with the rare places' moves in the place of all places' moves. Its files and the first run's stay as they are: everything here lies in HOME/second and in results/f6-second-*."""

import json
import os
import sys

sys.dont_write_bytecode = True
import f6_core as F

K, C, RATE, RARE = F.K, F.C, "0.0333333", "10 to 100"
FIRST = dict(scores=F.ALL, visits=F.VISITS)
F.PARTS, F.AGAIN, F.SCORES = (F.HOME / "second" / x for x in ("parts", "again", "scores"))
F.ALL, F.VERDICTS, F.PAGE, F.VISITS = (C.RESULTS / f"f6-second-{x}" for x in ("scores.csv", "verdict.json", "tables.md", "by-visits.csv"))
ARM, CONTROL = f"common-{RATE}", f"each-{RATE}"


def rare(v, arm, who, games):
    """Moves under 0.1% at rare places, mean of the ten runs"""
    x = v[(v.arm == arm) & (v.who == who) & (v.visits == RARE) & v.game.isin(games)]
    assert len(x) == 2 * len(games) and not x.duplicated(["game", "seed"]).any(), (arm, who, len(x))
    return float(x.gone.mean())


def judge(d, v, games, who="net"):
    import f6_verdict as W
    r = W.judge(d, RATE, games, who)
    m, n = r["means"], {k: rare(v, a, who, games) for k, a in dict(x=ARM, ta="ta", a="a").items()}
    r["first rule"] = r["reading"]
    r["reading"] = W.reading(m["a"], m["x"] | dict(gone=n["x"]), dict(gone=n["ta"]), m.get("c"))
    o = r["open over the plain table's"]
    r["sentence"] = r["reading"] + (f", with an open error {o['ratio']:.1f} times the plain table's" if r["reading"] != W.NONE and o["value"] > 2 * o["base"] else "")
    return r | dict(rare=n, rare_share=n["x"] / n["ta"])


def test():
    import f6_verdict as W
    import pandas as pd
    ok, games, e = [], [11, 12, 13, 14, 15], 1e-9

    def visits(x, ta):
        """The other bins, the averaged weights and 68386 hold nonsense that would turn every reading round"""
        return pd.DataFrame([dict(game=g, arm=arm, who=w, seed=s, visits=b, gone=(n * (1.2 if s == 1 else 0.8) if (w, b) == ("net", RARE) and g != K.OLD else 0 if n > 20 else 999)) for arm, n in ((ARM, x), ("ta", ta), ("a", 150)) for g in (K.OLD, *games) for w in ("net", "avg") for s in (1, 2) for _, _, b in W.BINS])
    p = lambda hidden, open_=0.02, gone=100: dict(hidden=hidden, open=open_, gone=gone)      # noqa: E731
    a, ta = p(0.08, 0.015), p(0.0, 0.006, 90)
    for name, x, n, c, want in (
            ("open error just over twice arm a's", p(0.0, 0.03 + e), 50, None, W.NONE), ("the same, hidden high", p(0.08, 0.03 + e), 50, None, W.NONE), ("just under twice", p(0.0, 0.03 - e), 50, None, W.AGAINST),
            ("0.25, half the rare moves", p(0.02 - e), 23.1 + e, None, W.AGAINST), ("0.25, just under half", p(0.02 - e), 23.1 - e, None, W.SLOW), ("0, under half at rare places, more than the table over all", p(0.0, gone=500), 19.2, None, W.SLOW),
            ("0, enough at rare places, hardly any over all", p(0.0, gone=1), 30, None, W.AGAINST), ("just over 0.25", p(0.02 + e), 50, None, W.BETWEEN), ("just under 0.6", p(0.048 - e), 1, None, W.BETWEEN), ("0.6", p(0.048 + e), 50, None, W.DUE), ("0.6, few rare moves", p(0.048 + e), 1, None, W.DUE),
            ("0.6, control 0.25", p(0.048 + e), 50, p(0.02 - e), W.SCALE), ("control just over 0.25", p(0.08), 50, p(0.02 + e), W.OPEN), ("control just under 0.6", p(0.08), 50, p(0.048 - e), W.OPEN), ("control 0.6", p(0.08), 50, p(0.048 + e), W.STEPS),
            ("point 10, clean control", p(0.08), 50, p(0.0, 0.03 + e), W.OPEN), ("point 10, control 1.0", p(0.08), 50, p(0.08, 0.03 + e), W.OPEN), ("point 10, just under twice", p(0.08), 50, p(0.0, 0.03 - e), W.SCALE)):
        r = judge(W.table_of({"a": a, "ta": ta, ARM: x} | ({CONTROL: c} if c else {}), games), visits(n, 46.2), games)
        ok.append(r["reading"] == want and abs(r["rare"]["x"] - n) < 1e-9 and ("times the plain table's" in r["sentence"]) == (want != W.NONE))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: {r['sentence']}")
    for name, v in (("a run missing among the rare places", visits(30, 46.2).query("not (arm == @ARM and game == 13 and seed == 2)")), ("a run there twice", pd.concat([visits(30, 46.2)] * 2))):
        try:
            judge(W.table_of({"a": a, "ta": ta, ARM: p(0.0)}, games), v, games)
            ok.append(False)
        except AssertionError:
            ok.append(True)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name} stops it")
    print(f"{sum(ok)} of {len(ok)} hold")
    K.say("second-test", all(ok))
    return all(ok)


def train(arm):
    import f6_runs as R
    if not K.said("second-test"):
        raise SystemExit("`test` comes first")
    todo = [s for s in K.fresh() if not K.there(s, arm, F.PARTS)]
    if (x := F.spent() + len(todo) * (R.TABLE + R.SCORE) + 10) > F.MOST:
        raise SystemExit(f"STOP: this would come to {x / 3600:.3f} core-hours")
    R.R.METER = METER                                                       # t69_runs.python writes it
    for s in K.fresh():
        R.part(s, arm)


def control():
    if not K.said("second-control"):
        raise SystemExit("the reading hasn't asked for a control")
    train(CONTROL)


def verdict():
    import f6_verdict as W
    import pandas as pd
    V, games = W.V, K.fresh()
    new = pd.concat([pd.read_csv(f) for f in sorted(F.SCORES.glob("*.csv")) if not f.name.endswith("-moves.csv")], ignore_index=True)
    assert set(new.arm) <= {ARM, CONTROL} and set(new.game) == set(games)
    new.to_csv(F.ALL, index=False, float_format="%.10g", lineterminator="\n")
    old, first = pd.read_csv(K.ALL), pd.read_csv(FIRST["scores"])
    d = pd.concat([old[old.arm.isin(["a", "ta"])], first[(first.arm == "common-0.01") & first.game.isin(games)], new], ignore_index=True)
    v, before = W.by_visits(RATE, games), pd.read_csv(FIRST["visits"])
    key = ["game", "arm", "who", "seed", "visits"]
    x, y = (z[z.arm.isin(["a", "ta"])].set_index(key).sort_index() for z in (v, before))
    assert len(x) == len(y) == 160 and (x - y).abs().max().max() < 1e-9, "arm a or the plain table isn't split as in the first run"
    v = pd.concat([v, before[before.arm == "common-0.01"]], ignore_index=True)
    r = {who: judge(d, v, games, who) for who in ("net", "avg")}
    F.VERDICTS.write_text(json.dumps(dict(rate=RATE, lines=r["net"], averaged=r["avg"]), indent=1), encoding="utf-8", newline="\n")
    K.say("second-control", r["net"]["reading"] == W.DUE)
    page = ["# Follow-up F6 once more, at rate 0.0333333", "", "Made by `experiments/f6_second.py verdict`. Errors in payoffs of range 2, both seats together; five fresh games, two seeds, pass 1,000. The first reading has lines, agreed before the runs; everything else stands beside it.", ""]
    for who, title in (("net", "The reading: last weights"), ("avg", "Averaged weights, read the same way")):
        z = r[who]
        page += [f"## {title}", "", "```", W.text(z), f"  at rare places ({RARE} visits): {z['rare']['x']:.1f} moves under 0.1% a run, plain table {z['rare']['ta']:.1f}, arm a {z['rare']['a']:.1f}: {z['rare_share']:.2f} of the plain table's, line 0.5",
                 f"  by all places' moves, the first run's rule: {z['first rule']}", "```", ""]
    arms = [x for x in ("common-0.01", ARM, CONTROL, "ta", "a") if ((d.arm == x) & d.game.isin(games)).any()]
    y = v.groupby(["who", "arm", "visits"])[["places", "moves", "gone", "lead", "drop", "open", "hidden"]].mean()
    page += ["## By how often a place comes up: means of a run", "", "Every arm by the visits under its own policy.", ""]
    for who, title in (("net", "Last"), ("avg", "Averaged")):
        page += V.md([f"{title} weights", "Visits a pass", "Places", "Moves under 0.1%", "Clear leads", "Dropped", "Open error", "Hidden error"],
                     [[a, b, f"{z.places:.0f}", *(("–",) * 3 if b == "under 10" else (f"{z.gone:.1f}", f"{z.lead:.1f}", f"{z['drop']:.1f}")), f"{z.open:.4f}", f"{z.hidden:.4f}"] for a in arms for *_, b in W.BINS for z in [y.loc[(who, a, b)]]])
    at = v[v.visits == RARE].set_index(["who", "game", "seed", "arm"]).gone
    page += ["## Every game and seed: hidden error (open error), moves under 0.1% at rare places, clear leads dropped at all places", ""]
    for who, title in (("net", "Last"), ("avg", "Averaged")):
        x = d[(d.who == who) & (d.t == K.LAST)].set_index(["game", "seed", "arm"])
        page += V.md([f"{title} weights", *arms], [[f"{g}, {s}", *(f"{z.hidden:.4f} ({z.open:.4f}), {at[who, g, s, a]:.0f}, {z['drop']:.0f} of {z.lead:.0f}" for a in arms for z in [x.loc[(g, s, a)]])] for g in games for s in (1, 2)])
    page += ["## The course, last weights: mean of the five games and two seeds", ""]
    for c, name, form in (("open", "Open error", ".4f"), ("hidden", "Hidden error", ".4f"), ("gone", "Moves under 0.1%, all places with 10 visits", ".1f"), ("drop", "Clear leads dropped", ".1f")):
        x = d[(d.who == "net") & d.game.isin(games)].pivot_table(index="arm", columns="t", values=c)
        page += V.md([name, *map(str, x.columns)], [[a, *(format(z, form) for z in x.loc[a])] for a in arms])
    F.PAGE.write_text("\n".join(page), encoding="utf-8", newline="\n")
    print("\n".join(page))


def recount():
    """From the kept policies alone. Of the first count only what it wrote is read, to compare"""
    import f6_recount as R
    r, good, off, x = json.loads(F.VERDICTS.read_text()), [], 0.0, {}
    scores = {(s["game"], s["arm"], s["who"], s["seed"], s["t"]): s for f in (K.ALL, F.ALL) for s in R.read(f)}
    lines = {(s["game"], s["arm"], s["who"], s["seed"], s["visits"]): s for s in R.read(F.VISITS)}
    arms = dict(a=("a", K.PARTS), ta=("ta", K.PARTS), x=(ARM, F.PARTS)) | ({"c": (CONTROL, F.PARTS)} if K.there(K.fresh()[-1], CONTROL, F.PARTS) else {})
    for s in K.fresh():
        rules = R.T.game(K.json_of(s))
        for k, (arm, folder) in arms.items():
            p = R.T.policies(K.stem(s, arm, folder))
            for who in ("net", "avg"):
                for seed in (1, 2):
                    y, parts = R.one(rules, p[who, seed, 1000]), R.split(rules, p[who, seed, 1000])
                    off = max(off, R.far(y, scores[str(s), arm, who, str(seed), "1000"]))
                    for b, z in parts.items():
                        off = max(off, *(abs(u - float(lines[str(s), arm, who, str(seed), b][c])) for u, c in zip(z, ("places", "moves", "gone", "lead", "drop", "open", "hidden"))))
                    x.setdefault((k, who), []).append(y | dict(rare=parts[RARE][2]))
    good.append(off < 1e-9)
    print(f"{sum(map(len, x.values()))} runs: errors, moves and the split by visits off by at most {off:.0e} from the first count")
    for name, who in (("lines", "net"), ("averaged", "avg")):
        m = {k: {c: sum(y[c] for y in x[k, who]) / len(x[k, who]) for c in ("open", "hidden", "rare")} for k in arms}
        assert all(len(x[k, who]) == 10 for k in arms)
        w = R.words(m["a"], m["x"] | dict(gone=m["x"]["rare"]), dict(gone=m["ta"]["rare"]), m.get("c"))
        z = r[name]
        good.append(w in z["reading"] and abs(m["x"]["hidden"] / m["a"]["hidden"] - z["x"]["hidden"]["ratio"]) < 1e-6 and abs(m["x"]["open"] / m["a"]["open"] - z["x"]["open"]["ratio"]) < 1e-6 and abs(m["x"]["rare"] / m["ta"]["rare"] - z["rare_share"]) < 1e-9)
        print(f"{name}: hidden {m['x']['hidden']:.4f} over {m['a']['hidden']:.4f}, open {m['x']['open']:.4f} over {m['a']['open']:.4f}, rare places' moves {m['x']['rare']:.1f} against {m['ta']['rare']:.1f}: {w}{'' if good[-1] else '   NOT as in f6-second-verdict.json'}")
    print("the second count agrees" if all(good) else "FAIL: the two counts differ")
    return all(good)


def again():
    import f6_runs as R
    R.R.METER, s = METER, K.fresh()[0]
    R.part(s, ARM, F.AGAIN)
    a, b = (str(K.stem(s, ARM, f)) for f in (F.PARTS, F.AGAIN))
    same = [open(a + e, "rb").read() == open(b + e, "rb").read() for e in (".f64", ".csv", ".json")]
    print(f"{'ok  ' if all(same) else 'FAIL'} {s}-{ARM} once more: {os.path.getsize(a + '.f64') // 8:,} probabilities, readings and index {'the same bit for bit' if all(same) else f'NOT the same {same}'}")
    return all(same)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(test=test, run=lambda: train(ARM), verdict=verdict, control=control, recount=recount, again=again)
    if what not in stages:
        sys.exit(__doc__)
    C.settle()
    METER = K.Meter(f"second {what}")
    if what in ("test", "verdict", "recount"):
        with K.turn(10):
            good = stages[what]()
    else:
        good = stages[what]()
    METER.write()
    print(f"{METER.seconds():.1f} core-seconds now, {F.spent():.0f} for both follow-ups so far")
    sys.exit(good is False)
