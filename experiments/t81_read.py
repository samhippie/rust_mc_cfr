"""Topic 81: the lines and what they say            (C:/Users/Sam/.venvs/cfr-lab)

    python t81_read.py gate             the gate of Part 1, from the pieces that are there
    python t81_read.py part1            all lines of Part 1 and the plan's tables -> results/t81-scores.csv, t81-errors.csv, t81-verdicts.json
    python t81_read.py part2            the duels -> the same t81-verdicts.json, from results/t81-duels.csv
    python t81_read.py rehearsal        the numbers of the used games that `t81_run.py time` left, no words
    python t81_read.py test             every line and every row of the tables on made-up results

EVERY NUMBER IS A RATIO of what a perfect answer wins from the player over what it wins from the network alone (under 1: harder to beat), a geometric mean over a family's runs (four games, two seeds each).
  harder to beat          at most 0.8, and at most one run over 1.25
  wins without a price    at most 1.0, at most one run over 1.25, and a gain against the other seed's network in 6 of the 8 runs
  gate                    S with exact worths is harder to beat in dice and in cards
WHAT THE PLAN LEFT OPEN, fixed here before any fresh game was scored:
  - "In 2 of 3 families" also holds for SQ, Q and "S fails only if the foe knows my hand". The plan says it for S alone.
  - J's row (1.25 or more in two families) takes exact worths, as the plan's first table does. Q and SQ are asked with learned worths (taught, else two seats); Q passes if it does with either, and "only Q passes" means that SQ passes
    with neither. Exact worths stand beside.
  - "S fails only if the foe knows my hand": S is harder to beat with some learned worths, and S-known with the same ones isn't. If S fails with all learned worths, the row is read with exact worths and says so.
  - The run with the value taught by exact worths has four runs a family: at most 0.8, and at most one of the four over 1.25.
  - "How far": S with the worths that passed, on the networks with the stronger pull: a geometric mean over 1.5 in two families or more.
A family with a piece missing has no word. Bands beside: t with 3 degrees over the games' means of the logs, 90%; no line reads them.
"""

import json
import math
import statistics
import sys

sys.dont_write_bytecode = True
import t81_core as K
import t81_run as R
from t81_core import C

import numpy as np

HARDER, WORSE, FREE, GAINS, EASIER, JUMP, MANY = 0.8, 1.25, 1.0, 6, 1.5, 1.25, 2
LEARNED = ("taught", "seats")
CALLED = {"taught": "worths taught with both hands", "seats": "the network's own value from both seats", "exact": "exact worths", "caught": "a value taught by exact worths"}
VERDICTS = C.RESULTS / "t81-verdicts.json"


def rows_in(home, games=None, arms=None):
    """All pieces that are there"""
    out = []
    for f in sorted((home / "scores").glob("*.csv")):
        for r in C.rows_of(f):
            out.append(dict(r, seed=int(r["seed"]), **{k: float(r[k]) for k in ("base", "perfect", "wins", "other", "gap", "passes", "seconds")}))
    return [r for r in out if games is None or r["game"] in games]


def errors_in(home, games=None):
    x = [json.loads(f.read_text()) for f in sorted((home / "scores").glob("*.json"))]
    return [r for r in x if games is None or r["game"] in games]


class Table:
    def __init__(s, rows):
        s.rows = {}
        for r in rows:
            strong = r["arm"].removeprefix("used:") != "P"
            s.rows.setdefault((r["family"], strong, r["worths"], r["player"]), {})[r["game"], r["seed"]] = r

    def cell(s, family, worths, player, strong=False):
        """-> what the lines need; None if runs are missing"""
        x = s.rows.get((family, strong, worths, player), {})
        want = 4 if worths == "caught" else 8
        if len(x) != want or len({g for g, _ in x}) != 4:
            return None
        logs = {k: math.log(r["perfect"] / r["base"]) for k, r in x.items()}
        m = statistics.fmean(logs.values())
        games = [statistics.fmean(v for (g, _), v in logs.items() if g == name) for name in sorted({g for g, _ in logs})]
        w = 2.353363 * statistics.stdev(games) / 2
        return dict(ratio=math.exp(m), low=math.exp(m - w), high=math.exp(m + w), over=sum(v > math.log(WORSE) for v in logs.values()), least=math.exp(min(logs.values())), most=math.exp(max(logs.values())), gains=sum(r["other"] > 0 for r in x.values()),
                    wins=statistics.fmean(r["wins"] for r in x.values()), other=statistics.fmean(r["other"] for r in x.values()), base=statistics.fmean(r["base"] for r in x.values()), gap=max(r["gap"] for r in x.values()), runs=len(x))

    def harder(s, family, worths, player="S"):
        x = s.cell(family, worths, player)
        return None if x is None else x["ratio"] <= HARDER and x["over"] <= 1

    def free(s, family, worths, player):
        x = s.cell(family, worths, player)
        return None if x is None else x["ratio"] <= FREE and x["over"] <= 1 and x["gains"] >= GAINS

    def many(s, asks):
        """Does it hold in two of the three families? None while it can't be said"""
        x = [asks(f) for f in K.FAMILIES]
        return True if x.count(True) >= MANY else False if x.count(False) > len(x) - MANY else None


def gate(t):
    x = {f: t.harder(f, "exact") for f in ("dice", "cards")}
    return dict(families=x, holds=None if None in x.values() else all(x.values()))


def then(t):
    """The plan's tables -> [(question, answer)]"""
    says = []
    g = gate(t)["holds"]
    if g is not True:
        return [("gate", "S with exact worths isn't harder to beat in dice and cards: Part 1 ends here" if g is False else "not complete")]
    says.append(("gate", "holds"))
    passed = {w: t.many(lambda f, w=w: t.harder(f, w)) for w in LEARNED}
    if None in passed.values() and not passed["taught"]:
        says.append(("which worths", "not complete"))
        return says
    best = next((w for w in LEARNED if passed[w]), None)
    says.append(("which worths", {"taught": "A value told both hands carries the solve. It returns to the plan: teach one from the bot's stored games, 2v2 first (the user's yes)",
                                  "seats": "The bot's own value will do, asked from both seats. Test at 2v2 (the user's yes)", None: "It stays out"}[best]))
    if not passed["taught"]:                                                # the two causes, read as the analysis session fixed it
        x = t.many(lambda f: t.harder(f, "caught"))
        says.append(("why taught fails", "not run or not complete" if x is None else "Too few games for the rare states. The solve neither returns to the plan nor stays out: it is open, and more games are the next thing to try" if x
                     else "A network of this size can't hold such a value. The solve stays out"))
    if best:
        cells = [t.cell(f, best, "S", True) for f in K.FAMILIES]
        n, left = sum(c is not None and c["ratio"] > EASIER for c in cells), cells.count(None)
        says.append(("how far", "Only for a network as easy to beat as P. A better one is harmed" if n >= MANY else "not complete" if n + left >= MANY else "No such limit seen on the networks with the stronger pull"))
    cells = [t.cell(f, "exact", "J") for f in K.FAMILIES]
    n, left = sum(c is not None and c["ratio"] >= JUMP for c in cells), cells.count(None)
    says.append(("jump", "More wins alone aren't enough. The attack on the look-ahead decides" if n >= MANY else "not complete" if n + left >= MANY else "Our warning is withdrawn"))
    sq, q = ({w: t.many(lambda f, w=w, p=p: t.free(f, w, p)) for w in LEARNED} for p in ("SQ", "Q"))
    if True in sq.values():
        says.append(("a jump now and then", f"Try solving, with a jump now and then ({', '.join(CALLED[w] for w in LEARNED if sq[w])})"))
    elif None in sq.values() or True not in q.values() and None in q.values():
        says.append(("a jump now and then", "not complete"))
    else:
        says.append(("a jump now and then", f"The jump in a quarter is the fallback ({', '.join(CALLED[w] for w in LEARNED if q[w])})" if True in q.values() else "Neither SQ nor Q wins more without a price"))
    w = best or "exact"
    s, k = t.many(lambda f: t.harder(f, w)), t.many(lambda f: t.harder(f, w, "S-known"))
    if s:
        says.append(("knows my hand", "not complete" if k is None else f"Holds, too, if the foe knows my hand ({CALLED[w]})" if k else f"The bot must redraw its own team, too ({CALLED[w]}{'' if best else ', as no learned ones pass'})"))
    return says


def show(t):
    for strong in (False, True):
        print(f"\n{'NETWORKS WITH THE STRONGER PULL, sizes' if strong else 'PPO NETWORKS, lines'}: ratio (band; lowest to highest run; runs over 1.25; wins from N, more than N from the other seed's network, in how many runs)")
        for w in (*R.WORTHS, "caught"):
            for p in R.PLAYERS[1:]:
                x = {f: t.cell(f, w, p, strong) for f in K.FAMILIES}
                if any(x.values()):
                    print(f"  {w:6} {p:8}" + " | ".join(f"{f} " + ("–" if c is None else f"{c['ratio']:.2f} ({c['low']:.2f}-{c['high']:.2f}; {c['least']:.2f}-{c['most']:.2f}; {c['over']}; {c['wins']:+.4f}, {c['other']:+.4f} in {c['gains']})") for f, c in x.items()))
        print("  what a perfect answer wins from N:", ", ".join(f"{f} {c['base']:.4f}" for f in K.FAMILIES if (c := t.cell(f, "exact", "S", strong))))


def warnings(rows, errors):
    """The plan's "couldn't have shown it", and what didn't settle"""
    low = sorted({(r["game"], r["seed"]) for r in rows if r["arm"] == "P" and r["base"] < 0.01})
    print("\nPPO networks that a perfect answer wins under 0.01 from:", low or "none")
    slow = [(r["game"][:30], r["arm"], r["seed"], r["worths"], r["player"], r["gap"]) for r in rows if r["gap"] > 1e-6]
    print("turns that didn't get to a gap of 1e-6:", len(slow), slow[:12])
    for f in K.FAMILIES:
        for strong in (False, True):
            x = [r for r in errors if r["family"] == f and (r["arm"].removeprefix("used:") != "P") == strong]
            for w in ("seats", "taught", "caught"):
                y = [r for r in x if r["worths"] == w]
                if y:
                    m = {k: statistics.fmean(r[k] for r in y) for k in y[0] if isinstance(y[0][k], float)}
                    print(f"error of {CALLED[w]}, {f}{', stronger pull' if strong else ''}: " + (f"states by visits {m['state_visits']:.3f}, all alike {m['state_alike']:.3f}; " if "state_alike" in m else "")
                          + f"differences between moves by visits {m['move_visits']:.3f} (true ones {m['true_move_visits']:.3f}), all places alike {m['move_alike']:.3f} ({m['true_move_alike']:.3f})")
            a, b = ([r["move_visits"] for r in x if r["worths"] == w] for w in ("taught", "seats"))
            if a and b and statistics.fmean(a) >= statistics.fmean(b):
                print(f"  NOTE: in {f}{', stronger pull,' if strong else ''} the taught value is no better than the network's own: 'taught' couldn't have shown it")


def note(part, what):
    have = json.loads(VERDICTS.read_text(encoding="utf-8")) if VERDICTS.exists() else {}
    C.write(VERDICTS, json.dumps(have | {part: what}, indent=1, ensure_ascii=False))


def part1():
    games = K.fresh()
    rows, errors = rows_in(K.HOME, games), errors_in(K.HOME, games)
    t = Table(rows)
    C.table(C.RESULTS / "t81-scores.csv", rows)
    if errors:
        C.table(C.RESULTS / "t81-errors.csv", errors, ["family", "game", "arm", "seed", "worths", "state_visits", "state_alike", "state_mean", "move_visits", "move_alike", "true_move_visits", "true_move_alike"])
    show(t)
    warnings(rows, errors)
    says = then(t)
    print()
    for k, v in says:
        print(f"{k}: {v}")
    cells = {f"{f} {'strong' if s else 'P'} {w} {p}": c for f in K.FAMILIES for s in (False, True) for w in (*R.WORTHS, "caught") for p in R.PLAYERS[1:] if (c := t.cell(f, w, p, s))}
    lines = {f"{f} {w} {p}": dict(harder=t.harder(f, w, p), free=t.free(f, w, p)) for f in K.FAMILIES for w in (*R.WORTHS, "caught") for p in R.PLAYERS[1:] if t.cell(f, w, p)}
    note("part1", dict(gate=gate(t), says=dict(says), lines=lines, cells=cells))


# ---------------------------------------------------------------- the duels


BAD, WAYS = 0.1, ("D", "L", "R")


def duels(rows):
    """rows: game, way (none, D, L, R), error, even_error -> what the plan's lines say. Bad: worse than the rough policy (`none`) by a tenth of even play's error. A way holds with at most 1 bad duel of 16 and a median better than no solve"""
    share = {}
    for r in rows:
        share.setdefault(r["way"], {})[r["game"]] = float(r["error"]) / float(r["even_error"])
    if len(share.get("none", ())) != 16 or any(set(share.get(w, ())) != set(share["none"]) for w in WAYS):
        return dict(says="not complete")
    out = {}
    for w in WAYS:
        bad = sum(share[w][g] - share["none"][g] >= BAD for g in share["none"])
        a, b = statistics.median(share[w].values()), statistics.median(share["none"].values())
        out[w] = dict(bad=bad, median=a, none=b, holds=bad <= 1 and a < b)
    h = {w: out[w]["holds"] for w in WAYS}
    out["says"] = ("Nothing is shown: the odds as dealt do, too" if h["L"] and h["D"] else "Deduction is enough" + ("" if h["R"] else "; reading the foe's moves misleads") if h["L"]
                   else "The value must know what play gives away" if h["R"] else "The value must follow the solve, 6 to 18 s a decision at 6v6. Too slow")
    return out


def part2():
    x = duels(C.rows_of(C.RESULTS / "t81-duels.csv"))
    print(json.dumps(x, indent=1))
    note("part2", x)


# ---------------------------------------------------------------- made-up results


def made(ratios, gains=8, bad=0, strong=None, runs=8):
    """ratios: {(worths, player): (dice, cards, goofspiel)}. gains: runs with a gain, bad: runs at 1.3 (the others make up for it)"""
    rows = []
    for arm, table in (("P", ratios), ("S2", strong or {})):
        for (w, p), by in table.items():
            n = 4 if w == "caught" else runs
            for f, q in zip(K.FAMILIES, by):
                if q is None:
                    continue
                k = bad if isinstance(bad, int) else bad.get((w, p, f), 0)
                g = gains if isinstance(gains, int) else gains.get((w, p, f), 8)
                rest = math.exp((n * math.log(q) - k * math.log(1.3)) / max(1, n - k))
                for i in range(n):
                    game, seed = f"{f}{i % 4}", 1 + i // 4
                    rows.append(dict(family=f, game=game, arm=arm, seed=seed, worths=w, player=p, base=0.1, perfect=0.1 * (1.3 if i < k else rest), wins=0.0, other=0.01 if i < g else -0.01, gap=0.0))
    return rows


def test():
    n = 0

    def says(rows, question, start, gate_=True):
        nonlocal n
        got = dict(then(Table(rows)))
        assert got.get(question, "(nothing)").startswith(start), (question, got)
        n += 1
        return got
    t = lambda *a: {k: v for d in a for k, v in d.items()}                  # noqa: E731
    low, one, high = (0.5,) * 3, (1.0,) * 3, (2.0,) * 3
    ex = {("exact", "S"): low, ("exact", "J"): high, ("exact", "S-known"): low}
    fail = {("seats", "S"): one, ("taught", "S"): one, ("caught", "S"): one}
    q = {(w, p): (1.5,) * 3 for w in LEARNED for p in ("Q", "SQ")}
    # the lines themselves
    x = lambda **k: Table(made({("exact", "S"): (0.7999, 0.801, 0.5)}, **k))   # noqa: E731
    assert x().harder("dice", "exact") and not x().harder("cards", "exact") and x(bad=1).harder("goofspiel", "exact") and not x(bad=2).harder("goofspiel", "exact")
    x = lambda **k: Table(made({("taught", "Q"): (0.999, 1.01, 0.5)}, **k))  # noqa: E731
    assert x().free("dice", "taught", "Q") and not x().free("cards", "taught", "Q") and x(gains=6).free("dice", "taught", "Q") and not x(gains=5).free("dice", "taught", "Q") and not x(bad=2).free("dice", "taught", "Q") and x(bad=1).free("dice", "taught", "Q")
    assert Table(made({("exact", "S"): low}, runs=7)).harder("dice", "exact") is None
    n += 13
    # the gate
    says(made({("exact", "S"): (0.5, 0.9, 0.5)}), "gate", "S with exact worths isn't harder")
    says(made({("exact", "S"): (0.5, None, 0.5)}), "gate", "not complete")
    assert "which worths" not in says(made({("exact", "S"): (0.9, 0.5, 0.5)}), "gate", "S with exact worths isn't")
    says(made(t(ex, fail, q)), "gate", "holds")
    says(made(t(ex, fail, q, {("exact", "S"): (0.5, 0.5, 2.0)})), "gate", "holds")
    # which worths
    says(made(t(ex, fail, q, {("taught", "S"): (0.7, 0.7, 1.4)})), "which worths", "A value told both hands")
    says(made(t(ex, fail, q, {("taught", "S"): (0.7, 0.7, 1.4), ("seats", "S"): low})), "which worths", "A value told both hands")
    says(made(t(ex, fail, q, {("taught", "S"): (0.7, 0.9, 1.4), ("seats", "S"): (0.7, 1.0, 0.7)})), "which worths", "The bot's own value")
    got = says(made(t(ex, fail, q, {("taught", "S"): (0.7, 0.9, 0.9), ("seats", "S"): (0.7, 1.0, 0.9)})), "which worths", "It stays out")
    assert "how far" not in got and got["why taught fails"].startswith("A network of this size")
    says(made(t(ex, fail, q, {("caught", "S"): (0.7, 0.7, 1.4)})), "why taught fails", "Too few games")
    says(made(t(ex, {k: v for k, v in fail.items() if k[0] != "caught"}, q)), "why taught fails", "not run")
    assert "why taught fails" not in says(made(t(ex, fail, q, {("taught", "S"): low})), "which worths", "A value told")
    says(made(t(ex, q, {("taught", "S"): (0.7, None, 0.9), ("seats", "S"): one})), "which worths", "not complete")
    # how far
    good = t(ex, fail, q, {("taught", "S"): low})
    says(made(good, strong={("taught", "S"): (1.6, 1.6, 1.0)}), "how far", "Only for a network as easy")
    says(made(good, strong={("taught", "S"): (1.6, 1.4, 1.499)}), "how far", "No such limit")
    says(made(good, strong={("taught", "S"): (1.6, None, 1.4)}), "how far", "not complete")
    says(made(good, strong={("seats", "S"): high}), "how far", "not complete")                 # other worths than those that passed don't count
    # the jump
    says(made(t(good, {("exact", "J"): (1.25001, 1.3, 0.8)})), "jump", "More wins alone")
    says(made(t(good, {("exact", "J"): (1.3, 1.24, 0.8)})), "jump", "Our warning is withdrawn")
    # a jump now and then
    says(made(t(good, {("taught", "SQ"): (0.9, 1.0 - 1e-12, 1.5)})), "a jump now and then", "Try solving")
    says(made(t(good, {("seats", "SQ"): (0.9, 0.9, 1.5), ("seats", "Q"): low})), "a jump now and then", "Try solving")
    says(made(t(good, {("seats", "Q"): (0.9, 1.5, 0.9)})), "a jump now and then", "The jump in a quarter")
    says(made(t(good, {("taught", "SQ"): low, ("taught", "Q"): low}), gains={("taught", "SQ", f): 5 for f in K.FAMILIES}), "a jump now and then", "The jump in a quarter")
    says(made(good), "a jump now and then", "Neither")
    says(made({k: v for k, v in good.items() if k != ("taught", "SQ")}), "a jump now and then", "not complete")
    # the foe knows my hand
    says(made(t(good, {("taught", "S-known"): one})), "knows my hand", "The bot must redraw its own team, too (worths taught")
    says(made(t(good, {("taught", "S-known"): (0.7, 0.7, 1.2)})), "knows my hand", "Holds, too")
    says(made(t(ex, fail, q, {("exact", "S-known"): one})), "knows my hand", "The bot must redraw its own team, too (exact worths, as no learned")
    says(made(good), "knows my hand", "not complete")
    # the duels
    d = lambda **k: [dict(game=str(i), way=w, even_error=2.0, error=2.0 * x) for w, v in dict(dict(none=[0.1] * 16), **k).items() for i, x in enumerate(v)]      # noqa: E731
    ok, bad1, bad2, flat = [0.05] * 16, [0.05] * 15 + [0.2], [0.05] * 14 + [0.2, 0.2], [0.1] * 16
    for k, want in ((dict(D=bad2, L=ok, R=ok), "Deduction is enough"), (dict(D=bad1, L=bad1, R=ok), "Nothing is shown"), (dict(D=bad2, L=bad1, R=bad2), "Deduction is enough; reading"), (dict(D=bad2, L=bad2, R=ok), "The value must know"),
                    (dict(D=ok, L=bad2, R=ok), "The value must know"), (dict(D=ok, L=flat, R=bad2), "The value must follow"), (dict(D=ok, L=ok), "not complete")):
        got = duels(d(**k))["says"]
        assert got.startswith(want) and (want != "Deduction is enough" or got == want), (k, got)
        n += 1
    print(f"{n} made-up cases say what the plan says")


def rehearsal():
    rows = rows_in(K.HOME / "rehearsal")
    for f in K.FAMILIES:
        for arm in ("used:P", "used:S"):
            for w in (*R.WORTHS, "caught"):
                x = [r for r in rows if (r["family"], r["arm"], r["worths"]) == (f, arm, w)]
                if x:
                    print(f"{f:9} {arm} {w:6} " + "  ".join(f"{p} " + "/".join(f"{r['perfect'] / r['base']:.2f}" for r in x if r["player"] == p) for p in R.PLAYERS[1:]) + "  | N " + "/".join(f"{r['base']:.3f}" for r in x if r["player"] == "N"))
    warnings(rows, errors_in(K.HOME / "rehearsal"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("gate", "part1", "part2", "rehearsal", "test"):
        sys.exit(__doc__)
    if what == "gate":
        t = Table(rows_in(K.HOME, K.fresh()))
        for f in ("dice", "cards"):
            print(f, t.cell(f, "exact", "S"))
        g = gate(t)
        print("gate:", g)
        note("gate", g)
    else:
        dict(part1=part1, part2=part2, rehearsal=rehearsal, test=test)[what]()
