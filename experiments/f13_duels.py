"""Follow-up F13 of batch 10: "shorter" and "seen less" on ten duels in which something is hidden             (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan: research_topics_10/follow-ups.md in claude-scratch (F13, amendment 4). Cuts, translation, scoring and lines are topic 75's, by its own code: t75_core.py, t75_runs.py, t75_shorter.py.

    python experiments/f13_duels.py test           the verdict's code on topic 75's tables and on made-up numbers
    python experiments/f13_duels.py draw           -> results/f13-games.csv: every candidate and why it was passed over; types1 and types2 are there before anything is solved
    python experiments/f13_duels.py shorter        the halves by both rules, then UC on the full duels, then the "shorter" rows
    python experiments/f13_duels.py less           "seen less" by UC and half prediction
    python experiments/f13_duels.py control        the two games in which one player only sees less
    python experiments/f13_duels.py tables         results/f13-cuts.csv with what is there, the check against the lab's Evaluator, the verdict
    python experiments/f13_duels.py verdict | spent

DUELS. `duel:seed=S:stages=4:see=1` as in topic 75, S from 10,000 to 99,999 by random.Random("f13 duel"), 5,000 to 200,000 nodes, the first ten that are new by name, by tree and by plain CFR's last error, have two or more types on
a side (the rules give both sides the same number) and are unsettled. PASSED OVER, in this order: name, not built, size, one type, choice, tree, settled, twin.
f13-cuts.csv has the columns of t75-cuts.csv and t75-shorter.csv, a row for each kind, duel and rule; `error` and `cut_error` are the same number. What doesn't apply to a kind is empty.
LINES. The median over the duels at 1e-9 of the error over even play's: at most 0.1 keeps, 0.33 or more loses. "Sizes only" if the two rules' medians lie on different sides of a line, or if leaving out the duels that miss 1e-9 decides
the word. P (control over cut) as in topic 75.
BAND, beside: the geometric mean over all ten with a t-based 90% band on the logs. A share under 0.001 counts as 0.001, or one duel that loses nothing would make the band (set before the draw).
BUDGET. 0.35 core-hours (the analysis session's word, 2026-12-26). The control comes last; what of it doesn't fit is left out.
"""

import json
import math
import random
import statistics
import sys

sys.dont_write_bytecode = True
import t75_core as K
import t75_runs as R
import t75_shorter as S
from t75_core import C

import numpy as np
import pandas as pd
from scipy import stats

C.BUDGET["f13"] = 0.35 * 3600                                               # core-seconds
C.use("f13")
GAMES, CUTS = C.RESULTS / "f13-games.csv", C.RESULTS / "f13-cuts.csv"
WANTED, LEAST = 10, 0.001
COLUMNS = ("kind family game types1 types2 rule cut_error error even_error full_error control_error passes reached moved control_reached own_error moved_first moved_second error_first_fixed error_second_fixed settled").split()


def draw():
    if GAMES.exists():
        return show()
    have, twins, names = R.known()                                          # leaves out topic 75's own tables, so they are added here
    d = pd.read_csv(R.CHOSEN, dtype=str, keep_default_na=False)
    names |= set(d.game)
    for r in d.itertuples():
        if r.tree:
            have.setdefault(r.tree, r.game)
        if r.cfr_last:
            twins[int(r.nodes), float(r.cfr_last)] = r.game
    off, rnd, rows, got = R.taken(names), random.Random("f13 duel"), [], 0
    for i in range(1000):
        seed = rnd.randint(10000, 99999)
        n = f"duel:seed={seed}:stages=4:see=1"
        row = dict(where=f"draw {i + 1}", seed=seed, game=n, types1=0, types2=0, nodes=0, places=0, range=0.0, tree="", dropped="", passes=0, cfr_last="")
        if n in names or n in C.HELD or seed in off or any(r["seed"] == seed for r in rows):
            row["dropped"] = "name"
        else:
            with C.lock(20):
                h, nodes, places, span, choice = R.look(n)
                row |= dict(nodes=nodes, places=places, range=span, tree=h if nodes else "")
                row["dropped"] = f"not built: {h}" if not nodes else "size" if not 5000 <= nodes <= 200_000 else ""
                if not row["dropped"]:
                    row["types1"], row["types2"] = types(n)
                    row["dropped"] = "one type" if max(row["types1"], row["types2"]) < 2 else "choice" if not choice else f"tree of {have[h]}" if h in have else ""
                if nodes:
                    have.setdefault(h, n)
                if not row["dropped"]:
                    row["passes"], x = R.plain_cfr(n, span, nodes)
                    row["cfr_last"] = x
                    same = [g for (k, y), g in twins.items() if k == nodes and math.isclose(x, y, rel_tol=1e-6)] if x > R.SETTLED else []
                    row["dropped"] = "settled" if not x > R.SETTLED else f"twin of {same[0]}" if same else ""
                    twins[nodes, x] = n
        rows.append(row)
        got += not row["dropped"]
        if row["dropped"] not in ("size", "name"):
            print(f"  {row['where']} {n}: {row['dropped'] or 'counts'}, {row['nodes']} nodes, {row['types1']} and {row['types2']} types", flush=True)
        if got == WANTED:
            break
    C.table(GAMES, rows)
    show()


def types(name):
    """Types of each side that a place in the lab's own list of states has"""
    t = K.export(name, C.HOME / "trees" / K.safe(name) / "full.tree")
    keys = K.places(name, t)
    out = [len({k[1] for k in keys if k[0] == p}) for p in (0, 1)]
    assert out[0] * out[1] == t.edges[0]                                    # chance deals the pairs of types first
    return out


def chosen():
    d = pd.read_csv(GAMES, keep_default_na=False)
    d = d[d.dropped == ""].reset_index(drop=True)
    assert len(d) == WANTED and (d[["types1", "types2"]].max(axis=1) >= 2).all()
    return d


def show():
    d = pd.read_csv(GAMES, keep_default_na=False)
    print(d.dropped.str.replace(r"^(tree|twin|not built).*", r"\1", regex=True).value_counts().to_dict())
    print(chosen()[["where", "game", "types1", "types2", "nodes", "places", "cfr_last"]].to_string(index=False))


def there(name, version, rule):
    return (C.HOME / "answers" / K.safe(name) / f"{version}-{rule}.json").exists()


def solve(pairs):
    d = chosen().sort_values("nodes")

    def do(j):
        if j[1] != "full":
            K.Game(j[0])                                                    # writes the version's tree
        R.one(*j[:3])
    C.turns([(n, v, r, k) for v, r in pairs for n, k in zip(d.game, d.nodes) if not there(n, v, r)], do, lambda j: R.longest(j[3]))


def control():
    """Both games of a duel together, so that what is left out for lack of budget is whole duels"""
    d = chosen().sort_values("nodes")
    for n, k in zip(d.game, d.nodes):
        todo = [v for v in ("less-1", "less-2") if not there(n, v, "UC")]
        if todo and C.spent() + 1.3 * len(todo) * R.longest(k) * 0.55 + 30 > C.MOST:      # 0.55: what an answer took in topic 75 at most, over `longest`; 30 for the tables
            print(f"  {n}: left out, {C.spent():.0f} of {C.MOST:.0f} core-seconds are used")
            continue
        for v in todo:
            with C.lock(R.longest(k) * 0.55):
                K.Game(n)
                R.one(n, v, "UC")


def shorter():
    d = chosen().sort_values("nodes")
    C.turns([n for n in d.game if not there(n, "first-of-half", "half")], lambda n: [S.Halves(n).answer(r) for r in K.RULES], 10)
    solve([("full", "UC")])
    C.turns([n for n in d.game if not (C.HOME / "answers" / K.safe(n) / "shorter.json").exists()], S.do, 10)


def tables():
    rows, d = [], chosen()
    with C.lock(20):
        for g in d.itertuples():
            f, n = C.HOME / "answers" / K.safe(g.game), g.game
            head = dict(family="duel", game=n, types1=g.types1, types2=g.types2)
            if not there(n, "full", "UC"):
                continue
            for r in json.loads((f / "shorter.json").read_text()) if (f / "shorter.json").exists() else ():
                rows.append(dict(kind="shorter", cut_error=r["error"], full_error=json.loads((f / "full-UC.json").read_text())["nash_conv"]) | head | r)
            if not all(there(n, "less", r) for r in K.RULES):
                continue
            q = K.Game(n)
            q.write_places()
            R.settled(q)
            even, full = q.full.error(q.full.even()), q.full.error(q.play("full", "UC"))
            held = {}
            if there(n, "less-1", "UC") and there(n, "less-2", "UC"):
                one, two = R.row_of(q, "less-1", "UC"), R.row_of(q, "less-2", "UC")
                held = dict(control_error=two["value"] - one["value"], control_reached=int(one["reached"] and two["reached"]))
            for rule in K.RULES:
                x, r = q.play("less", rule), R.row_of(q, "less", rule)
                out = C.HOME / "translated" / K.safe(n) / f"less-{rule}.f64"
                out.parent.mkdir(parents=True, exist_ok=True)
                x.astype("<f8").tofile(out)
                e = q.full.error(x)
                rows.append(dict(kind="less", rule=rule, cut_error=e, error=e, even_error=even, full_error=full, passes=r["iterations"], reached=r["reached"], moved=R.moved(q, x), own_error=r["nash_conv"],
                                 settled=int(json.loads(q.answer("less", "settled").with_suffix(".json").read_text())["cfr_last"] <= R.SETTLED)) | held | head)
        rows.sort(key=lambda r: r["kind"], reverse=True)
        C.table(CUTS, rows, COLUMNS)
        check(rows)
    verdict(pd.read_csv(CUTS))


def check(rows):
    """Every error of the table against the lab's Evaluator"""
    want, pairs = [], []
    for r in rows:
        for what, k in (("", "cut_error"), ("-first-fixed", "error_first_fixed"), ("-second-fixed", "error_second_fixed")):
            if k in r:
                want.append(r[k])
                pairs.append((C.HOME / "trees" / K.safe(r["game"]) / "full.tree", C.HOME / "translated" / K.safe(r["game"]) / f"{r['kind']}-{r['rule']}{what}.f64"))
    C.write(C.HOME / "score.txt", "".join(f"{a.as_posix()}\t{b.as_posix()}\n" for a, b in pairs))
    got = [float(x["nash_conv"]) for x in K.rows_text(C.program("score", C.HOME / "score.txt", exe=K.SOLVER))]
    print(f"{len(want)} errors, largest difference to the lab's Evaluator {max(abs(a - b) for a, b in zip(got, want, strict=True)):.1e}")


# ---------------------------------------------------------------- the lines


def band(share):
    """Geometric mean and its t-based 90% band on the logs"""
    x = np.log(np.maximum(np.asarray(share, float), LEAST))
    m, w = x.mean(), stats.t.ppf(.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.nan
    return math.exp(m), math.exp(m - w), math.exp(m + w)


def word(d):
    """One kind's rows -> (what the lines say, the four medians: UC and half at 1e-9, then all)"""
    m = []
    for x in (d[d.reached == 1], d):
        for r in K.RULES:
            y = x[x.rule == r].share
            m.append(statistics.median(y) if len(y) else math.nan)
    s = [R.side(x, R.KEEPS, R.LOSES) if x == x else None for x in m]
    said = {"low": "keeps the answer", "high": "loses it", "between": "between the lines, sizes only"}
    if s[0] is None:
        return "sizes only (UC reached 1e-9 nowhere)", m
    if len(set(s) - {None}) > 1:
        return f"sizes only (by the letter UC alone: {said[s[0]]}; the medians lie on different sides of a line)", m
    return said[s[0]], m


def verdict(d):
    d = d.assign(share=d.cut_error / d.even_error)
    out = {}
    for kind in ("shorter", "less"):
        x = d[d.kind == kind]
        if not len(x):
            continue
        says, m = word(x)
        u, h = (x[x.rule == r].set_index("game") for r in K.RULES)
        out[kind] = says
        print(f"\n{kind}: {says}\n  medians at 1e-9: UC {m[0]:.3f} ({(u.reached == 1).sum()} duels), half {m[1]:.3f} ({(h.reached == 1).sum()}); all {len(u)}: UC {m[2]:.3f}, half {m[3]:.3f}")
        for r, y in (("UC", u), ("half", h)):
            print(f"  {r}: geometric mean {'%.3f, band %.3f to %.3f' % band(y.share)}, from {y.share.min():.3f} to {y.share.max():.3f}; as bad as even play (0.8 or more) in {(y.share >= .8).sum()}")
        a = np.maximum(h.share / u.share, u.share / h.share)
        print(f"  the two answers' errors, larger over smaller: median {a.median():.2f}, over 1.5 in {(a > 1.5).sum()}")
        t = pd.DataFrame({"types": u.types1.astype(str) + "/" + u.types2.astype(str), "even": u.even_error, "UC": u.share, "half": h.share, "reached": u.reached.astype(str) + "/" + h.reached.astype(str)})
        if kind == "shorter":
            t["moved 1"], t["moved 2"] = u.moved_first, u.moved_second
            t["1 fixed"], t["2 fixed"] = u.error_first_fixed / u.even_error, u.error_second_fixed / u.even_error
            print("  medians, UC, all:", ", ".join(f"{c} {t[c].median():.3f}" for c in ("moved 1", "moved 2", "1 fixed", "2 fixed")))
        else:
            t["moved"] = u.moved
            if u.control_error.notna().any():
                t["control"], t["P"] = u.control_error / u.even_error, u.control_error / u.cut_error
                c = u[(u.reached == 1) & (u.control_reached == 1) & (u.share >= R.FLOOR)]
                p = statistics.median(c.control_error / c.cut_error) if len(c) >= R.FEWEST else math.nan
                print("  P, control over cut:", f"median {p:.2f} in {len(c)} duels: " + {"low": "cut yourself, not the other", "high": "the cut itself does the harm", "between": "between the lines"}[R.side(p, R.SAVED, R.HARM)] if p == p else f"says nothing, only {len(c)} duels count",
                      f"; all over the floor {t.P[u.share >= R.FLOOR].median():.2f}")
        print(t.rename(index=lambda n: n.split(":")[1]).to_string(float_format=lambda v: f"{v:.3f}"))
    return out


def test():
    """Topic 75's tables give topic 75's numbers; made-up ones give each word"""
    a, b, c = pd.read_csv(R.GAMES), pd.read_csv(R.CUTS), pd.read_csv(S.TABLE)
    less = b[b.family == "duel"].merge(a[["kind", "game", "even_error"]], on=["kind", "game"])
    d = pd.concat([c.assign(kind="shorter", cut_error=c.error), less], ignore_index=True).assign(types1=0, types2=0)
    says = verdict(d)
    assert says == dict(shorter="keeps the answer", less="sizes only (by the letter UC alone: keeps the answer; the medians lie on different sides of a line)"), says
    m = word(d.assign(share=d.cut_error / d.even_error).query("kind == 'shorter'"))[1]
    assert [round(x, 3) for x in m] == [0.023, 0.0, 0.082, 0.082], m

    def made(uc, half, reached_uc=1, reached_half=1):
        rows = []
        for rule, them, ok in (("UC", uc, reached_uc), ("half", half, reached_half)):
            rows += [dict(rule=rule, share=s, reached=q) for s, q in zip(them, ok if isinstance(ok, list) else [ok] * len(them), strict=True)]
        return pd.DataFrame(rows)
    assert word(made([.05, .1, .4], [.01, .1, .9]))[0] == "keeps the answer"
    assert word(made([.05, .33, .4], [.01, .5, .9]))[0] == "loses it"
    assert word(made([.05, .2, .4], [.01, .3, .9]))[0] == "between the lines, sizes only"
    assert word(made([.05, .1, .4], [.01, .11, .9]))[0].startswith("sizes only (by the letter")
    assert word(made([.05, .05, .4, .4, .4], [.05] * 5, [1, 1, 0, 0, 0]))[0].startswith("sizes only (by the letter UC alone: keeps")
    assert word(made([.05, .1], [.1, .1], 0))[0].startswith("sizes only (UC reached")
    g = band([.1, .1, .4, .4])                                              # by hand: mean log = log 0.2, s = 2 log 2 / sqrt 3, over sqrt 4; t(3, .95) = 2.353363
    assert abs(g[0] - .2) < 1e-12 and abs(math.log(g[2] / g[0]) - 2.353363 * math.log(2) / math.sqrt(3)) < 1e-6 and abs(g[0] / g[1] - g[2] / g[0]) < 1e-9
    print("\nthe verdict's code holds")


if __name__ == "__main__":
    stages = dict(test=test, draw=draw, shorter=shorter, less=lambda: solve([("less", "UC"), ("less", "half")]), control=control, tables=tables)
    if sys.argv[1:] == ["spent"]:
        sys.exit(print(f"{C.spent():.0f} of {C.MOST:.0f} core-seconds"))
    if sys.argv[1:] == ["verdict"]:
        sys.exit(print(verdict(pd.read_csv(CUTS))))
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(sys.argv[1])
    stages[sys.argv[1]]()
