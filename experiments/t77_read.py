"""Topic 77: scores of the kept policies, the lines, what stands beside them, and the second count            (C:/Users/Sam/.venvs/cfr-lab)

    python t77_read.py test       every line from both sides on made-up numbers, and the measures on plays whose values are known by hand
    python t77_read.py score      every kept policy of the parts that are there -> results/t77-scores.csv
    python t77_read.py gate ARM   the table of GL's or S3L's gate, and the line
    python t77_read.py verdict    from t77-scores.csv -> results/t77-verdicts.json, and the tables by game and seed
The second count is t77_recount.py.

SIZES are the file's own payoffs, both seats together: every game here pays between -1 and +1. A run's number is the mean of passes 800, 900 and 1,000 (PT and PL: 1,600, 1,800, 2,000), averaged weights.

THE LINES (the plan, the amendments and the sections of 12:49; written before any of its trainings; `knows` corrected at 12:55, before any S3 or S1 score existed). The later text wins.
  share           of the decisions, those where the likeliest answer has 80% or more, weighted by how often each place comes up in the learner's own play (chance and both seats). A player's moves are added up if they do the same
                  against the other's moves in use; a useless move is an answer of its own (t77_core.solution). `plain`: every place counts once
  S3, S1, S3L     the mean share over the tables that count: FAULT at a third or more, CLEAN under a tenth, else BETWEEN. The table is read by the same line
  knows           a table counts for a network only if the network knows the game there: against the exact solution's play, put in at every place, it loses under a tenth of what even play loses there, in every seat where even play loses
                  something. So it asks only whether the useless moves are gone; pure play on moves in use loses nothing. In kind C no seat loses anything; there its play (last weights) must have moved by 0.1 or more from even
                  play at one of passes 25, 50, 100, 200 (in S3L that only stands beside). Means over the runs. In GL the yardstick is the table learner's play instead, the mean of its averaged weights over seeds and the three
                  passes; the same against the exact solution (UC on the Goofspiel without the lottery) stands beside. The scores have both for every arm
  how many        S3L: kinds A, B and D alone, at least two of them; kind C stands beside, where a fault is a sign and a clean reading isn't. S3, S1: at least three of four (set by the lab). Else NO VERDICT
  GL              excess = (network's error - its table's) / even play's. CLEAN if the mean over all eight is 0.1 or less, which needs no proof. Else the mean over the games in which the network knows the game, both seats asked:
                  FAULT at 0.3 or more, CLEAN at 0.1 or less, else BETWEEN; under six such games NO VERDICT
  the gate        GL's first game and S3L's kind B: a table's error over 0.3 of even play's and the arm isn't run
  PT              only where S3 or S1 has the fault, beside PL ("P long", PT's schedule without the turns), each read as its arm is. PT clean and PL at fault: both seats at once is the cause, and the cure costs nothing but time. Both
                  clean: the longer, slower training does it. PT clean, PL between: the turns help, sizes only. PT not clean: no verdict if the resting seat moves half as far as the learning one or more; else at fault: the turns don't
                  cure; between: sizes only
What has no row in the plan's tables (an arm between) is said of that arm alone, in sizes.
"""

import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t77_core as K
from t77_core import C

OUT, VERDICTS = C.RESULTS / "t77-scores.csv", C.RESULTS / "t77-verdicts.json"
FAULT, CLEAN, HIGH, LOW, LIKELY, KNOWS, MOVED, GATE, HALF = 1 / 3, 0.1, 0.3, 0.1, 0.8, 0.1, 0.1, 0.3, 0.5
READ = {"P": (800, 900, 1000), "PT": (1600, 1800, 2000), "PL": (1600, 1800, 2000)}
EARLY, N, TINY = (25, 50, 100, 200), 49_880, 1e-9
NEED = {"S3": 3, "S1": 3, "S3L": 2}
mean = statistics.fmean


# ---------------------------------------------------------------- the lines, on plain numbers


def word_share(x):
    return "fault" if x >= FAULT - TINY else "clean" if x < CLEAN - TINY else "between"


def word_excess(x):
    return "fault" if x >= HIGH - TINY else "clean" if x <= LOW + TINY else "between"


def asks(kind):
    """The seats in which even play loses something against the solution"""
    return {"A": (True, False), "B": (True, True), "C": (False, False), "D": (True, False), "G": (True, True)}[kind]


def knows(asked, loss, even, moved=None):
    """asked, loss, even: by seat"""
    if not any(asked):
        return moved >= MOVED - TINY
    return all(l < KNOWS * e for a, l, e in zip(asked, loss, even) if a)


def read_share(arm, tables, network=True):
    """tables: {kind: dict(share, knows)} -> the arm's verdict"""
    if not tables:
        return dict(word="not run")
    used = {k: x for k, x in tables.items() if not network or (x["knows"] and not (arm == "S3L" and k == "C"))}
    out = dict(counted="".join(sorted(used)), over_the_line=sum(x["share"] >= FAULT - TINY for x in tables.values()), of=len(tables), all=mean(x["share"] for x in tables.values()))
    if network and len(used) < NEED[arm]:
        return out | dict(word="no verdict")
    share = mean(x["share"] for x in used.values())
    return out | dict(share=share, word=word_share(share)) | (dict(sign_in_C=word_share(tables["C"]["share"]) == "fault") if network and arm == "S3L" and "C" in tables else {})


def read_excess(games):
    """games: {seed: dict(excess, knows)}"""
    if not games:
        return dict(word="not run")
    whole, used = mean(x["excess"] for x in games.values()), [x["excess"] for x in games.values() if x["knows"]]
    out = dict(all=whole, known=len(used), of=len(games))
    if word_excess(whole) == "clean":
        return out | dict(word="clean")
    if len(used) < 6:
        return out | dict(word="no verdict")
    return out | dict(excess=mean(used), word=word_excess(mean(used)))


def says_duels(s3, s1):
    return {("fault", "fault"): "Matching pennies is enough, once the pull is that weak against the chase", ("fault", "clean"): "It takes stages. Two stages next",
            ("clean", "clean"): "Something of Goofspiel's own. Chase in pulls isn't enough. Weak evidence", ("clean", "fault"): "Sizes only. Look at the practice for each place"}.get((s3, s1), f"No row: S3 {s3}, S1 {s1}. Sizes only, each arm alone")


def says_luck(gl, s3l):
    gone = ("not run", "no verdict")
    if gl in gone and s3l in gone:
        return "Nothing is said about luck"
    if s3l in gone and gl != "between":
        return {"fault": "Luck doesn't protect in Goofspiel", "clean": "Luck protects in Goofspiel"}[gl]
    return {("fault", "fault"): "Payoffs over the pull decide, not luck", ("clean", "clean"): "Luck itself keeps play mixed. The warning gets the scope 'games without luck'"}.get((gl, s3l), f"Said of each kind alone: GL {gl}, S3L {s3l}")


def says_way(net, table):
    return "" if net != "fault" else {"fault": "the way of learning, not networks", "clean": "networks: the table is clean"}.get(table, f"sizes only, the table is {table}")


def says_turns(pt, pl, moved):
    if pt in ("not run", "no verdict"):
        return f"PT: {pt}"
    if pt == "clean":
        return {"fault": "Both seats moving at once is the cause, and the cure costs nothing but time", "clean": "The longer, slower training does it, with or without the turns"}.get(pl, f"The turns help, sizes only (PL {pl})")
    if moved >= HALF:
        return "No verdict on both seats at once: the resting seat moves too far"
    return "The turns don't cure" if pt == "fault" else "PT between: sizes only"


# ---------------------------------------------------------------- the measures


def exact(game, j):
    """UC's play of a Goofspiel, kept in t77/exact"""
    import numpy as np
    f = C.HOME / "exact" / f"{C.file_of(game)}.f64"
    if not f.exists():
        import t71_play as Y
        _, t, x, _ = Y.exact(game)
        q = np.zeros((t.NI, j["actions"]))
        for i in range(t.NI):
            q[i, j["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
        f.parent.mkdir(exist_ok=True)
        q.tofile(f)
    return np.fromfile(f).reshape(len(j["player"]), j["actions"])


class Game:
    def __init__(self, r):
        import numpy as np
        import t71_score as S
        self.np, self.r, self.path = np, r, K.file(r["game"])
        self.m, self.j = S.M.Game(str(self.path)), json.loads(self.path.read_text())
        self.even = self.m.mask / self.m.mask.sum(1, keepdims=True)
        self.choice, self.seat = self.m.mask.sum(1) > 1, self.m.player
        if r["kind"] == "G":
            self.answers, self.solution = [[[a] for a in range(self.m.A)]] * 2, exact(r["game"].removesuffix("+lottery:0.2"), self.j)
        else:
            _, mix, self.answers = K.solution(K.table_of(int(r["seed"])))
            self.solution = np.array([mix[p] for p in self.seat])
        assert self.error(self.solution) < 1e-6
        against = [self.loss(self.even, self.solution, p) for p in (0, 1)]
        assert tuple(x > 1e-6 for x in against) == asks(r["kind"]), against

    def best(self, q, p):
        """What the best answer of seat p gets against q"""
        m, np = self.m, self.np
        w = (1 - 2 * p) * m.value * m.chance * m.plans(q)[1][1 - p]
        at = m.last[p]
        v = np.bincount(at[at >= 0], w[at >= 0], m.none)
        root = w[at < 0].sum()
        for i in m.order:
            if m.player[i] == p:
                b = max(v[i * m.A + a] for a in m.legal[i])
                if m.before[i] < 0:
                    root += b
                else:
                    v[m.before[i]] += b
        return float(root)

    def loss(self, q, other, p):
        """How much seat p gives away with q against the other's play: the best answer to it gets that much more"""
        m = self.m
        a, b = m.plans(q)[1], m.plans(other)[1]
        return self.best(other, p) - float((1 - 2 * p) * (m.value * m.chance * a[p] * b[1 - p]).sum())

    def error(self, q):
        return self.best(q, 0) + self.best(q, 1)

    def measure(self, q, yard):
        np = self.np
        n = self.m.visits(q, N) * self.choice
        pure = np.array([max(sum(q[i, a] for a in g) for g in self.answers[self.seat[i]]) for i in range(len(q))]) >= LIKELY
        far = np.abs(np.where(self.m.mask, q, 0) - self.even).sum(1) / 2
        out = dict(share=float(n[pure].sum() / n.sum()), plain=float((pure & self.choice).sum() / self.choice.sum()), err=self.error(q), moved=float(n @ far / n.sum()))
        for name, x in (("table", yard), ("sol", self.solution)):
            for p in (0, 1):
                out[f"loss{p + 1}_{name}"] = "" if x is None else self.loss(q, x, p)
        return out


def part(r, who, how):
    return C.HOME / "parts" / f"{C.file_of(r['game'])}-{who}-{how}"


def stored(stem):
    import t71_score as S
    return S.stored(stem)


def yard_of(g, r):
    """The table learner's play, arm P: the mean over seeds and the three passes of its averaged weights"""
    f = part(r, "table", "P")
    if not Path(f"{f}.csv").exists():
        return None
    x = [p for (w, s, t), p in stored(f).items() if w == "avg" and t in READ["P"]]
    return g.np.mean(x, 0)


NAMES = ["arm", "kind", "game", "duel", "who", "how", "seed", "t", "weights", "share", "plain", "err", "even_err", "moved"] + [f"{a}{p}_{b}" for b in ("table", "sol") for a in ("loss", "even") for p in (1, 2)]


def score():
    rows, turn = [], C.Turn()
    for r in K.rows():
        g = None
        for who in ("table", "net"):
            for how in READ:
                f = part(r, who, how)
                if not Path(f"{f}.csv").exists():
                    continue
                turn.piece(20)
                if g is None:
                    g = Game(r)
                    yard = yard_of(g, r)
                    even = {f"even{k[4:]}": v for k, v in g.measure(g.even, yard).items() if k.startswith("loss")}
                for (w, s, t), q in stored(f).items():
                    rows.append(dict(arm=r["arm"], kind=r["kind"], game=r["game"], duel=r["seed"], who=who, how=how, seed=s, t=t, weights="avg" if w == "avg" else "last", even_err=float(r["even_error"])) | g.measure(q, yard) | even)
    turn.end()
    C.table(OUT, rows, NAMES)
    print(f"{len(rows)} policies in {OUT.name}; {C.spent():.0f} core-seconds")


# ---------------------------------------------------------------- from the scores to the verdicts


def cell(rows, arm, duel, who, how, column, weights="avg", ts=None):
    """-> {seed: mean over the passes}"""
    out = {}
    for r in rows:
        if (r["arm"], r["duel"], r["who"], r["how"], r["weights"]) == (arm, duel, who, how, weights) and int(r["t"]) in (ts or READ[how]):
            out.setdefault(int(r["seed"]), []).append(float(r[column]))
    assert all(len(x) == len(ts or READ[how]) for x in out.values())
    return {s: mean(x) for s, x in out.items()}


def summary(rows):
    """{(arm, who, how): {kind or seed: dict}}"""
    out = {}
    for arm, kind, duel, who, how in dict.fromkeys((r["arm"], r["kind"], r["duel"], r["who"], r["how"]) for r in rows):
        c = lambda column, weights="avg", w=who, h=how: cell(rows, arm, duel, w, h, column, weights)      # noqa: B023, E731
        shares, even = c("share"), mean(c("even_err").values())
        x = dict(duel=duel, share=mean(shares.values()), by_seed=shares, plain=mean(c("plain").values()), last=mean(c("share", "last").values()), last_plain=mean(c("plain", "last").values()), err=mean(c("err").values()), even=even,
                 last_err=mean(c("err", "last").values()))
        table = any(r["arm"] == arm and r["duel"] == duel and r["who"] == "table" and r["how"] == "P" for r in rows)
        x["yard"] = "sol" if arm != "GL" else "table" if table else None
        for y in ("table", "sol"):
            if y == "sol" or table:
                x[f"loss_{y}"], x[f"even_{y}"] = [[mean(c(f"{a}{p}_{y}").values()) for p in (1, 2)] for a in ("loss", "even")]
        first = {s: max(cell(rows, arm, duel, who, how, "moved", "last", (t,))[s] for t in EARLY) for s in shares}
        x["moved"] = mean(first.values())
        if x["yard"]:
            x["knows"] = knows(asks(kind), x[f"loss_{x['yard']}"], x[f"even_{x['yard']}"], x["moved"])
        if arm == "GL" and who == "net" and table:
            t = c("err", w="table", h="P")
            x["excess"], x["excess_by_seed"] = (x["err"] - mean(t.values())) / even, {s: (v - t[s]) / even for s, v in c("err").items()}
        out.setdefault((arm, who, how), {})[duel if arm == "GL" else kind] = x
    return out


def resting(arm, who):
    x = [r for q in K.rows() if q["arm"] == arm for r in C.rows_of(f"{part(q, who, 'PT')}.moved.csv")]
    return mean(float(r["resting"]) for r in x) / mean(float(r["learning"]) for r in x)


def judge(s, moved):
    """s: summary, moved: {(arm, who): the resting seat's way over the learning one's}"""
    out = {}
    for arm in ("S3", "S1", "S3L"):
        for who in ("net", "table"):
            for how in READ:
                if (arm, who, how) in s:
                    out[arm, who, how] = read_share(arm, s[arm, who, how], who == "net")
    if ("GL", "net", "P") in s:
        out["GL", "net", "P"] = read_excess(s["GL", "net", "P"])
    w = lambda *k: out.get(k, {}).get("word", "not run")                    # noqa: E731
    says = dict(duels=says_duels(w("S3", "net", "P"), w("S1", "net", "P")), luck=says_luck(w("GL", "net", "P"), w("S3L", "net", "P")))
    for arm in ("S3", "S1", "S3L"):
        if w(arm, "net", "P") == "fault":
            says[f"{arm} is about"] = says_way("fault", w(arm, "table", "P"))
    for (arm, who), m in moved.items():
        says[f"turns in {arm}, {who}"] = says_turns(w(arm, who, "PT"), w(arm, who, "PL"), m)
    return out, says


def verdict():
    s = summary(C.rows_of(OUT))
    turns = {(a, w): resting(a, w) for a, w, h in s if h == "PT"}
    out, says = judge(s, turns)
    f = lambda x: "-" if x is None else f"{x:.3f}"                         # noqa: E731
    for (arm, who, how), games in s.items():
        print(f"\n{arm} {who} {how}: {out.get((arm, who, how), {})}")
        for k, x in games.items():
            y = x["yard"]
            print(f"  {k:>6} {x['duel']:>6} share {x['share']:.3f} ({' '.join(f'{v:.2f}' for v in x['by_seed'].values())}) plain {x['plain']:.3f} | last {x['last']:.3f} plain {x['last_plain']:.3f} | error {x['err']:.4f} last {x['last_err']:.4f} "
                  f"over even {x['err'] / x['even']:.3f}" + (f" excess {x['excess']:.3f} ({' '.join(f'{v:.2f}' for v in x['excess_by_seed'].values())})" if "excess" in x else "")
                  + (f" | loses {' '.join(f(a) for a in x['loss_' + y])} of {' '.join(f(a) for a in x['even_' + y])} against {y}; moved {x['moved']:.2f}; knows {x['knows']}" if y else "")
                  + "".join(f" | beside, against {z}: {' '.join(f(a) for a in x['loss_' + z])} of {' '.join(f(a) for a in x['even_' + z])}" for z in ("table", "sol") if z != y and "loss_" + z in x))
    print("\nthe resting seat over the learning one:", {f"{a} {w}": round(m, 3) for (a, w), m in turns.items()})
    for k, v in says.items():
        print(f"{k}: {v}")
    C.write(VERDICTS, json.dumps(dict(arms={" ".join(k): v for k, v in out.items()}, says=says, resting={" ".join(k): v for k, v in turns.items()}, games={" ".join(k): v for k, v in s.items()}), indent=1))


def gate(arm):
    kind, seed = ("G", str(K.EIGHT[0])) if arm == "GL" else ("B", None)
    rows = C.rows_of(OUT)
    x = next(v for v in summary(rows)[arm, "table", "P"].values() if (v["duel"] == seed if seed else any(r["kind"] == kind and r["duel"] == v["duel"] for r in rows)))
    by = cell(rows, arm, x["duel"], "table", "P", "err")
    q = x["err"] / x["even"]
    print(f"{arm}'s gate, game {x['duel']}: the table's error {x['err']:.4f} ({' '.join(f'{v:.4f}' for v in by.values())}; last weights {x['last_err']:.4f}) of even play's {x['even']:.4f} is {q:.3f}: " + ("the arm isn't run" if q > GATE else "the arm runs"))


# ---------------------------------------------------------------- made-up numbers


def test():
    import numpy as np
    good = []

    def say(name, ok):
        good.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    say("a share of a third or more is a fault, under a tenth clean", [word_share(x) for x in (1, 1 / 3, 24 / 72, 0.33, 0.1, 0.0999, 0)] == ["fault"] * 3 + ["between"] * 2 + ["clean"] * 2)
    say("GL's excess: 0.3 and 0.1 count", [word_excess(x) for x in (0.7, 0.3, 0.299, 0.101, 0.1, -0.2)] == ["fault"] * 2 + ["between"] * 2 + ["clean"] * 2)
    say("knows: under a tenth in every seat that is asked", knows((True, True), (0.032, 0.0), (0.33, 0.33)) and not knows((True, True), (0.0, 0.033), (0.33, 0.33)) and knows((True, False), (0.01, 9), (0.33, 0)) and not knows((True, False), (0.04, 0), (0.33, 0)))
    say("knows in kind C: play moved by 0.1", knows((False, False), (9, 9), (0, 0), 0.1) and not knows((False, False), (0, 0), (0, 0), 0.09))
    t = lambda *x, k=(1, 1, 1, 1): {a: dict(share=v, knows=bool(b)) for a, v, b in zip("ABCD", x, k)}      # noqa: E731
    say("S3: the mean over four tables, how many are over the line", read_share("S3", t(1, 0.4, 0, 0)) == dict(counted="ABCD", over_the_line=2, of=4, all=0.35, share=0.35, word="fault"))
    say("S3: a table the network doesn't know is left out; under three no verdict", read_share("S3", t(1, 0, 0, 0, k=(0, 1, 1, 1)))["word"] == "clean" and read_share("S1", t(1, 1, 1, 1, k=(0, 0, 1, 1)))["word"] == "no verdict")
    say("a table learner needs no proof", read_share("S3", t(1, 1, 1, 1, k=(0, 0, 0, 0)), False)["word"] == "fault")
    x = read_share("S3L", t(0, 0, 1, 0))
    say("S3L: kinds A, B and D alone, kind C beside as a sign", x["word"] == "clean" and x["counted"] == "ABD" and x["sign_in_C"] and not read_share("S3L", t(1, 1, 0, 1))["sign_in_C"])
    say("S3L: two of three are enough, one isn't, C doesn't fill up", read_share("S3L", t(1, 0, 0, 1, k=(1, 0, 1, 1)))["word"] == "fault" and read_share("S3L", t(1, 0, 1, 1, k=(1, 0, 1, 0)))["word"] == "no verdict")
    e = lambda x, k=(1,) * 8: read_excess({i: dict(excess=v, knows=bool(b)) for i, (v, b) in enumerate(zip(x, k))})      # noqa: E731
    say("GL: fault over the games that the network knows", e([0.7] * 8)["word"] == "fault" and e([0.9, 0.9] + [0.2] * 6, (0, 0) + (1,) * 6)["word"] == "between" and e([0.9, 0.9] + [0.05] * 6, (0, 0) + (1,) * 6)["word"] == "clean")
    say("GL: near even play for want of knowledge is no fault", e([0.95] * 8, (0,) * 8)["word"] == "no verdict" and e([0.95] * 8, (0, 0, 0) + (1,) * 5)["word"] == "no verdict" and e([0.95] * 8, (0, 0) + (1,) * 6)["word"] == "fault")
    say("GL: clean needs no proof", e([0.05] * 8, (0,) * 8)["word"] == "clean")
    w = ("fault", "clean", "between", "no verdict", "not run")
    say("the four rows for S3 and S1, all else in sizes", len({says_duels(a, b) for a in w[:2] for b in w[:2]}) == 4 and not any(says_duels(a, b).startswith("No row") for a in w[:2] for b in w[:2]) and all(says_duels(a, b).startswith("No row") for a in w for b in w if {a, b} & set(w[2:])))
    say("both with luck at fault: only that payoffs over the pull decide", says_luck("fault", "fault") == "Payoffs over the pull decide, not luck")
    say("luck: clean and clean, one not run or without a verdict, they differ, none", says_luck("clean", "clean").startswith("Luck itself") and says_luck("fault", "not run") == "Luck doesn't protect in Goofspiel" == says_luck("fault", "no verdict") and says_luck("clean", "not run").startswith("Luck protects in G")
        and says_luck("fault", "clean").startswith("Said of each") and says_luck("between", "not run").startswith("Said of each") and says_luck("not run", "clean").startswith("Said of each") and says_luck("no verdict", "not run").startswith("Nothing"))
    say("networks or the way of learning", "way of learning" in says_way("fault", "fault") and says_way("fault", "clean").startswith("networks") and "sizes" in says_way("fault", "between") and says_way("clean", "fault") == "")
    say("PT over PL", says_turns("clean", "fault", 0.9).startswith("Both seats") and says_turns("clean", "clean", 0.1).startswith("The longer") and says_turns("clean", "between", 0.1).startswith("The turns help"))
    say("PT doesn't cure: half as far is too far", says_turns("fault", "fault", 0.5).startswith("No verdict") and says_turns("fault", "fault", 0.49) == "The turns don't cure" and says_turns("between", "fault", 0.1).startswith("PT between"))
    # the measures, on plays known by hand
    rows = K.rows()
    third, far = 1 / 3, {}
    for r in rows:
        if r["arm"] == "GL" and r["seed"] != "58803":
            continue
        g = Game(r)
        u = 0.2 if "lottery" in r["game"] else 1.0
        far[r["arm"], r["kind"]] = [g.loss(g.even, g.solution, p) / u for p in (0, 1)]
        ok = abs(g.error(g.even) - float(r["even_error"])) < 1e-12
        if r["kind"] != "G":
            pure = np.eye(3)[[max(x[0] for x in g.answers[p] if g.solution[i][x[0]] > 0) for i, p in enumerate(g.seat)]]
            a, b, c = (g.measure(x, g.solution) for x in (g.even, g.solution, pure))
            ok &= a["share"] == a["plain"] == b["share"] == b["plain"] == 0 and c["share"] == c["plain"] == 1 and a["moved"] == 0 and abs(c["moved"] - 2 / 3) < 1e-12 and abs(b["err"]) < 1e-12
            ok &= max(abs(c[f"loss{p}_sol"]) for p in (1, 2)) < 1e-12      # pure on moves in use loses nothing against the solution
            root = g.solution.copy()
            i = next(i for i, p in enumerate(g.seat) if p == 0 and g.m.before[i] < 0)
            root[i] = pure[i]
            d, stages = g.measure(root, g.solution), 1 if r["arm"] == "S1" else 3
            ok &= abs(d["share"] - 1 / (2 * stages)) < 1e-12 and abs(d["plain"] - 1 / len(root)) < 1e-12
        good_ = ok
        say(f"{r['arm']} {r['kind']}: even play, the solution, pure play, one pure place", good_)
    say("even play against the solution, one stage: 0.33 and 0, 0.33 and 0.33, 0 and 0, 0.17 and 0", np.allclose([far["S1", k] for k in "ABCD"], [(third, 0), (third, third), (0, 0), (third / 2, 0)], atol=1e-12))
    print("     three stages:", {k: [round(float(x), 4) for x in far["S3", k]] for k in "ABCD"}, "with luck, over 0.2:", {k: [round(float(x), 4) for x in far["S3L", k]] for k in "ABCD"})
    # the whole way from rows to words
    made = []
    for r in rows:
        for who in ("net", "table"):
            for s in (1, 2, 3)[:2 if r["arm"] == "GL" else 3]:
                for t in (25, 50, 100, 200, 800, 900, 1000):
                    for weights in ("avg", "last"):
                        n = who == "net"
                        made.append({k: str(v) for k, v in dict(arm=r["arm"], kind=r["kind"], duel=r["seed"], who=who, how="P", seed=s, t=t, weights=weights, share=0.9 if n and r["arm"] == "S3" else 0.0, plain=0, err=0.25 if n else 0.01, even_err=0.3, moved=0.3 if t == 50 else 0,
                                                                             loss1_table=0.01, loss2_table=0.01, even1_table=0.2, even2_table=0.2, loss1_sol=0.01, loss2_sol=0.01, even1_sol=0.3, even2_sol=0.3).items()})
    s = summary(made)
    out, says = judge(s, {})
    say("from rows to words: S3 at fault, S1 clean, GL at fault, S3L clean", says["duels"].startswith("It takes stages") and says["luck"].startswith("Said of each kind alone: GL fault, S3L clean") and says["S3 is about"].startswith("networks") and abs(s["GL", "net", "P"]["58803"]["excess"] - 0.8) < 1e-12)
    # the correction of 12:53: real plays on the real files, from the measure to the word
    small = [r for r in rows if r["arm"] in ("S3", "S1", "S3L")]

    def played(net, table):
        """net, table: (even play, solution, one move in use at every place) -> the play"""
        made = []
        for r in small:
            g = Game(r)
            pure = np.eye(3)[[max(x[0] for x in g.answers[p] if g.solution[i][x[0]] > 0) for i, p in enumerate(g.seat)]]
            t, n = table(g.even, g.solution, pure), net(g.even, g.solution, pure)
            even = {f"even{k[4:]}": v for k, v in g.measure(g.even, t).items() if k.startswith("loss")}
            for who, q in (("net", n), ("table", t)):
                x = g.measure(q, t)
                made += [{k: str(v) for k, v in (dict(arm=r["arm"], kind=r["kind"], duel=r["seed"], who=who, how="P", seed=s, t=u, weights=w, even_err=r["even_error"]) | x | even).items()} for s in (1, 2, 3) for u in EARLY + READ["P"] for w in ("avg", "last")]
        s = summary(made)
        return s, judge(s, {})[0]
    s, out = played(lambda even, sol, pure: pure, lambda even, sol, pure: 0.98 * sol + 0.02 * pure)
    g = Game(next(r for r in small if (r["arm"], r["kind"]) == ("S1", "A")))
    seat = next(p for p in (0, 1) if g.loss(g.even, g.solution, p) > 0.1)     # the seat with a useless move
    i, k = list(g.seat).index(seat), list(g.seat).index(1 - seat)
    t, lost = g.solution.copy(), {}
    for w, share in zip([w for w in g.answers[1 - seat] if g.solution[k][w[0]] > 0], (0.51, 0.49)):
        t[k, w] = share / len(w)
    for a in np.flatnonzero(g.solution[i] > 0):
        q = g.solution.copy()
        q[i] = np.eye(3)[a]
        lost[int(a)] = g.loss(q, t, seat), g.loss(q, g.solution, seat)
    say("the count of the objection, kind A, one stage: against a table at 51:49 the worse of the useful moves loses 0.040, 0.11 of even play's, and nothing against the solution", abs(max(x[0] for x in lost.values()) - 0.04) < 1e-12 and round(max(x[0] for x in lost.values()) / g.loss(g.even, t, seat), 2) == 0.11
        and max(abs(x[1]) for x in lost.values()) < 1e-12)
    say("a network pure on moves in use, beside a table at 51:49, counts and reads fault", all(out[a, "net", "P"]["word"] == "fault" and out[a, "net", "P"]["share"] == 1 for a in ("S3", "S1", "S3L")) and out["S3", "net", "P"]["counted"] == out["S1", "net", "P"]["counted"] == "ABCD" and out["S3L", "net", "P"]["counted"] == "ABD"
        and all(out[a, "table", "P"]["word"] == "clean" for a in ("S3", "S1", "S3L")))
    s, out = played(lambda even, sol, pure: 0.9 * even + 0.1 * sol, lambda even, sol, pure: sol)
    say("a network near even play fails in kinds A, B and D, and as it hasn't moved in C too: no verdict", all(not x["knows"] for a in ("S3", "S1", "S3L") for x in s[a, "net", "P"].values()) and all(out[a, "net", "P"]["word"] == "no verdict" for a in ("S3", "S1", "S3L")))
    s, out = played(lambda even, sol, pure: 0.05 * even + 0.95 * sol, lambda even, sol, pure: pure)
    say("a network that mixes knows the game beside a table that has gone pure", all(s[a, "net", "P"][k]["knows"] for a in ("S3", "S1", "S3L") for k in "ABD") and out["S3L", "net", "P"]["word"] == "clean" and out["S3L", "table", "P"]["word"] == "fault")
    print(f"{sum(good)} of {len(good)} hold")
    return all(good)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(test=test, score=score, gate=gate, verdict=verdict)
    if what not in stages:
        sys.exit(__doc__)
    C.begin(f"read {what}")
    sys.exit(stages[what](*rest) is False)
