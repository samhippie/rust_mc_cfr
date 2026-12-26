"""Follow-up F10 of batch 10: which parts of the recommended sampled call earn their place?                 (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan: research_topics_10/follow-ups.md in claude-scratch (F10, amendments 5 to 10 and "all four"). Not to be mixed up with experiment F10 of 2026-12-21 (the other f10_*.py, results/f10-*.md and .csv.gz, and the folder f10 on F:). This
one's files are results/f10-games.csv, f10-runs.csv, f10-verdicts.json and F:/claude-hdd-scratch/rust_mc_cfr-lab/b10-f10 (HOME).

    python experiments/f10_call.py test            the verdict's code on made-up numbers and the program on used games -> HOME/TESTED
    python experiments/f10_call.py time            every arm on used games -> the price of a set
    python experiments/f10_call.py games [2]       -> results/f10-games.csv: every candidate of the first (second) set and what became of it
    python experiments/f10_call.py run [2]         what is missing -> results/f10-runs.csv, the verdict. The second set only with candidates of the first
    python experiments/f10_call.py verdict | spent

PROGRAM. Topic 35's pinned lab-2982ba6+t35.exe, only called; it knows every option.
THE CALL: `dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10`. ARMS: the call with one thing changed (`hold1-predict`, the baseline as published, stands beside and has no line).
GAMES. A set has eight each of five families, new by name, by tree and, if unsettled, by plain CFR's last error, 1,000 to 60,000 nodes but for the chains, both players with a choice:
    duel      `duel:seed=S` with two or more types; signal `signal:seed=S`; S from 10,000 to 99,999
    leduc     topic 25's generator, its seeds from 10,000 to 99,999
    chain     topic 44's games, draws from 1,000 to 9,999, with 2, 4, 6, 8, 9, 2, ... stages (topic 70's part A)
    bids      Goofspiel or dice by a coin, topic 25's generator, its seeds from 10,000 to 99,999
  Each by random.Random("f10 FAMILY"), the second set's by random.Random("f10 second FAMILY").
  SETTLED: plain CFR's last strategy after 5,000 full passes (300 over 60,000 nodes, 100 over a million: weaker) is at most 1e-12 of the payoff range.
  Amendment 8: the first eight in the order of the draw. If fewer than six of them are unsettled, the last settled ones give way to the next unsettled ones.
RUNS. Seeds 1 and 2, read at the first traversal at or past 10^6 and 10^7 nodes. `ticks`: whole iterations of the discount clock, steps / (2 x batch), as a step is one player's traversal.
ERROR of a game: the mean of the two seeds' logs, each error over the range and at least 1e-12. RATIO: the geometric mean over the games; BAND: t-based, 90%, on the logs.
LINES, at 10^7 nodes, averaged strategy, unsettled games (amendment 7): 1.25 or more with a band above 1: the part earns its place. Band inside 0.9 to 1.1: it does nothing here. 0.8 or less with a band below 1: the change is better.
  Else size only. The opponent's even draws: `each` over the call; chance's: `es` over `each` (amendment 6).
CANDIDATES. Changes with a line, at most 0.8 over the FULL call with a band below 1, and under 1.25 on the settled games. The best one, and the best one that changes another part; two of the same part can't be combined, so the second of
  a part is only named. Second set: the call, the candidates, their combination (if a pause doesn't divide a batch there is none), and with a clock among them the three discounts at that clock, over the call at that clock (amendment 9).
  A candidate counts if it meets the same three conditions there.
BESIDE, added after timing on used games and before any fresh run: at 10^7 nodes the call's clock ticks from 2 times (chains of nine stages) to 400 (of two), not about 7. So each comparison is also given apart for the unsettled games on
  which the call ticked under 20 times and for the others. No line hangs on it.
"""

import json
import math
import random
import re
import sys

sys.dont_write_bytecode = True
import t70_core as T
import t75_core as K
import t75_runs as R
from t75_core import C

import numpy as np
import pandas as pd
from scipy import stats

C.BUDGET["b10-f10"] = 0.3 * 3600                                            # core-seconds; 0.25 core-hours are planned
C.use("b10-f10")
GAMES, RUNS, VERDICTS = C.RESULTS / "f10-games.csv", C.RESULTS / "f10-runs.csv", C.RESULTS / "f10-verdicts.json"
FAMILIES, EACH, LEAST, STAGES = ("duel", "leduc", "chain", "signal", "bids"), 8, 6, (2, 4, 6, 8, 9)
BUDGETS, SEEDS, FLOOR = (10**6, 10**7), (1, 2), 1e-12
EARNS, NOTHING, BETTER, FEW = 1.25, (0.9, 1.1), 0.8, 20
FULL = dict(rule="dcfr:2:0.5:1", est="es+even:opp", base="predict", batch=1000, hold=10)
CHANGES = {"full": {}, "batch100": dict(batch=100), "batch10": dict(batch=10), "cfr": dict(rule="cfr"), "dcfr": dict(rule="dcfr"), "linear": dict(rule="linear"), "each": dict(est="es+even:each"), "es": dict(est="es"),
           "hold1": dict(hold=1, base="learned:1"), "hold50": dict(hold=50, base="learned:1"), "hold1-predict": dict(hold=1), "none": dict(base=""), "learned0.5": dict(base="learned:0.5"), "mean": dict(base="mean")}
PART = dict(batch100="clock", batch10="clock", cfr="discounts", dcfr="discounts", linear="discounts", each="even draws", es="even draws", hold1="pause", hold50="pause", none="baseline", mean="baseline") | {"learned0.5": "baseline"}
OVER = {"es": "each"}                                                       # the others over the call
DISCOUNTS = ("cfr", "dcfr", "linear")
BIG = re.compile(r"goofspiel:[5-9]|ranks=(9|1\d)|dice=[2-9]-[2-9]|dice=1-[3-9]|sides=[6-9]")      # used games far over our size: not hashed


def options(change):
    a = FULL | change
    return ["--algos", a["rule"], "--est", a["est"] + ("/" + a["base"] if a["base"] else ""), "--batch", str(a["batch"]) + (f"/hold:{a['hold']}" if a["hold"] > 1 else "")]


def scoring(nodes):
    return "plain" if nodes > 100_000 else "precise"                        # as in topic 70


# ---------------------------------------------------------------- games


def look(name):
    """tree's hash, nodes, places, range, whether both players have a choice, the root's edges; or the error. `name`: as the program takes it"""
    f = C.HOME / "look.tree"
    if name.startswith("file:"):
        f = C.Path(name[5:])
    else:
        try:
            C.program("export", name, f)
        except SystemExit as e:
            return repr(e)[-150:], 0, 0, 0.0, False, 0
    rec, _, _, owner = K.read_tree(f)
    v = rec["v"][rec["k"] == 0]
    out = K.tree_hash(f), len(rec), len(owner), float(v.max() - v.min()), all(((rec["k"] == k) & (rec["e"] > 1)).any() for k in (2, 3)), int(rec["e"][0])
    if not name.startswith("file:"):
        f.unlink()
    return out


class Own(random.Random):                                                   # topic 25's generator asks for seeds with randint(1000, 9999); ours lie above
    def randint(self, a, b):
        assert (a, b) == (1000, 9999)
        return super().randint(10000, 99999)


def candidates(family, label):
    """The names in order"""
    import t25_curve
    r = (Own if family in ("leduc", "bids") else random.Random)(f"{label} {family}")
    for i in range(3000):
        if family in ("duel", "signal"):
            yield f"{family}:seed={r.randint(10000, 99999)}"
        elif family == "chain":
            yield f"chain-{r.randint(1000, 9999)}-{STAGES[i % len(STAGES)]}"
        else:
            yield t25_curve.draw("leduc" if family == "leduc" else r.choice(["goofspiel", "liars-dice"]), r)


def program_name(n):
    if not n.startswith("chain-"):
        return n
    _, draw, stages = n.split("-")
    return T.chain(int(draw), int(stages), C.HOME / "trees")


def known():
    """As t75_runs.known, with topic 75's own list and the used Leduc, Goofspiel and dice games that have no hash yet"""
    have, twins, names = R.known()
    d = pd.read_csv(R.CHOSEN, dtype=str, keep_default_na=False)
    names |= set(d.game)
    for r in d.itertuples():
        if r.tree:
            have.setdefault(r.tree, r.game)
        if r.cfr_last:
            twins[int(r.nodes), float(r.cfr_last)] = r.game
    looked = {g for p in C.DATA.glob("*/used-trees.csv") for g in pd.read_csv(p).game} | set(have.values())
    file = C.HOME / "used-more.csv"
    old = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in names if re.match(r"(leduc|goofspiel|liars-dice)\b", n) and n not in looked | set(old.game) and n not in C.HELD and not BIG.search(n))
    print(f"{len(todo)} more used games to hash", flush=True)
    new = []
    C.turns(todo, lambda n: new.append(dict(zip(("game", "nodes", "tree"), (n, *look(n)[:2][::-1])))), 2)
    d = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    C.table(file, d.to_dict("records"), ["game", "nodes", "tree"])
    return have | {t: g for g, n, t in d.itertuples(index=False) if n > 0}, twins, names


def used_seeds(names, family):
    """Seeds and draws that are used or spoken for"""
    if family == "duel":
        return R.taken(names)
    if family == "chain":                                                   # all used draws lie below 1,000 (wiki, used games); ours above
        return {int(m[1]) for n in names if (m := re.search(r"chain-(\d+)-", n))}
    if family != "signal":
        return set()
    out = {int(m[1]) for n in names if (m := re.match(r"signal:seed=(\d+)", n))}
    for t, only in (("t51", None), ("t52", "signal"), ("t53", None)):       # these lists are spoken for as a whole
        d = pd.read_csv(C.RESULTS / f"{t}-seeds.csv")
        out |= set(d.seed if only is None else d[d.kind == only].seed)
    page = "".join(open(f"C:/Users/Sam/repos/claude-scratch/wiki/games/{f}.md", encoding="utf-8").read() for f in ("used-games", "used-games-history"))
    return out | {int(x) for x in re.findall(r"\b\d{4,5}\b", page)} | {int(re.search(r"seed=(\d+)", h)[1]) for h in C.HELD if h.startswith("signal")}


def seed_of(name):
    m = re.match(r"(?:duel|signal):seed=(\d+)$", name) or re.match(r"chain-(\d+)-", name)
    return int(m[1]) if m else None


def passes(nodes):
    return 5000 if nodes <= 60_000 else 300 if nodes <= 1_000_000 else 100


def pick(flags):
    """Amendment 8. flags: one a fitting candidate, in order, 1 if settled -> the numbers of those that count, or None if more have to be drawn"""
    if len(flags) < EACH:
        return None
    first, late = list(range(EACH)), [i for i in range(EACH, len(flags)) if not flags[i]]
    short = LEAST - sum(not flags[i] for i in first)
    if short <= 0:
        return first
    if len(late) < short:
        return None
    out = [i for i in first if flags[i]][-short:]
    return sorted(set(first) - set(out) | set(late[:short]))


def games(which):
    label = {1: "f10", 2: "f10 second"}[which]
    d = pd.read_csv(GAMES, keep_default_na=False) if GAMES.exists() else None
    if d is not None and (d.set == which).any():
        return show_games()
    have, twins, names = known()                                            # the first set's list is one of the tables read there
    rows = [] if d is None else d.to_dict("records")
    for family in FAMILIES:
        off, them, fit = used_seeds(names, family), candidates(family, label), []
        while pick([r["settled"] for r in fit]) is None:
            n = next(them)
            r = dict(set=which, family=family, game=n, nodes=0, places=0, range=0.0, types="", tree="", dropped="", passes=0, cfr_last="", settled="", counts=0)
            if n in names or n in C.HELD or seed_of(n) in off:
                r["dropped"] = "name"
            else:
                names.add(n)
                with C.lock(30):
                    p = program_name(n)
                    h, nodes, places, span, choice, root = look(p)
                    r |= dict(nodes=nodes, places=places, range=span, tree=h if nodes else "")
                    if family == "duel" and nodes:                          # chance deals the pairs of types first
                        r["types"] = math.isqrt(root)
                        assert r["types"] ** 2 == root
                    r["dropped"] = (f"not built: {h}" if not nodes else "size" if family != "chain" and not 1000 <= nodes <= 60_000 else "one type" if r["types"] == 1 else "choice" if not choice
                                    else f"tree of {have[h]}" if h in have else "")
                    if nodes:
                        have.setdefault(h, n)
                    if not r["dropped"]:
                        r["passes"] = k = passes(nodes)
                        x = float(K.rows_text(C.program("run", "--games", p, "--algos", "cfr", "--est", "full", "--steps", k, "--first", k, "--points", 1, "--jobs", 1, "--nc", scoring(nodes)))[-1]["nash_conv_last"]) / span
                        r["cfr_last"], r["settled"] = x, int(x <= R.SETTLED)
                        same = [g for (a, y), g in twins.items() if a == nodes and math.isclose(x, y, rel_tol=1e-6)] if x > R.SETTLED else []
                        r["dropped"] = f"twin of {same[0]}" if same else ""
                        twins[nodes, x] = n
            rows.append(r)
            if not r["dropped"]:
                fit.append(r)
        for i in pick([r["settled"] for r in fit]):
            fit[i]["counts"] = 1
        print(f"  set {which}, {family}: {len(fit)} fitting ones, {sum(r['counts'] and not r['settled'] for r in fit)} unsettled among the eight; {C.spent():.0f} core-seconds noted", flush=True)
    C.table(GAMES, rows)
    show_games()


def fresh(which):
    d = pd.read_csv(GAMES, keep_default_na=False)
    d = d[(d.set == which) & (d.counts == 1)].astype(dict(nodes=int, settled=int, range=float)).reset_index(drop=True)
    n = d.groupby("family").settled.agg(["size", "sum"])
    assert (n["size"] == EACH).all() and len(n) == len(FAMILIES) and (n["size"] - n["sum"] >= LEAST).all() and d.game.is_unique and (d.dropped == "").all()
    return d


def show_games():
    d = pd.read_csv(GAMES, keep_default_na=False)
    for w, x in d.groupby("set"):
        why = x.dropped.str.replace(r"^(tree|twin|not built).*", r"\1", regex=True).replace("", "fits")
        print(f"set {w}:", {k: v.value_counts().to_dict() for k, v in why.groupby(x.family, sort=False)})
        print(fresh(w)[["family", "game", "nodes", "places", "types", "settled", "cfr_last"]].to_string(index=False))


# ---------------------------------------------------------------- runs


def go(game, nodes, arm, change, folder, seeds="1-2", at=BUDGETS):
    """One arm on one game -> the program's rows"""
    f = folder / f"{arm}.csv"
    if not f.exists():
        at = sorted(at)
        C.write(f, C.program("run", "--games", program_name(game), *options(change), "--seeds", seeds, "--touches", at[-1], "--first", at[-1], "--points", 1, *(["--at", ",".join(map(str, at[:-1]))] if at[:-1] else []), "--jobs", 1,
                             "--nc", scoring(nodes)))
    return K.rows_text(f.read_text(encoding="utf-8"))


def read(rows, change, at=BUDGETS):
    """The first reading at or past each budget for each seed. The program's own names of rule, estimator and clock must be what was asked for"""
    a, out = FULL | change, []
    want = dict(zip(("--algos", "--est", "--batch"), options(change)[1::2]))
    for seed in sorted({int(r["seed"]) for r in rows}):
        own = sorted((r for r in rows if int(r["seed"]) == seed), key=lambda r: int(r["touches"]))
        for b in at:
            r = next(r for r in own if int(r["touches"]) >= b)
            assert (r["rule"], r["estimator"], r["batch"]) == (want["--algos"], want["--est"], want["--batch"]), (r, want)
            out.append(dict(rule=a["rule"], est=want["--est"], batch=want["--batch"], seed=seed, budget=b, steps=int(r["steps"]), touches=int(r["touches"]), ticks=int(r["steps"]) // (2 * a["batch"]),
                            holds=int(r["steps"]) // (2 * a["hold"]), nash_conv=float(r["nash_conv"]), nash_conv_last=float(r["nash_conv_last"]), seconds=float(r["seconds"])))
    return out


def arms(which):
    """{arm: what is changed} of a set"""
    if which == 1:
        return CHANGES
    chosen = json.loads(VERDICTS.read_text(encoding="utf-8"))["first"]["candidates"]["chosen"]
    if not chosen:
        sys.exit("no candidate, so no second set")
    return second_arms(chosen)


def second_arms(chosen):
    out = {"full": {}} | {a: CHANGES[a] for a in chosen}
    if len(chosen) == 2:
        both = CHANGES[chosen[0]] | CHANGES[chosen[1]]
        a = FULL | both
        if a["batch"] % a["hold"] == 0:
            out["+".join(chosen)] = both
    for a in chosen:
        if PART[a] == "clock":
            out |= {f"{a}+{r}": CHANGES[a] | CHANGES[r] for r in DISCOUNTS}
    return out


def run(which):
    if not (C.HOME / "TESTED").exists():
        sys.exit("the tests haven't passed, so no fresh game is touched")
    d, them = fresh(which), arms(which)

    def folder(n):
        return C.HOME / f"runs{which}" / K.safe(n)
    jobs = [(r.game, r.nodes, a, c) for r in d.itertuples() for a, c in them.items() if not (folder(r.game) / f"{a}.csv").exists()]
    C.turns(jobs, lambda j: go(*j, folder(j[0])), 3)
    rows = [dict(set=which, family=r.family, game=r.game, nodes=r.nodes, range=r.range, settled=r.settled, arm=a) | x for r in d.itertuples() for a, c in them.items() for x in read(go(r.game, r.nodes, a, c, folder(r.game)), c)]
    if RUNS.exists():
        old = pd.read_csv(RUNS, keep_default_na=False)
        rows += old[old.set != which].to_dict("records")
    C.table(RUNS, sorted(rows, key=lambda r: r["set"]))
    verdict()


# ---------------------------------------------------------------- the lines


def logs(d, what="average"):
    """Runs of one budget -> log error by game x arm, the mean of the seeds"""
    x = d.nash_conv if what == "average" else d.nash_conv_last if what == "last" else np.minimum(d.nash_conv, d.nash_conv_last)
    assert not d.duplicated(["game", "arm", "seed"]).any()
    y = np.log(np.maximum(x / d.range, FLOOR)).groupby([d.game, d.arm]).agg(["mean", "size"])
    assert (y["size"] == len(SEEDS)).all()
    return y["mean"].unstack("arm")


def ratio(x):
    """Log differences, one a game -> geometric mean and its 90% band"""
    x = np.asarray(x, float)
    assert not np.isnan(x).any()
    if not len(x):
        return dict(games=0, ratio=None, low=None, high=None)
    if len(x) == 1:
        return dict(games=1, ratio=math.exp(x[0]), low=None, high=None)
    w = stats.t.ppf(.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return dict(games=len(x), ratio=math.exp(x.mean()), low=math.exp(x.mean() - w), high=math.exp(x.mean() + w))


def says(r):
    if r["ratio"] >= EARNS and r["low"] > 1:
        return "earns its place"
    if NOTHING[0] <= r["low"] and r["high"] <= NOTHING[1]:
        return "does nothing here"
    if r["ratio"] <= BETTER and r["high"] < 1:
        return "the change is better"
    return "size only"


def compare(d, a, b):
    """Arm a over arm b in every reading -> the numbers, and the line's word for the one that counts"""
    out = {}
    for budget, at in zip(BUDGETS, ("1e6", "1e7")):
        for settled in (0, 1):
            x = d[(d.budget == budget) & (d.settled == settled) & d.arm.isin([a, b])]
            for what in ("average", "last", "better"):
                y = logs(x, what) if len(x) else pd.DataFrame({a: [], b: []})
                out[f"{what} at {at}{', settled' if settled else ''}"] = ratio(y[a] - y[b])
    x = d[(d.budget == BUDGETS[-1]) & (d.settled == 0) & d.arm.isin([a, b])]
    y = logs(x)
    few = d[(d.budget == BUDGETS[-1]) & (d.arm == "full")].groupby("game").ticks.mean() < FEW
    for name, mask in (("under 20 ticks", few), ("20 ticks or more", ~few)):
        out[name] = ratio((y[a] - y[b])[mask.reindex(y.index)])
    out["by family"] = {f: math.exp(v) for f, v in (y[a] - y[b]).groupby(x.groupby("game").family.first()).mean().items()}
    return dict(over=b, says=says(out["average at 1e7"])) | out


def is_candidate(c):
    """c: a comparison with the full call"""
    m, s = c["average at 1e7"], c["average at 1e7, settled"]
    return m["ratio"] <= BETTER and m["high"] < 1 and (not s["games"] or s["ratio"] < EARNS)


def choose(over_full):
    """{arm: its comparison with the full call} -> the candidates"""
    met = sorted((a for a in PART if is_candidate(over_full[a])), key=lambda a: over_full[a]["average at 1e7"]["ratio"])
    chosen = met[:1] + [a for a in met if PART[a] != PART[met[0]]][:1] if met else []
    held = [a for a in PART if a not in met and over_full[a]["average at 1e7"]["ratio"] <= BETTER and over_full[a]["average at 1e7"]["high"] < 1]
    return dict(chosen=chosen, met_the_line=met, failed_on_settled_games=held)


def ticks_of(d):
    return {a: {at: dict(median=float(t.median()), least=int(t.min()), most=int(t.max())) for b, at in zip(BUDGETS, ("1e6", "1e7")) for t in [x[x.budget == b].ticks]} for a, x in d.groupby("arm", sort=False)}


def judge(d, which):
    """One set's runs -> its verdicts"""
    if which == 1:
        full = {a: compare(d, a, "full") for a in PART}
        lines = {a: dict(part=PART[a]) | (compare(d, a, OVER[a]) if a in OVER else full[a]) for a in PART}
        return dict(lines=lines, beside={"hold1-predict": compare(d, "hold1-predict", "full"), "es over the call": full["es"]}, candidates=choose(full), ticks=ticks_of(d))
    out, at_clock = {}, {}
    for a in d.arm.unique():
        clock, _, rule = a.partition("+")
        if PART.get(clock) == "clock" and rule in DISCOUNTS:
            at_clock[a] = compare(d, a, clock)
        if a != "full" and (a not in at_clock or a in chosen_pair(d)):
            c = compare(d, a, "full")
            out[a] = dict(counts=is_candidate(c)) | c
    return dict(candidates=out, discounts_at_the_new_clock=at_clock, ticks=ticks_of(d))


def chosen_pair(d):
    """The combination of the two candidates of a second set: also one of the discounts at the new clock if the second candidate is a discount"""
    single = [a for a in d.arm.unique() if a != "full" and "+" not in a]
    return {"+".join(single)} if len(single) == 2 else set()


def verdict(d=None, store=True):
    d = pd.read_csv(RUNS) if d is None else d
    out = {name: judge(d[d.set == w], w) for w, name in ((1, "first"), (2, "second")) if (d.set == w).any()}
    if store:
        C.write(VERDICTS, json.dumps(out, indent=1))
    for name, v in out.items():
        x = d[d.set == {"first": 1, "second": 2}[name]]
        g = x.groupby("game")[["settled", "family"]].first()
        print(f"\n{name} set: {len(g)} games, {(g.settled == 0).sum()} unsettled")
        rows = []

        def text(r):
            return "-" if r["ratio"] is None else f"{r['ratio']:.2f}" + (f" ({r['low']:.2f} to {r['high']:.2f})" if r["low"] is not None else "")
        for title, group in (("", v.get("lines", {})), ("", v["candidates"] if name == "second" else {}), ("beside: ", v.get("beside", {})), ("at the new clock: ", v.get("discounts_at_the_new_clock", {}))):
            for a, c in group.items():
                t = v["ticks"][a.split(" ")[0]]
                rows.append({"arm": title + a, "over": c["over"], "at 1e7": text(c["average at 1e7"]), "says": "no line" if title == "beside: " else c["says"], "at 1e6": text(c["average at 1e6"]), "better of two, 1e7": text(c["better at 1e7"]),
                             "last, 1e7": text(c["last at 1e7"]), "settled, 1e7": text(c["average at 1e7, settled"]), "under 20 ticks": text(c["under 20 ticks"]), "20 or more": text(c["20 ticks or more"]), "ticks": f"{t['1e6']['median']:.0f}, {t['1e7']['median']:.0f}"} | {k: f"{q:.2f}" for k, q in c["by family"].items()})
        print(pd.DataFrame(rows).to_string(index=False))
        print("ticks of the call at 1e6 and 1e7, median (least to most):", ", ".join(f"{t['median']:.0f} ({t['least']} to {t['most']})" for t in v["ticks"]["full"].values()))
        y = logs(x[(x.budget == BUDGETS[-1]) & (x.arm == "full")]).full
        print("the call's own error at 1e7 over the range, geometric means:", ", ".join(f"{k} {math.exp(y[g.settled == s].mean()):.2e}" for s, k in ((0, "unsettled"), (1, "settled")) if (g.settled == s).any()))
        q = x[(x.budget == BUDGETS[-1]) & (x.settled == 0)].pivot_table(index=["game", "arm"], columns="seed", values="nash_conv")
        print(f"two seeds of a game differ by {np.abs(np.log(q[1] / q[2])).median():.2f} in the log (median)")
        print("candidates:", v["candidates"] if name == "first" else {a: c["counts"] for a, c in v["candidates"].items()})
    return out


# ---------------------------------------------------------------- tests and price


OLD = ["duel:seed=14184", "leduc:cap=1+skew:0.5:82320", "signal:seed=10252"]      # topic 70's part B: used, with stored runs of the call


def made_up(effect, settled_effect=None, noise=0.02, arms_=CHANGES, which=1):
    """Runs in which each arm's error is effect[arm] times the call's (1 if not named)"""
    r, rows = np.random.default_rng(5), []
    for f in FAMILIES:
        for i in range(EACH):
            base, settled = 10 ** r.uniform(-4, -2), int(i >= LEAST)
            for a in arms_:
                for seed in SEEDS:
                    for b in BUDGETS:
                        e = (settled_effect if settled and settled_effect is not None else effect).get(a, 1) * base * (10**7 / b) ** .5 * math.exp(noise * r.normal())
                        rows.append(dict(set=which, family=f, game=f"{f}{i}", nodes=1, range=2.0, settled=settled, arm=a, seed=seed, budget=b, ticks=5, nash_conv=e, nash_conv_last=2 * e))
    return pd.DataFrame(rows)


def test():
    done = []

    def ok(what, holds, more=""):
        print(f"  {'ok ' if holds else 'NO '} {what} {more}", flush=True)
        done.append(bool(holds))
    print("1 the verdict's code on made-up numbers")

    def words(d):
        return {a: c["says"] for a, c in judge(d, 1)["lines"].items()}
    e = {"batch100": .5, "batch10": .4, "cfr": 1.3, "dcfr": 1.2, "linear": 1.0, "each": 1.0, "es": 1.5, "hold1": .85, "none": 3.0, "learned0.5": .7}
    v, better, earns, nothing, size = judge(made_up(e), 1), "the change is better", "earns its place", "does nothing here", "size only"
    ok("each line's word", words(made_up(e)) == {"batch100": better, "batch10": better, "cfr": earns, "dcfr": size, "linear": nothing, "each": nothing, "es": earns, "hold1": size, "hold50": nothing, "none": earns, "mean": nothing, "learned0.5": better})
    m = v["lines"]["batch100"]["average at 1e7"]
    ok("the ratio is the one put in, over the unsettled games", abs(m["ratio"] / .5 - 1) < .02 and m["games"] == 30 and m["low"] < m["ratio"] < m["high"], f"{m['ratio']:.3f}")
    ok("best candidate, and the best of another part", v["candidates"] == dict(chosen=["batch10", "learned0.5"], met_the_line=["batch10", "batch100", "learned0.5"], failed_on_settled_games=[]))
    ok("settled games can stop one", judge(made_up(e, e | {"batch10": 1.3}), 1)["candidates"] == dict(chosen=["batch100", "learned0.5"], met_the_line=["batch100", "learned0.5"], failed_on_settled_games=["batch10"]))
    ok("settled games stand apart", abs(judge(made_up(e, {"dcfr": .02}), 1)["lines"]["dcfr"]["average at 1e7"]["ratio"] / 1.2 - 1) < .02)
    x = made_up({"each": .7, "es": .7})
    c = judge(x, 1)["candidates"]
    ok("chance's part goes over `each`, a candidate over the call", words(x)["es"] == nothing and set(c["met_the_line"]) == {"each", "es"} and len(c["chosen"]) == 1)
    ok("no candidate", judge(made_up({}), 1)["candidates"]["chosen"] == [])
    at_the_lines = {(1.25, 1.01, 1.6): earns, (1.24, 1.1, 1.4): size, (1.5, .99, 2.2): size, (1.0, .9, 1.1): nothing, (1.0, .89, 1.1): size, (1.0, .9, 1.11): size, (.8, .6, .99): better, (.81, .7, .9): size, (.6, .3, 1.01): size}
    ok("the words at the lines", all(says(dict(ratio=r, low=lo, high=hi)) == w for (r, lo, hi), w in at_the_lines.items()))
    q = ratio(np.log([1, 1, 4, 4]))                                         # t(3, .95) = 2.353363; s = 2 log 2 / sqrt 3, over sqrt 4
    ok("the band by hand", abs(math.log(q["high"] / q["ratio"]) - 2.353363 * math.log(2) / math.sqrt(3)) < 1e-6 and abs(q["ratio"] - 2) < 1e-12)
    a = second_arms(["batch100", "learned0.5"])
    ok("the second set's arms", list(a) == ["full", "batch100", "learned0.5", "batch100+learned0.5", "batch100+cfr", "batch100+dcfr", "batch100+linear"] and a["batch100+learned0.5"] == {"batch": 100, "base": "learned:0.5"})
    ok("a pause that doesn't divide the batch gives no combination", "batch10+hold50" not in second_arms(["batch10", "hold50"]) and "batch100+hold50" in second_arms(["batch100", "hold50"]))
    w = judge(made_up({"batch100": .5, "learned0.5": .9, "batch100+learned0.5": .45, "batch100+cfr": .75, "batch100+dcfr": .5, "batch100+linear": .5}, arms_=a, which=2), 2)
    ok("the second set's words", {k: c["counts"] for k, c in w["candidates"].items()} == {"batch100": True, "learned0.5": False, "batch100+learned0.5": True} and set(w["discounts_at_the_new_clock"]) == {f"batch100+{r}" for r in DISCOUNTS}
       and w["discounts_at_the_new_clock"]["batch100+cfr"]["says"] == earns and w["discounts_at_the_new_clock"]["batch100+cfr"]["over"] == "batch100")
    a = second_arms(["batch100", "cfr"])
    w = judge(made_up({"batch100": .5, "cfr": .6, "batch100+cfr": .4}, arms_=a, which=2), 2)
    ok("a discount as the second candidate: its combination is read both ways", set(w["candidates"]) == {"batch100", "cfr", "batch100+cfr"} and set(w["discounts_at_the_new_clock"]) == {f"batch100+{r}" for r in DISCOUNTS})
    ok("amendment 8", pick([0] * 8) == list(range(8)) and pick([1, 1, 0, 0, 0, 0, 0, 0]) == list(range(8)) and pick([1, 1, 1, 0, 0, 0, 0, 0]) is None and pick([1, 1, 1, 0, 0, 0, 0, 0, 1, 0]) == [0, 1, 3, 4, 5, 6, 7, 9] and pick([0] * 7) is None)
    print("2 the program")
    here = C.HOME / "tests"
    with C.lock(60):
        for g in OLD:
            f = C.DATA / f"t70/runs/B/{T_safe(g)}_every.csv"
            old, last = K.rows_text(f.read_text()), max(json.loads(f.with_suffix(".json").read_text())["marks"].values())
            mine = go(g, 1, "as-topic-70", {}, here / K.safe(g), "1-2", (last,))
            ends = {r["seed"]: max((q for q in old if q["seed"] == r["seed"]), key=lambda q: int(q["touches"])) for r in mine}
            ok(f"{g}: the call to {last} nodes is topic 70's stored run bit for bit", len(mine) == 2 and all(r[k] == ends[r["seed"]][k] for r in mine for k in ("steps", "touches", "nash_conv", "nash_conv_last")))
        for g in OLD[:2]:
            x = {k: read(go(g, 1, k, c, here / K.safe(g)), c) for k, c in {"full": {}, "learned1": dict(base="learned:1"), "hold1-predict": dict(hold=1), "hold1": dict(hold=1, base="learned:1")}.items()}

            def off(a, b):
                return max(abs(p[k] / q[k] - 1) for p, q in zip(x[a], x[b], strict=True) for k in ("nash_conv", "nash_conv_last"))
            ok(f"{g}: `predict` and `learned:1` under hold:10 agree to rounding", off("full", "learned1") < 1e-6, f"{off('full', 'learned1'):.1e}")
            ok("  without a pause they don't", off("hold1-predict", "hold1") > 1e-3, f"{off('hold1-predict', 'hold1'):.1e}")
        for a, c in CHANGES.items():
            r = read(go(OLD[1], 1, a, c, here / K.safe(OLD[1])), c)
            ok(f"{a}: {r[0]['rule']}, {r[0]['est']}, {r[0]['batch']}", len(r) == 4 and all(q["budget"] <= q["touches"] < 1.1 * q["budget"] for q in r), f"ticks {[q['ticks'] for q in r]}")
    print(f"{sum(done)} of {len(done)} hold")
    if not all(done):
        sys.exit("NOT ALL TESTS HOLD")
    C.write(C.HOME / "TESTED", "")


def T_safe(name):
    """Topic 70's file names"""
    return re.sub(r"[^A-Za-z0-9.=]+", "-", name)


def time_():
    """One seed of every arm on used games of each family"""
    total = 0
    used = {"duel:seed=14184": ("duel", 8), "leduc:bets=2-2+reveal:0.3": ("leduc", 8), "signal:seed=10252": ("signal", 8), "goofspiel:4:info=winners": ("bids", 4), "liars-dice:4": ("bids", 4)}
    used |= {f"chain-391-{n}": ("chain", k) for n, k in zip(STAGES, (2, 2, 2, 1, 1))}
    for g, (family, times) in used.items():
        with C.lock(60):
            nodes = look(program_name(g))[1]
            before = C.JOB.seconds()
            own = {a: max(float(r["seconds"]) for r in go(g, nodes, a, c, C.HOME / "time" / K.safe(g), "1")) for a, c in CHANGES.items()}
            took = C.JOB.seconds() - before
        steps = sum(own.values())
        two = 2 * steps + 1.5 * (took - steps)                              # a second seed: the steps again, and half of the rest
        total += times * two
        print(f"  {family} {g}: {nodes} nodes, 14 arms with one seed {took:.1f} core-seconds, {steps:.1f} of them steps; slowest arm {max(own, key=own.get)}; with two seeds about {two:.1f}", flush=True)
    print(f"a set of 40 games with 14 arms: about {total:.0f} core-seconds = {total / 3600:.3f} core-hours; a second set with 7 arms half of it")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["spent"]:
        sys.exit(print(f"{C.spent():.0f} of {C.MOST:.0f} core-seconds"))
    if a == ["verdict"]:
        verdict()
        sys.exit()
    stages = dict(test=test, time=time_, games=lambda: games(int((a + ["1"])[1])), run=lambda: run(int((a + ["1"])[1])))
    if not a or a[0] not in stages or a[1:] not in ([], ["2"]):
        sys.exit(__doc__)
    C.begin(" ".join(a))
    stages[a[0]]()
