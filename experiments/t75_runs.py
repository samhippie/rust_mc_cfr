"""Topic 75: games, runs, tables, verdicts                                                 (Python: C:/Users/Sam/.venvs/cfr-lab)

What is cut and how it is read is in t75_core.py. Plan, amendments and answer: research_topics_10/75-which-cut-keeps-the-answer.md in claude-scratch.

    python experiments/t75_runs.py build        examples/t75_solve.rs at two jobs -> HOME/bin
    python experiments/t75_runs.py stored       the 17 stored games of topic 51 with our own translation and scoring: 0.033
    python experiments/t75_runs.py games        -> results/t75-chosen.csv: every candidate looked at and why it was passed over. Nothing is solved here but plain CFR on the full game, for "settled"
    python experiments/t75_runs.py run          what is missing -> HOME/answers, then the tables
    python experiments/t75_runs.py tables       results/t75-games.csv, results/t75-cuts.csv, HOME/places, and the verdict
    python experiments/t75_runs.py verdict      the lines once more from the two tables
    python experiments/t75_runs.py check        the tables against the lab's own Evaluator
    python experiments/t75_runs.py spent

GAMES. Cards: `signal` with five cards, three raises, two rounds and cards without replacement, topic 51's list (results/t51-seeds.csv) from place 521 on. Duels: `duel:seed=S:stages=4:see=1`, S from 10,000 to 99,999 by
random.Random("t75 duel"), 5,000 to 200,000 nodes. The first ten of each that are new by name, by tree and by the last error of plain CFR, and unsettled.
SETTLED: plain CFR's last strategy after 5,000 full passes (1,000 for more than 60,000 nodes) has an error of at most 1e-12 of the range. In t75-games.csv the column speaks of the CUT game, as every full game is unsettled.
EXACT: UC and half prediction until the better of the run's answer and its last strategy is at 1e-9 of the range, 20,000 iterations at most. The full game and the four bound ones are solved by UC only.
t75-cuts.csv: `cut_error` the cut's answer in the full game, `control_error` the control, both whole errors in the game's payoffs; `passes` iterations of the cut game's run; `reached` 1 if that run got to
1e-9, `control_reached` if the two of the control did. The medians take the games whose cut run got there, P those with the control's, too; all ten stand beside. `own_error`: the answer's whole error in the cut game. `moved`: half the summed difference between the cut's answer and UC's answer of the full game at a place, averaged over places by how often they come up (mean of the two plays).
"""

import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import t75_core as K
from t75_core import C

import numpy as np
import pandas as pd

CHOSEN, GAMES, CUTS = C.RESULTS / "t75-chosen.csv", C.RESULTS / "t75-games.csv", C.RESULTS / "t75-cuts.csv"
WANTED, SETTLED = 10, 1e-12
KEEPS, LOSES, SAVED, HARM, FLOOR, FEWEST = 0.1, 0.33, 0.5, 0.8, 0.02, 5
KINDS = {("fewer", "signal"): "fewer choices, cards", ("less", "signal"): "seen less, cards", ("less", "duel"): "seen less, duels"}


def build():
    env = dict(os.environ, CARGO_TARGET_DIR=str(C.DATA / "t78/target"))
    with C.lock(60):
        code = subprocess.run(["cargo", "build", "--release", "--example", "t75_solve", "-j", "2"], cwd=C.ROOT, env=env, creationflags=C.IDLE).returncode
    if code:
        sys.exit("the build failed")
    K.SOLVER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(C.DATA / "t78/target/release/examples/t75_solve.exe", K.SOLVER)
    print("built", C.sha(K.SOLVER)[:16])


# ---------------------------------------------------------------- the stored answers of topic 51


def policy(path, keys):
    """A stored strategy of topic 51 {what a place knows: {move: chance}}. Its rows are places x (fold, call, raise) in the order of its game file, whose inputs say what a place knows (read as in
    candidates/e-scripts/fewer_raises.py)"""
    g = json.loads(path[0].read_text())
    x, legal, q = np.array(g["inputs"]), g["legal"], np.fromfile(path[1]).reshape(len(g["player"]), g["actions"])
    m = (x.shape[1] - 1 - 2 - 10) // 4
    out = {}
    for row, ok, play in zip(x, legal, q):
        h = []
        for r in range(2):
            z = row[13 + 2 * m * r:][:2 * m].reshape(m, 2)
            h.append("".join("c" if a else "r" for a, b in z if a or b))
        public = row[8:13]
        key = (int(row[0]), int(row[3:8].argmax()), int(public.argmax()) if public.any() else -1, *h)
        assert abs(sum(play[k] for k in ok) - 1) < 1e-9 and key in keys
        out[key] = {"fcr"[k]: play[k] for k in ok}
    assert len(out) == len(keys)
    return out, max(g["value"]) - min(g["value"])


def stored(only=None):
    """-> [(home, draw, the one-raise answer in the full game, the full game's own, even play)], in payoffs of range 2"""
    rows = []
    for home in ("t51/v2", "t51"):
        for f in sorted((C.DATA / home / "games").glob("*_ranks_5_cap_3_*.json")):
            d = f.stem.split("_")[2]
            small, e3, e1 = f.with_name(f.name.replace("cap_3", "cap_1")), C.DATA / home / f"exact/{d}-5-3.f64", C.DATA / home / f"exact/{d}-5-1.f64"
            if not (e1.exists() and e3.exists() and small.exists()) or only and d != only:
                continue
            with C.lock(5):
                g = K.Game(json.loads(f.read_text())["game"], C.HOME / "stored")
                x = []
                for version, files in (("fewer", (small, e1)), ("full", (f, e3))):
                    t, keys = g.version[version], g.key[version]
                    q, span = policy(files, set(keys))
                    assert abs(span - 2) < 1e-9
                    x.append(np.concatenate([[q[k][a] for a in K.moves_of(k, t.count[i])] for i, k in enumerate(keys)]))
                unit = 2 / g.full.range()
                rows.append((home, d, g.full.error(K.translated(g.full, g.take["fewer"], x[0])) * unit, g.full.error(x[1]) * unit, g.full.error(g.full.even()) * unit))
            print("  %-7s %6s | one raise %.4f, own %.4f, even %.4f" % rows[-1], flush=True)
    print(f"{len(rows)} games, means:", np.round(np.mean([r[2:] for r in rows], 0), 4))
    return rows


# ---------------------------------------------------------------- the choice


def known():
    """tree -> game, {(nodes, last error): game}, every used name; used signal and duel games of our size without a stored hash are hashed here"""
    have, last, nodes, names = {}, {}, {}, set()
    files = [*C.RESULTS.rglob("*.csv"), *C.RESULTS.rglob("*.csv.gz"), *C.DATA.glob("*/used-trees.csv"), *C.DATA.glob("*/v2/used-trees.csv"), C.DATA / "t45/walk.csv"]
    for p in files:
        if p.name.startswith("t75") or C.HOME in p.parents:
            continue
        try:
            there = set(pd.read_csv(p, nrows=0, comment="#").columns)
        except pd.errors.EmptyDataError:
            continue
        if "game" not in there:
            continue
        use = [c for c in ("game", "nodes", "tree") if c in there] + ["cfr_last"] * ({"cfr_last", "tree"} <= there) + ["last"] * (p.name in ("t17-games.csv", "t35-games.csv"))
        d = pd.read_csv(p, usecols=use, comment="#", dtype={"game": str, "tree": str}).dropna(subset=["game"])
        names |= set(d.game)
        if "tree" in use:
            x = d[d.tree.fillna("").str.fullmatch(r"[0-9a-f]{16,}")]
            have |= {h[:16]: g for g, h in zip(x.game, x.tree)}
        if "nodes" in use:
            nodes |= {g: int(n) for g, n in zip(d.game, pd.to_numeric(d.nodes, errors="coerce")) if n > 0}
        if k := [c for c in ("last", "cfr_last") if c in use]:
            last |= {g: float(x) for g, x in zip(d.game, pd.to_numeric(d[k[0]], errors="coerce")) if x == x}
    for t in ("t56", "t61", "f5", "t69"):
        f = C.DATA / t / "used-last.json"
        last |= {g: x for g, x in json.loads(f.read_text()).items() if g not in last} if f.exists() else {}
    file, hashed = C.HOME / "used-trees.csv", set(have.values())
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    looked = {g for p in files if p.name == "used-trees.csv" and C.HOME not in p.parents for g in pd.read_csv(p).game}
    todo = sorted(n for n in names if re.match(r"(signal|duel)\b", n) and n not in hashed | looked | set(d.game) and n not in C.HELD and (n not in nodes or nodes[n] == 9241 or n.startswith("duel") and nodes[n] >= 5000))
    print(f"{len(names)} used names, {len(have)} trees, {len(todo)} games to hash", flush=True)
    new = []
    C.turns(todo, lambda n: new.append(dict(zip(("game", "nodes", "tree"), (n, *look(n)[:2][::-1])))), 2)
    d = pd.concat([d, pd.DataFrame(new)], ignore_index=True) if new else d
    C.table(file, d.to_dict("records"), ["game", "nodes", "tree"])
    ok = d[d.nodes > 0]
    return have | dict(zip(ok.tree, ok.game)), {(nodes[g], x): g for g, x in last.items() if g in nodes}, names


def look(name):
    """tree's hash, nodes, places, range, whether both players have a choice; or the error"""
    f = C.HOME / "look.tree"
    try:
        C.program("export", name, f)
    except SystemExit as e:
        return repr(e)[-150:], 0, 0, 0.0, False
    rec, _, _, owner = K.read_tree(f)
    v = rec["v"][rec["k"] == 0]
    out = K.tree_hash(f), len(rec), len(owner), float(v.max() - v.min()), all(((rec["k"] == k) & (rec["e"] > 1)).any() for k in (2, 3))
    f.unlink()
    return out


def plain_cfr(name, span, nodes):
    """(iterations, the last strategy's error over the range)"""
    n = 5000 if nodes <= 60_000 else 1000
    r = K.rows_text(C.program("run", "--games", name, "--algos", "cfr", "--est", "full", "--steps", n, "--first", n, "--points", 1, "--jobs", 1))
    return n, float(r[-1]["nash_conv_last"]) / span


def taken(names):
    """Duel seeds that are used or spoken for: in any name of the lab's tables, in the lists of topics 31, 52 and 53, or in a range the used-games page names"""
    out = {int(m[1]) for n in names if (m := re.match(r"duel:seed=(\d+)", n))}
    d = pd.read_csv(C.RESULTS / "t52-seeds.csv")
    out |= set(d[d.kind == "duel"].seed)
    page = open("C:/Users/Sam/repos/claude-scratch/wiki/games/used-games.md", encoding="utf-8").read() + open("C:/Users/Sam/repos/claude-scratch/wiki/games/used-games-history.md", encoding="utf-8").read()
    out |= {int(x) for x in re.findall(r"\b\d{4,5}\b", page)}                # every number on the two pages, more than is needed
    for a, b in ((20001, 20300), (30001, 30100), (40001, 40160), (44001, 44020)):
        out |= set(range(a, b + 1))
    return out


def games():
    if CHOSEN.exists():
        return
    have, twins, names = known()
    off, r = taken(names), random.Random("t75 duel")
    seeds = pd.read_csv(C.RESULTS / "t51-seeds.csv")
    them = {"signal": iter([(f"place {p}", s, f"signal:seed={s}:ranks=5:cap=3:suits=1:rounds=2:independent=0") for p, s in zip(seeds.place, seeds.seed) if p >= 521]),
            "duel": ((f"draw {i + 1}", s, f"duel:seed={s}:stages=4:see=1") for i in range(500) for s in [r.randint(10000, 99999)])}
    rows = []
    for family, list_ in them.items():
        got = 0
        while got < WANTED:
            where, seed, n = next(list_)
            row = dict(family=family, where=where, seed=seed, game=n, nodes=0, places=0, range=0.0, tree="", dropped="", passes=0, cfr_last="")
            if n in names or n in C.HELD or family == "duel" and seed in off or any(f"{family}:seed={seed}" == h for h in C.HELD):
                row["dropped"] = "name"
            else:
                with C.lock(20):
                    h, nodes, places, span, choice = look(n)
                    row |= dict(nodes=nodes, places=places, range=span, tree=h if nodes else "")
                    row["dropped"] = f"not built: {h}" if not nodes else "size" if family == "duel" and not 5000 <= nodes <= 200_000 else "choice" if not choice else f"tree of {have[h]}" if h in have else ""
                    if nodes:
                        have.setdefault(h, n)
                    if not row["dropped"]:
                        row["passes"], x = plain_cfr(n, span, nodes)
                        row["cfr_last"] = x
                        same = [g for (k, y), g in twins.items() if k == nodes and math.isclose(x, y, rel_tol=1e-6)] if x > SETTLED else []
                        row["dropped"] = "settled" if not x > SETTLED else f"twin of {same[0]}" if same else ""
                        twins[nodes, x] = n
            rows.append(row)
            got += not row["dropped"]
            print(f"  {where} {n}: {row['dropped'] or 'counts'}, {row['nodes']} nodes", flush=True)
    C.table(CHOSEN, rows)
    show_games()


def show_games():
    d = chosen()
    print(d[["family", "where", "game", "nodes", "places", "range", "cfr_last"]].to_string(index=False))


def chosen():
    d = pd.read_csv(CHOSEN, keep_default_na=False)
    return d[d.dropped == ""].reset_index(drop=True)


# ---------------------------------------------------------------- runs


def needed(kinds):
    """(version, rule) to be solved"""
    out = [("full", "UC")]
    for k in kinds:
        out += [(k, "UC"), (k, "half"), (f"{k}-1", "UC"), (f"{k}-2", "UC")]
    return out


def one(name, version, rule, folder=None):
    """One missing answer; the tree has to be there"""
    trees, out = (folder or C.HOME) / "trees" / K.safe(name), (folder or C.HOME) / "answers" / K.safe(name) / f"{version}-{rule}.f64"
    if out.with_suffix(".json").exists():
        return
    f = C.HOME / "list.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write(f, "\t".join(((trees / f"{version}.tree").as_posix(), K.RULES[rule], str(K.LIMIT), repr(K.STOP), out.as_posix())) + "\n")
    row = K.rows_text(C.program("solve", f, exe=K.SOLVER))[0]
    C.write(out.with_suffix(".json"), json.dumps({k: row[k] for k in ("iterations", "checks", "nash_conv", "which", "value", "range", "reached", "seconds")}))


def solve(g):
    for v, r in needed(g.kinds):
        one(g.name, v, r, g.folder)


def settled(g):
    """Whether the cut games are settled"""
    for k in g.kinds:
        f = g.answer(k, "settled").with_suffix(".json")
        if not f.exists():
            t = g.version[k]
            n, x = plain_cfr(f"file:{g.file(k).as_posix()}", t.range(), len(t.kind))
            C.write(f, json.dumps(dict(passes=n, cfr_last=x)))


def row_of(g, version, rule):
    d = json.loads(g.answer(version, rule).with_suffix(".json").read_text())
    return d | {k: float(d[k]) for k in ("nash_conv", "value", "range", "seconds")} | {k: int(d[k]) for k in ("iterations", "checks", "reached")}


def longest(nodes):
    """Seconds of one answer if it takes all 20,000 iterations"""
    return 2 + K.LIMIT * 2 * nodes * 17e-9


def run():
    d = chosen()

    def prepare(name):
        g = K.Game(name)
        g.write_places()
        settled(g)
    C.turns([n for n in d.game if not (C.HOME / "places" / K.safe(n) / "take.csv").exists() or not list((C.HOME / "answers" / K.safe(n)).glob("*-settled.json"))], prepare, 40)
    jobs = []
    for r in d.itertuples():
        kinds = ("fewer", "less") if r.family == "signal" else ("less",)
        jobs += [(r.family == "duel", rule == "half", v == "full", r.nodes, r.game, v, rule) for v, rule in needed(kinds)]
    jobs = sorted(j for j in jobs if not (C.HOME / "answers" / K.safe(j[4]) / f"{j[5]}-{j[6]}.json").exists())      # cards first; of the duels UC on the cut and bound games, small ones first, then UC on the full ones, then half

    def do(j):
        one(*j[4:])
        x = json.loads((C.HOME / "answers" / K.safe(j[4]) / f"{j[5]}-{j[6]}.json").read_text())
        if j[0]:
            print(f"  {j[4]} ({j[3]} nodes) {j[5]} {j[6]}: {x['iterations']} iterations, {float(x['seconds']):.0f} s{'' if x['reached'] == '1' else ', NOT REACHED, ' + format(float(x['nash_conv']) / float(x['range']), '.1e')}", flush=True)
    C.turns(jobs, do, lambda j: longest(j[3]))


def moved(g, x):
    """How far a play is from UC's answer of the full game: half the summed difference at a place, by how often a place comes up under either"""
    y = g.play("full", "UC")
    apart = np.bincount(g.full.place, np.abs(x - y)) / 2
    n = g.full.visits(x) + g.full.visits(y)
    return float((apart * n).sum() / n.sum())


def measure(name, folder=None):
    """The rows of one game for both tables"""
    g = K.Game(name, folder)
    even, full = g.full.error(g.full.even()), g.full.error(g.play("full", "UC"))
    a, b = [], []
    for k in g.kinds:
        one, two = row_of(g, f"{k}-1", "UC"), row_of(g, f"{k}-2", "UC")
        control = two["value"] - one["value"]
        a.append(dict(kind=k, family=g.family, game=name, nodes=len(g.full.kind), places=len(g.full.owner), places_cut=len(g.version[k].owner), even_error=even, full_error=full,
                      settled=int(json.loads(g.answer(k, "settled").with_suffix(".json").read_text())["cfr_last"] <= SETTLED)))
        for rule in K.RULES:
            x, r = g.play(k, rule), row_of(g, k, rule)
            out = g.folder / "translated" / K.safe(name) / f"{k}-{rule}.f64"
            out.parent.mkdir(parents=True, exist_ok=True)
            x.astype("<f8").tofile(out)
            b.append(dict(kind=k, family=g.family, game=name, rule=rule, cut_error=g.full.error(x), control_error=control, passes=r["iterations"], reached=r["reached"], moved=moved(g, x), control_reached=int(one["reached"] and two["reached"]), own_error=r["nash_conv"]))
    return g, a, b


def tables():
    games_, cuts = [], []
    with C.lock(60):
        for n in chosen().game:
            g, a, b = measure(n)
            games_ += a
            cuts += b
    C.table(GAMES, games_)
    C.table(CUTS, cuts)
    verdict()


def check():
    """The written tables against the lab's own Evaluator: every translated answer in the full game's tree file, and the two bound answers against each other"""
    d, jobs = pd.read_csv(CUTS), []
    with C.lock(60):
        for r in d.itertuples():
            f = C.HOME / "translated" / K.safe(r.game) / f"{r.kind}-{r.rule}.f64"
            jobs.append((r.game, f, r.cut_error, 0.0))
        for (kind, name), x in d.groupby(["kind", "game"]):
            g = K.Game(name)
            t, f = g.full, C.HOME / "translated" / K.safe(name) / f"{kind}-bound.f64"
            np.where(t.owner[t.place] == 0, g.play(f"{kind}-1", "UC"), g.play(f"{kind}-2", "UC")).astype("<f8").tofile(f)
            jobs.append((name, f, x.control_error.iloc[0], sum(row_of(g, f"{kind}-{p}", "UC")["nash_conv"] for p in (1, 2))))
        C.write(C.HOME / "score.txt", "".join(f"{(C.HOME / 'trees' / K.safe(n) / 'full.tree').as_posix()}\t{f.as_posix()}\n" for n, f, _, _ in jobs))
        rows = K.rows_text(C.program("score", C.HOME / "score.txt", exe=K.SOLVER))
    off = [(abs(float(x["nash_conv"]) - e), left) for x, (_, _, e, left) in zip(rows, jobs, strict=True)]
    print(f"{len(d)} translated answers: largest difference to the lab's Evaluator {max(a for a, b in off if b == 0):.1e}")
    print(f"{len(off) - len(d)} controls: the bound answers against each other differ by at most {max(a for a, b in off if b > 0):.1e}, within the games' own errors in {sum(a <= b + 1e-12 for a, b in off if b > 0)}")
    late = d[d.control_error > d.cut_error + 1e-7]
    print(f"controls larger than the cut's error: {len(late)}")


# ---------------------------------------------------------------- the lines


def side(x, low, high):
    return "low" if x <= low else "high" if x >= high else "between"


def band(x):
    """The middle 90% of the median when the games are drawn again with replacement (added after the numbers were seen; no line hangs on it)"""
    x = np.asarray(x)
    if len(x) < 3:
        return "no band"
    m = np.median(x[np.random.default_rng(75).integers(0, len(x), (20_000, len(x)))], axis=1)
    return f"band {np.quantile(m, .05):.3f} to {np.quantile(m, .95):.3f}"


def verdict(games_=GAMES, cuts=CUTS):
    a, b = pd.read_csv(games_), pd.read_csv(cuts)
    d = b.merge(a, on=["kind", "family", "game"], validate="many_to_one")
    d["share"], d["held"] = d.cut_error / d.even_error, d.control_error / d.cut_error
    out = {}
    for (k, f), title in KINDS.items():
        x = d[(d.kind == k) & (d.family == f)]
        u, h = (x[x.rule == r].set_index("game") for r in ("UC", "half"))
        mu, mh = (statistics.median(y[y.reached == 1].share) if (y.reached == 1).any() else math.nan for y in (u, h))
        s = [side(m, KEEPS, LOSES) for m in (mu, mh)]
        says = {"low": "keeps the answer", "high": "loses it", "between": "between the lines, sizes only"}[s[0]] if s[0] == s[1] else "UC's answer alone: " + {"low": "keeps the answer", "high": "loses it", "between": "between the lines, sizes only"}[s[0]] + "; half prediction reached 1e-9 in no game, so amendment 1 can't be asked" if math.isnan(mh) else "the two answers' medians lie on different sides of a line: sizes only"
        c = u[(u.reached == 1) & (u.control_reached == 1) & (u.share >= FLOOR)]
        every = u[u.share >= FLOOR]
        p = statistics.median(c.held) if len(c) >= FEWEST else math.nan
        both = u.index[(u.reached == 1) & (h.reached.reindex(u.index) == 1)]
        ratio = (h.cut_error / u.cut_error).loc[both]
        apart = np.maximum(ratio, 1 / ratio)
        print(f"\n{title}: cut's error over even play's, median {mu:.3f} with UC's answer ({u.share.min():.3f} to {u.share.max():.3f}), {mh:.3f} with half prediction's ({h.share.min():.3f} to {h.share.max():.3f}): {says}")
        print(f"  P, control over cut: " + (f"median {p:.2f} ({c.held.min():.2f} to {c.held.max():.2f}) in {len(c)} games: " + {"low": "cut yourself, not the other", "high": "the cut itself does the harm", "between": "between the lines"}[side(p, SAVED, HARM)] if len(c) >= FEWEST else f"nothing, only {len(c)} games over the floor"))
        for what, y in (("UC", u[u.reached == 1].share), ("half", h[h.reached == 1].share), ("P", c.held), ("UC, all ten", u.share), ("half, all ten", h.share), ("P, all over the floor", every.held)):
            print(f"    {what}: {len(y)} games, " + (f"median {np.median(y):.3f}, {band(y)}" if len(y) else "none"))
        print(f"  the two exact answers' errors, larger over smaller: median {apart.median():.2f}, over 1.5 in {(apart > 1.5).sum()} of {len(apart)}" if len(both) else "  the two exact answers' errors: no game in which both runs reached 1e-9")
        print(f"  beside, all {len(u)} games whether 1e-9 was reached or not: medians {u.share.median():.3f} and {h.share.median():.3f}, P {every.held.median():.2f} ({every.held.min():.2f} to {every.held.max():.2f}) in {len(every)} games, "
              f"answers' ratio {np.maximum(h.cut_error / u.cut_error, u.cut_error / h.cut_error).median():.2f}, over 1.5 in {(np.maximum(h.cut_error / u.cut_error, u.cut_error / h.cut_error) > 1.5).sum()}; "
              f"largest own error {(d[(d.kind == k) & (d.family == f)].own_error).max():.0e} (payoffs)")
        print(f"  not reached, left out of the medians: UC {[i for i in u.index if not u.reached[i]] or 'none'}, half {[i for i in h.index if not h.reached[i]] or 'none'}, control {[i for i in u.index if not u.control_reached[i]] or 'none'}. Cut game settled in {int(u.settled.sum())} of {len(u)}. Places left {(u.places_cut / u.places).median():.2f}. Play moved by {u.moved.median():.2f}")
        t = pd.DataFrame(dict(even=u.even_error, UC=u.share, half=h.share, half_over_UC=h.cut_error / u.cut_error, control=u.control_error / u.even_error, P=u.held, moved=u.moved, left=u.places_cut / u.places, settled=u.settled, reached=u.reached, half_reached=h.reached, control_reached=u.control_reached))
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        out[title] = dict(uc=mu, half=mh, says=says, p=p, games_p=len(c), over_1_5=int((apart > 1.5).sum()))
    return out


if __name__ == "__main__":
    stages = dict(build=build, stored=stored, games=games, run=run, tables=tables, check=check)
    if sys.argv[1:] == ["spent"]:
        sys.exit(print(f"{C.spent():.0f} of {C.MOST:.0f} core-seconds"))
    if sys.argv[1:] == ["verdict"]:
        sys.exit(print(json.dumps(verdict(), indent=1)))
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in stages:
        sys.exit(__doc__)
    if sys.argv[1] in ("games", "run", "tables") and not (C.HOME / "TESTED").exists():
        sys.exit("t75_tests.py hasn't passed, so no fresh game is touched")
    C.begin(" ".join(sys.argv[1:]))
    stages[sys.argv[1]](*sys.argv[2:])
    if sys.argv[1] == "run":
        tables()
