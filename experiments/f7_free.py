"""F7 (theory side batch 3): UC with checks read off its own regrets (/freecheck) against UC, quiet UC and half prediction.

python f7_free.py draw [trial]          games -> results/f7-games.csv (every draw, with what became of it); trees of the builders -> HOME/trees
python f7_free.py run SET PART PARTS    SET fresh | other | large | trial -> HOME/runs-SET-PART.jsonl; finished games are kept
python f7_free.py more SET              runs that --stop ended before the run itself knew, run on -> HOME/more-SET.jsonl (added after the first reading of the lines)
python f7_free.py read [trial] [first]  the lines -> results/f7-read.md (first: as read first, without those -> f7-read-first.md)

The page is topics/theory/side-3/F7.md. The lot, the builders and the band are those of F4's recount (side-2/F4-recount), with seeds of their own:
1,170,000-1,170,999 names (fresh), 1,171,000-1,171,199 (large), 1,171,200-1,171,299 lots, 1,171,300-499 builders, 500-599 dear, 600-699 cards, 700-799 matrix, 800-899 uneven.

SECONDS. The program prints seconds to 0.1 ms, too coarse for a small tree's first 30 passes. So each tree gets its own prices, from runs of a fixed number of passes, the quicker of two:
  pass   a pass of UC while it checks nothing (/warmup)                                  = 1, the unit
  keep   what UC, and the free arm, spend a pass on their sums and snapshots              (checks made 1.5 apart that never restart)
  score  one scoring of a strategy                                                        (a check every pass, no extrapolation)
  solve  finding the extrapolated point, once there are two snapshots (its scoring apart) (a check every pass: two scorings and this)
  read   one reading of the average and the last pair                                     (a reading every pass, no extrapolation)
  point  finding and reading the extrapolated point                                       (a reading every pass)
  half   a pass of half prediction
A run's seconds = passes + keep x passes + score x own scorings + solve x points (or read x readings + point x points) + score x looks from outside. The free arms' are taken 1.03 times.
The event log that the counts come from makes UC work about a quarter more, so each tree is run once more without it: those seconds check the prices.
solve and point are measured with ten snapshots, the most there can be, and charged in full from the second on. A tree on which the price runs become exact and stop checking
has no price for a check: it gets the median of its set. For large trees the program's own seconds are read, too."""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
LABDIR = Path(__file__).resolve().parents[1]
SIDE2 = LABDIR.parents[1] / "topics/theory/side-2/F4-recount"
sys.path[:0] = [str(SIDE2), str(LABDIR / "experiments")]
import numpy as np
import common as C

HOME = Path("F:/claude-hdd-scratch/theory/F7")
C.HOME = HOME
C.LAB = "F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe"
GAMES = LABDIR / "results/f7-games.csv"
UC = C.UC
ARMS = {"uc": UC, "quiet": UC + "/warmup:100", "half": "pdcfr+/guess:cur:1:0.5", "free": UC + "/freecheck", "every": UC + "/freecheck:every"}
C.ARMS = ARMS
NEVER = UC.replace("restart-avg:0.5:1.5", "restart-avg:0.000000000000000000001:1.5")
PRICES = {"pass": UC + "/warmup:1000000", "keep_uc": NEVER, "keep": NEVER + "/freecheck", "half": ARMS["half"],
          "score": NEVER.replace(":1.5/extrapolate:10:10/", ":1/"), "solve": NEVER.replace(":1.5/", ":1/"), "read": NEVER.replace("/extrapolate:10:10", "") + "/freecheck:every", "point": NEVER + "/freecheck:every"}
FREE = 1.03                                                                      # on the trial's trees the free arm's whole runs took 1.032 [1.013, 1.065] times what its prices add up to (UC and quiet UC 0.997)
MARKS = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
MOST = {"half": 2000, "every": 3000}                                              # the others: 10,000 passes (UC's clock)


# ---------------------------------------------------------------- games


def draw(trial=False):
    import draw as D
    D.HOME, D.TREES, D.write = HOME, HOME / "trees", lambda kind, rows: None
    known, rows = D.used_before(D.X.Known()), []
    for f in [*SIDE2.glob("games-*.csv"), *(LABDIR / "results").glob("t5[56]*.csv"), *(LABDIR / "results").glob("f[46]-*.csv")]:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if (r.get("nodes") or "").isdigit() and r.get("name") and re.match("signal|duel|leduc|liars-dice|goofspiel", r["name"]):
                known.by_size.setdefault(int(r["nodes"]), []).append(r["name"])
    D.P.SEEDS = 0

    def take(kind_of_set, family, lot, name_of, want, lo, hi):
        kept, tried = 0, set()
        while kept < want and len(tried) < 1500:
            names = [n for n in dict.fromkeys(name_of() for _ in range(30 if kind_of_set != "large" else 1)) if n not in tried]
            tried |= set(names)
            size = C.info(names)
            for n in names:
                if kept == want or n not in size or not lo <= size[n][0] <= hi or size[n][1] <= 0:
                    continue
                e = C.dcfr100([n])[n] / size[n][1]
                row = dict(set=kind_of_set, kind=family, name=n, game=n, nodes=size[n][0], range=repr(size[n][1]), dcfr=f"{e:.1e}")
                if e <= 1e-10:
                    row["became"] = "DCFR is exact"
                elif n in known.by_size.get(size[n][0], []):
                    row["became"] = "used"
                elif kind_of_set == "large":
                    row["became"] = "kept"
                else:
                    g = D.G.Game.lab(n)
                    if not all((s.count > 1).any() for s in g.side):
                        row["became"] = "one player has no choice"
                    elif D.P.tree_id(D.X.tree_path(n))["tree"] in known.trees:
                        row["became"] = "used"
                    elif not re.search(r"\+(noise|skew)", n) and (t := known.twin(n, g)):
                        row["became"] = f"twin of {t}"
                    else:
                        known.add(n, g)
                        row["became"] = "kept"
                kept += row["became"] == "kept"
                rows.append(row)
        print(kind_of_set, family, len(tried), "names,", kept, "kept", flush=True)

    if not trial:
        for j, family in enumerate(D.FAMILIES):
            lot = D.Lot(1_171_200 + j)
            lot.span = (1_170_000, 1_170_999)
            take("fresh", family, lot, lambda: D.P.draw(family, lot), 24, 101, 5000)
        for j, (family, want) in enumerate(dict(signal=2, duel=1, leduc=2, dice=2, goofspiel=1).items()):
            lot = D.Lot(1_171_210 + j)
            lot.span = (1_171_000, 1_171_199)
            seed = lambda: lot.randint(1000, 9999)
            change = lambda: lot.choice([f"noise:{lot.choice([0.03, 0.1, 0.3])}:{seed()}", f"skew:{lot.choice([0.5, 1, 2])}:{seed()}", f"mistake:30:0.5:{seed()}"])
            base = dict(leduc=["ranks=5", "ranks=6", "ranks=8", "ranks=5:suits=3", "ranks=4:bets=1-3", "ranks=5:bets=2-2"], dice=["sides=5:dice=1-1", "sides=6:dice=1-1", "sides=3:dice=1-2", "sides=2:dice=2-2"],
                        goofspiel=["5:info=winners", "5", "4:order=random", "5:payoff=points"])
            stem = dict(leduc="leduc:", dice="liars-dice:", goofspiel="goofspiel:")
            name_of = (lambda: D.P.draw(family, lot)) if family not in base else (lambda: stem[family] + lot.choice(base[family]) + "+" + change())
            take("large", family, lot, name_of, want, 20_000, 100_000)
    first = dict(builders=1_171_300, dear=1_171_500, cards=1_171_600, matrix=1_171_700, uneven=1_171_800)
    seen = D.used_builders()
    for f in D.AUTHOR.parent.glob("F4-recount/trees/*.tree"):
        if re.search("oshi|sheriff|battleship|river|3street", f.name):
            seen.add(D.T7.canonical_preorder_hash(D.G.Game.load(f)))
    for kind in D.KINDS:
        kept = k = 0
        while kept < (1 if trial else 8) and k < 100:
            r = D.make(kind, first[kind] + k + (90 if trial else 0), k, seen, "f7")
            k += 1
            choice = r.pop("choice", False)
            r["set"] = "trial" if trial else "other"
            rows.append(r)
            if r["became"] == "made":
                d = C.dcfr100([r["game"]])[r["game"]] / float(r["range"])
                r["dcfr"] = f"{d:.1e}"
                r["became"] = "one player has no choice" if not choice else "DCFR is exact" if d <= 1e-10 else "size" if not 6 <= r["nodes"] <= 6000 else "kept"
                kept += r["became"] == "kept"
        print(kind, k, "tries,", kept, "kept", flush=True)
    with open(HOME / "games-trial.csv" if trial else GAMES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, D.FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def games(kind):
    rows = list(csv.DictReader(open(HOME / "games-trial.csv" if kind == "trial" else GAMES, encoding="utf-8")))
    out = [r for r in rows if r["set"] == kind and r["became"] == "kept"]
    turn = {id(r): sum(x["kind"] == r["kind"] for x in out[:i]) for i, r in enumerate(out)}
    out.sort(key=lambda r: turn[id(r)])                                              # one of each family in turn, so that a set that is ended early stays even
    if kind == "trial":                                                              # used trees of F4 besides
        old = [r for r in csv.DictReader(open(LABDIR / "results/f4-quiet-games.csv", encoding="utf-8")) if r["set"] in ("fresh", "large")]
        names = [r["name"] for r in old if r["set"] == "fresh"][3::8] + [r["name"] for r in old if r["set"] == "large"][:2]
        out += [dict(set="trial", kind=re.match("[a-z-]+", n)[0], name=n, game=n, nodes=v[0], range=repr(v[1])) for n, v in C.info(names).items()]
    return out


# ---------------------------------------------------------------- runs


def prices(game, nodes):
    """Seconds a pass of each rule of PRICES over that of a pass, the quicker of two runs of about 10 ms or more"""
    n = int(min(5000, max(30, 400_000 / nodes)))
    best = {}
    for _ in range(2):
        rows = list(csv.DictReader(C.lab("run", "--games", game, "--algos", ",".join(PRICES.values()), "--est", "full", "--steps", 2 * n, "--at", f"{n},{2 * n}", "--nc", "plain", "--jobs", 1).splitlines()))
        for k, rule in PRICES.items():
            at = {int(r["steps"]): float(r["seconds"]) for r in rows if r["rule"] == rule}
            first, last = min(w for w in at if w >= n), max(at)
            t = (at[last] - at[first]) / (last - first)                              # the clock of UC's checks counts them as steps
            best[k] = min(t, best.get(k, 9e9))
    a = best["pass"]
    t = {k: v / a for k, v in best.items()}
    out = dict(us=1e6 * a, n=n, half=t["half"], keep_uc=max(0, t["keep_uc"] - 1), keep=max(0, t["keep"] - 1))
    out["score"] = 2 * t["score"] - 1 - out["keep_uc"]                               # a tick of the clock there: (a pass + a scoring) / 2
    out["solve"] = max(0, 3 * t["solve"] - 1 - out["keep_uc"] - 2 * out["score"])    # (a pass + two scorings + the solving) / 3
    out["read"] = t["read"] - 1 - out["keep"]
    out["point"] = max(0, t["point"] - t["read"])
    if out["read"] < 0.004:                                                          # no checks were made: the run was exact
        out |= dict(score=None, solve=None, read=None, point=None)
    return {k: v if v is None or k == "n" else round(v, 4) for k, v in out.items()}


def run(kind, part, parts):
    have = {x["name"] for x in C.stored(f"runs-{kind}-*.jsonl", HOME)}
    for i, r in enumerate(games(kind)):
        if i % parts != part or r["name"] in have:
            continue
        size, nodes, t0, big = float(r["range"]), int(r["nodes"]), time.perf_counter(), int(r["nodes"]) > 6000
        p = prices(r["game"], nodes)
        most, end = (min(10_000, max(500, int(1.2e6 / p["us"] / 100) * 100)), 1e-8) if big else (10_000, 1e-10)   # large: no arm planned over 1.2 s
        got, direct = {}, {}
        for arms, cap in ((["uc", "quiet", "free"], most), (["half"], 300 if big else MOST["half"]), ([] if big else ["every"], MOST["every"])):
            if arms:
                got |= {a: x | dict(most=cap) for a, x in C.run(r["game"], size, arms, cap, end=end, after=100, at=sorted({*looks(cap), *C.schedule(1.5, cap)}), tag=f"{kind}-{part}").items()}
        last = min(most, max(got[a]["at"][-1] for a in ("uc", "quiet", "free")))        # the program's own seconds: without the log, which makes UC work a quarter more
        for a, x in C.run(r["game"], size, ["uc", "quiet", "free"], last, end=end, after=min(100, last - 1), at=looks(last), events=False, tag=f"{kind}-{part}").items():
            direct |= {a: x["sec"], a + "_at": x["at"]}
        C.add(HOME / f"runs-{kind}-{part}.jsonl", dict(name=r["name"], set=kind, kind=r["kind"], nodes=nodes, price=p, direct=direct, arms=got))
        print(f"{r['name'][:70]} ({nodes}): {time.perf_counter() - t0:.1f} s, pass {p['us']} us, ends at {({a: x['at'][-1] for a, x in got.items()})}", flush=True)


def more(kind):
    """The runs were ended once the last strategy was at 1e-10, sometimes before the run's next check. Its user would have gone on: so does this, to 3 times the length, then 12"""
    for r in C.stored(f"runs-{kind}-*.jsonl", HOME):
        r["price"] = {k: v if v is not None else 0 for k, v in r["price"].items()}
        for a in ("uc", "quiet", "free", "every"):
            x = r["arms"].get(a)
            if not x or x["at"][-1] >= x["most"]:
                continue
            tried = 0
            while tried < 2 and any(arrives(r, a, m, True)[1] is None for m in MARKS):
                last = min(x["most"], (3, 12)[tried] * x["at"][-1] + 200)
                size, game = next((float(g["range"]), g["game"]) for g in games(kind) if g["name"] == r["name"])
                r["arms"][a] = dict(x, events=C.run(game, size, [a], last, end=None, at=[last], tag=f"more-{kind}")[a]["events"])
                tried += 1
            if tried:
                left = [m for m in MARKS if arrives(r, a, m, True)[1] is None]
                C.add(HOME / f"more-{kind}.jsonl", dict(name=r["name"], arm=a, last=last, events=r["arms"][a]["events"]))
                print(r["name"][:60], a, "from", x["at"][-1], "to", last, "still not known:", left, flush=True)


def looks(most):
    """7% apart"""
    a = [1]
    while a[-1] < most:
        a.append(min(most, max(a[-1] + 1, int(a[-1] * 1.07))))
    return a


# ---------------------------------------------------------------- reading


def spent(r, a, passes, n):
    """Seconds, in passes, of `passes` passes with n = (own scorings or readings, points found)"""
    p = r["price"]
    if a == "half":
        return passes * p["half"]
    if a in ("free", "every"):
        return FREE * (passes * (1 + p["keep"]) + n[0] * p["read"] + n[1] * p["point"])
    checking = passes if a == "uc" else max(0, passes - 100)
    return passes + checking * p["keep_uc"] + n[0] * p["score"] + n[1] * p["solve"]


def counted(a, events):
    """[(scorings or readings, points found) up to and with each check]"""
    out, n, k, base = [], 0, 0, 99 if a == "quiet" else 0
    for i, e in enumerate(events):
        n += 1 if a in ("free", "every") else C.price(e, i == 0)
        k += e[0] - base >= 20                                                       # two snapshots, 10 passes apart
        base = base if e[2] == "check" else e[0]
        out.append((n, k))
    return out


def arrives(r, a, m, know):
    """(passes, seconds in passes) until the error is at most m and stays there, looks for free (know False), or until the user knows of a strategy that is (know True). (most + 1, None): never"""
    x, most = r["arms"][a], r["arms"][a]["most"]
    events = x.get("longer", x["events"]) if know else x["events"]                    # looks for free come from the run as it was, knowing from the run that went on
    tally = counted(a, events)
    if not know:
        w = C.reach(x["at"], C.best(x), m, most)
        if w > most:
            return most + 1, None
        free, n = a in ("free", "every", "half"), (0, 0)
        for i, (e, c) in enumerate(zip(events, tally)):
            if (e[0] if free else e[0] + c[0]) > w:
                break
            n = c
        passes = w if free else w - n[0]
        return passes, spent(r, a, passes, n)
    looks, p = 0.0, r["price"]
    if a in ("quiet", "half"):
        both = m < 1e-4                                                              # a coarse error is looked for at the average, a fine one at the average and the last strategy, as in F4's recount
        err = dict(zip(x["at"], C.best(x) if both else x["average"]))
        for n, t in enumerate(C.schedule(1.5, most), 1):
            if a == "quiet" and t >= 100:
                break
            looks = p["score"] * (2 if both else 1) * n
            if t > x["at"][-1]:
                return (t, spent(r, a, t, (0, 0)) + looks) if min(x["last"][-1], x["average"][-1]) <= m else (most + 1, None)
            if err[t] <= m:
                return t, spent(r, a, t, (0, 0)) + looks
        if a == "half":
            return most + 1, None
    for i, (e, n) in enumerate(zip(events, tally)):
        if i == 0 and e[6] is not None and e[6] <= m:
            return e[0], spent(r, a, e[0], (1, 0)) + looks
        seen = [e[3], e[4], e[5] if a in ("free", "every") or e[2] != "check" else None]
        if min((v for v in seen if v is not None), default=9) <= m:
            return e[0], spent(r, a, e[0], n) + looks
    if not events:                                                                   # the first yardstick was exact, so the run never checks again
        first = 100 if a == "quiet" else 1
        if min((b for t, b in zip(x["at"], C.best(x)) if t > first), default=9) <= m:
            return first, spent(r, a, first, (1, 0)) + looks
    return most + 1, None


def table(rows, know):
    out = {}
    for a in ARMS:
        if any(a not in r["arms"] for r in rows):
            continue
        for m in MARKS:
            v = [arrives(r, a, m, know) for r in rows]
            cap = [spent(r, a, r["arms"][a]["at"][-1], (0, 0)) for r in rows]
            out[a, m] = np.array([t for t, _ in v], float), np.array([s if s is not None else max(c, 1.0) for (_, s), c in zip(v, cap)]), np.array([s is None for _, s in v])
    return out


def ratio(T, a, b, m, k=1):
    """Medians of a over b with their band. A run that never arrives counts as slower than one that does, and as level with another that doesn't"""
    (x, y), (p, q) = (T[a, m][k], T[b, m][k]), (T[a, m][2], T[b, m][2])
    return np.where(p & q, 1.0, np.where(p, np.inf, np.where(q, 0.0, x / y)))


def read(kinds, first=False):
    say = []

    def tell(*x):
        say.append(" ".join(map(str, x)))
        print(say[-1])
    f = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*C.band(v))
    tell("# F7: all numbers\n\nuc, quiet (/warmup:100), half (half prediction), free (/freecheck), every (/freecheck:every). Seconds are in passes of the same tree, by its own prices. Medians with exact 95% bands. know: until the user knows; free looks: until the strategy is there.")
    for kind in kinds:
        R = C.stored(f"runs-{kind}-*.jsonl", HOME)
        if not R:
            continue
        on = {} if first else {(x["name"], x["arm"]): x["events"] for x in C.stored(f"more-{kind}.jsonl", HOME)}
        for r in R:
            for a, x in r["arms"].items():
                x["longer"] = on.get((r["name"], a), x["events"])
        tell(f"\n## {kind} ({len(R)} trees, {min(r['nodes'] for r in R)} to {max(r['nodes'] for r in R)} nodes)\n")
        blank = [r for r in R if r["price"]["score"] is None]
        for r in blank:
            r["price"] |= {k: float(np.median([x["price"][k] for x in R if x["price"][k] is not None and x not in blank])) for k in ("score", "solve", "read", "point")}
        tell(f"- trees without a price for a check, given the median: {len(blank)}")
        for k in ("half", "keep_uc", "score", "solve", "keep", "read", "point"):
            tell(f"- price of {k}, in passes: {f([r['price'][k] for r in R])}, quarters {np.quantile([r['price'][k] for r in R], [.25, .75]).round(3)}")
        for a in ("uc", "quiet", "free"):                                            # are the prices right?
            v = []
            for r in R:
                if r["direct"][a][-1] >= 0.005:
                    w, free = r["direct"][a + "_at"][-1], a == "free"
                    n = ([(0, 0)] + [c for e, c in zip(r["arms"][a]["events"], counted(a, r["arms"][a]["events"])) if (e[0] if free else e[0] + c[0]) <= w])[-1]
                    v.append(r["direct"][a][-1] * 1e6 / r["price"]["us"] / spent(r, a, w if free else w - n[0], n))
            tell(f"- the program's own seconds for a whole run over the priced ones, {a} ({len(v)} runs of 5 ms or more, log off): {f(v)}")
        K, F = table(R, True), table(R, False)
        if kind in ("fresh", "trial"):
            x, y = C.band(ratio(K, "free", "uc", 1e-6)), C.band(ratio(K, "free", "quiet", 1e-3))
            mf, mu = int(F["free", 1e-10][2].sum()), int(F["uc", 1e-10][2].sum())
            slow = {m: C.band(ratio(K, "free", "uc", m)) for m in (1e-3, 1e-6, 1e-10)}
            yes = [x[0] <= 0.9 and x[2] < 1, y[2] <= 1.05, mf - mu <= 0.02 * len(R)]
            no = [m for m, v in slow.items() if v[1] > 1]
            tell(f"\n**LINE: {'NO' if no else 'YES' if all(yes) else 'UNDECIDED'}** {yes} {no}: free over UC to 1e-6 {'{:.3f} [{:.3f}, {:.3f}]'.format(*x)}; free over quiet to 1e-3 {'{:.3f} [{:.3f}, {:.3f}]'.format(*y)}; missing at 1e-10 free {mf}, UC {mu}\n")
        if kind == "other":
            x, d = C.band(ratio(K, "free", "uc", 1e-6)), int(F["free", 1e-10][2].sum() - F["uc", 1e-10][2].sum())
            tell(f"\n**SECOND LINE: {'HOLDS' if x[2] < 1.25 and d <= 1 else 'FAILS' if x[1] > 1 or d > 3 else 'OPEN'}**: free over UC to 1e-6 {'{:.3f} [{:.3f}, {:.3f}]'.format(*x)}; missing more at 1e-10: {d}\n")
        for name, T in (("know", K), ("free looks", F)):
            tell(f"\n**{name}** | " + " | ".join(f"{m:.0e}" for m in MARKS) + " |\n|" + "---|" * 7)
            for a in ARMS:
                if (a, MARKS[0]) not in T:
                    continue
                tell(f"| {a}: median passes; seconds; never | " + " | ".join(f"{np.median(T[a, m][0]):.0f}; {np.median(T[a, m][1]):.0f}; {T[a, m][2].sum()}" for m in MARKS) + " |")
            for a, b in (("free", "uc"), ("free", "quiet"), ("free", "half"), ("every", "free"), ("quiet", "uc")):
                if a == "every" and ("every", MARKS[0]) not in T:
                    continue
                tell(f"| {a} over {b}, seconds | " + " | ".join(f(ratio(T, a, b, m)) for m in MARKS) + " |")
                if (a, b) in (("free", "uc"), ("free", "quiet"), ("every", "free")):
                    tell(f"| {a} over {b}, passes | " + " | ".join(f(ratio(T, a, b, m, 0)) for m in MARKS) + " |")
                    tell(f"| over 2 times quicker : slower, seconds | " + " | ".join("{}:{}".format(int((v < .5).sum()), int((v > 2).sum())) for v in (ratio(T, a, b, m) for m in MARKS)) + " |")
        for k in dict.fromkeys(r["kind"] for r in R):
            S = [r for r in R if r["kind"] == k]
            Ks, v = table(S, True), table(S, False)
            tell(f"- {k} ({len(S)}), know, seconds: free over UC to 1e-6 {f(ratio(Ks, 'free', 'uc', 1e-6))}; free over quiet to 1e-3 {f(ratio(Ks, 'free', 'quiet', 1e-3))}, to 1e-6 {f(ratio(Ks, 'free', 'quiet', 1e-6))}; never at 1e-10 (free looks) " + ", ".join(f"{a} {int(v[a, 1e-10][2].sum())}" for a in ("uc", "quiet", "free")))
        D = [r for r in R if r["nodes"] > 6000]
        for m in MARKS[:5] if D else []:
            S = {}
            for a in ("uc", "quiet", "free"):
                w = [C.reach(r["arms"][a]["at"], C.best(r["arms"][a]), m, r["arms"][a]["most"]) for r in D]
                S[a] = np.array([np.interp(t, r["direct"][a + "_at"], r["direct"][a]) if t <= r["arms"][a]["most"] else np.nan for t, r in zip(w, D)])
            ok = np.isfinite(S["uc"] + S["quiet"] + S["free"])
            q = lambda a, b: f((S[a] / S[b])[ok])
            tell(f"- the program's own seconds, free looks, to {m:.0e}: {ok.sum()} trees where all three arrive, together uc {S['uc'][ok].sum():.2f}, quiet {S['quiet'][ok].sum():.2f}, free {S['free'][ok].sum():.2f}" + (f"; free over uc {q('free', 'uc')}, free over quiet {q('free', 'quiet')}" if ok.sum() else ""))
    (HOME / "read-trial.txt" if kinds == ["trial"] else LABDIR / f"results/f7-read{'-first' if first else ''}.md").write_text("\n".join(say) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "draw":
        draw("trial" in sys.argv)
    elif what == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif what == "more":
        more(sys.argv[2])
    else:
        read(["trial"] if "trial" in sys.argv else ["fresh", "other", "large"], "first" in sys.argv)
