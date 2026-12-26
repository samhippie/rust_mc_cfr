"""Follow-up F8 of topic 72: scores, the lines, what stands beside them, and the second count            (C:/Users/Sam/.venvs/cfr-lab)

    python f8_read.py test        every line from both sides and every pair of outcomes, on made-up numbers
    python f8_read.py stored      topic 72's own runs alone: against results/t72-learned.csv and the analysis session's mending test. Needs no training
    python f8_read.py score       every kept policy of the parts that are there, and of the stored ones -> results/f8-scores.csv; the mending test and pure play -> results/f8-look.csv
    python f8_read.py verdict     from these two -> results/f8-verdicts.json, and the numbers beside the lines
    python f8_read.py recount     the second count: errors, mending and verdicts from the raw files by t71_recount.py's recursion and plain Python
    python f8_read.py play        seen afterwards, no line reads it: which cards the networks bid on Goofspiel along the most likely line of play, and how likely that line is, at passes 100 (last weights), 300 and 1,000 (averaged ones)

SIZES are Goofspiel's own payoffs (a win is about 1) for Goofspiel and payoffs of range 2 for dice, both seats together. An ERROR of a run is the mean of passes 800, 900, 1,000 and both seeds, averaged weights. A RATIO is the arm's error over the
stored network's on the same game; over games the geometric mean.

THE LINES (plan, amendments 5 to 7 and the answer to them). All limits count as reached at the value itself, but for "over"
  S on Goofspiel   whole error. NO VERDICT if S's tables are over 0.3 on average (plain mean of the eight games). Else CURES at a ratio of 0.25 or less, DOESN'T at 0.7 or more, else BETWEEN
  R on Goofspiel   whole error. CURES at 0.25 or less. At 0.7 or more DOESN'T, but NO VERDICT ("too slow to tell") if its error has fallen by over a fifth from pass 500, or from pass 800, to pass 1,000. Else BETWEEN
                   the error at a pass is the plain mean over the eight games and both seeds, as in amendment 6's 0.90 and 1.17 for the stored networks
  S on dice        NOT CURED at a hidden ratio of 0.7 or more, or a whole ratio of 1 or more, whatever the other one says. CURED at hidden 0.25 or less and whole 0.7 or less. Else BETWEEN. Hidden errors under 0.002 count as 0.002
THE ROW is read from both words on Goofspiel; with a `between` or `no verdict` in either there are only sizes. If S's word on dice isn't the one on Goofspiel, the sentence is said of Goofspiel alone.
S'S TABLE beside the stored table, said whatever the row is: worse at a ratio of whole errors of 1.25 or more, better at 0.8 or less, else about the same.

BESIDE THE LINES
  mended      pass 1,000, averaged weights, as in checks/t72_mend.py: the whole error left when the stored table's play of the same seed is put in at the places with under 1,000 visits a pass in the network's own play (`rare`), and at all others (`common`)
  pure        pass 1,000: of the decisions that come up at places where the stored table of the same seed gives no move 90%, the share where the arm gives one move over 99% (`mixing_pure`); the same over all decisions with a choice (`pure`)
"""

import json
import math
import random
import statistics
import sys

sys.dont_write_bytecode = True
import f8_run as F
import t71_core as C
import t72_core as K

READ, SEEDS, RARE, LOW = (800, 900, 1000), K.SEEDS, 1000, 0.002
CURES, NOT, TABLE, FALL, NOTE = 0.25, 0.7, 0.3, 0.2, "Goofspiel in its own payoffs (a win is about 1), dice in payoffs of range 2"
ROWS = {("cures", "doesn't"): "Pulls must fit the stakes. We propose to read a decision's worth over the pull at 6v6",
        ("doesn't", "cures"): "The steps. Watch how far play moves a pass",
        ("cures", "cures"): "A fault of this setting, not of networks. The claim gets that scope",
        ("doesn't", "doesn't"): "Neither. The warning stays for games without luck, and a second kind of learner (batch 10) is tried on Goofspiel, too"}
SIZES = "Sizes only, no sentence about the cause"
FAMILY = {"G": "goofspiel", "D4": "dice"}


# ---------------------------------------------------------------- the lines


def gm(x):
    return math.exp(statistics.fmean(map(math.log, x)))


def word_s(ratio, table):
    return "no verdict" if table > TABLE else "cures" if ratio <= CURES else "doesn't" if ratio >= NOT else "between"


def word_r(ratio, at500, at800, at1000):
    if ratio >= NOT:
        return "no verdict" if at1000 < (1 - FALL) * at500 or at1000 < (1 - FALL) * at800 else "doesn't"
    return "cures" if ratio <= CURES else "between"


def word_dice(hidden, whole):
    return "doesn't" if hidden >= NOT or whole >= 1 else "cures" if hidden <= CURES and whole <= NOT else "between"


def says(s, r, dice):
    """dice: None if they weren't run"""
    row = ROWS.get((s, r), SIZES)
    if row == SIZES or dice == s:
        return row
    return f"{row}. Said of Goofspiel alone: " + ("dice weren't run" if dice is None else f"on dice S's word is `{dice}`")


def beside_table(ratio):
    return "worse than the stored table: the pull costs a table" if ratio >= 1.25 else "better than the stored table: the pull helps any learner here, not networks alone" if ratio <= 0.8 else "about as good as the stored table"


def judge(d):
    """d: {(family, arm, player): {column: [one number a game]}} with whole, hidden, and at500, at800, at1000 (whole errors at one pass) -> everything the lines read"""
    out, base = {}, d["goofspiel", "stored", "net"]
    ratio = lambda x, y, c="whole", low=0.0: [max(a, low) / max(b, low) for a, b in zip(x[c], y[c], strict=True)]      # noqa: E731
    s, t = d["goofspiel", "S", "net"], d["goofspiel", "S", "table"]
    each = ratio(s, base)
    out["S"] = dict(word=word_s(gm(each), statistics.fmean(t["whole"])), ratio=gm(each), games=each, table=statistics.fmean(t["whole"]))
    r = d["goofspiel", "R", "net"]
    each, at = ratio(r, base), [statistics.fmean(r[c]) for c in ("at500", "at800", "at1000")]
    out["R"] = dict(word=word_r(gm(each), *at), ratio=gm(each), games=each, at500=at[0], at800=at[1], at1000=at[2])
    if ("dice", "S", "net") in d:
        n, b = d["dice", "S", "net"], d["dice", "stored", "net"]
        h, w = ratio(n, b, "hidden", LOW), ratio(n, b)
        out["dice"] = dict(word=word_dice(gm(h), gm(w)), hidden=gm(h), whole=gm(w), hidden_games=h, whole_games=w)
    out["says"] = says(out["S"]["word"], out["R"]["word"], out["dice"]["word"] if "dice" in out else None)
    out["tables"] = {}
    for f in ("goofspiel", "dice"):
        if (f, "S", "table") in d:
            x = ratio(d[f, "S", "table"], d[f, "stored", "table"])
            out["tables"][f] = dict(ratio=gm(x), says=beside_table(gm(x)), games=x, error=statistics.fmean(d[f, "S", "table"]["whole"]), stored=statistics.fmean(d[f, "stored", "table"]["whole"]))
    return out


# ---------------------------------------------------------------- scores


def parts():
    """[(family, seed of the game, game, arm, player)] of the stored runs and of all that are there"""
    out = []
    for kind in ("G", "D4"):
        for s, g in F.games(kind):
            out += [(FAMILY[kind], s, g, "stored", p) for p in ("net", "table")]
            out += [(FAMILY[kind], s, g, a, p) for a in F.ARMS for p in F.ARMS[a] if F.there(F.stem(g, a, p))]
    return out


def score(only=()):
    import numpy as np
    import t71_score as S
    rows, looks, turn, last = [], [], C.Turn(), None
    for family, s, game, arm, player in parts():
        if only and arm not in only:
            continue
        turn.piece(4)
        if game != last:
            h, g, last = S.S.Game(str(F.file(game))), S.M.Game(str(F.file(game))), game
            k, choice, ok = S.unit(g), g.mask.sum(1) > 1, h.ok[:, :, None]
            table = S.stored(F.stem(game, "stored", "table"))
            whole = lambda p: k * float(h.errors(np.where(h.ok, p, 0)[:, :, None], ok)[0][0])      # noqa: E731, B023
        d = S.stored(F.stem(game, arm, player))
        assert len(d) == 38
        key = dict(family=family, seed_of=s, game=game, arm=arm, player=player)
        rows += [dict(key, who=w, seed=x, t=t, **{c: v for c, v in S.measure(h, g, p).items() if c in ("err", "open", "hidden", "drop", "lead")}) for (w, x, t), p in d.items()]
        for x in SEEDS:
            p, q = d["avg", x, 1000], table["avg", x, 1000]
            n = g.visits(p, S.GAMES)
            rare, mixing = (n < RARE)[:, None], choice & (q.max(1) < 0.9)
            sure = p.max(1) > 0.99
            looks.append(dict(key, seed=x, whole=whole(p), mended_rare=whole(np.where(rare, q, p)), mended_common=whole(np.where(rare, p, q)), rare_places=float(rare.mean()),
                              pure=float(n[choice & sure].sum() / n[choice].sum()), mixing=float(n[mixing].sum() / n[choice].sum()), mixing_pure=float(n[mixing & sure].sum() / n[mixing].sum()) if n[mixing].sum() > 0 else math.nan))
    turn.end()
    return rows, looks


def save():
    rows, looks = score()
    C.table(C.RESULTS / "f8-scores.csv", rows)
    C.table(C.RESULTS / "f8-look.csv", looks)
    print(f"{len(rows)} policies scored, {len(looks)} looked at; {C.spent():.0f} core-seconds")


def gather(rows, who="avg", seeds=SEEDS):
    """The rows of a scores table -> what `judge` reads. Every game of a family has to be there"""
    x, d = {}, {}
    for r in rows:
        if r["who"] == who and int(r["seed"]) in seeds:
            x.setdefault((r["family"], r["arm"], r["player"]), {}).setdefault(int(r["seed_of"]), {})[int(r["seed"]), int(r["t"])] = (float(r["err"]), float(r["hidden"]))
    want = {FAMILY[k]: [s for s, _ in F.games(k)] for k in FAMILY}
    for key, g in x.items():
        if sorted(g) != sorted(want[key[0]]):
            print(f"{key}: {len(g)} of {len(want[key[0]])} games, not read")
            continue
        over = lambda ts, i: [statistics.fmean(g[s][x, t][i] for x in seeds for t in ts) for s in want[key[0]]]      # noqa: E731, B023
        d[key] = dict(whole=over(READ, 0), hidden=over(READ, 1), at500=over((500,), 0), at800=over((800,), 0), at1000=over((1000,), 0))
    return d


def verdict():
    rows = C.rows_of(C.RESULTS / "f8-scores.csv")
    d = gather(rows)
    out = judge(d)
    f = lambda x: " ".join(f"{v:.3f}" for v in x)      # noqa: E731
    print(NOTE)
    s, r = out["S"], out["R"]
    print(f"S on Goofspiel: {s['word']}. Ratio {s['ratio']:.4f}; its tables' mean error {s['table']:.4f}. By game {f(s['games'])}")
    print(f"R on Goofspiel: {r['word']}. Ratio {r['ratio']:.4f}; error at pass 500, 800, 1,000: {r['at500']:.4f}, {r['at800']:.4f}, {r['at1000']:.4f}. By game {f(r['games'])}")
    if "dice" in out:
        x = out["dice"]
        print(f"S on dice: {x['word']}. Hidden {x['hidden']:.4f}, whole {x['whole']:.4f}. By game hidden {f(x['hidden_games'])}, whole {f(x['whole_games'])}")
    for k, x in out["tables"].items():
        print(f"S's table on {k}: {x['says']}. Ratio {x['ratio']:.3f} ({x['error']:.4f} against {x['stored']:.4f}); by game {f(x['games'])}")
    print("says:", out["says"])
    # beside the lines
    out["note"], out["beside"] = NOTE, {}
    print("\nbeside the lines (seen afterwards)")
    for name, more in (("last weights", dict(who="net")), ("seed 1", dict(seeds=(1,))), ("seed 2", dict(seeds=(2,)))):
        x = judge(gather(rows, **more))
        out["beside"][name] = dict(S=x["S"]["word"], R=x["R"]["word"], S_ratio=x["S"]["ratio"], R_ratio=x["R"]["ratio"], **(dict(dice=x["dice"]["word"], dice_hidden=x["dice"]["hidden"], dice_whole=x["dice"]["whole"]) if "dice" in x else {}))
        print(f"  {name}: " + ", ".join(f"{k} {v if isinstance(v, str) else round(v, 3)}" for k, v in out["beside"][name].items()))
    for a in "SR":
        g = out[a]["games"]
        x = [gm(g[:i] + g[i + 1:]) for i in range(len(g))]
        out["beside"][f"{a} without one game"] = [min(x), max(x)]
        print(f"  {a} without one game: {min(x):.3f} to {max(x):.3f}")
    look, keys = C.rows_of(C.RESULTS / "f8-look.csv"), sorted(d, key=lambda k: (k[0] != "goofspiel", k[1] != "stored", k[1], k[2]))
    print("  means over games and seeds        whole   open  hidden | pass 1,000: as it is, the table's play at rare places, at the others | pure, pure where the stored table mixes")
    for key in keys:
        z = [r for r in rows if (r["family"], r["arm"], r["player"], r["who"]) == (*key, "avg")]
        x, y = [r for r in z if int(r["t"]) in READ], [r for r in look if (r["family"], r["arm"], r["player"]) == key]
        m = {c: statistics.fmean(float(r[c]) for r in x) for c in ("err", "open", "hidden", "drop", "lead")} | {c: statistics.fmean(float(r[c]) for r in y) for c in ("whole", "mended_rare", "mended_common", "pure")}
        mixed = [float(r["mixing_pure"]) for r in y if r["mixing_pure"] != "nan"]
        m |= dict(mixing_pure=statistics.fmean(mixed) if mixed else None, by_pass={t: statistics.fmean(float(r["err"]) for r in z if int(r["t"]) == t) for t in sorted({int(r["t"]) for r in z})})
        out["beside"][" ".join(key)] = m
        print(f"  {' '.join(key):26} {m['err']:9.4f} {m['open']:7.4f} {m['hidden']:7.4f} | {m['whole']:.4f} {m['mended_rare']:.4f} {m['mended_common']:.4f} | {m['pure']:.3f} {m['mixing_pure'] if mixed else math.nan:.3f}   by pass " + " ".join(f"{t}:{v:.3f}" for t, v in m["by_pass"].items()))
    C.write(C.RESULTS / "f8-verdicts.json", json.dumps(out, indent=1) + "\n")


def stored():
    """Topic 72's runs through this file's scores"""
    ok, (rows, looks) = [], score(("stored",))
    theirs = {(r["game"], r["player"], r["who"], r["seed"], r["t"]): r for r in C.rows_of(C.RESULTS / "t72-learned.csv")}
    mine = [r for r in rows if r["t"] in READ]
    off = max(abs(r[c] - float(theirs[r["game"], r["player"], r["who"], str(r["seed"]), str(r["t"])][c])) for r in mine for c in ("err", "open", "hidden", "drop", "lead"))
    ok.append(off < 1e-12 and len(mine) == 12 * 2 * 12)
    print(f"{'ok  ' if ok[-1] else 'FAIL'} {len(mine)} policies of topic 72 as in t72-learned.csv, off by at most {off:.0e}")
    d = gather(rows)
    for key, x in d.items():
        print(f"  {' '.join(key):26}" + "  ".join(f"{c} {statistics.fmean(v):.4f} (geometric {gm(v):.4f})" for c, v in x.items() if min(v) > 0))
    for f, p in (("goofspiel", "net"), ("goofspiel", "table"), ("dice", "net")):
        x = [r for r in looks if (r["family"], r["player"]) == (f, p)]
        print(f"  {f} {p}: " + "  ".join(f"{c} {statistics.fmean(r[c] for r in x):.3f}" for c in ("whole", "mended_rare", "mended_common", "rare_places", "pure", "mixing", "mixing_pure")))
        if (f, p) == ("goofspiel", "net"):
            for a, b in zip(x[::2], x[1::2]):
                print(f"    {a['seed_of']}: as it is {(a['whole'] + b['whole']) / 2:.2f}, mended at rare places {(a['mended_rare'] + b['mended_rare']) / 2:.2f}, at the others {(a['mended_common'] + b['mended_common']) / 2:.2f}, rare {a['rare_places'] / 2 + b['rare_places'] / 2:.2f}, pure {(a['pure'] + b['pure']) / 2:.2f}")
    return all(ok)


# ---------------------------------------------------------------- the second count


def recount():
    """Everything the verdicts read, from the raw files: t71_recount.py's recursion over a player's own decisions; no array program, none of the scores above"""
    import t71_recount as R
    turn, off, n, wholes = C.Turn(), {}, 0, {}
    first = {(r["game"], r["arm"], r["player"], int(r["seed"]), int(r["t"])): r for r in R.lines_of(C.RESULTS / "f8-scores.csv") if r["who"] == "avg"}
    look = {(r["game"], r["arm"], r["player"], int(r["seed"])): r for r in R.lines_of(C.RESULTS / "f8-look.csv")}

    def differ(name, a, b):
        off[name] = max(off.get(name, 0.0), abs(a - float(b)))
    whole = lambda g, q: sum(g.answer(q, p, g.legal, g.paths(q)) for p in (0, 1))      # noqa: E731
    for family, s, game, arm, player in parts():
        turn.piece(8)
        g, st = R.Game(F.file(game)), F.stem(game, arm, player)
        for seed in SEEDS:
            for t in (500, *READ):
                q = R.policy(st, ("avg", seed, t))
                paths, few = g.paths(q), [[a for a in l if q[i][a] >= 1e-3] for i, l in enumerate(g.legal)]
                a, b = (sum(g.answer(q, p, l, paths) for p in (0, 1)) for l in (g.legal, few))
                wholes[family, arm, player, s, seed, t] = a, a - b
                differ("whole", a, first[game, arm, player, seed, t]["err"])
                differ("hidden", a - b, first[game, arm, player, seed, t]["hidden"])
                n += 1
            table, visits = R.policy(F.stem(game, "stored", "table"), ("avg", seed, 1000)), g.visits(g.paths(q))      # q is pass 1,000's
            r = look[game, arm, player, seed]
            differ("mended at rare places", whole(g, [y if v < 1000 else x for x, y, v in zip(q, table, visits)]), r["mended_rare"])
            differ("mended at the others", whole(g, [x if v < 1000 else y for x, y, v in zip(q, table, visits)]), r["mended_common"])
            here = [(v, max(x), max(y)) for x, y, v, l in zip(q, table, visits, g.legal) if len(l) > 1]
            differ("pure", sum(v for v, x, _ in here if x > 0.99) / sum(v for v, _, _ in here), r["pure"])
            if at := sum(v for v, _, y in here if y < 0.9):
                differ("pure where the table mixes", sum(v for v, x, y in here if x > 0.99 and y < 0.9) / at, r["mixing_pure"])
    turn.end()
    good = max(off.values()) < 1e-9
    print(f"{'ok  ' if good else 'FAIL'} {n} policies again; the largest differences: " + ", ".join(f"{k} {v:.0e}" for k, v in off.items()))
    # the verdicts once more, in logs of base 2
    said = json.loads((C.RESULTS / "f8-verdicts.json").read_text())

    def error(family, arm, player, s, i=0, ts=READ):
        return sum(wholes[family, arm, player, s, x, t][i] for x in SEEDS for t in ts) / len(ts) / 2

    def ratio(family, arm, i=0, low=0.0, player="net"):
        seeds = sorted({k[3] for k in wholes if k[0] == family})
        return 2 ** (sum(math.log2(max(low, error(family, arm, player, s, i)) / max(low, error(family, "stored", player, s, i))) for s in seeds) / len(seeds))
    eight = sorted({k[3] for k in wholes if k[0] == "goofspiel"})
    checks = [(said["S"]["ratio"], ratio("goofspiel", "S")), (said["R"]["ratio"], ratio("goofspiel", "R")), (said["S"]["table"], sum(error("goofspiel", "S", "table", s) for s in eight) / 8),
              *((said["R"][f"at{t}"], sum(error("goofspiel", "R", "net", s, ts=(t,)) for s in eight) / 8) for t in (500, 800, 1000)), (said["tables"]["goofspiel"]["ratio"], ratio("goofspiel", "S", player="table"))]
    if "dice" in said:
        checks += [(said["dice"]["hidden"], ratio("dice", "S", 1, 0.002)), (said["dice"]["whole"], ratio("dice", "S")), (said["tables"]["dice"]["ratio"], ratio("dice", "S", player="table"))]
    far = max(abs(a - b) for a, b in checks)
    print(f"{'ok  ' if far < 1e-9 else 'FAIL'} the {len(checks)} numbers of the lines and tables, off by {far:.0e} at most: " + ", ".join(f"{b:.4f}" for _, b in checks))
    return good and far < 1e-9


def play():
    import numpy as np
    import t71_score as S
    turn, counts = C.Turn(), {}
    for s, game in F.games("G"):
        turn.piece(5)
        g = S.M.Game(str(F.file(game)))
        for arm in ("stored", "R", "S"):
            d, text = S.stored(F.stem(game, arm, "net")), []
            for x in SEEDS:
                for who, t in (("net", 100), ("avg", 300), ("avg", 1000)):
                    p = np.where(g.mask, d[who, x, t], 0)
                    f, reach = g.plans(p)
                    chance = g.chance * reach[0] * reach[1]                 # of every ending; the game has no chance of its own but the noise in the payoffs
                    e = int(chance.argmax())
                    way = ["".join(str(int(a % g.A) + 1) for a in w[e] if a < g.none) for w in g.way]
                    text.append(f"{'last' if who == 'net' else 'avg'} {t} {way[0]}/{way[1]} {chance[e] / chance.sum():.2f}")
                    counts.setdefault((arm, who, t), []).append((way[0], way[1], float(chance[e] / chance.sum())))
            print(f"{s} {arm:6} " + " | ".join(text), flush=True)
    turn.end()
    for (arm, who, t), x in counts.items():
        ways = {}
        for a, b, _ in x:
            ways[f"{a}/{b}"] = ways.get(f"{a}/{b}", 0) + 1
        print(f"{arm:6} {who} {t:4}: the line's chance is {statistics.fmean(c for *_, c in x):.2f} on average, over 0.9 in {sum(c > 0.9 for *_, c in x)} of {len(x)} runs; " + ", ".join(f"{k} {v}x" for k, v in sorted(ways.items(), key=lambda y: -y[1])[:4]))
    d = gather(C.rows_of(C.RESULTS / "f8-scores.csv"))
    for f in ("goofspiel", "dice"):
        for a in ("stored", "S"):
            print(f"{f} {a}: the network's whole error over the table's, geometric mean {gm([x / y for x, y in zip(d[f, a, 'net']['whole'], d[f, a, 'table']['whole'])]):.2f}")


# ---------------------------------------------------------------- made-up numbers


def made(s=0.1, r=1.0, hidden=0.1, whole=0.5, table=0.06, at=(1.0, 1.0, 1.0), dice=True, stored_table=0.06):
    """A family where every game stands in these ratios"""
    base = [0.4, 0.8, 1.0, 2.5, 0.9, 1.1, 0.5, 1.9]
    x = lambda w, h=None, a=(1, 1, 1): dict(whole=w, hidden=h or w, at500=[v * a[0] for v in w], at800=[v * a[1] for v in w], at1000=[v * a[2] for v in w])      # noqa: E731
    d = {("goofspiel", "stored", "net"): x(base), ("goofspiel", "S", "net"): x([s * v for v in base]), ("goofspiel", "R", "net"): x([r * v for v in base], a=at), ("goofspiel", "S", "table"): x([table] * 8), ("goofspiel", "stored", "table"): x([stored_table] * 8)}
    if dice:
        h = [0.09, 0.16, 0.12, 0.11]
        d |= {("dice", "stored", "net"): x([0.2] * 4, h), ("dice", "S", "net"): x([0.2 * whole] * 4, [hidden * v for v in h]), ("dice", "S", "table"): x([0.04] * 4), ("dice", "stored", "table"): x([0.04] * 4)}
    return d


def test():
    ok = []

    def expect(text, got, want):
        ok.append(got == want)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {text}: {got}{'' if ok[-1] else f', expected {want}'}")
    w = lambda k, **m: judge(made(**m))[k]["word"]      # noqa: E731
    expect("S at 0.2499, 0.2501, 0.6999, 0.7001", [w("S", s=x) for x in (0.2499, 0.2501, 0.6999, 0.7001)], ["cures", "between", "between", "doesn't"])
    expect("S cured, between or not with its tables at 0.2999 and 0.3001", [w("S", s=x, table=y) for x in (0.1, 0.5, 1.0) for y in (0.2999, 0.3001)], ["cures", "no verdict", "between", "no verdict", "doesn't", "no verdict"])
    expect("R at 0.2499, 0.2501, 0.6999, 0.7001", [w("R", r=x) for x in (0.2499, 0.2501, 0.6999, 0.7001)], ["cures", "between", "between", "doesn't"])
    expect("R at 1, fallen since pass 500 by 19.9% and 20.1%", [w("R", at=(1, 0.9, x)) for x in (0.801, 0.799)], ["doesn't", "no verdict"])
    expect("R at 1, fallen since pass 800 by 19.9% and 20.1%", [w("R", at=(0.5, 1, x)) for x in (0.801, 0.799)], ["doesn't", "no verdict"])
    expect("R at 0.1 and at 0.5, still falling", [w("R", r=x, at=(2, 1.5, 1)) for x in (0.1, 0.5)], ["cures", "between"])
    expect("exactly at the limits", [word_s(0.25, 0.3), word_s(0.7, 0.3), word_r(0.25, 1, 1, 1), word_r(0.7, 1, 1, 1), word_dice(0.25, 0.7), word_dice(0.7, 0.1), word_dice(0.1, 1.0)], ["cures", "doesn't", "cures", "doesn't", "cures", "doesn't", "doesn't"])
    cases = [(0.2, 0.6, "cures"), (0.2, 0.8, "between"), (0.2, 1.1, "doesn't"), (0.5, 0.6, "between"), (0.5, 0.8, "between"), (0.5, 1.1, "doesn't"), (0.8, 0.6, "doesn't"), (0.8, 0.8, "doesn't"), (0.8, 1.1, "doesn't")]
    expect("dice, hidden and whole, all nine", [w("dice", hidden=a, whole=b) for a, b, _ in cases], [c for _, _, c in cases])
    d = made()
    d["dice", "S", "net"]["hidden"] = [0.0] * 4
    expect("dice, hidden error 0 counts as 0.002", round(judge(d)["dice"]["hidden"], 6), round(gm([0.002 / v for v in (0.09, 0.16, 0.12, 0.11)]), 6))
    # every pair of outcomes, and every word on dice
    s_ = {"cures": dict(s=0.1), "doesn't": dict(s=1.0), "between": dict(s=0.5), "no verdict": dict(s=0.1, table=0.4)}
    r_ = {"cures": dict(r=0.1), "doesn't": dict(r=1.0), "between": dict(r=0.5), "no verdict": dict(r=1.0, at=(2, 1.5, 1))}
    d_ = {"cures": dict(hidden=0.1, whole=0.5), "doesn't": dict(hidden=1.0, whole=1.0), "between": dict(hidden=0.5, whole=0.8), None: dict(dice=False)}
    for (a, x) in s_.items():
        for (b, y) in r_.items():
            got = {c: judge(made(**x, **y, **z))["says"] for c, z in d_.items()}
            row = ROWS.get((a, b), SIZES)
            want = {c: row if row == SIZES or c == a else f"{row}. Said of Goofspiel alone: " + ("dice weren't run" if c is None else f"on dice S's word is `{c}`") for c in d_}
            ok.append(got == want and (row == SIZES) == (a in ("between", "no verdict") or b in ("between", "no verdict")))
            print(f"{'ok  ' if ok[-1] else 'FAIL'} S {a}, R {b}: {row}" + ("" if row == SIZES else f" | with dice {', '.join(repr(c) for c in d_ if c != a)}: said of Goofspiel alone"))
    expect("S's table at 1.26, 1.24, 0.81 and 0.79 of the stored one", [judge(made(table=0.06 * x))["tables"]["goofspiel"]["says"].split(" ")[0] for x in (1.26, 1.24, 0.81, 0.79)], ["worse", "about", "about", "better"])
    d = made()
    d["goofspiel", "S", "net"]["whole"][3] *= 100
    expect("one game 100 times worse: the geometric mean grows by 100^(1/8)", round(judge(d)["S"]["ratio"] / 0.1, 6), round(100 ** 0.125, 6))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(test=test, stored=stored, score=save, verdict=verdict, recount=recount, play=play)
    if what not in stages:
        sys.exit(__doc__)
    C.begin(f"read {what}")
    if what in ("test", "verdict"):
        with C.lock(20):
            good = stages[what]()
    else:
        good = stages[what]()
    sys.exit(good is False)
