"""Topic 69: what the kept policies are worth            (C:/Users/Sam/.venvs/cfr-lab)

    python t69_score.py part OUT GAME.json STEM GAMENAME ARM       one part -> OUT.csv (a line a policy: error, open, hidden, drop, lead, gone), OUT-moves.csv (a line for each move that is gone at pass 300)
    python t69_score.py known                                      amendment 7: the same for arm a of topic 61's ten games, last weights -> HOME/known; prints gone, turned and back
    python t69_score.py check                                      against t68_score.py and dropped_moves.py on topic 61's stored policies, against its known numbers, and one policy with moves put in by hand

What each count means stands at the top of t69_core.py. The errors are t68_score.measure's, worth, leads and visits are dropped_moves.py's; both files are only called. Here is only: which moves are gone, turned and back.
A line of OUT-moves.csv: who, seed, place, move, p300 (chance at pass 300), visits300, lead300 (1 if it was the move of a lead at pass 300 already), good (the later passes, 400 to 1,000, at which it is the move of a lead, with +), p400 ... p1000.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t69_core as K
from t69_core import C

import numpy as np

import dropped_moves as M
import t68_score as S

MARKS = [K.GONE_AT, *K.LATER, K.LAST]
COLUMNS = ("err", "open", "hidden", "drop", "lead")


def stored(stem):
    """{(who, seed, pass): policy}"""
    m = json.load(open(f"{stem}.json"))
    x = np.fromfile(f"{stem}.f64").reshape(len(m["index"]), m["infosets"], m["actions"])
    return {tuple(i): p for i, p in zip(m["index"], x)}


def gone(g, q):
    """Places x moves: legal, under 0.1%, at a place with 10 visits or more"""
    n = g.visits(q, C.GAMES)
    return g.mask & (np.asarray(q) < K.LOW) & (n >= K.VISITS)[:, None], n


def leads(g, q):
    """Places x moves: the move of a lead (dropped_moves.dropped's `there` at its best move)"""
    _, lead, best, _, _ = M.dropped(g, q, C.GAMES, K.VISITS, K.LEAD, K.LOW)
    out = np.zeros((g.n, g.A), bool)
    out[np.flatnonzero(lead), best[lead]] = True
    return out


def moves(g, d, who, seed):
    """One line for each move that is gone at pass 300"""
    q = {t: d[who, seed, t] for t in MARKS}
    now, n = gone(g, q[K.GONE_AT])
    good = {t: leads(g, q[t]) for t in MARKS}
    return [dict(who=who, seed=seed, place=int(i), move=int(a), p300=q[K.GONE_AT][i, a], visits300=n[i], lead300=int(good[K.GONE_AT][i, a]), good="+".join(str(t) for t in MARKS[1:] if good[t][i, a]),
                 **{f"p{t}": q[t][i, a] for t in MARKS[1:]}) for i, a in zip(*np.nonzero(now))]


def turned(good, last=K.LATER[-1]):
    """Was it the move of a lead at a reading up to pass `last`?"""
    return any(int(t) <= last for t in str(good).split("+") if t not in ("", "nan"))


def count(lines, last=K.LATER[-1]):
    """(gone, turned, back) of such lines"""
    x = [r for r in lines if turned(r["good"], last)]
    return len(lines), len(x), sum(float(r[f"p{K.LAST}"]) >= K.BACK for r in x)


def write(path, head, lines):
    with open(f"{path}.tmp", "w", newline="\n") as f:
        f.write(",".join(head) + "\n")
        for r in lines:
            f.write(",".join(f"{r[c]:.17g}" if isinstance(r[c], float) else str(r[c]) for c in head) + "\n")
    os.replace(f"{path}.tmp", path)


HEAD = ["game", "arm", "who", "seed", "t", *COLUMNS, "gone"]
HEAD2 = ["game", "arm", "who", "seed", "place", "move", "p300", "visits300", "lead300", "good", *(f"p{t}" for t in MARKS[1:])]


def part(out, path, stem, name, arm, who=("net", "avg"), marks=K.KEPT):
    """`marks`: the passes whose errors are worked out"""
    g, h, d, rows, lines = M.Game(path), S.Game(path), stored(stem), [], []
    for w in who:
        for s in sorted({s for _, s, _ in d}):
            for t in marks:
                if (w, s, t) in d:
                    q = d[w, s, t]
                    r = S.measure(h, q[None])
                    rows.append(dict(game=name, arm=arm, who=w, seed=s, t=t, gone=int(gone(g, q)[0].sum()), **{c: float(r[c]) for c in COLUMNS}))
            lines += [dict(game=name, arm=arm, **{k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()}) for r in moves(g, d, w, s)]
    write(f"{out}-moves.csv", HEAD2, lines)
    write(f"{out}.csv", HEAD, rows)
    return rows, lines


def old_games():
    return C.draws(C.RESULTS / "t61-games.csv")


def known():
    """Topic 61's arm a, all ten games: gone, turned, back; and its hidden error at pass 1,000"""
    folder, total, wide = K.HOME / "known", np.zeros(3, int), np.zeros(3, int)
    folder.mkdir(exist_ok=True)
    print("game    gone  turned  back  (seed 1 + seed 2; up to pass 900)   with pass 1,000   drop of lead at 1,000   hidden, open")
    each = []
    for s in old_games():
        rows, lines = part(folder / f"{s}-a", C.json_of(s, home=K.T61), K.stem(s, "a", K.T61 / "parts"), s, "a", ("net",), (300, 1000))
        x, y = ([count([r for r in lines if r["seed"] == k], last) for k in (1, 2)] for last in (K.LATER[-1], K.LAST))
        end = [r for r in rows if r["t"] == K.LAST]
        total, wide = total + np.sum(x, 0), wide + np.sum(y, 0)
        each.append((*np.sum(x, 0), *(np.mean([r[c] for r in end]) for c in ("hidden", "open")), *(sum(r[c] for r in end) for c in ("drop", "lead"))))
        print(f"{s}  {x[0][0]:3}+{x[1][0]:<3} {x[0][1]:3}+{x[1][1]:<3} {x[0][2]:2}+{x[1][2]:<2}      {y[0][1]:3}+{y[1][1]:<3} {y[0][2]:2}+{y[1][2]:<2}      " + ", ".join(f"{r['drop']:.0f} of {r['lead']:.0f}" for r in end)
              + "      " + ", ".join(f"{each[-1][k]:.4f}" for k in (3, 4)))
    e = np.array(each)
    print(f"all ten: gone {total[0]}, turned {total[1]}, back {total[2]}; with pass 1,000: turned {wide[1]}, back {wide[2]}. Drop {e[:, 5].sum():.0f} of {e[:, 6].sum():.0f}. Hidden error, mean of ten games {e[:, 3].mean():.4f}, open {e[:, 4].mean():.4f}")


def check():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}")
    s = K.OLD
    path = C.json_of(s, home=K.T61)
    g, h = M.Game(path), S.Game(path)
    off, same, many, seen = 0.0, [], 0, {}
    for arm in ("a", "ta"):
        d = stored(K.stem(s, arm, K.T61 / "parts"))
        for (w, k, t), q in d.items():
            if t in (100, 300, 600, 1000):
                r, (drop, lead, best, _, n) = S.measure(h, q[None]), M.dropped(g, q, C.GAMES)
                off, many = max(off, abs(r["err"] - 2 * g.error(q)), abs(r["err"] - r["open"] - r["hidden"])), many + 1
                same.append((r["drop"], r["lead"]) == (drop.sum(), lead.sum()) == (leads(g, q)[np.asarray(q) < K.LOW].sum(), leads(g, q).sum()))
                same.append(drop.sum() == (gone(g, q)[0] & leads(g, q)).sum())
                seen[arm, w, k, t] = int(drop.sum())
    say("t68_score.py's errors against dropped_moves.py's", off < 1e-12, f"{many} stored policies, off by at most {off:.0e}")
    say("drop and lead: t68_score.py, dropped_moves.py and this file count the same", all(same), f"{sum(same)} of {len(same)}")
    say("topic 61's 68386-a at pass 1,000 has 28 and 32 dropped moves", [seen["a", "net", k, 1000] for k in (1, 2)] == [28, 32], str([seen["a", "net", k, 1000] for k in (1, 2)]))
    say("its table has none", [seen["ta", "net", k, 1000] for k in (1, 2)] == [0, 0])
    ok.append(by_hand(g, stored(K.stem(s, "a", K.T61 / "parts")), say))
    return all(ok)


def by_hand(g, d, say):
    """Readings made from one stored policy: a lead's move put at 0.05% or at 5% at pass 300, and at chosen chances later"""
    base = np.where(g.mask, 0.9 * d["net", 1, 1000] + 0.1 * g.mask / g.mask.sum(1, keepdims=True), 0)       # nothing is under 0.1%
    lead = leads(g, base)
    n = g.visits(base, C.GAMES)
    i, a = max(zip(*np.nonzero(lead)), key=lambda x: n[x[0]])                                               # the most visited lead

    def put(p):
        q = base.copy()
        q[i] = q[i] / (1 - q[i, a]) * (1 - p)
        q[i, a] = p
        return q
    cases, good = {}, []
    for name, first, rest, want in (("under 0.1%, back at 12%", 0.0005, [0.0005] * 6 + [0.12], (1, 1, 1)), ("under 0.1%, only 9% at the end", 0.0005, [0.0005] * 6 + [0.09], (1, 1, 0)), ("0.2% at pass 300: not gone", 0.002, [0.0005] * 7, (0, 0, 0)),
                                    ("had come back at pass 700, and went again", 0.0005, [0.0005] * 3 + [0.2] + [0.0005] * 3, (1, 1, 0))):
        x = {("net", 1, t): put(p) for t, p in zip(MARKS, [first, *rest])}
        lines = moves(g, x, "net", 1)
        cases[name] = count([r for r in lines if (r["place"], r["move"]) == (i, a)])
        good.append(cases[name] == want and len(lines) == want[0])
    say("moves put in by hand: gone, turned, back", all(good), str(cases))
    # turned only by the last reading: the lead is taken away before it by making the place's visits too few
    p, b = g.player[i], int(g.before[i])
    ok = True
    if b >= 0:
        rare = put(0.0005)
        j, c = divmod(b, g.A)
        rare[j] = rare[j] / (1 - rare[j, c]) * (1 - 1e-9)
        rare[j, c] = 1e-9                                                                                    # its player hardly ever goes there
        few = g.visits(rare, C.GAMES)[i]
        x = {("net", 1, t): put(0.0005) if t in (K.GONE_AT, K.LAST) else rare for t in MARKS}
        lines = [r for r in moves(g, x, "net", 1) if (r["place"], r["move"]) == (i, a)]
        ok = few < K.VISITS and count(lines) == (1, 0, 0) and count(lines, K.LAST) == (1, 1, 0)
        say("a lead that is only there at pass 1,000, or at a place hardly visited, doesn't count up to 900", ok, f"{few:.1e} visits before; up to 900 {count(lines)}, with 1,000 {count(lines, K.LAST)}")
        x = {k: rare if k[2] == K.GONE_AT else put(0.0005) for k in x}
        ok2 = not [r for r in moves(g, x, "net", 1) if (r["place"], r["move"]) == (i, a)]
        say("a place under 10 visits at pass 300 has no gone moves", ok2)
        ok = ok and ok2
    else:
        say("the most visited lead has an earlier decision", False)
        ok = False
    say("reading the passes: 400+1000, 1000, none", [turned(x) for x in ("400+1000", "1000", "", "900", float("nan"))] == [True, False, False, True, False] and turned("1000", 1000) and not turned("", 1000))
    return all(good) and ok


if __name__ == "__main__":
    C.settle()
    what, *rest = sys.argv[1:]
    good = dict(part=part, known=known, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(good is False)
