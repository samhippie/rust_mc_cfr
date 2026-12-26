"""Follow-up F6: counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f6_recount.py test     two of topic 69's stored runs against its scores, and the readings from the plan's words
    python experiments/f6_recount.py          the rate and the reading from the kept policies, against results/f6-scores.csv and f6-verdicts.json

Shares no reader, scorer or verdict code with t69_score.py, t69_verdict.py and f6_verdict.py: plain Python; the games are walked by topic 69's second counter (t69_recount.py). Arm a and the plain table are counted anew, too."""

import csv
import json
import sys

sys.dont_write_bytecode = True
import f6_core as F
import t69_recount as T

K = F.K


def one(rules, q):
    """whole, open, hidden error and the moves under 0.1% at places with 10 visits or more"""
    look = rules.look(q)
    whole, open_ = rules.loses(q), rules.loses(q, 0.001)
    return dict(err=whole, open=open_, hidden=whole - open_, gone=sum(q[i * rules.width + a] < 0.001 for i, (n, _) in look.items() if n >= 10 for a in rules.moves[i]))


def split(rules, q):
    """{bin: [places, moves, gone, leads, dropped, open error, hidden error]}, the errors place by place: the player's own way there x (best move - what the mix brings), before a perfect answer"""
    look, (come, make) = rules.look(q), rules.way(q)
    lead, lost = rules.best(look), {}
    for least in (0.001, 0.0):
        for p in (0, 1):
            _, pays = rules.straight(make, p)
            for i in reversed(rules.down[p]):
                k = [i * rules.width + a for a in rules.moves[i]]
                top = max(pays.get(j, 0.0) for j in k if q[j] >= least)
                lost[least, i] = come[i] * (top - sum(q[j] * pays.get(j, 0.0) for j in k))
                up = rules.from_[i] if rules.from_[i] >= 0 else None
                pays[up] = pays.get(up, 0.0) + top
    out = {}
    for i, (n, _) in look.items():
        x = out.setdefault("under 10" if n < 10 else "10 to 100" if n < 100 else "100 to 1,000" if n < 1000 else "over 1,000", [0] * 7)
        low = [q[i * rules.width + a] < 0.001 for a in rules.moves[i]]
        y = 1, len(low), sum(low) if n >= 10 else 0, i in lead, i in lead and q[i * rules.width + lead[i]] < 0.001, lost[0.001, i], lost[0.0, i] - lost[0.001, i]
        x[:] = [u + v for u, v in zip(x, y)]
    return out


def words(a, x, table, c=None):
    """The table of readings, row by row, from the plan's words. Pairs (open, hidden), and moves"""
    if x["open"] > 2 * a["open"]:
        return "no verdict"
    share = x["hidden"] / a["hidden"]
    if 0.25 < share < 0.6:
        return "undecided"
    if share <= 0.25:
        return "learned too slowly" if 2 * x["gone"] < table["gone"] else "isn't what protects"
    if c is None:
        return "control is due"
    clean, bad = c["hidden"] / a["hidden"] <= 0.25, c["hidden"] / a["hidden"] >= 0.6
    if c["open"] > 2 * a["open"] or not (clean or bad):
        return "isn't shown"
    return "of its own protects" if clean else "larger steps"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def far(mine, line):
    return max(abs(mine[c] - float(line[c])) for c in ("err", "open", "hidden", "gone"))


def test():
    ok, scores = [], {(r["game"], r["arm"], r["who"], r["seed"], r["t"]): r for r in read(K.ALL)}
    s = K.fresh()[0]
    rules = T.game(K.json_of(s))
    for arm in ("a", "ta"):
        off = far(one(rules, T.policies(K.stem(s, arm))["net", 1, 1000]), scores[str(s), arm, "net", "1", "1000"])
        ok.append(off < 1e-9)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} topic 69's {s}-{arm}, seed 1, pass 1,000: errors and moves off by at most {off:.0e}")
        x = [sum(y) for y in zip(*split(rules, T.policies(K.stem(s, arm))["net", 1, 1000]).values())]
        line = scores[str(s), arm, "net", "1", "1000"]
        ok.append(x[0] == rules.n and all(abs(x[k] - float(line[c])) < 1e-7 for k, c in ((2, "gone"), (3, "lead"), (4, "drop"), (5, "open"), (6, "hidden"))))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} its split by visits adds up to the same run's counts and errors")
    p = lambda o, h, g=9: dict(open=o, hidden=h, gone=g)                    # noqa: E731
    a, t = p(1, 1), p(1, 0, 10)
    rows = [((2.01, 1), None, "no verdict"), ((2.01, 0, 0), None, "no verdict"), ((2, 0.6), None, "control is due"), ((1, 0.59), None, "undecided"), ((1, 0.251), None, "undecided"), ((1, 0.25, 5), None, "isn't what protects"), ((1, 0.25, 4.9), None, "learned too slowly"),
            ((1, 0.6), p(2, 0.25), "of its own protects"), ((1, 0.6), p(2.01, 0.25), "isn't shown"), ((1, 0.6), p(2.01, 1), "isn't shown"), ((1, 0.6), p(1, 0.26), "isn't shown"), ((1, 0.6), p(1, 0.59), "isn't shown"), ((1, 0.6), p(1, 0.6), "larger steps")]
    good = [words(a, p(*x), t, c) == w for x, c, w in rows]
    ok.append(all(good))
    print(f"{'ok  ' if all(good) else 'FAIL'} its own readings: {sum(good)} of {len(good)}")
    K.say("recount-test", all(ok))
    return all(ok)


def main():
    v, scores = json.loads(F.VERDICTS.read_text()), {}
    for path in (K.ALL, F.ALL):
        scores |= {(r["game"], r["arm"], r["who"], r["seed"], r["t"]): r for r in read(path)}
    rate, good, off, runs, parted = v["rate"], [], 0.0, {}, {}
    tried = sorted((f.stem.split("-common-")[1] for f in F.PARTS.glob(f"{K.OLD}-common-*.csv")), key=float)
    control = (F.PARTS / f"{K.fresh()[-1]}-each-{rate}.csv").exists()
    for s in K.games():
        rules = T.game(K.json_of(s))
        for arm in ([f"common-{r}" for r in tried] if s == K.OLD else ["a", "ta", f"common-{rate}"] + [f"each-{rate}"] * control):
            d = T.policies(K.stem(s, arm, K.PARTS if arm in ("a", "ta") else F.PARTS))
            for who in ("net", "avg"):
                for seed in (1, 2):
                    runs[s, arm, who, seed] = r = one(rules, d[who, seed, 1000])
                    off = max(off, far(r, scores[str(s), arm, who, str(seed), "1000"]))
                    if s != K.OLD:
                        parted[s, arm, who, seed] = split(rules, d[who, seed, 1000])
    good.append(off < 1e-9)
    lines = {(r["game"], r["arm"], r["who"], r["seed"], r["visits"]): [float(r[c]) for c in ("places", "moves", "gone", "lead", "drop", "open", "hidden")] for r in read(F.VISITS)}
    worst, seen = 0.0, 0
    for (s, arm, who, seed), x in parted.items():
        for b in ("under 10", "10 to 100", "100 to 1,000", "over 1,000"):
            worst, seen = max(worst, *(abs(u - v) for u, v in zip(x.get(b, [0] * 7), lines[str(s), arm, who, str(seed), b]))), seen + 1
    good.append(worst < 1e-9 and seen == len(lines))
    print(f"the split by visits: {seen} of {len(lines)} lines, counts and errors off by at most {worst:.0e}")
    print(f"{len(runs)} runs at pass 1,000: errors and moves off by at most {off:.0e} from the first count")
    mean = lambda arm, who, games: {c: sum(runs[s, arm, who, k][c] for s in games for k in (1, 2)) / (2 * len(games)) for c in ("err", "open", "hidden", "gone")}      # noqa: E731
    by = {r: mean(f"common-{r}", "net", [K.OLD]) for r in tried}
    best, whole = min(by, key=lambda r: by[r]["open"]), min(by, key=lambda r: by[r]["err"])
    inner = 0 < tried.index(best) < len(tried) - 1 or best in ("0.001", "1.0")
    good.append(best == rate and inner and (whole != best) == ("ANOTHER RATE: " + whole in v["note"]))
    print(f"rate: lowest open error at {best} of {tried}{'' if inner else ', AT AN EDGE'}; lowest whole error at {whole}{'' if good[-1] else '   NOT as in f6-verdicts.json'}")
    for name, who in (("lines", "net"), ("averaged", "avg")):
        a, t, x = (mean(arm, who, K.fresh()) for arm in ("a", "ta", f"common-{rate}"))
        c = mean(f"each-{rate}", who, K.fresh()) if control else None
        w, r = words(a, x, t, c), v[name]
        near = abs(x["hidden"] / a["hidden"] - r["x"]["hidden"]["ratio"]) < 1e-6 and abs(x["open"] / a["open"] - r["x"]["open"]["ratio"]) < 1e-6 and abs(x["gone"] / t["gone"] - r["moves"]) < 1e-9 and (c is None or abs(c["hidden"] / a["hidden"] - r["c"]["hidden"]["ratio"]) < 1e-6)
        good.append(w in r["reading"] and near and ("times the plain table's" in r["sentence"]) == (w != "no verdict" and x["open"] > 2 * t["open"]))
        print(f"{name}: hidden {x['hidden']:.4f} over {a['hidden']:.4f} = {x['hidden'] / a['hidden']:.3f}, open {x['open']:.4f} over {a['open']:.4f} = {x['open'] / a['open']:.3f}, moves {x['gone']:.1f} against the plain table's {t['gone']:.1f}"
              + (f", control hidden {c['hidden']:.4f}, open {c['open']:.4f}" if c else "") + f": {w}{'' if good[-1] else '   NOT as in f6-verdicts.json'}")
    print("the second count agrees" if all(good) else "FAIL: the two counts differ")
    return all(good)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["test"]):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.Meter("recount")
    with K.turn(20):
        fine = test() if sys.argv[1:] else main()
    meter.write()
    print(f"{meter.seconds():.1f} core-seconds")
    sys.exit(not fine)
