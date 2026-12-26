"""Topic 77: the second count, from the raw files, by t71_recount.py's recursion and plain Python            (C:/Users/Sam/.venvs/cfr-lab)

    python t77_recount.py      every row of results/t77-scores.csv, then the arms' numbers and words of results/t77-verdicts.json

Not shared with t77_read.py: how errors, losses, visits, shares and the solution are reckoned. Shared: the list of games, the names of the parts, the lines' limits, and UC's play of the Goofspiels.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t77_core as K
from t77_core import C

import t71_recount as X
from t77_read import LIKELY, NAMES, NEED, OUT, READ, VERDICTS, exact, part


def recount():
    turn, off, count = C.Turn(), {}, 0
    of = {}
    for x in C.rows_of(OUT):
        of.setdefault((x["arm"], x["duel"]), []).append(x)
    mine = {}
    for r in K.rows():
        if (r["arm"], r["seed"]) not in of:
            continue
        g = X.Game(K.file(r["game"]))
        A = g.A
        groups = [[[int(c) - 1 for c in w.split("+")] for w in r[f"added{p}"].split()] for p in (1, 2)] if r["kind"] != "G" else [[[a] for a in range(A)]] * 2
        # the solution again, without solving: half on each of the two answers in use, by the rule that a useless move never pays
        sign = [[1 if c == "+" else -1 for c in line] for line in r["table"].split("/")] if r["kind"] != "G" else None
        even = [[1 / len(l) if a in l else 0 for a in range(A)] for l in g.legal]
        if sign:
            mix = []
            for p in (0, 1):
                pays = [[sign[i][j] if p == 0 else -sign[j][i] for j in range(3)] for i in range(3)]
                useless = [w for w in groups[p] if len(groups[p]) == 3 and any(all(pays[o][j] >= pays[w[0]][j] for j in range(3)) for o in range(3) if o != w[0])]
                used = [w for w in groups[p] if w not in useless]
                assert len(used) == 2
                mix.append([next((0.5 / len(w) for w in used if a in w), 0) for a in range(3)])
            solution = [mix[p] for p in g.who]
        else:
            solution = [list(x) for x in exact(r["game"].removesuffix("+lottery:0.2"), json.loads(K.file(r["game"]).read_text()))]
        stems = {(x["who"], x["how"]) for x in of[r["arm"], r["seed"]]}
        yard = None
        if ("table", "P") in stems:
            keys = [("avg", s, t) for s in sorted({int(x["seed"]) for x in of[r["arm"], r["seed"]]}) for t in READ["P"]]
            ps = [X.policy(part(r, "table", "P"), k) for k in keys]
            yard = [[math.fsum(p[i][a] for p in ps) / len(ps) for a in range(A)] for i in range(g.n)]
        full = {(p, k): g.answer(o, p, g.legal, g.paths(o)) for k, o in (("table", yard), ("sol", solution)) if o for p in (0, 1)}
        there = {k: g.paths(o) for k, o in (("table", yard), ("sol", solution)) if o}

        def count_(q):
            paths = g.paths(q)                                              # noqa: B023
            n = g.visits(paths)                                             # noqa: B023
            at = [i for i in range(g.n) if len(g.legal[i]) > 1]             # noqa: B023
            pure = {i for i in at if any(sum(q[i][a] for a in w) >= LIKELY for w in groups[g.who[i]])}      # noqa: B023
            total = math.fsum(n[i] for i in at)
            x = dict(share=math.fsum(n[i] for i in pure) / total, plain=len(pure) / len(at), err=sum(g.answer(q, p, g.legal, paths) for p in (0, 1)),      # noqa: B023
                     moved=math.fsum(n[i] * sum(abs(q[i][a] - 1 / len(g.legal[i])) for a in g.legal[i]) / 2 for i in at) / total)      # noqa: B023
            for (p, k), b in full.items():                                  # noqa: B023
                got = math.fsum(c * (v if p == 0 else -v) * w[p] * o[1 - p] for (c, v, *_), w, o in zip(g.ends, paths, there[k]))      # noqa: B023
                x[f"loss{p + 1}_{k}"] = b - got
            return x
        base = count_(even)
        for x in of[r["arm"], r["seed"]]:
            turn.piece(5)
            y = count_(X.policy(part(r, x["who"], x["how"]), ("avg" if x["weights"] == "avg" else "net", int(x["seed"]), int(x["t"]))))
            y |= {f"even{k[4:]}": v for k, v in base.items() if k.startswith("loss")} | dict(even_err=base["err"])
            for k, v in y.items():
                off[k] = max(off.get(k, 0.0), abs(v - float(x[k])))
            assert all((k in y) == (x[k] != "") for k in NAMES if k[:4] in ("loss", "even"))
            mine[x["arm"], x["duel"], x["who"], x["how"], x["weights"], int(x["seed"]), int(x["t"])] = y
            count += 1
    turn.end()
    ok = max(off.values()) < 1e-10
    print(f"{'ok  ' if ok else 'FAIL'} {count} of {sum(map(len, of.values()))} policies counted again; the largest differences: " + ", ".join(f"{k} {v:.0e}" for k, v in off.items()))
    # the arms' numbers and words again
    v = json.loads(VERDICTS.read_text())
    kinds = {(r["arm"], r["seed"]): r["kind"] for r in K.rows()}
    for (arm, who, how) in dict.fromkeys((k[0], k[2], k[3]) for k in mine):
        got = {}
        for (a, duel, w, h, weights, s, t), y in mine.items():
            if (a, w, h, weights) == (arm, who, how, "avg") and t in READ[how]:
                got.setdefault(duel, []).append((s, t, y))
        kept = v["games"][f"{arm} {who} {how}"]
        for duel, ys in got.items():
            x = kept[duel if arm == "GL" else kinds[arm, duel]]
            if arm != "GL":
                assert abs(sum(y["share"] for *_, y in ys) / len(ys) - x["share"]) < 1e-10
            elif "excess" in x:
                t = [y["err"] for (a, d, w, h, weights, s, p), y in mine.items() if (a, d, w, h, weights) == ("GL", duel, "table", "P", "avg") and p in READ["P"]]
                assert abs((sum(y["err"] for *_, y in ys) / len(ys) - sum(t) / len(t)) / ys[0][2]["even_err"] - x["excess"]) < 1e-10
            assert abs(sum(y["err"] for *_, y in ys) / len(ys) - x["err"]) < 1e-10
        said = v["arms"].get(f"{arm} {who} {how}")
        if said and arm != "GL":
            known = [k for k, x in kept.items() if who == "table" or (x["knows"] and (arm, k) != ("S3L", "C"))]
            m = sum(kept[k]["share"] for k in known) / max(1, len(known))
            w = "no verdict" if who == "net" and len(known) < NEED[arm] else "fault" if m > 1 / 3 - 1e-9 else "clean" if m < 0.1 else "between"
            print(f"{'ok  ' if w == said['word'] else 'FAIL'} {arm} {who} {how}: {m:.4f} over {''.join(known)}, {w}")
            ok &= w == said["word"]
    return ok


if __name__ == "__main__":
    C.begin("recount")
    sys.exit(recount() is False)
