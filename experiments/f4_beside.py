"""Follow-up F4: what stands beside the line            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f4_beside.py          HOME/beside-2/*.json (one a part, kept), results/f4-beside.json, results/f4-beside.md

For topic 64's runs and F4's, last policy, seeds 1 and 2. The counting follows the analysis session's check (claude-scratch, research_topics_7/checks/critique_check.py, parts 1 and 3; its game reader t51_folds.G is
imported from there, read only) and the lab's dropped_moves.py. The first is run on topic 64's own arms too, where its numbers are known.

  SLIDE UNDONE  the play of pass 400 put back at places with a fold: only where the policy has moved towards folding since then; where it has moved away; at all of them. Mean of passes 960, 980 and 1,000
  LOST CALLS    places met twice a pass or more, where exact play calls in 75 to 97% and the call ends the game, and the player had the call (over 90% of right) at some reading up to pass 500. Lost: under half of right
                at pass 1,000. By deciding hands: games a pass at the place in which calling pays more than folding, the least of all readings from pass 200 on
                At 2,000 games a pass hardly a place is met twice, so in the thin games this finds next to nothing. Added after that was seen: the same with the cut at the same share of the games (0.08 visits a pass, which is
                2 in 49,880), and finer groups of deciding hands
  DROPPED       dropped_moves.py at this training's games a pass (2,000 thin, 50,000 thick): places with 10 visits a pass or more in which one move leads by 0.1 in payoffs and has a chance under 0.1%; how many places have
                such a lead at all, and how many reach 10 visits
  BY PASS       geometric mean over games and seeds of the error, and the line's ratio with all rates, from three neighbouring readings
"""

import itertools
import json
import sys
import time

sys.dont_write_bytecode = True
import f4_core as C

C.settle()
import numpy as np
import pandas as pd
import dropped_moves as D
import f4_verdict as V
sys.path.insert(0, "C:/Users/Sam/repos/claude-scratch/research_topics_5/checks")
import t51_folds as T                                                       # only G is used

T64 = C.T64
GAMES = {k: v[2] for k, v in T64.KINDS.items()}
PASSES = (100, 200, 300, 400, 500, 600, 800, 1000)
GROUPS = (("under 1", 0, 1), ("1 to 3", 1, 3), ("3 or more", 3, 1e9))


FINE = (("under 0.1", 0, 0.1), ("0.1 to 0.3", 0.1, 0.3), ("0.3 to 1", 0.3, 1), ("1 or more", 1, 1e9))
SHARE = 2 / 49_880                                                          # of the games: the check's cut


def deciding(g, q, games):
    """Games a pass at each place in which calling (the game ends) pays more than folding"""
    out, r = np.zeros(g.n), [g.plan(q, 0), g.plan(q, 1)]
    for p in (0, 1):
        me, other, v, f = g.last[:, p], g.last[:, 1 - p], g.v * (1 - 2 * p), np.full(g.n, np.nan)
        m = (me >= 0) & (me % g.A == 0)
        f[me[m] // g.A] = v[m]
        m = (me >= 0) & (me % g.A == 1)
        i = me[m] // g.A
        with np.errstate(invalid="ignore"):
            good = v[m] > f[i] + 1e-9
        np.add.at(out, i[good], (games * g.c[m] * r[1 - p][other[m]] * r[p][g.par[i]])[good])       # index -1 is the empty sequence
    return out


def look(kind, bets, stem, g, h, exact):
    """All of it for one part"""
    j, games = json.loads(stem.with_suffix(".json").read_text()), GAMES[kind]
    q = np.fromfile(f"{stem}.f64", "<f8").reshape(-1, g.n, g.A)
    at = {(s, t): i for i, (who, s, t) in enumerate(j["index"]) if who == "net"}
    kids = set(g.par[g.par >= 0].tolist())
    ends, F, out = np.array([g.ok[i, 0] and i * g.A + 1 not in kids for i in range(g.n)]), g.ok[:, 0], {}
    for s in C.SEEDS:
        r = out[str(s)] = {}
        old, v = q[at[s, 400]], []
        for t in V.STAGE:
            e = q[at[s, t]]
            put = lambda m: g.nc(np.where(m[:, None], old, e))              # noqa: B023, E731
            v.append([g.nc(old), g.nc(e), put(F & (e[:, 0] > old[:, 0])), put(F & (e[:, 0] < old[:, 0])), put(F)])
        r["slide"] = np.mean(v, 0).tolist()
        late = [q[at[s, t]] for t in sorted(t for x, t in at if x == s) if t >= 200]
        least, met = np.min([deciding(g, x, games) for x in late], 0), np.median([games * g.reach(x) for x in late], 0)
        had = np.max([q[at[s, t]][:, 1] for x, t in at if x == s and t <= 500], 0)
        c, end = exact[:, 1], q[at[s, 1000]][:, 1]
        for key, cut, groups in (("calls", 2, GROUPS), ("calls_share", SHARE * games, FINE)):
            there = ends & (met >= cut) & (c > 0.75) & (c < 0.97)
            m = there & (had > 0.9 * c)
            r[key] = {}
            for n, lo, hi in groups:
                x = (least >= lo) & (least < hi)
                r[key][n] = [int((end[m & x] < 0.5 * c[m & x]).sum()), int((m & x).sum()), int((there & x).sum())]
        r["dropped"] = {}
        for t in PASSES:
            d = D.dropped(h, q[at[s, t]], games)
            r["dropped"][t] = [int(d[0].sum()), int(d[1].sum()), int((d[4] >= 10).sum())]
        if s == 1:
            r["scorers"] = abs(h.error(q[at[s, 1000]]) - g.nc(q[at[s, 1000]]))
    return out


def table(head, rows):
    return V.table([str(x) for x in head], rows)


def gather():
    todo, found = {}, {}
    for kind, arms in (("thin", [a for a in C.ARMS if C.there(a)]), ("thick", ["table", "net"])):
        for b, arm, a in itertools.product(C.BETS, arms, C.PULLS):
            stem = C.stem(arm, b, a) if kind == "thin" else T64.stem_of("thick", b, arm, a)
            keep = C.HOME / "beside-2" / f"{stem.name}.json"
            keep.parent.mkdir(parents=True, exist_ok=True)
            if keep.exists():
                found[kind, arm, b, a] = json.loads(keep.read_text())
            else:
                todo.setdefault((kind, b), []).append((arm, a, stem, keep))
    for (kind, b), parts in todo.items():
        while parts:
            with C.turn(50):
                begun = time.time()
                path = T64.json_of(kind, b)
                g, h = T.G(str(path)), D.Game(str(path))
                exact = np.fromfile(f"{T64.exact_of(kind, b)}.f64", "<f8").reshape(g.n, g.A)
                while parts and time.time() - begun < 40:
                    arm, a, stem, keep = parts.pop(0)
                    x = json.loads(json.dumps(look(kind, b, stem, g, h, exact)))
                    keep.write_text(json.dumps(x))
                    found[kind, arm, b, a] = x
            print(f"  {time.strftime('%H:%M:%S')} {kind} {b}, {len(parts)} left there", flush=True)
    return found


def undone(found, table, net):
    """The line's ratio with column `table` of the slide for tables and `net` for networks (1 as it is, 2 slide undone, 4 all folding places put back), for F4's settings and for topic 64's"""
    out = {}
    for name, tables, nets in (("topic 64's settings", ("table",), ("net",)), ("all settings", V.TABLES, V.NETS)):
        cell = {(arm, b, a): V.geo(x[str(s)]["slide"][table if arm in V.TABLES else net] for s in C.SEEDS) for (kind, arm, b, a), x in found.items() if kind == "thin"}
        out[name] = V.geo(V.best(cell, nets, b)[0] / V.best(cell, tables, b)[0] for b in C.BETS)
    return out


def by_pass():
    d = pd.read_csv(C.RESULTS / "f4-by-pass.csv")
    d = d[d.t % 7 == 0]
    x = d.pivot_table(index="t", columns=["arm", "bets", "pull", "seed"], values="level")
    each = np.exp(np.log(x).T.groupby(level=["arm", "pull"]).mean().T)
    three = np.log(x.rolling(3).mean()).T.groupby(level=["arm", "bets", "pull"]).mean().T
    lines = {}
    for t in (21, 49, 98, 203, 301, 399, 504, 602, 700, 805, 903, 994):
        cell = {k: float(np.exp(v)) for k, v in three.loc[t].items()}
        lines[t] = [V.geo(V.best(cell, ("net",), b)[0] / V.best(cell, ("table",), b)[0] for b in C.BETS), V.ratio(cell)[0]]
    return each, lines


def main():
    found = gather()
    worst = max(x["1"]["scorers"] for x in found.values())
    name = lambda k, arm: f"{k}: {'table' if arm in V.TABLES else 'network'}, {C.TIMES[arm]} times"      # noqa: E731
    arms = [(k, arm) for k in ("thin", "thick") for arm in (*V.TABLES, *V.NETS) if (k, arm, C.BETS[0], C.PULLS[0]) in found]
    each = lambda k, arm, a: [found[k, arm, b, a][str(s)] for b in C.BETS for s in C.SEEDS]      # noqa: E731
    slide = [[name(k, arm), a, *(f"{100 * x:.2f}%" for x in np.mean([r["slide"] for r in each(k, arm, a)], 0))] for k, arm in arms for a in C.PULLS]
    calls, sums, shares = {"calls": [], "calls_share": []}, {}, {}
    for (key, groups, where), (k, arm), a in itertools.product((("calls", GROUPS, sums), ("calls_share", FINE, shares)), arms, C.PULLS):
        n = {g: np.sum([r[key][g] for r in each(k, arm, a)], 0) for g, _, _ in groups}
        where[f"{k} {arm} {a}"] = {g: x.tolist() for g, x in n.items()}
        calls[key].append([name(k, arm), a, *(f"{x[0]} of {x[1]}" for x in n.values()), f"{sum(x[0] for x in n.values())} of {sum(x[1] for x in n.values())}", sum(x[2] for x in n.values())])
    drop, sizes = [], {}
    for (k, arm), a in itertools.product(arms, C.PULLS):
        n = {t: np.mean([r["dropped"][str(t)] for r in each(k, arm, a)], 0) for t in PASSES}
        sizes[f"{k} {arm} {a}"] = {t: x.tolist() for t, x in n.items()}
        drop.append([name(k, arm), a, *(f"{n[t][0]:.1f}" for t in PASSES), f"{n[1000][1]:.0f}", f"{n[1000][2]:.0f}"])
    pairs = {"as it is": undone(found, 1, 1), "slide undone in the table": undone(found, 2, 1), "slide undone in both": undone(found, 2, 2), "all folding places put back in both": undone(found, 4, 4)}
    errors, lines = by_pass()
    marks = (14, 49, 98, 203, 301, 399, 504, 602, 805, 903, 994)
    text = "\n".join([
        f"The scorers of t51_folds.py and dropped_moves.py differ by {worst:.0e} on {len(found)} policies; both use the sequence form, so this only shows that they read the game alike. The independent check is in f4-recount.md.\n",
        "**Error by pass,** thin games, single readings, geometric mean over three games and two seeds\n", table(["Player, rate", "Pull", *marks], [[name("thin", arm)[6:], a, *(f"{100 * errors[arm, a][t]:.2f}%" for t in marks)] for k, arm in arms if k == "thin" for a in C.PULLS]),
        "**The line's ratio by pass,** three neighbouring readings\n", table(["Settings", *lines], [[n, *(f"{x[i]:.2f}" for x in lines.values())] for i, n in enumerate(("topic 64's (one rate each)", "all rates"))]),
        "**Slide undone,** mean error over games and seeds, pass 400's play put back at places with a fold\n", table(["Player, rate", "Pull", "Pass 400", "Stage, as it is", "Put back where it moved to folding", "Where it moved away", "At all of them"], slide),
        table(["The line's ratio", *pairs["as it is"]], [[n, *(f"{x:.3f}" for x in p.values())] for n, p in pairs.items()]),
        "**Lost calls** by deciding hands a pass, sums over three games and two seeds\n", table(["Player, rate", "Pull", *(g for g, _, _ in GROUPS), "All", "Such places, call had or not"], calls["calls"]),
        "The same, places met in one of 24,940 games or more (0.08 a pass in the thin games)\n", table(["Player, rate", "Pull", *(g for g, _, _ in FINE), "All", "Such places, call had or not"], calls["calls_share"]),
        "**Dropped moves** a run by pass\n", table(["Player, rate", "Pull", *PASSES, "With such a lead, pass 1,000", "10 visits or more"], drop)])
    (C.RESULTS / "f4-beside.json").write_text(json.dumps(dict(slide={f"{k} {arm} {a}": np.mean([r["slide"] for r in each(k, arm, a)], 0).tolist() for k, arm in arms for a in C.PULLS}, ratios=pairs, lost_calls=sums, lost_calls_share=shares, dropped=sizes, ratio_by_pass=lines), indent=1))
    (C.RESULTS / "f4-beside.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    meter = C.Meter("beside")
    main()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all")
