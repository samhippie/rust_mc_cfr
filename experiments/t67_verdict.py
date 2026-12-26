"""Topic 67: scores, verdicts and tables from the finished runs (t67_learn.py, t67_dice.py)               (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t67_verdict.py test       made-up numbers for every case and on both sides of every line; made-up policies and runs whose right scores are known
    python experiments/t67_verdict.py verdict    results/t67-seeds.csv, t67-by-pass.csv.gz, t67-ratios.csv, t67-verdicts.json, t67-tables.md. Refuses unless the tests hold for this very code

Plan and amendments: research_topics_8/67-smallest-games-that-fail.md in claude-scratch.

PART 1. A run's error: the whole game's NashConv over the range (closed form, t67_games.py), mean over the last policies after every pass from 520 to 1,000. A cell's: the mean over 20 seeds. Both are the sum of the common and the seldom question's part.
  P1   table, A: `against` at 0.01 or less in any case. Above that `no verdict` if the common question makes up more than a third (amendments 3 and 10). Otherwise `holds` from 0.03
  P2   table, B and C: `holds` with both at 0.01 or less, `against` with either at 0.03 or more
  P3   networks, A: ratio of the means, *low* over *alike*. `holds` from 2 with *low* at 0.03 or more, `against` up to 1.2, otherwise `between` (amendment 12)
PART 2. A game's number: at each of nine readings the geometric mean over four seeds of one path's NashConv (averaged policy, the game's own units) over every move's, then the largest of the nine.
        With the loss: the geometric mean of that over the five copies (amendment 8). R stands for it, plain for the plain game's number
  P4   S = 4, and P5, S = 3: `holds` with R >= 8 and R >= 2 plain. `against` with R <= 3, or R < 1.25 plain (level, amendment 9). Otherwise `between`
BANDS    5% to 95% of 10,000 redrawings, default_rng(67): the seeds (P1 to P3, each kind apart); the copies, and in each the seeds of each way (P4, P5). They stand beside the verdicts and don't decide.
Averaged weights and last strategies go through the same functions and stand beside.
"""

import hashlib
import json
import sys
from pathlib import Path

import t67_core as C
import t67_games as G
import t67_dice as D
import numpy as np
import pandas as pd
from t67_imitation import errors

PARTS, FIRST, DRAWN = C.HOME / "parts", 520, 10_000
STEMS = [f"table-{c}-alike" for c in "ABCDE"] + ["table-A-low", "net-A-alike", "net-A-low"]
WAYS = ("one", "every")


# ---------------------------------------------------------------- the lines, from numbers alone


def judge_1(error, common_part):
    if error <= 0.01:
        return "against"
    if common_part > error / 3:
        return "no verdict"
    return "holds" if error >= 0.03 else "between"


def judge_2(b, c):
    return "against" if max(b, c) >= 0.03 else "holds" if max(b, c) <= 0.01 else "between"


def judge_3(ratio, low):
    return "holds" if ratio >= 2 and low >= 0.03 else "against" if ratio <= 1.2 else "between"


def judge_dice(r, plain):
    if r >= 8 and r >= 2 * plain:
        return "holds", "8 or more, and at least twice the plain game's"
    why = [t for t, x in (("3 or less", r <= 3), ("level with the plain game", r < 1.25 * plain)) if x]
    return ("against", " and ".join(why)) if why else ("between", "size and band only")


# ---------------------------------------------------------------- bands


def redrawn(x):
    """Means of redrawn seeds"""
    x, rng = np.asarray(x), np.random.default_rng(67)
    return x[rng.integers(len(x), size=(DRAWN, len(x)))].mean(1)


def band(x):
    return [float(v) for v in np.quantile(redrawn(x), (0.05, 0.95))]


def ratio(top, bottom):
    rng = np.random.default_rng(67)
    a, b = (np.asarray(x)[rng.integers(len(x), size=(DRAWN, len(x)))].mean(1) for x in (top, bottom))
    return float(np.mean(top) / np.mean(bottom)), [float(v) for v in np.quantile(a / b, (0.05, 0.95))]


# ---------------------------------------------------------------- part 1: from the files to numbers


def load(stem, folder=PARTS):
    """settings, {who: (first pass, chance of action 1: seeds x passes x places)}, games by leaf"""
    p = json.loads((folder / f"{stem}.json").read_text())
    n = len(p["seeds"])
    last, avg = np.fromfile(folder / f"{stem}.f64", "<f8").reshape(n, p["passes"], 4), np.fromfile(folder / f"{stem}.avg.f64", "<f8").reshape(n, p["passes"] - p["avg_from"] + 1, 4)
    return p, {"last": (1, last), "avg": (p["avg_from"], avg)}, np.fromfile(folder / f"{stem}.i32", "<i4").reshape(n, p["passes"], 10)


def seeds_of(p, policies, games):
    """One row a seed and kind of weights, over the late passes"""
    rows, shares = [], [k for k, _, _ in G.questions(p["cell"], p["common"])]
    half = G.exact(p["cell"], p["common"])[3] / 2
    for who, (first, q) in policies.items():
        late = q[:, FIRST - first:]
        assert late.shape[1] == p["passes"] - FIRST + 1 == 481
        whole, common, seldom = errors(p["cell"], p["common"], late)
        for r, seed in enumerate(p["seeds"]):
            played = games[r, FIRST - 1:]
            rows.append(dict(player=p["player"], cell=p["cell"], common=p["common"], pull=p["pull"], who=who, seed=seed, error=whole[r].mean(), common_part=shares[0] * common[r].mean(), seldom_part=shares[1] * seldom[r].mean(), call=late[r, :, 3].mean(),
                             low=(late[r, :, 3] < half).mean(), bluff=late[r, :, 2].mean(), call_common=late[r, :, 1].mean(), bluff_common=late[r, :, 0].mean(), strong_seen=played[:, list(G.STRONG_LEAVES)].sum(1).mean(), bluffs_seen=played[:, list(G.BLUFF_LEAVES)].sum(1).mean()))
    return rows


def passes_of(p, policies, games):
    """Means over the seeds after every pass"""
    shares, out = [k for k, _, _ in G.questions(p["cell"], p["common"])], []
    half = G.exact(p["cell"], p["common"])[3] / 2
    for who, (first, q) in policies.items():
        whole, common, seldom = errors(p["cell"], p["common"], q)
        d = pd.DataFrame(dict(player=p["player"], cell=p["cell"], common=p["common"], who=who, t=np.arange(first, first + q.shape[1]), error=whole.mean(0), common_part=shares[0] * common.mean(0), seldom_part=shares[1] * seldom.mean(0),
                              bluff_common=q[..., 0].mean(0), call_common=q[..., 1].mean(0), bluff=q[..., 2].mean(0), call=q[..., 3].mean(0), low_seeds=(q[..., 3] < half).sum(0)))
        if who == "last":                                                   # the games of a pass are played with the policy before it
            d["strong_seen"], d["bluffs_seen"] = games[..., list(G.STRONG_LEAVES)].sum(2).mean(0), games[..., list(G.BLUFF_LEAVES)].sum(2).mean(0)
        out.append(d)
    return pd.concat(out)


def pick(seeds, player, cell, common, who, column="error"):
    d = seeds[(seeds.player == player) & (seeds.cell == cell) & (seeds.common == common) & (seeds.who == who)].sort_values("seed")
    assert len(d) == 20 and d.seed.is_unique, (player, cell, common, who, len(d))
    return d[column].to_numpy()


def part_1(seeds, who="last"):
    """The verdicts of P1 to P3 from the table of seeds"""
    get = lambda *a, **k: pick(seeds, *a, who, **k)                         # noqa: E731
    a, part, (b, c) = get("table", "A", "alike"), get("table", "A", "alike", column="common_part").mean(), (get("table", x, "alike") for x in "BC")
    one = lambda x: dict(error=float(x.mean()), band=band(x), seeds=[float(x.min()), float(x.max())])      # noqa: E731
    out = {"P1": dict(verdict=judge_1(a.mean(), part), A=one(a), common_share=float(part / a.mean())), "P2": dict(verdict=judge_2(b.mean(), c.mean()), B=one(b), C=one(c))}
    if (seeds.player == "net").any():
        low, alike = get("net", "A", "low"), get("net", "A", "alike")
        r, w = ratio(low, alike)
        out["P3"] = dict(verdict=judge_3(r, low.mean()), ratio=r, band=w, low=one(low), alike=one(alike))
    else:
        out["P3"] = dict(verdict="not run: the imitation keeps A's answer (amendments 2 and 11)")
    return out


# ---------------------------------------------------------------- part 2


def logs(rows, column="nash_conv"):
    """{game: ways x seeds x readings of ln errors}; -inf where an error is 0. A missing or double reading is refused"""
    out = {}
    for g, d in rows.groupby("game", sort=False):
        assert len(d) == 72 and not d.duplicated(["way", "seed", "reading"]).any(), (g, len(d))
        x = d.pivot(index=["way", "seed"], columns="reading", values=column)
        assert x.shape == (8, 9) and x.notna().all().all(), (g, x.shape)
        with np.errstate(divide="ignore"):
            out[g] = np.log(np.stack([x.loc[w].to_numpy(float) for w in WAYS]))
    return out


def by_reading(x):
    """ways x seeds x readings -> ln of the ratio of geometric means at each reading; nan where an error was 0"""
    with np.errstate(invalid="ignore"):
        m = x.mean(-2)
        return np.where(np.isfinite(m).all(-2), m[..., 0, :] - m[..., 1, :], np.nan)


def numbers(l, sides):
    """Point values for one size: nine ratios and the largest, for the plain game and each copy, and R"""
    plain, copies = by_reading(l[D.game(sides)]), np.array([by_reading(l[D.game(sides, c)]) for c in D.COPIES])
    return dict(plain=plain, copies=copies, peak_plain=plain.max(), peaks=copies.max(1), R=copies.max(1).mean())


def bands(l, sides):
    """5% to 95% of R, of the plain game's number and of R over it"""
    rng = np.random.default_rng(67)
    copies, plain = np.stack([l[D.game(sides, c)] for c in D.COPIES]), l[D.game(sides)][None]

    def draw(x, take):
        """x: games x ways x seeds x readings; take: DRAWN x k, the games drawn"""
        k = take.shape[1]
        s = rng.integers(4, size=(DRAWN, k, 2, 4))
        y = x[take[:, :, None, None], np.arange(2)[None, None, :, None], s]  # drawn x k x ways x 4 x readings
        m = y.mean(3)
        return (m[:, :, 0] - m[:, :, 1]).max(2).mean(1)

    r, p = draw(copies, rng.integers(5, size=(DRAWN, 5))), draw(plain, np.zeros((DRAWN, 1), int))
    return [[float(v) for v in np.exp(np.quantile(x, (0.05, 0.95)))] for x in (r, p, r - p)]


def part_2(rows):
    l, out = logs(rows), {}
    for line, sides in (("P4", 4), ("P5", 3), ("beside, S = 2", 2)):
        assert all(np.isfinite(l[D.game(sides, c)]).all() for c in (None, *D.COPIES)), "an averaged policy without error"
        x = numbers(l, sides)
        r, plain, w = float(np.exp(x["R"])), float(np.exp(x["peak_plain"])), bands(l, sides)
        verdict, why = judge_dice(r, plain)
        out[line] = dict(verdict=verdict if line in ("P4", "P5") else f"no line; it would be: {verdict}", why=why, R=r, band=w[0], plain=plain, plain_band=w[1], over_plain=r / plain, over_plain_band=w[2], copies=[float(v) for v in np.exp(x["peaks"])],
                         reading_of_largest=[int(i) + 1 for i in (x["plain"].argmax(), *x["copies"].argmax(1))])
    return out


def ratios(rows):
    """Every game and reading: both errors (geometric means over the seeds) and their ratio, averaged policy and last strategy"""
    out = []
    a, b = logs(rows), logs(rows.assign(nash_conv_last=rows["nash_conv_last"].where(rows["nash_conv_last"] > 1e-12, 0.0)), "nash_conv_last")      # exact but for rounding, now and then just below 0
    for g in D.GAMES:
        with np.errstate(invalid="ignore"):
            x, y = np.exp(a[g].mean(1)), np.exp(b[g].mean(1))
        ra, rb = np.exp(by_reading(a[g])), np.exp(by_reading(b[g]))
        out += [dict(game=g, reading=k + 1, nodes=D.MARKS[k], one=x[0, k], every=x[1, k], ratio=ra[k], one_last=y[0, k], every_last=y[1, k], ratio_last=rb[k]) for k in range(9)]
    return pd.DataFrame(out)


# ---------------------------------------------------------------- the page


def num(x):
    return "–" if x is None or x != x else "0" if x == 0 else f"{x:.1e}" if abs(x) < 9.5e-4 else f"{x:.4f}" if abs(x) < 0.0995 else f"{x:.3g}"


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def page(v, seeds, passes, dice):
    span = lambda b: f"{num(b[0])} to {num(b[1])}"                          # noqa: E731
    out = ["# Topic 67: the smallest games in which a player fails", "", "Written by `t67_verdict.py`. Bands: 5 to 95% of redrawn seeds (part 2: copies and seeds)."]
    if v.get("part 1"):
        out += ["", "## Part 1: error of the whole game over the range, passes 520 to 1,000, 20 seeds", ""]
        for who, title in (("last", "last policy (decides)"), ("avg", "averaged weights (beside)")):
            x = v["part 1"][who]
            cell = lambda d: f"{num(d['error'])} ({span(d['band'])}; seeds {span(d['seeds'])})"      # noqa: E731
            r = [["P1, table, A", cell(x["P1"]["A"]) + f"; common question {100 * x['P1']['common_share']:.0f}%", "≥ 0.03; against ≤ 0.01", x["P1"]["verdict"]], ["P2, table, B and C", cell(x["P2"]["B"]) + " and " + cell(x["P2"]["C"]), "both ≤ 0.01; against either ≥ 0.03", x["P2"]["verdict"]]]
            r += [["P3, networks, A", f"{num(x['P3']['ratio'])} ({span(x['P3']['band'])}); low {cell(x['P3']['low'])}, alike {cell(x['P3']['alike'])}", "≥ 2 and low ≥ 0.03; against ≤ 1.2", x["P3"]["verdict"]]] if "ratio" in x["P3"] else [["P3", "–", "", x["P3"]["verdict"]]]
            out += [f"**{title}**", "", *grid(["Line", "Found", "Set before", "Verdict"], r)]
        k = ["player", "cell", "common", "who"]
        m = seeds.groupby(k, sort=False).agg(pull=("pull", "first"), error=("error", "mean"), least=("error", "min"), most=("error", "max"), common_part=("common_part", "mean"), seldom_part=("seldom_part", "mean"), call=("call", "mean"), low=("low", "mean"), low_seeds=("low", lambda x: (x > 0).sum()),
                                                 over=("error", lambda x: (x >= 0.03).sum()), strong=("strong_seen", "mean"), bluffs=("bluffs_seen", "mean")).reset_index()
        out += ["### All cells", "", "*Low:* player 2 calls the seldom bet with less than half of the right chance. *Seen:* a pass, in the games drawn, seldom question.", "",
                *grid(["Player", "Cell", "Common", "Pull", "Weights", "Error", "Least and most of a seed", "Seeds at 0.03 or more", "Common part", "Seldom part", "Call (right)", "Low readings", "Seeds with one", "Strong hands seen", "Bluffs seen"],
                      [[r.player, r.cell, r.common, r.pull, r.who, f"**{num(r.error)}**", f"{num(r.least)}, {num(r.most)}", r.over, num(r.common_part), num(r.seldom_part), f"{r.call:.2f} ({G.exact(r.cell, r.common)[3]:.2f})", f"{100 * r.low:.0f}%", r.low_seeds, num(r.strong), num(r.bluffs)] for r in m.itertuples()])]
        d = passes[passes.who == "last"]
        block = (d.t - 1) // 100
        for col, title, how in (("error", "Error of the whole game, last policy", num), ("call", "Call in the seldom question, last policy", lambda x: f"{x:.2f}"), ("strong_seen", "Strong hands seen a pass, seldom question", num), ("bluffs_seen", "Bluffs seen a pass, seldom question", num)):
            w = d.groupby(["player", "cell", "common", block], sort=False)[col].mean().unstack()
            out += [f"### {title}, mean over seeds and blocks of 100 passes", "", *grid(["Player", "Cell", "Common", *(f"{100 * int(b) + 1}–{100 * int(b) + 100}" for b in w.columns)], [[*i, *map(how, w.loc[i])] for i in w.index])]
    if v.get("part 2"):
        out += ["", "## Part 2: one path's error over every move's, largest of nine readings", ""]
        out += grid(["Line", "R, with the loss", "Five copies", "Plain game", "R over plain", "Verdict"],
                    [[k + (", S = 4" if k == "P4" else ", S = 3" if k == "P5" else ""), f"**{num(x['R'])}** ({span(x['band'])})", ", ".join(map(num, x["copies"])), f"{num(x['plain'])} ({span(x['plain_band'])})", f"{num(x['over_plain'])} ({span(x['over_plain_band'])})", f"{x['verdict']}: {x['why']}"] for k, x in v["part 2"].items()])
        for col, title in (("ratio", "The ratio at each reading, averaged policy"), ("ratio_last", "The same, last strategy (– where a run's error is 0 but for rounding)"), ("one", "One path's NashConv, averaged policy, the game's own units"), ("every", "Every move's NashConv, averaged policy")):
            w = dice.pivot(index="game", columns="reading", values=col).loc[D.GAMES]
            out += [f"### {title}", "", *grid(["Game", *("10^" + f"{4 + (k - 1) / 2:g}" for k in w.columns)], [[g, *map(num, w.loc[g])] for g in w.index])]
    return out


def code():
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes() for f in ("t67_verdict.py", "t67_imitation.py", "t67_games.py", "t67_dice.py"))).hexdigest()


def save(frame, name):
    frame.to_csv(C.RESULTS / name, index=False, float_format="%.10g", lineterminator="\n", **(dict(compression=dict(method="gzip", mtime=0)) if name.endswith(".gz") else {}))


def verdict():
    f = C.HOME / "verdict-tested.json"
    if not f.exists() or json.loads(f.read_text()) != dict(ok=True, code=code()):
        sys.exit("the tests don't hold for this code, or weren't run")
    v, seeds, passes, dice = {}, None, None, None
    there = [s for s in STEMS if (PARTS / f"{s}.csv").exists()]
    networks = json.loads((C.HOME / "imitation.json").read_text())["networks"] if (C.HOME / "imitation.json").exists() else True
    if there == (STEMS if networks else STEMS[:6]):
        d = [load(s) for s in there]
        assert all(p["stem"] == s and p["seeds"] == list(range(1, 21)) and p["passes"] == 1000 and p["pull"] == G.CELLS[p["cell"]]["pull"] for s, (p, _, _) in zip(there, d))
        seeds, passes = pd.DataFrame([r for x in d for r in seeds_of(*x)]), pd.concat([passes_of(*x) for x in d], ignore_index=True)
        save(seeds, "t67-seeds.csv")
        save(passes, "t67-by-pass.csv.gz")
        v["part 1"] = {w: part_1(seeds, w) for w in ("last", "avg")}
    else:
        print(f"part 1: only {there} there, no verdict")
    f = C.RESULTS / "t67-dice.csv"
    if f.exists():
        rows = pd.read_csv(f)
        assert len(rows) == 9 * 144 and list(dict.fromkeys(rows.game)) == D.GAMES
        dice = ratios(rows)
        save(dice, "t67-ratios.csv")
        v["part 2"] = part_2(rows)
    else:
        print("part 2: no runs, no verdict")
    C.write(C.RESULTS / "t67-verdicts.json", json.dumps(v, indent=1) + "\n")
    text = "\n".join(page(v, seeds, passes, dice)) + "\n"
    C.write(C.RESULTS / "t67-tables.md", text)
    print(text)


# ---------------------------------------------------------------- tests


def made_seeds(cells):
    """cells: {(player, cell, common): (mean error, common part)}; the seeds differ, their mean is as asked. The averaged weights get something else"""
    w, rows = np.linspace(-1, 1, 20), []
    for (player, cell, common), (m, part) in cells.items():
        for who, f in (("last", 1.0), ("avg", 7.0)):
            rows += [dict(player=player, cell=cell, common=common, who=who, seed=s + 1, error=f * m * (1 + 0.5 * w[s]), common_part=f * part) for s in range(20)]
    return pd.DataFrame(rows)


def made_dice(peaks):
    """peaks: {(sides, copy or None): largest ratio}. The largest sits at another reading in every game, the others are lower; seeds and ways vary around it, their geometric means don't"""
    rows = []
    for (sides, copy), r in peaks.items():
        g = D.game(sides, copy)
        top = (copy or 63000) % 9
        for k in range(9):
            q = r if k == top else r * 0.6 ** (1 + abs(k - top))
            for s in range(4):
                for way in WAYS:
                    e = 3.0 * 0.3 ** k * (q if way == "one" else 1) * [2, 0.5, 1.25, 0.8][(s + k) % 4]
                    rows.append(dict(game=g, way=way, seed=s + 1, reading=k + 1, nash_conv=e, nash_conv_last=0.0 if way == "every" and k == 8 else 1 / e))
    return pd.DataFrame(rows)


def test():
    results = []

    def say(name, ok, text):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)

    e = 1e-9
    usual = {("table", "A", "alike"): (0.05, 0.002), ("table", "B", "alike"): (0.003, 0.002), ("table", "C", "alike"): (0.004, 0.002), ("net", "A", "alike"): (0.02, 0.01), ("net", "A", "low"): (0.08, 0.001)}

    def lines(name, change):
        return part_1(made_seeds(usual | change))[name]["verdict"]

    A, B, Cc, alike, low = usual
    cases = [((0.03 + e, 0.001), "holds"), ((0.03 - e, 0.001), "between"), ((0.01 + e, 0.001), "between"), ((0.01 - e, 0.001), "against"), ((0.003, 0.0025), "against"), ((0.01 - e, 0.0099), "against"),
             ((0.01 + e, 0.0034), "no verdict"), ((0.0201, 0.0067 - e), "between"), ((0.0201, 0.0067 + e), "no verdict"), ((0.03 + e, 0.01 - e), "holds"), ((0.03 + e, 0.01 + e), "no verdict"), ((0.2, 0.07), "no verdict"), ((0.2, 0.06), "holds")]
    got = [lines("P1", {A: x}) for x, _ in cases]
    say("P1", got == [w for _, w in cases] and set(got) == {"holds", "between", "against", "no verdict"}, f"{len(cases)} made-up cases, amendments 3 and 10 among them: {', '.join(got)}")
    cases = [((0.01 - e, 0.01 - e), "holds"), ((0.01 + e, 0.001), "between"), ((0.001, 0.01 + e), "between"), ((0.03 - e, 0.03 - e), "between"), ((0.03 + e, 0.001), "against"), ((0.001, 0.03 + e), "against"), ((0.2, 0.2), "against")]
    got = [lines("P2", {B: (b, 0), Cc: (c, 0)}) for (b, c), _ in cases]
    say("P2", got == [w for _, w in cases], f"{len(cases)} made-up cases: {', '.join(got)}")
    cases = [((0.04, 0.02 - e), "holds"), ((0.04, 0.02 + e), "between"), ((0.03 + e, 0.01), "holds"), ((0.03 - e, 0.01), "between"), ((0.012, 0.01 - e), "between"), ((0.012, 0.01 + e), "against"), ((0.12, 0.1 - e), "between"), ((0.12, 0.1 + e), "against"), ((0.01, 0.05), "against"), ((0.005, 0.001), "between")]
    got = [lines("P3", {low: (x, 0), alike: (y, 0)}) for (x, y), _ in cases]
    say("P3", got == [w for _, w in cases], f"{len(cases)} made-up cases, amendment 12 among them: {', '.join(got)}")
    x = part_1(made_seeds({k: usual[k] for k in (A, B, Cc)}))
    y = part_1(made_seeds(usual), "avg")
    say("no networks, and the other weights", x["P3"]["verdict"].startswith("not run") and abs(y["P1"]["A"]["error"] - 0.35) < 1e-12 and y["P2"]["verdict"] == "between", "without networks P3 isn't judged; averaged weights go their own way")
    try:
        part_1(made_seeds(usual).query("not (cell == 'B' and seed == 7)"))
        missing = False
    except AssertionError:
        missing = True
    say("a missing seed", missing, "is refused")

    def dice_of(sides, peaks, plain):
        d = {(s, c): 1.7 for s in D.SIDES for c in (None, *D.COPIES)}
        d |= {(sides, c): p for c, p in zip(D.COPIES, peaks)} | {(sides, None): plain}
        return part_2(made_dice(d))

    spread = np.exp(np.array([-1, -0.5, 0, 0.5, 1.0]))                      # the copies differ, their geometric mean is as asked
    cases = [(8 + e, 2.0, "holds"), (8 - e, 2.0, "between"), (8 + e, 4 - e, "holds"), (8 + e, 4 + e, "between"), (30, 15 + e, "between"), (30, 15 - e, "holds"), (3 - e, 1.0, "against"), (3 + e, 1.0, "between"), (30, 24 + e, "against"), (30, 24 - e, "between"), (5, 4.1, "against"), (2, 10, "against"), (2.9, 0.4, "against"), (100, 1.2, "holds")]
    for line, sides in (("P4", 4), ("P5", 3)):
        got = []
        for r, plain, _ in cases:
            x = dice_of(sides, r * spread, plain)
            assert abs(x[line]["R"] / r - 1) < 1e-12 and abs(x[line]["plain"] / plain - 1) < 1e-12 and np.allclose(x[line]["copies"], r * spread), x[line]
            assert abs(x["P5" if line == "P4" else "P4"]["R"] / 1.7 - 1) < 1e-12
            got.append(x[line]["verdict"])
        say(line, got == [w for *_, w in cases], f"{len(cases)} made-up cases, the plain game's number on both sides of a half and of 1/1.25: {', '.join(got)}")
    say("the reasons", judge_dice(30, 25)[1] == "level with the plain game" and judge_dice(2, 1)[1] == "3 or less" and judge_dice(2, 9)[1] == "3 or less and level with the plain game", "an `against` says which half of the line it comes from")

    # the band of part 2 against a slow loop with other draws, on noisy made-up runs
    rng = np.random.default_rng(5)
    rows = made_dice({(s, c): 5.0 for s in D.SIDES for c in (None, *D.COPIES)})
    rows["nash_conv"] *= np.exp(0.6 * rng.normal(size=len(rows)))
    l = logs(rows)
    fast, slow = bands(l, 4), []
    copies = [l[D.game(4, c)] for c in D.COPIES]
    for _ in range(4000):
        total = 0.0
        for _ in range(5):
            x = copies[rng.integers(5)]
            total += max((x[0][[rng.integers(4) for _ in range(4)]].mean(0) - x[1][[rng.integers(4) for _ in range(4)]].mean(0)).tolist())
        slow.append(total / 5)
    slow = np.exp(np.quantile(slow, (0.05, 0.95)))
    say("the band, part 2", np.allclose(fast[0], slow, rtol=0.04), f"{fast[0][0]:.2f} to {fast[0][1]:.2f}, by a slow loop with other draws {slow[0]:.2f} to {slow[1]:.2f}")
    a, b = np.random.default_rng(1).lognormal(size=(2, 20))
    r, w = ratio(a, b)
    slow = np.quantile([a[rng.integers(20, size=20)].mean() / b[rng.integers(20, size=20)].mean() for _ in range(6000)], (0.05, 0.95))
    say("the band, P3", np.allclose(w, slow, rtol=0.05) and abs(r - a.sum() / b.sum()) < 1e-12, f"{w[0]:.2f} to {w[1]:.2f}, by a loop with other draws {slow[0]:.2f} to {slow[1]:.2f}; the ratio is one of means")

    # the last strategy with an error of exactly 0, and a reading that is missing
    x = ratios(made_dice({(s, c): 3.0 for s in D.SIDES for c in (None, *D.COPIES)}))
    ok = x[x.reading == 9].ratio_last.isna().all() and x[x.reading < 9].ratio_last.notna().all() and np.allclose(x.groupby("game").ratio.max(), 3.0)
    try:
        logs(made_dice({(4, None): 3.0}).iloc[1:])
        missing = False
    except AssertionError:
        missing = True
    say("zeros and gaps", ok and missing, "a last strategy without error has no ratio; a missing run is refused")

    # from policies and counts to scores: made-up seeds that play exactly, that never call after pass 700, and that bluff always in the common question
    p = dict(player="table", cell="A", common="alike", pull=0.045, seeds=list(range(1, 21)), passes=1000)
    x = np.array(G.exact("A", "alike"))
    q = np.tile(x, (20, 1000, 1))
    q[1, 700:, 3] = 0                                                       # seed 2: from the policy after pass 701 on
    q[2, :, 0] = 1                                                          # seed 3
    played = np.zeros((20, 1000, 10), int)
    played[1, 519:, 5], played[1, 519:, 6], played[1, 519:, 8], played[1, 519:, 9], played[1, :519, 5] = 1, 2, 4, 5, 100
    avg = np.tile(x, (20, 801, 1))
    avg[3, 319:, 3] = 0                                                     # seed 4, averaged weights: from pass 519 on
    s = pd.DataFrame(seeds_of(p, {"last": (1, q), "avg": (200, avg)}, played)).set_index(["who", "seed"])
    # by hand. Player 2 never calls the seldom bet: the weak hand bluffs and wins 0.6, and doesn't lose 0.6 (1 - 2 bluff) as at exact play; half of the games, over 2
    never = 0.5 * (1 - 4.8e-5) * (0.6 + 0.6 * (1 - 2 * x[2])) / 2
    whole = lambda who, seed: s.error[who, seed]                            # noqa: E731
    ok = abs(whole("last", 1)) < 1e-15 and abs(whole("last", 2) - never * 300 / 481) < 1e-12 and abs(whole("avg", 4) - never) < 1e-12 and abs(whole("avg", 2)) < 1e-15
    ok &= abs(s.common_part["last", 2]) < 1e-15 and abs(s.seldom_part["last", 2] - whole("last", 2)) < 1e-15 and abs(s.seldom_part["last", 3]) < 1e-15 and abs(s.low["last", 2] - 300 / 481) < 1e-12
    say("the scores", ok, f"exact play 0; never calling in the seldom question costs the whole game {never:.4f}, worked out by hand, here in 300 of 481 readings; the averaged weights' first reading is pass 200")
    # always bluffing in the common question: player 2 calls always and pays 0.5 x 1 - 0.5 x 1 = 0, and not the question's value 0.777 x the right bluff. Player 1 can't gain
    say("the common part", abs(s.common_part["last", 3] - 0.5 * 0.777 * x[0] / 2) < 1e-12, f"always bluffing in the common question costs the whole game {0.5 * 0.777 * x[0] / 2:.4f}, by hand")
    say("the counts", abs(s.strong_seen["last", 2] - 3) < 1e-12 and abs(s.bluffs_seen["last", 2] - 9) < 1e-12 and s.strong_seen["last", 1] == 0, "strong hands and bluffs of passes 520 to 1,000 alone, as put in")
    b = passes_of(p, {"last": (1, q), "avg": (200, avg)}, played)
    f = b[b.who == "last"].set_index("t")
    say("by pass", len(b) == 1801 and f.low_seeds[700] == 0 and f.low_seeds[701] == 1 and abs(f.call[1000] - x[3] * 19 / 20) < 1e-12 and abs(f.strong_seen[519] - 5) < 1e-12 and b[b.who == "avg"].t.min() == 200 and abs(f.error.loc[FIRST:].mean() - s.error["last"].mean()) < 1e-15,
        "the mean over seeds after every pass, and its mean over the late passes is the cell's error")
    print(f"{sum(results)} of {len(results)} hold")
    C.write(C.HOME / "verdict-tested.json", json.dumps(dict(ok=all(results), code=code())))
    sys.exit(not all(results))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("test", "verdict"):
        sys.exit(__doc__)
    C.begin(f"verdict {sys.argv[1]}")
    with C.lock(60):
        dict(test=test, verdict=verdict)[sys.argv[1]]()
