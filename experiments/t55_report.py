"""Topic 55: writes the tables and the picture; started by `t55_tables.py tables`, which says what the numbers are"""

import json
import math

import t55_games as S                                                       # first
import t55_tables as T

import numpy as np
import pandas as pd

SETTING = {"a": ("0.045", "5%", "the 6v6 bot's setting"), "b": ("0.1", "5%", ""), "c": ("0.1", "0", ""), "d": ("0.045", "5%", "odd opponents"), "e": ("0.045", "5%", "layers of 256")}
NAMES = {"a": "a: the bot's setting", "b": "b: pull 0.1", "c": "c: pull 0.1, no share", "d": "d: odd opponents", "e": "e: wider network"}
PAIRS = {"d over a": ("d", "a"), "e over a": ("e", "a")}
OTHERS = {"b over a (stronger pull, same share)": ("b", "a"), "c over b (the share taken away at pull 0.1)": ("c", "b"), "c over a": ("c", "a"), "e over d": ("e", "d")}


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def span(v, digits=2):
    return f"{v[0]:.{digits}f} ({v[1]:.{digits}f} to {v[2]:.{digits}f})"


def geo(x):
    return math.exp(np.log(x).mean())


def build(scores, course):
    """The text, and what the recount compares with; reads and writes nothing"""
    arms, v = sorted(set(scores.arm)), T.verdicts(scores)
    net = scores[scores.who == "net"]
    games = list(dict.fromkeys(net.game))
    kept = sorted(set(net.t))
    text = lambda x: f"{x:.4f}"                                             # noqa: E731
    out = ["# Topic 55, tables", "", "Written by `experiments/t55_tables.py tables`; how every number is made is described there. *Error:* NashConv over the payoff range. *Mean:* geometric, over ten games and two seeds. *Band:* 90%, by redrawing the "
           "games. *Hole factor:* the error after pass 1,000 over that with exact play at the rare places. *Stage:* mean error after passes 460, 480, 500 (first) or 960, 980, 1,000 (second, decides).", "", "## Verdicts", ""]
    one, rows = v["P1"], []
    rows.append(["**P1.** Mean hole factor of arm a", span((one["value"], *one["band"])), "", "at least 1.5, at most 1.2", f"**{one['verdict']}**", f"{one['games']} of {len(games)} games and {one['runs']} of {2 * len(games)} runs at 1.5 or more"])
    if "P2" in v:
        x = v["P2"]
        rows.append(["**P2.** The share's part of the mean ln hole factor at pull 0.1", f"{100 * x['value']:.0f}% gone ({100 * x['band'][0]:.0f}% to {100 * x['band'][1]:.0f}%)", "", "at least 50%, at most 20%; needs a factor of 1.65 without the share", f"**{x['verdict']}**",
                     f"factors {span(x['b'])} with it, {span(x['c'])} without"])
    for n, say in (("P3", "Odd opponents: error of d over a"), ("P4", "Wider: error of e over a")):
        if n in v:
            x = v[n]
            rows.append([f"**{n}.** {say}", span((x["value"], *x["band"])), span(x["first"]), "at most 0.67, at least 0.87", f"**{x['verdict']}**", f"the first stage alone would say: {x['verdict_first']}"])
    out += grid(["", "Result", "First stage", "Holds, against", "Verdict", ""], rows)
    if not {"d", "e"} <= set(arms):
        out += ["Arms d and e were not run: arm a's mean hole factor is under 1.5.", ""]

    # one game less
    rows = []
    for n, x in v.items():
        less = {g: T.verdicts(scores[scores.game != g])[n] for g in games}
        words = [y["verdict"] for y in less.values()]
        rows.append([n, f"{x['value']:.2f}", f"{min(y['value'] for y in less.values()):.2f} to {max(y['value'] for y in less.values()):.2f}", ", ".join(f"{w} {words.count(w)} times" for w in dict.fromkeys(words)), ", ".join(str(g) for g, y in less.items() if y["verdict"] != x["verdict"]) or "none"])
    out += ["### With one game left out", ""] + grid(["", "All games", "Range of the ten values", "Verdicts", "Games without which it changes"], rows)

    # the arms side by side
    out += ["## The arms side by side", ""]
    rows, stored = [], {}
    for a in arms:
        d, avg = net[net.arm == a], T.stage(scores, a, 2, who="avg")
        both, _, last = T.stays_open(scores, a)
        high = T.ends_high(scores, course, a)
        nofold = T.stage(scores, a, 2, "nofold")
        stored[a] = dict(hole=T.exp_band(T.by_game(T.ln_holes(scores, a))), open_last=last, open_both=both, ends_high=int((high.over > T.HIGH).sum()), stage={n: geo(T.stage(scores, a, n)) for n in T.STAGES}, nofold={n: geo(T.stage(scores, a, n, "nofold")) for n in T.STAGES},
                         average={n: geo(T.stage(scores, a, n, who="avg")) for n in T.STAGES}, at={int(t): geo(d[d.t == t].as_is) for t in kept})
        rows.append([f"**{a}**", *SETTING[a], *(text(geo(d[d.t == t].as_is)) for t in (100, 300, 500, 1000)), span(stored[a]["hole"]), f"{last} of {len(high)}", f"{both} of {len(high)}", text(geo(nofold)), text(geo(avg)), f"{stored[a]['ends_high']} of {len(high)}"])
    out += grid(["Arm", "Pull", "Share", "Extra", "Error at pass 100", "300", "500", "1,000", "Mean hole factor", "Runs with a factor of 1.5 or more at pass 1,000", "at 900 and at 1,000", "Error without folds, second stage", "Averaged weights, second stage", "Runs that end over 1.5 times above their own best"], rows)

    # beside the ratios
    def pairs(which):
        rows = []
        for say, (x, y) in which.items():
            if {x, y} <= set(arms):
                for what, column, who in (("last network (decides)", "as_is", "net"), ("without folds", "nofold", "net"), ("averaged weights", "as_is", "avg")):
                    for n in (2, 1):
                        r, diff, lower = T.beside(scores, x, y, n, column, who)
                        g = T.ratio(scores, x, y, n, column, who)
                        rows.append([say, what, "second" if n == 2 else "first", span(T.exp_band(g)), f"{math.exp(g.min()):.2f} to {math.exp(g.max()):.2f}", span(r), "{:+.4f} ({:+.4f} to {:+.4f})".format(*diff), f"{lower} of {len(games)}"])
        return grid(["", "Error", "Stage", "Mean ratio (band)", "Lowest and highest game", "Ratio of the mean errors", "Added error, mean over games", "Games with a lower mean error"], rows) if rows else []
    if t := pairs(PAIRS):
        out += ["## Beside P3 and P4", "", "*Added error:* the first arm's error minus the second's. Seeds are averaged as plain errors there and in the ratio of mean errors.", ""] + t
    if t := pairs(OTHERS):
        out += ["## Other pairs (no line, nobody asked beforehand)", ""] + t

    # game by game
    out += ["## Game by game", "", "Hole factor after pass 1,000 and mean error of the second stage, mean of both seeds' logs.", ""]
    hole, last = {a: T.by_game(T.ln_holes(scores, a)) for a in arms}, {a: T.by_game(np.log(T.stage(scores, a))) for a in arms}
    out += grid(["Game", *(f"Factor {a}" for a in arms), *(f"Error {a}" for a in arms)], [[g, *(f"{math.exp(hole[a][g]):.2f}" for a in arms), *(text(math.exp(last[a][g])) for a in arms)] for g in games])

    # the course
    out += ["## The course", "", "Mean error by pass (picture: `t55-course.png`).", ""]
    out += grid(["Pass", *arms], [[f"{t:,}", *(text(stored[a]["at"][t]) for a in arms)] for t in kept])
    rows = []
    for a in arms:
        h = T.ends_high(scores, course, a)
        rows.append([a, f"{int((h.over > T.HIGH).sum())} of {len(h)}", f"{geo(h.over):.2f}", f"{h.over.max():.2f}", f"{h.best.median():.0f} ({h.best.min():.0f} to {h.best.max():.0f})"])
    out += ["*Own best:* the lowest mean of three neighbouring readings.", ""] + grid(["Arm", "Runs that end over 1.5 times above their own best", "End over own best, mean", "Largest", "Pass of the best: median and range"], rows)

    # holes by pass
    out += ["## Exploring: when the holes appear, and what they are", "", "The rare places are the arm's own (passes 800 to 1,000) at every pass, exact play is the exact update's after pass 1,000. *Without folds:* the error over that with the folds of safe hands taken out at the rare places: if "
            "it equals the hole factor, the holes are these folds. *Safe:* every game that ends right after the call pays the caller at least 0.", ""]
    rows, stored["by_pass"] = [], {}
    for t in kept:
        cells = []
        for a in arms:
            d = net[(net.arm == a) & (net.t == t)]
            f, w = geo(d.as_is / d.exact), geo(d.as_is / d.nofold)
            stored["by_pass"][f"{a} {t}"] = f, w
            cells += [f"{f:.2f}", f"{w:.2f}", int((d.as_is / d.exact >= T.OPEN).sum()), f"{100 * d.fold_rare.mean():.1f}%"]
        rows.append([f"{t:,}", *cells])
    out += grid(["Pass", *(x for a in arms for x in (f"{a}: hole factor", "without folds", "runs at 1.5 or more", "fold at safe rare places"))], rows)
    d, rows = net[net.t.isin(range(100, 1001, 100))], []
    for a in arms:
        x = d[d.arm == a].assign(open=lambda y: y.as_is / y.exact >= T.OPEN).pivot(index=["game", "seed"], columns="t", values="open")
        begin = [next((t for t in x.columns if r[t]), None) for _, r in x.iterrows()]
        rows.append([a, *(sum(b == t for b in begin) for t in x.columns), sum(b is None for b in begin), int((x.any(axis=1) & ~x[1000]).sum())])
    out += ["Runs by the first pass (every 100th) after which their hole factor is 1.5 or more:", ""] + grid(["Arm", *(f"{t:,}" for t in range(100, 1001, 100)), "Never", "Closed again by pass 1,000"], rows)
    d = net[net.t == 1000]
    out += grid(["Arm", "Rare places of 1,160", "Safe places", "Safe and rare", "Fold there after pass 1,000", "Fold at the other safe places", "Hole factor of the averaged weights"],
                [[a, f"{x.rare.mean():.0f}", f"{x.safe.mean():.0f}", f"{x.safe_rare.mean():.0f}", f"{100 * x.fold_rare.mean():.1f}%", f"{100 * x.fold_common.mean():.3f}%", span(T.exp_band(T.by_game(T.ln_holes(scores, a, who="avg"))))] for a, x in d.groupby("arm")])
    return out, dict(verdicts=v, arms=stored)


def picture(course, path):
    """Mean error by pass, one line for each arm. Colours are told apart by colour-blind readers next to each other; the marks tell every pair apart"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    colours, marks = dict(zip("abcde", ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"))), dict(zip("abcde", "os^Dv"))
    ink, soft, hair = "#191919", "#666666", "#e4e4e4"
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
    fig.subplots_adjust(left=0.09, right=0.72, top=0.86, bottom=0.12)
    ends = []
    for a in sorted(set(course.arm)):
        x = np.log(course[course.arm == a].set_index("t").level).groupby("t").mean().sort_index()
        x = np.exp(x)
        ax.plot(x.index, x, color=colours[a], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        m = x[x.index % 100 == 0]
        ax.plot(m.index, m, marks[a], color=colours[a], ms=8, mec="white", mew=1.5, zorder=4, ls="none", clip_on=False)
        ends.append((float(x.loc[1000]), a))
    ax.set_yscale("log")
    low, high = np.exp(np.log(course.level).groupby([course.arm, course.t]).mean()).agg(["min", "max"])
    ax.set_ylim(low / 1.25, high * 1.15)
    ax.set_xlim(0, 1000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ticks = [y for y in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5) if low / 1.25 < y < high * 1.15]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
    ax.grid(axis="y", color=hair, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=soft, length=0, labelsize=10)
    ax.set_xlabel("Training pass", color=soft, fontsize=10.5)
    ax.set_ylabel("Error (NashConv, share of the payoff range)", color=soft, fontsize=10.5)
    # names at the lines' ends, moved apart and joined to them by a thin line
    ends.sort()
    a0, a1 = map(math.log, ax.get_ylim())
    place = [(math.log(y) - a0) / (a1 - a0) for y, _ in ends]
    at = place[:]
    for _ in range(200):
        for k in range(len(at) - 1):
            if (gap := 0.055 - (at[k + 1] - at[k])) > 0:
                at[k], at[k + 1] = at[k] - gap / 2, at[k + 1] + gap / 2
    for (y, a), p, q in zip(ends, place, at):
        ax.annotate("", xy=(1.004, p), xytext=(1.035, q), xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8), annotation_clip=False)
        ax.plot([1.047], [q], marks[a], color=colours[a], ms=8, mec="white", mew=1, transform=ax.transAxes, clip_on=False)
        ax.text(1.065, q, f"{NAMES[a]}, {100 * y:.1f}%", transform=ax.transAxes, va="center", color=ink, fontsize=10)
    fig.text(0.09, 0.945, "Error by training pass", color=ink, fontsize=13.5, weight="bold")
    fig.text(0.09, 0.9, "Geometric mean of ten games and two seeds each. Lower is better.", color=soft, fontsize=10.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def test(made, rng):
    """What goes in has to come out in the right cell"""
    d = made(rng, dict(a=0.5, b=0.1, c=0.9, d=0.0, e=0.4), dict(d=-0.6, e=0.3))
    d = d.assign(exact_now=d.exact, rare=600, safe=210, safe_rare=100, rare_now=500, fold_rare=0.25, fold_common=0.001)
    y = d[d.who == "net"][["game", "arm", "seed", "t", "as_is"]].rename(columns={"as_is": "level"}).assign(average=0.1, seconds=1.0)
    out, stored = build(d, y)
    row = lambda start, k=0: [c.strip() for c in [x for x in out if x.startswith(start)][k].split("|")[1:-1]]      # noqa: E731
    first = lambda c: float(c.split()[0].rstrip("%"))                       # noqa: E731
    near = lambda a, b, by=0.006: abs(a - b) < by                           # noqa: E731
    base = math.exp(np.log(d[(d.arm == "a") & (d.who == "net")].as_is).mean())
    ok = [near(first(row("| **P1.")[1]), math.exp(0.5)), row("| **P1.")[4] == "**holds**", row("| **P2.")[1].startswith("89% gone"), row("| **P2.")[4] == "**holds**", near(first(row("| **P3.")[1]), math.exp(-0.6)), row("| **P3.")[4] == "**holds**",
          near(first(row("| **P4.")[1]), math.exp(0.3)), row("| **P4.")[4] == "**against**"]
    ok += [near(float(row("| **a**")[4]), base, 6e-5), near(float(row("| **d**")[7]), base * math.exp(-0.6), 6e-5), near(first(row("| **c**")[8]), math.exp(0.9)), row("| **a**")[9] == "20 of 20", row("| **a**")[10] == "20 of 20", row("| **d**")[10] == "0 of 20",
           near(float(row("| **e**")[11]), base * math.exp(0.3) / 2, 6e-5), row("| **e**")[13] == "0 of 20"]
    ok += [near(first(row("| d over a | without folds | second")[3]), math.exp(-0.6)), near(first(row("| d over a | last network (decides) | first")[5]), math.exp(-0.6)), row("| d over a | averaged weights | first")[7] == "10 of 10", row("| e over a | averaged weights | second")[7] == "0 of 10",
           row("| d over a | last network (decides) | second")[6].startswith("-"), row("| e over a | last network (decides) | second")[6].startswith("+")]
    ok += [near(first(row("| 300 |", 1)[1]), math.exp(0.5)), near(first(row("| 300 |", 1)[2]), 2), row("| 300 |", 1)[4] == "25.0%", len(stored["arms"]["by_pass"]) == 5 * 14]
    ok += [row("| P3 | 0.5")[3] == "holds 10 times", row("| P3 | 0.5")[4] == "none", row("| a | 20 |")[1:] == ["20", *["0"] * 9, "0", "0"], row("| d | 0 |")[-2:] == ["20", "0"]]
    small = build(d[d.arm.isin(list("abc"))], y[y.arm.isin(list("abc"))])[0]
    ok += [any("d and e were not run" in x for x in small), not any(x.startswith("| **P3.") for x in small)]
    return ok


def tables():
    import t55_runs as R
    go = json.loads((S.HOME / "go.json").read_text())["go"]
    arms = "abcde" if go else "abc"
    scores, course = T.read(arms)
    out, stored = build(scores, course)
    here = S.RESULTS / "t55"
    scores.to_csv(f"{here}-scores.csv.gz", index=False)
    course.to_csv(f"{here}-course.csv.gz", index=False)
    (S.RESULTS / "t55-verdicts.json").write_text(json.dumps(stored, indent=1))
    picture(course, f"{here}-course.png")
    d = pd.read_csv(S.TABLE, keep_default_na=False)
    gone = d[d.dropped != ""]
    out += ["## Games", "", f"`{S.name_of('...')}`, topic 51's list from place {S.BEFORE + 1} to {d.place.max()}: {len(d)} seeds looked at, {len(d) - len(gone)} count (`t55-games.csv`).", ""]
    out += grid(["Passed over", "Place", "Why"], [[r.seed, r.place, r.dropped] for r in gone.itertuples()])
    out += [f"Seconds a run: " + ", ".join(f"{a} {x:.0f}" for a, x in course.groupby("arm").seconds.mean().items()) + f". {S.spent() / 60:.1f} core-minutes in all."]
    (S.RESULTS / "t55-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
