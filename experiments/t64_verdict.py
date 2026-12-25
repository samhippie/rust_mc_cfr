"""Topic 64: verdicts and tables from the finished runs (t64_runs.py)            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t64_verdict.py test       made-up numbers on both sides of every line, and made-up files whose right answers are known
    python experiments/t64_verdict.py verdict    results/t64-scores.csv, t64-by-pass.csv, t64-verdicts.json, t64-tables.md; refuses unless all 24 parts and the control's 6 are there

Plan and amendments: research_topics_7/64-practice-too-thin.md in claude-scratch. ERROR: NashConv over the payoff range, last policy.
STAGE ERROR of a run: the mean over passes 960, 980 and 1,000. Of a CELL (kind of game, bets, player, pull): the geometric mean over its two seeds.

  P1      thin games: for each bet size and player the lower of the stage errors at the two pulls; network over table; geometric mean over the three bet sizes. `go on` at 0.67 or less, `stop` at 1 or more, else
          `between` (size only, nothing larger is started from here)
  NOISE   a cell is noisy if its two seeds' stage errors differ by 2 times or more. `stop` if more than a quarter of the 24 cells are noisy, or more than a quarter of the 12 thin ones; else `fine`
  RESULT  `go on` if P1 says so and the noise is fine. `stop` if P1 says so. `stop, too noisy` if only the noise does: then the seeds don't tell, and the page can't say that the network isn't ahead. Else `between`
CONTROL (amendment 9, no line of its own): the thin table once more at the network's rate, player `slow`. P1's ratio against the better of both rates and both pulls. `table's rate` if P1 says `go on` and this
          ratio is over 0.67: then the page says that the full design would first have to choose the table's rate in thin games. It changes neither P1 nor the noise's count
Beside them, without a line: the same ratio for the thick games and for the averaged weights, the effect of the pull, places never visited and the error with exact play there.
"""

import itertools
import json
import math
import sys

sys.dont_write_bytecode = True
import t64_core as C

C.settle()
import numpy as np
import pandas as pd

CELL = ["kind", "bets", "player", "pull"]
MORE = ["exact_unseen", "exact_under10", "unseen", "under10", "median_seen", "rare_now", "unseen_even"]


# ---------------------------------------------------------------- the lines


def judge_p1(x):
    return "go on" if x <= 0.67 else "stop" if x >= 1 else "between"


def judge_noise(thin, all_):
    """thin, all_: the cells' ratios of the worse to the better seed"""
    over = lambda x: sum(r >= 2 for r in x) > len(x) / 4                    # noqa: E731
    return "stop" if over(all_) or over(thin) else "fine"


def result(p1, noise):
    return "stop" if p1 == "stop" else "stop, too noisy" if noise == "stop" else p1


def judge_control(p1, against_both):
    return "table's rate" if judge_p1(p1) == "go on" and judge_p1(against_both) != "go on" else "nothing to add"


def geo(x):
    return math.exp(sum(math.log(v) for v in x) / len(x))


def stage(scores, who="net", column="error", control=False):
    """The stage error of every run: a series over CELL and seed. control: of the control's runs, and only them"""
    d = scores[(scores.who == who) & scores.t.isin(C.STAGE) & ((scores.player == C.SLOW) == control)]
    x = d.groupby(CELL + ["seed"])[column].agg(["mean", "size"])
    assert (x["size"] == len(C.STAGE)).all() and len(x) == (12 if control else 48), len(x)
    return x["mean"]


def cells(runs):
    x = runs.groupby(CELL).agg([geo, "size"])
    assert (x["size"] == len(C.SEEDS)).all() and len(x) in (24, 6)
    return x["geo"]


def ahead(cell, kind):
    """Network over table at the better pull of each: by bet size, and their geometric mean; which pulls were the better ones"""
    best = {(b, p): min((cell[kind, b, p, a], a) for a in C.PULLS) for b, p in itertools.product(cell.index.get_level_values("bets").unique(), C.PLAYERS)}
    by = {b: best[b, "net"][0] / best[b, "table"][0] for b in dict.fromkeys(b for b, _ in best)}
    assert len(by) == 3
    return geo(by.values()), by, {f"{b} {p}": v[1] for (b, p), v in best.items()}


def both_rates(cell, slow):
    """Thin games: network over table at the better pull of each, the table at the better of its two rates as well"""
    best = lambda c, b, p: min(c["thin", b, p, a] for a in C.PULLS)         # noqa: E731
    bets = list(cell.index.get_level_values("bets").unique())
    by = {b: best(cell, b, "net") / min(best(cell, b, "table"), best(slow, b, C.SLOW)) for b in bets}
    return dict(ratio=geo(by.values()), by_bets=by, slow_over_own=geo([best(slow, b, C.SLOW) / best(cell, b, "table") for b in bets]), slow_over_own_by_bets={b: best(slow, b, C.SLOW) / best(cell, b, "table") for b in bets})


def pull_effect(cell, kind, player):
    """Error at pull 0.1 over error at 0.045: by bet size, and their geometric mean"""
    by = {b: cell[kind, b, player, 0.1] / cell[kind, b, player, 0.045] for b in cell.index.get_level_values("bets").unique()}
    return geo(by.values()), by


def verdicts(scores):
    runs, average = stage(scores), stage(scores, "avg")
    cell, smooth = cells(runs), cells(average)
    spread = {tuple(k): float(x.max() / x.min()) for k, x in runs.groupby(CELL)}
    thin, all_ = [v for k, v in spread.items() if k[0] == "thin"], list(spread.values())
    p1, by, pulls = ahead(cell, "thin")
    noise = judge_noise(thin, all_)
    slow = stage(scores, control=True)
    control = both_rates(cell, cells(slow))
    control |= dict(seed_alone={s: both_rates(runs.xs(s, level="seed"), slow.xs(s, level="seed"))["ratio"] for s in C.SEEDS}, says=judge_control(p1, control["ratio"]), spread={" ".join(map(str, k)): float(x.max() / x.min()) for k, x in slow.groupby(CELL)})
    single = {s: ahead(runs.xs(s, level="seed"), "thin")[0] for s in C.SEEDS}
    out = dict(P1=dict(ratio=p1, by_bets=by, better_pull=pulls, seed_alone=single, verdict=judge_p1(p1)),
               noise=dict(noisy=sum(v >= 2 for v in all_), of=len(all_), noisy_thin=sum(v >= 2 for v in thin), of_thin=len(thin), median=float(np.median(all_)), median_thin=float(np.median(thin)), worst=max(all_), verdict=noise),
               result=result(judge_p1(p1), noise), control=control, thick=dict(zip(("ratio", "by_bets", "better_pull"), ahead(cell, "thick"))),
               averaged={k: ahead(smooth, k)[0] for k in C.KINDS}, pull={f"{k} {p}": dict(zip(("ratio", "by_bets"), pull_effect(cell, k, p))) for k in C.KINDS for p in C.PLAYERS},
               spread={" ".join(map(str, k)): v for k, v in spread.items()})
    return out


# ---------------------------------------------------------------- the files


def load(home=C.HOME):
    scores, course = [], []
    for kind, bet, player, pull in [*itertools.product(C.KINDS, C.bets(), C.PLAYERS, C.PULLS), *itertools.product(("thin",), C.bets(), (C.SLOW,), C.PULLS)]:
        stem = C.stem_of(kind, bet, player, pull).name
        a, b = pd.read_csv(home / "scores" / f"{stem}.csv"), pd.read_csv(home / "parts" / f"{stem}.csv")
        for d in (a, b):
            for k, v in zip(CELL, (kind, bet, player, pull)):
                d[k] = v
        assert len(a) == 2 * (len(C.KEPT) + sum(t >= 200 for t in C.KEPT)) and not a.duplicated(["who", "seed", "t"]).any(), stem
        x = a.merge(b, on=["seed", "t"], how="inner")                       # readings at multiples of 100 have both
        assert len(x) >= 38 and (x.error == np.where(x.who == "net", x.level, x.average)).all(), f"{stem}: the scores aren't the trainer's own readings"
        scores.append(a[CELL + ["who", "seed", "t", "error"] + MORE])
        course.append(b[CELL + ["seed", "t", "level", "average", "norm_bites", "moved20", "spread"]])
    return pd.concat(scores, ignore_index=True), pd.concat(course, ignore_index=True)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def tables(scores, v):
    pct = lambda x: f"{100 * x:.3g}%"                                       # noqa: E731
    runs = pd.concat([stage(scores), stage(scores, control=True)])
    cell = pd.concat([cells(stage(scores)), cells(stage(scores, control=True))])
    rest = {c: scores[(scores.who == "net") & (scores.t == 1000)].groupby(CELL)[c].mean() for c in ("unseen", "under10", "median_seen", "rare_now")}
    never = {c: pd.concat([cells(stage(scores, "net", c)), cells(stage(scores, "net", c, control=True))]) for c in ("exact_unseen", "exact_under10")}
    out = [f"P1, thin games, network over table at the better pull of each: **{v['P1']['ratio']:.3g}** ({v['P1']['verdict']}); seed 1 alone {v['P1']['seed_alone'][1]:.3g}, seed 2 alone {v['P1']['seed_alone'][2]:.3g}. Thick games by the same rule: {v['thick']['ratio']:.3g}.",
           f"Noise: {v['noise']['noisy']} of 24 cells noisy, {v['noise']['noisy_thin']} of the 12 thin ones ({v['noise']['verdict']}). Result: **{v['result']}**.",
           f"Control: P1's ratio against the better of the table's two rates {v['control']['ratio']:.3g} ({v['control']['says']}); seed 1 alone {v['control']['seed_alone'][1]:.3g}, seed 2 alone {v['control']['seed_alone'][2]:.3g}. "
           f"The table at rate 0.001 over the table at its own, better pull of each: {v['control']['slow_over_own']:.3g}.\n",
           table(["Game", "Bets", "Player", "Pull", "Error, seeds 1 and 2", "Mean", "Never visited", "Error, exact there", "Under 10 visits", "Error, exact there", "Median visits a run"],
                 [[*k, " / ".join(pct(x) for x in runs[k]), pct(cell[k]), f"{rest['unseen'][k] / C.KINDS[k[0]][1]:.1%}", pct(never["exact_unseen"][k]), f"{rest['under10'][k] / C.KINDS[k[0]][1]:.1%}", pct(never["exact_under10"][k]), f"{rest['median_seen'][k]:,.0f}"]
                  for k in cell.index]),
           table(["Error at pull 0.1 over 0.045", *C.bets(), "Mean"], [[k, *(f"{x['by_bets'][b]:.2f}" for b in C.bets()), f"{x['ratio']:.2f}"] for k, x in v["pull"].items()]),
           table(["Network over table", *C.bets(), "Mean", "Averaged weights"], [[k, *(f"{x['by_bets'][b]:.2f}" for b in C.bets()), f"{x['ratio']:.2f}", f"{v['averaged'][k]:.2f}"] for k, x in (("thin", v["P1"]), ("thick", v["thick"]))])]
    return "\n".join(out)


def verdict():
    scores, course = load()
    v = verdicts(scores)
    scores.to_csv(C.RESULTS / "t64-scores.csv", index=False)
    course.to_csv(C.RESULTS / "t64-by-pass.csv", index=False)
    (C.RESULTS / "t64-verdicts.json").write_text(json.dumps(v, indent=1))
    text = tables(scores, v)
    (C.RESULTS / "t64-tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


# ---------------------------------------------------------------- tests


def made(value, seeds=(1.0, 1.0), wrong=1.0, slow=1.5):
    """Made-up scores: value(kind, bets, player, pull) is a cell's stage error; the seeds stand `seeds` times it. Passes 960, 980, 1,000 are 0.5, 1 and 1.5 times the run's, every other pass and the
    averaged weights something that mustn't count. The control is `slow` times the table's cell, with the pulls exchanged"""
    rows = []
    every = [*itertools.product(C.KINDS, C.BETS, C.PLAYERS, C.PULLS), *itertools.product(("thin",), C.BETS, (C.SLOW,), C.PULLS)]
    for (kind, bet, player, pull), who, (s, f), t in itertools.product(every, ("net", "avg"), zip(C.SEEDS, seeds), C.KEPT):
        x = (slow * value(kind, bet, "table", C.PULLS[1 - C.PULLS.index(pull)]) if player == C.SLOW else value(kind, bet, player, pull)) * f * {960: 0.5, 980: 1.0, 1000: 1.5}.get(t, 40 * wrong) * (1 if who == "net" else 30 * wrong)
        rows.append([kind, bet, player, pull, who, s, t, x, x, x, *[0] * (len(MORE) - 2)])
    return pd.DataFrame(rows, columns=CELL + ["who", "seed", "t", "error"] + MORE)


def test():
    ok = []

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    say("P1's lines", [judge_p1(x) for x in (0.1, 0.6699, 0.67, 0.6701, 0.9999, 1.0, 1.47)] == ["go on"] * 3 + ["between"] * 2 + ["stop"] * 2, "0.6699 and 0.67 go on, 0.6701 and 0.9999 between, 1 and the old 1.47 stop")
    cases = {(0, 0): "fine", (3, 6): "fine", (4, 4): "stop", (3, 7): "stop", (0, 6): "fine", (0, 7): "stop", (4, 6): "stop"}
    found = {}
    for thin, all_ in cases:
        x, y = [2.5] * thin + [1.9999] * (12 - thin), [2.5] * (all_ - thin) + [1.0] * (12 - all_ + thin)
        found[thin, all_] = judge_noise(x, x + y)
    say("the noise lines", found == cases and judge_noise([2.0] * 4 + [1] * 8, [1] * 24) == "stop" and judge_noise([1.9999] * 12, [1.9999] * 24) == "fine",
        "3 thin and 6 of 24 cells are fine; 4 thin alone, 7 of 24 with 3 or no thin one, and 4 thin with 6 of 24 stop; a cell counts from exactly 2 times on, not at 1.9999")
    say("both together", [result(a, b) for a in ("go on", "between", "stop") for b in ("fine", "stop")] == ["go on", "stop, too noisy", "between", "stop, too noisy", "stop", "stop"], "noise turns `go on` and `between` into `stop, too noisy`; P1's own stop stays")

    # whole tables. The better pull differs between the players; bet sizes weigh alike; the thick games and the averages mustn't count
    base = {"1-1": 0.01, "1-2": 0.02, "2-4": 0.04}
    for ratios, want in (((0.5, 0.67, 0.67 ** 3 / 0.335 * 0.9999), "go on"), ((0.5, 0.67, 0.67 ** 3 / 0.335 * 1.001), "between"), ((0.5, 1.0, 1.99), "between"), ((0.5, 1.0, 2.001), "stop"), ((2, 2, 0.05), "go on")):
        by = dict(zip(base, ratios))

        def value(kind, bet, player, pull):
            better = {"net": 0.1, "table": 0.045}[player]
            return base[bet] * (by[bet] if player == "net" else 1) * (1 if pull == better else 3) * (1 if kind == "thin" else 7 if player == "net" else 1)

        v = verdicts(made(value, (0.8, 1.25)))
        good = v["P1"]["verdict"] == want == v["result"] and abs(v["P1"]["ratio"] / geo(ratios) - 1) < 1e-12 and set(v["P1"]["better_pull"].values()) == {0.1, 0.045} and v["P1"]["better_pull"]["1-1 net"] == 0.1
        good &= abs(v["thick"]["ratio"] / (7 * geo(ratios)) - 1) < 1e-12 and abs(v["pull"]["thin net"]["ratio"] - 1 / 3) < 1e-12 and abs(v["pull"]["thick table"]["ratio"] - 3) < 1e-12 and v["noise"]["noisy"] == 0
        say(f"made-up runs, ratios {', '.join(f'{r:.3g}' for r in ratios)}", good, f"P1 {v['P1']['ratio']:.4f}, {v['P1']['verdict']}; pulls, thick games and seeds as made")
    flat = lambda *k: 0.01 * (0.5 if k[2] == "net" else 1)                  # noqa: E731
    v = verdicts(made(flat, (1, 1), wrong=1.0))
    w = verdicts(made(flat, (1, 1), wrong=0.001))
    say("what doesn't count", v["P1"] == w["P1"] and v["noise"] == w["noise"], "other passes and the averaged weights change nothing")
    for seeds, want in (((1, 1.99), "go on"), ((1, 2.01), "stop, too noisy")):
        v = verdicts(made(flat, seeds))
        say(f"made-up seeds {seeds[1] / seeds[0]:.2f} times apart", v["result"] == want and v["noise"]["noisy"] == (24 if seeds[1] > 2 else 0), v["result"])
    d = made(flat)
    for n, (thin, thick), want in ((1, (3, 3), "go on"), (2, (4, 0), "stop, too noisy"), (3, (3, 4), "stop, too noisy"), (4, (0, 6), "go on")):
        x = d.copy()
        names = [k for k in dict.fromkeys(map(tuple, x[CELL].to_numpy()))]
        for k in [k for k in names if k[0] == "thin"][:thin] + [k for k in names if k[0] == "thick"][:thick]:
            here = (x[CELL] == list(k)).all(axis=1)
            x.loc[here & (x.seed == 1), "error"] *= 0.7
            x.loc[here & (x.seed == 2), "error"] /= 0.7                     # the cell's mean stays
        v = verdicts(x)
        say(f"{thin} thin and {thick} thick cells noisy", v["result"] == want and v["noise"]["noisy"] == thin + thick and abs(v["P1"]["ratio"] - 0.5) < 1e-12, v["result"])
    say("the control's words", [judge_control(a, b) for a, b in ((0.5, 0.67), (0.5, 0.6701), (0.67, 1.2), (0.6701, 1.2), (1.1, 1.3))] == ["nothing to add"] + ["table's rate"] * 2 + ["nothing to add"] * 2, "speaks up only where P1 goes on and the ratio against both rates is over 0.67")
    for slow, want, says in ((1.5, 0.5, "nothing to add"), (0.75, 0.5 / 0.75, "nothing to add"), (0.74, 0.5 / 0.74, "table's rate"), (0.4, 1.25, "table's rate")):
        v = verdicts(made(flat, slow=slow))
        say(f"control at {slow} times the table's error", abs(v["control"]["ratio"] / want - 1) < 1e-12 and v["control"]["says"] == says and v["result"] == "go on" and abs(v["P1"]["ratio"] - 0.5) < 1e-12 and v["noise"]["of"] == 24
            and abs(v["control"]["slow_over_own"] / slow - 1) < 1e-12, f"against both rates {v['control']['ratio']:.4f}, {says}; P1 and the 24 cells unchanged")
    say("the page's tables", "P1, thin games" in tables(d, verdicts(d)), "can be written")
    print(f"{sum(ok)} of {len(ok)} hold")
    sys.exit(not all(ok))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("test", "verdict"):
        sys.exit(__doc__)
    dict(test=test, verdict=verdict)[sys.argv[1]]()
