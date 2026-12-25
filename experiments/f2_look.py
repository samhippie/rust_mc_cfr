"""Follow-up F2, step 2, looked at after the verdicts were known: no lines, not planned

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f2_look.py        adds its section to results/f2-tables.md (in the place of an older one) and prints it

  INDEPENDENT  how far two runs' policies are from each other after pass 100: at each place half the sum of the differences, weighted by the visits of the first. If the new program had begun with the old one's weights or
               played its games, runs with the same seed number would be closer than others
  ARM B        new over old by pass, as it is and with exact play at rare places
  SEEDS        are two seeds further apart in the new program? Old and new are swapped at random in whole games, all three arms together, 20,000 times
"""
import csv
import math
import sys

sys.dont_write_bytecode = True
import f1_recount as R
import f2_verdict as V
import numpy as np

MARK = "## Looked at afterwards (no lines, not planned)"


def main():
    d = V.read("new")
    seeds = [int(r["seed"]) for r in csv.DictReader(open(R.RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    folder = dict(old=R.DATA / "t55/parts", new=R.DATA / "f2/runs")
    pairs = {"old 1, old 2": (("old", 1), ("old", 2)), "new 1, new 2": (("new", 1), ("new", 2)), "new 1, old 1": (("new", 1), ("old", 1)), "new 2, old 2": (("new", 2), ("old", 2)), "new 1, old 2": (("new", 1), ("old", 2)), "new 2, old 1": (("new", 2), ("old", 1))}
    far = {a: {k: [] for k in pairs} for a in V.ARMS}
    for s in seeds:
        g = R.Ends(s)
        for a in V.ARMS:
            q = {(run, r): R.kept(f / f"{s}-{a}", g.n)["net", r, 100] for run, f in folder.items() for r in (1, 2)}
            for k, (x, y) in pairs.items():
                w = g.visits(q[x])
                far[a][k].append((w * np.abs(q[x] - q[y]).sum(1) / 2).sum() / w.sum())
    out = [MARK, "", "Written by `f2_look.py`.", "", "### Are the new runs independent of the old ones?", "", "Mean distance of two runs' policies after pass 100, weighted by visits. Runs with the same seed number in both programs are no closer than others if the programs don't share random numbers.", ""]
    out += V.T.grid(["Arm", *pairs], [[a, *(f"{np.mean(x):.4f}" for x in far[a].values())] for a in V.ARMS])

    out += ["### Arm b, new over old by pass", ""]
    r = {(c, t): V.by_game(V.level(d, "new", "b", c, (t,))) - V.by_game(V.level(d, "old", "b", c, (t,))) for c in ("as_is", "exact") for t in V.KEPT}
    span = lambda x: "{:.2f} ({:.2f} to {:.2f})".format(*V.spread(x))       # noqa: E731
    out += V.T.grid(["Pass", "As it is", "With exact play at rare places", "Games in which new is lower"], [[f"{t:,}", span(r["as_is", t]), span(r["exact", t]), f"{int((r['as_is', t] < 0).sum())} of 10"] for t in V.KEPT])
    # how often two sets of one program's runs look like that: the runs of each game dealt anew to `old` and `new` (3 ways to split 4 runs in pairs, 2 to name them)
    x = {(run, t): V.level(d, run, "b", passes=(t,)).unstack().to_numpy() for run in ("old", "new") for t in V.KEPT}
    all_ = np.stack([np.concatenate([x["old", t], x["new", t]], 1) for t in V.KEPT])                                     # pass, game, run
    splits = [((0, 1), (2, 3)), ((2, 3), (0, 1)), ((0, 2), (1, 3)), ((1, 3), (0, 2)), ((0, 3), (1, 2)), ((1, 2), (0, 3))]
    part = np.stack([all_[:, :, list(n)].mean(2) - all_[:, :, list(o)].mean(2) for o, n in splits])                       # split, pass, game
    rng = np.random.default_rng(11)
    pick = rng.integers(6, size=(20_000, 10))
    means = part[pick, :, np.arange(10)].mean(1)                                                                          # deal, pass
    real, middle = part[0].mean(1), [V.KEPT.index(t) for t in range(500, 1001, 100)]
    p_most = float((np.abs(means).max(1) >= np.abs(real).max() - 1e-12).mean())
    p_mean = float((np.abs(means[:, middle].mean(1)) >= abs(real[middle].mean()) - 1e-12).mean())
    out += [f"*Chance?* The four runs of each game dealt anew to the two programs, 20,000 times: a mean ratio as far from 1 as the real one ({math.exp(real[middle].mean()):.3f}, passes 500 to 1,000) comes in {100 * p_mean:.0f}% of the deals, a single pass as far off as the worst real one in {100 * p_most:.0f}%.", ""]

    out += ["### Are two seeds further apart in the new program?", ""]
    gap = {(run, a): (lambda y: (y[1] - y[2]).to_numpy() ** 2)(V.level(d, run, a).unstack("seed")) for run in ("old", "new") for a in V.ARMS}
    o, n = (np.stack([gap[run, a] for a in V.ARMS]) for run in ("old", "new"))                                            # arm, game
    ratio = lambda o, n: np.log(n.mean(-1) / o.mean(-1)).mean(-1) / 2       # noqa: E731   mean over arms of ln(new spread / old spread)
    real = ratio(o, n)
    flip = rng.integers(2, size=(20_000, 1, 10)).astype(bool)
    drawn = ratio(np.where(flip, n, o), np.where(flip, o, n))
    p = float((np.abs(drawn) >= abs(real) - 1e-12).mean())
    out += [f"New over old, root mean square: " + ", ".join(f"{a} {math.sqrt(gap['new', a].mean() / gap['old', a].mean()):.2f}" for a in V.ARMS) + f"; mean {math.exp(real):.2f}. With old and new swapped at random in whole games, as much or more either way comes in {100 * p:.0f}% of the cases.", ""]
    page = R.RESULTS / "f2-tables.md"
    text = page.read_text(encoding="utf-8").split(MARK)[0].rstrip("\n")
    page.write_text(text + "\n\n" + "\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
