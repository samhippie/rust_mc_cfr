"""Topic 10 follow-up 1: a response test for growth

    python analysis/f10_grow.py          -> results/f10-grow.md
    python analysis/f10_grow.py gcount   reads the `lab cycle` logs of experiments/f10_cycle.py gcount
                                         (F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/gcount-*-log.txt)
                                         -> results/f10-gcount.csv (+ .gz); the table reads that

Data (all .csv.gz alone suffice):
  model     results/f10-grow-model.csv (experiments/f10_models.py grow): one infoset, noise-driven
            (true g 1e-3 and 0.05 at S = 20, white push) or self-caused (true g 0.5 to 8 at S = 1),
            5 seeds each, 10,000 passes, theta adaptive as gainp's; PMU's lift, GROW's trigger with
            growth by L, and the response test (mean of clipped per-pass fits or pooled; W 10 or 20;
            block 10 W fixed or doubling)
  lab       experiments/f10_runs.py at 50,000 on scaled copies (K = 1, 1 +- 1e-10, 1 +- 2e-10), precise:
            UCF (f10-ucf), GTMEAN (f10-gtmean), GTPOOL (f10-gtpool), GROW (topic 14's f14-growref where
            it has the copy, after f10-growcheck reproduces two of its runs; f10-grow for the rest)
Scores: log10 min(average, last iterate) NashConv at 50,000, floored at 2e-15 x range (rel2).
Comparisons as topic 14's (analysis/f14_common.py compare): geometric-mean ratio over games with its
5-95% band from drawing one copy per game per arm; a per-game win or loss only if it holds in every
pairing of copies; "10x behind" in every copy (the arm's best copy an order behind the other's worst)
and by medians.
Follow-up 1's prediction: in the noise model no infoset is lifted more than twice in 10,000
passes (PMU lifts without bound); in the lab the rule solves at least one of E18's two stall games
(signal:seed=9, leduc+noise:0.1:953+skew:2:122) and freezes at most 2 of the 12 games PMU froze.
Against: it solves neither, or still freezes 6 or more. Solved here: rel2 at -13 or below in at
least 3 of the 5 copies (also given: in every copy). Frozen (topic 14's code, E18's wording): 10x
behind UCF and moving less than an order between 5,623 and 50,000, in every copy (and by medians).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("f14_common", HERE / "f14_common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
pd = c.pd
spec = importlib.util.spec_from_file_location("f10_runs", ROOT / "experiments" / "f10_runs.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

KEYS = {r.UCF: "UCF", r.GROW: "GROW", r.GTMEAN: "GTMEAN", r.GTPOOL: "GTPOOL"}
STALL = ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]


def gcount():
    """growth counts printed by `lab cycle` (this round's binary) for GTMEAN and GTPOOL at 10,000"""
    import re
    rows = []
    for log in sorted(Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10").glob("gcount-*-log.txt")):
        for line in log.read_text(encoding="utf-8").splitlines():
            m = re.match(r"(\S+) (pdcfr\S+): .*?pace: (\d+) shrinks, (\d+) lifts; growth: (\d+) grown, (\d+) kept, (\d+) undone", line)
            if m:
                g, rule = m.group(1), m.group(2)
                arm = {r.GTMEAN: "GTMEAN", r.GTPOOL: "GTPOOL"}[rule]
                rows.append(dict(game=g, arm=arm, steps=10000, shrinks=int(m.group(3)), grown=int(m.group(5)), kept=int(m.group(6)),
                                 undone=int(m.group(7))))
    d = pd.DataFrame(rows).sort_values(["game", "arm"])
    d.to_csv(c.RESULTS / "f10-gcount.csv", index=False)
    import gzip
    import shutil
    with open(c.RESULTS / "f10-gcount.csv", "rb") as f, gzip.open(str(c.RESULTS / "f10-gcount.csv") + ".gz", "wb", compresslevel=9) as z:
        shutil.copyfileobj(f, z)
    print(d.to_string(index=False))


def gcount_table(out):
    d = read("f10-gcount.csv")
    out += ["## How many growths the test keeps", "",
            "`lab cycle` to 10,000 on the unscaled game (experiments/f10_cycle.py gcount): growths started, kept and undone by then "
            "(started less kept less undone are still pending).", "",
            "| game | arm | grown | kept | undone | kept / decided |", "|---|---|---|---|---|---|"]
    for _, x in d.iterrows():
        out.append(f"| {x.game} | {x.arm} | {x.grown} | {x.kept} | {x.undone} | {x.kept / max(x.kept + x.undone, 1):.2f} |")
    out.append("")


def read(name):
    p = c.RESULTS / name
    return pd.read_csv(p if p.exists() else Path(str(p) + ".gz"))


def runs():
    """every run's trajectory, GROW from topic 14 where it has the copy and from f10-grow otherwise"""
    frames = [read(f"f10-{n}.csv") for n in ("ucf", "gtmean", "gtpool")]
    ref = read("f14-growref.csv")
    ref = ref[ref.rule == r.GROW]
    want = {r.scaled(g, k) for g in r.GAMES16 for k in r.SCALES5}
    frames.append(ref[ref.game.isin(want)])
    if c.source("f10-grow.csv").exists():
        frames.append(read("f10-grow.csv"))
    d = pd.concat(frames, ignore_index=True)
    d["rule_key"] = d.rule.map(KEYS)
    parts = d.game.map(c.split_scale)
    d["base"] = [p[0] for p in parts]
    d["copy"] = [f"scale:{p[1]}" for p in parts]
    return d


def reproduction():
    new = read("f10-growcheck.csv")
    ref = read("f14-growref.csv")
    rows = []
    for g, x in new.groupby("game"):
        y = ref[(ref.game == g) & (ref.rule == r.GROW)]
        cols = ["steps", "nash_conv", "nash_conv_last", "value"]
        a = x[cols].sort_values(cols).to_numpy()
        b = y[cols].sort_values(cols).to_numpy()
        same = bool(a.shape == b.shape and (a == b).all())
        rows.append(f"| {g} | {len(x)} | {len(y)} | {same} | {x.nash_conv.min():.4g} |")
    return rows


def movement(traj, g, rule):
    out = []
    floor = 2e-15 * c.payoff_range(g)
    for _, x in traj[(traj.base == g) & (traj.rule_key == rule)].groupby("run_id"):
        at = x.set_index("steps")
        if 5623 not in at.index or 50_000 not in at.index:
            continue
        s = lambda step: np.log10(max(min(at.loc[step, "nash_conv"], at.loc[step, "nash_conv_last"]), floor))  # noqa: E731
        out.append(s(5623) - s(50_000))
    return out


def model_tables(out):
    d = read("f10-grow-model.csv")
    d["cfg"] = np.where(d.trigger == "pmu", np.where(d.test, "PMU + test (" + d.stat.fillna("") + ", W 10)", "PMU"),
                        np.where(d.test, "GROW by " + d.L.map("{:g}".format) + " + test (" + d.stat.fillna("") + ", W " + d.W.fillna(0).map("{:g}".format)
                                 + np.where(d.doubling, ", block doubling", ", block 10 W") + ")", "GROW by " + d.L.map("{:g}".format)))
    d["case2"] = np.where(d.case == "noise", "noise, g " + d.g_true_start.map("{:g}".format), "self, g " + d.g_true_start.map("{:g}".format))
    cases = list(dict.fromkeys(d.case2))
    out += ["## The model", "",
            "Lifts kept in 10,000 passes, largest over 5 seeds (noise cases: follow-up 1 wants at most 2), and the true g at the end, largest over "
            "the seeds (self cases: below the cycle threshold 2 at theta 0 means the cycle is cured; noise and the stable self g 0.5 need no "
            "growth). Last column: the median over runs of the test's after / before ratio (a self-caused gain should give 1 / L, the floor 1).", "",
            "| rule | " + " | ".join(f"kept: {x}" for x in cases) + " | " + " | ".join(f"final g: {x}" for x in cases if x.startswith("self")) + " | median after / before (noise, self) |",
            "|---|" + "---|" * (len(cases) + sum(x.startswith("self") for x in cases) + 1)]
    for cfg, x in d.groupby("cfg", sort=False):
        kept = x.groupby("case2").kept.max()
        g = x.groupby("case2").g_true_final.max()
        rn = x[x.case == "noise"].ratio_median.median()
        rs = x[x.case == "self"].ratio_median.median()
        out.append(f"| {cfg} | " + " | ".join(f"{kept[k]:.0f}" for k in cases) + " | " + " | ".join(f"{g[k]:.3g}" for k in cases if k.startswith("self"))
                   + f" | {rn:.2f}, {rs:.2f} |")
    out.append("")


def main():
    out = ["# Topic 10 follow-up 1: a response test for growth", "",
           "Written by `analysis/f10_grow.py` (data and definitions in its docstring). Lab scores: log10 min(average, last iterate) NashConv at "
           "50,000, floored at 2e-15 x range (rel2), 5 scaled copies per arm, precise.", ""]
    model_tables(out)
    out += ["## GROW's runs reused from topic 14", "", "| game | checkpoints now | in f14-growref | identical | best NashConv |", "|---|---|---|---|---|"]
    out += reproduction() + [""]
    traj = runs()
    fin = c.finals(traj.assign(rule_key=traj.rule_key), 50_000)
    d = c.scored(fin)
    counts = d.groupby(["rule", "game"]).size().unstack("rule")
    out += [f"Copies per arm and game: {counts.min().to_dict()} (smallest), {counts.max().to_dict()} (largest).", ""]
    rules = ["UCF", "GROW", "GTMEAN", "GTPOOL"]
    out += ["## Per game (rel2: lowest / median / highest over copies (copies))", "", "| game | " + " | ".join(rules) + " |", "|---|" + "---|" * len(rules)]
    for g in r.GAMES16:
        out.append(f"| {g} | " + " | ".join(c.spread(d, k, g) for k in rules) + " |")
    out.append("")
    out += ["## Ratios", ""] + c.RATIO_HEAD
    for games, label in ((r.FIVE, "the five"), (r.OTHER, "topic 14's other GROW losses"), (r.GAMES10, "the ten"), (r.FROZEN12, "the 12 PMU froze")):
        for a, b in (("GROW", "UCF"), ("GTMEAN", "UCF"), ("GTPOOL", "UCF"), ("GTMEAN", "GROW"), ("GTPOOL", "GROW")):
            cmp = c.compare(d, a, b, games)
            out.append(c.ratio_row(f"{a} / {b}, {label}", cmp))
    out.append("")
    out += ["Per-game wins and losses over the 16 games against UCF and GROW (in every pairing of copies):", ""]
    for a in ("GTMEAN", "GTPOOL"):
        for b in ("UCF", "GROW"):
            cmp = c.compare(d, a, b, r.GAMES16)
            out.append(f"- {a} against {b}: wins {', '.join(f'`{g}`' for g in cmp['win']) or 'none'}; losses {', '.join(f'`{g}`' for g in cmp['lose']) or 'none'}; "
                       f"10x behind in every copy: {', '.join(f'`{g}`' for g in cmp['ten_every']) or 'none'}")
    out.append("")
    out += ["## The two stall games: copies at -13 or below (rel2)", "", "| game | " + " | ".join(rules) + " |", "|---|" + "---|" * len(rules)]
    solved = {k: 0 for k in rules}
    for g in STALL:
        cells = []
        for k in rules:
            x = d[(d.rule == k) & (d.game == g)].rel2
            cells.append(f"{(x <= -13).sum()} of {len(x)}")
            solved[k] += int((x <= -13).sum() >= 3)
        out.append(f"| {g} | " + " | ".join(cells) + " |")
    out += ["", "Solved (3 or more of 5 copies at -13 or below), of the two: " + ", ".join(f"{k} {v}" for k, v in solved.items()), ""]
    out += ["## The 12 games PMU froze", "",
            "Frozen: 10x behind UCF and moving less than an order between 5,623 and 50,000 (every copy / by medians). Movement: rel2 at 5,623 "
            "less rel2 at 50,000, per copy (median).", "", "| game | " + " | ".join(f"{k}: behind UCF (every / median), movement" for k in rules[1:]) + " |",
            "|---|" + "---|" * (len(rules) - 1)]
    frozen = {k: [0, 0] for k in rules[1:]}
    behind = {k: [0, 0] for k in rules[1:]}
    for g in r.FROZEN12:
        cells = []
        y = d[(d.rule == "UCF") & (d.game == g)].rel2.to_numpy()
        for k in rules[1:]:
            x = d[(d.rule == k) & (d.game == g)].rel2.to_numpy()
            mv = movement(traj, g, k)
            every = len(x) and len(y) and x.min() > y.max() + 1 and len(mv) and max(mv) < 1
            med = len(x) and len(y) and np.median(x) > np.median(y) + 1 and len(mv) and np.median(mv) < 1
            frozen[k][0] += int(bool(every))
            frozen[k][1] += int(bool(med))
            behind[k][0] += int(bool(len(x) and len(y) and x.min() > y.max() + 1))
            behind[k][1] += int(bool(len(x) and len(y) and np.median(x) > np.median(y) + 1))
            cells.append(f"{'yes' if x.min() > y.max() + 1 else 'no'} / {'yes' if np.median(x) > np.median(y) + 1 else 'no'}, "
                         f"{np.median(mv) if mv else float('nan'):.2f}")
        out.append(f"| {g} | " + " | ".join(cells) + " |")
    out += ["", "Frozen of the 12 (every copy / by medians): " + ", ".join(f"{k} {v[0]} / {v[1]}" for k, v in frozen.items()),
            "", "10x behind UCF of the 12, moving or not (every copy / by medians): " + ", ".join(f"{k} {v[0]} / {v[1]}" for k, v in behind.items()), ""]
    gcount_table(out)
    (c.RESULTS / "f10-grow.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:] == ["gcount"]:
        gcount()
    else:
        sys.exit(main())
