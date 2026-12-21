"""Topic 16 follow-up 4: the published rules against UCF at equal work, from existing curves

    python analysis/f16_work.py        # writes results/f16-work.md

Every `lab run` row carries `steps` (iterations plus restart checks: `lab run` counts each exact check
as an iteration), `touches` (nodes visited, the checks' best-response passes included) and `seconds`
(solving time so far, checkpoint scoring excluded). A run's score at a work level W is its log10
min(answer, last iterate) NashConv (floored: rel2 = 2e-15 x range, abs = 1e-15) interpolated linearly
in log10 W between the two checkpoints around W (4 checkpoints a decade). Per game the common level W*
is the least final work among the rules compared (each rule's last checkpoint within the budget), so
no run is extrapolated: the rule that used the least work keeps its final score and the others are
read off their curves at that work.

Runs scored (all single runs, one per game and rule; none of the re-check's rounding copies, whose
rep-*.csv rows keep only the final NashConv and wall time, so no curve):
  half B of the 192 at 5,000   results/t16-mixed.csv: every topic 16 rule, PCFR+, PDCFR+ and UCF in the
                               same chunked `lab run` calls (8 jobs, no event log), pre-fix binary,
                               plain scoring
  the 69 stalled at 50,000     results/t16-long.csv (the six published rules run on the 69; with
                               --events, whose logging evaluates the iterate at every check without
                               counting it, so these runs' seconds are inflated), results/e19-free-long.csv
                               (UCF, no event log) and results/e11-long.csv (PCFR+, PDCFR+); each its own
                               binary and machine load, plain scoring
  and, where present, results/f16-long69.csv (follow-up 1's new runs on the 69: two copies each, pinned
  binary, --jobs 1, no event log, precise scoring), scored against E19's UCF.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_common as fc  # noqa: E402

t16 = fc.t16
UCF = t16.UCF
NAMES = {t16.RPCFR_HALF: "Restarted PCFR+ (1/2)", t16.RPCFR_E: "Restarted PCFR+ (1/e)", t16.SAPDCFR: "SAPCFR+ with PDCFR+'s discount",
         t16.APCFR: "APCFR+", t16.SAPCFR: "SAPCFR+", t16.IR: "IR-PCFR+", "pcfr+": "PCFR+", "pdcfr+": "PDCFR+", t16.HALF: "pdcfr+, half prediction",
         UCF: "UCF", t16.APDCFR: "APDCFR+", "wpcfr+": "wpcfr+"}


def curves(d, budget):
    """(game string, rule) -> arrays of steps, touches, seconds and the two scores, within the budget"""
    d = d[d.steps <= budget + 5].drop_duplicates(["game", "rule", "steps"]).sort_values(["game", "rule", "steps"])
    rng = fc.ranges()
    out = {}
    for (g, r), x in d.groupby(["game", "rule"]):
        base, k = fc.base_and_scale(g)
        span = rng[base] * float(k)
        out[(g, r)] = {"steps": x.steps.to_numpy(float), "touches": x.touches.to_numpy(float),
                       "seconds": np.maximum.accumulate(np.maximum(x.seconds.to_numpy(float), 1e-6)),
                       "rel2": fc.score(x.nash_conv.to_numpy(), x.nash_conv_last.to_numpy(), span, "rel2"),
                       "abs": fc.score(x.nash_conv.to_numpy(), x.nash_conv_last.to_numpy(), span, "abs")}
    return out


def at(c, axis, level, floor):
    """a curve's score at work `level` on `axis`: linear in log10 work between checkpoints"""
    x, y = np.log10(c[axis]), c[floor]
    keep = np.r_[x[1:] > x[:-1], True]  # last of equal work levels
    x, y = x[keep], y[keep]
    return float(np.interp(np.log10(level), x, y))


def table(cv, games, rules, ref, axis, floor):
    """per rule against ref on the games both have: gm ratio at the budget and at equal `axis` work"""
    rows = []
    for r in rules:
        if r == ref:
            continue
        common = [g for g in games if (g, r) in cv and (g, ref) in cv]
        if not common:
            continue
        d_budget, d_equal, shift = [], [], []
        for g in common:
            a, b = cv[(g, r)], cv[(g, ref)]
            d_budget.append(a[floor][-1] - b[floor][-1])
            level = min(a[axis][-1], b[axis][-1])
            d_equal.append(at(a, axis, level, floor) - at(b, axis, level, floor))
            shift.append(np.log10(a[axis][-1] / b[axis][-1]))
        rows.append((r, len(common), 10 ** np.mean(d_budget), 10 ** np.mean(d_equal), 10 ** np.median(shift)))
    return rows


def write_table(out, rows, ref_name, axis):
    out += [f"| rule | games | gm ratio vs {ref_name} at the budget | at equal {axis} | change | median final {axis}, rule over {ref_name} |",
            "|---|---|---|---|---|---|"]
    for r, n, budget, equal, shift in rows:
        out.append(f"| {NAMES.get(r, r)} | {n} | {budget:.3g} | {equal:.3g} | {equal / budget:.3g} | {shift:.3g} |")
    out.append("")


def main():
    out = ["# Topic 16 follow-up 4: rules at equal work", "", "Written by `analysis/f16_work.py`. " + __doc__.split("\n\n")[1].replace("\n", " "), "",
           "A ratio is the geometric mean over games of the rule's NashConv over the reference's (below 1: the rule is ahead). "
           "'change' is the ratio at equal work over the ratio at the budget: below 1 means the rule gains on the reference "
           "when work is equalised. The last column is the median over games of the rule's final work over the reference's.", ""]
    # touches against steps: lab run counts checks as iterations, and touches with them
    corpus = fc.read("e4-corpus.csv").set_index("game").nodes
    checks = []
    for name in ["t16-mixed.csv", "t16-long.csv", "e19-free-long.csv", "e11-long.csv"]:
        d = fc.read(name)
        ratio = d.touches / (2 * d.game.map(corpus) * d.steps)
        checks.append(f"{name} {len(d)} rows, touches / (2 x nodes x steps) from {ratio.min():.6g} to {ratio.max():.6g}")
    out += ["## Touches are steps", "",
            "In every row of the four files, touches = 2 x nodes x steps exactly: a full-pass iteration touches every node once per "
            "player, `lab run` counts each restart check as an iteration in `steps` (src/lab/runner.rs: the budget loop runs while "
            "steps + checks < target), and a check adds two passes' touches (src/lab/solver.rs, renew_exact). So at equal steps every "
            "rule has already done equal touches; the per-iteration comparisons of topic 16 were at equal touches all along, and "
            "re-scoring at equal touches can only move a ratio by the checkpoint grid's overshoot (a run's last checkpoint can end a "
            "few steps past the budget when a restart's checks land there).", ""] + [f"- {c}" for c in checks] + [""]
    a, b = fc.halves()
    mixed = fc.read("t16-mixed.csv")
    cv_b = curves(mixed[mixed.game.isin(b)], 5000)
    rules_b = [t16.RPCFR_E, t16.RPCFR_HALF, t16.HALF, t16.SAPDCFR, "pdcfr+", "pcfr+", t16.APCFR, t16.IR, t16.SAPCFR, t16.APDCFR]
    for floor in fc.FLOORS:
        for axis in ("touches", "seconds"):
            out += [f"## Half B of the 192 at 5,000 (results/t16-mixed.csv), against UCF, equal {axis}, floor {floor}", ""]
            write_table(out, table(cv_b, b, rules_b, UCF, axis, floor), "UCF", axis)
    out += ["## Half B, against PCFR+, equal seconds, floor rel2", ""]
    write_table(out, table(cv_b, b, [t16.RPCFR_E, t16.RPCFR_HALF, t16.HALF, t16.SAPDCFR, "pdcfr+", UCF, t16.APCFR, t16.IR, t16.SAPCFR], "pcfr+", "seconds", "rel2"),
                "PCFR+", "seconds")
    # the 69
    st = fc.stalled()
    e19 = fc.read("e19-free-long.csv")
    e11 = fc.read("e11-long.csv")
    long = pd.concat([fc.read("t16-long.csv"), e19[e19.rule == UCF], e11[e11.rule.isin(["pcfr+", "pdcfr+"])]], ignore_index=True)
    cv_69 = curves(long[long.game.isin(st)], 50_000)
    rules_69 = [t16.RPCFR_HALF, t16.RPCFR_E, t16.SAPDCFR, "pdcfr+", t16.APCFR, t16.SAPCFR, t16.IR, "pcfr+"]
    lead = {}
    for floor in fc.FLOORS:
        for axis in ("touches", "seconds"):
            out += [f"## The 69 stalled at 50,000 (t16-long, e19-free-long, e11-long), against UCF, equal {axis}, floor {floor}", ""]
            rows = table(cv_69, st, rules_69, UCF, axis, floor)
            write_table(out, rows, "UCF", axis)
            for r, n, budget, equal, _ in rows:
                if r == t16.RPCFR_HALF:
                    lead[(floor, axis)] = (n, budget, equal)
    # per-iteration time: seconds per step at the budget, UCF over each rule, per game
    out += ["## Time per step on the 69 (seconds at the last checkpoint over steps)", "",
            "| rule | games | median over games of UCF's seconds per step over the rule's | 10th-90th percentile |", "|---|---|---|---|"]
    for r in rules_69:
        x = [np.log10((cv_69[(g, UCF)]["seconds"][-1] / cv_69[(g, UCF)]["steps"][-1]) / (cv_69[(g, r)]["seconds"][-1] / cv_69[(g, r)]["steps"][-1]))
             for g in st if (g, r) in cv_69 and (g, UCF) in cv_69]
        if x:
            out.append(f"| {NAMES.get(r, r)} | {len(x)} | {10 ** np.median(x):.3g} | {10 ** np.percentile(x, 10):.3g}-{10 ** np.percentile(x, 90):.3g} |")
    out.append("")
    # follow-up 1's new runs on the 69 (copies, no event log), against E19's UCF
    if fc.source("f16-long69.csv").exists():
        lad = fc.read("f16-long69.csv")
        lad = lad[lad.rule == t16.RPCFR_HALF]
        if len(lad):
            out += ["## Restarted PCFR+ (1/2) on the 69 from follow-up 1's runs (results/f16-long69.csv), against E19's UCF", "",
                    "Each copy (the game scaled by K) against E19's single UCF run on the unscaled game; pinned binary, --jobs 1, no event "
                    "log, precise scoring on this side (plain on UCF's). Ratios per copy.", "",
                    "| copy K | floor | games | gm ratio at the budget | at equal touches | at equal seconds |", "|---|---|---|---|---|---|"]
            lad = lad.assign(base=lad.game.map(lambda g: fc.base_and_scale(g)[0]), k=lad.game.map(lambda g: fc.base_and_scale(g)[1]))
            for k, x in lad.groupby("k"):
                cv_new = curves(x, 50_000)
                cv_new = {(fc.base_and_scale(g)[0], r): c for (g, r), c in cv_new.items()}
                both = {**{key: c for key, c in cv_69.items() if key[1] == UCF}, **cv_new}
                for floor in fc.FLOORS:
                    rt = table(both, st, [t16.RPCFR_HALF], UCF, "touches", floor)
                    rs = table(both, st, [t16.RPCFR_HALF], UCF, "seconds", floor)
                    if rt:
                        out.append(f"| {k} | {floor} | {rt[0][1]} | {rt[0][2]:.3g} | {rt[0][3]:.3g} | {rs[0][3]:.3g} |")
            out.append("")
    out += ["## Verdict line", ""]
    for (floor, axis), (n, budget, equal) in sorted(lead.items()):
        out.append(f"- UCF's lead over Restarted PCFR+ (1/2) on the 69 ({n} games), floor {floor}: {budget:.3g}x at the budget, {equal:.3g}x at equal "
                   f"{axis}: it shrinks by a factor {budget / equal:.3g}")
    out.append("")
    (fc.RESULTS / "f16-work.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
