"""Topic 14 follow-up 4: growth only where the prediction is off (GROWOFF)

    python analysis/f14_grow.py

GROWOFF = UCF + /pacegrow:8:10:1.5/pacegrowoff: topic 14's GROW, growing an infoset's sums only
where its guess's scale is 0 (g at least 2C = 1.2 as the pass leaves it).

Data:
  hard   GROWOFF on the 14 hard games at 100,000, 5 scaled copies (results/f14-growhard.csv);
         UCF's 5 shifted copies (rep-hard-ucf+uc+undo-1.csv.gz)
  61     GROWOFF on the 61 cheaper stalled games at 50,000: 2 scaled copies, 5 on GROW's wins and
         losses there (f14-grow61.csv); UCF's 5 shifted copies (rep-stalled61-...)
  heavy8 GROWOFF on the 8 heavy stalled games at 50,000, 1 copy (f14-grow8.csv); UCF's recorded
         run plus up to two scaled copies (rep2-stalled8.csv.gz, as analysis/rep2_tables.py)
  GROW   topic 14's single runs (results/t14-stalled-grow.csv.gz, t14-hard.csv.gz: old binary)
         and the rounding re-check's five copies on its panel games (rep-t14.csv.gz)
Prediction: GROWOFF keeps leduc+noise:0.1:953+skew:2:122 at -13 or better and has at most 3 of
the 69 10x behind UCF; against: 8 or more behind (GROW2's level). "10x behind" is counted in
every copy (GROWOFF's best copy an order or more behind UCF's worst; the deciding count) and by
medians. Frozen (E18's wording, topic 14's code): 10x behind UCF and moving less than an order
between 5,623 and 50,000, here in every copy of GROWOFF.

Writes results/f14-grow.md.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("f14_common", HERE / "f14_common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
pd = c.pd


def grow_single():
    """topic 14's GROW single runs at 50,000 (the 69) and 100,000 (the 14), old binary"""
    rows = []
    for file, b in (("t14-stalled-grow.csv", 50_000), ("t14-hard.csv", 100_000)):
        d = pd.read_csv(c.source(file))
        d = d[(d.rule == c.RULES["GROW"]) & (d.steps <= b + 5)]
        last = d.loc[d.groupby("game").steps.idxmax()]
        rows.append(pd.DataFrame({"game": last.game, "rule": "GROW1", "copy": f"t14:{b}", "budget": b,
                                  "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last}))
    return pd.concat(rows, ignore_index=True)


def heavy_ucf():
    spec2 = importlib.util.spec_from_file_location("rep2_tables", HERE / "rep2_tables.py")
    m = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(m)
    rec = m.recorded("stalled", ["ucf"])
    new = m.rep2("stalled8")
    new = new[new.rule == "ucf"]
    d = pd.concat([rec, new], ignore_index=True)
    return pd.DataFrame({"game": d.game, "rule": "UCF", "copy": "rep2:" + d["scale"].astype(str) + "/" + d["shift"].astype(int).astype(str),
                         "nash_conv": d.nash_conv, "nash_conv_last": d.nash_conv_last})


def movement(traj, g):
    """per GROWOFF copy of a game: its rel2 score at 5,623 less its score at 50,000 (how far it
    still moved over the last decade of topic 14's freeze test)"""
    out = []
    floor = 2e-15 * c.payoff_range(g)
    for _, r in traj[traj.base == g].groupby("run_id"):
        at = r.set_index("steps")
        if 5623 not in at.index or 50_000 not in at.index:
            continue
        s = lambda step: np.log10(max(min(at.loc[step, "nash_conv"], at.loc[step, "nash_conv_last"]), floor))  # noqa: E731
        out.append(s(5623) - s(50_000))
    return out


def main():
    out = ["# Topic 14 follow-up 4: growth only where the prediction is off", "",
           "Written by `analysis/f14_grow.py` (data and definitions in its docstring). Scores: log10 min(average, last iterate) NashConv "
           "at the budget, floored at 2e-15 x range (rel2). GROWOFF's copies: scaled, precise (`lab run`); UCF's: shifted payoffs, plain "
           "(rep-*), and on the heavy 8 the recorded run plus scaled copies.", ""]
    hard = c.rep_shift.sets()["hard"]
    s61, heavy = c.rep_shift.stalled_split()
    traj61 = c.lab_runs(["grow61"])
    traj8 = c.lab_runs(["grow8"]) if c.source("f14-grow8.csv").exists() else None
    d = pd.concat([c.finals(traj61, 50_000), c.rep_rows("rep-stalled61-ucf+uc+undo-1.csv", rules={"ucf"}, steps=50_000)]
                  + ([c.finals(traj8, 50_000), heavy_ucf()] if traj8 is not None else []), ignore_index=True)
    d = c.scored(d)
    games69 = sorted(set(d.game))
    g1 = c.scored(grow_single())
    out += ["## E11's stalled games at 50,000", "", f"Games with GROWOFF runs: {len(games69)} ({len(s61)} cheaper, "
            f"{len([g for g in games69 if g in heavy])} heavy).", ""] + c.RATIO_HEAD
    r69 = c.compare(d, "GROWOFF", "UCF", games69)
    r61 = c.compare(d, "GROWOFF", "UCF", s61)
    out.append(c.ratio_row("GROWOFF / UCF, all with runs", r69))
    out.append(c.ratio_row("GROWOFF / UCF, the 61", r61))
    # GROW's single runs against UCF's copies, same counting, for reference
    gg = c.scored(pd.concat([g1[g1.budget == 50_000].drop(columns="budget").assign(rule="GROW1"), d[d.rule == "UCF"].drop(columns=["range", "rel2", "abs", "avg_rel2"])],
                            ignore_index=True))
    rg = c.compare(gg, "GROW1", "UCF", games69)
    out.append(c.ratio_row("topic 14's GROW (one run, old binary) / UCF's copies, same games", rg))
    out += ["", f"**GROWOFF 10x behind UCF in every copy: {len(r69['ten_every'])}** "
            f"({', '.join(f'`{g}`' for g in r69['ten_every']) or 'none'}); by medians: {len(r69['ten_median'])} "
            f"({', '.join(f'`{g}`' for g in r69['ten_median']) or 'none'}).", "",
            f"GROW's one run 10x behind UCF's worst copy: {len(rg['ten_every'])}; behind UCF's median: {len(rg['ten_median'])}.", ""]
    traj = pd.concat([traj61] + ([traj8] if traj8 is not None else []), ignore_index=True)
    moves = {g: movement(traj, g) for g in games69}
    fr = [g for g in r69["ten_every"] if moves[g] and max(moves[g]) < 1]
    frm = [g for g in r69["ten_median"] if moves[g] and np.median(moves[g]) < 1]
    out += [f"Frozen (10x behind UCF in every copy, and every GROWOFF copy moved less than an order from 5,623 to 50,000): {len(fr)} "
            f"({', '.join(f'`{g}`' for g in fr) or 'none'}); by medians: {len(frm)} ({', '.join(f'`{g}`' for g in frm) or 'none'}).", "",
            "Movement from 5,623 to 50,000 (orders, per GROWOFF copy) of the games 10x behind by medians: "
            + "; ".join(f"`{g}` {', '.join(f'{m:.1f}' for m in moves[g])}" for g in r69["ten_median"]) + ".", ""]
    out += ["**GROW's wins and losses (topic 14) and every game 10x apart by medians**", "",
            "| Game | GROWOFF: lowest / median / highest (copies) | UCF | GROW (topic 14, one run) | GROWOFF vs UCF |", "|---|---|---|---|---|"]
    from_exp = importlib.util.spec_from_file_location("f14_runs", c.ROOT / "experiments" / "f14_runs.py")
    fr_mod = importlib.util.module_from_spec(from_exp)
    from_exp.loader.exec_module(fr_mod)
    show = list(dict.fromkeys(fr_mod.GROW_WINS + fr_mod.GROW_LOSSES + r69["ten_median"] + r69["ten_b_median"]))
    for g in show:
        if g not in games69:
            continue
        o = "win in every copy" if g in r69["win"] else "loss in every copy" if g in r69["lose"] else "depends on the copy"
        gr = g1[(g1.game == g) & (g1.budget == 50_000)].rel2
        out.append(f"| `{g}` | {c.spread(d, 'GROWOFF', g)} | {c.spread(d, 'UCF', g)} | {gr.iloc[0]:.2f} | {o} |" if len(gr) else
                   f"| `{g}` | {c.spread(d, 'GROWOFF', g)} | {c.spread(d, 'UCF', g)} | - | {o} |")
    out.append("")
    if c.source("f14-growref.csv").exists():
        ref = c.scored(c.finals(c.lab_runs(["growref"]), 50_000))
        both = pd.concat([ref, d], ignore_index=True)
        gref = sorted(set(ref.game))
        rr = c.compare(both, "GROWOFF", "GROW", gref)
        rgu = c.compare(both, "GROW", "UCF", gref)
        rou = c.compare(both, "GROWOFF", "UCF", gref)
        out += ["## GROW like with like (this binary, the same copies as GROWOFF)", "",
                f"GROW rerun on {len(gref)} games (results/f14-growref.csv): the 11 GROWOFF ends 10x behind UCF on by medians "
                "and GROW's four wins in topic 14, on the copies GROWOFF ran (5 on GROW's wins and losses among the 61, 2 on the other games "
                "of the 61, 1 on the heavy game).", ""]
        out += c.RATIO_HEAD + [c.ratio_row("GROWOFF / GROW, those games", rr), c.ratio_row("GROW / UCF, those games", rgu),
                               c.ratio_row("GROWOFF / UCF, those games", rou), ""]
        out += ["| Game | GROWOFF | GROW | UCF | GROWOFF vs GROW |", "|---|---|---|---|---|"]
        for g in gref:
            o = "win in every copy" if g in rr["win"] else "loss in every copy" if g in rr["lose"] else "depends on the copy"
            out.append(f"| `{g}` | {c.spread(both, 'GROWOFF', g)} | {c.spread(both, 'GROW', g)} | {c.spread(both, 'UCF', g)} | {o} |")
        out += ["", f"GROW 10x behind UCF in every copy on these games: {len(rgu['ten_every'])} ({', '.join(f'`{g}`' for g in rgu['ten_every']) or 'none'}); "
                f"by medians: {len(rgu['ten_median'])}.", ""]
    if c.source("f14-growhard.csv").exists():
        h = c.scored(pd.concat([c.finals(c.lab_runs(["growhard"]), 100_000), c.rep_rows("rep-hard-ucf+uc+undo-1.csv", rules={"ucf"})],
                               ignore_index=True))
        rh = c.compare(h, "GROWOFF", "UCF", list(hard))
        out += ["## The 14 hard games at 100,000 (5 copies each)", ""] + c.RATIO_HEAD + [c.ratio_row("GROWOFF / UCF, hard 14", rh), ""]
        out += ["| Game | GROWOFF | UCF | GROW (topic 14, one run) | Outcome | GROWOFF copies at the rel2 floor |", "|---|---|---|---|---|---|"]
        for g in hard:
            o = "win in every copy" if g in rh["win"] else "loss in every copy" if g in rh["lose"] else "depends on the copy"
            gr = g1[(g1.game == g) & (g1.budget == 100_000)].rel2
            x = h[(h.rule == "GROWOFF") & (h.game == g)]
            fl = int((x.rel2 <= np.log10(2e-15 * x["range"]) + 1e-9).sum())
            out.append(f"| `{g}` | {c.spread(h, 'GROWOFF', g)} | {c.spread(h, 'UCF', g)} | {gr.iloc[0] if len(gr) else float('nan'):.2f} | {o} | {fl} of {len(x)} |")
        out.append("")
    noise = "leduc+noise:0.1:953+skew:2:122"
    out += ["## The deciding game", ""]
    for budget, frame in ((50_000, d), (100_000, h if c.source("f14-growhard.csv").exists() else None)):
        if frame is None:
            continue
        x = frame[(frame.rule == "GROWOFF") & (frame.game == noise)]
        out.append(f"- `{noise}` at {budget:,}: GROWOFF {c.spread(frame, 'GROWOFF', noise)}, {int((x.rel2 <= -13).sum())} of {len(x)} copies at -13 or better; "
                   f"UCF {c.spread(frame, 'UCF', noise)}.")
    (c.RESULTS / "f14-grow.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
