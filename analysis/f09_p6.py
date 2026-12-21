"""Topic 09 follow-up 1, P6 on five rounding copies: which infosets UNDO's pace shrinks in long
stretches without restarts

    python analysis/f09_p6.py          (results/f09-p6.md, results/f09-p6.csv)

Windows and labels: experiments/f09_p6.py (labels by a rule fixed before any window was read). Per
window, as t09's p6 (analysis/t09_cascades.py): shrunk = the pace's product fell inside the window;
support = realisation probability (own reach x sigma) above 1e-6; "changed" = an action's support
status changed inside the window; "not final" = the support at the window's last pass differs from
the same copy's last pass at 49,999 (experiments/f09_p6.py end records); "recurrence unsettled" = a
one-ratio linear recurrence of sigma's steps leaves more than 1% of their square. t09's "late under
PDCFR+" column is left out (topic 03's runs are of the unscaled games only).

Scoring, fixed before the records were read. For each copy, pool the shrunk infosets of all windows
with the same label:
- support-unsettled share: changed or not final;
- unsettled-either share: support unsettled or recurrence unsettled.
P6 holds in a copy when revives' unsettled-either share is at least 75%, stalls' support-unsettled
share at most 25%, and revives' support-unsettled share at least 25 points above stalls'. It fails in
a copy when the two support-unsettled shares differ by less than 25 points. Confirmed if it holds in
every copy with both labels, refuted if it fails in every such copy, otherwise it depends on the copy.
Windows are used only where the record matched its run (results/f09-p6-match.csv: the window's start
and end both match the run's checkpoint, or past the run's last check one of 2-3 units later).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("f09_p6_exp", ROOT / "experiments" / "f09_p6.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)
UNDO = exp.f09.UNDO


def record(path):
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma"])
    i = pd.read_csv(str(path).replace(".csv", ".infosets.csv"), usecols=["rule", "step", "infoset", "own_reach", "pace"])
    a, i = a[a.rule == UNDO].drop(columns="rule"), i[i.rule == UNDO].drop(columns="rule")
    a = a.merge(i[["step", "infoset", "own_reach"]], on=["step", "infoset"])
    a["played"] = a.own_reach * a.sigma > 1e-6
    return a, i


def window_rows(path, end, meta):
    a, i = record(path)
    first, last = i.step.min(), i.step.max()
    pace = i.pivot_table(index="infoset", columns="step", values="pace")
    shrink = np.log10(pace[last] / pace[first])
    bits = a.pivot_table(index=["infoset", "action"], columns="step", values="played").astype(bool)
    b = bits.values
    changed = pd.Series((b[:, 1:] != b[:, :-1]).any(axis=1), index=bits.index).groupby(level=0).any()
    final_diff = (bits[last] != end.reindex(bits.index)).groupby(level=0).any()
    sig = a.pivot_table(index=["infoset", "action"], columns="step", values="sigma")
    d = sig.diff(axis=1).iloc[:, 1:]
    rows = []
    motion, resid = {}, {}
    for inf, block in d.groupby(level=0):
        x = block.values
        m = np.abs(x).sum(axis=0).mean()
        motion[inf] = m
        if m < 1e-12:
            resid[inf] = 0.0
            continue
        u, v = x[:, :-1].ravel(), x[:, 1:].ravel()
        rho = (u @ v) / max(u @ u, 1e-300)
        resid[inf] = ((v - rho * u) ** 2).sum() / max((v ** 2).sum(), 1e-300)
    for inf in pace.index:
        rows.append(dict(meta, infoset=inf, shrink=shrink.get(inf, 0.0), shrunk=bool(shrink.get(inf, 0.0) < -1e-9),
                         changed=bool(changed.get(inf, False)), final_diff=bool(final_diff.get(inf, False)),
                         motion=motion.get(inf, 0.0), resid=resid.get(inf, 0.0)))
    return rows


def main():
    w = exp.kept(pd.read_csv(RESULTS / "f09-p6-windows.csv", dtype={"copy": str}))
    m = pd.read_csv(RESULTS / "f09-p6-match.csv", dtype={"copy": str})
    m["ok"] = m.run_match | (m.past_last_check & (m.past_match_offsets.fillna("").astype(str).str.len() > 0))
    ok = m.groupby(["tag", "copy", "T"]).ok.all()
    rows = []
    for (tag, k), ws in w.groupby(["tag", "copy"]):
        ea, _ = record(exp.end_path(tag, k))
        end = ea[ea.step == ea.step.max()].set_index(["infoset", "action"]).played
        for _, x in ws.iterrows():
            meta = dict(tag=tag, game=x["game"], copy=k, T=int(x["T"]), label=x["label"], stretch=f"{x['stretch_start']}-{x['stretch_end']}",
                        frac=x["frac"], matched=bool(ok.get((tag, k, int(x["T"])), False)))
            rows += window_rows(exp.window_path(tag, k, int(x["T"])), end, meta)
    d = pd.DataFrame(rows)
    d["support_unsettled"] = d.changed | d.final_diff
    d["either_unsettled"] = d.support_unsettled | (d.resid > 0.01)
    d.to_csv(RESULTS / "f09-p6.csv", index=False)
    out = ["# Topic 09 follow-up 1: P6 on five rounding copies", "", "Written by analysis/f09_p6.py (definitions and scoring in its docstring).", "",
           f"Windows: {d.groupby(['tag', 'copy', 'T']).ngroups}; matched to their runs: {int(d.groupby(['tag', 'copy', 'T']).matched.first().sum())}.", "",
           "## Stretches and labels (results/f09-p6-windows.csv)", "", "| Game | Copy | Long stretches (label) | Final log10 NashConv / range |", "|---|---|---|---|"]
    for (tag, k), ws in w.groupby(["tag", "copy"], sort=False):
        st = ws.drop_duplicates("stretch_start")
        out.append(f"| `{ws.game.iloc[0]}` | {k} | " + ", ".join(f"{a}-{b} ({lab})" for a, b, lab in zip(st.stretch_start, st.stretch_end, st.label)) +
                   f" | {np.log10(ws.final_nc.iloc[0]):.2f} |")
    out += ["", "## Per window (matched windows only)", "",
            "| Game | Copy | Window start | Label | Infosets | Shrunk | Shrunk: support changed | Shrunk: not final | Shrunk: moving | Shrunk: recurrence unsettled | "
            "Not shrunk: changed / not final / unsettled |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    dm = d[d.matched]

    def share(x, col):
        return f"{x[col].mean():.0%}" if len(x) else ""
    for (tag, k, T), g in dm.groupby(["tag", "copy", "T"], sort=False):
        s, n = g[g.shrunk], g[~g.shrunk]
        out.append(f"| `{g.game.iloc[0]}` | {k} | {T} | {g.label.iloc[0]} | {len(g)} | {len(s)} | {share(s, 'changed')} | {share(s, 'final_diff')} | "
                   f"{(s.motion > 1e-6).mean() if len(s) else 0:.0%} | {(s.resid > 0.01).mean() if len(s) else 0:.0%} | "
                   f"{share(n, 'changed')} / {share(n, 'final_diff')} / {(n.resid > 0.01).mean():.0%} |")
    out += ["", "## Score per copy (shrunk infosets pooled by label; matched windows only)", "",
            "| Copy | Revives: shrunk | Revives: support unsettled | Revives: either unsettled | Stalls: shrunk | Stalls: support unsettled | "
            "Stalls: either unsettled | Slows: shrunk / support unsettled | Support gap (points) | P6 in this copy |", "|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for k in exp.f09.SCALES:
        g = dm[(dm["copy"] == k) & dm.shrunk]
        rv, sl, sw = g[g.label == "revives"], g[g.label == "stalls"], g[g.label == "slows"]
        if len(rv) and len(sl):
            gap = (rv.support_unsettled.mean() - sl.support_unsettled.mean()) * 100
            holds = rv.either_unsettled.mean() >= 0.75 and sl.support_unsettled.mean() <= 0.25 and gap >= 25
            v = "holds" if holds else ("fails" if abs(gap) < 25 else "neither")
            verdicts.append(v)
        else:
            gap, v = np.nan, "no pair"
        out.append(f"| {k} | {len(rv)} | {share(rv, 'support_unsettled')} | {share(rv, 'either_unsettled')} | {len(sl)} | {share(sl, 'support_unsettled')} | "
                   f"{share(sl, 'either_unsettled')} | {len(sw)} / {share(sw, 'support_unsettled')} | {'' if np.isnan(gap) else f'{gap:+.0f}'} | {v} |")
    out.append("")
    if verdicts:
        overall = "confirmed" if all(v == "holds" for v in verdicts) else "refuted" if all(v == "fails" for v in verdicts) else "depends on the copy"
        out.append(f"P6 over the {len(verdicts)} copies with both labels: {overall} ({', '.join(verdicts)}).")
    out += ["", "## By game and label, all copies pooled (matched windows, shrunk infosets)", "",
            "| Game | Label | Windows | Shrunk | Support changed | Not final | Recurrence unsettled |", "|---|---|---|---|---|---|---|"]
    for (game, lab), g in dm.groupby(["game", "label"]):
        s = g[g.shrunk]
        out.append(f"| `{game}` | {lab} | {g.groupby(['copy', 'T']).ngroups} | {len(s)} | {share(s, 'changed')} | {share(s, 'final_diff')} | "
                   f"{(s.resid > 0.01).mean() if len(s) else 0:.0%} |")
    out.append("")
    (RESULTS / "f09-p6.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
