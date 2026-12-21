"""Topic 01 follow-up 4: E12's and E16's prototype results with the lab's discount timing,
against the recorded ones. results/f01-audit.md

    python analysis/f01_audit.py

Reads experiments/f01_audit.py's results/f01-audit-*.csv (order `lab`: the prototype with
the discount applied before the prediction, as `lab run` does; order `proto` on a game
scaled by 1 + 1e-10: a rounding copy of the recorded run) and the recorded results/e12-*.csv
and e16-*.csv, and for each recorded claim that rests on the prototype's PDCFR+ prints the
recorded number, the lab-order number and, where run, the rounding copy's. Gzips the CSVs.
"""

import gzip
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
KINDS = ["diagnose", "check", "restart", "predict", "oracle", "sharpness", "e16study", "e16compare", "settle", "collapse"]
COPY = "1.0000000001"


def read(name):
    path = RESULTS / name
    if path.exists():
        return pd.read_csv(path)
    gz = Path(str(path) + ".gz")
    return pd.read_csv(gz) if gz.exists() else None


def audit(kind, order="lab"):
    d = read(f"f01-audit-{kind}.csv")
    if d is None:
        return None
    d["copy"] = d["copy"].astype(str)
    d = d[d["order"] == order]
    if order == "proto":
        d = d[d["copy"] == COPY].copy()
        d["game"] = d.game.str.replace(f"+scale:{COPY}", "", regex=False)
    return d


def hard_set():
    import e12_resist as er
    s = er.stalled()
    return set(s[(s["R/sparse"] > 1e-13) & (s["R"] > 1e-13)].index)


def e(x):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.1e}"


def diagnose(out, hard):
    rec, lab, cp = read("e12-resist.csv"), audit("diagnose"), audit("diagnose", "proto")
    if lab is None:
        return
    rec, lab = rec.set_index("game"), lab.set_index("game")
    cp = cp.set_index("game") if cp is not None and len(cp) else None
    games = [g for g in rec.index if g in lab.index]
    out += ["## E12 `dynamics` (e12_resist.py, 5,000 iterations, 34 stalled games)", ""]
    out += ["Recorded claim (`analysis/e12.py`'s tables): at 5,000 iterations the midpoint of the last two iterates beats the last "
            "iterate by 10 times or more on some hard games and some solved ones (\"early on, cycling isn't confined to them\"). "
            "Hard: the stalled games neither restart rule solved by 50,000 iterations (`e12_resist.stalled()`); only those with at "
            "most 2,100 sequences a player are run.", "",
            "| Run | Hard: midpoint 10x better | Solved: midpoint 10x better | Median last | Median midpoint | Median average (weights t) | Median polish at 5,000 |",
            "|---|---|---|---|---|---|---|"]
    for name, d in (("recorded", rec), ("lab order", lab), ("rounding copy", cp)):
        if d is None or not all(g in d.index for g in games):
            continue
        d = d.loc[games]
        osc = d["last"].clip(lower=2e-15) / d.midpoint.clip(lower=2e-15)
        h = osc[[g in hard for g in games]]
        s_ = osc[[g not in hard for g in games]]
        out.append(f"| {name} | {int((h >= 10).sum())} of {len(h)} | {int((s_ >= 10).sum())} of {len(s_)} | {d['last'].median():.1e} | "
                   f"{d.midpoint.median():.1e} | {d.average.median():.1e} | {d.polish_5000.median():.1e} |")
    out += ["", "**Per game, against the recorded run** (NashConv floored at 2e-15 of the range; the 1e-15 floor gives the same counts "
            "unless shown)", "", "| Run over recorded | Measure | Least | Median | Largest | Within 2x | Beyond 10x |", "|---|---|---|---|---|---|---|"]
    for name, d in (("lab order", lab), ("rounding copy", cp)):
        if d is None:
            continue
        gg = [g for g in games if g in d.index]
        for col in ("last", "midpoint", "average"):
            r = d.loc[gg, col].clip(lower=2e-15) / rec.loc[gg, col].clip(lower=2e-15)
            out.append(f"| {name} | {col} | {r.min():.2g} | {r.median():.2f} | {r.max():.2g} | {int(((r <= 2) & (r >= 0.5)).sum())} of {len(gg)} | "
                       f"{int(((r > 10) | (r < 0.1)).sum())} |")
    if cp is not None:
        r_lab = lab.loc[games, "last"].clip(lower=2e-15) / rec.loc[games, "last"].clip(lower=2e-15)
        r_cp = cp.reindex(games)["last"].clip(lower=2e-15) / rec.loc[games, "last"].clip(lower=2e-15)
        big = [g for g in games if not (0.5 <= r_lab[g] <= 2) or not (0.5 <= r_cp[g] <= 2)]
        out += ["", "Games where either run is more than 2x from the recorded last iterate:", "",
                "| Game | Recorded last | Lab order | Rounding copy |", "|---|---|---|---|"]
        for g in big:
            out.append(f"| `{g}` | {rec.loc[g, 'last']:.1e} | {lab.loc[g, 'last']:.1e} | {cp.loc[g, 'last']:.1e} |")
    out += ["", f"The lab's t^5 average over the prototype's linear one (lab order): median "
            f"{np.median(lab.loc[games, 'average5'] / lab.loc[games, 'average']):.2g}.", ""]


def collapse(out):
    d = read("f01-audit-collapse.csv")
    if d is None:
        return
    d["scaled"] = d.game.str.contains("+scale:", regex=False)
    long = read("e11-long.csv.gz") if (RESULTS / "e11-long.csv.gz").exists() else None
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    out += ["**Where the last iterate collapses on the two games that moved most** (first checkpoint, every 25 iterations, at "
            "1e-13 of the range). For reference, the lab's own `pdcfr+` in E11 (`results/e11-long.csv.gz`, Rust, before the "
            "determinism fix, checkpoints a factor 1.78 apart): the last checkpoint above 1e-13 and the first at or below.", "",
            "| Game | Prototype as recorded | Its rounding copy | Lab order | Lab (E11): above, at or below |", "|---|---|---|---|---|"]
    for g in dict.fromkeys(d.game.str.replace("+scale:1.0000000001", "", regex=False)):
        def first(order, scaled):
            x = d[(d.order == order) & (d.scaled == scaled) & d.game.str.startswith(g)]
            return f"{int(x.collapse.iloc[0]):,}" if len(x) and np.isfinite(x.collapse.iloc[0]) else ""
        ref = ""
        if long is not None:
            y = long[(long.game == g) & (long.rule == "pdcfr+")].sort_values("steps")
            rel = y.nash_conv_last / f.loc[g, "range"]
            above, below = y.steps[rel > 1e-13], y.steps[rel <= 1e-13]
            if len(below):
                ref = f"{int(above[above < below.min()].max()):,}, {int(below.min()):,}"
        out.append(f"| `{g}` | {first('proto', False)} | {first('proto', True)} | {first('lab', False)} | {ref} |")
    out.append("")


def check(out, hard):
    rec, lab, cp = read("e12-cycle.csv"), audit("check"), audit("check", "proto")
    if lab is None:
        return
    rec = rec.drop_duplicates("game", keep="last").set_index("game")
    lab = lab[lab["mode"] == "last"].set_index("game")
    cp = cp.set_index("game") if cp is not None and len(cp) else None

    def kind(r):
        return "cycle" if r.move2 < r.move1 / 5 else "drift"

    def gain(r):
        return min(r["last"], r["next"]) / r.midpoint

    out += ["## E12 `check` (e12_cycle.py, 20,000 iterations, the 14 hard games)", "",
            "Recorded claim: 10 of the 14 cycle with period two (the plans move far in one iteration and come back in two; kind = cycle "
            "when the move in two is under a fifth of the move in one), the midpoint beating the better iterate by 3 to 1,550 times; "
            "the three duels and `leduc:bets=2-2` drift.", "",
            "| Game | Recorded: last, kind, midpoint gain | Lab order: last, kind, gain | Rounding copy: last, kind, gain |", "|---|---|---|---|"]
    tally = {"recorded": [], "lab": [], "copy": []}
    for g in rec.index:
        cells = []
        for name, d in (("recorded", rec), ("lab", lab), ("copy", cp)):
            if d is None or g not in d.index:
                cells.append("")
                continue
            r = d.loc[g]
            k = kind(r)
            tally[name].append((g, k, gain(r)))
            cells.append(f"{r['last']:.1e}, {k}, {gain(r):.0f}")
        out.append(f"| `{g}` | " + " | ".join(cells) + " |")
    out.append("")
    for name, t in tally.items():
        if not t:
            continue
        cyc = [x for x in t if x[1] == "cycle"]
        gains = [x[2] for x in cyc]
        out.append(f"- {name}: {len(cyc)} of {len(t)} cycle" + (f", midpoint gain {min(gains):.0f} to {max(gains):.0f}" if gains else "") +
                   f"; drift: {', '.join('`' + x[0] + '`' for x in t if x[1] == 'drift')}")
    for name in ("lab", "copy"):
        if tally[name]:
            same = sum(1 for (g, k, _) in tally[name] if any(g == h and k == kk for h, kk, _ in tally["recorded"]))
            out.append(f"Kind as recorded: {name}, {same} of {len(tally[name])} games.")
    out.append("")
    m_rec, m_lab = read("e12-cycle-modes.csv"), audit("check")
    m_lab = m_lab[m_lab["mode"] != "last"] if m_lab is not None else None
    if m_lab is not None and len(m_lab):
        out += ["**Half the prediction** (`MODE=theta:0.5 check`; recorded claim: the three games still cycle)", "",
                "| Game | Recorded: last, kind, gain | Lab order: last, kind, gain |", "|---|---|---|"]
        m_rec = m_rec[m_rec["mode"] == "theta:0.5"].set_index("game")
        for g, r in m_lab.set_index("game").iterrows():
            a = m_rec.loc[g] if g in m_rec.index else None
            out.append(f"| `{g}` | " + (f"{a['last']:.1e}, {kind(a)}, {gain(a):.0f}" if a is not None else "") +
                       f" | {r['last']:.1e}, {kind(r)}, {gain(r):.0f} |")
        out.append("")


def restart(out):
    rec, lab = read("e12-cycle-restart.csv"), audit("restart")
    if lab is None:
        return
    rec = rec.drop_duplicates(["game", "T", "kind", "after"])
    offsets = [0, 1, 3, 10, 100, 1000, 3000]
    out += ["## E12 `restart` (e12_cycle.py: PDCFR+ to 20,000, then a restart; the last iterate's NashConv k iterations later)", "",
            "Recorded claims: a restart from the average or the midpoint is back on the cycle within 1 to 10 iterations; with the regret "
            "sum tripled at the midpoint, `leduc+skew:2:883+drop:0.25:838` reaches 2.8e-14 three thousand iterations later (ten times "
            "is slower, a hundred times worse); on `leduc:cap=1` the tripled sum keeps the iterate 5 to 30 times below the cycle.", "",
            "| Game | From | Run | " + " | ".join(f"+{k:,}" for k in offsets) + " |", "|---|---|---|" + "---|" * len(offsets)]
    for (g, k), x in rec.groupby(["game", "kind"], sort=False):
        for name, d in (("recorded", x), ("lab order", lab[(lab.game == g) & (lab.kind == k)])):
            s = d.set_index("after")["last"]
            out.append(f"| `{g}` | {k} | {name} | " + " | ".join(e(s.get(o, np.nan)) for o in offsets) + " |")
    out.append("")


def predict(out):
    rec, lab, cp = read("e12-predict.csv"), audit("predict"), audit("predict", "proto")
    if lab is None:
        return
    names = {"last": "as published", "theta:0.5": "half", "mean2": "mean of the last two", "none": "none"}
    out += ["## E12 `predict` (e12_cycle.py, to 100,000 iterations)", "",
            "Each cell: the iteration the better of the last iterate and the (linear) average first reaches 1e-13 of the range, or the "
            "last iterate's and the average's NashConv at 100,000. Recorded claims: half the prediction brings "
            "`leduc+skew:2:883+drop:0.25:838` to the floor at 42,170 against 74,989 and `leduc:cap=1`'s last iterate to 6.9e-7 against "
            "8.8e-5, and changes nothing on `signal:seed=30` and 34; the mean of the last two changes nothing (610 to 1,770 times above "
            "the average); without the prediction the last iterate stays 750 to 6,200 times above the average on the four cycling games. "
            "`none` has no prediction, so the order can't change it (the lab-order run reproduces it); its last column is the last "
            "iterate over the lab's t^5 average.", ""]

    def cell(x):
        if x.empty:
            return ""
        if x.converged.notna().any():
            return f"at {int(x.converged.iloc[0]):,}"
        return f"{x['last'].iloc[-1]:.0e}, {x.average.iloc[-1]:.0e}"

    out += ["| Game | Mode | Recorded | Lab order | Rounding copy (as published) | Last / average at the end: recorded, lab order | ... / t^5 average (lab order) |",
            "|---|---|---|---|---|---|---|"]
    for g in dict.fromkeys(rec.game):
        for mode in names:
            r = rec[(rec.game == g) & (rec["mode"] == mode)].sort_values("t")
            lo = lab[(lab.game == g) & (lab.task_arg == mode)].sort_values("t")
            c = cp[(cp.game == g) & (cp.task_arg == mode)].sort_values("t") if cp is not None else pd.DataFrame()
            ra = r["last"].iloc[-1] / r.average.iloc[-1] if len(r) else np.nan
            la = lo["last"].iloc[-1] / lo.average.iloc[-1] if len(lo) else np.nan
            l5 = lo["last"].iloc[-1] / lo.average5.iloc[-1] if len(lo) else np.nan
            out.append(f"| `{g}` | {names[mode]} | {cell(r)} | {cell(lo)} | {cell(c) if len(c) else ''} | {ra:.0f}, {la:.0f} | {l5:.0f} |")
    out.append("")


def oracle(out):
    rec, lab = read("e12-oracle.csv"), audit("oracle")
    if lab is None:
        return
    out += ["## E12 `oracle` (e12_resist.py, 20,000 iterations at most)", "",
            "| Game | Kind | Recorded: best at the end | Lab order |", "|---|---|---|---|"]
    for (g, k), x in rec.groupby(["game", "kind"], sort=False):
        y = lab[(lab.game == g) & (lab.kind == k)]
        f = lambda d: f"{np.minimum(d['last'], d.average).iloc[-1]:.1e} at {int(d.t.iloc[-1]):,}" if len(d) else ""  # noqa: E731
        out.append(f"| `{g}` | {k} | {f(x.sort_values('t'))} | {f(y.sort_values('t'))} |")
    out.append("")


def sharpness(out, hard):
    rec, lab = read("e12-sharpness.csv"), audit("sharpness")
    if lab is None:
        return
    out += ["## E12 `sharpness` at the points PDCFR+ visits (e12_resist.py: NashConv over the distance to the equilibria, the "
            "smallest over the average and the last iterate at 100, 300, 1,000 and 3,000 iterations)", "",
            "Recorded claim (E12's table): of the solved games, 20 of 44 are at or below the hard games' largest value.", "",
            "| Run | Games | Hard: median, largest | Solved: median | Solved at or below the hard games' largest | Where the smallest is: last iterate, average |",
            "|---|---|---|---|---|---|"]
    for name, d in (("recorded", rec), ("lab order", lab)):
        d = d.dropna(subset=["sharpness"])
        h = d[d.game.isin(hard)].sharpness
        s = d[~d.game.isin(hard)].sharpness
        out.append(f"| {name} | {len(d)} ({len(h)} hard) | {h.median():.1e}, {h.max():.1e} | {s.median():.1e} | {int((s <= h.max()).sum())} of {len(s)} | "
                   f"{int((d.kind == 'last').sum())}, {int((d.kind == 'average').sum())} |")
    m = (lab.set_index("game").sharpness / rec.set_index("game").sharpness).dropna()
    out += ["", f"Per game, lab order over recorded: {m.min():.2g} to {m.max():.2g} (median {m.median():.2f}).", ""]


def e16(out):
    st_rec, st_lab = read("e16-oracle.csv"), audit("e16study")
    cm_rec, cm_lab = read("e16-oracle-compare.csv"), audit("e16compare")
    if st_lab is not None:
        out += ["## E16 oracle (e16_oracle.py, 20,000 iterations)", ""]
        a = st_rec.set_index("game").oracle_solved
        b = st_lab.set_index("game").oracle_solved.reindex(a.index)
        out += [f"Oracle solved (1e-13 of the range in the full game, the least of last iterate and average every 50 iterations): "
                f"recorded {int(a.sum())} of {len(a)}, lab order {int(b.sum())} of {int(b.notna().sum())}; the same verdict on "
                f"{int((a == b).sum())} games. Changed: " + (", ".join(f"`{g}`" for g in a.index[(a != b) & b.notna()]) or "none") + ".", ""]
        for col in ("on_path_unique", "plan_unique", "cut_same"):
            x = st_lab.set_index("game")
            ct = pd.crosstab(x[col], x.oracle_solved)
            out.append(f"- lab order, {col} against solved: " + "; ".join(f"{i}: {dict(ct.loc[i])}" for i in ct.index))
        out.append("")
    if cm_lab is not None:
        def classify(d):
            d = d.merge(st_rec[["game", "cut_same", "plan_unique"]], on="game")
            for col in ("uncut", "cut_full", "cut_cut"):
                d[col] = d[col].clip(lower=1e-15)
            d["spurious"] = (d.cut_full > 10 * d.cut_cut) & (d.cut_full > 1e-11)
            d["helps"] = ~d.spurious & (d.cut_full < d.uncut / 10)
            d["kind"] = np.where(d.spurious, "finds an equilibrium the game lacks", np.where(d.helps, "helps", "no faster"))
            return d.set_index("game")
        r, l = classify(cm_rec), classify(cm_lab)
        out += ["**`compare`** (E16's classification of the cut-down run; recorded claim: 17 find an equilibrium the game lacks, 16 no "
                "faster, `duel:seed=53` helps; the uncut run reaches the floor on the other 5 games the oracle solved)", "",
                "| Cut-down run | Recorded games | Lab order games | Uncut at 1e-13 or below: recorded, lab order |", "|---|---|---|---|"]
        for k in ["finds an equilibrium the game lacks", "no faster", "helps"]:
            out.append(f"| {k} | {int((r.kind == k).sum())} | {int((l.kind == k).sum())} | {int(((r.kind == k) & (r.uncut <= 1e-13)).sum())}, "
                       f"{int(((l.kind == k) & (l.uncut <= 1e-13)).sum())} |")
        changed = [g for g in r.index if g in l.index and r.loc[g, "kind"] != l.loc[g, "kind"]]
        out += ["", "Games whose class changed: " + (", ".join(f"`{g}` ({r.loc[g, 'kind']} → {l.loc[g, 'kind']})" for g in changed) or "none") + ".",
                f"`duel:seed=53`: uncut {e(r.loc['duel:seed=53', 'uncut'])} → {e(l.loc['duel:seed=53', 'uncut'])}, cut "
                f"{e(r.loc['duel:seed=53', 'cut_full'])} → {e(l.loc['duel:seed=53', 'cut_full'])}." if "duel:seed=53" in l.index else "", ""]


def settle(out):
    rec, lab, cp = read("e12-settle.csv"), audit("settle"), audit("settle", "proto")
    if lab is None:
        return
    out += ["## E12 `settle` (e12_resist.py: PDCFR+ until the last iterate is at 1e-13 of the range)", "",
            "Recorded claim: on the five games the last iterate's NashConv starts its fall at the checkpoint where the set of actions "
            "it plays stops changing, or at the next one, and passes 1e-13 within four more (a factor of at most 1.8). The recorded "
            "runs have checkpoints 16 a decade (the grid of 10,000,000 iterations); the reruns were given 2,000,000, so theirs are "
            "17.8 a decade and fall on other iterations. Columns: the collapse (first checkpoint at 1e-13, with the checkpoint "
            "before it: the collapse lies between); the support settles: the first checkpoint from which the played set (behaviour "
            "probability above 1e-9, at infosets the final iterate reaches) is the final one at every later checkpoint (E12's "
            "\"support last changes\"); the fall: the first checkpoint at a tenth or less of the plateau (the highest NashConv over "
            "the four checkpoints before the support settles); the checkpoints from the support settling to the fall and from the "
            "fall to the collapse; and the last iterate's NashConv at the checkpoint before the support settles and at it.", "",
            "| Game | Run | Collapse (after) | Support settles | Fall | Checkpoints: settle to fall, fall to collapse | NashConv: before it settles, when it settles |",
            "|---|---|---|---|---|---|---|"]

    def summary(x):
        x = x.sort_values("t").reset_index(drop=True)
        clean = np.flip(np.cumprod(np.flip(x.wrong.to_numpy() == 0))).astype(bool)
        collapse = x.collapsed.iloc[0]
        if not np.isfinite(collapse):
            return [f"not by {int(x.t.max()):,}", "", "", "", ""]
        i_s = int(np.argmax(clean)) if clean[-1] else None
        i_c = int(x.index[x.t == int(collapse)][0])
        plateau = x["last"].iloc[max(0, i_s - 4):i_s].max() if i_s else np.nan
        fall = x[(x.index >= i_s) & (x["last"] <= plateau / 10)].index.min() if i_s is not None else None
        before = x["last"].iloc[i_s - 1] if i_s else np.nan
        return [f"{int(collapse):,} ({int(x.t.iloc[i_c - 1]):,})", f"{int(x.t.iloc[i_s]):,}", f"{int(x.t.iloc[fall]):,}",
                f"{fall - i_s}, {i_c - fall}", f"{e(before)}, {e(x['last'].iloc[i_s])}"]

    parity = []
    for g in dict.fromkeys(rec.game):
        for name, d in (("recorded", rec), ("lab order", lab), ("rounding copy", cp)):
            if d is None:
                continue
            x = d[d.game == g]
            if x.empty:
                continue
            out.append(f"| `{g}` | {name} | " + " | ".join(summary(x)) + " |")
            y = x[(x.t >= 1000) & (x["last"] > 1e-9)]
            z = y[y.wrong == 0]
            parity.append(f"| `{g}` | {name} | {len(y)} | {len(z)} | {int((z.t % 2 == 1).sum())}, {int((z.t % 2 == 0).sum())} | "
                          f"{int((y.t % 2 == 1).sum())}, {int((y.t % 2 == 0).sum())} |")
    out += ["", "**The played set on the plateau, by the parity of the checkpoint** (checkpoints from 1,000 on with NashConv above "
            "1e-9). An iterate in a cycle of period two plays an action in one iteration and not in the next, so its played set "
            "matches the final one in one phase only: at checkpoints of one parity.", "",
            "| Game | Run | Plateau checkpoints | ... with the final played set | ... of them odd, even | Plateau checkpoints odd, even |",
            "|---|---|---|---|---|---|"] + parity + [""]


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hard = hard_set()
    out = ["# Topic 01 follow-up 4: the prototype's PDCFR+ with the lab's discount timing", "",
           "Written by `analysis/f01_audit.py` from `experiments/f01_audit.py`'s results. Lab order: `analysis/prototype.py` patched so "
           "each iteration plays RM+(d(t) R + m), as `lab run` does, instead of RM+(R + m); everything else (games, iterations, "
           "measures) is the recorded experiment's own function. Rounding copy: the prototype as it was, on the game scaled by "
           "1 + 1e-10, to show how far a recorded number moves with no change of rule.", ""]
    verify = RESULTS / "f01-audit-verify.txt"
    if verify.exists():
        out += ["**The patch against `lab run`** (`experiments/f01_audit.py verify`; NashConv, not over the range)", "", "```",
                verify.read_text(encoding="utf-8").strip(), "```", ""]
    for part in (diagnose, collapse, check, restart, predict, oracle, sharpness, e16, settle):
        args = (out, hard) if part in (diagnose, check, sharpness) else (out,)
        part(*args)
    (RESULTS / "f01-audit.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for kind in KINDS:
        raw = RESULTS / f"f01-audit-{kind}.csv"
        if raw.exists():
            with open(raw, "rb") as src, gzip.open(Path(f"{raw}.gz"), "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
