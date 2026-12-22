"""Topic 11 follow-up 4: does the swapped pace make the opponent's best response jump? Reads
experiments/f11_mech.py's outputs and writes results/f11-mech.md.

    python analysis/f11_mech.py

Inputs (each from its .csv.gz when the .csv is absent): results/f11-mech-games.csv,
f11-mech-windows.csv (one row per window, rule and delta), f11-mech-match.csv, f11-mech-check.csv,
f11-mech-repro.csv, f11-mech-bisect.csv, f11-mech-units.csv, f11-mech-pace.csv, f11-p3now.csv, t11-ucf.csv,
t11-halfb-free-8.85.csv.

The measure (experiments/f11_mech.py): churn per 100 iterations = 100 x the mean over a window's
consecutive passes of the L1 change of both players' best responses (realisation plans) to the
other's played strategy, over sequences at infosets with counterfactual reach >= 1e-6, sticky
within delta = 1e-9 x range (d9, the primary measure), exact ties only (d0), or 0.1 x the pass's
NashConv (r1, added after the first main windows as a reading that ignores near-tie flips).

Verdict (as amended in experiments/f11_mech.py after the validity part, before the main windows):
the matched reading's geometric mean over games of swapped / UCF churn (d9), per copy; confirmed if
at least 2 in both copies, refuted if under 1.25 in both, otherwise inconclusive. A game where
both windows churn 0 counts as a ratio of 1; a game where only the denominator is 0 is counted
apart and the mean is given without it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402
from curves import markdown  # noqa: E402


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def ratio_summary(num, den):
    """geometric mean of num / den over games: both 0 -> 1; den 0 only -> apart"""
    num, den = num.align(den, join="inner")
    both0 = (num == 0) & (den == 0)
    den0 = (den == 0) & (num > 0)
    num0 = (num == 0) & (den > 0)
    ok = ~den0 & ~num0
    lr = pd.Series(0.0, index=num.index)
    lr[ok & ~both0] = np.log10(num[ok & ~both0] / den[ok & ~both0])
    used = lr[ok]
    return dict(n=len(num), gm=10 ** used.mean() if len(used) else np.nan, n_used=int(ok.sum()), den0=int(den0.sum()),
                num0=int(num0.sum()), both0=int(both0.sum()), over2=int((lr[ok] >= np.log10(2)).sum()),
                under_half=int((lr[ok] <= -np.log10(2)).sum()), lr=lr[ok])


def fmt(x):
    return "-" if not np.isfinite(x) else f"{x:.3g}"


def p3_now():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t11_pace_an", ROOT / "analysis" / "t11_pace.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    run = m.run
    _, b = run.halves()
    lp = run.lp_games()
    rec = m.load(["t11-ucf", "t11-halfb-free-8.85"], run.STEPS)
    now = pd.read_csv(source("f11-p3now.csv"))
    now["signal"] = now.signal.fillna("")
    now["rule"] = [m.label(r, s) for r, s in zip(now.rule, now.signal)]
    sn = e10.scores(now, run.STEPS)
    lines = []
    for c in ["free exact C=8.85", "free cheap C=8.85"]:
        x = pd.concat([rec[c].rename("rec"), sn[c].rename("now")], axis=1).dropna()
        moved = (x.rec - x.now).abs() > 0.01
        lines.append(f"{c}: {len(x)} games, score identical on {int((x.rec == x.now).sum())}, moved by more than 0.01 log10 on "
                     f"{int(moved.sum())} (geometric mean now / recorded {10 ** (x.now - x.rec).mean():.3g})")
    out = []
    for d, name in ((rec, "recorded (237f203 binary)"), (sn, "this binary")):
        dec = pd.Series([d.loc[g, "free exact C=8.85"] if g in lp else d.loc[g, "free cheap C=8.85"] for g in b], index=b)
        dl = dec - rec.loc[b, "UCF"]
        out.append({"swapped rule": name, "games": len(dl), "geo. mean vs UCF": fmt(10 ** dl.mean()),
                    "2x worse": int((dl > np.log10(2)).sum()), "2x better": int((dl < -np.log10(2)).sum()),
                    "worst": fmt(10 ** dl.max())})
    return lines, pd.DataFrame(out)


def main():
    out = ["# Topic 11 follow-up 4: does the swapped pace make the opponent's best response jump?\n",
           "Written by analysis/f11_mech.py from experiments/f11_mech.py's runs. UCF = `pdcfr+/gainp:10:0.6/pace:0.1:undo/"
           "pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; SWAPPED adds `/pacepun:8.85` (P3's deciding rule: "
           "free exact signals on LP games, free cheap ones elsewhere); NOPACE is UCF without the pace. Windows: `lab cycle "
           "--window 100 --nc plain`, the measure in Python on `lab export`'s sequence form (see the script's header). "
           "Copies: the game ('plain') and the game scaled by 1.0000000001 ('scaled').\n"]
    # ---- the swapped rule with this binary
    lines, t = p3_now()
    bis = pd.read_csv(source("f11-mech-bisect.csv"))
    out.append("## The swapped rule with this binary\n\n"
               "Two recorded swapped runs (results/t11-halfb-free-8.85.csv) rerun with lab built from fd286a8, from af0b492 and "
               "with this round's binary (plain scoring; results/f11-mech-bisect.csv): "
               + "; ".join(f"`{r.game}` ({r.signal}) on {r.binary}: bit for bit {r.identical_to_recorded}, NashConv at 5,000 "
                           f"{r.nc_5000_rec:.4g} recorded, {r.nc_5000_now:.4g} rerun" for r in bis.itertuples()) + ". "
               "So af0b492 changed some of the swapped rule's runs. That commit floors each infoset's product of pace factors at "
               "1e-200 (and rebuilt the discount tables, which left every default rule bit-identical); the swapped rule's "
               "all-free infosets shrink with no cap, so the floor is the likely cause (not isolated).\n\n"
               "P3's swapped rule rerun on half B with this binary (`lab run --jobs 1 --nc plain`, 5,000; results/f11-p3now.csv): "
               + "; ".join(lines) + ".\n\n" + markdown(t, list(t.columns)) + "\n")
    g = pd.read_csv(source("f11-mech-games.csv"))
    show = g[["game", "lp", "UCF", "deciding", "deciding_now", "log_ratio", "log_ratio_now", "selected"]].copy()
    for c in ["UCF", "deciding", "deciding_now", "log_ratio", "log_ratio_now"]:
        show[c] = show[c].round(2)
    out.append("Games (log10 scores at 5,000; ratio = swapped minus UCF's recorded run; 'selected' = still 2x or more worse "
               "with this binary, the set measured):\n\n" + markdown(show, list(show.columns)) + "\n")
    # ---- checks
    chk = pd.read_csv(source("f11-mech-check.csv"))
    un = pd.read_csv(source("f11-mech-units.csv"))
    out.append("## Checks\n\nThe Python best response against `lab run`'s nash_conv_last (pdcfr+ at 1,000, `--diag` strategy): "
               + "; ".join(f"`{r.game}` {r.nash_conv_last_lab:.6g} vs {r.nash_conv_python:.6g} (relative gap {r.relative_gap:.1e})"
                           for r in chk.itertuples()) + ".\n\n"
               "Units: `lab cycle` counts iterations (solver steps); `lab run`'s budget also counts each restart check as an "
               "iteration, so lab run's 5,000 is fewer iterations (UCF: 4,545 to 4,974 on half B's LP games). Cycle's last "
               "iterate after I iterations equals lab run's at the budget where the solver had taken I steps "
               "(results/f11-mech-units.csv): "
               + "; ".join(f"`{r.game}` I = {r.iterations} (budget {r.budget}): {r.cycle_last_rel} vs {r.run_last_rel}, equal {r.equal}"
                           for r in un.itertuples()) + ". Every window below is in iterations; the matched window's "
               "t* was searched in iterations too.\n")
    w = pd.read_csv(source("f11-mech-windows.csv"))
    w["kick"] = w["kick"].fillna("")
    # ---- validity
    v1 = w[w.tag.str.startswith("v1-")]
    t = v1.pivot_table(index=["game", "T"], columns="delta", values=["churn_per_100", "played_nc_mean"]).reset_index()
    t.columns = ["game", "T", "churn d0", "churn d9", "churn r1", "played NC d0", "played NC d9", "played NC r1"]
    t = t[["game", "T", "played NC d9", "churn d9", "churn r1", "churn d0"]]
    t["played NC d9"] = [f"{v:.2e}" for v in t["played NC d9"]]
    for c in ["churn d9", "churn r1", "churn d0"]:
        t[c] = t[c].round(0).astype(int)
    out.append("## Validity check V1: the measure along UCF's own run (plain copy)\n\nChurn per 100 iterations in the window "
               "after T, with the played profile's NashConv over the range (window mean):\n\n" + markdown(t, list(t.columns)) + "\n")
    v2 = w[w.tag.str.startswith("v2-")].copy()
    v2["which"] = v2.tag.str.extract(r"-T\d+-(\w+?)\d*$")[0]
    t = v2[v2.delta == "d9"][["game", "T", "which", "kick", "churn_per_100", "played_nc_mean", "last_nc_TW"]].copy()
    r1 = v2[v2.delta == "r1"].set_index("tag").churn_per_100
    t.insert(5, "churn r1", [int(round(r1[k])) for k in v2[v2.delta == "d9"].tag])
    t["churn_per_100"] = t.churn_per_100.round(0).astype(int)
    t["played_nc_mean"] = [f"{v:.2e}" for v in t.played_nc_mean]
    t["last_nc_TW"] = [f"{v:.2e}" for v in t.last_nc_TW]
    t = t.sort_values(["game", "T", "which"])
    out.append("## Validity check V2: kicks (UCF, the infoset's regrets x 0.01 after iteration T; churn_per_100 is d9)\n\n"
               + markdown(t, list(t.columns)) + "\n")
    # ---- main
    sel = list(g[g.selected].game)
    main_w = w[w.tag.str.startswith("w-") & (w.kick == "")]
    mat = w[w.tag.str.startswith("m-")]
    rows = []
    verdict = {}
    per_game = []
    for copy in ("plain", "scaled"):
        for delta in ("d9", "r1", "d0"):
            x = main_w[(main_w["copy"] == copy) & (main_w.delta == delta)].pivot_table(index="game", columns="rule", values="churn_per_100")
            x = x.reindex(sel)
            m = mat[(mat["copy"] == copy) & (mat.delta == delta)].set_index("game").churn_per_100.reindex(sel)
            ucf_off = x["ucf"] > 0
            comps = [("matched: swapped (5,000) / UCF at matched NashConv", x["swapped"], m),
                     ("same iteration: swapped / UCF, all games", x["swapped"], x["ucf"]),
                     ("same iteration: swapped / NOPACE", x["swapped"], x["nopace"]),
                     ("NOPACE (5,000) / UCF at matched NashConv", x["nopace"], m)]
            if delta != "d0":
                comps.insert(2, ("same iteration: swapped / UCF, where UCF's window churns", x["swapped"][ucf_off], x["ucf"][ucf_off]))
            for name, a, b in comps:
                r = ratio_summary(a.dropna(), b.dropna())
                rows.append({"copy": copy, "delta": delta, "comparison": name, "games": r["n"], "geo. mean": fmt(r["gm"]),
                             "used": r["n_used"], ">= 2x": r["over2"], "<= 0.5x": r["under_half"], "both 0": r["both0"],
                             "denominator 0 only": r["den0"], "numerator 0 only": r["num0"]})
                if name.startswith("matched"):
                    verdict[(copy, delta)] = r
            if delta == "d9":
                pg = x.copy()
                pg["ucf matched"] = m
                pg.columns = [f"{c} ({copy})" for c in pg.columns]
                per_game.append(pg)
    t = pd.DataFrame(rows)
    out.append(f"## Main: churn ratios over the {len(sel)} selected games\n\n" + markdown(t, list(t.columns)) + "\n")
    # matching quality and per-game numbers
    for copy in ("plain", "scaled"):
        x = main_w[(main_w["copy"] == copy) & (main_w.delta == "d9")].pivot_table(index="game", columns="rule", values=["churn_per_100", "played_nc_mean"])
        m = mat[(mat["copy"] == copy) & (mat.delta == "d9")].set_index("game")
        xr = main_w[(main_w["copy"] == copy) & (main_w.delta == "r1")].pivot_table(index="game", columns="rule", values="churn_per_100")
        mr = mat[(mat["copy"] == copy) & (mat.delta == "r1")].set_index("game").churn_per_100
        tab = pd.DataFrame({"T matched": m["T"], "played NC swapped": x["played_nc_mean"]["swapped"], "played NC UCF matched": m.played_nc_mean,
                            "played NC UCF 5000": x["played_nc_mean"]["ucf"], "played NC NOPACE": x["played_nc_mean"]["nopace"],
                            "churn swapped": x["churn_per_100"]["swapped"], "churn UCF matched": m.churn_per_100,
                            "churn UCF 5000": x["churn_per_100"]["ucf"], "churn NOPACE": x["churn_per_100"]["nopace"],
                            "r1 swapped": xr["swapped"], "r1 UCF matched": mr, "r1 UCF 5000": xr["ucf"]}).reindex(sel)
        tab = tab.reset_index().rename(columns={"index": "game"})
        for c in tab.columns:
            if c.startswith("played"):
                tab[c] = [f"{v:.2e}" if pd.notna(v) else "-" for v in tab[c]]
            elif c.startswith("churn") or c.startswith("r1"):
                tab[c] = [f"{v:.0f}" if pd.notna(v) else "-" for v in tab[c]]
        out.append(f"### Per game, {copy} copy (churn columns d9, r1 columns the r1 reading)\n\n" + markdown(tab, list(tab.columns)) + "\n")
    pc = pd.read_csv(source("f11-mech-pace.csv"))
    pt = pc.pivot_table(index=["game", "copy"], columns="rule", values="shrinks").reset_index()
    pt["swapped / UCF"] = [fmt(a / b) if b > 0 else "-" for a, b in zip(pt.swapped, pt.ucf)]
    pt = pt[["game", "copy", "ucf", "swapped", "swapped / UCF"]].rename(columns={"ucf": "UCF shrinks", "swapped": "swapped shrinks"})
    none = pc[(pc.rule == "swapped") & (pc.shrinks == 0)]
    lr = np.log10(pc[pc.rule == "swapped"].set_index(["game", "copy"]).shrinks.clip(lower=1) / pc[pc.rule == "ucf"].set_index(["game", "copy"]).shrinks)
    x = main_w[main_w.delta == "d0"].pivot_table(index=["game", "copy"], columns="rule", values=["played_nc_mean", "churn_per_100", "last_nc_TW"])
    same = ((x["played_nc_mean"]["swapped"] == x["played_nc_mean"]["nopace"]) & (x["churn_per_100"]["swapped"] == x["churn_per_100"]["nopace"])
            & (x["last_nc_TW"]["swapped"] == x["last_nc_TW"]["nopace"])).groupby(level=0).all()
    out.append("### How often each pace shrank (5,000 iterations, lab cycle's count; neither rule lifts here; results/f11-mech-pace.csv)\n\n"
               f"The swapped pace shrinks nothing on {none.game.nunique()} games ({', '.join(f'`{g}`' for g in sorted(set(none.game)))}). "
               f"Its main window equals NOPACE's (window NashConv, churn and the printed NashConv after it, both copies) on "
               f"{int(same.sum())} games: {', '.join(f'`{g}`' for g in same[same].index)}. It shrinks more often than UCF's on {int((lr > 0).groupby(level=0).all().sum())} games in "
               f"both copies and less often on {int((lr < 0).groupby(level=0).all().sum())} in both; geometric mean swapped / UCF "
               f"{fmt(10 ** lr.mean())} (0 counted as 1).\n\n" + markdown(pt, list(pt.columns)) + "\n")
    mt = pd.read_csv(source("f11-mech-match.csv"))
    out.append(f"### The matched windows\n\nt* reached in {int(mt.reached.sum())} of {len(mt)} game copies; where not reached, UCF's "
               "last iterate stays above the swapped rule's at 5,000 and its window at 5,000 stands in (results/f11-mech-match.csv): "
               + ", ".join(f"`{r.game}` {r.copy}" for r in mt[~mt.reached].itertuples()) + ".\n")
    # per-game gaps of the deciding ratio
    lines = []
    for (copy, delta), r in verdict.items():
        if delta == "d0":
            continue
        lr = r["lr"].sort_values()
        top = lr[lr > 0].sort_values(ascending=False).head(4)
        bot = lr[lr < 0].head(4)
        carry = (lr.sort_values(ascending=False) if lr.mean() > 0 else lr).head(3).index
        rest = lr.drop(carry)
        lines.append(f"- {copy}, {delta}: geometric mean {fmt(r['gm'])} over {r['n_used']} games ({r['den0']} with UCF's matched window at 0 "
                     f"and the swapped rule's not, left out; {r['num0']} the reverse, left out); largest with the swapped rule churning "
                     f"more: " + ("; ".join(f"{fmt(10 ** v)} `{k}`" for k, v in top.items()) or "none")
                     + "; largest with it churning less: " + ("; ".join(f"{fmt(10 ** v)} `{k}`" for k, v in bot.items()) or "none")
                     + f"; without the 3 that carry most of it: {fmt(10 ** rest.mean())}.")
    out.append("## Per-game gaps of the matched ratio\n\n" + "\n".join(lines) + "\n")
    gms = [verdict[(c, "d9")]["gm"] for c in ("plain", "scaled")]
    if len(gms) == 2 and all(x >= 2 for x in gms):
        v = "confirmed"
    elif len(gms) == 2 and all(x < 1.25 for x in gms):
        v = "refuted (no difference)"
    else:
        v = "inconclusive"
    near = [f"{c} {fmt(verdict[(c, 'd9')]['gm'])}" for c in ("plain", "scaled")
            if abs(verdict[(c, "d9")]["gm"] / 2 - 1) <= 0.1 or abs(verdict[(c, "d9")]["gm"] / 1.25 - 1) <= 0.1]
    rob = "; ".join(f"{c} {d} {fmt(verdict[(c, d)]['gm'])}" for c in ("plain", "scaled") for d in ("r1", "d0"))
    out.append(f"## Verdict\n\nMatched reading, d9, geometric mean of swapped / UCF churn: plain {fmt(gms[0])}, scaled "
               f"{fmt(gms[1])}. By the amended rule: **{v}**"
               + (f" (within 10% of a threshold: {', '.join(near)})" if near else "") + f". The other readings, matched: {rob}.\n")
    (RESULTS / "f11-mech.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
