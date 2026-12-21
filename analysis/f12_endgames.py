"""Topic 12's follow-ups (tables)

    python analysis/f12_endgames.py            follow-ups 1 (with P2-P4 re-read at each strategy) and the P3 join
    python analysis/f12_endgames.py root       follow-up 2: e10's root decomposed by team world

Reads experiments/f12_endgames.py's output: results/f12-endgames/GAME-LABEL.txt (logs),
GAME-LABEL-reveal.csv (G by player, kind and depth) and the per-infoset CSVs on
F:/claude-hdd-scratch/rust_mc_cfr-lab/f12/reveal; topic 12's results (results/t12-g.csv, the
64-bit numbers at its strategy) and E16's drift records of e10 (results/e16-e10/drift-P25*),
classed as topic 12 classed them (analysis/t12_endgames.py `e16_classes`, unchanged).

Writes results/f12-tables.md, results/f12-g.csv (every G), results/f12-strategies.csv,
results/f12-p4.csv (reach-weighted belief and EVPI summaries per strategy), results/f12-e10-drift.csv
(E16's 227 drifting infosets joined on their keys, per strategy) and, for `root`,
results/f12-root.csv; with .csv.gz copies.

Definitions as topic 12's: G = the best response with the revelation minus the plain one, over
the payoff range (2); G_min proxy = the least G over the strategies and their mixtures (topic
04's follow-up 1: the minimum over a few near-equilibria and their average lies within 1.2 G_min
in 94% of corpus cases where the equilibrium set matters). Per infoset: decisions with two or
more actions reached by both players; reach = own x cf reach; EVPI per unit of cf reach, over
the range.

The P3 join: E16's drift records number infosets densely as a 2-thread build of e10 does;
experiments/f12_endgames.py `keys` writes that numbering's keys (unlabelled and labelled builds),
and each strategy's per-infoset file carries keys, so the join is on keys.
"""

import gzip
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DIR = RES / "f12-endgames"
DATA = Path(os.environ.get("F12_DATA", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f12"))
RANGE = 2.0
GAMES = ["e8", "e10"]
BASE = ["t12", "R", "R25", "w6000", "ucf", "plain", "e16"]
RULES = {
    "t12": "E17 rule (pdcfr+, restarts, gainp 10:0.6, pace 0.1:undo), 3,000 work (topic 12's)",
    "R": "pdcfr+ with restarts, 900 s on 4 threads (pokesim's study, 2026-12-17)",
    "R25": "pdcfr+ with restarts, prediction x0.25, 900 s on 4 threads (pokesim's study)",
    "w6000": "E17 rule, 6,000 work",
    "ucf": "UCF (E17 rule + pace cap 100:0.001), 3,000 work",
    "plain": "pdcfr+, no restarts, 3,000 work",
    "e16": "E16's drift run redone: pdcfr+, prediction x0.25, no restarts, 1,000 iterations",
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t12 = load("t12_analysis", ROOT / "analysis" / "t12_endgames.py")
fmt = t12.fmt


def gzip_copy(path):
    path = Path(path)
    with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
        shutil.copyfileobj(f, g)


def write(d, name):
    path = RES / name
    d.to_csv(path, index=False, float_format="%.10g")
    gzip_copy(path)


def labels_for(game):
    out = []
    for p in sorted(DIR.glob(f"{game}-*-reveal.csv")):
        label = p.name[len(game) + 1:-len("-reveal.csv")]
        out.append(label)
    order = {l: i for i, l in enumerate(BASE)}
    return sorted(out, key=lambda l: (order.get(l, 99), l))


def strategy_facts(game, label):
    row = {"game": game, "label": label, "rule": RULES.get(label, "mixture")}
    text = (DIR / f"{game}-{label}.txt").read_text(errors="replace")
    m = re.search(r"reveal: at a strategy of NashConv ([-0-9.e+]+) \(value ([-+0-9.e]+)", text)
    row["nash_conv"], row["value"] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"the mixture \(sequence form, weights \[([^\]]*)\]\)", text)
    row["mix_weights"] = m.group(1) if m else ""
    parts = re.findall(r"the loaded strategy: NashConv ([-0-9.e+]+)", text)
    row["parts_nash_conv"] = ";".join(parts) if len(parts) > 1 else ""
    solve = DIR / f"{game}-{label}-solve.txt"
    src = solve if solve.exists() else (RES / "t12-endgames" / f"{game}.txt" if label == "t12" else None)
    if label in ("R", "R25"):
        src = Path(rf"D:\claud-ssd-scratch\pokesim-strategy\fullwidth\runs\{game}-{label}.txt")
    if src is not None and src.exists():
        st = src.read_text(errors="replace")
        rows = [l for l in st.splitlines() if re.match(r"^\d+, \d+, \d+, ", l)]
        if rows:
            last = [c.strip() for c in rows[-1].split(",")]
            row["work"], row["iterations"], row["restarts"], row["train_s"] = int(last[0]), int(last[1]), int(last[2]), float(last[3])
            row["solver_best_nash_conv"] = float(last[7])
        m = re.search(r"saved the best strategy \(NashConv ([-0-9.e+]+)", st)
        row["saved_nash_conv"] = float(m.group(1)) if m else np.nan
    return row


def g_frame():
    frames = []
    for game in GAMES:
        for label in labels_for(game):
            d = pd.read_csv(DIR / f"{game}-{label}-reveal.csv")
            d.insert(0, "label", label)
            d.insert(0, "game", game)
            frames.append(d)
    g = pd.concat(frames, ignore_index=True)
    g["when"] = g["when"].astype(str)
    return g


CELLS = [("team", "0"), ("team", "1"), ("team", "2"), ("current", "0"), ("current", "1"), ("current", "2"), ("all", "0"), ("chance", "0")]


def follow_up_1(g, facts):
    out = ["\n## Follow-up 1: G at several near-equilibria of e8 and e10\n"]
    out.append("Strategies (32-bit files, reloaded; NashConv as the reveal pass measures it, value for P1):\n")
    out.append("| Game | label | how it was made | work | NashConv | value | mixture of (NashConv each) |")
    out.append("|---|---|---|---|---|---|---|")
    for _, f in facts.iterrows():
        out.append(f"| {f.game} | {f.label} | {f.rule} | {'' if pd.isna(f.get('work')) else int(f.work)} | {f.nash_conv:.2e} | {f.value:+.6f} | {f.parts_nash_conv} |")
    # topic 12's 64-bit numbers against the reloaded 32-bit file
    old = pd.read_csv(RES / "t12-g.csv")
    old["when"] = old["when"].astype(str)
    j = g[g.label == "t12"].merge(old[["game", "player", "shown", "when", "G_range"]], on=["game", "player", "shown", "when"], suffixes=("", "_t12"))
    diff = (j.G_range - j.G_range_t12).abs()
    out.append(f"\nTopic 12's strategy reloaded from its 32-bit file against topic 12's in-process (64-bit) numbers: "
               f"{len(j)} cells, largest |difference in G_range| {diff.max():.2e} (median {diff.median():.1e}).\n")
    rows = []
    for game in GAMES:
        for p in (1, 2):
            out.append(f"\n**{game}, P{p}**: G over the range (columns: kind and D, shown from the (D+1)th own decision on).\n")
            out.append("| label | " + " | ".join(f"{k} {w}" for k, w in CELLS) + " |")
            out.append("|---|" + "---|" * len(CELLS))
            sub = g[(g.game == game) & (g.player == p)]
            for label in labels_for(game):
                s = sub[sub.label == label].set_index(["shown", "when"]).G_range
                out.append(f"| {label} | " + " | ".join(fmt(s.get((k, w), np.nan)) for k, w in CELLS) + " |")
            for name, keep in (("min, base", BASE), ("max, base", BASE), ("min, all", None)):
                t = sub if keep is None else sub[sub.label.isin(keep)]
                agg = t.groupby(["shown", "when"]).G_range.agg("min" if name.startswith("min") else "max")
                out.append(f"| **{name}** | " + " | ".join(fmt(agg.get((k, w), np.nan)) for k, w in CELLS) + " |")
            b = sub[sub.label.isin(BASE)].groupby(["shown", "when"]).G_range
            spread = b.max() / b.min().where(b.min() > 0)
            out.append("| **max/min, base** | " + " | ".join(fmt(spread.get((k, w), np.nan)) for k, w in CELLS) + " |")
            for (k, w), grp in sub.groupby(["shown", "when"]):
                base = grp[grp.label.isin(BASE)]
                rows.append({"game": game, "player": p, "shown": k, "when": w, "min_base": base.G_range.min(), "max_base": base.G_range.max(),
                             "min_all": grp.G_range.min(), "argmin_all": grp.loc[grp.G_range.idxmin(), "label"], "t12": grp[grp.label == "t12"].G_range.squeeze()})
    summ = pd.DataFrame(rows)
    return summ, out


def p2_ratios(g):
    out = ["\n### P2 re-read: G(current) / G(team) at each strategy\n"]
    out.append("Ratios at D = 0, 1, 2 where G(team) is above 1e-5 of the range (else blank); the last column is the least ratio over D.\n")
    out.append("| Game | P | label | ratio 0 | ratio 1 | ratio 2 | min over D |")
    out.append("|---|---|---|---|---|---|---|")
    rows = []
    for game in GAMES:
        for p in (1, 2):
            for label in labels_for(game):
                s = g[(g.game == game) & (g.player == p) & (g.label == label)].set_index(["shown", "when"]).G_range
                rs = []
                for d in ("0", "1", "2"):
                    t, c = s.get(("team", d), np.nan), s.get(("current", d), np.nan)
                    rs.append(c / t if t > 1e-5 else np.nan)
                mn = np.nanmin(rs) if not all(np.isnan(rs)) else np.nan
                rows.append({"game": game, "player": p, "label": label, "r0": rs[0], "r1": rs[1], "r2": rs[2], "min": mn})
                out.append(f"| {game} | {p} | {label} | {fmt(rs[0])} | {fmt(rs[1])} | {fmt(rs[2])} | {fmt(mn)} |")
    return pd.DataFrame(rows), out


COLS = ["infoset", "player", "key", "actions", "depth", "own_reach", "cf_reach", "max_prob", "support", "entropy_team", "entropy_chance",
        "evpi_team", "evpi_chance", "evpi_current", "evpi_all"]


def infosets(game, label):
    path = DATA / "reveal" / f"{game}-{label}-reveal.infosets.csv"
    d = pd.read_csv(path, usecols=COLS)
    d = d[d.actions >= 2].copy()
    for k in ("team", "chance", "current", "all"):
        d[f"evpi_{k}"] /= RANGE
    d["reach"] = d.own_reach * d.cf_reach
    return d


def p4(cache):
    out = ["\n### P4 re-read: belief worlds and team EVPI at each strategy\n"]
    out.append("Decisions reached by both, reach-weighted (topic 12's P4 and by-depth tables). worlds = exp(entropy over team pairs).\n")
    out.append("| Game | P | label | share of reach with < 2 team worlds | mean team worlds | team worlds d0 / d1 / d2 | EVPI team d0 / d1 / d2 | EVPI current d0 / d1 / d2 | EVPI team mass |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for (game, label), d in cache.items():
        for p in (1, 2):
            s = d[d.player == p]
            w = s.reach / s.reach.sum()
            worlds = np.exp(s.entropy_team)
            row = {"game": game, "label": label, "player": p, "decisions": len(s), "share_team_lt2": float(w[worlds < 2 - 1e-9].sum()),
                   "mean_team_worlds": float((w * worlds).sum()), "mass_team": float((s.reach * s.evpi_team).sum()),
                   "mass_current": float((s.reach * s.evpi_current).sum())}
            for dep in (0, 1, 2):
                t = s[s.depth == dep]
                wt = t.reach / t.reach.sum() if len(t) else t.reach
                row[f"worlds_d{dep}"] = float((wt * np.exp(t.entropy_team)).sum()) if len(t) else np.nan
                row[f"evpi_team_d{dep}"] = float((wt * t.evpi_team).sum()) if len(t) else np.nan
                row[f"evpi_current_d{dep}"] = float((wt * t.evpi_current).sum()) if len(t) else np.nan
            rows.append(row)
            out.append(f"| {game} | {p} | {label} | {row['share_team_lt2']:.3f} | {row['mean_team_worlds']:.2f} | "
                       f"{row['worlds_d0']:.2f} / {row['worlds_d1']:.2f} / {row['worlds_d2']:.2f} | "
                       f"{fmt(row['evpi_team_d0'])} / {fmt(row['evpi_team_d1'])} / {fmt(row['evpi_team_d2'])} | "
                       f"{fmt(row['evpi_current_d0'])} / {fmt(row['evpi_current_d1'])} / {fmt(row['evpi_current_d2'])} | {fmt(row['mass_team'])} |")
    return pd.DataFrame(rows), out


def keyed_classes():
    """E16's classes with each infoset's key, from the 2-thread numbering's keys; checks that the
    labelled build numbers alike and that topic 12's file agrees"""
    cls = t12.e16_classes()
    plain = pd.read_csv(DATA / "keys" / "e10-plain.csv")
    labelled = pd.read_csv(DATA / "keys" / "e10-labelled.csv")
    same = plain.equals(labelled)
    old = t12.read_csv(RES / "t12-endgames" / "e10-reveal.infosets.csv")[["infoset", "player", "key", "actions"]]
    chk = old.merge(plain, on="infoset", suffixes=("", "_now"))
    agree = int(((chk.key == chk.key_now) & (chk.player == chk.player_now) & (chk.actions == chk.actions_now)).sum())
    j = cls.merge(plain, on="infoset", how="left", suffixes=("", "_keys"))
    ok = int(((j.player == j.player_keys) & (j.actions == j.actions_keys)).sum())
    notes = (f"Keys: the unlabelled and the labelled 2-thread builds number e10's {len(plain):,} infosets {'identically' if same else 'DIFFERENTLY'}; "
             f"topic 12's per-infoset file (its own binary, labelled, 2 threads) agrees on id, key, player and action count for {agree:,} of its {len(old):,} rows; "
             f"E16's {len(cls)} drifting infosets get keys with player and action count agreeing for {ok}.")
    return j[["infoset", "player", "actions", "key", "kind", "e16_cf_reach", "e16_own_reach", "e16_immediate"]], notes


def p3(cache):
    out = ["\n### P3 re-read: E16's crawlers and cyclers at each strategy, joined on keys\n"]
    cls, notes = keyed_classes()
    out.append(notes + "\n")
    rows = []
    for (game, label), d in cache.items():
        if game != "e10":
            continue
        j = cls.merge(d.drop(columns=["infoset", "player", "actions"]), on="key", how="left")
        for kind in ("team", "current", "all"):
            col = f"evpi_{kind}"
            pct = []
            for _, r in j.iterrows():
                if pd.isna(r[col]):
                    pct.append(np.nan)
                    continue
                # among the same player's decisions with reach above 1e-6 (strategies differ in how many
                # infosets they reach at all: topic 12's e10 strategy reaches 12,158, one with no exact
                # zeros all of them)
                pool = d[(d.player == r.player) & (d.reach > 1e-6)][col].values
                pct.append(float((pool < r[col]).mean() + 0.5 * (pool == r[col]).mean()))
            j[f"pct_{kind}"] = pct
        j["label"] = label
        rows.append(j)
    allj = pd.concat(rows, ignore_index=True)
    allj["team_worlds"] = np.exp(allj.entropy_team)
    out.append("Per class and strategy (medians over the class's infosets reached by both; pct = percentile among the same player's decisions with reach (own x cf) above 1e-6):\n")
    out.append("| label | class | reached | EVPI team | EVPI current | pct team | pct current | team worlds |")
    out.append("|---|---|---|---|---|---|---|---|")
    for label in labels_for("e10"):
        for kind in ("crawler", "cycler", "other"):
            r = allj[(allj.label == label) & (allj.kind == kind) & allj.reach.notna()]
            n = int((allj[(allj.label == label)].kind == kind).sum())
            out.append(f"| {label} | {kind} | {len(r)} of {n} | {fmt(r.evpi_team.median())} | {fmt(r.evpi_current.median())} | "
                       f"{r.pct_team.median():.2f} | {r.pct_current.median():.2f} | {r.team_worlds.median():.2f} |")
    out.append("\nThe three crawlers, one by one (EVPI team over the range; reach = own x cf):\n")
    crawl = allj[allj.kind == "crawler"]
    labels = labels_for("e10")
    out.append("| infoset | " + " | ".join(f"{l} EVPI team" for l in labels) + " | max/min | " + " | ".join(f"{l} reach" for l in labels) + " |")
    out.append("|---|" + "---|" * (2 * len(labels) + 1))
    for inf, s in crawl.groupby("infoset"):
        s = s.set_index("label")
        ev = [s.evpi_team.get(l, np.nan) for l in labels]
        base = [s.evpi_team.get(l, np.nan) for l in labels if l in BASE]
        mm = np.nanmax(base) / np.nanmin(base) if np.nanmin(base) > 0 else np.inf
        out.append(f"| {inf} | " + " | ".join(fmt(x) for x in ev) + f" | {fmt(mm)} | " + " | ".join(fmt(s.reach.get(l, np.nan)) for l in labels) + " |")
    return allj, out


def tree_size(path):
    m = re.search(r"tree of (\d+) nodes and (\d+) infosets", Path(path).read_text(errors="replace"))
    return int(m.group(1)), int(m.group(2))


def e2v2(summ):
    """Follow-up 5: e2v2 is e7-e10, each equally likely. If each player knows the position at its
    first decision, e2v2's infosets are the four games' infosets side by side, so their counts add
    up; e2v2's G (any kind, any depth) is then the mean of the four games' G at the composed
    strategy, and its G_min proxy the mean of their proxies (the equilibrium set is a product)."""
    runs = Path(r"D:\claud-ssd-scratch\pokesim-strategy\fullwidth\runs")
    out = ["\n## Follow-up 5: e2v2 as one number\n"]
    sizes = {g_: tree_size(runs / f"{g_}-R.txt") for g_ in ["e7", "e8", "e9", "e10"]}
    big = tree_size(runs / "e2v2-R.txt")
    n_sum = sum(s[0] for s in sizes.values())
    i_sum = sum(s[1] for s in sizes.values())
    out.append(f"Tree sizes from pokesim's full-width study logs ({runs}\\GAME-R.txt): "
               + ", ".join(f"{g_} {s[0]:,} nodes / {s[1]:,} infosets" for g_, s in sizes.items())
               + f"; sum {n_sum:,} / {i_sum:,}. e2v2: {big[0]:,} / {big[1]:,}.\n")
    old = pd.read_csv(RES / "t12-g.csv")
    old["when"] = old["when"].astype(str)
    vals = {}
    for g_ in ["e7", "e8", "e9", "e10"]:
        m = re.search(r"value ([-+0-9.e]+) for P1", (RES / "t12-endgames" / f"{g_}.txt").read_text(errors="replace"))
        vals[g_] = float(m.group(1))
    m = re.search(r"'profile_value': ([-0-9.e]+)", (runs / "e2v2-composed-check.txt").read_text(errors="replace"))
    composed = float(m.group(1)) if m else np.nan
    out.append(f"Values for P1 at topic 12's strategies: " + ", ".join(f"{g_} {v:+.6f}" for g_, v in vals.items())
               + f"; their mean {np.mean(list(vals.values())):+.6f}; e2v2's composed strategy (pokesim's e2v2-composed-check.txt) {composed:+.6f}.\n")
    out.append("G for e2v2 = the mean over e7-e10 (G over the range). e7 and e9 from topic 12 (exact or at NashConv 0 / 2e-14); "
               "e8 and e10 at topic 12's strategy and as the least over follow-up 1's strategies and mixtures:\n")
    out.append("| P | kind | D | e7 | e8 (t12) | e8 (min) | e9 | e10 (t12) | e10 (min) | e2v2 at t12 | e2v2, min proxy |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for p in (1, 2):
        for kind in ("team", "current", "all"):
            for w in ("0", "1", "2"):
                get = lambda g_: old[(old.game == g_) & (old.player == p) & (old.shown == kind) & (old["when"] == w)].G_range.squeeze()
                mn = lambda g_: summ[(summ.game == g_) & (summ.player == p) & (summ.shown == kind) & (summ["when"] == w)].min_all.squeeze()
                at = np.mean([get("e7"), get("e8"), get("e9"), get("e10")])
                proxy = np.mean([get("e7"), mn("e8"), get("e9"), mn("e10")])
                rows.append({"player": p, "kind": kind, "when": w, "e7": get("e7"), "e8_t12": get("e8"), "e8_min": mn("e8"), "e9": get("e9"),
                             "e10_t12": get("e10"), "e10_min": mn("e10"), "e2v2_t12": at, "e2v2_min": proxy})
                out.append(f"| {p} | {kind} | {w} | {fmt(get('e7'))} | {fmt(get('e8'))} | {fmt(mn('e8'))} | {fmt(get('e9'))} | {fmt(get('e10'))} | "
                           f"{fmt(mn('e10'))} | {fmt(at)} | {fmt(proxy)} |")
    return pd.DataFrame(rows), out


def main():
    facts = pd.DataFrame([strategy_facts(g_, l) for g_ in GAMES for l in labels_for(g_)])
    write(facts, "f12-strategies.csv")
    g = g_frame()
    write(g, "f12-g.csv")
    summ, lines1 = follow_up_1(g, facts)
    write(summ, "f12-g-summary.csv")
    _, lines2 = p2_ratios(g)
    cache = {(game, label): infosets(game, label) for game in GAMES for label in labels_for(game)
             if (DATA / "reveal" / f"{game}-{label}-reveal.infosets.csv").exists()}
    p4d, lines4 = p4(cache)
    write(p4d, "f12-p4.csv")
    lines3 = []
    if (DATA / "keys" / "e10-plain.csv").exists():
        p3d, lines3 = p3(cache)
        keep = ["label", "infoset", "player", "actions", "key", "kind", "e16_cf_reach", "e16_own_reach", "e16_immediate", "depth", "reach", "own_reach",
                "cf_reach", "team_worlds", "evpi_team", "evpi_current", "evpi_all", "pct_team", "pct_current", "pct_all"]
        write(p3d[keep], "f12-e10-drift.csv")
    # slim per-infoset extracts for git: the root infosets and every decision at depth 0, per strategy
    roots = pd.concat([d[d.depth == 0].assign(game=k[0], label=k[1]) for k, d in cache.items()], ignore_index=True)
    write(roots, "f12-depth0-infosets.csv")
    dv = pd.read_csv(RES / "f05-endgames-dv.csv").iloc[0]
    cell = summ[(summ.game == "e10") & (summ.player == 1) & (summ.shown == "team") & (summ["when"] == "0")].iloc[0]
    lines3 += ["\n## Follow-up 3 (answered by topic 05's follow-up): Δv against G\n",
               f"Δv for P1 (results/f05-endgames-dv.csv, column dv_range) = {dv.dv_range:.5f} of the range. "
               f"G(team, 0) for e10's P1: topic 12's {cell.t12:.4f}, least over the base strategies {cell.min_base:.4f}, least over all "
               f"strategies and mixtures {cell.min_all:.4f} ({cell.argmin_all}). Δv/G = {dv.dv_range / cell.t12:.3f} at topic 12's strategy, "
               f"{dv.dv_range / cell.min_base:.3f} against the base strategies' least, {dv.dv_range / cell.min_all:.3f} against the G_min proxy.\n"]
    e2d, lines5 = e2v2(summ)
    write(e2d, "f12-e2v2.csv")
    head = ["# Topic 12's follow-ups: tables", "", "Written by `analysis/f12_endgames.py` from `results/f12-endgames/` "
            "(see `experiments/f12_endgames.py`). G and EVPI over the payoff range (2).", ""]
    text = "\n".join(head + lines1 + lines2 + lines4 + lines3 + lines5) + "\n"
    old = (RES / "f12-tables.md").read_text(encoding="utf-8") if (RES / "f12-tables.md").exists() else ""
    marker = "\n## Follow-up 2"
    tail = old[old.index(marker):] if marker in old else ""
    (RES / "f12-tables.md").write_text(text + tail, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "root":
        load("f12_root", ROOT / "analysis" / "f12_root.py").main()
    else:
        main()
