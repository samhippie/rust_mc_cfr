"""Topic 12: where hidden information matters in pokesim's endgames (tables)

    python analysis/t12_endgames.py

Reads experiments/t12_endgames.py's output in results/t12-endgames/ (GAME.txt,
GAME-reveal.csv, GAME-reveal.infosets.csv) and E16's drift records of e10
(results/e16-e10/drift-P25*.csv[.gz]), and writes results/t12-tables.md and
results/t12-g.csv (G by game, player, kind and depth, with the NashConv of the strategy).
Gzips the CSVs it reads and writes (a .csv.gz copy is kept for git).

Definitions (topic 04): G = the player's best response with the revelation minus its plain
best response, at the solver's best strategy; values are over the payoff range (2: payoffs
are in [-1, 1]). G at a strategy of NashConv e is not G at an exact equilibrium; values under
e are read as zero within the solver's tolerance (a heuristic, not a bound).

Per infoset: reach = own reach x chance's and the opponent's (cf) reach; entropies in nats;
effective worlds = exp(entropy); local EVPI as topic 01 defines it (game units, divided by
the range here). Only infosets with two or more actions count as decisions.
"""

import gzip
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DIR = Path(os.environ.get("T12_DIR", RES / "t12-endgames"))
GAMES = ["e2", "e7", "e8", "e9", "e10"]
KINDS = ["team", "chance", "current", "team+current", "chance+past", "all"]
RANGE = 2.0


def read_csv(path):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    gz = Path(str(path) + ".gz")
    return pd.read_csv(gz) if gz.exists() else None


def gzip_copy(path):
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)


def log_facts(game):
    text = (DIR / f"{game}.txt").read_text(errors="replace")
    out = {"game": game}
    m = re.search(r"tree of (\d+) nodes and (\d+) infosets", text)
    out["nodes"], out["infosets"] = (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"(\d+) team pairs, hidden", text)
    out["team_pairs"] = int(m.group(1)) if m else 1
    m = re.search(r"reveal: at a strategy of NashConv ([-0-9.e+]+) \(value ([-+0-9.e]+)", text)
    out["nash_conv"], out["value"] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    rows = [l for l in text.splitlines() if re.match(r"^\d+, \d+, \d+, ", l)]
    if rows:
        last = rows[-1].split(", ")
        out["work"], out["iterations"], out["restarts"], out["train_s"] = int(last[0]), int(last[1]), int(last[2]), float(last[3])
    m = re.search(r"peak memory: (\d+) MB working set, (\d+) MB private", text)
    out["peak_private_mb"] = int(m.group(2)) if m else np.nan
    m = re.search(r"\((\d+) of (\d+) infosets reached by both", text)
    out["reached_both"] = int(m.group(1)) if m else np.nan
    return out


def when_order(w):
    w = str(w)
    return (1, int(w[1:])) if w.startswith("e") else (0, int(w))


def fmt(x, digits=2):
    if pd.isna(x):
        return ""
    if x == 0:
        return "0"
    if abs(x) < 1e-12:
        return f"{x:.0e}"
    return f"{x:.{digits}e}" if abs(x) < 1e-2 or abs(x) >= 1e3 else f"{x:.{digits + 1}f}"


def g_tables(games, facts):
    frames = []
    for game in games:
        d = read_csv(DIR / f"{game}-reveal.csv")
        if d is None:
            continue
        d.insert(0, "game", game)
        frames.append(d)
    g = pd.concat(frames, ignore_index=True)
    g["when"] = g["when"].astype(str)
    g.to_csv(RES / "t12-g.csv", index=False)
    gzip_copy(RES / "t12-g.csv")
    lines = []
    for game in games:
        f = facts[game]
        sub = g[g.game == game]
        if sub.empty:
            continue
        lines.append(f"\n**{game}** ({f['nodes']:,} nodes, {f['infosets']:,} infosets, {f['team_pairs']} team pairs; "
                     f"strategy NashConv {f['nash_conv']:.2e} after {f.get('work', '?')} work; value {f['value']:+.4f} for P1). "
                     f"G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):\n")
        for p in [1, 2]:
            s = sub[sub.player == p]
            whens = sorted(s["when"].unique(), key=when_order)
            lines.append(f"| P{p} | " + " | ".join(whens) + " |")
            lines.append("|---|" + "---|" * len(whens))
            for kind in KINDS:
                k = s[s.shown == kind].set_index("when")
                lines.append(f"| {kind} | " + " | ".join(fmt(k.G_range.get(w, np.nan)) for w in whens) + " |")
            lines.append("")
    return g, lines


def p1_p2(g, facts, games):
    out = []
    out.append("\n### P1 and P2: G for the team against G for the current move\n")
    out.append("G over the range at the root (After 0) and after one and two own decisions; ratio = G(current) / G(team); "
               "values under the strategy's NashConv / range are marked (·) as within solver tolerance.\n")
    out.append("| Game | P | team 0 | team 1 | team 2 | chance 0 | current 0 | current 1 | current 2 | all 0 | ratio 0 | ratio 1 | ratio 2 | min ratio over D (G(team) above tolerance) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for game in games:
        tol = facts[game]["nash_conv"] / RANGE
        for p in [1, 2]:
            s = g[(g.game == game) & (g.player == p)]
            if s.empty:
                continue
            get = lambda kind, w: s[(s.shown == kind) & (s["when"] == str(w))].G_range.squeeze() if not s[(s.shown == kind) & (s["when"] == str(w))].empty else np.nan
            mark = lambda x: ("" if pd.isna(x) else fmt(x) + (" (·)" if x < tol else ""))
            depths = sorted(int(w) for w in s["when"].unique() if not str(w).startswith("e"))
            ratios = []
            for d in depths:
                t, c = get("team", d), get("current", d)
                if t > tol:
                    ratios.append(c / t)
            row = {"game": game, "player": p, "tol": tol}
            for kind in ["team", "chance", "current", "all", "team+current"]:
                for d in depths:
                    row[f"{kind}_{d}"] = get(kind, d)
            row["min_ratio"] = min(ratios) if ratios else np.nan
            rows.append(row)
            r = lambda d: (get("current", d) / get("team", d)) if get("team", d) > tol else np.nan
            out.append(f"| {game} | {p} | {mark(get('team', 0))} | {mark(get('team', 1))} | {mark(get('team', 2))} | {mark(get('chance', 0))} | "
                       f"{mark(get('current', 0))} | {mark(get('current', 1))} | {mark(get('current', 2))} | {mark(get('all', 0))} | "
                       f"{fmt(r(0))} | {fmt(r(1))} | {fmt(r(2))} | {fmt(row['min_ratio'])} |")
    return pd.DataFrame(rows), out


def infoset_tables(games):
    out = ["\n### Per infoset: belief entropy and local values of information (P4, EVPI)\n"]
    out.append("Decisions (two or more actions) reached by both players at the strategy, weighted by reach (own x chance's and "
               "the opponent's). Effective worlds = exp(entropy). `team` worlds are team pairs, `chance` worlds the full hidden "
               "chance state, `histories` every history in the infoset (for P2 these include P1's choice this turn). "
               "EVPI is per unit of the infoset's cf reach, over the range; 'mass' is the reach-weighted sum.\n")
    out.append("| Game | P | decisions | share of reach with < 2 team worlds | mean team worlds | share < 2 chance worlds | mean chance worlds | mean history worlds | "
               "EVPI mass: team | chance | current | all | top 10% of decisions hold (current) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = []
    by_depth = []
    for game in games:
        d = read_csv(DIR / f"{game}-reveal.infosets.csv")
        if d is None:
            continue
        d = d[d.actions >= 2].copy()
        d["reach"] = d.own_reach * d.cf_reach
        for kind in ["team", "chance", "current", "all"]:
            d[f"evpi_{kind}"] /= RANGE
        for p in [1, 2, 0]:
            s = d if p == 0 else d[d.player == p]
            if s.empty:
                continue
            w = s.reach / s.reach.sum()
            team_worlds = np.exp(s.entropy_team)
            chance_worlds = np.exp(s.entropy_chance)
            hist_worlds = np.exp(s.entropy_histories)
            # reach-weighted EVPI mass: reach x EVPI (EVPI is per unit of cf reach)
            mass = {k: float((s.reach * s[f"evpi_{k}"]).sum()) for k in ["team", "chance", "current", "all"]}
            v = (s.reach * s.evpi_current).sort_values(ascending=False).values
            top = v[: max(1, int(np.ceil(0.1 * len(v))))].sum() / max(v.sum(), 1e-300)
            row = dict(game=game, player=p if p else "both", decisions=len(s),
                       share_team_lt2=float(w[team_worlds < 2 - 1e-9].sum()), mean_team_worlds=float((w * team_worlds).sum()),
                       share_chance_lt2=float(w[chance_worlds < 2 - 1e-9].sum()), mean_chance_worlds=float((w * chance_worlds).sum()),
                       mean_hist_worlds=float((w * hist_worlds).sum()), top10_current=top, **{f"mass_{k}": v_ for k, v_ in mass.items()})
            summary.append(row)
            out.append(f"| {game} | {row['player']} | {len(s):,} | {row['share_team_lt2']:.3f} | {row['mean_team_worlds']:.2f} | {row['share_chance_lt2']:.3f} | "
                       f"{row['mean_chance_worlds']:.2f} | {row['mean_hist_worlds']:.2f} | {fmt(mass['team'])} | {fmt(mass['chance'])} | {fmt(mass['current'])} | {fmt(mass['all'])} | {top:.2f} |")
            if p:
                for dep, t in s.groupby("depth"):
                    wt = t.reach / t.reach.sum()
                    by_depth.append(dict(game=game, player=p, depth=dep, decisions=len(t), reach=t.reach.sum(),
                                         team_worlds=float((wt * np.exp(t.entropy_team)).sum()),
                                         evpi_team=float((wt * t.evpi_team).sum()), evpi_chance=float((wt * t.evpi_chance).sum()),
                                         evpi_current=float((wt * t.evpi_current).sum()), evpi_all=float((wt * t.evpi_all).sum())))
    out.append("\nBy own decision depth (reach-weighted means over the decisions at that depth; EVPI over the range):\n")
    out.append("| Game | P | depth | decisions | summed reach | team worlds | EVPI team | EVPI chance | EVPI current | EVPI all |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in by_depth:
        out.append(f"| {r['game']} | {r['player']} | {r['depth']} | {r['decisions']:,} | {r['reach']:.3f} | {r['team_worlds']:.2f} | {fmt(r['evpi_team'])} | "
                   f"{fmt(r['evpi_chance'])} | {fmt(r['evpi_current'])} | {fmt(r['evpi_all'])} |")
    return pd.DataFrame(summary), pd.DataFrame(by_depth), out


def e16_classes():
    """E16's drifting infosets of e10 (PDCFR+ at a quarter of the prediction, from 1,100), each
    classed from its record: a crawler moves straight and steadily (two-iteration means: cosine
    between consecutive quarters' moves above 0.9 at every step, each quarter's move at least
    0.8 of the one before, the last quarter's L1 above 1e-3) where its own play reaches it
    (above 1e-3), the shrink check's test; a cycler swings with period two (mean one-step L1
    of the iterate above 1e-3) while its two-iteration means move less than a tenth as far
    over the last quarter as the iterate does in one step; the rest are other drifters."""
    t = read_csv(RES / "e16-e10" / "drift-P25.csv")
    info = read_csv(RES / "e16-e10" / "drift-P25.infosets.csv")
    if t is None or info is None:
        return None
    x = t.drop(columns="step").to_numpy()
    mid = 0.5 * (x[1:] + x[:-1])
    n = len(mid) - 1
    owner = np.array([int(c.split(":")[0]) for c in t.columns[1:]])
    marks = [round(n * q / 4) for q in range(5)]
    rows = []
    for _, r in info.iterrows():
        c = np.flatnonzero(owner == r.infoset)
        moves = [mid[b, c] - mid[a, c] for a, b in zip(marks, marks[1:])]
        lengths = [np.abs(m).sum() for m in moves]
        cos = [float(m1 @ m2 / max(np.linalg.norm(m1) * np.linalg.norm(m2), 1e-300)) for m1, m2 in zip(moves, moves[1:])]
        ratio = [l2 / max(l1, 1e-300) for l1, l2 in zip(lengths, lengths[1:])]
        step = np.abs(np.diff(x[:, c], axis=0)).sum(axis=1).mean()
        crawler = min(cos) > 0.9 and min(ratio) >= 0.8 and lengths[-1] > 1e-3 and r.own_reach > 1e-3
        cycler = (not crawler) and step > 1e-3 and lengths[-1] < 0.1 * step
        rows.append(dict(infoset=int(r.infoset), player=int(r.player), actions=int(r.actions), e16_cf_reach=r.cf_reach, e16_own_reach=r.own_reach,
                         e16_immediate=r.immediate, last_quarter=lengths[-1], step=step, cos_min=min(cos),
                         kind="crawler" if crawler else "cycler" if cycler else "other"))
    return pd.DataFrame(rows)


def p3(games):
    out = ["\n### P3: e10's crawlers and cyclers (E16) against local relevance\n"]
    cls = e16_classes()
    d = read_csv(DIR / "e10-reveal.infosets.csv")
    if cls is None or d is None:
        out.append("(missing data)")
        return None, out
    d = d.copy()
    for kind in ["team", "chance", "current", "all"]:
        d[f"evpi_{kind}"] /= RANGE
    d["reach"] = d.own_reach * d.cf_reach
    dec = d[d.actions >= 2]
    j = cls.merge(d, on="infoset", how="left", suffixes=("", "_t12"))
    bad = j[j.player_t12.notna() & ((j.player_t12 != j.player) | (j.actions_t12 != j.actions))]
    out.append(f"E16 recorded {len(cls)} drifting infosets (dense numbers, tree walked on 2 threads); classed: "
               + ", ".join(f"{k} {v}" for k, v in cls.kind.value_counts().items())
               + f". At this topic's strategy {int(j.player_t12.notna().sum())} of them are reached by both players; "
               f"player and action count disagree for {len(bad)} (0 means the numbering matches).\n")
    # percentile of each infoset's EVPI among the decisions of its player reached by both
    for kind in ["team", "current", "all"]:
        col = f"evpi_{kind}"
        pct = []
        for _, r in j.iterrows():
            if pd.isna(r.get(col)):
                pct.append(np.nan)
                continue
            pool = dec[dec.player == r.player][col].values
            pct.append(float((pool < r[col]).mean() + 0.5 * (pool == r[col]).mean()))
        j[f"pct_{kind}"] = pct
    out.append("Per class (median over the class's infosets reached by both; EVPI over the range; pct = percentile among the same player's reached decisions, ties split):\n")
    out.append("| Class | n | reached | EVPI team | EVPI current | EVPI all | pct team | pct current | team worlds | share with EVPI current > EVPI team |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for kind, s in list(j.groupby("kind")) + [("all 227", j)]:
        r = s[s.player_t12.notna()]
        out.append(f"| {kind} | {len(s)} | {len(r)} | {fmt(r.evpi_team.median())} | {fmt(r.evpi_current.median())} | {fmt(r.evpi_all.median())} | "
                   f"{r.pct_team.median():.2f} | {r.pct_current.median():.2f} | {np.exp(r.entropy_team).median():.2f} | {(r.evpi_current > r.evpi_team).mean():.2f} |")
    pool = dec
    w = pool.reach / pool.reach.sum()
    out.append(f"| (all decisions reached by both, reach-weighted means) | {len(pool):,} | | {fmt((w * pool.evpi_team).sum())} | {fmt((w * pool.evpi_current).sum())} | "
               f"{fmt((w * pool.evpi_all).sum())} | | | {(w * np.exp(pool.entropy_team)).sum():.2f} | {(w * (pool.evpi_current > pool.evpi_team)).sum():.2f} |")
    out.append("\nThe crawlers and cyclers one by one:\n")
    out.append("| infoset | P | class | E16 cf reach | E16 own reach | reach now | depth | team worlds | EVPI team | EVPI current | EVPI all | pct team | pct current |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in j[j.kind != "other"].sort_values(["kind", "e16_immediate"], ascending=[True, False]).iterrows():
        if pd.isna(r.player_t12):
            out.append(f"| {r.infoset} | {r.player} | {r.kind} | {fmt(r.e16_cf_reach)} | {fmt(r.e16_own_reach)} | not reached by both | | | | | | | |")
            continue
        out.append(f"| {r.infoset} | {r.player} | {r.kind} | {fmt(r.e16_cf_reach)} | {fmt(r.e16_own_reach)} | {fmt(r.reach)} | {int(r.depth)} | {np.exp(r.entropy_team):.2f} | "
                   f"{fmt(r.evpi_team)} | {fmt(r.evpi_current)} | {fmt(r.evpi_all)} | {r.pct_team:.2f} | {r.pct_current:.2f} |")
    j.to_csv(RES / "t12-e10-drift.csv", index=False)
    gzip_copy(RES / "t12-e10-drift.csv")
    return j, out


def main():
    games = [g for g in GAMES if (DIR / f"{g}.txt").exists() and (DIR / f"{g}-reveal.csv").exists()]
    facts = {g: log_facts(g) for g in games}
    lines = ["# Topic 12: where hidden information matters in pokesim's endgames", "",
             "Written by `analysis/t12_endgames.py` from `results/t12-endgames/` (see `experiments/t12_endgames.py`).", ""]
    lines.append("| Game | nodes | infosets | team pairs | work | iterations | restarts | train s | NashConv | value (P1) | peak private MB | infosets reached by both |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in games:
        f = facts[g]
        lines.append(f"| {g} | {f['nodes']:,} | {f['infosets']:,} | {f['team_pairs']} | {f.get('work', '')} | {f.get('iterations', '')} | {f.get('restarts', '')} | "
                     f"{f.get('train_s', '')} | {f['nash_conv']:.2e} | {f['value']:+.6f} | {f['peak_private_mb']} | {f['reached_both']} |")
    g, gl = g_tables(games, facts)
    lines.append("\n### G by depth\n")
    lines += gl
    _, pl = p1_p2(g, facts, games)
    lines += pl
    _, _, il = infoset_tables(games)
    lines += il
    if "e10" in games:
        _, p3l = p3(games)
        lines += p3l
    for g_ in games:
        for name in [f"{g_}-reveal.csv", f"{g_}-reveal.infosets.csv"]:
            gzip_copy(DIR / name)
    (RES / "t12-tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
