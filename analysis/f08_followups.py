"""Topic 08's follow-ups: results/f08-tables.md

    python analysis/f08_followups.py

Reads experiments/f08_noise.py's results/f08-corpus.csv, f08-infosets.csv, f08-probe.csv and
f08-features.csv, experiments/f08_endgame.py's results/f08-endgame.csv and
f08-endgame-infosets.csv.gz, topic 08's results/t08-games.csv(.gz), E4's results/e4-targets.csv,
E6's results/e6-ladder.csv(.gz) (as analysis/e6.py scores it), and the 136 LP games' sharpness
and E9 outcome as analysis/t02_sharpness.py `load` takes them. Sets: E4's 192 mixed games,
split into half A and half B by analysis/e10.py `halves` (as analysis/t07_coupling.py does);
the 136 LP games with E9's split restricted to them (t02_sharpness). Gzips the CSVs.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t02_sharpness = module("t02_analysis", ROOT / "analysis" / "t02_sharpness.py")
PACKED = ["f08-corpus.csv", "f08-infosets.csv", "f08-probe.csv", "f08-probe-window.csv", "f08-features.csv", "f08-endgame.csv"]
KINDS = ("chance", "opp", "own")
RNG_SEED = 8  # bootstrap
BOOT = 2000
PAIRS = [("cfr os:0.6", "cfr es", "none"), ("cfr os:0.6/predict", "cfr es/predict", "oracle"),
         ("dcfr os:0.6/predict @1000", "dcfr es/predict @1000", "oracle"),
         ("dcfr:2:0.5:1 os:0.6/predict @1000", "dcfr:2:0.5:1 es/predict @1000", "oracle"),
         ("linear os:0.6/predict", "linear es/predict", "oracle"), ("plus os:0.6/predict", "plus es/predict", "oracle")]
DICE5, DICE6 = "liars-dice:sides=5:dice=1-1:wild=1", "liars-dice:sides=6:dice=1-1:wild=1"
LEDUC6, LEDUC8 = "leduc:ranks=6", "leduc:ranks=8"
GOOF4 = "goofspiel:4:order=random:info=bids:payoff=points"
FU1_GAMES = [DICE5, DICE6, LEDUC6, LEDUC8, GOOF4]


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spear(a, b, idx=None):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    if idx is not None:
        a, b = a.reindex(idx), b.reindex(idx)
    ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    return a[ok].rank().corr(b[ok].rank()), int(ok.sum())


def boot_spear(a, b, idx, reps=BOOT, seed=RNG_SEED):
    """5% and 95% of Spearman over bootstrap resamples of the games"""
    a, b = pd.Series(a, dtype=float).reindex(idx).values, pd.Series(b, dtype=float).reindex(idx).values
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        k = rng.integers(0, len(a), len(a))
        x, y = pd.Series(a[k]).rank(), pd.Series(b[k]).rank()
        if x.std() > 0 and y.std() > 0:
            out.append(x.corr(y))
    return np.percentile(out, [5, 95])


def mixed_games():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").degenerate.first()
    return sorted(d[~d.astype(bool)].index)


# ---------------------------------------------------------------- checks


def section_checks(out):
    c = pd.read_csv(source("f08-corpus.csv"))
    g = pd.read_csv(source("t08-games.csv"))
    m = c.merge(g, on=["game", "profile"], suffixes=("", "_t08"))
    worst = max(float((abs(m[k] - m[k + "_t08"]) / abs(m[k + "_t08"]).clip(lower=1e-300)).max()) for k in ("signal", "var_os", "var_oracle", "var_es"))
    inf = pd.read_csv(source("f08-infosets.csv"))
    p = pd.read_csv(source("f08-probe.csv"))
    p["exact"] = np.where(p.estimator == "es", p.exact_es, p.exact_es_oracle)
    r = p.variance / p.exact
    out += ["## 0. Checks", "",
            f"- The per-slot reimplementation (experiments/f08_noise.py `slot_parts`) against topic 08's totals on the same "
            f"profiles: largest relative difference {c.check.max():.1e} (signal, no-baseline and oracle variance). The corpus "
            f"rerun against topic 08's recorded t08-games.csv: largest relative difference {worst:.1e} over {len(m)} game x "
            "profile rows (the profiles are recomputed; same code).",
            f"- Per-infoset sums against the totals on E6's ladder (signal, no baseline, oracle, model): largest relative "
            f"difference {inf.check.max():.1e}.",
            "- External sampling with the oracle baseline: `lab probe --est es/predict --warm 0 --samples 1000000` (uniform "
            "play held, the predictive baseline learning from zero) over the exact ES oracle variance: "
            + ", ".join(f"`{x.game}` {x.variance / x.exact:.4f}" for x in p[p.estimator == "es/predict"].itertuples())
            + "; without a baseline (`--est es`) over the exact no-baseline variance: "
            + ", ".join(f"`{x.game}` {x.variance / x.exact:.4f}" for x in p[p.estimator == "es"].itertuples())
            + f" (all within {abs(r - 1).max():.4f} of 1).", ""]


# ---------------------------------------------------------------- follow-up 1


def e6_predict_ratio():
    """log10 of /predict's NashConv over the default's per E6 game (analysis/e6.py's table)"""
    e5x = module("e5_experiment", ROOT / "experiments" / "e5.py")
    sys.modules.setdefault("e5", e5x)
    e6x = module("e6_experiment", ROOT / "experiments" / "e6.py")
    games = e6x.games()
    s = e5x.scores(source("e6-ladder.csv"), e6x.CANDIDATES, games)
    p = s.pivot_table(index="game", columns="name", values="score")
    d = p.sub(p["default"], axis=0)
    return d["predict"][p["default"] >= -12]


def fu1_metrics(d, var, thresholds=(100, 300, 1000, 3000, 10000)):
    rows = {}
    for (game, prof), x in d.groupby(["game", "profile"]):
        r = (x[var] / x.signal).values
        s = x.signal.values
        tot = s.sum()
        o = np.argsort(r)
        cw = np.cumsum(s[o]) / tot
        row = {f"share>{t}": s[r > t].sum() / tot for t in thresholds}
        row["wmedian"] = r[o][np.searchsorted(cw, 0.5)]
        row["w90"] = r[o][np.searchsorted(cw, 0.9)]
        row["total"] = x[var].sum() / tot
        row["infosets"] = len(x)
        # how concentrated the signal is: effective number of infosets carrying it
        row["eff_signal_infosets"] = tot ** 2 / (s ** 2).sum()
        rows[(game, prof)] = row
    return pd.DataFrame(rows).T


def section_fu1(out):
    d = pd.read_csv(source("f08-infosets.csv"))
    m_or = fu1_metrics(d, "var_oracle")
    m_mod = fu1_metrics(d, "var_model")
    m_os = fu1_metrics(d, "var_os")
    pr = e6_predict_ratio()
    out += ["## 1. Follow-up 1: per-infoset noise on the dice against Leduc", "",
            "Per infoset I: ratio = (outcome sampling's per-traversal variance, summed over I's actions) / (sum over I's "
            "actions of the exact counterfactual regret squared), epsilon 0.6, as `lab probe` sums them over the whole game. "
            "Share = the part of the game's total signal (both players) at infosets whose ratio is above the threshold. "
            "Primary: the oracle baseline at `cfr100_cur` (CFR's current iterate after 100 iterations), share above 1,000.", "",
            "| Game | E6: `/predict` over default | Profile | Oracle: share > 1,000 | Oracle: signal-weighted median ratio | "
            "Oracle: total ratio | Model: share > 1,000 | No baseline: share > 1,000 | Infosets | Effective infosets carrying the signal |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for game in FU1_GAMES:
        for prof in ("cfr100_cur", "cfr100", "uniform"):
            a, b, c = m_or.loc[(game, prof)], m_mod.loc[(game, prof)], m_os.loc[(game, prof)]
            out.append(f"| `{game}` | {10 ** pr.get(game, np.nan):.2f} | {prof} | **{a['share>1000']:.3f}** | {a.wmedian:.0f} | {a.total:.0f} | "
                       f"{b['share>1000']:.3f} | {c['share>1000']:.3f} | {int(a.infosets)} | {a.eff_signal_infosets:.0f} |")
    out += ["", "**Thresholds** (oracle baseline, `cfr100_cur`; share of signal above each ratio)", "",
            "| Game | > 100 | > 300 | > 1,000 | > 3,000 | > 10,000 |", "|---|---|---|---|---|---|"]
    for game in FU1_GAMES:
        a = m_or.loc[(game, "cfr100_cur")]
        out.append(f"| `{game}` | " + " | ".join(f"{a[f'share>{t}']:.3f}" for t in (100, 300, 1000, 3000, 10000)) + " |")
    ratio_dice = min(m_or.loc[(DICE5, "cfr100_cur"), "share>1000"], m_or.loc[(DICE6, "cfr100_cur"), "share>1000"]) / m_or.loc[(LEDUC8, "cfr100_cur"), "share>1000"]
    out += ["", f"Deciding number: the smaller dice share over Leduc-8's (oracle, `cfr100_cur`, > 1,000) = {ratio_dice:.2f} "
            "(the prediction needs at least 2).", ""]
    # across E6's 12 mixed ladder games
    mixed = pr.index
    lines = ["**Across E6's 12 mixed ladder games** (Spearman with E6's log `/predict` over default; n = 12, descriptive): "]
    cells = []
    for name, m in (("oracle", m_or), ("model", m_mod), ("no baseline", m_os)):
        for prof in ("cfr100_cur", "cfr100"):
            x = m.xs(prof, level=1)
            cells.append(f"{name} at {prof}: share > 1,000 {spear(x['share>1000'], pr, mixed)[0]:+.2f}, total ratio "
                         f"{spear(x.total, pr, mixed)[0]:+.2f}")
    x = m_or.xs("cfr100_cur", level=1)
    cells.append(f"effective infosets carrying the signal {spear(x.eff_signal_infosets, pr, mixed)[0]:+.2f}, infosets "
                 f"{spear(x.infosets, pr, mixed)[0]:+.2f}")
    out += [lines[0] + "; ".join(cells) + ".", ""]
    # exploratory, after seeing the above: the probe against the static-profile model
    mine = pd.read_csv(source("t08-probe.csv"))
    e8p = pd.read_csv(RESULTS / "e8-probe.csv")
    ladder = e8p.game.unique().tolist()
    pz = pd.concat([e8p, mine[(mine.estimator == "os:0.6/predict") & (mine.warm == 10_000)]])
    pz = pz[pz.game.isin(ladder)].assign(ratio=lambda z: z.variance / z.signal)
    pt = pz.pivot_table(index="game", columns="seed", values="ratio")
    med = pt.median(axis=1)
    g = pd.read_csv(source("t08-games.csv"))
    cur = g[g.profile == "cfr100_cur"].set_index("game")
    c100 = g[g.profile == "cfr100"].set_index("game")
    out += ["**Exploratory (looked at after the verdict): the probe against the static-profile model.** E8's probe ratio "
            "(os:0.6/predict after 10,000 traversals, median of 8 seeds: seed 1 from results/e8-probe.csv, seeds 2-8 from "
            "results/t08-probe.csv) over topic 08's modelled predictive baseline at a fixed profile (results/t08-games.csv). "
            "Above 1: the probe sees more noise than a baseline learning at a held profile would leave.", "",
            "| Game | E6: `/predict` over default | Probe, median of 8 | Model at cfr100_cur | Probe / model, cfr100_cur | Probe / model, cfr100 | Probe / oracle, cfr100_cur |",
            "|---|---|---|---|---|---|---|"]
    for game in pr.sort_values().index:
        mc = cur.var_model[game] / cur.signal[game]
        m1 = c100.var_model[game] / c100.signal[game]
        oc = cur.var_oracle[game] / cur.signal[game]
        out.append(f"| `{game}` | {10 ** pr[game]:.2f} | {med[game]:.0f} | {mc:.0f} | **{med[game] / mc:.2f}** | {med[game] / m1:.2f} | {med[game] / oc:.2f} |")
    pm = (med / (cur.var_model / cur.signal)).reindex(pr.index)
    out += ["", f"Spearman over the 12 with E6's log ratio: probe / model at cfr100_cur {spear(pm, pr)[0]:+.2f}; the probe's median "
            f"alone {spear(med.reindex(pr.index), pr)[0]:+.2f}.", ""]
    # the probe with longer windows (experiments/f08_noise.py window)
    w = pd.read_csv(source("f08-probe-window.csv")).assign(ratio=lambda z: z.variance / z.signal)
    w4 = w[w.samples == 10_000].merge(pz[["game", "seed", "variance", "signal"]], on=["game", "seed"], suffixes=("", "_old"))
    uni = g[g.profile == "uniform"].set_index("game")
    long = sorted(w[w.samples == 10_000_000].game.unique(), key=lambda z: pr.get(z, 0))
    piv = w.pivot_table(index=["game", "seed"], columns="samples", values="ratio")
    out += ["**Exploratory: the probe with longer windows** (experiments/f08_noise.py `window`; results/f08-probe-window.csv). "
            "E8's probe, seeds 1-8, with the held strategy the same (the seed sets the sampled CFR run; the exact signal "
            f"agrees across windows to {float((w.pivot_table(index=['game', 'seed'], columns='samples', values='signal').pipe(lambda z: z.max(axis=1) / z.min(axis=1))).max() - 1):.0e}) "
            f"and the 10,000 window reproducing the recorded probes (variance over the record: "
            f"{(w4.variance / w4.variance_old).min():.6f} to {(w4.variance / w4.variance_old).max():.6f}, {len(w4)} game-seeds). A longer window gives "
            "the predictive baseline time to settle at the held strategy, so the ratio falls toward the oracle ratio at the "
            "probe's own profile. Medians over the 8 seeds; the settling factor is per seed (10^4 window over 10^7), median "
            "and range.", "",
            "| Game | E6: `/predict` over default | 10^4 (E8) | 10^5 | 10^6 | 10^7 | 10^7: min-max over seeds | Settling, 10^4 / 10^7 | "
            "Oracle at cfr100_cur | 10^7 / oracle at cfr100_cur | Oracle at uniform |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for game in long:
        x = piv.loc[game]
        st = x[10_000] / x[10_000_000]
        oc = cur.var_oracle[game] / cur.signal[game]
        out.append(f"| `{game}` | {10 ** pr[game]:.2f} | " + " | ".join(f"{x[s].median():.0f}" for s in (10_000, 100_000, 1_000_000, 10_000_000))
                   + f" | {x[10_000_000].min():.0f}-{x[10_000_000].max():.0f} | {st.median():.2f} ({st.min():.2f}-{st.max():.2f}) | {oc:.0f} | "
                   f"**{x[10_000_000].median() / oc:.2f}** | {uni.var_oracle[game] / uni.signal[game]:.0f} |")
    out.append("")


# ---------------------------------------------------------------- follow-up 2


def section_fu2(out):
    c = pd.read_csv(source("f08-corpus.csv"))
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    rng = c.drop_duplicates("game").set_index("game")["range"]
    p = t.pivot_table(index="game", columns="config", values="nc_1e+08")
    # NashConv is already over the range here (E4); floor at 2e-15 (and 1e-15, alongside)
    mixed = mixed_games()
    A, B = e10.halves(mixed)
    floors_bind = {f: int((p.reindex(mixed) <= f).to_numpy().sum()) for f in (2e-15, 1e-15)}
    out += ["## 2. Follow-up 2: P3 re-posed on the 192 mixed games", "",
            "Outcome per matched configuration pair: log10 of E4's NashConv at 10^8 nodes (median of 5 seeds, relative to "
            "the range) of the outcome-sampling configuration over its external-sampling twin (same rule and batch). "
            f"Floors (2e-15 and 1e-15 of the range) bind on {floors_bind[2e-15]} and {floors_bind[1e-15]} of the mixed games' "
            "values. Predictor: log10 of the exact cost-adjusted variance ratio, (outcome sampling's variance x its nodes "
            "per traversal) / (external sampling's variance x its nodes per traversal), with the baseline variant that "
            "matches the pair: no baseline for `cfr os:0.6` vs `cfr es`, the oracle baseline (each scheme's) for the "
            "`/predict` pairs. Halves: E4's 192 mixed games split by analysis/e10.py `halves` "
            f"({len(A)} on A, {len(B)} on B). Nothing is chosen, so both halves are reported; the prediction is stated on B. "
            f"Bands: 5-95% over {BOOT} bootstrap resamples of the half's games.", ""]
    res = {}
    for prof in ("cfr100", "uniform", "cfr100_cur"):
        q = c[c.profile == prof].set_index("game")
        pred = {"none": np.log10(q.var_os * q.nodes_os / (q.var_es * q.nodes_es)),
                "oracle": np.log10(q.var_oracle * q.nodes_os / (q.var_es_oracle * q.nodes_es))}
        res[prof] = pred
    out += ["| Pair (OS vs ES twin) | Baseline variant | Profile | Spearman, B | band, B | Spearman, A | All 192 | "
            "Mismatched variant (no baseline), B |", "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for prof in ("cfr100", "uniform", "cfr100_cur"):
        per_b = []
        for a, b, v in PAIRS:
            y = np.log10(p[a] / p[b])
            sb, n = spear(res[prof][v], y, B)
            lo, hi = boot_spear(res[prof][v], y, B)
            per_b.append(sb)
            out.append(f"| `{a}` vs `{b}` | {v} | {prof} | {sb:+.2f} | {lo:+.2f} to {hi:+.2f} | {spear(res[prof][v], y, A)[0]:+.2f} | "
                       f"{spear(res[prof][v], y, mixed)[0]:+.2f} | {spear(res[prof]['none'], y, B)[0]:+.2f} |")
        # the mean over the six pairs, with a joint bootstrap over B's games
        Y = pd.concat([np.log10(p[a] / p[b]).rename(a) for a, b, _ in PAIRS], axis=1).reindex(B)
        X = pd.concat([res[prof][v].rename(a) for a, b, v in PAIRS], axis=1).reindex(B)
        rngb = np.random.default_rng(RNG_SEED)
        means = []
        for _ in range(BOOT):
            k = rngb.integers(0, len(B), len(B))
            xs, ys = X.iloc[k].reset_index(drop=True), Y.iloc[k].reset_index(drop=True)
            means.append(np.mean([xs[col].rank().corr(ys[col].rank()) for col in X.columns]))
        summary[prof] = (np.mean(per_b), *np.percentile(means, [5, 95]))
    out += ["", "**The mean over the six pairs, half B** (bootstrap over B's games, all pairs together):", ""]
    for prof, (mn, lo, hi) in summary.items():
        out.append(f"- {prof}: **{mn:+.2f}** (band {lo:+.2f} to {hi:+.2f})")
    # the five /predict pairs: matched against mismatched
    q = c[c.profile == "cfr100"].set_index("game")
    out += ["", "**Topic 08's comparison, redone:** the default pair (`dcfr:2:0.5:1 ... @1000`) on all 192, no-baseline cost "
            f"ratio {spear(res['cfr100']['none'], np.log10(p[PAIRS[3][0]] / p[PAIRS[3][1]]), mixed)[0]:+.2f} (topic 08's +0.31), "
            f"oracle cost ratio {spear(res['cfr100']['oracle'], np.log10(p[PAIRS[3][0]] / p[PAIRS[3][1]]), mixed)[0]:+.2f}.",
            f"**The oracle ratio alone** (variance, no node cost), cfr100, half B, mean over the five `/predict` pairs: "
            f"{np.mean([spear(np.log10(q.var_oracle / q.var_es_oracle), np.log10(p[a] / p[b]), B)[0] for a, b, v in PAIRS[1:]]):+.2f}; "
            f"nodes alone: {np.mean([spear(np.log10(q.nodes_os / q.nodes_es), np.log10(p[a] / p[b]), B)[0] for a, b, v in PAIRS[1:]]):+.2f}.", ""]
    return summary


# ---------------------------------------------------------------- follow-up 3


def base_family(name, fam):
    b = name.split("+")[0].split(":")[0]
    return {"signal": "signal", "kuhn": "classic", "leduc": "classic", "ocp": "classic", "goofspiel": "goofspiel",
            "duel": "duel", "liars-dice": "dice"}.get(b, b) if fam == "transformed" else fam


def section_fu3(out):
    s, A, B = t02_sharpness.load()
    lp = list(s.index)
    g = pd.read_csv(source("t08-games.csv"))
    info = pd.read_csv(RESULTS / "e4-targets.csv").drop_duplicates("game").set_index("game")[["family"]]
    fam = info.family.reindex(lp)
    out += ["## 3. Follow-up 3: luck against flatness within families", "",
            "The 136 LP games. Luck: topic 08's chance-only luck share (the on-policy payoff variance decided at chance "
            "nodes), at CFR's 100-iteration average (primary), the LP's vertex (`star`) and uniform play. Flatness: log10 "
            "of analysis/sharpness.py's sharpness (negative correlation = more luck, flatter). Spearman within each family; "
            f"bands 5-95% over {BOOT} bootstrap resamples of the family's games; halves are E9's split restricted to the 136.", "",
            "| Family | Games | Luck at cfr100: min / median / max | Spearman, cfr100 | band | Half A | Half B | star | uniform |",
            "|---|---|---|---|---|---|---|---|---|"]
    luck = {prof: g[g.profile == prof].set_index("game").luck_chance.reindex(lp) for prof in ("cfr100", "star", "uniform")}
    res = {}
    for f in ["signal", "transformed", "duel", "classic", "matrix", "dice", "all 136"]:
        idx = lp if f == "all 136" else [x for x in lp if fam[x] == f]
        x = luck["cfr100"].reindex(idx)
        r, n = spear(x, s.log_sharp, idx)
        band = boot_spear(x, s.log_sharp, idx) if n > 3 and x.nunique() > 2 else (np.nan, np.nan)
        res[f] = (r, n, band)
        ia, ib = [y for y in idx if y in set(A)], [y for y in idx if y in set(B)]
        out.append(f"| {f} | {n} | {x.min():.2f} / {x.median():.2f} / {x.max():.2f} | **{r:+.2f}** | {band[0]:+.2f} to {band[1]:+.2f} | "
                   f"{spear(x, s.log_sharp, ia)[0]:+.2f} ({len(ia)}) | {spear(x, s.log_sharp, ib)[0]:+.2f} ({len(ib)}) | "
                   f"{spear(luck['star'], s.log_sharp, idx)[0]:+.2f} | {spear(luck['uniform'], s.log_sharp, idx)[0]:+.2f} |")
    # transformed games by the family of the game they transform
    bf = pd.Series({x: base_family(x, fam[x]) for x in lp})
    out += ["", "**Transformed games by the family of the base game**, and each base family with its transforms added "
            "(cfr100):", "", "| Base family | Transformed games | Spearman (transformed only) | Base family + its transforms | Spearman |",
            "|---|---|---|---|---|"]
    for b in ["signal", "classic", "goofspiel", "duel"]:
        tr = [x for x in lp if fam[x] == "transformed" and bf[x] == b]
        both = [x for x in lp if bf[x] == b]
        out.append(f"| {b} | {len(tr)} | {spear(luck['cfr100'], s.log_sharp, tr)[0]:+.2f} | {len(both)} | "
                   f"{spear(luck['cfr100'], s.log_sharp, both)[0]:+.2f} |")
    # pooled within families: ranks with family indicators removed by least squares
    d = pd.DataFrame({"luck": luck["cfr100"], "sharp": s.log_sharp, "fam": fam, "size": np.log10(s.sequences_p1 + s.sequences_p2),
                      "avg": s.avg}).dropna()
    R = d[["luck", "sharp", "size", "avg"]].rank()
    D = pd.get_dummies(d.fam).astype(float).values

    def resid(y, C):
        beta, *_ = np.linalg.lstsq(C, y, rcond=None)
        return y - C @ beta

    C = np.column_stack([np.ones(len(d)), D[:, 1:]])
    pooled = np.corrcoef(resid(R.luck.values, C), resid(R.sharp.values, C))[0, 1]
    C2 = np.column_stack([C, R["size"].values])
    pooled2 = np.corrcoef(resid(R.luck.values, C2), resid(R.sharp.values, C2))[0, 1]
    # P4's partial (luck against the outcome given size and sharpness) with family indicators added
    C3 = np.column_stack([C, R["size"].values, R.sharp.values])
    p4fam = np.corrcoef(resid(R.luck.values, C3), resid(R.avg.values, C3))[0, 1]
    out += ["", f"**Pooled within families** (ranks over the 136, family indicators removed from both by least squares): "
            f"{pooled:+.2f}; with log sequences removed too: {pooled2:+.2f}. Between families only (family medians, "
            f"{d.fam.nunique()} families): {spear(d.groupby('fam').luck.median(), d.groupby('fam').sharp.median())[0]:+.2f}. "
            f"P4's partial (luck against E9's `pdcfr+` outcome given size and sharpness) with family indicators added, all "
            f"136: {p4fam:+.2f} (topic 08: -0.08 without them).", ""]
    return res


# ---------------------------------------------------------------- follow-up 4


def section_fu4(out):
    path = RESULTS / "f08-endgame.csv"
    if not path.exists():
        out += ["## 4. Follow-up 4: not run", ""]
        return None
    e = pd.read_csv(path)
    out += ["## 4. Follow-up 4: the learner's target noise on pokesim's endgames", "",
            "experiments/f08_endgame.py. The learner's estimator, per episode: X(I, k) = 1[I visited] (1[a = k] - pi_k)(G - b), "
            "on-policy (see the script's docstring). Shares of its variance summed over every slot of both players. "
            "`above` = which history of I is visited (if any), by the kind of node that decides it; `at` = the action "
            "sampled at I; `below` = the return given the history and action, by kind. Baselines: none, a perfect infoset "
            "critic V(I), a perfect history critic v(h). An all-actions oracle (b = q(h, a)) leaves only `above`.", ""]
    rows = []
    for x in e.itertuples():
        below = sum(getattr(x, f"pg_below_{k}") for k in KINDS)
        tot = {b: x.pg_above + getattr(x, f"pg_at_{b}") + below for b in ("none", "infoset", "history")}
        rows.append((x, below, tot))
    out += ["| Game | Profile | NashConv / range | Value (P1) | Variance, no baseline | at: own (none) | above: chance | above: opp | "
            "above: own | below: chance | below: opp | below: own | Infoset critic: total / none | at share | History critic: total / none | at share | All-actions oracle / none |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x, below, tot in rows:
        T = tot["none"]
        if T <= 0:
            out.append(f"| {x.game} | {x.profile} | {x.nash_conv:.2e} | {x.value:+.3f} | 0 (every infoset pure: the score is 0) |" + " – |" * 12)
            continue
        out.append(f"| {x.game} | {x.profile} | {x.nash_conv:.2e} | {x.value:+.3f} | {T:.4g} | **{x.pg_at_none / T:.3f}** | "
                   + " | ".join(f"{getattr(x, f'pg_above_{k}') / T:.3f}" for k in KINDS) + " | "
                   + " | ".join(f"{getattr(x, f'pg_below_{k}') / T:.3f}" for k in KINDS) + " | "
                   f"{tot['infoset'] / T:.3f} | {x.pg_at_infoset / tot['infoset']:.3f} | {tot['history'] / T:.3f} | "
                   f"{x.pg_at_history / tot['history']:.3f} | {x.pg_above / T:.3f} |")
    sh = {(x.game, x.profile): x.pg_at_none / tot["none"] for x, below, tot in rows if tot["none"] > 0}
    games = list(dict.fromkeys(x.game for x, _, _ in rows))
    out += ["", "**The prediction's number**, the at share without a baseline at CFR's 100-iteration average (topic 08's "
            "rough profile), per endgame: " + ", ".join(f"{gm} {sh[(gm, 'cfr100')]:.3f}" for gm in games if (gm, "cfr100") in sh)
            + "; over every profile with nonzero variance: " + f"{min(sh.values()):.3f} to {max(sh.values()):.3f}."]
    out += ["", "**Outcome sampling (epsilon 0.6, no baseline) on the same profiles**, topic 08's scheme, for comparison: "
            "shares of the regret variance summed over slots", "",
            "| Game | Profile | at: own | above (= oracle) | below: chance | below: opp | below: own | Oracle ratio (variance / signal) | No-baseline ratio |",
            "|---|---|---|---|---|---|---|---|---|"]
    for x in e.itertuples():
        T = x.os_var_os
        if T <= 0 or x.os_signal <= 0:
            out.append(f"| {x.game} | {x.profile} | " + " – |" * 7)
            continue
        out.append(f"| {x.game} | {x.profile} | {x.os_at / T:.3f} | {x.os_above / T:.3f} | " + " | ".join(
            f"{getattr(x, f'os_below_{k}') / T:.3f}" for k in KINDS) + f" | {x.os_var_oracle / x.os_signal:.0f} | {x.os_var_os / x.os_signal:.0f} |")
    out += ["", "**The value head's target** (the return G at a visited infoset), Var(G | I) weighted by the chance of "
            "visiting I, summed over infosets: shares", "",
            "| Game | Profile | above (v(h) - V(I)) | at (own action) | below: chance | below: opp | below: own | luck share (chance only, whole game) |",
            "|---|---|---|---|---|---|---|---|"]
    for x in e.itertuples():
        T = x.pg_val_above + x.pg_val_at + sum(getattr(x, f"pg_val_below_{k}") for k in KINDS)
        if T <= 0:
            out.append(f"| {x.game} | {x.profile} | 0 |" + " – |" * 4 + f" {x.luck_chance:.3f} |")
            continue
        out.append(f"| {x.game} | {x.profile} | {x.pg_val_above / T:.3f} | {x.pg_val_at / T:.3f} | " + " | ".join(
            f"{getattr(x, f'pg_val_below_{k}') / T:.3f}" for k in KINDS) + f" | {x.luck_chance:.3f} |")
    # per infoset
    d = pd.read_csv(RESULTS / "f08-endgame-infosets.csv.gz")
    d["below"] = d[[f"below_{k}" for k in KINDS]].sum(axis=1)
    d["total"] = d.above + d.at_none + d.below
    out += ["", "**Per infoset** (no baseline): the at share's distribution over infosets with nonzero variance, unweighted and "
            "weighted by the infoset's variance; and the share of the total variance at infosets where `at` is below half", "",
            "| Game | Profile | Infosets with variance > 0 | median at share | 10% | 90% | variance-weighted median | share of variance at infosets with at < 0.5 |",
            "|---|---|---|---|---|---|---|---|"]
    for (game, prof), x in d.groupby(["game", "profile"], sort=False):
        if x.total.sum() <= 0:
            out.append(f"| {game} | {prof} | 0 |" + " – |" * 5)
            continue
        x = x[x.total > 1e-14 * x.total.sum()]
        sh = x.at_none / x.total
        o = np.argsort(sh.values)
        cw = np.cumsum(x.total.values[o]) / x.total.sum()
        out.append(f"| {game} | {prof} | {len(x)} | {sh.median():.3f} | {sh.quantile(0.1):.3f} | {sh.quantile(0.9):.3f} | "
                   f"{sh.values[o][np.searchsorted(cw, 0.5)]:.3f} | {x.total[sh < 0.5].sum() / x.total.sum():.3f} |")
    out.append("")
    return rows


# ---------------------------------------------------------------- follow-up 5


def section_fu5(out):
    d = pd.read_csv(source("f08-features.csv"))
    old = pd.read_csv(RESULTS / "features.csv").set_index("game").cfr_nc_100
    out += ["## 5. Follow-up 5: the four cfr100 mismatches", "",
            "`lab features` (the target-alt2 build at 364f677, after the determinism fix 5011637) on the four games, with "
            "`--jobs 1` and `--jobs 4` (each job runs on a worker thread under `fp_mode::solving` either way: `runner::parallel`), "
            "plain and precise scoring; the recorded results/features.csv (Phase 6, 38daf0a, before the fix); topic 08's numpy "
            "CFR on the exported tree.", "",
            "| Game | features.csv (before the fix) | Fixed: plain, jobs 1 | plain, jobs 4 | precise, jobs 1 | precise, jobs 4 | numpy (topic 08) | numpy / lab | "
            "numpy, regrets below 1e-15 x range read as 0: / lab | sign changes that causes |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    snap = "numpy, regrets below 1e-15 x range read as 0"
    for game, x in d.groupby("game"):
        v = {(r.scoring, r.jobs): r.cfr_nc_100 for r in x.itertuples()}
        flips = x[x.scoring == snap].flips.iloc[0]
        lab = v[("plain", 1)]
        out.append(f"| `{game}` | {old[game]:.6e} | {lab:.6e} | {v[('plain', 4)]:.6e} | {v[('precise', 1)]:.6e} | {v[('precise', 4)]:.6e} | "
                   f"{v[('numpy (topic 08)', 0)]:.6e} | {v[('numpy (topic 08)', 0)] / lab:.4f} | {v[(snap, 0)] / lab:.4f} | {int(flips)} |")
    out.append("")


def pack():
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.GzipFile(packed, "wb", mtime=0) as dst:
                shutil.copyfileobj(src, dst)


def main():
    out = ["# Topic 08 follow-ups (lab, 2026-12-21)", "",
           "Written by analysis/f08_followups.py from experiments/f08_noise.py's and experiments/f08_endgame.py's results. "
           "All variances are exact closed forms at a fixed profile; NashConv is relative to the payoff range.", ""]
    section_checks(out)
    section_fu1(out)
    section_fu2(out)
    section_fu3(out)
    section_fu4(out)
    section_fu5(out)
    (RESULTS / "f08-tables.md").write_text("\n".join(out), encoding="utf-8")
    pack()
    print("wrote results/f08-tables.md")


if __name__ == "__main__":
    main()
