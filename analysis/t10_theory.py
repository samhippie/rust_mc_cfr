"""Topic 10: checks of the derivations against lab and earlier topics' runs, and the tables

    python analysis/t10_theory.py p1exit     P1 on topic 03's runs (LP margins)
    python analysis/t10_theory.py p1e10      P1 on pokesim e10's drift record (E16)
    python analysis/t10_theory.py p2lab      P2 on `lab cycle` windows of the ten cycling games
    python analysis/t10_theory.py p5lab      problem 5 on a `lab cycle` window under E17's lift
    python analysis/t10_theory.py            all of the above that have data, the P3 tables,
                                             results/t10-tables.md, and the gzipped CSVs

Definitions (fixed before the results were read):

p1exit  For every action that topic 03's LP point z leaves unplayed with a strict gap
        (gap > 1e-11 of the range; results/t03-runs-actions.csv, pdcfr+ rows) and that leaves
        the support for the last time at iteration L >= 100: T0 is the latest checkpoint at or
        before L/2 (at least 10) where it is still played. P1's prediction of the passes left
        is d S / (reach margin) with d its behaviour share at T0, S its infoset's normaliser at
        T0 (topic 03's checkpoints on F:), and reach x margin its counterfactual gap at z times
        the range (the gap is counterfactual, so it already carries the opponent's and
        chance's reach). Measured: L - T0. The ratio measured / predicted, per action.
p1e10   On e10's drift record (227 infosets, 2,000 iterations from 1,100, pokesim's quarter
        rule): each infoset's speed is the L1 move of its two-iteration mean over the window's
        first quarter, a pass. P1's prediction is 2 x immediate / S: `immediate` is the
        record's best action's counterfactual regret in the pass at T + 100 (reach x margin)
        and `held` its S; the leading action's share grows by immediate/S a pass and the
        others lose as much, so the L1 move is twice that. Crawlers are pokesim's shrink-check
        kind: straight (cosine between consecutive quarters' moves at least 0.9 in all three
        pairs) with own reach above 1e-3. No LP: the game has 8.45 million nodes.
p2lab   `lab cycle` at 20,000 + 40 under pdcfr+ (theta 1) and pdcfr+ with half the guess
        (theta 0.5) on the ten cycling games (topic 03's CYCLING). Per infoset, E16's
        e16_cycle.per_infoset: cycling if it moves more than 1e-3 in one pass and comes back
        to within a quarter of that in two; ratio_proj = (k_proj / S)(1 + 2 theta)/2 with
        k_proj the window's projected fit. Grouped by the infoset's number of actions and by
        the share of its cycling action (the action moving most; its mean share over the
        window).
p5lab   `lab cycle` at 3,000 + 60 under E17's pace with a lift (`/pace:0.4:2`) and under gainp
        alone on leduc:bets=2-2 and duel:seed=24: per infoset, each pass's projected fit,
        the share of passes where it is negative, the running k over S against the floor
        (1 + theta)/((1 + theta)^2 + theta^2) a push the infoset doesn't cause would give.
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))


# ---------------------------------------------------------------- P1 on topic 03's runs


def p1exit():
    import pickle
    import t03_neartie as t03
    acts = pd.read_csv(RESULTS / "t03-runs-actions.csv.gz")
    acts = acts[(acts.rule == "pdcfr+") & (~acts.played) & (acts.gap > 1e-11) & (acts.last_flip >= 100)]
    rows = []
    for game, a in acts.groupby("game"):
        path = SCRATCH / "t03" / f"{t03.safe(game)}__1000000__pdcfr+.pkl"
        if not path.exists():
            continue
        cps = pickle.load(open(path, "rb"))
        raw = t03.export(game)
        g = t03.build(game, raw)
        eng = t03.Engine(g)
        ts = np.array([c["t"] for c in cps])
        for _, r in a.iterrows():
            p = int(r.player)
            px = eng.px[p]
            j = int(px.inv[int(r.seq)])
            k = int(px.seq_inf[j])
            L = int(r.last_flip)
            cand = np.flatnonzero((ts <= L / 2) & (ts >= 10))
            cand = [i for i in cand if cps[i]["sigma"][p][j] > 1e-9]
            if not cand:
                continue
            i = cand[-1]
            T0 = int(ts[i])
            share = float(cps[i]["sigma"][p][j])
            S = float(cps[i]["S"][p][k])
            force = float(r.gap) * eng.range
            pred = share * S / force
            rows.append(dict(game=game, player=p, infoset=int(r.infoset), action=int(r.action), gap=r.gap, reach_cf=r.reach_cf,
                             flips=int(r.flips), last_flip=L, T0=T0, share=share, S=S, range=eng.range, predicted=pred,
                             measured=L - T0, ratio=(L - T0) / pred))
        print(f"  {game}: {len(a)} actions", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-p1-exit.csv", index=False)
    return d


def p1exit_table(d):
    out = ["## P1 on topic 03's runs: an unplayed action's last exit against d S / (reach x margin)", "",
           "One row per action z leaves unplayed with a strict gap, last leaving at L >= 100 (results/t10-p1-exit.csv). "
           "Ratio = measured passes (L - T0) over predicted (share x S / (gap x range)) at T0, the last checkpoint at or "
           "before L/2 where it is played.", "",
           "| Subset | actions | games | median ratio | quartiles | within 2x | within 5x | Spearman(log pred, log measured) |",
           "|---|---|---|---|---|---|---|---|"]

    def line(name, x):
        if not len(x):
            return
        lr = np.log10(x.ratio)
        rho = spearmanr(np.log10(x.predicted), np.log10(x.measured)).statistic if len(x) > 2 else np.nan
        out.append(f"| {name} | {len(x)} | {x.game.nunique()} | {x.ratio.median():.2f} | {x.ratio.quantile(0.25):.2f}–{x.ratio.quantile(0.75):.2f} | "
                   f"{(lr.abs() <= np.log10(2)).mean():.0%} | {(lr.abs() <= np.log10(5)).mean():.0%} | {rho:+.2f} |")
    line("all", d)
    line("left once (flips 1)", d[d.flips == 1])
    line("re-entered (flips > 1)", d[d.flips > 1])
    line("T0 >= 1,000", d[d.T0 >= 1000])
    line("T0 >= 1,000, left once", d[(d.T0 >= 1000) & (d.flips == 1)])
    for fam in ("duel", "signal", "leduc"):
        line(f"{fam} games", d[d.game.str.startswith(fam)])
    # per game medians
    g = d.groupby("game").ratio.median()
    out += ["", f"Per game, the median ratio has median {g.median():.2f} (quartiles {g.quantile(0.25):.2f}–{g.quantile(0.75):.2f}) over {len(g)} games."]
    return out


# ---------------------------------------------------------------- P1 on e10's drift record


def p1e10():
    path = RESULTS / "e16-e10" / "drift-P25.csv.gz"
    t = pd.read_csv(path)
    info = pd.read_csv(RESULTS / "e16-e10" / "drift-P25.infosets.csv.gz")
    x = t.drop(columns="step").to_numpy()
    mid = 0.5 * (x[1:] + x[:-1])
    n = len(mid) - 1
    owner = np.array([int(c.split(":")[0]) for c in t.columns[1:]])
    marks = [round(n * q / 4) for q in range(5)]
    rows = []
    for _, r in info.iterrows():
        c = np.flatnonzero(owner == r.infoset)
        moves = [mid[b, c] - mid[a, c] for a, b in zip(marks, marks[1:])]
        cos = [float(m1 @ m2 / max(np.linalg.norm(m1) * np.linalg.norm(m2), 1e-300)) for m1, m2 in zip(moves, moves[1:])]
        speed = np.abs(moves[0]).sum() / (marks[1] - marks[0])
        speed_all = np.abs(mid[-1, c] - mid[0, c]).sum() / n
        pass_move = float(np.median(np.abs(np.diff(x[:501, c], axis=0)).sum(axis=1)))
        pred = 2 * r.immediate / r.held if r.held > 0 else np.nan
        rows.append(dict(infoset=int(r.infoset), player=int(r.player), actions=int(r.actions), cf_reach=r.cf_reach,
                         own_reach=r.own_reach, S=r.held, r_l1=r.immediate, speed_q1=speed, speed_window=speed_all,
                         predicted=pred, ratio_q1=speed / pred if pred > 0 else np.nan,
                         ratio_window=speed_all / pred if pred > 0 else np.nan, cos_min=min(cos),
                         pass_move=pass_move, pass_over_pred=pass_move / pred if pred > 0 else np.nan,
                         steady=bool(pass_move < 2 * speed),
                         crawler=bool(min(cos) >= 0.9 and r.own_reach > 1e-3)))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-p1-e10.csv", index=False)
    return d


def p1e10_table(d):
    out = ["## P1 on e10's drift record (E16)", "",
           "Per recorded infoset (results/t10-p1-e10.csv): predicted speed 2 x immediate / S (immediate: the best action's "
           "counterfactual regret in one pass, so reach x margin); measured: the L1 move of a single pass (median over the "
           "first 500), and the drift: the L1 move of the two-iteration mean a pass over the first quarter. Steady: the "
           "single-pass move is less than twice the drift (the infoset moves one way, not back and forth). Crawlers: "
           "straight over the four quarters, own reach above 1e-3.", "",
           "| set | infosets | median pass move / predicted | within 2x | within 5x | median drift / predicted | drift within 2x | within 5x |",
           "|---|---|---|---|---|---|---|---|"]

    def line(name, x):
        if not len(x):
            return
        a, b = np.log10(x.pass_over_pred), np.log10(x.ratio_q1)
        out.append(f"| {name} | {len(x)} | {x.pass_over_pred.median():.2f} | {(a.abs() <= np.log10(2)).mean():.0%} | {(a.abs() <= np.log10(5)).mean():.0%} | "
                   f"{x.ratio_q1.median():.3f} | {(b.abs() <= np.log10(2)).mean():.0%} | {(b.abs() <= np.log10(5)).mean():.0%} |")
    ok = d[d.predicted > 0]
    line("all recorded", ok)
    line("crawlers", ok[ok.crawler])
    line("steady", ok[ok.steady])
    line("steady crawlers", ok[ok.steady & ok.crawler])
    line("not steady", ok[~ok.steady])
    sc = ok[ok.steady & ok.crawler].sort_values("r_l1", ascending=False)
    out += ["", "Steady crawlers:", "", "| infoset | player | actions | cf reach | own reach | S | immediate | predicted | pass move | drift | drift / predicted |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in sc.iterrows():
        out.append(f"| {r.infoset} | {r.player} | {r.actions} | {r.cf_reach:.3g} | {r.own_reach:.3g} | {r.S:.3g} | {r.r_l1:.3g} | "
                   f"{r.predicted:.3g} | {r.pass_move:.3g} | {r.speed_q1:.3g} | {r.ratio_q1:.2f} |")
    return out


# ---------------------------------------------------------------- P2 on lab cycle windows


def p2lab():
    import e16_cycle
    a, i = e16_cycle.load(SCRATCH / "t10" / "p2-cycle.csv")
    d = e16_cycle.per_infoset(a, i)
    # the cycling action and its share
    extra = []
    for (game, rule), x in a.groupby(["game", "rule"], sort=False):
        for s, y in x.groupby("infoset"):
            piv = y.pivot(index="step", columns="action", values="sigma")
            dx = piv.diff().abs().mean()
            act = dx.idxmax()
            extra.append(dict(game=game, rule=rule, infoset=s, cyc_action=int(act), cyc_share=float(piv[act].mean()),
                              cyc_share_min=float(piv[act].min()), cyc_share_max=float(piv[act].max())))
    d = d.merge(pd.DataFrame(extra), on=["game", "rule", "infoset"])
    d.to_csv(RESULTS / "t10-p2-cycle.csv", index=False)
    return d


def p2lab_table(d):
    c = d[d.cycling].copy()
    c["theta_rule"] = np.where(c.rule.str.contains("0.5"), 0.5, 1.0)
    c["n_class"] = np.where(c.actions >= 3, "3+", "2")
    c["share_class"] = pd.cut(c.cyc_share, [0, 0.01, 0.1, 1.0], labels=["< 1%", "1–10%", "> 10%"])
    out = ["## P2 on the ten cycling games (`lab cycle`, 20,000 + 40)", "",
           "Cycling infosets (results/t10-p2-cycle.csv): ratio_proj = (k_proj/S)(1+2 theta)/2, which the threshold "
           "puts at 1 for any number of actions if the projected fit is the gain the threshold is on.", "",
           "| theta | actions | share of the cycling action | infosets | median ratio_proj | quartiles | median ratio with the plain fit |",
           "|---|---|---|---|---|---|---|"]
    for (th, nc, sc), x in c.groupby(["theta_rule", "n_class", "share_class"], observed=True):
        out.append(f"| {th} | {nc} | {sc} | {len(x)} | {x.ratio_proj.median():.2f} | {x.ratio_proj.quantile(0.25):.2f}–{x.ratio_proj.quantile(0.75):.2f} | {x.ratio_cycle.median():.2f} |")
    for th, x in c.groupby("theta_rule"):
        two, more = x[x.actions == 2].ratio_proj, x[x.actions >= 3].ratio_proj
        out.append(f"\ntheta {th}: two actions median {two.median():.2f} (n {len(two)}), three or more {more.median():.2f} (n {len(more)}).")
    out.append(f"\nNot cycling, moving more than 1e-4 a pass: median ratio_proj {d[~d.cycling & (d.swing > 1e-4)].ratio_proj.median():.2f} "
               f"(n {int((~d.cycling & (d.swing > 1e-4)).sum())}).")
    return out


# ---------------------------------------------------------------- problem 5 on lab cycle windows


def p5lab():
    a = pd.read_csv(SCRATCH / "t10" / "p5-cycle.csv")
    i = pd.read_csv(SCRATCH / "t10" / "p5-cycle.infosets.csv")
    rows = []
    for (game, rule), x in a.groupby(["game", "rule"], sort=False):
        info = i[(i.game == game) & (i.rule == rule)]
        player = info.groupby("infoset").player.first()
        for s, y in x.groupby("infoset"):
            sg = y.pivot(index="step", columns="action", values="sigma").to_numpy()
            ins = y.pivot(index="step", columns="action", values="instant").to_numpy()
            reg = y.pivot(index="step", columns="action", values="regret").to_numpy()
            if player[s] == 0:
                sg, ins, reg = sg[:-1], ins[1:], reg[1:]
            dx, dr = np.diff(sg, axis=0), np.diff(ins, axis=0)
            mid = 0.5 * (sg[1:] + sg[:-1])
            sq = (dx * dx).sum(axis=1)
            cross = (dr * dx).sum(axis=1) - (mid * dx).sum(axis=1) * dr.sum(axis=1)
            ok = sq > 1e-18
            if ok.sum() < 10:
                continue
            kt = -cross[ok] / sq[ok]
            S = np.maximum(reg, 0).sum(axis=1)
            inf = info[info.infoset == s].sort_values("step")
            k_run = inf.k.to_numpy()
            theta = inf.scale.to_numpy()
            pace = inf.pace.to_numpy() if "pace" in inf else np.full(len(inf), np.nan)
            g_run = np.median(k_run[-len(S):] / np.where(S > 0, S, np.nan))
            th = float(np.median(theta))
            rows.append(dict(game=game, rule=rule, infoset=s, player=int(player[s]) + 1, actions=sg.shape[1],
                             passes=int(ok.sum()), share_negative=float((kt < 0).mean()),
                             g_run=g_run, g_median_fit=float(np.median(kt / np.median(S))), theta=th,
                             floor=(1 + th) / ((1 + th) ** 2 + th ** 2), move=float(np.median(np.sqrt(sq))),
                             product_last=float(pace[-1]) if len(pace) else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-p5-cycle.csv", index=False)
    return d


def p5lab_table(d):
    out = ["## Problem 5 on `lab cycle` windows (3,000 + 60): the fit's floor where the lift fires", "",
           "Per infoset moving more than 1e-9 a pass on 10 or more passes (results/t10-p5-cycle.csv). share_negative: passes "
           "whose projected fit is below 0 (clipped to 0 in the running k); g_run: the running k over S; floor: "
           "(1+theta)/((1+theta)^2+theta^2).", "",
           "| game | rule | infosets | median share negative | median g_run | median floor | g_run above 1.2 (where E17's HI-lift would act at HI 1.2) | product below 1 / above 1 |",
           "|---|---|---|---|---|---|---|---|"]
    for (game, rule), x in d.groupby(["game", "rule"], sort=False):
        lbl = "lift (`/pace:0.4:2`)" if "pace:0.4:2" in rule else "gainp"
        out.append(f"| {game} | {lbl} | {len(x)} | {x.share_negative.median():.2f} | {x.g_run.median():.3g} | {x.floor.median():.2f} | "
                   f"{(x.g_run > 1.2).mean():.0%} | {(x.product_last < 1).sum()} / {(x.product_last > 1).sum()} |")
    return out


# ---------------------------------------------------------------- P3 tables


def p3_tables():
    out = []
    sens = RESULTS / "t10-sens.csv"
    if not sens.exists():
        return out
    import t15_sensitive
    r = pd.read_csv(sens)
    r = r[r.steps == r.groupby(["game", "rule"]).steps.transform("max")]
    r["score"] = np.log10(np.maximum(np.minimum(r.nash_conv, r.nash_conv_last), 1e-15))
    r["sig"] = r.rule.str.contains("pacesig")
    r["rate"] = r.rule.str.extract(r"pace:[0-9.]+:0:([0-9.]+):undo")[0].astype(float).fillna(0.5)
    vmap = {}
    for i, c, lo, cap, s, _ in t15_sensitive.variants()[:8]:
        vmap[(f"{c:g}", f"{lo:g}", str(s))] = i
    ext = r.rule.str.extract(r"gainp:10:([0-9.]+)/pace:([0-9.]+).*extrapolate:10:(\d+)")
    r["variant"] = [vmap.get(tuple(x)) for x in ext.itertuples(index=False)]
    r[["game", "variant", "rate", "sig", "score", "seconds", "rule"]].to_csv(RESULTS / "t10-sens-scores.csv", index=False)
    out += ["## P3: the significance gate (`/pacesig:2`) on E17's three sensitive games, 50,000 iterations", "",
            "log10 NashConv (the better of the average and the last iterate, floored at -15), median over the 8 variants "
            "(topic 15's variants 0–7 without the cap; results/t10-sens-scores.csv). Spread over RATE: per variant, the "
            "highest minus the lowest score across the four RATEs.", "",
            "| game | gate | RATE 0.5 | 0.7 | 0.9 | 0.98 | spread over RATE, median (max) over variants | variants at -12 or below, per RATE |",
            "|---|---|---|---|---|---|---|---|"]
    for game in ["duel:seed=24", "leduc:bets=2-2", "signal:seed=554+mistake:30:1:257"]:
        for sig in (False, True):
            x = r[(r.game == game) & (r.sig == sig)]
            if x.empty:
                continue
            med = x.groupby("rate").score.median()
            spread = x.groupby("variant").score.agg(lambda v: v.max() - v.min())
            solved = x.groupby("rate").score.agg(lambda v: int((v <= -12).sum()))
            out.append(f"| {game} | {'gated' if sig else 'UNDO'} | " + " | ".join(f"{med.get(q, np.nan):.2f}" for q in (0.5, 0.7, 0.9, 0.98)) +
                       f" | {spread.median():.2f} ({spread.max():.2f}) | " + ", ".join(str(solved.get(q, 0)) for q in (0.5, 0.7, 0.9, 0.98)) + " |")
    tot = r.groupby("sig").score.agg(lambda v: int((v <= -12).sum()))
    out += ["", f"Runs at -12 or below, of 96 each: UNDO {tot.get(False, 0)}, gated {tot.get(True, 0)}."]
    # variant-to-variant spread at fixed RATE, for scale
    out += ["", "For scale, the spread over the 8 variants at a fixed RATE (median over the four RATEs):", ""]
    for game in ["duel:seed=24", "leduc:bets=2-2", "signal:seed=554+mistake:30:1:257"]:
        for sig in (False, True):
            x = r[(r.game == game) & (r.sig == sig)]
            if x.empty:
                continue
            sv = x.groupby("rate").score.agg(lambda v: v.max() - v.min())
            out.append(f"- {game}, {'gated' if sig else 'UNDO'}: {sv.median():.2f} orders")
    fresh = RESULTS / "t10-fresh.csv"
    if fresh.exists():
        f = pd.read_csv(fresh)
        f = f[f.steps == f.groupby(["game", "rule"]).steps.transform("max")]
        f["score"] = np.log10(np.maximum(np.minimum(f.nash_conv, f.nash_conv_last), 1e-15))
        f["sig"] = f.rule.str.contains("pacesig")
        p = f.pivot_table(index="game", columns="sig", values="score")
        out += ["", "## P3 on six of the 18 fresh big games (topic 16's cheapest six), at their budgets", "",
                "| game | UNDO | UNDO + /pacesig:2 | difference (orders) |", "|---|---|---|---|"]
        for g, row in p.iterrows():
            out.append(f"| {g} | {row.get(False, np.nan):.2f} | {row.get(True, np.nan):.2f} | {row.get(True, np.nan) - row.get(False, np.nan):+.2f} |")
        diff = (p[True] - p[False]).dropna()
        out += ["", f"Geometric-mean NashConv ratio, gated over UNDO: {10 ** diff.mean():.3g} over {len(diff)} games "
                    f"(seconds: UNDO {f[~f.sig].seconds.sum():.0f}, gated {f[f.sig].seconds.sum():.0f})."]
    return out


# ---------------------------------------------------------------- the model tables


def model_tables():
    out = []
    path = RESULTS / "t10-p2-model.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["## P2 in the one-infoset model (experiments/t10_models.py p2)", "",
                "Onset scale of the response found by simulating the update (S held at 1), against the linear prediction "
                "(largest eigenvalue of Q K reaching 2/(1+2 theta); for a complex one, the recurrence's band), and for the "
                "rank-one response against the raw form 2/(1+2 theta)/(1 - 2s + n s^2). kfit/(c mu): the projected fit "
                "just above onset over the eigenvalue.", "",
                "| response | cases with an onset | ratio to the eigenvalue prediction, median (range) | ratio to the raw form (own) | kfit / (c mu), median (range) |",
                "|---|---|---|---|---|"]
        for kind, x in d.groupby("kind", sort=False):
            y = x[np.isfinite(x.onset)]
            ratio = np.where(np.isfinite(y.ratio_eig), y.ratio_eig, y.ratio_complex)
            raw = y.ratio_raw.dropna()
            out.append(f"| {kind} | {len(y)} of {len(x)} | {np.median(ratio):.4f} ({np.min(ratio):.4f}–{np.max(ratio):.4f}) | "
                       + (f"{raw.median():.4f} ({raw.min():.4f}–{raw.max():.4f})" if len(raw) else "–") +
                       f" | {y.kfit_over_c_mu.median():.4f} ({y.kfit_over_c_mu.min():.4f}–{y.kfit_over_c_mu.max():.4f}) |")
        own = d[d.kind == "own"]
        out += ["", "The rank-one response's factor 1/(1 - 2s + n s^2), at theta 1 (onset c*/(2/3)):", "",
                "| n \\ share | " + " | ".join(f"{s:g}" for s in sorted(own.share.unique())) + " |",
                "|---|" + "---|" * own.share.nunique()]
        for n, x in own[own.theta == 1.0].groupby("n"):
            out.append(f"| {n} | " + " | ".join(f"{v / (2 / 3):.3f}" for v in x.sort_values("share").onset) + " |")
    path = RESULTS / "t10-thresh.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## Problem 2, coupling: the stable band's upper end (experiments/t10_models.py thresh)", ""]
        c = d[d.model == "complex"]
        out += ["A complex gain mu = |mu| e^{i phi}: the largest stable |mu| over the real case's 2/(1+2 theta).", "",
                "| theta | " + " | ".join(f"{int(p)}°" for p in sorted(c.phi_deg.unique())) + " |",
                "|---|" + "---|" * c.phi_deg.nunique()]
        for th, x in c.groupby("theta"):
            out.append(f"| {th:g} | " + " | ".join(f"{v:.3f}" for v in x.sort_values("phi_deg").high_over_real) + " |")
        for model, name in [("pair-alt", "alternating"), ("pair-sim", "simultaneous")]:
            pm = d[d.model == model]
            out += ["", f"Topic 07's pair ({name} passes): the stable band of the self term g, by cross term h.", "",
                    "| theta | " + " | ".join(f"h {h:g}" for h in sorted(pm.h.unique())) + " |",
                    "|---|" + "---|" * pm.h.nunique()]
            for th, x in pm.groupby("theta"):
                cells = [f"{lo:.3f}–{hi:.3f}" if np.isfinite(hi) else "none" for lo, hi in zip(x.sort_values("h").low, x.sort_values("h").high)]
                out.append(f"| {th:g} | " + " | ".join(cells) + " |")
        f = d[d.model == "pair-alt fit"]
        if len(f):
            out += ["", "What a per-infoset fit reads on the alternating pair just above its onset (g = 2/(1+2 theta) - h + 0.002):", "",
                    "| theta | h | g | g + h | fit, infoset 1 | fit, infoset 2 |", "|---|---|---|---|---|---|"]
            for _, r in f.iterrows():
                out.append(f"| {r.theta:g} | {r.h:g} | {r.g:.3f} | {r.g_plus_h:.3f} | {r.fit1:.3f} | {r.fit2:.3f} |")
    path = RESULTS / "t10-restart.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## P4 / problem 3 in 2x2 and 3x3 games (experiments/t10_models.py restart)", "",
                "Passes to NashConv 1e-12 of the range (20,000 at most); restarts; the median g = k_hat/S just after a "
                "restart (the larger of the two players); the median NashConv spike in the 20 passes after a restart over "
                "the NashConv before it.", "",
                "| game | " + " | ".join(d["mode"].unique()) + " |", "|---|" + "---|" * d["mode"].nunique()]
        for game, x in d.groupby("game", sort=False):
            cells = []
            for _, r in x.iterrows():
                p = "–" if pd.isna(r.passes) else f"{int(r.passes)}"
                extra = "" if r["mode"] == "none" else f" ({r.restarts}; g {r.g_after_median:.2g}; ×{r.spike_median:.2g})"
                cells.append(p + extra)
            out.append(f"| {game} | " + " | ".join(cells) + " |")
    path = RESULTS / "t10-forget.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## Problem 4 on Cai et al.'s A_delta (experiments/t10_models.py forget)", "",
                "Passes to NashConv 1e-10 (400,000 at most):", "",
                "| delta | " + " | ".join(d.rule.unique()) + " |", "|---|" + "---|" * d.rule.nunique()]
        for delta, x in d.groupby("delta", sort=False):
            out.append(f"| {delta:g} | " + " | ".join("–" if pd.isna(v) else f"{int(v)}" for v in x.passes) + " |")
        c = d[d.crawl_passes > 0]
        out += ["", "P1 in A_delta's slow stage (P1's rare action unplayed, P2 between 0.9 and 0.55): P2's measured speed over |r|_1/S:", "",
                "| delta | rule | passes in the stage | speed | |r|/S | ratio |", "|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            out.append(f"| {r.delta:g} | {r.rule} | {r.crawl_passes} | {r.crawl_speed:.3g} | {r.crawl_pred:.3g} | {r.crawl_ratio:.2f} |")
    path = RESULTS / "t10-noise.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## Problem 5: the fit's floor under a push the infoset doesn't cause (experiments/t10_models.py noise)", "",
                "| theta | push sd | S | true g | running g_hat, median | pooled fit / S | median per-pass fit / S | per-pass fits below 0 | passes with g_hat > 1.2 | > 2 | derived floor |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            out.append(f"| {r.theta:g} | {r.sd:g} | {r.S:g} | {r.g_true:.3g} | {r.ghat_median:.3g} | {r.pooled_over_S:.3g} | {r.median_k_over_S:.3g} | "
                       f"{r.share_negative:.0%} | {r.share_ghat_above_1_2:.0%} | {r.share_ghat_above_2:.0%} | {r.floor_pred:.2f} |")
    path = RESULTS / "t10-ident.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## Notes 2 and 5: what the fit reads on motion the infoset doesn't cause (experiments/t10_models.py ident)", "",
                "Pooled projected fit over S for an infoset with no response of its own, against the formula "
                "((1+theta) - (1+2 theta) c1 + theta c2) / ((1+theta)^2 + theta^2 - 2 theta (1+theta) c1); n = 3 shown (n = 2 and 5 "
                "agree to the third digit).", "",
                "| push | theta 0: fit | formula | theta 0.5: fit | formula | theta 1: fit | formula |", "|---|---|---|---|---|---|---|"]
        x = d[d.n == 3]
        for push, y in x.groupby("push", sort=False):
            y = y.set_index("theta")
            out.append(f"| {push} | " + " | ".join(f"{y.fit_over_S[t]:.4f} | {y.formula[t]:.4f}" for t in (0.0, 0.5, 1.0)) + " |")
    path = RESULTS / "t10-dips.csv"
    if path.exists():
        d = pd.read_csv(path)
        out += ["", "## The dips in a two-infoset model (experiments/t10_models.py dips)", "",
                "| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
        for _, r in d.iterrows():
            out.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return out


def gzip_csvs():
    for path in RESULTS.glob("t10-*.csv"):
        with open(path, "rb") as src, gzip.open(str(path) + ".gz", "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part == "p1exit":
        print("\n".join(p1exit_table(p1exit())))
    elif part == "p1e10":
        print("\n".join(p1e10_table(p1e10())))
    elif part == "p2lab":
        print("\n".join(p2lab_table(p2lab())))
    elif part == "p5lab":
        print("\n".join(p5lab_table(p5lab())))
    elif part == "all":
        out = ["# Topic 10: regret matching's last iterate, tables", "",
               "Written by `python analysis/t10_theory.py`; derivations in analysis/t10_notes.md.", ""]
        for name, fn, tab in [("t10-p1-exit.csv", p1exit, p1exit_table), ("t10-p1-e10.csv", p1e10, p1e10_table),
                              ("t10-p2-cycle.csv", p2lab, p2lab_table), ("t10-p5-cycle.csv", p5lab, p5lab_table)]:
            path = RESULTS / name
            d = pd.read_csv(path) if path.exists() else None
            if d is not None:
                out += tab(d) + [""]
        out += model_tables() + [""]
        out += p3_tables()
        (RESULTS / "t10-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        gzip_csvs()
        print("\n".join(out))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
