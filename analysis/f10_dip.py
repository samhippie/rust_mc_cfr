"""Topic 10 follow-up 4: the dip's partner on leduc:bets=2-2

    python analysis/f10_dip.py extract   from the raw windows on F: (experiments/f10_cycle.py bets) and E19's
                                         record -> results/f10-dip-repro.csv, f10-dip-pairs.csv, f10-dip-series.csv
    python analysis/f10_dip.py           the tables from those files (.csv.gz) -> results/f10-dip.md

Reproduction: E19's cycle-bets-10000 (F:/claude-hdd-scratch/rust_mc_cfr-lab/e19/, 10,000 + 100 under
UNDO and gainp) against the same window recorded now, row by row (sigma, instant, regret); and the
first 100 passes of the new 400-pass UNDO window against E19's.

Attribution: topic 07's exact split (experiments/t07_coupling.py `attribution`, used as it is: each
infoset's regret change from pass to pass split into its own downstream part and one part per
opponent infoset J, the change from moving J alone; R^2(J) = 1 - sum |dr - delta_J|^2 / sum |dr|^2)
over the 400-pass UNDO windows at 10,000 (unscaled and x1.0000000001). Only the regret change is
attributed; no self gain is fitted, so the cross loop is counted once (topic 07's follow-up 3
double-counted it by reading the partner's same-pass reply as a self gain). For the dipping
infoset 254 (player 1, two actions; p = its first action's share) and its best partner J (player
2): the signed cross slopes s(254 <- J) = sum delta_J[254, a0] dp_J / sum dp_J^2 (dp_J the change in
J's first action's share) and s(J <- 254) the same the other way; in share units under regret
matching (dp = q r0 / S for a two-action infoset, q = (p^2 + (1-p)^2)/(1-p) at the window's mean p),
h(254 <- J) = q s / S over the window's median S, likewise h(J <- 254). The alternating pair
p1' = p1 + h1 p2, p2' = p2 + h2 p1' rotates when h1 h2 < 0, with cos(phi) = 1 + h1 h2 / 2, so
h = sqrt(-h1 h2) and the period is 2 pi / arccos(1 - h^2/2) (topic 10's note 6). The same pair with
each infoset's median guess scale theta (the prediction, theta times the last pass's step) gives a
second period, from the 4 x 4 linear map's eigenvalues. topic 07's unsigned cross gain (RMS ratio over
S) is given too. The observed period: the median spacing of the maxima of p with prominence at least 5%
of its range over the window (scipy find_peaks); also twice the mean spacing of the zero crossings of p - mean(p)
over the 400 passes, and the first peak of its autocorrelation after lag 2.
Prediction (follow-up 4): one partner explains R^2 >= 0.6 of 254's regret change, with h in
0.25-0.45, and 2 pi / arccos(1 - h^2/2) matches the observed period within 20%. Against: no partner
in that range, or a period off by more than 50%.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_s = importlib.util.spec_from_file_location("f10_common", HERE / "f10_common.py")
c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c)

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
GAINP = f"pdcfr+/gainp:10:0.6{T}"
E19 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e19")
DIP = 254
COPIES = {"": ("unscaled", "leduc:bets=2-2"), "-s": ("x1.0000000001", "leduc:bets=2-2+scale:1.0000000001")}


def t07():
    spec = importlib.util.spec_from_file_location("t07_driver", ROOT / "experiments" / "t07_coupling.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compare(x, y):
    x = x.set_index(["step", "infoset", "action"]).sort_index()
    y = y.set_index(["step", "infoset", "action"]).sort_index()
    common = x.index.intersection(y.index)
    d = (x.loc[common, ["sigma", "instant", "regret"]] - y.loc[common, ["sigma", "instant", "regret"]]).abs().to_numpy()
    return len(x), len(y), len(common), float(d.max()) if len(common) else np.nan


def repro():
    cols = ["rule", "step", "infoset", "action", "sigma", "instant", "regret"]
    old = pd.read_csv(E19 / "cycle-bets-10000.csv", usecols=cols)
    new = pd.read_csv(c.SCRATCH / "e19-bets-10000.csv", usecols=cols)
    w4 = pd.read_csv(c.SCRATCH / "bets-10000-w400.csv", usecols=cols)
    rows = []
    for rule, key in ((UNDO, "UNDO"), (GAINP, "gainp")):
        n1, n2, nc, d = compare(old[old.rule == rule].drop(columns="rule"), new[new.rule == rule].drop(columns="rule"))
        rows.append(dict(check=f"E19 cycle-bets-10000 against now, {key}", rows_a=n1, rows_b=n2, common=nc, max_abs_diff=d))
    n1, n2, nc, d = compare(old[old.rule == UNDO].drop(columns="rule"), w4[w4.step <= 10100].drop(columns="rule"))
    rows.append(dict(check="E19 cycle-bets-10000 (UNDO) against the new 400-pass window's first 100", rows_a=n1, rows_b=n2, common=nc, max_abs_diff=d))
    pd.DataFrame(rows).to_csv(c.RESULTS / "f10-dip-repro.csv", index=False)
    c.gz("f10-dip-repro.csv")
    print(pd.DataFrame(rows).to_string())


def peak_period(p, frac=0.05):
    """median spacing of the share's maxima with prominence at least frac of its range over the
    window, and the maxima"""
    from scipy.signal import find_peaks
    pk, _ = find_peaks(p, prominence=frac * (p.max() - p.min()))
    return float(np.median(np.diff(pk))) if len(pk) >= 2 else np.nan, " ".join(map(str, pk))


def observed_period(p):
    x = p - p.mean()
    z = np.flatnonzero(np.sign(x[1:]) != np.sign(x[:-1]))
    zc = 2 * np.mean(np.diff(z)) if len(z) > 2 else np.nan
    ac = np.array([np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, min(80, len(x) // 2))])
    peak = np.nan
    for k in range(3, len(ac) - 1):
        if ac[k - 1] > ac[k - 2] and ac[k - 1] >= ac[k]:
            peak = k
            break
    return zc, peak, ac


def pair_period(h1, h2, th1, th2):
    """the alternating linear pair with prediction: state (e1, m1, e2, m2) in share units; played
    shares e + theta m; e1 += h1 * played2, m1 = h1 * played2; then e2 += h2 * played1', m2 = h2 *
    played1'. Returns the period from the eigenvalue of largest modulus (nan if real) and that modulus"""
    def step(v):
        e1, m1, e2, m2 = v
        r1 = h1 * (e2 + th2 * m2)
        e1, m1 = e1 + r1, r1
        r2 = h2 * (e1 + th1 * m1)
        e2, m2 = e2 + r2, r2
        return np.array([e1, m1, e2, m2])
    M = np.column_stack([step(u) for u in np.eye(4)])
    ev = np.linalg.eigvals(M)
    lead = ev[np.argmax(np.abs(ev) + 1e-12 * (np.abs(ev.imag) > 1e-12))]
    cands = ev[np.abs(ev.imag) > 1e-12]
    if len(cands) == 0:
        return np.nan, float(np.abs(lead))
    z = cands[np.argmax(np.abs(cands))]
    return float(2 * np.pi / abs(np.angle(z))), float(abs(z))


def pairs():
    m = t07()
    m.lower_priority()
    rows, ser = [], []
    for cp, (cname, game) in COPIES.items():
        a = pd.read_csv(c.SCRATCH / f"bets{cp}-10000-w400.csv", usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
        inf = pd.read_csv(c.SCRATCH / f"bets{cp}-10000-w400.infosets.csv", usecols=["rule", "step", "infoset", "player", "k", "scale", "pace"])
        a, inf = a[a.rule == UNDO].drop(columns="rule"), inf[inf.rule == UNDO].drop(columns="rule")
        g = m.Game7(game)
        sig = m.record_vectors(g, a, "sigma")
        steps = sorted(sig)
        use = steps[2:]
        at0 = m.attribution(g, sig, use, 0)
        I = g.inf_of[0][DIP]
        r2 = 1 - (at0["dr2"][I] - 2 * at0["cross"][I] + at0["sq"][I]) / at0["dr2"][I]
        order = np.argsort(r2)[::-1]
        J = int(order[0])
        Jlab = int(g.lab_id[1][J])
        at1 = m.attribution(g, sig, use, 1)
        r2J = 1 - (at1["dr2"][J] - 2 * at1["cross"][J] + at1["sq"][J]) / at1["dr2"][J]
        orderJ = np.argsort(r2J)[::-1]
        sI0, sJ0 = g.seq_of[0][(DIP, 0)], g.seq_of[1][(Jlab, 0)]
        num1 = den1 = num2 = den2 = 0.0
        for t in use:
            s0 = at0["series"][t]
            dpJ = s0["dsig_opp"][sJ0]
            if J in s0["deltas"]:
                num1 += s0["deltas"][J][sI0] * dpJ
            den1 += dpJ * dpJ
            s1 = at1["series"][t]
            dpI = s1["dsig_opp"][sI0]
            if I in s1["deltas"]:
                num2 += s1["deltas"][I][sJ0] * dpI
            den2 += dpI * dpI
        slope1, slope2 = num1 / den1, num2 / den2
        # S, shares, theta, k from the record
        def info(lab, p):
            y = a[a.infoset == lab]
            reg = y.pivot(index="step", columns="action", values="regret")
            sg = y.pivot(index="step", columns="action", values="sigma")
            S = reg.clip(lower=0).sum(axis=1)
            ii = inf[inf.infoset == lab].set_index("step")
            return S, sg, ii
        SI, sgI, iI = info(DIP, 0)
        SJ, sgJ, iJ = info(Jlab, 1)
        pI, pJ = sgI[0].to_numpy(), sgJ[0].to_numpy()
        qI = (pI.mean() ** 2 + (1 - pI.mean()) ** 2) / (1 - pI.mean())
        qJ = (pJ.mean() ** 2 + (1 - pJ.mean()) ** 2) / (1 - pJ.mean()) if sgJ.shape[1] == 2 else np.nan
        h1 = qI * slope1 / SI.median()
        h2 = qJ * slope2 / SJ.median()
        h = np.sqrt(-h1 * h2) if h1 * h2 < 0 else np.nan
        per0 = 2 * np.pi / np.arccos(1 - h * h / 2) if np.isfinite(h) and h < 2 else np.nan
        thI, thJ = float(iI.scale.median()), float(iJ.scale.median())
        perT, modT = pair_period(h1, h2, thI, thJ) if np.isfinite(h) else (np.nan, np.nan)
        zc, peak, ac = observed_period(pI)
        pp, npk = peak_period(pI)
        # the parts of every opponent infoset with a nonzero part: R^2 of each, of the best pair, of all
        sl = slice(g.px[0].starts[I], g.px[0].starts[I] + g.px[0].lens[I])
        parts = [int(j) for j in np.flatnonzero(at0["sq"][I] > 1e-12 * at0["dr2"][I])]
        def r2_of(js):
            err = 0.0
            for t in use:
                s0 = at0["series"][t]
                d = s0["dr"][sl].copy()
                for j in js:
                    if j in s0["deltas"]:
                        d -= s0["deltas"][j][sl]
                err += (d * d).sum()
            return 1 - err / at0["dr2"][I]
        pair_best = max(((r2_of([j1, j2]), j1, j2) for ii, j1 in enumerate(parts) for j2 in parts[ii + 1:]), default=(np.nan, -1, -1))
        r2_all = r2_of(parts)
        zcJ, peakJ, _ = observed_period(pJ)
        # topic 07's unsigned cross gain (RMS ratio over S), both ways
        dsJ = np.array([at0["series"][t]["dsig_opp"][g.px[1].starts[J]:g.px[1].starts[J] + g.px[1].lens[J]] for t in use])
        dsI = np.array([at1["series"][t]["dsig_opp"][g.px[0].starts[I]:g.px[0].starts[I] + g.px[0].lens[I]] for t in use])
        cg1 = np.sqrt(at0["sq"][I, J] / (dsJ ** 2).sum()) / SI.median()
        cg2 = np.sqrt(at1["sq"][J, I] / (dsI ** 2).sum()) / SJ.median()
        rows.append(dict(copy=cname, infoset=DIP, partner=Jlab, partner_actions=int(sgJ.shape[1]), r2=float(r2[J]),
                         second=int(g.lab_id[1][order[1]]), r2_second=float(r2[order[1]]), own_share=at0["own2"][I] / (at0["own2"][I] + at0["opp2"][I]),
                         partner_best=int(g.lab_id[0][orderJ[0]]), partner_r2_best=float(r2J[orderJ[0]]), partner_r2_on_dip=float(r2J[I]),
                         slope_dip_from_partner=slope1, slope_partner_from_dip=slope2, S_dip=float(SI.median()), S_partner=float(SJ.median()),
                         q_dip=qI, q_partner=qJ, h_dip_from_partner=h1, h_partner_from_dip=h2, h=h, period_theta0=per0,
                         theta_dip=thI, theta_partner=thJ, period_theta=perT, modulus_theta=modT,
                         period_observed_zc=zc, period_observed_ac=peak, period_peaks=pp, peaks=npk,
                         parts=" ".join(f"{int(g.lab_id[1][j])}:{1 - (at0['dr2'][I] - 2 * at0['cross'][I, j] + at0['sq'][I, j]) / at0['dr2'][I]:.3f}" for j in parts),
                         pair_best=f"{int(g.lab_id[1][pair_best[1]])}+{int(g.lab_id[1][pair_best[2]])}" if pair_best[1] >= 0 else "",
                         r2_pair_best=pair_best[0], r2_all_parts=r2_all, partner_period_zc=zcJ, partner_period_ac=peakJ,
                         p_dip_low=float(pI.min()), p_dip_high=float(pI.max()), k_swing=float(iI.k.max() / iI.k[iI.k > 0].min()),
                         cross_g_dip_from_partner=cg1, cross_g_partner_from_dip=cg2, product_last=float(iI.pace.iloc[-1])))
        print(rows[-1], flush=True)
        ser.append(pd.DataFrame({"copy": cname, "step": sgI.index, "p_dip": pI, "p_partner": pJ, "S_dip": SI.to_numpy(), "k_dip": iI.k.to_numpy()}))
    pd.DataFrame(rows).to_csv(c.RESULTS / "f10-dip-pairs.csv", index=False)
    pd.concat(ser).to_csv(c.RESULTS / "f10-dip-series.csv", index=False)
    c.gz("f10-dip-pairs.csv")
    c.gz("f10-dip-series.csv")


def tables():
    rep = pd.read_csv(c.source("f10-dip-repro.csv"))
    d = pd.read_csv(c.source("f10-dip-pairs.csv"))
    out = ["# Topic 10 follow-up 4: the dip's partner on leduc:bets=2-2", "",
           "Written by `analysis/f10_dip.py` (definitions in its docstring) from `results/f10-dip-repro.csv.gz` and `f10-dip-pairs.csv.gz`.", "",
           "## Reproduction", "", "| check | rows (first) | rows (second) | in common | largest difference |", "|---|---|---|---|---|"]
    for _, r in rep.iterrows():
        out.append(f"| {r.check} | {r.rows_a} | {r.rows_b} | {r.common} | {r.max_abs_diff:g} |")
    out += ["", "## Infoset 254 and its partner (400-pass UNDO windows at 10,000)", "",
            "| | " + " | ".join(d["copy"]) + " |", "|---|" + "---|" * len(d)]
    fields = [("partner (best R^2 by attribution)", "partner", "{}"), ("R^2 of 254's regret change on the partner's part", "r2", "{:.3f}"),
              ("opponent infosets with a nonzero part (infoset:R^2)", "parts", "{}"),
              ("best pair of them, R^2 of their summed parts", None, None), ("R^2 of all their parts summed", "r2_all_parts", "{:.5f}"),
              ("254's own (downstream) share of its regret change", "own_share", "{:.2g}"),
              ("partner's best partner, R^2", None, None), ("partner's R^2 on 254", "partner_r2_on_dip", "{:.3f}"),
              ("signed slope, 254's regret (action 0) per unit of the partner's share", "slope_dip_from_partner", "{:.4g}"),
              ("signed slope, partner's regret (action 0) per unit of 254's share", "slope_partner_from_dip", "{:.4g}"),
              ("S, 254 / partner (median)", None, None), ("h(254 <- partner) = q s / S", "h_dip_from_partner", "{:.4g}"),
              ("h(partner <- 254)", "h_partner_from_dip", "{:.4g}"), ("h = sqrt(-h1 h2)", "h", "{:.4g}"),
              ("period, 2 pi / arccos(1 - h^2/2) (theta 0)", "period_theta0", "{:.1f}"),
              ("theta, 254 / partner (median)", None, None), ("period with those thetas (linear map), modulus", None, None),
              ("observed period of 254's share: median spacing of maxima with prominence >= 5% of the range (the maxima: positions in the window)", None, None),
              ("observed period of 254's share: zero crossings / autocorrelation peak", None, None),
              ("observed period of the partner's share", None, None), ("254's share, low to high", None, None),
              ("254's k, max / min over the window", "k_swing", "{:.1f}"),
              ("topic 07's cross gain (RMS ratio / S), 254 <- partner / partner <- 254", None, None)]
    for label, col, f in fields:
        cells = []
        for _, r in d.iterrows():
            if col is not None:
                cells.append(f.format(r[col]))
            elif label.startswith("best pair"):
                cells.append(f"{r.pair_best}, {r.r2_pair_best:.3f}")
            elif label.startswith("partner's best"):
                cells.append(f"{r.partner_best}, {r.partner_r2_best:.3f}")
            elif label.startswith("S,"):
                cells.append(f"{r.S_dip:.4g} / {r.S_partner:.4g}")
            elif label.startswith("theta"):
                cells.append(f"{r.theta_dip:.3f} / {r.theta_partner:.3f}")
            elif label.startswith("period with"):
                cells.append(f"{r.period_theta:.1f}, {r.modulus_theta:.3f}")
            elif label.startswith("observed period of 254's share: median spacing"):
                cells.append(f"{r.period_peaks:.1f} ({r.peaks})")
            elif label.startswith("observed period of 254"):
                cells.append(f"{r.period_observed_zc:.1f} / {r.period_observed_ac:.0f}")
            elif label.startswith("observed period of the partner"):
                cells.append(f"{r.partner_period_zc:.1f} / {r.partner_period_ac:.0f}")
            elif label.startswith("254's share"):
                cells.append(f"{r.p_dip_low:.4f} to {r.p_dip_high:.4f}")
            elif label.startswith("topic 07"):
                cells.append(f"{r.cross_g_dip_from_partner:.3g} / {r.cross_g_partner_from_dip:.3g}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    (c.RESULTS / "f10-dip.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        repro()
        pairs()
    else:
        tables()
