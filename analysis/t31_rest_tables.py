"""Topic 31's tables for P2 to P5, from the committed .csv.gz files alone -> results/t31-rest-tables.md

    python analysis/t31_rest_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
from t31_duel import gaussian  # noqa: E402
OUT = []
RNG = np.random.default_rng(31)
PICK = RNG.integers(50, size=(10_000, 50))


def saddle(seed):
    """Whether the shared table has a saddle point: then playing it is an equilibrium at every length (topic 31, P1)"""
    M = np.array([[gaussian(seed, a, b, 0x7AB1E) for b in (0, 1)] for a in (0, 1)])
    return any(M[a, b] >= M[1 - a, b] and M[a, b] <= M[a, 1 - b] for a in (0, 1) for b in (0, 1))


PURE = np.array([saddle(s) for s in range(9201, 9251)])


def say(s=""):
    OUT.append(s)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def ci(f, *frames):
    """95% interval of f over resampled games; every frame is games x something in the same order"""
    m = len(frames[0])
    v = np.array([f(*(x[i] for x in frames)) for i in (PICK if m == 50 else np.random.default_rng(31).integers(m, size=(10_000, m)))])
    return "{:.2f} to {:.2f}".format(*np.nanpercentile(v, [2.5, 97.5]))


def read(name):
    f = RESULTS / f"t31-{name}.csv.gz"
    return pd.read_csv(f) if f.exists() else None


med = lambda x: np.median(x, axis=0)
g41 = lambda S: med(S)[-1] / med(S)[0] if med(S)[0] > 0 else np.nan
own = lambda S: np.median(S[:, -1] / S[:, 0])
e = lambda x: f"{x:.2e}"

say("# Topic 31, P2 to P5")
say()
say("`duel` seeds 9201 to 9250 at one to four stages, win, loss or tie. Medians over the 50 games, 95% bootstrap intervals over games (10,000 resamples, a game keeps all its lengths).")
say()

# ---- P2, P2a
g, s = read("growth"), read("separated")
if g is not None:
    d = pd.concat([g, s]) if s is not None else g
    d = d[d.steps == 1000]
    names = {"see": "ordinary, choices seen", "blind": "ordinary, choices not seen", "level": "same tree, paid by the final level", "separated": "separated stages"}
    cube = {(k, r, c): x.pivot(index="seed", columns="stages", values="nash_conv").to_numpy() for (k, r, c), x in d.groupby(["kind", "rule", "copy"])}
    assert all(v.shape == (50, 4) and np.isfinite(v).all() for v in cube.values()), {k: v.shape for k, v in cube.items()}
    say("## P2 and P2a: NashConv of the average after 1,000 iterations, raw")
    say()
    rows = [[names[k], r, c, *(e(x) for x in med(v)), f"**{g41(v):.2f}**", ci(g41, v), f"{own(v):.2f}", *((f"{g41(v) / 4:.2f}",) if k in ("level", "separated") else (f"{g41(v):.2f}",))]
            for r in ("dcfr", "cfr", "pdcfr+") for k in names for c in (1, 2) if (v := cube.get((k, r, c))) is not None]
    table(["Game", "Rule", "Copy", "1 stage", "2", "3", "4", "4 over 1", "95% interval", "Each game's own ratio, median", "4 over 1, over the payoff range"], rows)
    say("**Changes from length and from `see` (P2: length at least 3, `see` under 2 either way).**")
    say()
    rows = []
    for r, c in (("dcfr", 1), ("dcfr", 2), ("cfr", 1), ("pdcfr+", 1)):
        a, b = cube["see", r, c], cube["blind", r, c]
        f = lambda x, y: np.median(x[:, 3]) / np.median(y[:, 3])
        rows.append([r, c, f"{g41(a):.2f}", ci(g41, a), f"{f(a, b):.2f}", ci(f, a, b), f"{np.median(a[:, 3] / b[:, 3]):.2f}", f"{g41(b):.2f}"])
    table(["Rule", "Copy", "Length, 4 over 1 (seen)", "95% interval", "Seen over not seen at 4", "95% interval", "Each game's own, median", "Length, 4 over 1 (not seen)"], rows)
    if s is not None:
        say("**P2a: growth of the ordinary duel over growth of a control (at least 1.5 for, within 1.2 against).**")
        say()
        rows = []
        for r, c in (("dcfr", 1), ("dcfr", 2), ("cfr", 1)):
            for k in ("separated", "level"):
                a, b = cube["see", r, c], cube[k, r, c]
                f = lambda x, y: g41(x) / g41(y)
                h = lambda x, y: np.median((x[:, 3] / x[:, 0]) / (y[:, 3] / y[:, 0]))
                rows.append([r, c, names[k], f"{g41(a):.2f}", f"{g41(b):.2f}", f"**{f(a, b):.2f}**", ci(f, a, b), f"{h(a, b):.2f}", ci(h, a, b)])
        table(["Rule", "Copy", "Control", "Ordinary, 4 over 1", "Control, 4 over 1", "Ratio", "95% interval", "Each game's own, median", "95% interval"], rows)
        say(f"**The same split by whether the shared table has a saddle point** ({PURE.sum()} games with a pure equilibrium at every length, {(~PURE).sum()} where players must mix; read after the fact, as in P1). First copy.")
        say()
        rows = []
        for r in ("dcfr", "cfr"):
            for lab, w in (("must mix", ~PURE), ("pure", PURE)):
                a = cube["see", r, 1][w]
                for k in names:
                    b = cube[k, r, 1][w]
                    f = lambda x, y: g41(x) / g41(y)
                    rows.append([r, lab, names[k], *(e(x) for x in med(b)), f"**{g41(b):.2f}**", ci(g41, b), "" if k == "see" else f"{f(a, b):.2f}", "" if k == "see" else ci(f, a, b)])
        table(["Rule", "Games", "Game", "1 stage", "2", "3", "4", "4 over 1", "95% interval", "Ordinary growth over this one", "95% interval"], rows)
        say(f"Largest relative difference at one stage between the ordinary duel in the lab and the separated one in my solver (the same game there), DCFR: {np.abs(cube['see', 'dcfr', 1][:, 0] / cube['separated', 'dcfr', 1][:, 0] - 1).max():.1e}.")
        say()

# ---- P4
n = read("noise")
if n is not None:
    say("## P4: variance of one traversal's regrets over the signal, exact")
    say()
    n["r_os"], n["r_es"], n["r_oracle"] = n.os / n.signal, n.es / n.signal, n.oracle / n.signal
    c1 = n[n["copy"] == 1]
    step = lambda S: g41(S) ** (1 / 3)
    both = lambda a, b: step(a) / step(b)
    rows = []
    for w, lab in (("all", "all infosets"), ("first", "first decisions only")):
        for p in ("uniform", "cfr100", "cfr100_cur"):
            q = c1[(c1["where"] == w) & (c1["profile"] == p)]
            S = {k: q.pivot(index="seed", columns="stages", values=k).to_numpy() for k in ("r_os", "r_es", "r_oracle")}
            for k, m in (("r_os", "outcome"), ("r_es", "external"), ("r_oracle", "outcome, perfect baseline")):
                assert S[k].shape == (50, 4)
                rows.append([lab, p, m, *(f"{x:,.3g}" for x in med(S[k])), f"**{step(S[k]):.2f}**", ci(step, S[k]), f"{np.median((S[k][:, 3] / S[k][:, 0]) ** (1 / 3)):.2f}", f"{both(S['r_os'], S[k]):.2f}" if k == "r_es" else ""])
    table(["Infosets", "Profile", "Sampling", "1 stage", "2", "3", "4", "Factor per stage", "95% interval", "Each game's own, median", "Outcome's factor over external's"], rows)
    say("**The two halves of the ratio, uniform play:** median variance and signal by length.")
    say()
    rows = []
    for w in ("all", "first"):
        q = c1[(c1["where"] == w) & (c1["profile"] == "uniform")]
        for k, m in (("signal", "signal"), ("os", "variance, outcome"), ("es", "variance, external")):
            S = q.pivot(index="seed", columns="stages", values=k).to_numpy()
            rows.append([w, m, *(e(x) for x in med(S)), f"{step(S):.2f}"])
    table(["Infosets", "", "1 stage", "2", "3", "4", "Factor per stage"], rows)
    j = n[n["copy"] == 2].merge(c1, on=["seed", "stages", "profile", "where"], suffixes=("", "_1"))
    say(f"Second copy, {j.seed.nunique()} games: largest relative difference of a ratio at uniform play {max((j[j['profile'] == 'uniform'][k] / j[j['profile'] == 'uniform'][k + '_1'] - 1).abs().max() for k in ('r_os', 'r_es')):.1e}, at CFR's profiles {max((j[j['profile'] != 'uniform'][k] / j[j['profile'] != 'uniform'][k + '_1'] - 1).abs().max() for k in ('r_os', 'r_es')):.1e}.")
    say()

# ---- P5
x = read("secret")
if x is not None:
    say("## P5: what seeing the other's type from the start is worth, over the payoff range")
    say()
    k = ["twist", "seed", "stages", "copy"]
    a, b = x[x.shown == 0].set_index(k).sort_index(), x[x.shown == 1].set_index(k).sort_index()
    v = pd.DataFrame({"dv": (b.value - a.value) / 2, "err": (a.nash_conv + b.nash_conv) / 2}).reset_index()
    v["bad"] = v.err > 0.01 * v.dv.abs()
    rows = []
    for (w, c), q in v.groupby(["twist", "copy"]):
        S = q.pivot(index="seed", columns="stages", values="dv").to_numpy()
        B = q.pivot(index="seed", columns="stages", values="bad").to_numpy()
        assert S.shape == (50, 4)
        big = S[S[:, 0] >= 0.01]
        rows.append([w, c, *(f"{m:.4f}" for m in med(S)), f"**{g41(S):.2f}**", ci(g41, S), f"{own(S[S[:, 0] > 1e-6]):.2f}", f"{len(big)}: {g41(big):.2f}", int((S[:, 3] < S[:, 0]).sum()), "/".join(str(m) for m in B.sum(0))])
    table(["Strength", "Copy", "1 stage", "2", "3", "4", "4 over 1", "95% interval", "Each game's own, median (Δv at one stage > 1e-6)", "Games with Δv ≥ 0.01 at one stage: their ratio", "Games worth less at 4 than at 1", "Marked games by length"], rows)
    say(f"Largest solver error (both NashConvs, over the range): {v.err.max():.1e}. Largest difference between the two copies of Δv: {(v[(v.twist == 1) & (v['copy'] == 1)].set_index(['seed', 'stages']).dv - v[(v.twist == 1) & (v['copy'] == 2)].set_index(['seed', 'stages']).dv).abs().max():.1e}.")
    say()
    l = read("lp")
    if l is not None:
        m = l.merge(x[x["copy"] == 1], on=["twist", "seed", "stages", "shown"])
        say(f"Exact linear programs on {l.seed.nunique()} games at one to three stages, {len(m)} values: largest difference from UCF's value {(m.v1 - m.value).abs().max():.1e}, from each other {(l.v1 + l.v2).abs().max():.1e}.")
        say()

# ---- P3
q = read("pull")
if q is not None:
    say("## P3: one temperature (0.05) against a scaled one with the same average entropy")
    say()
    q["scaled"] = np.where(q.actions == 2, q.tremble, q.relative)
    q["already"] = np.where(q.actions == 2, q.tremble_already, q.relative_already)
    q["h"] = np.where(q.actions == 2, q.tremble_entropy, q.relative_entropy)
    q["ratio"] = np.where(q.already == 1, np.inf, q.fixed / q.scaled)
    rows = []
    c1 = q[q["copy"] == 1]
    for A, base, top in ((2, 2, 4), (3, 1, 3)):
        w = c1[c1.actions == A]
        P = {k: w.pivot(index="seed", columns="stages", values=k) for k in ("ratio", "fixed", "scaled", "entropy", "h")}
        assert all(p.shape == (50, A == 2 and 4 or 3) for p in P.values())
        for n_ in P["ratio"].columns:
            r = P["ratio"][n_].to_numpy()
            rows.append([A, n_, f"{P['entropy'][n_].median():.3f}", f"{P['fixed'][n_].median():.4f}", f"{P['scaled'][n_].median():.4f}", f"**{np.median(r):.2f}**", ci(np.median, r), f"{P['fixed'][n_].median() / P['scaled'][n_].median():.2f}", int((r > 1).sum()), int(np.isinf(r).sum()), f"{(P['h'][n_] / P['entropy'][n_] - 1).abs().max():.1%}"])
        f = lambda R, a=list(P["ratio"].columns).index(base), b=list(P["ratio"].columns).index(top): np.median(R[:, b]) / np.median(R[:, a])
        R = P["ratio"].to_numpy()
        say(f"Growth of the median ratio, {A} actions, {top} stages over {base}: {f(R):.2f} (95% interval {ci(f, R)}).")
        say()
    table(["Actions", "Stages", "Average entropy", "NashConv, one temperature", "NashConv, scaled", "Median of one / scaled", "95% interval", "Ratio of medians", "Games where scaled is better", "of them, without cost", "Largest mismatch in entropy"], rows)
    say("**Don't quote the 0.41 at one stage (two actions).** On seed 9244 the grid of strengths steps over the weakest match (1/c about 1.48, NashConv 0.0125) and "
        "returns a stronger one (1.21, 0.0705), against the rule. With the weak one the median is 0.45 and the scaled pull wins 7 games. The analysis session found this; "
        "the same could happen at more stages, always in the scaled pull's favour, but too rarely to change the verdict.")
    say()
    old = read("pull-all")
    old = old[old["copy"] == 1].assign(ratio=lambda x: x.fixed / np.where(x.actions == 2, x.tremble, x.relative))
    say("With positions whose winner is already certain counted in the entropy (the first run; one and two stages have none), the medians were " + ", ".join(
        f"{np.median(x.ratio):.2f} (interval {ci(np.median, x.sort_values('seed').ratio.to_numpy())}) with {A} actions at {n_} stages" for (A, n_), x in old.groupby(["actions", "stages"]) if n_ > 2) + ".")
    say()
    say("Two actions, split by the shared table (read after the fact): " + "; ".join(
        f"{lab} " + ", ".join(f"{np.median(c1[(c1.actions == 2) & (c1.stages == n_)].sort_values('seed').ratio.to_numpy()[w]):.2f}" for n_ in (1, 2, 3, 4)) for lab, w in (("players must mix", ~PURE), ("pure equilibrium", PURE))) + " at one to four stages.")
    say()
    j = q[q["copy"] == 2].merge(c1, on=["seed", "stages", "actions"], suffixes=("", "_1"))
    say(f"Second copy, {len(j)} runs at one and two stages: the ratio differs by at most {(j[np.isfinite(j.ratio)].ratio / j[np.isfinite(j.ratio)].ratio_1 - 1).abs().max():.1e}.")
    say()
    t = c1[(c1.actions == 2) & c1.relative.notna()]
    say(f"Two actions at one and two stages, the scaled softmax itself against the least-probability game: median relative difference in NashConv {(t.relative / t.tremble - 1).abs().median():.1e}, over 1% on {int(((t.relative / t.tremble - 1).abs() > 0.01).sum())} of {len(t)} runs, largest {(t.relative / t.tremble - 1).abs().max():.1e}.")
    say()
    u = q[(q["copy"] == 1) & (q.actions == 3)].groupby("stages").relative_off
    say("Three actions, how far the scaled softmax still moved in its last pass, median and largest: " + ", ".join(f"{m:.1e} and {x:.1e} at {n_}" for (n_, m), x in zip(u.median().items(), u.max())) + " stages.")
    say()

(RESULTS / "t31-rest-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")
