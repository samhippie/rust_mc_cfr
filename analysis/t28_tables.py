"""Topic 28's tables: results/t28-tables.md from the committed .csv.gz files alone

    python analysis/t28_tables.py

Reads results/t28-{reference,mixing,g,g-root,beliefs,hiding,first,groups,controls,swaps-summary,concentration,confirm,
near-ties,kinds,bounds,top}.csv.gz
(written by experiments/t28_reference.py and t28_runs.py). Payoffs in [-1, 1]; NashConv is the sum of both players'
best-response values in payoff units, G is given over the range of 2 as topic 12 does.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(os.environ.get("T28_RESULTS", Path(__file__).resolve().parent.parent / "results"))
GAMES = ["e7", "e8", "e9", "e10"]
POLICIES = ["s205", "s206", "annealed"]
ALPHA = ["s205", "s206"]
README = {"s205": 0.01903813301597726, "s206": 0.021670335432152833, "annealed": 0.09596147986107365}


def read(name):
    return pd.read_csv(RES / f"t28-{name}.csv.gz")


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(v)
    a = abs(v)
    return "0" if a == 0 else f"{v:.2e}" if a < 1e-3 or a >= 1e5 else f"{v:.4f}" if a < 1 else f"{v:.3f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows] + [""]


def merged_shares(gr, ref, column="nc_replaced"):
    """Per (policy, set): the share of the policy's NashConv that the replacement removes, all four endgames"""
    t12 = gr[gr.ref == "t12"]
    use = pd.concat([gr[gr.ref == ref], t12[~t12.game.isin(gr[gr.ref == ref].game)]]) if ref != "t12" else t12
    a = use.groupby(["policy", "set"])[[column, "nc_policy"]].sum()
    return 1 - a[column] / a.nc_policy


def main():
    out = ["# Topic 28: tables", "", "Written by `analysis/t28_tables.py` from `results/t28-*.csv.gz`. Payoffs in [−1, 1]; NashConv in payoff units (the sum of both "
           "best-response values); G over the range of 2.", ""]
    gr = read("groups")
    base = gr[(gr.ref == "t12") & (gr["set"] == "all")].set_index(["policy", "game"])

    out += ["## NashConv per policy and endgame", ""]
    rows = []
    for p in POLICIES:
        v = [base.nc_policy[p, g] for g in GAMES]
        rows.append([p] + v + [np.mean(v), README[p], f"{abs(np.mean(v) - README[p]):.1e}"])
    rows.append(["reference (completed t12)"] + [base.nc_ref["s205", g] for g in GAMES] + [np.mean([base.nc_ref["s205", g] for g in GAMES]), None, None])
    out += table(["policy"] + GAMES + ["mean of four", "README.json", "difference"], rows)

    mx = read("mixing")
    out += ["How each strategy mixes over infosets with a choice, weighted by its own self-play reach, four endgames together:", ""]
    a = mx.assign(**{c: mx[c] * mx.reach for c in ("top_0.99", "second_0.25", "second_0.1")}).groupby("label")[["reach", "top_0.99", "second_0.25", "second_0.1"]].sum()
    out += table(["strategy", "top action at least 0.99", "second at least 0.25", "second at least 0.1"], [[p] + [a.loc[p, c] / a.reach[p] for c in ("top_0.99", "second_0.25", "second_0.1")] for p in ["t12"] + POLICIES])

    ref = read("reference")
    out += ["## The reference where its own player never goes", "",
            "Off: own reach in the solved strategy under the cut. `off only` replaces just the policy's off rows; `least` is the best a solver found for those rows "
            "(100 passes, an upper estimate of the minimum). Gain: the best response's gain over the reference's rows at the off infosets, weighted by the policy's own reach.", ""]
    r = ref[ref.ref == "t12"]
    out += table(["endgame", "cut", "policy", "share of self-play reach off", "share of reach against the BR off", "gain, t12's rows", "gain, completed", "NashConv", "off only: t12's rows",
                  "off only: completed", "off only: least"],
                 [[a.game, f"{a.off_below:g}", a.policy, a.reach_self_off / a.reach_self, a.reach_br_off / a.reach_br, a.gain_raw, a.gain_completed, a.nc_policy, a.nc_off_raw, a.nc_off_completed, a.nc_off_least]
                  for a in r.itertuples()])
    out += [f"Whole seat swapped in, one at a time: NashConv is the two halves' sum in every row (largest difference {ref[['seat1_check', 'seat2_check']].max().max():.1e}). "
            f"Completing a solved strategy moves its own NashConv by at most {(ref.nc_completed - ref.nc_ref).abs().max():.1e}.", ""]

    g = read("g")
    out += ["## P1: what seeing the hidden set is worth", "", "The seeing player knows the opponent's set from its first decision (topic 12's G(team, 0)). Honest and seeing: best responses, payoff units.", ""]
    e = g[(g.sets > 1)]
    out += table(["endgame", "opponent's strategy", "seeing player", "honest BR", "seeing BR", "G over the range", "NashConv", "opponent gives away to the honest BR"],
                 [[a.game, a.label, f"P{a.player}", a.honest_br, a.seeing_br, a.G_range, a.nash_conv,
                   a.honest_br - g[(g.game == a.game) & (g.label == "t12") & (g.player == a.player)].honest_br.iloc[0]] for a in e.itertuples()])
    root = read("g-root")
    world = ["Protect", "Refresh", "Ice Beam"]
    p1 = root[root.action < 10]
    acts = ["Hydro Pump", "Earthquake", "HP Flying", "Dragon Dance", "switch"]
    out += ["e10, P1's first decision against each P2, by Swampert's fourth move: the seeing best response's value of each action, what the honest best response gets in that world, and the world's part of G.", ""]
    rows = []
    for lab in ["t12"] + POLICIES:
        for k in range(3):
            w = p1[(p1.label == lab) & (p1.set == k)].sort_values("action")
            rows.append([lab, world[k]] + list(w.value_seeing) + [w.value_honest_set.iloc[0], acts[int(w.honest_root.iloc[0])], w.G_term_range.iloc[0]])
    out += table(["P2", "world"] + acts + ["honest BR here", "honest BR's first action", "part of G"], rows)
    p2 = root[root.action >= 10]
    acts2 = ["Thunderbolt", "Substitute", "Baton Pass", "HP Ice", "switch"]
    out += ["e10, P2's (Zapdos) first decision by its own Swampert's fourth move:", ""]
    out += table(["P2", "world"] + acts2, [[lab, world[k]] + [f"{v:.3f}" for v in p2[(p2.label == lab) & (p2.set == k)].sort_values("action").sigma_p1]
                                           for lab in ["t12", "w6000", "plain"] + POLICIES for k in range(3)])

    be = read("beliefs")
    out += ["What P1 knows of P2's set at its own (d+1)th choice, against each P2 (averages over P1's visits in that strategy's self-play), and what seeing the set is worth from that choice on. "
            "`known`: share of the visits where one set has at least 0.95. Pokesim's own G for `s205` on e10 is 6.4508e-2, 7.7760e-3 and 7.7704e-3 of the range.", ""]
    out += table(["endgame", "strategy", "choice", "G from here, of the range", "probability of the likeliest set", "known"],
                 [[r.game, r.label, r.choice_depth + 1, r.G_from_here_range, r.likeliest_set, r.reach_set_known] for r in be[(be.player == 1) & be.label.isin(["t12"] + POLICIES)].itertuples()])
    h = read("hiding")
    out += ["Post hoc, e10: P2's first decision (Zapdos's, one row per hidden set) and its later play apart. `given away`: how far P1's honest best response is above its value against the reference.", ""]
    out += table(["policy", "P2", "honest BR", "given away", "seeing BR", "G over the range"], [[r.policy, r.P2, r.honest_br, r.given_away, r.seeing_br, r.G_range] for r in h.itertuples()])
    fi = read("first")
    out += ["Post hoc: the opponent's best-response value of its own first actions, against the annealed policy, against it with its first decision taken from the reference, and against the reference. "
            "Per hidden set of the opponent where it has one.", ""]
    f = fi[(fi.policy == "annealed") & fi.game.isin(["e9", "e10"])]
    out += table(["endgame", "learner", "opponent's infoset", "opponent's action", "the learned policy plays it", "the reference plays it", "vs annealed", "vs annealed, first decision replaced", "vs reference"],
                 [[r.game, f"P{r.learner}", r.opponent_infoset, r.action, f"{r.learned_row_of_opponent:.3f}", f"{r.reference_row_of_opponent:.3f}", r.br_value_vs_learned, r.br_value_first_replaced, r.br_value_vs_reference] for r in f.itertuples()])

    out += ["## P2 and P3: replacing classes of decisions", "", "Share of the policy's NashConv (mean of the four endgames) removed by taking the set from the reference; `reverse`: the learned rows of the set put "
            "into the reference, as a share of the policy's NashConv.", ""]
    sh, rev = merged_shares(gr, "t12"), None
    a = gr[gr.ref == "t12"].groupby(["policy", "set"])[["nc_reverse", "nc_policy", "reach_self", "reach_self_all", "reach_br", "reach_br_all", "infosets", "nc_ref"]].sum()
    rev = (a.nc_reverse - a.nc_ref) / a.nc_policy
    names = ["certain", "mix", "both", "between", "off", "on", "all", "certain-any", "mix-any", "certain+off"]
    out += table(["set", "infosets"] + [f"{p}: removed" for p in POLICIES] + [f"{p}: reverse" for p in POLICIES] + [f"{p}: share of self-play reach" for p in POLICIES],
                 [[n, int(a.infosets["s205", n])] + [sh[p, n] for p in POLICIES] + [rev[p, n] for p in POLICIES] + [a.reach_self[p, n] / a.reach_self_all[p, n] for p in POLICIES] for n in names])
    out += ["The same per endgame (share removed):", ""]
    b = gr[gr.ref == "t12"].set_index(["policy", "set", "game"])
    out += table(["policy", "set"] + GAMES, [[p, n] + [1 - b.nc_replaced[p, n, q] / b.nc_policy[p, n, q] for q in GAMES] for p in POLICIES for n in ["certain", "mix", "both", "between", "off"]])

    out += ["Random controls. The share the set removes against random sets of the same reach.", ""]
    c = read("controls")
    rows = []
    for (p, n, how), d in c.groupby(["policy", "set", "control"], sort=False):
        per = d.pivot(index="draw", columns="game", values="nc_replaced")[GAMES].sum(axis=1)
        nc = sum(base.nc_policy[p, q] for q in GAMES)
        s = 1 - per / nc
        tot = d.groupby("game")[["reach", "reach_wanted", "overlap_reach"]].mean().sum()
        rows.append([p, n, how, len(s), sh[p, n], s.mean(), s.quantile(0.05), s.quantile(0.95), sh[p, n] / s.mean(), tot.reach / tot.reach_wanted, tot.overlap_reach / tot.reach_wanted])
    order = {x: i for i, x in enumerate(POLICIES + ["certain", "mix", "both"])}
    rows.sort(key=lambda r: (order[r[1]], order[r[0]]))
    out += table(["policy", "set", "matched on", "draws", "set removes", "random: mean", "5%", "95%", "set / mean", "reach got / wanted", "overlap with the set"], rows)

    out += ["With other references. Shares removed; e7 and e9 keep t12 except under `tremble`. `t12's sets` keeps the classes of the completed t12.", ""]
    rows = []
    for rf in ["t12", "w6000", "plain", "R", "R25", "ucf", "e16", "mean", "tremble"]:
        s1, s2 = merged_shares(gr, rf), merged_shares(gr, rf, "nc_replaced_t12_sets")
        rows.append([rf] + [s1[p, n] for n in ("certain", "mix") for p in POLICIES] + [s2[p, n] for n in ("certain", "mix") for p in POLICIES])
    out += table(["reference"] + [f"{n}, {p}" for n in ("certain", "mix") for p in POLICIES] + [f"{n}, {p}, t12's sets" for n in ("certain", "mix") for p in POLICIES], rows)

    conc = read("concentration")
    out += ["## P4: how concentrated the fault is", "", "Infosets with a choice ranked by fault per unit of reach; the share of the summed positive fault in the worst ones holding 10% of the reach (1%, 5% and 20% beside it). "
            "`blur-…`: the reference blurred towards uniform play to the policy's NashConv, a null.", ""]
    m = conc[(conc.ref == "t12") & (conc.scope == "all four")]
    out += table(["policy", "reach", "1%", "5%", "10%", "20%", "10%, net fault", "infosets in the 10%", "summed positive fault", "net fault"],
                 [[r["policy"], r["reach"], r["share_0.01"], r["share_0.05"], r["share_0.1"], r["share_0.2"], r["net_share_0.1"], int(r["infosets_0.1"]), r["fault_positive"], r["fault_net"]] for _, r in m.iterrows()])
    out += ["The 10% share per endgame, and with other references (all four endgames):", ""]
    q = conc[(conc.ref == "t12") & conc.policy.isin(POLICIES)].pivot_table(index=["policy", "reach"], columns="scope", values="share_0.1")
    out += table(["policy", "reach"] + GAMES, [[p, rr] + [q.loc[(p, rr), x] for x in GAMES] for p in POLICIES for rr in ("reach_self", "reach_br")])
    q = conc[(conc.scope == "all four") & conc.policy.isin(POLICIES)].pivot_table(index=["ref", "reach"], columns="policy", values="share_0.1")
    out += table(["reference", "reach"] + POLICIES, [[rf, rr] + [q.loc[(rf, rr), p] for p in POLICIES] for rf, rr in q.index])

    cf = read("confirm")
    out += ["Faults need not add up, so the same sets swapped whole: the share of NashConv (all four endgames) each removes. `top k`: the policy's k largest single faults. The sets by the reference's second action, "
            "by self-play reach, by the reference opponent's absence and the first decisions are post hoc.", ""]
    a = cf.groupby(["ref", "set", "policy"], sort=False)[["infosets", "fault_positive", "nc_policy", "nc_replaced"]].sum()
    a["removed"] = 1 - a.nc_replaced / a.nc_policy
    pos = {p: m[(m.policy == p) & (m.reach == "reach_self")].fault_positive.iloc[0] for p in POLICIES}
    names = list(dict.fromkeys(cf["set"]))
    out += table(["set"] + [f"{p}: infosets" for p in POLICIES] + [f"{p}: removed" for p in POLICIES] + [f"{p}: share of the positive fault" for p in POLICIES] + [f"{p}: removed, w6000 / plain" for p in POLICIES],
                 [[x] + [int(a.infosets["t12", x, p]) for p in POLICIES] + [a.removed["t12", x, p] for p in POLICIES] + [a.fault_positive["t12", x, p] / pos[p] for p in POLICIES] +
                  [f"{a.removed['w6000', x, p]:.3f} / {a.removed['plain', x, p]:.3f}" for p in POLICIES] for x in names])
    q = cf[cf.ref == "t12"].assign(removed=lambda d: 1 - d.nc_replaced / d.nc_policy).pivot(index=["policy", "set"], columns="game", values="removed")
    out += ["The same per endgame:", ""]
    out += table(["policy", "set"] + GAMES, [[p, x] + [q.loc[(p, x), g_] for g_ in GAMES] for p in POLICIES for x in names if not x.startswith("top") or x in ("top 1", "top 10")])

    n = read("near-ties")
    out += ["## P5: near-ties, and the fault by class", "", "Certain infosets split by how much less the second action is worth (per visit, against the reference opponent). Shares of the policy's reach and of its summed positive fault; "
            "`stray`: probability off the reference's top action, weighted by self-play reach.", ""]
    s = n[(n.ref == "t12") & (n.scope == "all four")]
    out += table(["policy", "set", "infosets", "self-play reach", "reach against the BR", "share of the positive fault", "share of the net fault", "stray"],
                 [[r.policy, r.set, r.infosets, r.reach_self_share, r.reach_br_share, r.fault_share, r.fault_net_share, r.stray] for r in s.itertuples()])
    out += ["The near-ties' (1e-3) share of the positive fault with other references:", ""]
    q = n[(n.scope == "all four") & (n.set == "near-tie")].pivot(index="ref", columns="policy", values="fault_share")
    out += table(["reference"] + POLICIES, [[rf] + [q.loc[rf, p] for p in POLICIES] for rf in q.index])

    k = read("kinds")
    out += ["## Where the fault sits", ""]
    for by, title in (("game/player/cls", "By endgame, seat and class"), ("game/choice_depth", "By endgame and choice depth"), ("cls/choice_depth", "By class and choice depth"), ("reach_bin", "By reach against the best response")):
        d = k[k.by == by]
        tot = d.groupby("policy")[["fault_positive", "reach_br"]].sum()
        keys = list(dict.fromkeys(d.key))
        piv = {(r.policy, r.key): r for r in d.itertuples()}
        rows = []
        for key in keys:
            row = [key]
            for p in POLICIES:
                r = piv.get((p, key))
                row += [r.fault_positive / tot.fault_positive[p], r.reach_br / tot.reach_br[p]] if r else [0.0, 0.0]
            if max(row[1::2]) >= 0.01 or by == "reach_bin":
                rows.append(row)
        out += [f"{title}: share of the policy's summed positive fault, and of its reach against the best response" + ("" if by == "reach_bin" else " (rows with at least 1% of some policy's fault)") + ".", ""]
        out += table(["key"] + [f"{p}: {x}" for p in POLICIES for x in ("fault", "reach")], rows)

    su, bo = read("swaps-summary"), read("bounds")
    out += ["## The swap test's own checks", "", f"{len(su)} runs. Largest difference from brute force (one full best response per swap, 40 infosets a run): {su.brute_force_difference.max():.1e}. "
            f"The bound was below the exact fault by at most {su.bound_below_fault.max():.1e}.", ""]
    x = su[su.ref == "t12"]
    out += table(["endgame", "policy", "NashConv", "blur rate", "faults above 1e-9", "sum of faults", "positive", "negative", "sum of bounds"],
                 [[r["game"], r["policy"], r["nash_conv"], r["blur_rate"], int(r["with_fault_1e-9"]), r["fault_sum"], r["fault_positive"], r["fault_negative"], r["bound_sum"]] for _, r in x.iterrows()])
    out += ["How close the linear bound is (all four endgames, infosets with a bound above 1e-9):", ""]
    out += table(["policy", "reference", "infosets", "sum of faults / sum of bounds", "median fault / bound", "10th percentile", "top 1,000 by bound: ratio of sums", "top 20 shared"],
                 [[r.policy, r.ref, r.infosets_with_bound, r.fault_there / r.bound_sum, r.median_ratio, r.q10_ratio, r.top1000_ratio_of_sums, r.top20_overlap] for r in bo[bo.ref == "t12"].itertuples()])

    t = read("top")
    out += ["## The worst infosets in game terms", "", "Per policy the eight largest faults over all endgames. Rows: the learned probability vs the reference's, and the action's value per visit against the reference opponent (`no value`: that opponent goes there with probability under 1e-6).", ""]
    for p in POLICIES:
        d = t[t.policy == p].sort_values("fault", ascending=False).head(8)
        out += [f"**{p}**", ""] + table(["endgame", "who", "before", "class", "fault", "reach against the BR", "rows"], [[r.game, r.who, r.before, r.cls, r.fault, r.reach_br, r.rows] for r in d.itertuples()])
    (RES / "t28-tables.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8", newline="\n")
    print("wrote", RES / "t28-tables.md")


if __name__ == "__main__":
    main()
