"""Topic 52: P1, what stands beside it, and results/t52-tables.md. Called by `t52_tables.py main`; all definitions are there

Beside the verdict (amendments 13 to 17), none has a line but the pull's: the pull in payoffs in both settings, and if they differ by more than 1.5 times the verdict says "disguises or the
pull's strength, not separated"; the error of `keep` over uniform play's; the same effects without the folds that can't be right; and whether easing's harm is shared: the error of both
seeds' policies averaged (each player's plan by its own reach), eased over kept, beside the single seeds' effect. If all of the harm were luck of the seeds, averaging would remove
part of it; if it is shared, the effect stays."""

import json
import math

import t52_games as S
import t52_runs as R
import t52_tables as T

import numpy as np
import pandas as pd


def cell(x, digits=2):
    low, high = T.band(x)
    return f"{math.exp(np.mean(x)):.{digits}f} ({math.exp(low):.{digits}f} to {math.exp(high):.{digits}f})"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def pair(e):
    return [cell(e.new), cell(e.one), cell(e.new - e.one)]


def check_tables():
    c = pd.read_csv(S.RESULTS / "t52-check.csv")
    yes = lambda x: "yes" if x else "no"                                      # noqa: E731
    out = ["## The first check", "", "Four passes, 800 rounds, two seeds. *Gauge:* what an update gains on its own games over what it gains on others, summed over rounds 710 to 800 and both seeds; in brackets by seed. "
           "*Error:* NashConv of the averaged weights over the payoff range, rounds 700 to 800.", ""]
    out += table(["Games a round", "Width", "Game", "Gauge, new disguises", "Gauge, one", "Error, new", "Error, one", "Uniform play", "Over 5", "Twice the one", "Learned", "Passes"],
                 [[r.games, r.width, r.game, f"**{r.gauge_new:.1f}** ({r.gauge_new_1:.1f}, {r.gauge_new_2:.1f})", f"{r.gauge_one:.1f} ({r.gauge_one_1:.1f}, {r.gauge_one_2:.1f})", f"{r.level_new:.4f}", f"{r.level_one:.4f}", f"{r.uniform:.3f}",
                   yes(r.over), yes(r.twice), yes(r.learned), yes(r.passes)] for r in c.itertuples()])
    return out


def exploring(e, br, error, error2, even, sub):
    """Added after the verdict was seen; no line, and nothing here changes a verdict"""
    out = ["## Exploring, added after the verdict was seen (no lines)", "", "**P1 by other policies.** The verdict uses averaged weights that begin as the weights a part starts with, as at 2v2 and in `t45_learn.py`; after 100 rounds those still have 37% of the weight. "
           "Topic 49's tables began their average empty, which is `fresh` here.", ""]
    rows = []
    for who, column, words in (("avg", "value", "averaged weights (**the verdict's**)"), ("fresh", "value", "averaged weights without the start"), ("last", "value", "last weights"), ("fresh", "second", "without the start, and without the folds")):
        x = T.effects(br, who, column)[0]
        v = T.judge((x.new - x.one).to_numpy())
        rows.append([words, f"{v['factor']:.2f} ({v['low']:.2f} to {v['high']:.2f})", f"{1 / v['factor']:.2f}", v["verdict"]])
    out += table(["Policy", "New over one", "Turned round", "By the same rule"], rows)
    rank = lambda a, b: a.rank().corr(b.rank())                               # noqa: E731
    u = np.log(even.value)
    rows, both = [], pd.concat([(error[w, "keep"] - u).rename("far") for w in ("new", "one")])
    for w, name in (("new", "New disguises"), ("one", "One disguise")):
        far = error[w, "keep"] - u
        up = np.exp(error[w, "pull+share"]) - np.exp(error[w, "keep"])
        near = far <= both.median()
        rows.append([name, f"{rank(far, e[w]):+.2f}", f"{near.sum()} games: {math.exp(e[w][near].mean()):.2f}", f"{(~near).sum()} games: {math.exp(e[w][~near].mean()):.2f}", f"{up.median():.5f}", f"{up.mean():.5f}"])
    out += [f"**Does the effect go with how small the error already is?** *Far:* error of `keep` over uniform play's; the halves are cut at the median of all 40 ({math.exp(both.median()):.3f}).", ""]
    out += table(["", "Rank correlation of far and effect", "Effect, nearer half", "Effect, farther half", "Added error, median", "Added error, mean"], rows)
    gap = (error["new", "keep"] - error["one", "keep"])
    out += [f"Over the games, P1's difference goes with how much farther behind the network is with new disguises: rank correlation {rank(gap, e.new - e.one):+.2f}. In the {(gap < math.log(1.5)).sum()} games where that is under 1.5 times, P1's difference is {math.exp((e.new - e.one)[gap < math.log(1.5)].mean()):.2f}; "
            f"in the others {math.exp((e.new - e.one)[gap >= math.log(1.5)].mean()):.2f}.", ""]
    out += ["**What the folds that can't be right cost,** `signal`: error over the error without them.", ""]
    out += table(["", "New disguises", "One disguise"], [[f"`{b}`", *(cell(sub(error[w, b] - error2[w, b], "signal")) for w in ("new", "one"))] for b in ("keep", "pull+share")])
    c = pd.read_csv(S.RESULTS / "t52-control.csv")
    card = c.game.str.startswith("signal")
    out += ["**The control by kind of game.**", ""]
    out += table(["Four passes over one", "New disguises", "One disguise"], [[words, *(cell(np.log(c.loc[m, f"{w}_avg_{k}"])) for w in ("new", "one"))] for words, m, k in (
        ("All ten", card | True, "plain"), ("All ten, without the folds", card | True, "nofold"), ("`signal`, 5", card, "plain"), ("`signal`, without the folds", card, "nofold"), ("`duel`, 5", ~card, "plain"))])
    return out


def main():
    if not T.test():
        raise SystemExit("the analysis fails its own test")
    setting, names = R.chosen(), S.games()
    jobs = R.main_jobs(setting, names)
    extra = [R.merged(g, w, setting) for g in names for w in R.WEARS]
    assert all(j[0].exists() for j in jobs + extra), "runs are missing"
    trunks, br = (T.read([j for j in jobs if j[1][0] == k]) for k in ("trunk", "branches"))
    mg = T.read(extra)
    control = json.loads((S.HOME / "control.json").read_text())
    kind = pd.Series({g: g.split(":")[0] for g in names})
    (e, by), (n, _) = T.effects(br), T.effects(br, column="second")
    p1, p1n = T.judge((e.new - e.one).to_numpy()), T.judge((n.new - n.one).to_numpy())
    pull = T.pulls(trunks)
    stronger = T.geo(pull.new / pull.one)
    mixed_up = not 1 / T.LINES["pull"] <= stronger <= T.LINES["pull"]
    verdict = p1["verdict"] + ("; disguises or the pull's strength, not separated" if mixed_up and p1["verdict"] != "undecided" else "") + (f"; without the folds that can't be right: {p1n['verdict']}" if p1n["verdict"] != p1["verdict"] else "")
    (S.RESULTS / "t52-verdicts.json").write_text(json.dumps(dict(setting=setting, control=control, P1=p1 | dict(says=verdict), P1_nofold=p1n, pull=dict(new=T.geo(pull.new), one=T.geo(pull.one), ratio=stronger),
                                                                 spread_first_five=json.loads((S.HOME / "spread.json").read_text()), spread_all=T.noise(e.new - e.one)), indent=1))
    even = trunks[trunks.what == "uniform"].groupby("game").agg(value=("value", "first"), second=("second", "first"))
    k = br[(br.part == "second") & (br.what == "avg") & br.t.isin(T.JUDGED)]
    med = lambda c: k[c].groupby([k.game, k.wear, k.branch, k.seed]).median().pipe(np.log).groupby(["game", "wear", "branch"]).mean()       # noqa: E731
    error, error2 = med("value").unstack(["wear", "branch"]), med("second").unstack(["wear", "branch"])
    m = mg[mg.who == "avg"]
    mm = np.log(m.merged.groupby([m.game, m.wear, m.branch]).median()).unstack("branch")
    shared = (mm["pull+share"] - mm["keep"]).unstack("wear")
    gain = mm.unstack("wear")                                               # columns branch, wear
    d = pd.DataFrame(dict(number=range(1, len(names) + 1), kind=kind.loc[names]), index=names)
    for w in R.WEARS:
        d[f"effect_{w}"], d[f"nofold_{w}"], d[f"merged_{w}"] = np.exp(e[w]), np.exp(n[w]), np.exp(shared[w])
        for s in (1, 2):
            d[f"effect_{w}_{s}"] = np.exp(by.xs((w, s), level=("wear", "seed")))
        d[f"kept_{w}"], d[f"eased_{w}"], d[f"pull_{w}"] = np.exp(error[w, "keep"]), np.exp(error[w, "pull+share"]), pull[w]
    d["difference"], d["uniform"] = np.exp(e.new - e.one), even.value
    d.rename_axis("game").to_csv(S.RESULTS / "t52-effects.csv", float_format="%.6g")
    everything = [R.trunk(g, w, setting, 4) for g in names[:R.CONTROL] for w in R.WEARS]
    pd.concat([trunks.assign(part="trunk", branch=""), br, T.read(everything), T.read(R.check_jobs())]).query("what != 'spread' or t % 50 == 0").to_csv(S.RESULTS / "t52-runs.csv.gz", index=False, float_format="%.9g")
    mg.to_csv(S.RESULTS / "t52-merged.csv", index=False, float_format="%.9g")

    out = ["# Topic 52, tables", "", "Written by `experiments/t52_tables.py main`; how every number is made is described there. *Error:* NashConv over the payoff range, mean over 64 disguises no training has seen (with one disguise, that one), averaged weights. "
           "*Effect:* error of the eased branch over that of the kept one, above 1 easing hurts. *Band:* 90%, over the games.", ""]
    out += ["## Verdicts", ""]
    out += table(["", "Result", "Lines", "Verdict"], [
        ["**First check**", f"{setting[0]} games a round, width {setting[1]}", "gauge over 5, twice that with one disguise, error at most half of uniform play's", "**passes**"],
        ["**Control.** Four passes over one, new disguises", f"{control['ratio']:.2f} ({control['low']:.2f} to {control['high']:.2f})", "shows it from 1.3, doesn't up to 1.05", f"**{control['verdict']}**"],
        ["**P1.** Effect with new disguises over effect with one", f"{p1['factor']:.2f} ({p1['low']:.2f} to {p1['high']:.2f}); {p1['direction']}", "holds from 1.5 to either side, against up to 1.15", f"**{verdict}**"],
        ["P1 without the folds that can't be right", f"{p1n['factor']:.2f} ({p1n['low']:.2f} to {p1n['high']:.2f})", "the same", p1n["verdict"]]])
    out += ["## Easing's effect", ""]
    sub = lambda x, f: x[kind.loc[x.index] == f]                              # noqa: E731
    rows = [["All 20 games", *pair(e)], ["`signal`, 10", *pair(sub(e, "signal"))], ["`duel`, 10", *pair(sub(e, "duel"))], ["All, without the folds that can't be right", *pair(n)], ["`signal`, the same", *pair(sub(n, "signal"))],
            ["All, last weights", *pair(T.effects(br, "last")[0])], ["All, average without the weights a part starts with", *pair(T.effects(br, "fresh")[0])]]
    out += table(["", "New disguises", "One disguise", "P1's difference"], rows)
    out += [f"Games hurt by easing: {(e.new > 0).sum()} of 20 with new disguises, {(e.one > 0).sum()} with one. Easing is worse with new disguises in {(e.new > e.one).sum()} of 20. Spread of ln between games: effect {e.new.std():.2f} and {e.one.std():.2f}, "
            f"difference {(e.new - e.one).std():.2f}. Spread between a game's two seeds: {by.unstack('seed').xs('new', level='wear').diff(axis=1)[2].std() / math.sqrt(2):.2f} and {by.unstack('seed').xs('one', level='wear').diff(axis=1)[2].std() / math.sqrt(2):.2f}.", ""]
    out += ["## Errors, the pull's strength, and how far training has come", "", "Geometric means over the 20 games. *Pull in payoffs:* 0.1 times the spread of the advantages, rounds 701 to 800 of the trunk, payoffs from -1 to 1.", ""]
    lv, lv2 = T.levels(trunks).groupby(["game", "wear"]).mean().unstack("wear"), T.levels(trunks, column="second").groupby(["game", "wear"]).mean().unstack("wear")
    g = lambda x: f"{math.exp(x.mean()):.4f}"                                 # noqa: E731
    over = lambda x, u: f"{math.exp((x - np.log(u)).mean()):.3f}"             # noqa: E731
    out += table(["", "New disguises", "One disguise", "New over one"], [
        ["Pull in payoffs", f"{T.geo(pull.new):.4f}", f"{T.geo(pull.one):.4f}", f"{stronger:.2f}"],
        ["Error, trunk", g(lv.new), g(lv.one), cell(lv.new - lv.one)],
        *[[f"Error, `{b}`", g(error["new", b]), g(error["one", b]), cell(error["new", b] - error["one", b])] for b in ("keep", "pull+share")],
        ["`keep` over uniform play", over(error["new", "keep"], even.value), over(error["one", "keep"], even.value), ""],
        *[[f"Error without the folds, `{b}`, `signal`", g(sub(error2["new", b], "signal")), g(sub(error2["one", b], "signal")), cell(sub(error2["new", b] - error2["one", b], "signal"))] for b in ("keep", "pull+share")],
        *[[f"Error, `{b}`, `signal`", g(sub(error["new", b], "signal")), g(sub(error["one", b], "signal")), cell(sub(error["new", b] - error["one", b], "signal"))] for b in ("keep", "pull+share")]])
    out += ["## Is easing's harm shared by the seeds? (exploring)", "", "*Averaged:* one policy from both seeds' averaged weights, each player's plans averaged, under the same disguise.", ""]
    out += table(["", "New disguises", "One disguise"], [
        ["Effect in single seeds", cell(e.new), cell(e.one)], ["Effect in both seeds averaged", cell(shared.new), cell(shared.one)],
        *[[f"Error of the average over the single seeds', `{b}`", cell(gain[b, "new"] - error["new", b]), cell(gain[b, "one"] - error["one", b])] for b in ("keep", "pull+share")]])
    out += exploring(e, br, error, error2, even, sub)
    out += ["## Control, by game", ""]
    c = pd.read_csv(S.RESULTS / "t52-control.csv")
    out += table(["Game", "New disguises", "without the folds", "last weights", "One disguise", "without the folds", "last weights"], [[r[0], *(f"{x:.2f}" for x in r[1:])] for r in c.itertuples(index=False)] + [["**geometric mean**", *(f"**{T.geo(c[x]):.2f}**" for x in c.columns[1:])]])
    out += check_tables()
    out += ["## Game by game", ""]
    walk = pd.read_csv(S.TABLE).set_index("game")
    out += table(["", "Game", "Places", "Mixing places", "Effect, new (seeds)", "Effect, one (seeds)", "Difference", "Kept, new", "Kept, one", "Uniform"],
                 [[r.number, g, walk.infosets[g], walk.mix_places[g], f"{r.effect_new:.2f} ({r.effect_new_1:.2f}, {r.effect_new_2:.2f})", f"{r.effect_one:.2f} ({r.effect_one_1:.2f}, {r.effect_one_2:.2f})", f"{r.difference:.2f}", f"{r.kept_new:.4f}", f"{r.kept_one:.4f}", f"{r.uniform:.3f}"] for g, r in d.iterrows()])
    (S.RESULTS / "t52-tables.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
