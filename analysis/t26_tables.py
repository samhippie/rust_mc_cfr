"""Topic 26: the tables. python analysis/t26_tables.py  ->  results/t26-tables.md"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = []
POLICIES = ["equilibrium", "cfr100", "mmd0.05", "mmd0.0125"]
ROUGH = POLICIES[1:]
B = 10000


def say(x=""):
    OUT.append(x)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def read(name):
    f = RESULTS / f"t26-{name}.csv.gz"
    return pd.read_csv(f) if f.exists() else None


def ci(f, *a, seed=0):
    r, n = np.random.default_rng(seed), len(a[0])
    x = [f(*(y[i] for y in a)) for i in r.integers(0, n, (B if f is np.median else 2000, n))]
    return np.nanquantile(x, [0.025, 0.975])


def iv(f, *a, d=2):
    lo, hi = ci(f, *a)
    return f"{lo:.{d}f} to {hi:.{d}f}"


rho = lambda a, b: spearmanr(a, b).statistic if len(a) > 2 else np.nan
pct = lambda x: f"{100 * np.mean(x):.0f}%"
START = 1e-5                                                                          # of the range: below this a policy is solved already
fam = lambda s: s.str.split("[:+]", regex=True).str[0]

say("# Topic 26: re-solving one turn on games with known answers")
say()
say("NashConv over the payoff range throughout. eta is for payoffs on a range of 2.")
say()

m = read("main")
one = m[m.real_turns <= 1]
m = m[m.real_turns > 1].copy()
m["family"] = fam(m.game)
SIM = ["duel", "goofspiel"]
start = m[m.kind == "start"].set_index(["game", "policy"]).nash_conv
G = sorted(m.game.unique())
info = m.drop_duplicates("game").set_index("game")

t = read("tests")
if t is not None:
    say("## The tests")
    say()
    f = t[t.free.notna()]
    say(f"1. Free solves of one-turn games ({f.game.nunique()} games, {len(f)} starting policies, two seeds each): largest NashConv {f.free.max():.1e}.")
    say(f"2. eta = 1e-6 ({t.game.nunique()} games): largest change of a probability, anchored {t.moved_anchored.max():.1e}, gadget {t.moved_gadget.max():.1e}.")
    c = [x for x in t.columns if x.startswith("plain")]
    say(f"3. Against a plain second implementation ({t[c[0]].notna().sum()} policies on {t[t[c[0]].notna()].game.nunique()} games): largest difference of a probability " + ", ".join(f"{x[6:].replace('_', ' ')}: {t[x].max():.1e}" for x in c) + ".")
    say()

say("## The games and starting policies")
say()
say(f"{len(G)} games with more than one real turn: " + ", ".join(f"{k} {v}" for k, v in info.family.value_counts().items()) + ".")
say()
table(["Starting policy", "NashConv, median", "10% to 90%", f"Games under {START:g} (left out of shares)"],
      [[p, f"{x.median():.1e}", f"{x.quantile(.1):.1e} to {x.quantile(.9):.1e}", int((x < START).sum())] for p in POLICIES for x in [start.xs(p, level="policy")]])
s = m[(m.kind != "start") & (m.kind != "free")]
say(f"Regularised solves: {int(s[s['where'] == 'all'].units.sum())} groups solved, {int(s[s['where'] == 'all'].over.sum())} above the tolerance, largest gap {s.gap.max():.1e}.")
say()


e = read("policies")
e = e[e.policy == "equilibrium"].set_index("game").reindex(G)
say(f"The equilibria: NashConv median {e.nash_conv.median():.1e}, largest {e.nash_conv.max():.1e}. Largest gain of one infoset's change where the opponent comes by more than its slips: 95% of games at most {e.local.quantile(.95):.1e}, "
    f"largest {e.local.max():.1e} ({e.local.idxmax()}). Games with an infoset only reached by slips that is off by over 0.001: {int((e.slips > 0).sum())}.")
say()


def after(policy, kind, eta, where, how="median"):
    x = m[(m.policy == policy) & (m.kind == kind) & (m.eta == eta) & (m["where"] == where)]
    return x.groupby("game").nash_conv.agg(how).reindex(G)


say("## P1: from the equilibrium, only where both players come")
say()
eq = start.xs("equilibrium", level="policy").reindex(G)
rows = []
sim = info.family.reindex(G).isin(SIM).to_numpy()
for name, kind, eta, how in (("anchored", "anchored", 100.0, "median"), ("anchored", "anchored", 10.0, "median"), ("free, median of 5 seeds", "free", np.inf, "median"), ("free, worst of 5", "free", np.inf, "max"), ("free, best of 5", "free", np.inf, "min"), ("gadget", "gadget", 100.0, "median")):
    r = (after("equilibrium", kind, eta, "both", how) - eq).to_numpy()
    ok = r < 1e-3
    rows.append([name, "" if eta == np.inf else f"{eta:g}", f"**{pct(ok)}**", iv(lambda x: 100 * x.mean(), ok * 1.0, d=0) + "%", f"{np.median(r):.1e}", f"{np.quantile(r, .9):.1e}", f"{r.max():.1e}", f"{pct(ok[~sim])} of {(~sim).sum()}", f"{pct(ok[sim])} of {sim.sum()}"])
table(["Solve", "eta", "Games that rise by under 0.001", "95% interval", "Median rise", "90%", "Largest", "Sequential games", "Simultaneous"], rows)
r = lambda how: (after("equilibrium", "free", np.inf, "both", how) - eq)
say(f"Free: {int(((r('min') < 1e-3) & (r('max') >= 1e-3)).sum())} games are under or over the line depending on the seed.")
say()
rows = []
for f, gs in info.groupby("family").groups.items():
    i = [G.index(x) for x in gs]
    rows.append([f, len(i)] + [f"{pct((after('equilibrium', k, e, 'both').to_numpy() - eq.to_numpy())[i] < 1e-3)}, {np.median((after('equilibrium', k, e, 'both').to_numpy() - eq.to_numpy())[i]):.1e}" for k, e in (("anchored", 100.0), ("free", np.inf))])
table(["Family", "Games", "Anchored: share under 0.001, median rise", "Free: the same"], rows)
say("Everywhere instead (nothing gated):")
say()
table(["Solve", "eta", "Games that rise by under 0.001", "Median rise", "90%", "Largest"],
      [[k, "" if e == np.inf else f"{e:g}", pct(r < 1e-3), f"{np.median(r):.1e}", f"{np.quantile(r, .9):.1e}", f"{r.max():.1e}"] for k, e in (("anchored", 10.0), ("anchored", 100.0), ("gadget", 10.0), ("gadget", 100.0), ("free", np.inf))
       for r in [(after("equilibrium", k, e, "all") - eq).to_numpy()]])

say("## P2: what a solve does to the rough policies")
say()


def share(policy, kind, eta, where="all", how="median"):
    a = start.xs(policy, level="policy").reindex(G)
    x = after(policy, kind, eta, where, how) / a
    return x[a >= START], (after(policy, kind, eta, where, how) - a)[a >= START]


rows = []
for p in ROUGH:
    for k, e, w in (("gadget", 100.0, "all"), ("gadget", 10.0, "all"), ("anchored", 100.0, "all"), ("anchored", 10.0, "all"), ("free", np.inf, "all"), ("gadget", 100.0, "both"), ("anchored", 100.0, "both"), ("free", np.inf, "both")):
        x, d = share(p, k, e, w)
        rows.append([p, k, "" if e == np.inf else f"{e:g}", w, len(x), f"**{1 - x.median():.2f}**" if (k, e, w) == ("gadget", 100.0, "all") else f"{1 - x.median():.2f}", iv(lambda y: 1 - np.median(y), x.to_numpy()), pct(d > 1e-6), pct(d > 1e-3), f"{d.max():.1e}"])
table(["Policy", "Solve", "eta", "Where", "Games", "Median cut", "95% interval", "Games that rise", "by over 0.001", "Largest rise"], rows)
rows = []
for f, gs in info.groupby("family").groups.items():
    rows.append([f, len(gs)] + [f"{1 - y.median():.2f} ({pct(d[d.index.isin(gs)] > 1e-6)} rise)" for p in ROUGH for x, d in [share(p, "gadget", 100.0)] for y in [x[x.index.isin(gs)]]])
table(["Family", "Games"] + [f"Gadget 100, {p}: median cut" for p in ROUGH], rows)

NOPASS = "gadget, no opt-out without a decision"
say("The gadget's opt-out for an opponent with no decision in the turn (here it has one; the ML session's rule gives it none), eta 100:")
say()
table(["Policy", "Median cut with it", "without", "Games that rise with it", "without"], [[p, f"{1 - a[0].median():.2f}", f"{1 - b[0].median():.2f}", pct(a[1] > 1e-6), pct(b[1] > 1e-6)] for p in ROUGH for a, b in [(share(p, "gadget", 100.0), share(p, NOPASS, 100.0))]])
c = read("copies")
if c is not None:
    say("CFR after 100 iterations, the game as it is (0) and two copies with exact ties broken:")
    say()
    rows = []
    for n, y in c.groupby("copy"):
        y = y.pivot(index="game", columns=["kind", "eta"], values="nash_conv")
        s0 = y["start"][0]
        rows.append([n] + [f"{1 - (y[k][e] / s0).median():.2f}, {pct(y[k][e] > s0 + 1e-6)} rise" for k, e in (("gadget", 100), ("gadget", 10), ("anchored", 100))])
    table(["Copy", "Gadget 100: median cut", "Gadget 10", "Anchored 100"], rows)
l = read("levels")
if l is not None:
    say("Not in the brief: the gadget's solution (eta 100) played only at some of the turns. The games in which some path has at least three real turns, and the others:")
    say()
    rows = []
    for name, gs in (("3 or more", info.index[info.real_turns >= 3]), ("2", info.index[info.real_turns == 2])):
        for p in ROUGH:
            y = l[(l.policy == p) & l.game.isin(gs)].pivot(index="game", columns="where", values="nash_conv")
            rows.append([name, p, len(y)] + [f"{1 - (y[w] / y.start).median():.2f}, {pct(y[w] > y.start + 1e-6)} rise" for w in ("all", "first", "last", "not the last", "last, then the rest knowing it")])
    table(["Real turns", "Policy", "Games", "All turns: median cut", "First only", "Last only", "All but the last", "Last first, then the rest solved with its values"], rows)

say("## P3: does depth limit it? Share of NashConv left after the gadget at eta 100")
say()
dec, turns = info.decisions.reindex(G), info.real_turns.reindex(G)
sig = info.family.reindex(G) == "signal"
rows = []
for p in ROUGH:
    x, _ = share(p, "gadget", 100.0)
    a = lambda z, k: z.reindex(x.index)[k].to_numpy(float)
    al, sg = np.ones(len(x), bool), sig.reindex(x.index).to_numpy()
    rows.append([p] + [f"**{rho(a(dec, k), x[k]):.2f}** ({iv(rho, a(dec, k), x[k].to_numpy())}), n {k.sum()}" for k in (al, sg)] + [f"{rho(a(turns, k), x[k]):.2f}" for k in (al, sg)]
                + [f"{rho(a(np.log(info.infosets.reindex(G)), k), x[k]):.2f}" for k in (al, sg)])
table(["Policy", "Rank correlation with decisions per game, all", "signal games", "with the most real turns, all", "signal", "with infosets, all", "signal"], rows)
rows = []
for n, gs in turns.groupby(turns).groups.items():
    rows.append([n, len(gs), f"{dec[gs].median():.1f}"] + [f"{x[x.index.isin(gs)].median():.2f}" for p in ROUGH for x, _ in [share(p, "gadget", 100.0)]])
table(["Most real turns", "Games", "Decisions per game, median"] + [f"Share left, {p}" for p in ROUGH], rows)

d = read("duels")
if d is not None:
    say("### P3a: the duels of topic 31, CFR after 100 iterations")
    say()
    rows = []
    P0 = d[d.kind == "start"].pivot(index="seed", columns="stages", values="nash_conv")
    for k, e in (("gadget", 100.0), ("gadget", 10.0), ("anchored", 100.0)):
        x = d[(d.kind == k) & (d.eta == e)].pivot(index="seed", columns="stages", values="nash_conv")
        q = (x / P0)
        f = lambda a, b: np.median(b) / np.median(a)
        rows.append([k, f"{e:g}"] + [f"{q[n].median():.3f}" for n in (2, 3, 4)] + [f"**{f(q[2], q[4]):.2f}**", iv(f, q[2].to_numpy(), q[4].to_numpy())] + [f"{x[n].median():.1e}" for n in (2, 3, 4)] + [f"{(x[n] > P0[n] + 1e-6).sum()}" for n in (2, 3, 4)])
    table(["Solve", "eta", "Share left: 2 stages", "3", "4", "4 over 2", "95% interval", "NashConv left: 2 stages", "3", "4", "Games that rise: 2", "3", "4"], rows)
    say("Before the solve, median NashConv: " + ", ".join(f"{P0[n].median():.1e} at {n}" for n in (2, 3, 4)) + f" stages. Games starting under {START:g}: " + ", ".join(str(int((P0[n] < START).sum())) for n in (2, 3, 4)) + ".")
    say()

if d is not None and "mixes" in d:
    mix = d[(d.stages == 2) & (d.kind == "start")].set_index("seed").mixes
    say(f"Not in the brief: the duels whose two-stage equilibrium hardly mixes (under 0.02 expected decisions without an action at 99%) and the others. Expected mixed decisions, median {mix.median():.2f}, of 4 decisions.")
    say()
    rows = []
    for name, sel in (("hardly mixes", mix.index[mix < 0.02]), ("mixes", mix.index[mix >= 0.02])):
        for k, e in (("gadget", 100.0), ("gadget", 10.0), ("anchored", 100.0)):
            q = (d[(d.kind == k) & (d.eta == e)].pivot(index="seed", columns="stages", values="nash_conv") / P0).loc[sel]
            f = lambda a, b: np.median(b) / np.median(a)
            rows.append([name, len(sel), k, f"{e:g}"] + [f"{q[n].median():.3f}" for n in (2, 3, 4)] + [f"{f(q[2], q[4]):.2f}", iv(f, q[2].to_numpy(), q[4].to_numpy()), int((q[4] > q[2]).sum())])
    table(["Equilibrium", "Games", "Solve", "eta", "Share left: 2 stages", "3", "4", "4 over 2", "95% interval", "Games where 4 is above 2"], rows)

z = read("noise")
if z is not None:
    say("## P4: independent noise on the values after the turn, gadget at eta 100")
    say()
    rows = []
    for p in ROUGH:
        w = z[(z.policy == p) & (z.start >= START)]
        g = 1 - w.groupby(["game", "level"]).nash_conv.median().unstack() / w.groupby("game").start.first().to_numpy()[:, None]
        x0, _ = share(p, "gadget", 100.0)
        med = g.median()
        lv = np.array(sorted(g.columns))
        gone = None
        prev = (None, 1 - x0.median())
        for l in lv:
            if med[l] <= 0:
                gone = l if prev[0] is None else float(np.exp(np.log(prev[0]) + (np.log(l) - np.log(prev[0])) * prev[1] / (prev[1] - med[l])))
                break
            prev = (l, med[l])
        rows.append([p, len(g), f"{1 - x0.median():.2f}"] + [f"{med[l]:.2f} ({iv(np.median, g[l].to_numpy())})" for l in lv] + ["**" + ("over 10" if gone is None else f"{gone:.2f}") + "**", f"{w.groupby('game').noisy.first().median():.2f}"])
    LEVELS = sorted(z.level.unique())
    table(["Policy", "Games", "Median gain, exact values"] + [f"noise {l:g} x NashConv" for l in LEVELS] + ["The median gain is gone at", "Share of noisy entries, median"], rows)
    say(f"Groups above the tolerance: {int(z.over.sum())} of {int(z.units.sum())}.")
    say()

q = read("prior")
if q is not None:
    say("## P5: the solving player's beliefs without the opponent's past play")
    say()
    q["family"] = fam(q.game)
    rows = []
    for eta in (100.0, 10.0):
        for p in POLICIES:
            w = q[(q.policy == p) & (q.eta == eta)].pivot(index="game", columns="weights", values="nash_conv")
            i = q[q.policy == p].drop_duplicates("game").set_index("game").reindex(w.index)
            loss, pok = w.prior - w.post, i.family.isin(["kuhn", "leduc", "signal", "ocp"])
            ok = i.start >= (START if p != "equilibrium" else 0)
            rows.append([p, f"{eta:g}", int(ok.sum()), f"**{rho(i.divergence[ok], loss[ok]):.2f}** ({iv(rho, i.divergence[ok].to_numpy(), loss[ok].to_numpy())})", f"{rho(i.divergence[ok & pok], loss[ok & pok]):.2f}", f"**{pct(loss[ok & pok] > 1e-3)}** of {int((ok & pok).sum())}", pct(loss[ok & pok] < -1e-3), f"{loss[ok & pok].median():.1e}", f"{i.divergence[ok & pok].median():.3f}", *([""] * 2 if p == "equilibrium" else [f"{(1 - w.post / i.start)[ok].median():.2f}", f"{(1 - w.prior / i.start)[ok].median():.2f}"])])
    table(["Policy", "eta", "Games", "Rank correlation of loss and divergence", "poker-type only", "Poker-type games that lose over 0.001", "that win over 0.001", "Median loss there", "Median divergence there (nats)", "Median cut, true beliefs", "chance only"], rows)
    say(f"Groups above the tolerance: {int(q.over.sum())} of {int(q.units.sum())}.")
    say()

if len(one):
    say("## Games in which one turn is the whole game (not in any verdict)")
    say()
    o = one[one["where"] == "all"].groupby(["policy", "kind", "eta"]).nash_conv.median().unstack([1, 2])
    table(["Policy"] + [f"{a}{'' if b in (0, np.inf) else f' {b:g}'}" for a, b in o.columns], [[p] + [f"{x:.1e}" for x in o.loc[p]] for p in POLICIES])

(RESULTS / "t26-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")
