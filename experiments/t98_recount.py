"""Topic 98, "Does the weak pull's run foretell what the strong pull will bring?", the coordinator's reading by the plan and its amendments, written before any run of the topic. Own count (b12_lib), nothing from the helper
    python t98_recount.py forecast    once the tables at 0.1 are there and before any network runs: the 16 forecasts -> results/t98-forecast.csv, to be committed
    python t98_recount.py             the reading, from that file and the networks (seeds 3 and 4)
    python t98_recount.py try         both on stand-ins, writing nothing to results: the stored table at 0.045 for the one at 0.1, the stored P for the new P, and for S the stored table. Its words mean nothing
ERROR: exact, both seats, payoffs of range 2, averaged weights, mean of passes 800, 900, 1,000 within a run. OPEN: what a perfect answer wins that may only use moves played with 0.1% or more. HIDDEN: the rest. Seeds of an error by geometric mean, 90% t-band on logs over games.
TABLE'S NUMBER at a pull: its open error, the lower of its two seeds (amendment: three stored tables lost moves in one seed). The plan's own wording (whole error, mean of seeds) stands beside it.
FORECAST = open error of the stored P (mean of seeds 1 and 2) + the table's number at 0.1 less that at 0.045, not under 0. RIVAL = the table's number at 0.1.
LINE 1: high (7) S over P at most 0.67, band under 1; low (5) at least 1.1, band over 1. Signs beside it. LINE 2, all 16: S over forecast 0.7 to 1.4 and spread (standard deviation of the log) at most 0.4.
LINE 3: spread of ln(S over forecast) over that of ln(S over rival), each with a factor for each kind, games drawn anew inside their kind 4,000 times: at most 0.8 with the band under 1 = P's run says more; at least 1 = P's run wasn't shown to help; else not told apart"""
import csv, os, sys
import numpy as np
import b12_lib as L
MODE = (sys.argv[1:] or [""])[0]; TRY = MODE == "try"; assert MODE in ("", "try", "forecast"); D = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; OLD, NEW = D + "t72/", D + "t98/parts/"; OUT = "../results/t98-forecast.csv" if not TRY else os.environ["TEMP"] + "/t98-try.csv"
NAMES = [f"leduc_ranks_5_suits_1_rounds_1_bets_2_cap_3_skew_0.5_{s}_noise_0.14_{s}" for s in (28120, 54492, 54858, 67190, 70745, 89593, 93884, 98152)] + [f"liars_dice_3_skew_0.5_{s}_noise_0.02_{s}" for s in (30727, 45350, 56246, 64134, 64991, 71988, 96749, 98223)]
HIGH, LOW = {"67190", "89593", "93884", "98152", "71988", "96749", "98223"}, {"28120", "54492", "70745", "45350", "64991"}; short = lambda n: n.split("_")[-1]; cls = lambda n: "high" if short(n) in HIGH else "low" if short(n) in LOW else "between"; kind = lambda n: "dice" if "dice" in n else "poker"


def answer(g, q, may):
    """what the best answer among the moves `may` wins from q over q's own play, both seats"""
    q = np.where(g.ok, q, 0); c = g.chances(q); come = [x.prod(1) for x in c]; root = g.n * g.A; tot = 0.
    for p in (0, 1):
        on = (g.way[p] < root).sum(1); last = np.where(on > 0, g.way[p][np.arange(g.N), np.maximum(on - 1, 0)], root); w = g.luck * come[1 - p] * g.pay * (1 - 2 * p); T = np.bincount(last, w, root + 1); mine = np.flatnonzero(g.seat == p)
        for k in range(g.step[mine].max(), -1, -1): at = mine[g.step[mine] == k]; np.add.at(T, np.where(g.before[at] < 0, root, g.before[at]), np.where(may[at], T[:-1].reshape(g.n, g.A)[at], -np.inf).max(1))
        tot += T[-1] - (w * come[p]).sum()
    return tot


def errors(g, stem, alpha, who="avg", seeds=(1, 2)):
    """-> [whole, hidden] by seed"""
    o, x = L.plays(stem, g); assert o["alpha"] == alpha and (o["share"], o["games"], o["every"], o["avg_from"]) == (.05, 49880, 100, 200), (stem, o); assert sorted({s for _, s, _ in x}) == list(seeds), (stem, sorted({s for _, s, _ in x})); r = []
    for s in seeds: z = np.array([(answer(g, q, g.ok), answer(g, q, g.ok & (q >= 1e-3)), 2 * g.loss(q)[0]) for q in (x[who, s, t] for t in (800, 900, 1000))]); assert abs(z[:, 0] - z[:, 2]).max() < 1e-9; r.append((z[:, 0].mean(), (z[:, 0] - z[:, 1]).mean()))
    return np.array(r)


def forecast():
    rows = []
    for n in NAMES:
        g = L.Game(f"{OLD}games/{n}.json"); P = errors(g, f"{OLD}parts/{n}-net", .045); T = errors(g, f"{OLD}parts/{n}-table", .045); U = errors(g, f"{NEW}{n}-T01", .1) if not TRY else 1.8 * T; op = lambda x: x[:, 0] - x[:, 1]; a, b = op(T).min(), op(U).min()
        rows.append(dict(game=n, kind=kind(n), side=cls(n), P_1=P[0, 0], P_2=P[1, 0], share_1=P[0, 1] / P[0, 0], share_2=P[1, 1] / P[1, 0], open=op(P).mean(), table_045=a, table_1=b, forecast=op(P).mean() + max(b - a, 0), rival=b, table_045_whole_1=T[0, 0], table_045_whole_2=T[1, 0], table_1_whole_1=U[0, 0], table_1_whole_2=U[1, 0], **{f"table_{k}_share_{i + 1}": x[i, 1] / x[i, 0] for k, x in (("045", T), ("1", U)) for i in (0, 1)}, forecast_plan=op(P).mean() + max(U[:, 0].mean() - T[:, 0].mean(), 0), rival_plan=U[:, 0].mean()))
    with open(OUT, "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: v if isinstance(v, str) else f"{v:.17g}" for k, v in r.items()} for r in rows)
    for r in rows: print(f"{r['kind']:5s} {short(r['game'])} {r['side']:7s} stored P {(r['P_1'] * r['P_2']) ** .5:.4f}, open {r['open']:.4f} | table at 0.045 {r['table_045']:.4f}, at 0.1 {r['table_1']:.4f} (whole: {r['table_045_whole_1']:.4f} {r['table_045_whole_2']:.4f}, {r['table_1_whole_1']:.4f} {r['table_1_whole_2']:.4f}) | FORECAST {r['forecast']:.4f}, over the stored P {r['forecast'] / (r['P_1'] * r['P_2']) ** .5:.2f} | rival {r['rival']:.4f} | by the plan's wording {r['forecast_plan']:.4f}, {r['rival_plan']:.4f}")
    print("tables with a hidden share of 0.3 or more (whole error of that seed):", [(short(r["game"]), pull, s, round(r[f"table_{pull}_share_{s}"], 2), round(r[f"table_{pull}_whole_{s}"], 4)) for r in rows for pull in ("045", "1") for s in (1, 2) if r[f"table_{pull}_share_{s}"] >= .3])
    lg = lambda s: np.exp(np.mean([np.log(r["forecast"] / (r["P_1"] * r["P_2"]) ** .5) for r in rows if r["side"] == s])); print("forecast over the stored P: high %.2f, between %.2f, low %.2f" % (lg("high"), lg("between"), lg("low")))


if MODE == "forecast":
    if any(os.path.exists(f"{NEW}{n}-{a}.csv") for n in NAMES for a in ("P", "S")): sys.exit("a network is there already: too late for a forecast")
    forecast(); sys.exit()
if TRY: forecast(); print()
F = {r["game"]: {k: v if k in ("game", "kind", "side") else float(v) for k, v in r.items()} for r in csv.DictReader(open(OUT))}; assert list(F) == NAMES
E = {}
for n in NAMES:
    g = L.Game(f"{OLD}games/{n}.json")
    for who in ("avg", "net"): E[n, "P", who] = errors(g, f"{NEW}{n}-P", .045, who, (3, 4)) if not TRY else errors(g, f"{OLD}parts/{n}-net", .045, who); E[n, "S", who] = errors(g, f"{NEW}{n}-S", .1, who, (3, 4)) if not TRY else errors(g, f"{OLD}parts/{n}-table", .045, who) * 2
ln = lambda a, who="avg": np.array([np.log(E[n, a, who][:, 0]).mean() for n in NAMES]); side, kd = np.array([cls(n) for n in NAMES]), np.array([kind(n) for n in NAMES]); col = lambda k: np.array([F[n][k] for n in NAMES]); B = {}
print("game           P, seeds 3 and 4 (hidden share)      S, seeds 3 and 4 (hidden share)      S over P   forecast   S over forecast   rival   S over rival")
for i, n in enumerate(NAMES): p, s = E[n, "P", "avg"], E[n, "S", "avg"]; print(f"{kd[i]:5s} {short(n)} {side[i]:7s} {p[0, 0]:.4f} {p[1, 0]:.4f} ({p[0, 1] / p[0, 0]:.2f} {p[1, 1] / p[1, 0]:.2f}) | {s[0, 0]:.4f} {s[1, 0]:.4f} ({s[0, 1] / s[0, 0]:.2f} {s[1, 1] / s[1, 0]:.2f}) | {np.exp(ln('S')[i] - ln('P')[i]):.2f} | {F[n]['forecast']:.4f} {np.exp(ln('S')[i]) / F[n]['forecast']:.2f} | {F[n]['rival']:.4f} {np.exp(ln('S')[i]) / F[n]['rival']:.2f}")
print()
for who, t in (("avg", ""), ("net", " (latest weights, no line)")):
    r = ln("S", who) - ln("P", who); hold = {}
    for s in ("high", "low", "between"):
        z = r[side == s]; b = L.band(z); hold[s] = b[0] <= .67 and b[2] < 1 if s == "high" else b[0] >= 1.1 and b[1] > 1; print(f"LINE 1{t}, {s} ({len(z)}): S over P {L.text(b)} = {b[0]:.5f} {'' if s == 'between' or t else 'HOLDS' if hold[s] else 'FAILS'} | S better in {(z < 0).sum()}, worse in {(z > 0).sum()} | poker {np.exp(z[kd[side == s] == 'poker'].mean()):.2f}, dice {np.exp(z[kd[side == s] == 'dice'].mean()):.2f}")
    if not t: print("  ->", "the share picks the pull, in two new kinds" if hold["high"] and hold["low"] else "said for the high side alone" if hold["high"] else "said for the low side alone" if hold["low"] else "neither side: it was `signal`'s own")
def spread(x, k): return np.sqrt(sum(((x[..., k == q] - x[..., k == q].mean(-1, keepdims=True)) ** 2).sum(-1) for q in ("poker", "dice")) / (len(k) - 2))
def lines(fc, rv, t):
    a, b = ln("S") - np.log(col(fc)), ln("S") - np.log(col(rv)); m, sd = L.band(a) if len(a) in L.T95 else (np.exp(a.mean()), *np.exp(a.mean() + 1.753 * a.std(ddof=1) / 4 * np.array([-1, 1]))), a.std(ddof=1); ok = .7 <= m[0] <= 1.4 and sd <= .4
    print(f"LINE 2{t}: S over forecast {L.text(m)} = {m[0]:.5f}, spread {sd:.4f}: {'THE SIZE HOLDS' if ok else 'NO SIZE'} | " + ", ".join(f"{q}: {np.exp(a[kd == q].mean()):.2f}, spread {a[kd == q].std(ddof=1):.2f}" for q in ("poker", "dice")) + f" | rival: {np.exp(b.mean()):.2f}, spread {b.std(ddof=1):.2f}")
    R = np.random.default_rng(98); j = np.concatenate([R.choice(np.flatnonzero(kd == q), (4000, (kd == q).sum())) for q in ("poker", "dice")], 1); o = np.sort(kd)[::-1]; q = spread(a, kd) / spread(b, kd); lo, hi = np.quantile(spread(a[j], o) / spread(b[j], o), (.05, .95))
    print(f"LINE 3{t}: spread about the kind's own factor, forecast {spread(a, kd):.3f}, rival {spread(b, kd):.3f}, ratio {q:.4f} ({lo:.2f} to {hi:.2f}): {'P RUN SAYS MORE' if q <= .8 and hi < 1 else 'P RUN NOT SHOWN TO HELP' if q >= 1 else 'NOT TOLD APART'}")
lines("forecast", "rival", ""); lines("forecast_plan", "rival_plan", " (the plan's first wording, no line)")
share = np.array([[E[n, "P", "avg"][s, 1] / E[n, "P", "avg"][s, 0] for s in (0, 1)] for n in NAMES]); r = ln("S") - ln("P"); st = (col("P_1") * col("P_2")) ** .5
print(f"\nbeside: high again in both new seeds (0.3 or more) {(share[side == 'high'].min(1) >= .3).sum()} of 7, in one {((share[side == 'high'] >= .3).sum(1) == 1).sum()}; low again (under 0.05 in both) {(share[side == 'low'].max(1) < .05).sum()} of 5 | new P over stored P: " + ", ".join(f"{s} {np.exp((ln('P') - np.log(st))[side == s].mean()):.2f}" for s in ("high", "between", "low")))
by_share = np.where(side == "high", -1, np.where(side == "low", 1, 0)); by_rival = np.where((col("P_1") + col("P_2")) / 2 > 1.22 * col("rival"), -1, 1); by_old = np.where((col("P_1") + col("P_2")) / 2 > 1.22 * col("rival_plan"), -1, 1); by_fc = np.sign(np.log(col("forecast") / st)); print(f"sign right: by the share {(np.sign(r) == by_share)[by_share != 0].sum()} of {(by_share != 0).sum()}; by the rival {(np.sign(r) == by_rival)[by_share != 0].sum()} of the same, {(np.sign(r) == by_rival).sum()} of 16 (with the plan's first wording {(np.sign(r) == by_old)[by_share != 0].sum()} and {(np.sign(r) == by_old).sum()}); by the forecast over the stored P {(np.sign(r) == by_fc).sum()} of 16")
print("S lost moves (hidden share 0.3 or more):", [f"{short(n)} seed {s + 3}" for n in NAMES for s in (0, 1) if E[n, "S", "avg"][s, 1] >= .3 * E[n, "S", "avg"][s, 0]])
