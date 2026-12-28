"""Topic 101, "Who decides where a shared move goes?": the coordinator's reading by the plan and Amendment 1, written before any run (own count: b12_lib).
    python t101_recount.py         all parts have to be whole, and results/t101-forecast.csv (t101_law.py new, committed before phase 2 started) has to be there
    python t101_recount.py try     topic 96's and F28's stored parts under made-up sets. Its words mean nothing
RISE: ln chance of a raise now less the same at the turn (phase 1's last player), latest weights, mean over the places that count, then seeds, then bets.
COUNTS: chance under 2% at the turn and half a visit a pass of 2,000 games. LOSERS of an arm: raises that cost 0.45. WINNERS (levers): raises that earn 0.15 and lead by 0.04 or more in the arm's own game at the turn.
E = ManyRandom's own losers less FewRandom's own losers (amendment: no raise loses in both).   C = FewHeavy less FewRandom, D = ManyRandom less ManyLight, both on the raises that lose in both arms; a bet with under 10 such places for D (seeds together) is left out of D.
Pass 100 decides. C/E, D/E and the levers: by bet over E's mean over the bets, plain means, 90% t-band over bets.   E under 1 or its band not over 0: WRONG PAY, no word.
  PUSH DECIDES: C/E and D/E both at least 0.5 with bands over 0.   NUMBER DECIDES: both at most 0.2.   Else BOTH MATTER.
  A lever (Loud, Pull, PullNoShare, each less FewRandom at the winners, over E): 0.35 or more, band over 0: FREES, but LIFTS ALL RAISES if its losers rise by as much or more; 0.1 or less: DOESN'T; else SIZE ONLY.
  THE LAW: seven numbers, the four arms' own losers and the three levers' winners, means over bets and seeds: mean size of (foretold less seen) at most 0.4: FORETELLS; 0.8 or more: DOESN'T; else BETWEEN."""
import csv, glob, hashlib, json, os, sys
from collections import defaultdict
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; TRY = "try" in sys.argv[1:]; FOUR, LEVERS = ("FewHeavy", "FewRandom", "ManyLight", "ManyRandom"), ("Loud", "Pull", "PullNoShare"); ARMS = FOUR + LEVERS; KEPT = (25, 50, 100, 150, 200) if not TRY else (50, 100, 150, 200)
BETS = ("1_6", "3_6", "4_4", "4_5", "5_3", "6_2") if not TRY else ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2"); num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16)
STAND = dict(FewHeavy="t96/parts/thin-%s-f0p3-Tries-20", FewRandom="t96/parts/thin-%s-f0p3-Scattered", ManyLight="t96/parts/thin-%s-f0p3-Tries", ManyRandom="t96/parts/thin-%s-f0p3-All", Loud="b14/parts-96/thin-%s-f0p3-Hush", Pull="b14/parts-96/thin-%s-f0p3-Quiet", PullNoShare="b14/parts-96/thin-%s-f0p3-Neutral")


def game(path): g = L.Game(path); g.pay = np.array(json.load(open(path))["value"], float); return g


def one(b): return H + (f"t96/parts/thin-{b}-f0p3-One" if TRY else f"t101/parts/thin-{b}-One")


def sets(b, s, n):
    """winning places by arm, as flags"""
    if TRY: few = [np.array([num(f"{w} {b} {i}") % 5 == 0 for i in range(n)]) for w in ("heavy", "random")]
    else: z = json.load(open(H + "t101/sets.json"))[b.replace("_", "-")][str(s)]; few = [np.isin(np.arange(n), z[w]) for w in ("heavy", "random")]
    return dict(FewHeavy=few[0], FewRandom=few[1], ManyLight=~few[0], ManyRandom=~few[1], Loud=few[1], Pull=few[1], PullNoShare=few[1])


def path_of(b, a, s):
    """the game file with the arm's pay"""
    if TRY: return f"{H}t96/games/thin_{b}-f0p3-scattered.json"
    a = "FewRandom" if a in LEVERS else a; z = [p for p in glob.glob(f"{H}t101/games/thin_{b}-{a}*.json") if p[:-5].endswith((a, f"{a}-{s}"))]; assert len(z) == 1, (b, a, s, z); return z[0].replace("\\", "/")


def counting(b, s):
    """-> chance at the turn, {arm: (losers, winners)}, {pair: raises that lose in both arms}; flags by place"""
    w, gs = None, {}
    for a in FOUR: gs[a] = game(path_of(b, a, s))
    g = gs["FewRandom"]; _, x = L.plays(one(b), g); q = x["net", s, 300]; r = g.ok[:, 2] & g.free; v = g.worths(q)[1]; w = sets(b, s, g.n); use = r & (q[:, 2] < .02) & (2000 * v >= .5); o = np.where(g.ok[:, 1], 1, 0); out = {}
    for a in ARMS: W = gs["FewRandom" if a in LEVERS else a].worths(q)[0]; lead = W[:, 2] - W[np.arange(g.n), o]; out[a] = use & ~w[a], use & w[a] & (lead >= .04)
    return q[:, 2], out, dict(C=out["FewHeavy"][0] & out["FewRandom"][0], D=out["ManyRandom"][0] & out["ManyLight"][0]), gs, w, r


def rises(p0, pt, out, both):
    """p0, pt: chance of the raise at the turn, {arm: the same now}  -> {(arm, which): mean rise}"""
    z = {a: np.log(np.maximum(pt[a], 1e-300) / p0) for a in ARMS}; mean = lambda a, m: float(z[a][m].mean()) if m.any() else np.nan
    return {(a, w): mean(a, out[a][i]) for a in ARMS for i, w in enumerate(("losers", "winners"))} | {("FewRandom", "both C"): mean("FewRandom", both["C"]), ("FewHeavy", "both C"): mean("FewHeavy", both["C"]), ("ManyRandom", "both D"): mean("ManyRandom", both["D"]), ("ManyLight", "both D"): mean("ManyLight", both["D"])}


def verdicts(R, t, places, say=print):
    """R: {(bet, seed, pass, arm, which): rise}"""
    m = lambda a, w: np.array([np.nanmean([R[b, s, t, a, w] for s in (1, 2)]) for b in BETS]); plain = lambda x: (lambda b: np.log(b))(L.band(x[np.isfinite(x)])); show = lambda b: f"{b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f})"
    E = m("ManyRandom", "losers") - m("FewRandom", "losers"); e = plain(E); C = m("FewHeavy", "both C") - m("FewRandom", "both C"); D = np.where([places[b] >= 10 for b in BETS], m("ManyRandom", "both D") - m("ManyLight", "both D"), np.nan); c, d = plain(C / E.mean()), plain(D / E.mean())
    bad = e[0] < 1 or e[1] <= 0; word = "WRONG PAY, no word" if bad else "PUSH DECIDES" if min(c[0], d[0]) >= .5 and min(c[1], d[1]) > 0 else "NUMBER DECIDES" if max(c[0], d[0]) <= .2 else "BOTH MATTER"
    say(f"pass {t}: {word} | E {show(e)} | C/E {show(c)}, D/E {show(d)} | by bet C {np.round(C / E.mean(), 2).tolist()}, D {np.round(D / E.mean(), 2).tolist()}, E {np.round(E, 2).tolist()}")
    for a in LEVERS:
        w, l = (plain((m(a, k) - m("FewRandom", k)) / E.mean()) for k in ("winners", "losers")); y = "no word" if bad else "DOESN'T" if w[0] <= .1 else "SIZE ONLY" if w[0] < .35 or w[1] <= 0 else "LIFTS ALL RAISES" if l[0] >= w[0] else "FREES"
        say(f"   {a}: {y} | winners {show(w)}, losers {show(l)} | by bet {np.round((m(a, 'winners') - m('FewRandom', 'winners')) / E.mean(), 2).tolist()}")


if __name__ == "__main__":
    R, F, rows, places, fold = {}, {}, [], defaultdict(int), []
    for b in BETS:
        for s in (1, 2):
            p0, out, both, gs, w, r = counting(b, s); places[b] += int(both["D"].sum()); now = defaultdict(dict); stay = {}
            for a in ARMS:
                if TRY: stem = H + STAND[a] % b
                else: z = [y for y in (f"{H}t101/parts/thin-{b}-{a}-{s}", f"{H}t101/parts/thin-{b}-{a}") if os.path.exists(y + ".json")]; assert len(z) == 1, (b, a, s); stem = z[0]
                j = json.load(open(stem + ".json")); g = gs["FewRandom" if a in LEVERS else a]; o, x = L.plays(stem, g); assert abs(x["net", s, 0][:, 2] - p0)[r].max() < 1e-12, stem
                if not TRY: assert j["arm"] == a and set(j["winning"]) == set(np.flatnonzero(w[a] & r)) and j.get("loud", 1) == (9 if a == "Loud" else 1) and (o["alpha"], o["share"], o["games"], o["rate"], o["end"], j["lambda"]) == (.2 if a.startswith("Pull") else .1, 0. if a == "PullNoShare" else .05, 2000, .001, 1, .95) and os.path.normcase(j["file"]).replace("\\", "/") == os.path.normcase(path_of(b, a, s)).replace("\\", "/"), (stem, j["arm"], o)
                for t in KEPT: now[t][a] = x["net", s, t][:, 2]
            for t in KEPT:
                for (a, k), v in rises(p0, now[t], out, both).items(): R[b, s, t, a, k] = v; rows.append(dict(bet=b, seed=s, t=t, arm=a, which=k, places=int((out[a][0] if k == "losers" else out[a][1] if k == "winners" else both[k[-1]]).sum()), rise=v))
            print(b, s, "places that count: losers", {a: int(out[a][0].sum()) for a in FOUR}, "| winners of FewRandom", int(out["Loud"][1].sum()), "| losing in both: C", int(both["C"].sum()), "D", int(both["D"].sum()))
    print("\nrise by pass, mean over bets and seeds: own losers | winners")
    for a in ARMS: print(f"  {a:12s}", "  ".join("%d: %+.2f|%+.2f" % (t, *(np.nanmean([R[b, s, t, a, k] for b in BETS for s in (1, 2)]) for k in ("losers", "winners"))) for t in KEPT))
    print("\nTHE LINES (pass 100); the other passes stand beside, no line")
    for t in (100, *[t for t in KEPT if t != 100]): verdicts(R, t, places)
    if TRY: print("\n(no forecast in a try)")
    else:
        for r in csv.DictReader(open("../results/t101-forecast.csv")): F[r["bet"], int(r["seed"]), int(r["t"]), r["arm"], r["which"]] = float(r["rise"])
        for t in (100, 50, 25):
            miss = {(a, k): (np.nanmean([F[b, s, t, a, k] for b in BETS for s in (1, 2)]), np.nanmean([R[b, s, t, a, k] for b in BETS for s in (1, 2)])) for a, k in [(a, "losers") for a in FOUR] + [(a, "winners") for a in LEVERS]}; m = np.mean([abs(x - y) for x, y in miss.values()])
            print(f"\nTHE LAW, pass {t}{'' if t == 100 else ' (beside)'}: {'FORETELLS' if m <= .4 else 'DOES NOT' if m >= .8 else 'BETWEEN'}, mean miss {m:.3f} | foretold, seen:", ", ".join(f"{a} {x:+.2f} {y:+.2f}" for (a, _), (x, y) in miss.items()))
        print("\nforetold lines, pass 100:"); verdicts(F, 100, places)
        with open("../results/t101.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
