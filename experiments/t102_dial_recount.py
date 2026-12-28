"""Topic 102, part 2, "Can a player win from a foe it knows and stay hard to beat?": the coordinator's reading by the plan and Amendments 2 and 3, written before any run. Own count of worths and best answers (b12_lib), nothing from the helper but the players and whether their solves settled.
    python t102_dial_recount.py         topic 72's 8 Goofspiels and 8 four-sided dice games, bot's pull, averaged weights, seeds 1 and 2
    python t102_dial_recount.py try     topic 81's twelve stored games in their place (its solve S for every dial, its jump J for every jump, the strong pull's network as the foe of "pass 200"). Its words mean nothing
All wins are shares of the payoff range a game, both seats added. GAIN = what the player wins from the foe less what the network itself wins from it; the foe plays its own network everywhere.
LINE, S50 with the true picture (F1000), IN BOTH FAMILIES:
  SAFE: a best answer's win from the player over its win from the network: geometric mean over games (seeds by geometric mean) at most 1, and at most one game of eight over 1.25.
  WINS HALF: the player's gain from F1000, summed over games and seeds, over that of the jump with the true picture J-F1000: 0.5 or more. (Band 90% by drawing the games anew, 4,000 draws; games in which the jump gains under a tenth of its mean are counted.)
  NO WORD for a family in which over 5% of a solve's turns never settled.
Beside it: S0, S75; the WRONG picture (S50-F200 against F1000); the other way round (foe F200, picture true F200, wrong F1000); what each player wins from a best answer's side by game. If the wrong picture gains as much (0.9 of the true one's or more), the picture does nothing."""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; TRY = sys.argv[1:] == ["try"]; gm = lambda x: float(np.exp(np.mean(np.log(x)))); family = lambda n: "goofspiel" if n.startswith("goof") else "dice" if n.startswith("liars") else "signal"
PLAYERS = ("S0", "S50-F1000", "S75-F1000", "S50-F200", "S75-F200", "J-N", "J-F1000", "J-F200"); FAMS = ("goofspiel", "dice")


def win(g, me, foe):
    """what `me` wins from `foe`, both seats added, share of the range"""
    a, b = ([x.prod(1) for x in g.chances(q)] for q in (me, foe)); return float(sum((g.luck * a[p] * b[1 - p] * g.pay).sum() * (1 - 2 * p) for p in (0, 1)) / 2)


def load():
    if TRY:
        for f in sorted(glob.glob(H + "t81/plays/*-P-*-exact.json")):
            name = f.replace("\\", "/").split("/")[-1].split("-P-")[0]; fam = family(name)
            if fam == "signal": continue
            j = json.load(open(f)); path = H + ("t81" if fam == "goofspiel" else "t79") + f"/games/{name}.json"; other = f"{H}t81/plays/{name}-P-{3 - j['seed']}-exact"; strong = f"{H}t81/plays/{name}-S2-{3 - j['seed']}-exact"
            get = lambda stem, k: (lambda i, a: a.reshape(len(i), *j["shape"])[i.index(k)])(json.load(open(stem + ".json"))["index"], np.fromfile(stem + ".f64"))
            x = {k: get(f[:-5], "J" if k[0] == "J" else "S") for k in PLAYERS} | {"N": get(f[:-5], "N"), "F1000": get(other, "N"), "F200": get(strong, "N")}; yield name, j["seed"], path, x, {}
    else:
        for f in sorted(glob.glob(H + "t102/plays/*.json")): j = json.load(open(f)); x = np.fromfile(f[:-5] + ".f64").reshape(len(j["index"]), *j["shape"]); yield os.path.basename(j["game"])[:-5], j["seed"], j["game"], dict(zip(j["index"], x)), j["settled"]


rows, B, V, bad = [], {}, {}, defaultdict(lambda: [0, 0]); names = defaultdict(list)
for name, s, path, x, settled in load():
    fam = family(name); g = L.Game(path); x = {k: np.where(g.ok, q, 0) for k, q in x.items()}; names[fam] += [name] if name not in names[fam] else []
    assert all(abs(q.sum(1) - 1).max() < 1e-6 for q in x.values()) and set(x) == {"N", "F1000", "F200", *PLAYERS}
    for k, (gap, passes, ok, n, of) in settled.items(): bad[fam, k][0] += n; bad[fam, k][1] += of
    for k in ("N", *PLAYERS):
        B[name, s, k] = float(g.loss(x[k])[0])                                                             # self play is worth nothing over both seats, so the error is a best answer's win
        for f in ("F1000", "F200"): V[name, s, k, f] = win(g, x[k], x[f])
        rows.append(dict(family=fam, game=name, seed=s, player=k, best_answer=B[name, s, k], from_F1000=V[name, s, k, "F1000"], from_F200=V[name, s, k, "F200"]))
assert TRY or all(len(names[f]) == 8 for f in FAMS), {f: len(names[f]) for f in FAMS}; assert len(rows) == 9 * 2 * sum(len(names[f]) for f in FAMS)
gain = lambda fam, k, foe: np.array([[V[n, s, k, foe] - V[n, s, "N", foe] for s in (1, 2)] for n in names[fam]]).sum(1); safe = lambda fam, k: np.array([gm([B[n, s, k] / B[n, s, "N"] for s in (1, 2)]) for n in names[fam]]); rng = np.random.default_rng(102)
def share(fam, k, jump, foe):
    a, b = gain(fam, k, foe), gain(fam, jump, foe); d = rng.integers(0, len(a), (4000, len(a))); z = a[d].sum(1) / b[d].sum(1); return a.sum() / b.sum(), *np.quantile(z, (.05, .95)), int((b < .1 * b.mean()).sum())
words = {}
for fam in FAMS:
    n = len(names[fam]); print(f"\n{fam}, {n} games, two seeds. The network: a best answer wins {np.mean([B[m, s, 'N'] for m in names[fam] for s in (1, 2)]):.4f}, it wins {np.mean([V[m, s, 'N', 'F1000'] for m in names[fam] for s in (1, 2)]):+.4f} from F1000, {np.mean([V[m, s, 'N', 'F200'] for m in names[fam] for s in (1, 2)]):+.4f} from F200")
    for k in PLAYERS:
        z = safe(fam, k); a, b = (share(fam, k, f"J-{f}", f) for f in ("F1000", "F200")); u = bad[fam, k]
        print(f"  {k:9s} | best answer over the network's {L.text(L.band(np.log(z)))}, over 1.25 in {(z > 1.25).sum()} of {n}, worst {z.max():.2f} | gain a game from F1000 {gain(fam, k, 'F1000').mean() / 2:+.4f}, of the true jump's {a[0]:.2f} ({a[1]:.2f} to {a[2]:.2f}) | from F200 {gain(fam, k, 'F200').mean() / 2:+.4f}, {b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f})" + (f" | not settled {u[0]} of {u[1]}" if u[1] else ""))
    for k, wrong, jump, foe in (("S50-F1000", "S50-F200", "J-F1000", "F1000"), ("S50-F200", "S50-F1000", "J-F200", "F200"), ("S75-F1000", "S75-F200", "J-F1000", "F1000")):
        z, h = safe(fam, k), share(fam, k, jump, foe); u = bad[fam, k]; w = "NO WORD (solves)" if u[1] and u[0] > .05 * u[1] else ("SAFE" if gm(z) <= 1 and (z > 1.25).sum() <= 1 else "NOT SAFE") + ", " + ("WINS HALF" if h[0] >= .5 else "NOT HALF"); r = gain(fam, wrong, foe).sum() / gain(fam, k, foe).sum()
        if k == "S50-F1000": words[fam] = w
        print(f"  {'THE LINE' if k == 'S50-F1000' else 'beside'}, {k} against {foe}: {w} | {gm(z):.3f}, over 1.25 in {(z > 1.25).sum()}; {h[0]:.3f} of the jump's gain, {h[3]} games where the jump gains next to nothing | the wrong picture gains {r:.2f} of the true one's{' -> THE PICTURE DOES NOTHING' if r >= .9 else ''}")
    print("  by game, S50-F1000:", ", ".join(f"{a:.2f} {b / 2:+.4f}/{c / 2:+.4f}" for a, b, c in zip(safe(fam, "S50-F1000"), gain(fam, "S50-F1000", "F1000"), gain(fam, "J-F1000", "F1000"))), "(best answer over the network's, gain a game / the true jump's)")
w = list(words.values()); print("\nTHE LINE IN BOTH FAMILIES:", words, "->", "no word" if any("NO WORD" in x for x in w) else {(1, 1): "take p into the plan for 'solve only the next turn'", (1, 0): "the free half eats the gain, look at 0.75", (0, 1): "the dial only trades one for the other", (0, 0): "drop pictures in the solve"}[tuple(int(all(k in x and "NOT " + k not in x for x in w)) for k in ("SAFE", "WINS HALF"))], "" if len(set(w)) == 1 else "| THE FAMILIES DIFFER, each is told by itself")
if not TRY:
    with open("../results/t102-dial.csv", "w", newline="\n") as f: z = csv.DictWriter(f, rows[0]); z.writeheader(); z.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
