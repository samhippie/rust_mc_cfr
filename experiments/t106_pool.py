"""Topic 106, "Which attacker names the safer player?": the four lines over both kinds of games, by the plan's table and amendment 1, written before a deciding game was opened. Counts nothing itself: it reads what claude-scratch's c1_matrix.py left in %TEMP%/t106-FAMILY-k.json.
    python t106_pool.py T_new thin103 leduc dice3     decides. T and thin poker are pooled, every game alike (12); Leduc and dice only stand beside them
    python t106_pool.py T_old thin                    the draft's games as stand-ins: the parts have to agree with c2_read_old.txt and c5_added.txt (line 1: 0.14, -0.12; line 2: 0.07, 0.36; line 3: -0.12, -0.19; line 4: 0.32)
WRONG SHARE: how often an attacker wins more from the truly safer of two targets, a tie counts half. FOREIGN: every run but the two targets, their mean. True ratio: the lower exact loss over the higher one. Everything is a mean inside a game first, then over games; 90% t-bands over games.
LINE 1, own's wrong share less foreign's, all pairs of last passes, true ratio 0.61 to under 0.90: YES 0.05 or more and band over 0, NO 0.02 or less; before both, DEPENDS if T's mean and thin poker's differ in sign, each with its band off 0.
LINE 2, kinship: what a later pass wins more from its own run's middle pass than from another recipe's, less the same for foreign ones, share of the pair's loss. Size = its mean over games over the mean of what foreign ones win; band = the kinship's own. YES 0.03 or more and band over 0, NO 0.01 or less.
LINE 3, lean: the own attack's change by softening the target less the true loss's change, share of the game's mean loss: YES -0.05 or less and band under 0, NO -0.02 or more.
LINE 4, P against S at the middle pass, foreign attackers, true ratio 0.61 to under 0.90: wrong share by what they win less wrong share by what the look-ahead adds to their plain play. Thin poker only. YES 0.10 or more and band over 0, NO 0 or less.
Else SIZE ONLY: the standard stays as it is on that line, so the plan's table is entered with a no there."""
import glob, itertools, json, os, sys
import numpy as np
from scipy.stats import t as student
FAMILY = dict(T_old=("T", 8, 18), thin=("thin", 6, 8), T_new=("T", 4, 12), thin103=("thin", 8, 8), leduc=("beside", 8, 6), dice3=("beside", 8, 6))    # kind, games, runs a game
LINE = {1: ("order, own less foreign", 1, .05, .02), 2: ("kinship over what foreign ones win", 1, .03, .01), 3: ("lean", -1, .05, .02), 4: ("total less added, P against S", 1, .10, 0.)}    # sign, yes from, no up to
ROW = {("YES", "YES"): "CROSSED: each rival's run attacks both, 1,024 pairs a match; a third run only if it descends from neither", ("YES", "NO"): "ONE FIXED FOREIGN ATTACKER, 2,048 pairs a target", ("NO", "YES"): "OWN for the size; no verdict from a kin attacker", ("NO", "NO"): "AS TODAY"}
wrong = lambda true, seen: .5 if abs(seen) < 1e-12 else float((seen > 0) != (true > 0)); ratio = lambda x, y: min(x["loss"], y["loss"]) / max(x["loss"], y["loss"])


def game(d):
    """{(run, how): record} of one game -> {what: values of its pairs}"""
    runs = sorted({r for r, _ in d}); out = {k: [] for k in (1, "kin", "level", 3, 4, "4 near")}; recipe = lambda r: r.split("|")[0]
    for i, j in itertools.combinations(runs, 2):
        others = [k for k in runs if k not in (i, j)]; x, y = d[i, "as is"], d[j, "as is"]; true = x["loss"] - y["loss"]
        if .61 <= ratio(x, y) < .9: out[1].append(wrong(true, x["own"] - y["own"]) - np.mean([wrong(true, x["by"][k] - y["by"][k]) for k in others]))
        x, y = d[i, "mid"], d[j, "mid"]; true, size = x["loss"] - y["loss"], (x["loss"] + y["loss"]) / 2; won, plain = ({k: x[w][k] - y[w][k] for k in runs} for w in ("by", "plain"))
        if recipe(i) != recipe(j): out["kin"].append((won[i] - won[j]) / 2 / size); out["level"].append(np.mean([x["by"][k] + y["by"][k] for k in others]) / 2 / size)    # both ways round: what foreign ones win more cancels
        if {recipe(i), recipe(j)} == {"P", "S"} and .61 <= ratio(x, y) < .9:
            gap = np.mean([wrong(true, won[k]) - wrong(true, won[k] - plain[k]) for k in others]); out[4].append(gap); out["4 near"] += [gap] if ratio(x, y) >= .78 else []
    out[3] = [np.mean([(d[r, "soft"]["own"] - d[r, "as is"]["own"]) - (d[r, "soft"]["loss"] - d[r, "as is"]["loss"]) for r in runs]) / np.mean([d[r, "as is"]["loss"] for r in runs])]; return out


def read(k, G):
    """line k over the games G -> value, band's ends, games, pairs, unit of the band"""
    if k == 2: (m, lo, hi, n, p), lev = read("kin", G)[:5], read("level", G)[0]; return m / lev if lev > 0 else np.nan, lo, hi, n, p, lev
    v = [np.mean(g[k]) for g in G if g[k]]; n = len(v); m = np.mean(v) if n else np.nan; h = student.ppf(.95, n - 1) * np.std(v, ddof=1) / n ** .5 if n > 1 else np.nan; return m, m - h, m + h, n, sum(len(g[k]) for g in G), None


def word(k, r):
    _, s, yes, no = LINE[k]; v = s * r[0]; return "YES" if v >= yes and min(s * r[1], s * r[2]) > 0 else "NO" if v <= no else "SIZE ONLY"


def text(k, r): return "%+.6f, band %+.6f to %+.6f%s, %d games, %d %s" % (*r[:3], "" if k != 2 else " (kinship itself, share of the loss; foreign ones win %.6f of it)" % r[5], r[3], r[4], "pairs" if k != 3 else "games' means")


if __name__ == "__main__":
    names = sys.argv[1:]; assert {"T_new", "thin103"} <= set(names) or {"T_old", "thin"} == set(names), "T_new thin103 [leduc dice3], or T_old thin"; TRY = "T_old" in names; assert not (TRY and "T_new" in names); D = {}
    for f in names:
        d = {}
        for p in glob.glob(os.environ["TEMP"] + "/t106-%s-*.json" % f):
            for key, v in json.load(open(p)).items(): g, a, z, how = key.split("|"); assert (a + "|" + z, how) not in d.setdefault(g, {}), key; d[g][a + "|" + z, how] = v
        kind, games, runs = FAMILY[f]; assert len(d) == games and all(len(v) == 3 * runs for v in d.values()), (f, len(d), sorted({len(v) for v in d.values()})); assert kind == "T" or all({"P", "S"} <= {r.split("|")[0] for r, _ in v} for v in d.values()), f; D[f] = {g: game(v) for g, v in d.items()}
    kinds = {k: [g for f in names if FAMILY[f][0] == k for g in D[f].values()] for k in ("T", "thin")}; both = kinds["T"] + kinds["thin"]; W = {}; print("THE DRAFT'S GAMES AS STAND-INS, no confirmation of anything" if TRY else "THE DECIDING GAMES", *names)
    for k, (what, s, yes, no) in LINE.items():
        r = read(k, both); W[k] = word(k, r)
        if k == 1: a, b = (read(1, kinds[q]) for q in ("T", "thin")); W[1] = "DEPENDS" if a[0] * b[0] < 0 and a[1] * a[2] > 0 and b[1] * b[2] > 0 else W[1]
        print("\nLINE %d, %s: %s   %s   (yes from %+.2f, no from %+.2f)" % (k, what, W[k], text(k, r), s * yes, s * no))
        for q, G in [(q, G) for q, G in kinds.items()] + [(f + " (beside)", list(D[f].values())) for f in names if FAMILY[f][0] == "beside"]:
            if any(g["kin" if k == 2 else k] for g in G): print("   %s alone: %s" % (q, text(k, read(k, G)))); k == 4 and any(g["4 near"] for g in G) and print("   %s, true ratio 0.78 to 0.90: %s" % (q, text(k, read("4 near", G))))
        for f in names: print("   by game, %s: " % f + ", ".join("%s %s" % (n[-10:], "none" if not g["kin" if k == 2 else k] else "%+.3f" % np.mean(g[k]) + " (%d)" % len(g[k]) if k != 2 else "%+.4f of %.3f" % (np.mean(g["kin"]), np.mean(g["level"]))) for n, g in D[f].items()))
    enter = tuple("NO" if W[k] == "SIZE ONLY" else W[k] for k in (1, 2)); print("\nTHE BOT'S STANDARD ATTACK (line 1 %s, line 2 %s): " % (W[1], W[2]) + ("OWN AND CROSSED, a winner only if both agree" if W[1] == "DEPENDS" else ROW[enter]) + "".join("; line %d gave a size only, so it is read as a no" % k for k in (1, 2) if W[k] == "SIZE ONLY" and (k == 1 or W[1] != "DEPENDS")))
    if W[3] == "YES": print("   Line 3: no softened or sharpened player is judged by its own attack.")
    if W[4] == "YES": print("   Line 4: between pulls a winner needs total AND added.")
    print("   Always: no verdict on gaps under 10%.")
