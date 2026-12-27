"""Topic 82: every reading of the plan and the lab's amendments            (C:/Users/Sam/.venvs/cfr-lab)

    python t82_read.py check          the words, the rows of the plan's "Then" table at pull 0.045 and the look at 0.25 on made-up numbers, and the whole way from files on stored runs of used games that pose as the new network
    python t82_read.py main           -> results/t82-runs.csv (a row a run), t82-verdicts.json, and the text; the look at pull 0.25, too, once its four parts are there

A run is a game and a seed; payoffs have range 2. The readings of a run are topic 79's (t79_read.py `read`): error, look, look_sunk, asked, sunk, back, still, won. The plain networks (P) and the tables (tP) are topic 79's parts.

HOW THE PLAN'S WORDS ARE READ
  game's value    the mean of its two seeds
  ratios          geometric means over the games, with a 90% band by t; a look-ahead's win under 0.0001 counts as 0.0001 (amendment 2)
  none            look at most 0.005 on average over the games and 0.01 in every game, and error at most twice the table's (ratio). Asked first
  sunk moves      won by them over all won, all games and seeds together (amendment 1)
  at pull 0.25    NO WORD AND NO ROW: a look, asked for after the result at 0.045 (amendment 13). It stands beside this network at 0.045 on the same four games, and ends in one of two sentences fixed before the run, or in the numbers alone
  with this rate  the new network moves play over three times as far a pass as the plain one: KL(new play || play before), mean over all passes, a game's value, then the ratio (amendment 5)
  holds good play the fit's last whole error, mean of the two seeds, at most 0.1. Without that "the same" and "another" are no verdict. If the plain network misses it as well, the aim or the fit is at fault (amendment 3)
"""

import json
import math
import re
import sys

sys.dont_write_bytecode = True
import t82_core as X
from t82_core import C, K

import numpy as np
import t79_read as R

FLOOR, TOO_LARGE, TOO_FAR = 1e-4, 0.1, 3.0
NAMES = {"2x16": "the network with two layers of attention", "1x20": "one layer of attention"}
CLASSES = ((1e-2, "1 in 100 games or more"), (1e-3, "1 in 1,000"), (1e-4, "1 in 10,000"), (0.0, "less"))      # how often a place comes up under the learner's own play


def by_game(runs, key):
    """Mean of the seeds, by game"""
    games = list(dict.fromkeys(r["game"] for r in runs))
    return {g: float(np.mean([r[key] for r in runs if r["game"] == g])) for g in games}


def ratio(a, b, key, floor=0.0):
    """Geometric mean over the games of a's value over b's, and its band"""
    x, y = by_game(a, key), by_game(b, key)
    return R.band([max(x[g], floor) / max(y[g], floor) for g in x])


def word(new, plain, table):
    """The plan's word for these runs, and everything it rests on"""
    look = by_game(new, "look")
    out = dict(look=float(np.mean(list(look.values()))), look_by_game=look, error=float(np.mean(list(by_game(new, "error").values()))), look_over_plain=ratio(new, plain, "look", FLOOR), error_over_plain=ratio(new, plain, "error"),
               error_over_table=ratio(new, table, "error"), by_sunk=sum(r["look_sunk"] for r in new) / max(sum(r["look"] for r in new), 1e-300))
    if out["look"] <= 0.005 and max(look.values()) <= 0.01 and out["error_over_table"][0] <= 2:
        out["word"] = "none"
    elif out["look_over_plain"][0] > 0.5:
        out["word"] = "the same" if out["by_sunk"] > 0.3 else "another"
    else:
        out["word"] = "another" if out["error_over_plain"][0] > 0.67 else "less"
    return out


def beside(new, plain, table):
    """What the plan wants beside the word"""
    pair = {(r["game"], r["seed"]): r for r in plain}
    out = dict(runs=len(new), bad_look={n: sum(r["look"] > 0.01 for r in x) for n, x in (("new", new), ("plain", plain), ("table", table))}, twice_plain=sum(r["error"] > 2 * pair[r["game"], r["seed"]]["error"] for r in new),
               kl_over_plain=ratio(new, plain, "kl_a_pass"), won=float(np.mean([r["won"] for r in new])))
    for n, x in (("new", new), ("plain", plain), ("table", table)):
        back, still = (sum(r[k] for r in x) for k in ("back", "still"))
        out[n] = {k: float(np.mean([r[k] for r in x])) for k in ("error", "error_last", "look", "look_sunk", "asked", "sunk", "kl_a_pass")} | dict(back=back, still=still, back_rate=back / (back + still) if back + still else None)
    return out


# ---------------------------------------------------------------- the plan's "Then"

THEN = {
    "the same": "{Net} loses good moves, too",
    "less": "{Net} loses fewer good moves than plain layers",
    "none": "{Net} loses no good moves worth the name: in dice our warnings belong to plain layers. The wiki gets that scope after a second family (cards)",
    "another": "{Net} errs, but not by losing good moves: say where it errs, by common and rare places (below). Suspect the code or the rate first",
}
# "Another" has two ways, and the sentence above is true only of the first (look over 0.5, but not by sunk moves). This one, for the second (look at most 0.5, error over 0.67), was written on 2026-12-26 AFTER the result was read, because
# the old sentence was false there. The word and the lines are as they were before any run
SECOND_WAY = "{Net} loses good moves in some games and hardly in others: by looking ahead it is beaten for less than half of what plain layers lose, but its whole error stays. Say where it errs (below)"
# Pull 0.25, the look of amendment 13: this network against itself at 0.045
WORKS, CARRIES_NOT = "in these games the remedy works for this build, too", "it doesn't carry over"
NO_BOT = "For the bot this is no all-clear: its positions never return, here all do. {Net} only takes away a reason to worry that came from plain networks"
SCOPE = "This is about the package: {net} differs from plain layers in its shared heads, norms, paths around each layer, vectors for places, bounded value, start, and step at the same rate. It can't name attention or any other part"
PLAIN_TOO = "No verdict on {net}: the plain networks' look-ahead win is {look:.4f} on average in the fresh games, under 0.02. There is no fault to compare with"


def sentences(at045, plain_look, far, fit, build, second=False):
    """-> (row, sentences). second: "another" at 0.045 by its second way. at045: the word; far: how many times as far a pass; fit: whole error after the fit by network, None if it hasn't run. Every sentence names the network as amendment 8 and the plan want it"""
    net = NAMES[build]
    fill = lambda text, **more: text.format(net=net, Net=net[0].upper() + net[1:], **more)      # noqa: E731
    out = []
    if plain_look < 0.02:
        return "couldn't have shown it: no fault in the plain networks", [fill(PLAIN_TOO, look=plain_look), fill(SCOPE)]
    if at045 in ("the same", "another"):
        if fit is None:
            return "waits for the fit", [fill("The word for {net} is \"" + at045 + "\", but it counts only once the fit to the table's play has shown that {net} can hold good play")]
        if fit["new"] > TOO_LARGE:
            if fit["plain"] > TOO_LARGE:
                return "no verdict: the aim or the fit", [fill("No verdict: fitted straight to the table's play {net} has a whole error of {a:.3f}, and the plain network {b:.3f}. Both are over 0.1, so the aim or the fit is at fault, not the build of {net}", a=fit["new"], b=fit["plain"])]
            return "no verdict: can't hold good play", [fill("No verdict: fitted straight to the table's play {net} still has a whole error of {a:.3f}, over 0.1 (the plain network {b:.3f}). {Net} is too small or wrongly built", a=fit["new"], b=fit["plain"])]
    row = f"{at045}, not run"                                               # the plan's name for the row: no word at 0.25
    out.append(fill(SECOND_WAY if at045 == "another" and second else THEN[at045]))
    if at045 == "the same" and far > TOO_FAR:
        out.append(fill("With this rate: {net} moves play {far:.1f} times as far a pass as the plain network, over 3. \"The same fault\" may be the rate's", far=far))
    if at045 == "none":
        out.append(fill(NO_BOT))
    out.append(fill(SCOPE))
    return row, out


# ---------------------------------------------------------------- files


def where(g, q):
    """What a player who knows the play gains by the better move at one place alone, summed over places by how often they come up (visits a game x lead), mean of the seats: only to say where it errs"""
    n, _, lead = g.look(q)
    gain = np.where(g.choice, n * np.where(g.legal, lead, 0).max(1), 0) / 2
    out, top = {}, math.inf
    for low, name in CLASSES:
        out[name] = float(gain[(n >= low) & (n < top)].sum())
        top = low
    return out


def runs_of(games, stem, arm, pull, base=None, keep={}):                    # noqa: B006
    """A row for every run, or None if a part isn't there. base: stems of the networks it plays against"""
    rows = []
    for game in games:
        s = stem(game)
        if s is None or not K.there(s):
            return None
        g = keep.setdefault(game, R.Game(K.file(game)))
        P = R.policies(s, g)
        assert not np.fromfile(f"{s}.f64").reshape(-1, g.n, g.A)[:, ~g.legal].any()      # R.policies would hide it
        against = R.policies(base(game), g) if base else None
        f = s.with_name(s.name + ".moved.csv")                              # stored runs of older topics have none
        moved = C.rows_of(f) if f.exists() else []
        for seed in X.SEEDS:
            r = R.read(g, P, seed, pull, against["avg", seed, 1000] if base else None)
            kl = [float(x["kl"]) for x in moved if int(x["seed"]) == seed]
            level = sum(float(x["average"]) for x in C.rows_of(s.with_name(s.name + ".csv")) if int(x["seed"]) == seed and int(x["t"]) in R.JUDGED) / len(R.JUDGED)
            assert min(abs(level / r["error"] - 1), abs(2 * level / r["error"] - 1)) < 1e-9      # the trainer's own; older topics wrote down half of it
            rows.append(dict(arm=arm, game=game, seed=seed, **R.flat(r), kl_a_pass=float(np.mean(kl)) if kl else math.nan, kl_first_100=float(np.mean(kl[:100])) if kl else math.nan, kl_last_500=float(np.mean(kl[500:])) if kl else math.nan, **{f"gain: {k}": v for k, v in where(g, P["avg", seed, 1000]).items()}))
    return rows


def fitted(folder, build):
    """Last whole error of the fits by network, mean of the seeds, or None"""
    out = {}
    for name in ("new", "plain"):
        f = sorted(folder.glob(f"*-{'ATT' if name == 'new' else 'plain'}.csv"))
        if not f:
            return None
        rows = C.rows_of(f[0])
        last = max(int(r["step"]) for r in rows)
        j = json.loads(f[0].with_suffix(".json").read_text())
        assert j["build"] == (build if name == "new" else "plain")
        out["aims_error"] = float(np.mean(j["aims_error"]))
        out[name] = float(np.mean([float(r["error"]) for r in rows if int(r["step"]) == last]))
        out[name + "_by_seed"] = [float(r["error"]) for r in rows if int(r["step"]) == last]
    return out


def show(title, w, b):
    f = lambda x: f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"                  # noqa: E731
    print(f"{title}: \"{w['word']}\"")
    print(f"  look-ahead's win {w['look']:.4f} on average, by game " + ", ".join(f"{v:.4f}" for v in w["look_by_game"].values()) + f"   [none: at most 0.005 and 0.01]\n  over the plain network's: {f(w['look_over_plain'])}   [the same or another: over 0.5]\n  won by sunk moves, pooled: {w['by_sunk']:.2f}   [the same: over 0.3]")
    print(f"  whole error over the plain network's: {f(w['error_over_plain'])}   [another: over 0.67]\n  whole error over the table's: {f(w['error_over_table'])}   [none: at most 2]")
    print(f"  bad cases: look over 0.01 in {b['bad_look']['new']} of {b['runs']} runs (plain {b['bad_look']['plain']}, table {b['bad_look']['table']}); over twice the plain network's error in {b['twice_plain']}")
    print(f"  KL to the last play a pass over the plain network's: {f(b['kl_over_plain'])}   [with this rate: over 3]; payoff a game against the plain network {b['won']:+.4f}")
    for n in ("new", "plain", "table"):
        x = b[n]
        print(f"    {n:5} error {x['error']:.4f} (last weights {x['error_last']:.4f}), look {x['look']:.4f}, by sunk {x['look_sunk']:.4f}, asked {x['asked']:.1f}, sunk when asked {x['sunk']:.1f}, back {'-' if x['back_rate'] is None else format(x['back_rate'], '.2f')} of {x['back'] + x['still']}, KL a pass {x['kl_a_pass']:.2e}")


def verdicts(new, plain, table, fit, build, quietly=False):
    """The whole reading at pull 0.045 from rows -> what goes into t82-verdicts.json"""
    w, b = word(new, plain, table), beside(new, plain, table)
    out = dict(build=build, network=NAMES[build], at_045=w, beside_045=b, fit=fit)
    plain_look = float(np.mean(list(by_game(plain, "look").values())))
    out["plain_look"], (out["row"], out["sentences"]) = plain_look, sentences(w["word"], plain_look, b["kl_over_plain"][0], fit, build, w["look_over_plain"][0] <= 0.5)
    out["where"] = {n: {k[6:]: float(np.mean([r[k] for r in x])) for k in x[0] if k.startswith("gain: ")} for n, x in (("new", new), ("plain", plain), ("table", table))}
    if not quietly:
        show("Pull 0.045, " + NAMES[build], w, b)
        print("Where it errs: gain by one better move at one place, summed by how often a place comes up (its own play): " + "; ".join(f"{n} " + ", ".join(f"{k} {v:.4f}" for k, v in x.items()) for n, x in out["where"].items()))
        print("Fit to the table's play, whole error, line 0.1: " + ("not run" if fit is None else f"new {fit['new']:.4f}, plain {fit['plain']:.4f}, the table's play itself {fit.get('aims_error', math.nan):.4f}"))
        print(f"The plain networks' look-ahead win {plain_look:.4f}   [couldn't have shown it: under 0.02]\nROW: {out['row']}")
        for x in out["sentences"]:
            print("  " + x)
    return out


# ---------------------------------------------------------------- pull 0.25, a look without a word


def seen(rows):
    """The numbers of the look for these runs: means over the games. By sunk moves and back are pooled over the runs, as above"""
    out = {k: float(np.mean(list(by_game(rows, k).values()))) for k in ("look", "error", "asked", "sunk", "won")}
    out["by_sunk"] = sum(r["look_sunk"] for r in rows) / max(sum(r["look"] for r in rows), 1e-300)
    for k, at in (("back", ""), ("back45", "45")):                          # the rest at the arm's own pull, and at 0.045 for both
        back, still = (sum(r[x + at] for r in rows) for x in ("back", "still"))
        out[k] = back / (back + still) if back + still else None
    return out


def said(before, after):
    """Amendment 13's sentence for this look-ahead's win at 0.045 and at 0.25, None between its lines"""
    return WORKS if after <= 0.005 else CARRIES_NOT if after > before / 2 else None


def beside_itself(new, strong, two):
    """This network at 0.045 and at 0.25: by game, over all games, and over the two that were picked first. The two "say something else" if their sentence is another (half of THEIR win at 0.045), or if a number moves the other way"""
    assert sorted((r["game"], r["seed"]) for r in new) == sorted((r["game"], r["seed"]) for r in strong) and len(set(two)) == 2
    pick = lambda rows, games: [r for r in rows if r["game"] in games]      # noqa: E731
    pair = lambda games: {"0.045": seen(pick(new, games)), "0.25": seen(pick(strong, games))}      # noqa: E731
    games = list(by_game(new, "look"))
    out = dict(by_game={g: pair([g]) for g in games}, all=pair(games), two=pair(two), the_two=list(two))
    for k in ("all", "two"):
        out[k]["sentence"] = said(out[k]["0.045"]["look"], out[k]["0.25"]["look"])

    def way(x, k):
        """1 up, -1 down, 0 no move, None if there is no rate"""
        a, b = x["0.045"][k], x["0.25"][k]
        return None if a is None or b is None else 0 if abs(b - a) < 1e-9 else 1 if b > a else -1
    out["two_say_else"] = (["sentence"] if out["all"]["sentence"] != out["two"]["sentence"] else []) + [k for k in out["all"]["0.25"] if None not in (way(out["all"], k), way(out["two"], k)) and way(out["all"], k) != way(out["two"], k)]
    return out


def show_look(x):
    names = dict(look="look-ahead's win", by_sunk="of it by sunk moves", error="whole error", asked="asked a run", sunk="sunk when asked", back="back, own rest", back45="back, rest at 0.045", won="against plain at 0.045")
    form = dict(look=".4f", by_sunk=".2f", error=".4f", asked=".1f", sunk=".1f", back=".2f", back45=".2f", won="+.4f")
    columns = [(re.search(r"\d{4,}", g)[0] if re.search(r"\d{4,}", g) else g, v) for g, v in x["by_game"].items()] + [("all", x["all"]), ("the two alone", x["two"])]
    print("Pull 0.25, A LOOK WITHOUT A WORD: this network at 0.045 -> at 0.25")
    print(f"  {'':24}" + "".join(f"{n:>20}" for n, _ in columns))
    for k, name in names.items():
        cell = lambda v: "-" if v[k] is None else format(v[k], form[k])     # noqa: E731, B023
        print(f"  {name:24}" + "".join(f"{cell(v['0.045']) + ' -> ' + cell(v['0.25']):>20}" for _, v in columns))
    for k, name in (("all", "all games"), ("two", "the two alone")):
        v = x[k]
        print(f"  {name}: look-ahead's win {v['0.25']['look']:.4f}   [works: at most 0.005; doesn't carry over: over {v['0.045']['look'] / 2:.4f}]: " + (v["sentence"] or "between the lines, only the numbers"))
    print("  the two alone " + ("say something else in: " + ", ".join(names.get(k, "the " + k) for k in x["two_say_else"]) if x["two_say_else"] else "say nothing else"))


def main():
    games, build = X.fresh(), X.build()
    assert len(games) == 4
    old = lambda arm: lambda game: K.stem(K.PARTS, game, arm)               # noqa: E731
    mine = lambda arm: lambda game: K.stem(X.PARTS, game, arm)              # noqa: E731
    plain, table, new = runs_of(games, old("P"), "plain", 0.045), runs_of(games, old("tP"), "table", 0.045), runs_of(games, mine("ATT"), "ATT", 0.045, old("P"))
    missing = [n for n, x in (("the plain networks", plain), ("the tables", table), ("the new networks", new)) if x is None]
    if missing:
        sys.exit("not complete: " + ", ".join(missing))
    strong = runs_of(games, mine("ATT-0.25"), "ATT-0.25", 0.25, old("P"))
    for arm, alpha in (("ATT", 0.045), ("ATT-0.25", 0.25))[:2 if strong else 1]:
        for g in games:
            s = mine(arm)(g)
            j = json.loads(s.with_name(s.name + ".json").read_text())
            assert j["build"] == build and j["settings"]["alpha"] == alpha
    out = verdicts(new, plain, table, fitted(X.FITS, build), build)
    out["readings"] = {n: C.sha(C.ROOT / "experiments" / n) for n in ("t79_read.py", "t79_core.py")}
    if strong:
        out["look_025"] = beside_itself(new, strong, games[:2])
        show_look(out["look_025"])
    else:
        print("Pull 0.25: its four parts aren't all there")
    C.table(C.RESULTS / "t82-runs.csv", new + plain + table + (strong or []))
    C.write(C.RESULTS / "t82-verdicts.json", json.dumps(out, indent=1, default=lambda x: x.item()))


# ---------------------------------------------------------------- made-up results


def check():
    ok = []

    def say(good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {text}", flush=True)

    def made(looks, errors, sunk=0.6, kl=1e-3):
        """Two seeds a game around these values"""
        return [dict(game=f"g{i}", seed=s, look=a * (1 + 0.1 * (2 * s - 3)), look_sunk=a * (1 + 0.1 * (2 * s - 3)) * sunk, error=e * (1 - 0.1 * (2 * s - 3)), error_last=e, asked=50, sunk=20, back=1, still=9, back45=2, still45=8, won=-0.001, kl_a_pass=kl, **{"gain: a": a}) for i, (a, e) in enumerate(zip(looks, errors)) for s in (1, 2)]
    plain, table = made([0.05, 0.03, 0.08, 0.04], [0.2, 0.15, 0.25, 0.2], 0.58), made([0.002] * 4, [0.045] * 4, 0.15)
    # 1: words at their lines
    cases = [("none", [0.004] * 4, [0.08] * 4, 0.6, "all under the lines"), ("none", [0.0, 0.0, 0.0098, 0.0098], [0.089] * 4, 0.6, "just under all three"),
             ("less", [0.0, 0.0, 0.0, 0.0102], [0.08] * 4, 0.6, "one game over 0.01"), ("less", [0.0052] * 4, [0.08] * 4, 0.6, "average over 0.005"), ("less", [0.002] * 4, [0.091] * 4, 0.6, "error over twice the table's"),
             ("the same", [0.026, 0.016, 0.042, 0.021], [0.2] * 4, 0.6, "just over half"), ("less", [0.024, 0.0145, 0.039, 0.0195], [0.12] * 4, 0.6, "just under half"),
             ("the same", [0.05] * 4, [0.2] * 4, 0.31, "sunk share just over 0.3"), ("another", [0.05] * 4, [0.2] * 4, 0.29, "sunk share just under 0.3"),
             ("another", [0.012] * 4, [0.139, 0.104, 0.174, 0.139], 0.6, "half the win, error just over 0.67"), ("less", [0.012] * 4, [0.13, 0.0975, 0.1625, 0.13], 0.6, "half the win, error just under 0.67")]
    for want, looks, errors, sunk, why in cases:
        w = word(made(looks, errors, sunk), plain, table)
        say(w["word"] == want, f"word \"{want}\", {why}: look {w['look']:.4f}, over the plain network's {w['look_over_plain'][0]:.3f}, by sunk {w['by_sunk']:.2f}, error over the plain network's {w['error_over_plain'][0]:.3f}, over the table's {w['error_over_table'][0]:.3f}")
    # the pieces: floor, pooled share, geometric means, seeds first
    w = word(made([0.0, 0.1, 0.1, 0.1], [0.2] * 4), plain, table)
    say(abs(w["look_over_plain"][0] - (1e-4 / 0.05 * 0.1 / 0.03 * 0.1 / 0.08 * 0.1 / 0.04) ** 0.25) < 1e-9, "a look-ahead's win of 0 counts as 0.0001, and the mean is geometric")
    x = made([0.1, 0.0001, 0.0001, 0.0001], [0.2] * 4, 0.0)
    for r in x[2:]:
        r["look_sunk"] = r["look"]
    say(word(x, plain, table)["by_sunk"] < 0.01, "won by sunk moves is pooled: three games with almost no win don't lift it")
    x = made([0.05] * 4, [0.2] * 4)
    x[0]["error"], x[1]["error"] = 0.45, 0.05
    say(abs(word(x, plain, table)["error_over_plain"][0] - (0.25 / 0.2 * 0.2 / 0.15 * 0.2 / 0.25 * 0.2 / 0.2) ** 0.25) < 1e-12, "seeds are averaged before the ratio")
    b = beside(x, plain, table)
    say(b["bad_look"] == dict(new=8, plain=8, table=0) and b["twice_plain"] == 1, f"bad cases counted: {b['bad_look']}, over twice the plain network's error {b['twice_plain']}")
    # 2: every row, with the words made from numbers
    kinds = {"the same": ([0.05] * 4, [0.2] * 4, 0.6), "less": ([0.012] * 4, [0.1] * 4, 0.6), "none": ([0.002] * 4, [0.05] * 4, 0.2), "another": ([0.05] * 4, [0.2] * 4, 0.1), "another, second way": ([0.012] * 4, [0.2] * 4, 0.6)}
    good, bad = dict(new=0.03, plain=0.02), dict(new=0.2, plain=0.02)
    rows = [("the same", good, "the same, not run", "loses good moves, too"), ("less", None, "less, not run", "loses fewer good moves than plain layers"), ("less", bad, "less, not run", "loses fewer good moves than plain layers"),
            ("none", None, "none, not run", "belong to plain layers"), ("none", bad, "none, not run", "belong to plain layers"), ("another", good, "another, not run", "errs, but not by losing good moves: say where it errs, by common and rare places"),
            ("another, second way", good, "another, not run", "loses good moves in some games and hardly in others"), ("the same", None, "waits for the fit", "only once the fit"), ("another", None, "waits for the fit", "only once the fit"),
            ("the same", bad, "no verdict: can't hold good play", "too small or wrongly built"), ("another", bad, "no verdict: can't hold good play", "too small or wrongly built"), ("the same", dict(new=0.2, plain=0.2), "no verdict: the aim or the fit", "the aim or the fit is at fault")]
    for build in X.BUILDS:
        for first, fit, row, words in rows:
            v = verdicts(made(*kinds[first]), plain, table, fit, build, True)
            named = all(NAMES[build] in s.lower() for s in v["sentences"]) and not any(NAMES[b] in s.lower() for s in v["sentences"] for b in X.BUILDS if b != build)
            say(v["at_045"]["word"] == first.split(",")[0] and v["row"] == row and words.lower() in v["sentences"][0].lower() and named and json.dumps(v), f"row \"{row}\" ({first}; fit {fit and fit['new']}): every sentence says \"{NAMES[build]}\": {v['sentences'][0]}")
        for kl, there in ((2.9e-3, False), (3.1e-3, True)):
            v = verdicts(made(*kinds["the same"], kl), plain, table, good, build, True)
            say(any("With this rate" in s for s in v["sentences"]) == there, f"moves play {kl / 1e-3:.1f} times as far a pass: {'says' if there else 'does not say'} \"with this rate\"")
        v = verdicts(made(*kinds["the same"]), made([0.019] * 4, [0.1] * 4), table, good, build, True)
        say(v["row"].startswith("couldn't") and "under 0.02" in v["sentences"][0] and NAMES[build] in v["sentences"][0], f"plain networks without the fault: {v['sentences'][0]}")
    # 3: the look at 0.25. Its sentences at their lines, the two games alone, and that it gives no word
    weak = made([0.04, 0.06, 0.002, 0.008], [0.16, 0.18, 0.1, 0.16])        # 0.0275 on average, the first two 0.05
    cases = [([0.00499] * 4, WORKS, WORKS, "just under 0.005"), ([0.0051] * 4, None, None, "just over 0.005"), ([0.01375] * 4, None, None, "at half"), ([0.0138] * 4, CARRIES_NOT, None, "just over half; the two alone are under half of theirs"),
             ([0.0, 0.0, 0.02, 0.02], None, WORKS, "the fault moves to the other two"), ([0.024, 0.024, 0.001, 0.001], None, None, "just under half of the two's own"), ([0.026, 0.026, 0.0, 0.0], None, CARRIES_NOT, "just over half of the two's own"), ([0.04, 0.06, 0.002, 0.008], CARRIES_NOT, CARRIES_NOT, "nothing moves")]
    for looks, whole, two, why in cases:
        x = beside_itself(weak, made(looks, [0.1] * 4), ["g0", "g1"])
        say(x["all"]["sentence"] == whole and x["two"]["sentence"] == two and ("sentence" in x["two_say_else"]) == (whole != two), f"look, {why}: {x['all']['0.045']['look']:.5f} -> {x['all']['0.25']['look']:.5f}: {x['all']['sentence'] or 'only the numbers'}; the two {x['two']['0.045']['look']:.5f} -> {x['two']['0.25']['look']:.5f}: {x['two']['sentence'] or 'only the numbers'}")
    x = beside_itself(weak, made([0.01] * 4, [0.1, 0.1, 0.3, 0.3]), ["g0", "g1"])
    say(x["two_say_else"] == ["error"] and "word" not in json.dumps(x) and "row" not in json.dumps(x), f"whole error rises over all and falls in the two: they say something else in {x['two_say_else']}; no word, no row")
    strong = made([0.02, 0.0, 0.0, 0.0], [0.1] * 4, 0.0)
    for r in strong[2:]:
        r.update(back=0, still=0, look_sunk=r["look"])
    x = beside_itself(weak, strong, ["g0", "g1"])
    say(x["by_game"]["g1"]["0.25"]["back"] is None and abs(x["all"]["0.25"]["back"] - 0.1) < 1e-12 and abs(x["all"]["0.25"]["back45"] - 0.2) < 1e-12 and x["all"]["0.25"]["by_sunk"] == 0 and abs(x["by_game"]["g0"]["0.25"]["look"] - 0.02) < 1e-12, "no sunk move in a game: no rate there, and the pooled ones hold; seeds averaged")
    show_look(x)
    # 4: from files. Stored runs of used dice games pose as the new network
    games = K.GATE["dice"]
    files = lambda arm: lambda game: K.stored(game, arm)                    # noqa: E731
    old = {a: runs_of(games, files(b), a, p) for a, b, p in (("plain", "P", 0.045), ("table", "tP", 0.045))}
    for pose, pull, want in (("P", 0.045, "the same"), ("tP", 0.045, "none"), ("S2", 0.25, ("none", "less"))):
        there = [g for g in games if files(pose)(g)]
        new, plain, table = runs_of(there, files(pose), "ATT", pull, files("P")), *([r for r in x if r["game"] in there] for x in old.values())
        for r in new + plain + table:
            r["kl_a_pass"] = 1.0                                            # those topics didn't write it down
        v = verdicts(new, plain, table, good, "1x20", pose != "P")
        say(v["at_045"]["word"] in want and (pose != "P" or max(abs(y - 1) for k in ("look_over_plain", "error_over_plain") for y in v["at_045"][k]) < 1e-12 and abs(v["beside_045"]["won"]) < 1e-12), f"stored {pose} of {len(there)} used games as the new network: \"{v['at_045']['word']}\", look {v['at_045']['look']:.4f}, error {v['at_045']['error']:.4f}, against the plain network {v['beside_045']['won']:+.4f}")
        if pose == "S2":                                                    # topic 72's networks at 0.045 and F8's at 0.25, used games
            x = beside_itself([r | dict(won=0.0) for r in plain], new, there[:2])      # against itself: 0
            show_look(x)
            say(abs(x["all"]["0.045"]["look"] - np.mean([r["look"] for r in plain])) < 1e-12 and x["all"]["0.25"]["look"] == v["at_045"]["look"], f"the look from files, plain networks of used games: {x['all']['sentence'] or 'only the numbers'}")
        g = R.Game(K.file(there[0]))
        q = R.policies(files(pose)(there[0]), g)["avg", 1, 1000]
        n, _, lead = g.look(q)
        say(abs(sum(where(g, q).values()) - (n[g.choice] * lead[g.choice].max(1)).sum() / 2) < 1e-9 and not q[~g.legal].any(), f"  by places: {', '.join(f'{k} {x:.4f}' for k, x in where(g, q).items())}; illegal moves have no chance")
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("check", "main"):
        sys.exit(__doc__)
    X.begin(f"read {what}")
    sys.exit(dict(check=check, main=main)[what]() is False)
