"""F3: tables and verdicts (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f3_tables.py test         the verdict code on made-up numbers, on both sides of every line. Has to pass before anything else
    python experiments/f3_tables.py verdicts     only once all ten games are scored: results/f3-verdicts.json, f3-tables.md, f3-scores.csv

Share = what an attacker's own policy wins over what a perfect answer wins, the mean of the two seeds, then of the ten games; band: 90%, from 10,000 redrawings of the games. Judged at pass 200.
"""

import csv
import json
import sys

sys.dont_write_bytecode = True
import f3_core as F
import numpy as np

C = F.C
LINED = ("copy", "copy+odd", "fresh", "fresh+odd")                          # `early` has no line and isn't what the ML session hears of
NOTHING = "none of these finds most of it in 200 passes"


def band(x):
    """Mean by game, and its 90% band"""
    x = np.asarray(x, float)
    pick = np.random.default_rng(61).integers(0, len(x), (10_000, len(x)))
    return [float(x.mean()), *(float(q) for q in np.quantile(x[pick].mean(1), (0.05, 0.95)))]


def verdicts(share):
    """share: arm -> ten numbers, one a game, at pass 200"""
    out = {"share": {a: band(x) for a, x in share.items()}}
    m = out["share"]["copy"][0]
    out["R1"] = dict(x=out["share"]["copy"], says="it doesn't try" if m <= 1 / 3 else "the target moved" if m >= 2 / 3 else "both")
    for name, arm in (("R2", "copy+odd"), ("R3", "fresh")):
        d = band(np.subtract(share[arm], share["copy"]))
        out[name] = dict(x=d, says="the advice" if d[0] >= 0.25 and d[1] > 0 else "not the advice" if d[0] <= 0.1 else "between")
    if out["R1"]["says"] == "it doesn't try" and out["R2"]["says"] == "not the advice":              # amendment 5
        out["R1"]["page"] = "a copy proves little, against a fixed target, too; NOT that trying is the reason"
    best = max(LINED, key=lambda a: out["share"][a][0])
    out["told"] = best if out["share"][best][0] >= 2 / 3 else NOTHING
    return out


def test():
    wave = np.array([-1, 1] * 5) * 0.01
    wide = np.array([-1, 1] * 5) * 0.9
    ok = []

    def case(name, want, **x):
        """x: an arm's ten numbers; arms that aren't named get 0.05"""
        got = verdicts({a: x.get(a.replace("+", "_"), np.full(10, 0.05)) for a in F.ARMS})
        have = {"R1": got["R1"]["says"], "R2": got["R2"]["says"], "R3": got["R3"]["says"], "told": got["told"], "page": "page" in got["R1"]}
        ok.append(all(have[k] == v for k, v in want.items()))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: " + ", ".join(f"{k} {have[k]}" for k in want))

    case("copy at 0.33", dict(R1="it doesn't try", page=True), copy=0.33 + wave)
    case("copy at 0.34", dict(R1="both", page=False), copy=0.34 + wave)
    case("copy at 0.66", dict(R1="both"), copy=0.66 + wave)
    case("copy at 0.67", dict(R1="the target moved", told="copy"), copy=0.67 + wave)
    case("copy negative", dict(R1="it doesn't try"), copy=-0.4 + wave)
    for arm, r in (("copy_odd", "R2"), ("fresh", "R3")):
        for gain, wobble, want in ((0.26, wave, "the advice"), (0.24, wave, "between"), (0.11, wave, "between"), (0.09, wave, "not the advice"), (-0.5, wave, "not the advice"), (0.3, wide, "between"), (0.05, wide, "not the advice")):
            case(f"{arm} ahead by {gain}, {'wide' if wobble is wide else 'narrow'}", {r: want}, copy=np.full(10, 0.2), **{arm: 0.2 + gain + wobble})
    case("even play is the advice, so the reason may be named", dict(R1="it doesn't try", R2="the advice", page=False), copy=0.1 + wave, copy_odd=0.5 + wave)
    case("best at 0.66", dict(told=NOTHING), fresh=0.66 + wave)
    case("best at 0.67", dict(told="fresh"), fresh=0.67 + wave, fresh_odd=0.6 + wave)
    case("best is fresh+odd", dict(told="fresh+odd"), fresh=0.7 + wave, fresh_odd=0.8 + wave)
    case("early is best, but has no line", dict(told=NOTHING), early=0.9 + wave)
    b = band(np.arange(10.0))
    ok.append(b[0] == 4.5 and 2.8 < b[1] < 3.2 and 5.8 < b[2] < 6.2)
    x = made_up()
    s, d = tables(x)
    ok.append(abs(d["share"]["copy", 200][0] - 0.5) < 1e-12 and abs(d["share"]["fresh", 10][0] - 0.25) < 1e-12 and abs(d["folds"]["copy", 200] - 0.2) < 1e-12 and abs(d["put_back"]["copy", 200] - 0.3) < 1e-12 and abs(d["move"]["copy", 200] - 0.4) < 1e-12)
    print(f"{'ok  ' if all(ok[-2:]) else 'FAIL'} the band of 0 to 9: {b[0]:.1f} ({b[1]:.1f} to {b[2]:.1f}); made-up scores of two games come back as shares")
    print(f"{sum(ok)} of {len(ok)}")
    (F.HOME / "tables-tested.json").write_text(json.dumps(dict(go=all(ok))))
    sys.exit(not all(ok))


def made_up():
    """Two games, two seeds: the attacker `copy` ends at half of the perfect 0.1, and 40% of that comes from the folds, 60% from the dropped moves"""
    x = {}
    for g in (1, 2):
        x[g] = dict(targets=[dict(seed=s, best=0.1, kind_best=0.08, safe=9, folds=3, dropped=2, lead=4, chance=[1e-4, 1e-5], perfect=dict(wins=0.1, no_folds=0.08, put_back=0.05, move=[1.0, 0.0])) for s in (1, 2)], attackers=[])
        for s in (1, 2):
            for arm in F.ARMS:
                for t in F.KEPT:
                    w = 0.05 * (0.5 if t < 200 and arm != "copy" else 1) + (0.01 if s == 1 else -0.01)
                    x[g]["attackers"].append(dict(arm=arm, seed=s, t=t, wins=w, no_folds=w - 0.02, put_back=w - 0.03, move=[0.8, 0.0]))
    return x


def tables(x):
    """x: game -> f3_score's numbers. Shares of the perfect answer's winnings; by arm and pass: per game first, then over games"""
    games, d = list(x), dict(share={}, by_game={}, folds={}, put_back={}, move={}, found={})
    best = {(g, t["seed"]): t["best"] for g in games for t in x[g]["targets"]}
    for arm in F.ARMS:
        for t in F.KEPT:
            r = {(g, a["seed"]): a for g in games for a in x[g]["attackers"] if (a["arm"], a["t"]) == (arm, t)}
            per = lambda f: [np.mean([f(r[g, s], best[g, s]) for s in F.SEEDS]) for g in games]                                       # noqa: E731, B023
            d["by_game"][arm, t] = per(lambda a, b: a["wins"] / b)
            d["share"][arm, t] = band(d["by_game"][arm, t])
            d["folds"][arm, t] = float(np.mean(per(lambda a, b: (a["wins"] - a["no_folds"]) / b)))
            d["put_back"][arm, t] = float(np.mean(per(lambda a, b: (a["wins"] - a["put_back"]) / b)))
            moves = [m for a in r.values() for m in a["move"]]
            d["move"][arm, t], d["found"][arm, t] = float(np.mean(moves)), float(np.mean(np.array(moves) > 0.5))
    targets = [t for g in games for t in x[g]["targets"]]
    d["targets"] = dict(best=float(np.mean([t["best"] for t in targets])), dropped=float(np.mean([t["dropped"] for t in targets])), lead=float(np.mean([t["lead"] for t in targets])), places=sum(t["dropped"] for t in targets),
                        safe=float(np.mean([t["safe"] for t in targets])), folds=float(np.mean([t["folds"] for t in targets])), chance=float(np.median([c for t in targets for c in t["chance"]])), below=float(np.mean([c < 1e-5 for t in targets for c in t["chance"]])))
    p = [np.mean([[(t["best"] - t["perfect"]["no_folds"]) / t["best"], (t["best"] - t["perfect"]["put_back"]) / t["best"], (t["best"] - t["kind_best"]) / t["best"]] for t in x[g]["targets"]], 0) for g in games]
    d["perfect"] = [float(v) for v in np.mean(p, 0)]
    d["perfect_move"] = float(np.mean([m for t in targets for m in t["perfect"]["move"]]))
    lines = ["| Arm | " + " | ".join(f"pass {t}" for t in F.KEPT) + " |", "|---|" + "---|" * len(F.KEPT)]
    cell = lambda v: f"{100 * v[0]:.0f}% ({100 * v[1]:.0f} to {100 * v[2]:.0f})"                                                      # noqa: E731
    lines += [f"| {arm} | " + " | ".join(cell(d["share"][arm, t]) for t in F.KEPT) + " |" for arm in F.ARMS]
    lines += ["", "| Pass 200 | all | less if the target no longer folds hands that can't lose | less if its play at the dropped moves is the target's | chance of the better move there | places with more than half |", "|---|---|---|---|---|---|"]
    lines += [f"| {arm} | {100 * d['share'][arm, 200][0]:.1f}% | {100 * d['folds'][arm, 200]:.1f}% | {100 * d['put_back'][arm, 200]:.1f}% | {100 * d['move'][arm, 200]:.1f}% | {100 * d['found'][arm, 200]:.0f}% |" for arm in F.ARMS]
    lines += [f"| a perfect answer | 100% | {100 * d['perfect'][0]:.1f}% | {100 * d['perfect'][1]:.1f}% | {100 * d['perfect_move']:.1f}% | |"]
    lines += ["", "| Chance of the better move at the dropped places | " + " | ".join(f"pass {t}" for t in F.KEPT) + " |", "|---|" + "---|" * len(F.KEPT)]
    lines += [f"| {arm} | " + " | ".join(f"{100 * d['move'][arm, t]:.1f}%" for t in F.KEPT) + " |" for arm in F.ARMS]
    return lines, d


def judge():
    if not json.loads((F.HOME / "tables-tested.json").read_text())["go"]:
        sys.exit("the test comes first")
    games = C.draws()
    if missing := [g for g in games if not (F.SCORES / f"{g}.json").exists()]:
        sys.exit(f"not all games are scored: {missing}")
    x = {g: json.loads((F.SCORES / f"{g}.json").read_text()) for g in games}
    lines, d = tables(x)
    v = verdicts({a: d["by_game"][a, 200] for a in F.ARMS})
    (C.RESULTS / "f3-verdicts.json").write_text(json.dumps(v | dict(targets=d["targets"], games=games, by_game={a: d["by_game"][a, 200] for a in F.ARMS}), indent=1))
    lines += ["", "| Game | " + " | ".join(F.ARMS) + " |", "|---|" + "---|" * len(F.ARMS)] + [f"| {g} | " + " | ".join(f"{100 * d['by_game'][a, 200][i]:.0f}%" for a in F.ARMS) + " |" for i, g in enumerate(games)]
    (C.RESULTS / "f3-tables.md").write_text("Share of a perfect answer's winnings, mean of ten games, two seeds each (90% band by redrawing the games)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    with open(C.RESULTS / "f3-scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "target", "arm", "pass", "best", "wins", "no_folds", "put_back", "dropped", "move"])
        for g in games:
            t = {t["seed"]: t for t in x[g]["targets"]}
            for s in F.SEEDS:
                w.writerow([g, s, "perfect", "", *(f"{v:.12g}" for v in (t[s]["best"], t[s]["best"], t[s]["perfect"]["no_folds"], t[s]["perfect"]["put_back"])), t[s]["dropped"], ""])
            for a in x[g]["attackers"]:
                w.writerow([g, a["seed"], a["arm"], a["t"], *(f"{v:.12g}" for v in (t[a["seed"]]["best"], a["wins"], a["no_folds"], a["put_back"])), len(a["move"]), f"{np.mean(a['move']):.6g}" if a["move"] else ""])
    print("\n".join(lines))
    print({k: (v[k]["says"], [round(z, 3) for z in v[k]["x"]], v[k].get("page", "")) for k in ("R1", "R2", "R3")}, "| told:", v["told"])
    print(d["targets"], "perfect answer's losses by kind", d["perfect"])


if __name__ == "__main__":
    {"test": test, "verdicts": judge}[sys.argv[1]]()
