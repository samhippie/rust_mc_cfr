"""Topic 64: everything the page rests on, counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t64_recount.py          prints what agrees and what doesn't, writes results/t64-recount.md

Takes nothing from the topic's other scripts but the clock, the lock and the processor (t64_core). THE SCORER plays poker by itself: it knows only the rules in the plan (two cards and a public one, each from R ranks
with replacement; ante 1; check or bet, then fold or call; bets b1 and b2; a pair beats a high card), and works out both best answers betting round by betting round in arrays over the three cards. The learner's
game file only says which row of a policy is which place (own card, public card, moves, read from its inputs); its ends, chances and payoffs aren't used.
Then every kept policy's error, the same with exact play at the places never seen and seen under ten times, the settings of all runs, the lines from the plan's words, and the comparison with
results/t64-scores.csv, t64-verdicts.json and the trainer's own readings.
"""

import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t64_core as C                                                        # only settle, turn and Meter

C.settle()
import numpy as np

HOME, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t64"), Path(__file__).resolve().parents[1] / "results"
SIZES, BETS, PULLS = {"thick": (5, 50_000), "thin": (20, 2_000)}, ("1-1", "1-2", "2-4"), (0.045, 0.1)
RATES = {"net": 0.001, "table": 0.003333, "slow": 0.001}
F, K, B = 0, 1, 2                                                           # fold, check or call, bet: the columns of a policy
report, bad = [], 0


def say(ok, text):
    global bad
    bad += not ok
    report.append(f"- {'agrees' if ok else '**DIFFERS**'}: {text}")
    print(("ok   " if ok else "FAIL ") + text, flush=True)


class Poker:
    """Places by (moves of round 1, moves of round 2) as arrays of rows of the policy; round 1 by own card, round 2 by own and public card"""

    def __init__(self, kind, bets):
        self.R, _ = SIZES[kind]
        self.b1, self.b2 = map(int, bets.split("-"))
        g, R = json.loads((HOME / "games" / f"{kind}_{bets.replace('-', '_')}.json").read_text()), self.R
        self.n, self.rows = len(g["inputs"]), {}
        for i, x in enumerate(g["inputs"]):
            late, own, moves = x[2], x[3:3 + R].index(1), x[3 + 2 * R:-2]
            half, words = len(moves) // 2, []
            for m in (moves[:half], moves[half:]):
                words.append("".join("k" if a else "b" if b else "" for a, b in zip(m[::2], m[1::2])))
            at = self.rows.setdefault((words[0], words[1] if late else None), -np.ones((R, R) if late else R, dtype=int))
            where = (own, x[3 + R:3 + 2 * R].index(1)) if late else own
            assert at[where] == -1
            at[where] = i
        assert all((a >= 0).all() for a in self.rows.values()) and len(self.rows) == 4 + 3 * 4 and sum(a.size for a in self.rows.values()) == self.n
        a, b, k = np.ogrid[:R, :R, :R]
        mine, other = a + R * (a == k), b + R * (b == k)
        self.wins = np.sign(mine - other).astype(float)                     # own card, other's card, public card

    def best(self, policy, hero):
        """What the best answer of player `hero` (0, 1) wins against the policy, in chips"""
        R = self.R

        def second(first, moves, pot, w):                                   # w: the other's card and the public card, chance and his moves multiplied; result by own and public card
            turn = len(moves) % 2
            if moves in ("kk", "bk", "kbk"):
                return (pot + (self.b2 if "b" in moves else 0)) * np.einsum("abk,bk->ak", self.wins, w)
            p = policy[self.rows[first, moves]]
            fold = pot * w.sum(0)                                           # by public card: what the other's fold brings
            choices = {"": (K, B), "k": (K, B), "b": (F, K), "kb": (F, K)}[moves]
            out = []
            for a in choices:
                x = w if turn == hero else w * p[:, :, a]
                if a == F:
                    out.append(np.broadcast_to(-fold if turn == hero else pot * x.sum(0), (R, R)))
                else:
                    out.append(second(first, moves + "kb"[a == B], pot, x))
            return np.maximum(*out) if turn == hero else out[0] + out[1]

        def first(moves, w):                                                # w: by the other's card; result by own card
            turn = len(moves) % 2
            if moves in ("kk", "bk", "kbk"):
                return second(moves, "", 1 + (self.b1 if "b" in moves else 0), np.repeat(w[:, None], R, 1) / R).sum(1)
            p, out = policy[self.rows[moves, None]], []
            for a in {"": (K, B), "k": (K, B), "b": (F, K), "kb": (F, K)}[moves]:
                x = w if turn == hero else w * p[:, a]
                out.append(np.full(R, (-1.0 if turn == hero else 1.0) * x.sum()) if a == F else first(moves + "kb"[a == B], x))
            return np.maximum(*out) if turn == hero else out[0] + out[1]

        return first("", np.full(R, 1 / R)).mean()

    def error(self, policy):
        """Both best answers over the payoff range"""
        return (self.best(policy, 0) + self.best(policy, 1)) / (2 * (1 + self.b1 + self.b2))


def read(kind, bets, player, pull):
    stem = HOME / "parts" / f"{kind}-{bets.replace('-', '_')}-{player}-{str(pull).replace('.', 'p')}"
    d = json.loads(Path(f"{stem}.json").read_text())
    x = np.fromfile(f"{stem}.f64", "<f8").reshape(len(d["index"]), d["infosets"], d["actions"])
    passes = [t for w, s, t in d["index"] if w == "net" and s == 1]
    seen = np.fromfile(f"{stem}-seen.i64", "<i8").reshape(len(passes), 2, d["infosets"])
    readings = {(int(r["seed"]), int(r["t"])): r for r in csv.DictReader(open(f"{stem}.csv"))}
    return d, x, passes, seen, readings


def geo(x):
    x = list(x)
    return math.exp(math.fsum(map(math.log, x)) / len(x))


def main():
    stored = {(r["kind"], r["bets"], r["player"], float(r["pull"]), r["who"], int(r["seed"]), int(r["t"])): r for r in csv.DictReader(open(RESULTS / "t64-scores.csv"))}
    v = json.loads((RESULTS / "t64-verdicts.json").read_text())
    games, exact = {}, {}
    for kind in SIZES:
        for bets in BETS:
            g = games[kind, bets] = Poker(kind, bets)
            exact[kind, bets] = np.fromfile(HOME / "exact" / f"{kind}_{bets.replace('-', '_')}.f64", "<f8").reshape(g.n, 3)
    worst = max(games[k].error(exact[k]) for k in games)
    say(0 <= worst < 1e-6, f"exact play in the six games is off by at most {worst:.1e} of the range by a scorer that plays by the rules alone")

    arms = [(k, b, p, a) for k in SIZES for b in BETS for p in ("net", "table") for a in PULLS] + [("thin", b, "slow", a) for b in BETS for a in PULLS]
    off, against, wrong, count, runs, average, places, first, table_even = 0.0, 0.0, [], 0, {}, {}, 0, True, 0.0
    for arm in arms:
        kind, bets, player, pull = arm
        g, best = games[kind, bets], exact[kind, bets]
        d, x, passes, seen, readings = read(*arm)
        o = d["settings"]
        want = dict(kind="net" if player == "net" else "table", rate=RATES[player], end=0.1, alpha=pull, alpha_end=pull, share=0.05, share_end=0.05, games=SIZES[kind][1], every=100, clip=0.2, norm=1.0, noise=1, width=64, ref="own", fall=0,
                    odd=0.0, last_copy=0, double=0, avg=0.99, avg_from=200, scale="each", value="shared", layers="shared", noisy="all", touch=int(kind == "thin"))
        if any(o[k] != w for k, w in want.items()) or d["passes"] != 1000 or passes != sorted({*range(100, 1001, 100), 460, 480, 960, 980}):
            wrong.append(arm)
        start = g.rows["", None]                                            # player 1's first places, one for each card
        first &= all(seen[j, r][start].sum() == t * SIZES[kind][1] for j, t in enumerate(passes) for r in (0, 1))
        for (who, s, t), p in zip(d["index"], x):
            n = seen[passes.index(t), s - 1]
            row = stored[(*arm, who, s, t)]
            found = [g.error(p)] + [g.error(np.where((n < k)[:, None], best, p)) for k in (1, 10)]
            off = max(off, *(abs(a - float(row[c])) for a, c in zip(found, ("error", "exact_unseen", "exact_under10"))))
            places += int((n < 1).sum()) != int(row["unseen"]) or int((n < 10).sum()) != int(row["under10"])
            count += 1
            if (s, t) in readings:
                against = max(against, abs(found[0] - float(readings[s, t][dict(net="level", avg="average")[who]])))
            if who == "net" and player != "net" and (n < 1).any():
                legal = best.shape[1] and (p[n < 1] > 0).sum(1)
                table_even = max(table_even, np.abs(np.where(p[n < 1] > 0, p[n < 1] - 1 / legal[:, None], 0)).max())
            if t in (960, 980, 1000):
                (runs if who == "net" else average).setdefault((*arm, s), []).append(found[0])
    say(not wrong, f"the settings of all {len(arms)} parts, 60 runs, are the plan's" + (f"; not {wrong}" if wrong else ""))
    say(count == len(stored) and off < 1e-12, f"{count:,} policies scored again, each as it is and with exact play at both sets of places: off by at most {off:.0e}; {len(stored):,} rows are stored")
    say(against < 1e-12, f"the trainer's own readings at the same passes: off by at most {against:.0e}")
    say(not places and first, f"places never seen and seen under ten times: {places} rows differ; player 1's first places were visited exactly once a game")
    say(table_even < 1e-6, f"a table at a place it never saw plays evenly, to {table_even:.0e}")

    # the lines, from the plan's words
    assert all(len(x) == 3 for x in runs.values()) and len(runs) == 60
    run = {k: sum(x) / 3 for k, x in runs.items()}
    cell = {arm: geo(run[(*arm, s)] for s in (1, 2)) for arm in arms}
    smooth = {arm: geo(sum(average[(*arm, s)]) / 3 for s in (1, 2)) for arm in arms}

    def ahead(c, kind, tables=("table",)):
        by = {}
        for b in BETS:
            by[b] = min(c[kind, b, "net", a] for a in PULLS) / min(c[kind, b, p, a] for p in tables for a in PULLS)
        return geo(by.values()), by

    close = lambda a, b: abs(a / b - 1) < 1e-9                              # noqa: E731
    p1, by = ahead(cell, "thin")
    word = "go on" if p1 <= 0.67 else "stop" if p1 >= 1 else "between"
    say(close(p1, v["P1"]["ratio"]) and all(close(by[b], v["P1"]["by_bets"][b]) for b in BETS) and word == v["P1"]["verdict"], f"P1: {p1:.4f}, by bets {', '.join(f'{x:.3f}' for x in by.values())}: {word}")
    alone = [ahead({arm: run[(*arm, s)] for arm in arms}, "thin")[0] for s in (1, 2)]
    say(all(close(a, v["P1"]["seed_alone"][str(s)]) for a, s in zip(alone, (1, 2))), f"one seed alone: {alone[0]:.3f} and {alone[1]:.3f}")
    spread = {arm: max(run[(*arm, s)] for s in (1, 2)) / min(run[(*arm, s)] for s in (1, 2)) for arm in arms if arm[2] != "slow"}
    noisy, thin = [k for k, x in spread.items() if x >= 2], [k for k, x in spread.items() if x >= 2 and k[0] == "thin"]
    noise = "stop" if len(noisy) > 24 / 4 or len(thin) > 12 / 4 else "fine"
    say(len(spread) == 24 and (len(noisy), len(thin), noise) == (v["noise"]["noisy"], v["noise"]["noisy_thin"], v["noise"]["verdict"]), f"noise: {len(noisy)} of 24 cells, {len(thin)} of 12 thin ones, largest {max(spread.values()):.2f}: {noise}")
    whole = "stop" if word == "stop" else "stop, too noisy" if noise == "stop" else word
    say(whole == v["result"], f"result: {whole}")
    both, by = ahead(cell, "thin", ("table", "slow"))
    says = "table's rate" if word == "go on" and both > 0.67 else "nothing to add"
    say(close(both, v["control"]["ratio"]) and all(close(by[b], v["control"]["by_bets"][b]) for b in BETS) and says == v["control"]["says"], f"control: {both:.4f} against the better of both rates, by bets {', '.join(f'{x:.3f}' for x in by.values())}: {says}")
    thick, _ = ahead(cell, "thick")
    say(close(thick, v["thick"]["ratio"]) and all(close(ahead(smooth, k)[0], v["averaged"][k]) for k in SIZES), f"thick games {thick:.3f}; averaged weights thin {ahead(smooth, 'thin')[0]:.3f}, thick {ahead(smooth, 'thick')[0]:.3f}")
    pull = {f"{k} {p}": geo(cell[k, b, p, 0.1] / cell[k, b, p, 0.045] for b in BETS) for k in SIZES for p in ("net", "table")}
    say(all(close(x, v["pull"][k]["ratio"]) for k, x in pull.items()), "error at pull 0.1 over 0.045: " + ", ".join(f"{k} {x:.2f}" for k, x in pull.items()))
    text = f"Recount of topic 64 (`t64_recount.py`): {len(report) - bad} of {len(report)} agree.\n\n" + "\n".join(report) + "\n"
    (RESULTS / "t64-recount.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(report) - bad} of {len(report)} agree")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    meter = C.Meter("recount")
    with C.turn(90):
        main()
    sys.exit(bad > 0)
