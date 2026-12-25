"""Topic 46, stage 1, parts A and C: do small networks have holes at the places that self-play has left, and do they guess well where nobody taught them?

    python experiments/t46_stage1.py test       t46_learn.py's tests, the scoring on the analysis session's stored policies, the verdicts on made-up numbers
    python experiments/t46_stage1.py run        A's training, then C's fits, two at a time. Prints no result. Again until "all done"
    python experiments/t46_stage1.py score      once all of a part's runs are done: results/t46-stage1-holes.csv.gz and -guesses.csv.gz
    python experiments/t46_stage1.py tables     results/t46-stage1-tables.md
    python experiments/t46_stage1.py status

Plan and amendments 1 to 12: research_topics_4/46-do-networks-forget-places-they-left.md in claude-scratch. What needs PyTorch is in t46_learn.py. Raw data:
F:/claude-hdd-scratch/rust_mc_cfr-lab/t46/stage1/A (every run's levels, and its policy after every 100th pass) and /C (every guess).

A, HOLES. Topic 45's `net` (part 2) on four of its games, seeds 1 to 4, trained again with the policies kept. A place is rare if the median of its expected visits over
the four runs and passes 800, 900 and 1,000 is under 1. Scored: the policy after pass 1,000 as it is, and with exact play, the run's own old answer or random play at
all rare places. Old answer: from the last kept pass with at least one expected visit; pass 1,000 itself, or none: it stays as it is.
Verdict (`counts`): hole factor = exp(mean over seeds of ln(as it is / exact play there)) at least 1.5, and mean ln(as it is / old answers) at least half of mean
ln(as it is / exact play there).

C, GUESSING. On topic 45's 18 games of part 2: the infosets are dealt into five parts, each left out once; the network is fitted to exact play at the others. At the
left-out places it is compared with one answer for all, the average exact play of the taught places. The network is better on a game if both are lower, each averaged
over five folds and four seeds: the mean distance to exact play over the left-out places with at least two legal actions, and ln(level) with exact play at the taught
places. It holds with at least 14 of 18 (`better`, `holds`). A fit is called poor if, with the network's own play at the taught places and exact play at the left-out
ones, the level is over 1.5 times that of exact play everywhere (`POOR`, set before any fit was made).
"""

import json
import math
import msvcrt
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import t45_part2 as T                                                       # its list of 18 games and its look for the ML session's log; its folders are only read

import numpy as np
import pandas as pd

G, R = T.G, T.R
HOME, RESULTS = G.HOME.parent / "t46" / "stage1", G.RESULTS
LEARN = G.ROOT / "experiments/t46_learn.py"
STORED = "C:/Users/Sam/repos/claude-scratch/research_notes/network-lag-larger/policies.csv.gz"      # read only
FOUR = ["25286", "85726", "45055", "39293"]
MOST = 0.5 * 3600                                                           # core-seconds, tests included
FACTOR, HALF, NEEDED, POOR = 1.5, 0.5, 14, 1.5
LOCK = threading.Lock()


class Meter(G.Meter):
    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def torch(*args):
    p = subprocess.run([G.TORCH, "-B", "-W", "ignore", str(LEARN), *map(str, args)], capture_output=True, text=True, creationflags=0x40)
    if p.returncode:
        raise RuntimeError(p.stdout[-800:] + p.stderr[-800:])
    return p.stdout


def eighteen():
    return [R.short(T.stem(g)) for g in T.games().game]


def json_of(g):
    return G.HOME / "games" / f"signal_seed_{g}.json"


def rows_of(g):
    return HOME / "A" / f"signal_seed_{g}-net-1-4.csv"


def policies_of(g):
    return HOME / "A" / f"signal_seed_{g}-policies.csv.gz"


def guesses_of(g):
    return HOME / "C" / f"signal_seed_{g}-guesses.csv.gz"


def cost(part, g):
    """Core-seconds, a rough forecast"""
    game = json.loads(json_of(g).read_text())
    return T.forecast(f"signal_seed_{g}", 4) + 15 if part == "A" else 10 + 0.06 * len(game["player"])


def jobs():
    a = sorted(FOUR, key=lambda g: -cost("A", g))
    c = sorted(eighteen(), key=lambda g: -cost("C", g))
    return [("A", g, rows_of(g), ("train", rows_of(g), policies_of(g), json_of(g))) for g in a] + [("C", g, guesses_of(g), ("fit", guesses_of(g), json_of(g))) for g in c]


def run(meter):
    """Two at a time, or one with "one"; nothing new once the ML session's training logs (unless its level was taken) or if the limit would be crossed"""
    running, said = {}, []

    def work():
        while True:
            with LOCK:
                meter.write()
                todo = [j for j in jobs() if not j[2].exists() and j[2] not in running]
                if said or not todo:
                    return
                part, g, out, args = todo[0]
                if why := slow():
                    said.append(why)
                    return
                if (end := spent() + sum(max(0, c - (time.time() - t)) for t, c in running.values()) + cost(part, g)) > MOST:
                    said.append(f"{part} {g} would probably cross 0.5 core-hours ({end / 60:.1f} core-minutes)")
                    return
                running[out] = time.time(), cost(part, g)
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                torch(*args)
            except RuntimeError as e:
                said.append(f"{part} {g} failed: {e}")
                return
            finally:
                with LOCK:
                    running.pop(out)
    n = 1 if T.log() else 2
    with ThreadPoolExecutor(n) as pool:
        for f in [pool.submit(work) for _ in range(n)]:
            f.result()
    meter.write()
    done = [j[0] for j in jobs() if j[2].exists()]
    print(f"A {done.count('A')} of 4, C {done.count('C')} of 18, {spent() / 60:.1f} core-minutes, {time.time() - G.BEGUN:.0f} s; " + (f"stopped: {'; '.join(said)}" if said else "all done"), flush=True)


def slow():
    """Why nothing may start because of the ML session's training, or None. Its level without us is written to levels.json by hand, with how it was taken"""
    if (now := T.log()) is None:
        return None
    file = HOME / "levels.json"
    level = (json.loads(file.read_text()) if file.exists() else {}).get(now.parent.name)
    last = [json.loads(x)["iter_s"] for x in now.read_text().splitlines()[-3:]]
    if level is None:
        return f"the training {now.parent.name} is running and has no level yet"
    return f"the training {now.parent.name} is slow: {last} s an iteration, without us {level}" if np.median(last) > 1.05 * level else None


# ---------------------------------------------------------------- scoring, and the verdicts


def score():
    for part, names, there, call, out in (("A", FOUR, rows_of, "holes", "holes"), ("C", eighteen(), guesses_of, "guesses", "guesses")):
        if not all(there(g).exists() for g in names):
            print(f"{part}: not all runs are done, nothing scored")
            continue
        tmp = HOME / f"{out}.csv"
        torch(call, tmp, HOME / part, *names)
        pd.read_csv(tmp, dtype={"game": str}).to_csv(RESULTS / f"t46-stage1-{out}.csv.gz", index=False)
        print(f"{part}: scored")


def hole(d):
    """d: as_is, exact, old by seed (and pass). The hole factor, the share of it that old answers close, and whether the game counts"""
    deep, back = np.log(d.as_is / d.exact).mean(), np.log(d.as_is / d.old).mean()
    return dict(factor=math.exp(deep), share=back / deep if deep > 0 else math.nan, counts=bool(math.exp(deep) >= FACTOR and back >= HALF * deep))


def means(d):
    """d: one kind of player on one game, a row a fold and seed. The two parts of "better" """
    return dict(distance=d.distance.mean(), level=math.exp(np.log(d.level).mean()))


def better(a, b):
    """Both lower; a tie isn't better"""
    return a["distance"] < b["distance"] and a["level"] < b["level"]


def holds(count):
    return count >= NEEDED


def verdict_tests():
    f = lambda a, e, o: pd.DataFrame(dict(as_is=a, exact=e, old=o))
    one, x = [1.0] * 4, lambda v: [v] * 4
    ok = [hole(f(x(4), one, x(1.99)))["counts"], not hole(f(x(4), one, x(2.01)))["counts"], hole(f(x(1.501), one, one))["counts"], not hole(f(x(1.499), one, one))["counts"], not hole(f(x(9), one, x(9)))["counts"], not hole(f(one, one, one))["counts"]]
    # means of ln over seeds, not of ratios and not seed by seed: factors 1, 1, 1, 16 make 2; old answers close the one hole to 4
    h = hole(f([1, 1, 1, 16], one, [1, 1, 1, 4]))
    ok += [abs(h["factor"] - 2) < 1e-12, abs(h["share"] - 0.5) < 1e-12, h["counts"]]
    ok += [abs(hole(f([8, 2, 2, 8], [2, 1, 1, 2], [4, 1, 1, 4]))["share"] - 2 / 3) < 1e-12]
    m = means(pd.DataFrame(dict(distance=[0.1, 0.3], level=[0.01, 0.04])))
    ok += [abs(m["distance"] - 0.2) < 1e-12, abs(m["level"] - 0.02) < 1e-12]
    a = lambda d, l: dict(distance=d, level=l)
    ok += [better(a(1, 1), a(2, 2)), not better(a(1, 2), a(2, 1)), not better(a(2, 1), a(1, 2)), not better(a(1, 1), a(1, 2)), not better(a(1, 1), a(2, 1)), not better(a(2, 2), a(1, 1))]
    ok += [holds(14), holds(18), not holds(13), len(eighteen()) == 18, set(FOUR) < set(eighteen())]
    print(f"{'ok  ' if all(ok) else 'FAIL'} verdict code: {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers")
    return all(map(bool, ok))


def levels():
    """The exact level of every game, as in topic 45"""
    d = pd.read_csv(G.TABLE, keep_default_na=False)
    return {g: float(x) for g, x in zip(d.game.str.split("=").str[1], d.exact) if x}


def check():
    """The scoring on the analysis session's stored policies, with its script's own definition of rare"""
    # what check-splice.py prints: as it is, old answers; the plan has them with one decimal, 12.35 and 1.25 rounded up
    want = {"35546": ([2.02, 12.90, 12.35, 7.47], [2.02, 1.48, 1.00, 1.25]), "60568": ([1.43, 1.86, 1.24, 1.36],) * 2}
    exact, good = levels(), True
    d = [line.split() for line in torch("check", STORED, "35546", "60568").splitlines()]
    for g in ("35546", "60568"):
        x = np.array([[float(v) for v in r[3:7]] for r in d if r[:2] == ["check", g]]) / exact[g]
        n = [r[7:] for r in d if r[:2] == ["check", g]]
        off = next(float(r[2]) for r in d if r[:2] == ["visits", g])
        ok = [abs(round(v, 2) - w) < 1e-9 for k, col in enumerate((0, 2)) for v, w in zip(x[:, col], want[g][k])] + [g != "60568" or 1 / 1.01 < v < 1.01 for v in x[:, 0] / x[:, 1]]
        good &= all(ok) and off < 1e-4 and len(x) == 4
        print(f"{'ok  ' if all(ok) else 'FAIL'} stored policies of {g}: as it is {np.round(x[:, 0], 2)}, exact play there {np.round(x[:, 1], 2)}, old answers {np.round(x[:, 2], 2)}, random {np.round(x[:, 3], 2)}; places, older, visited, never {n}; visits off the stored ones by at most {off:.0e}")
    return good


def test():
    p = subprocess.run([G.TORCH, "-B", "-W", "ignore", str(LEARN), "test"], creationflags=0x40)
    good = [p.returncode == 0, verdict_tests(), check()]
    print("all tests hold" if all(good) else "A TEST FAILS")


# ---------------------------------------------------------------- tables


def same_rows(g):
    """Part A's levels against the ones topic 45 stored for `net`, line by line without the seconds: (the same, how many)"""
    want = [x.rsplit(",", 1)[0] for f in sorted(T.PARTS.glob(f"signal_seed_{g}-net-*.csv")) for x in open(f)]
    have = [x.rsplit(",", 1)[0] for x in open(rows_of(g))]
    return sum(a == b for a, b in zip(have[1:], want[1:])) if len(have) == len(want) else -1, len(want) - 1


def part_a(exact):
    d = pd.read_csv(RESULTS / "t46-stage1-holes.csv.gz", dtype={"game": str})
    now = d[(d.rare == "game") & (d["at"] == 1000)]
    judged = {g: hole(now[now.game == g]) for g in FOUR}
    count = sum(x["counts"] for x in judged.values())
    out = ["## A. Holes in four stored games", "", f"**{count} of 4 games count** (hole factor at least {FACTOR}, old answers close at least half of it).", ""]
    share = lambda x: f"{100 * x['share']:.0f}%" if x["factor"] > 1.05 else "no hole"
    rows = []
    for g in FOUR:
        n, x = now[now.game == g], judged[g]
        geo = lambda c: f"{math.exp(np.log(n[c]).mean()) / exact[g]:.2f}"
        rows.append([g, geo("as_is"), geo("exact"), geo("old"), geo("random"), f"**{x['factor']:.2f}**", share(x), "**counts**" if x["counts"] else "doesn't count"])
    out += ["Levels over the game's exact level, geometric means of four seeds.", ""] + R.grid(["Game", "As it is", "Exact play there", "Old answers", "Random play", "Hole factor", "Closed by old answers", "Verdict"], rows)
    seeds = lambda y: [[r.game, r.seed, *(f"{getattr(r, k) / exact[r.game]:.2f}" for k in ("as_is", "exact", "old", "random")), f"{r.as_is / r.exact:.2f}", r.places, r.older, r.visited_then, r.never] for r in y.itertuples()]
    head = ["Game", "Seed", "As it is", "Exact play there", "Old answers", "Random play", "Factor", "Rare places", "with an older answer", "stay: visited at pass 1,000", "stay: never visited"]
    out += ["### By seed", ""] + R.grid(head, seeds(now))
    rows = []
    for g in FOUR:
        n, all3, own = now[now.game == g], hole(d[(d.game == g) & (d.rare == "game")]), hole(d[(d.game == g) & (d.rare == "run")])
        rows.append([g, f"{int((n.as_is / n.exact >= FACTOR).sum())} of 4", f"{judged[g]['factor']:.2f}, {share(judged[g])}", f"{all3['factor']:.2f}, {share(all3)}", f"{own['factor']:.2f}, {share(own)}"])
    out += ["### Beside it, no verdict (amendment 7)", "", "Hole factor and share closed by old answers.", ""] + R.grid(["Game", f"Seeds with a factor of at least {FACTOR}", "As judged", "Over passes 800, 900 and 1,000", "Rare by the script: this run, pass 1,000"], rows)
    out += ["By seed with the script's definition:", ""] + R.grid(head, seeds(d[d.rare == "run"]))
    same = {g: same_rows(g) for g in FOUR}
    out += ["Levels against topic 45's stored `net`, all columns but the seconds: " + ", ".join(f"{g} {a} of {b} the same" for g, (a, b) in same.items()) + ".", ""]
    return out, count


def part_c(exact):
    d = pd.read_csv(RESULTS / "t46-stage1-guesses.csv.gz", dtype={"game": str})
    names, m = eighteen(), {}
    for (g, who, steps), x in d.groupby(["game", "who", "steps"]):
        m[g, who, steps] = means(x)
    count = lambda steps, rival, rule: sum(rule(m[g, "network", steps], m[g, rival, 0]) for g in names)
    closer, lower = lambda a, b: a["distance"] < b["distance"], lambda a, b: a["level"] < b["level"]
    main, hard = count(1500, "average", better), count(1500, "same kind", better)
    out = ["## C. Does the network guess better than one answer for all?", "", f"**Better on {main} of 18 games: it {'holds' if holds(main) else 'does not hold'}** (at least {NEEDED} needed)." + (f" **But it beats the harder rival, the average of the same player's places with the same legal actions, on only {hard} of 18.**" if holds(main) and not holds(hard) else f" Against the harder rival: {hard} of 18."), ""]
    rows = [[f"after {n:,} steps", name, count(n, rival, better), count(n, rival, closer), count(n, rival, lower)] for n in (1500, 500) for name, rival in (("one answer for all", "average"), ("same player, same legal actions", "same kind"), ("random play", "random"))]
    out += R.grid(["Network", "Against", "Better in both, of 18", "Closer", "Lower level"], rows)
    who = [("network", 1500), ("average", 0), ("same kind", 0), ("random", 0), ("network", 500)]
    label = ["Network", "One answer", "Harder rival", "Random", "Network, 500 steps"]
    info = d[(d.who == "network") & (d.steps == 1500) & (d.seed == 1)].groupby("game").places.sum()
    for title, key, form in (("Mean distance to exact play at the left-out places", "distance", lambda g, x: f"{x:.3f}"), ("Level with the guess at the left-out places, over the game's exact level", "level", lambda g, x: f"{x / exact[g]:.2f}")):
        out += [f"### {title}", ""] + R.grid(["Game", "Places with a choice", *label, *(["Better in both"] if key == "level" else ["Closer"])],
            [[g, info[g], *(form(g, m[g, w, n][key]) for w, n in who), "yes" if (better if key == "level" else closer)(m[g, "network", 1500], m[g, "average", 0]) else "no"] for g in names])
    fit = {g: (m[g, "network at taught places", 1500], m[g, "network at taught places", 500], m[g, "exact", 0]["level"]) for g in names}
    poor = [g for g in names if fit[g][0]["level"] > POOR * fit[g][2]]
    out += ["### How well the fit holds the taught places", "", f"The network's own play at the taught places, exact play at the left-out ones. Poor (level over {POOR} times that of exact play everywhere): {', '.join(poor) if poor else 'none'}.", ""]
    out += R.grid(["Game", "Mean distance, taught places", "Level over exact play everywhere", "after 500 steps: distance", "level"], [[g, f"{a['distance']:.4f}", f"{a['level'] / e:.3f}", f"{b['distance']:.4f}", f"{b['level'] / e:.3f}"] for g, (a, b, e) in fit.items()])
    alone = d[d.who == "same kind"].groupby("game").without_alike.sum()
    out += [f"Left-out places without a taught place of the same player with the same legal actions, where the harder rival plays the one answer for all: {', '.join(f'{g} {n}' for g, n in alone.items() if n) or 'none'}.", ""]
    return out, main, hard


def tables():
    exact, out = levels(), ["# Topic 46, stage 1, parts A and C, tables", "", "Written by `experiments/t46_stage1.py tables`; how each number is made is described there. Games by their seed, `signal:seed=`.", ""]
    for name, part in (("holes", part_a), ("guesses", part_c)):
        out += part(exact)[0] if (RESULTS / f"t46-stage1-{name}.csv.gz").exists() else [f"## {name}: not scored yet", ""]
    out += [f"{spent() / 60:.1f} core-minutes in all."]
    (RESULTS / "t46-stage1-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def status():
    done = [j[0] for j in jobs() if j[2].exists()]
    print(f"A {done.count('A')} of 4, C {done.count('C')} of 18, {spent() / 60:.1f} of {MOST / 60:.0f} core-minutes; may something start? {slow() or 'yes'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    known = {k: v for k, v in globals().items() if k in ("test", "run", "score", "tables", "status")}
    if what not in known:
        sys.exit(__doc__)
    G.idle()
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    if what == "status":
        sys.exit(status())
    only = open(HOME / "lock", "w")
    try:
        msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)                  # one driver at a time; free again when it ends
    except OSError:
        sys.exit("another call of this driver is running")
    meter = Meter(what)
    run(meter) if what == "run" else known[what]()
