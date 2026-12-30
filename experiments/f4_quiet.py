"""Follow-up F4 of theory side batch 2: can UC without checks before pass 100 (`/warmup:100`, "quiet UC") be the one rule for full passes? Plan and lines: topics/theory/side-2/F4.md

    f4_quiet.py trial                 a few used trees, six arms: what a run costs, and whether the checks are counted right -> HOME/trial.jsonl
    f4_quiet.py draw                  every game of the test -> results/f4-quiet-games.csv (every draw of a tree: HOME/draws.csv)
    f4_quiet.py run SET PART PARTS [NODES]   SET fresh | easy | tables | published | large | large-more | stuck | old -> HOME/runs-SET-PART.jsonl. Finished games are kept. NODES: none larger
    f4_quiet.py trainer               five games in the main program and in the lab -> HOME/trainer.txt
Read by f4_quiet_read.py. No noise is added to the trees. All runs by the lab's program LAB, one thread. (The other f4_*.py belong to F4 of batch 7.)"""
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HOME = Path("F:/claude-hdd-scratch/theory/F4")
RESULTS = Path(__file__).resolve().parent.parent / "results"
SIDE = Path(__file__).resolve().parents[3] / "topics/theory/side-2"
GAMES = RESULTS / "f4-quiet-games.csv"
LAB = "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe"
TRAINER = "F:/claude-hdd-scratch/rust_mc_cfr-lab/after-move/target/release/rust_mc_cfr.exe"      # built on 28 December 2026 at 12:45. The trainer's own sources haven't changed since but for one comment
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
ARMS = {"uc": UC, "q30": UC + "/warmup:30", "q100": UC + "/warmup:100", "q300": UC + "/warmup:300", "half": "pdcfr+/guess:cur:1:0.5", "c23": "pdcfr+/pull:23"}
SETS = {"fresh": list(ARMS), "easy": list(ARMS), "tables": list(ARMS), "published": list(ARMS), "large": ["uc", "q100", "half", "c23"], "large-more": ["q30", "q300"], "stuck": ["uc", "q100"], "old": ["uc", "q100"]}
FAMILIES = ("signal", "duel", "leduc", "liars-dice", "goofspiel")
MOST, END, AFTER = 10_000, 1e-10, 300                          # passes, the error (over the payoff range) at which a run ends, and the earliest pass at which it may
DEAREST = {"large": 6.0, "old": 12.0}                          # large and old trees: no run is planned for more seconds than this. The cap is the same for all arms of a tree
COPY = "+scale:1.0000000003"                                   # stuck and old games are run on a copy: UC's old bad luck there doesn't count again
OLD = ["goofspiel:5:order=fixed", "goofspiel:5:info=winners", "goofspiel:5:payoff=points", "liars-dice:dice=2-1:sides=4"]


def looks(most):
    a = [1]
    while a[-1] < most:
        a.append(min(most, max(a[-1] + 1, int(a[-1] * 1.05))))
    return a


def lab(*args):
    r = subprocess.run([LAB, *map(str, args)], capture_output=True, text=True, creationflags=0x40)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:])
    return r.stdout


def curves(game, size, arms, most=MOST, events=True, part="x"):
    """{arm: dict(at, last, average, pass[, early])}. Errors over the payoff range `size`; `average` is the better of average and last restart point. pass: seconds a pass.
    early: every check of the run up to the first one after pass 100: [pass without checks, work before it, kind, its cost in passes, error of the average, of the projection, of the iterate]"""
    log = HOME / f"events-{part}-{os.getpid()}.csv"
    log.unlink(missing_ok=True)
    text = lab("run", "--games", game, "--algos", ",".join(ARMS[a] for a in arms), "--est", "full", "--steps", most, "--at", ",".join(map(str, looks(most))), "--nc", "plain", "--jobs", 1,
               "--stop", f"{END * size!r}:{min(AFTER, most - 1)}", *(["--events", log] if events else []))
    rows, out = list(csv.DictReader(text.splitlines())), {}
    short = lambda v: [float(f"{x:.4g}") for x in v]
    for a in arms:
        r = sorted((x for x in rows if x["rule"] == ARMS[a]), key=lambda x: int(x["steps"]))
        assert r, (a, {x["rule"] for x in rows})
        out[a] = dict(at=[int(x["steps"]) for x in r], last=short(float(x["nash_conv_last"]) / size for x in r), average=short(float(x["nash_conv"]) / size for x in r))
        out[a]["pass"] = float(r[-1]["seconds"]) / int(r[-1]["steps"])
    if events and log.exists():
        with open(log, encoding="utf-8") as f:
            logged = list(csv.DictReader(f))
        for a in arms:
            e, early = [x for x in logged if x["rule"] == ARMS[a]], []
            for i, x in enumerate(e):
                num = lambda k: float(x[k]) if x[k] not in ("", "NaN", "nan") else float("nan")
                cost = 1 + (num("extrapolated") == num("extrapolated")) + (x["kind"] != "check") + (i == 0)            # the very first check also works out the error to beat
                early.append([int(x["step"]), int(x["work"]), x["kind"], cost, *(float(f"{num(k) / size:.4g}") for k in ("average", "extrapolated", "iterate"))])
                if int(x["step"]) >= 100:
                    break
            if e:
                out[a]["early"] = early
                out[a]["restarts"] = sum(x["kind"] in ("average", "extrapolated") for x in e)
        log.unlink()
    return out


def add(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def rows(pattern):
    out = []
    for f in sorted(HOME.glob(pattern)):
        for x in open(f, encoding="utf-8"):
            try:
                out.append(json.loads(x))
            except ValueError:                                 # a line cut off by a stop: that game is run again
                pass
    return out


def info(names):
    """{name: (nodes, payoff range)}, without the names that the program refuses"""
    try:
        return {x[0]: (int(x[1]), float(x[10]) - float(x[9])) for x in (y.split(", ") for y in lab("info", *names).splitlines()[1:])}
    except RuntimeError:
        return {} if len(names) == 1 else {k: v for n in names for k, v in info([n]).items()}


def errors_at_100(names, algo):
    """{name: (last strategy's error, better error)} after 100 passes, not over the range"""
    r = csv.DictReader(lab("run", "--games", ",".join(names), "--algos", algo, "--est", "full", "--steps", 100, "--at", 100, "--jobs", 1, "--nc", "plain").splitlines())
    best = {}
    for x in r:
        if int(x["steps"]) >= 100 or x["game"] not in best:
            best[x["game"]] = float(x["nash_conv_last"]), min(float(x["nash_conv_last"]), float(x["nash_conv"]))
    return best


# ------------------------------------------------------------------------------------------------ the draw


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999). Here SEEDS is 0 and they come from `span`"""
    span = None

    def randint(self, a, b):
        return super().randint(*self.span) if (a, b) == (1000, 9999) else super().randint(a, b)


def known_trees():
    import th54_games as X
    known = X.Known()
    lists = [X.RESULTS / "th54-draws-test.csv", X.RESULTS / "th54-draws-lab.csv", *sorted((SIDE / "T54-recount").glob("games-*.csv")), *sorted((SIDE / "review").glob("large*.csv"))]
    for f in lists:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("nodes") and r["family"] in FAMILIES:
                known.by_size.setdefault(int(r["nodes"]), []).append(r["name"])
    return known


def trees(kind, known, draws):
    """fresh and easy, or large"""
    import th54_games as X
    import th_games as G
    import th_pool as P
    P.SEEDS = 0
    large = kind == "large"
    lo, hi = (5_001, 100_000) if large else (101, 5_000)
    want = dict(zip(FAMILIES, (3, 3, 2, 2, 2))) if large else dict.fromkeys(FAMILIES, 30)
    out = []
    for j, family in enumerate(FAMILIES):
        lot = Lot(1_052_900 + j + 10 * large)
        lot.span = (1_051_000, 1_051_499) if large else (1_050_000, 1_050_999)
        kept, easy, tried, each = 0, 0, set(), 0 if large else 12
        for _ in range(40):
            if kept == want[family] and easy == each:
                break
            names = [n for n in dict.fromkeys(P.draw(family, lot) for _ in range(40)) if n not in tried]
            tried |= set(names)
            size = info(names)
            fit = [n for n in names if lo <= size.get(n, (0, 0))[0] <= hi and size[n][1] > 0]
            for a in range(0, len(fit), 10):
                part = fit[a:a + 10]
                if kept == want[family] and easy == each:
                    break
                dcfr, uc = errors_at_100(part, "dcfr"), {} if large else errors_at_100(part, UC)
                for n in part:
                    nodes, rng = size[n]
                    d, u = dcfr[n][0] / rng, uc[n][1] / rng if uc else 1.0
                    row = dict(set=kind, family=family, name=n, nodes=nodes, range=repr(rng), dcfr=f"{d:.1e}", uc100=f"{u:.1e}", became="")
                    draws.append(row)
                    if not (kept < want[family] and d > 1e-10) and not (easy < each and u <= 1e-10):
                        row["became"] = "not needed"
                        continue
                    g = G.Game.lab(n)
                    if not all((s.count > 1).any() for s in g.side):
                        row["became"] = "one player has no choice"
                    elif n in known.by_size.get(nodes, []) or P.tree_id(X.tree_path(n))["tree"] in known.trees:
                        row["became"] = "used"
                    elif not re.search(r"\+(noise|skew)", n) and (t := known.twin(n, g)):              # with random numbers of its own on top no tree can be a twin
                        row["became"] = f"twin of {t}"
                    else:
                        known.add(n, g)
                        if d > 1e-10 and kept < want[family]:
                            kept, row["became"] = kept + 1, kind
                        else:
                            easy, row["became"] = easy + 1, "easy"
                        out.append(row | {"set": row["became"], "game": n})
        print(kind, family, "tried", len(tried), "kept", kept, "easy", easy, flush=True)
    return out


def draw():
    import th07_games as T7
    known, draws = known_trees(), []
    out = trees("fresh", known, draws) + trees("large", known, draws)
    names = [f"matrix:seed={s}" for s in range(1_051_500, 1_051_600)]
    size = info(names)
    e = errors_at_100(names, "dcfr")
    good = [n for n in names if e[n][0] / size[n][1] > 1e-10][:30]
    out += [dict(set="tables", family="matrix", name=n, game=n, nodes=size[n][0], range=repr(size[n][1]), dcfr=f"{e[n][0] / size[n][1]:.1e}") for n in good]
    T7.TREE_DIR = HOME / "trees"                                                                      # its builders write a file each
    T7.TREE_DIR.mkdir(parents=True, exist_ok=True)
    for j, kind in enumerate(("oshi_zumo", "sheriff", "battleship", "river", "3street")):
        family, tier = {"river": ("poker", "small"), "3street": ("poker", "part_b")}.get(kind, (kind, "small"))
        kept, seen = 0, set()
        for k in range(20):
            if kept == 4:
                break
            try:
                g, _, meta = T7.sample_one(family, 1_051_600 + 50 * j + k, tier, f"f4-{kind}-{k}", seen_sigs=seen, check_feasible=False, max_tries=8, min_nodes=101, max_nodes=6_000)
            except RuntimeError:
                continue
            file = f"file:{(T7.TREE_DIR / g.name).as_posix()}.tree"
            d = errors_at_100([file], "dcfr")[file][0] / g.range
            if d > 1e-10:
                kept += 1
                out.append(dict(set="published", family=kind, name=g.name, game=file, nodes=len(g.nodes), range=repr(g.range), dcfr=f"{d:.1e}"))
        print("published", kind, "kept", kept, flush=True)
    with open(RESULTS / "t17-classes.csv", encoding="utf-8") as f:
        stuck = [r["game"] for r in csv.DictReader(f) if r["UCF stuck"] == "True"]
    for kind, names in (("stuck", stuck), ("old", OLD)):
        size = info([n + COPY for n in names])
        out += [dict(set=kind, family=n.split(":")[0], name=n, game=n + COPY, nodes=size[n + COPY][0], range=repr(size[n + COPY][1])) for n in names]
    order = list(SETS)
    out.sort(key=lambda r: order.index(r["set"]))
    for path, some in ((GAMES, out), (HOME / "draws.csv", draws)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["set", "family", "name", "game", "nodes", "range", "dcfr", "uc100", "became"], lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(some)
    print({k: sum(r["set"] == k for r in out) for k in order}, "large ones:", [(r["name"], r["nodes"]) for r in out if r["set"] == "large"])


# ------------------------------------------------------------------------------------------------ the runs


def games(kind):
    with open(GAMES, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["set"] == kind.replace("-more", "")]


def cap(game, size, dearest):
    """Large trees: 10,000 passes, or fewer if half prediction's first 40 passes say that a run would take over `dearest` seconds"""
    each = curves(game, size, ["half"], 40, events=False)["half"]["pass"]
    return min(MOST, max(1000, int(dearest / each / 500) * 500))


def run(kind, part, parts, largest=10 ** 9):
    path, arms = HOME / f"runs-{kind}-{part}.jsonl", SETS[kind]
    done, before = {x["name"] for x in rows(f"runs-{kind}-*.jsonl")}, {x["name"]: x for x in rows("runs-large-*.jsonl")}
    for i, r in enumerate(games(kind)):
        if i % parts != part or r["name"] in done or int(r["nodes"]) > largest:
            continue
        size, big = float(r["range"]), kind in ("large", "large-more", "old")
        most = before[r["name"]]["most"] if kind == "large-more" else cap(r["game"], size, DEAREST[kind]) if big else MOST
        order = arms[i % len(arms):] + arms[:i % len(arms)]                                            # which arm goes first changes from game to game, for the seconds' sake
        t0 = time.perf_counter()
        got = curves(r["game"], size, order, most, events=not big, part=f"{kind}-{part}")              # logging the checks takes time, so not where seconds are read
        add(path, dict(name=r["name"], set=kind, family=r["family"], nodes=int(r["nodes"]), most=most, arms={a: got[a] for a in arms}))
        print(f"{r['name']} ({r['nodes']}): {time.perf_counter() - t0:.1f} s, passes {({a: got[a]['at'][-1] for a in arms})}", flush=True)


def trial():
    """Used trees: every sixth of T54's list for the lab. Is a check counted as the program counts it? And what does a run cost?"""
    with open(RESULTS / "th54-draws-lab.csv", encoding="utf-8") as f:
        names = [r["name"] for r in csv.DictReader(f) if r["became"] == "kept" and r["kind"] == "fresh"][::6]
    size, right, checked = info(names), 0, 0
    for n in names:
        t0 = time.perf_counter()
        got = curves(n, size[n][1], list(ARMS), part="trial")
        add(HOME / "trial.jsonl", dict(name=n, set="trial", family=n.split(":")[0], nodes=size[n][0], most=MOST, arms=got))
        for a in ("uc", "q30"):
            e = got[a]["early"]
            for x, y in zip(e, e[1:]):
                checked += 1
                right += (y[1] - y[0]) - (x[1] - x[0]) == x[3]
        print(f"{n} {size[n][0]} nodes {time.perf_counter() - t0:.2f} s", {a: got[a]["at"][-1] for a in got}, "first check:", {a: got[a]["early"][0][0] for a in got if "early" in got[a]}, flush=True)
    print(f"{right} of {checked} checks cost what I count")


def trainer():
    """The call of the main program with --warmup 100 on all five games that its --full-width knows, beside the lab's: passes and errors at the same looks.
    The trainer keeps its exponent 2.3 with 32 bits (2.29999995). Leduc blows such a difference up, so the lab is asked for its own 2.3 and for that number"""
    say, flags = [], "--full-width --algorithm pdcfr+ --restarts --gainp 10:0.6 --pace 0.1:undo --pace-cap 100".split()
    for g in sys.argv[2:] or ("kuhn", "leduc", "ocp", "rps", "liars-dice"):
        most = 125 if g == "liars-dice" else 400                                                      # 294,877 nodes
        for more, algo in (([], UC), (["--warmup", "100"], ARMS["q100"])):
            r = subprocess.run([TRAINER, g, *flags, *more, "--iterations", str(most), "--eval-every", "25"], capture_output=True, text=True, creationflags=0x40)
            assert r.returncode == 0, r.stderr[:300]
            theirs = [(int(v[0]), float(v[4])) for v in (x.split(",") for x in r.stdout.splitlines() if re.match(r"\d+, ", x))]
            for what, name in (("2.3", algo), ("2.29999995", algo.replace("pdcfr+/", "dcfr:2.299999952316284:-:5+/predict/"))):
                x = csv.DictReader(lab("run", "--games", g, "--algos", name, "--est", "full", "--steps", most, "--at", ",".join(map(str, range(25, most + 1, 25))), "--points", 1, "--jobs", 1, "--nc", "plain").splitlines())
                ours = {int(y["steps"]): min(float(y["nash_conv"]), float(y["nash_conv_last"])) for y in x}
                same = [t in ours and (abs(ours[t] - e) <= 6e-4 * abs(e) or max(abs(ours[t]), abs(e)) < 1e-12) for t, e in theirs]      # the trainer prints four digits. Below 1e-12 there is only rounding
                say.append(f"{g} {'quiet UC' if more else 'UC'}, exponent {what}: {sum(same)} of {len(same)} looks have the same passes and error"
                           + ("" if all(same) else f"; the first other one: pass {theirs[same.index(False)][0]}, trainer {theirs[same.index(False)][1]:.3e}, lab {ours.get(theirs[same.index(False)][0], float('nan')):.3e}"))
    (HOME / "trainer.txt").write_text("\n".join(say) + "\n", encoding="utf-8")
    print("\n".join(say))


if __name__ == "__main__":
    HOME.mkdir(parents=True, exist_ok=True)
    what, args = sys.argv[1], sys.argv[2:]
    if what == "run":
        run(args[0], *map(int, args[1:]))
    else:
        {"trial": trial, "draw": draw, "trainer": trainer}[what]()
