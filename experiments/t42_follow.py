"""Topic 42, follow-up F5: UC against UCF on large Goofspiel, on new rounding copies

    python experiments/t42_follow.py selftest  the verdict, the chances and the rule for a new pair on made-up numbers
    python experiments/t42_follow.py before    no stored run of the new copies, and their payoffs are other numbers than the old copies'
    python experiments/t42_follow.py run       UC on copy 11 alone, then two at a time: UCF 11, UC 12, UCF 12 and so on; goes on where it was
    python experiments/t42_follow.py check     UC 11's first 1,000 iterations again, and UC's old run on copy 0 up to 562 against its stored rows
    python experiments/t42_follow.py tables    results/t42-follow.csv.gz, results/t42-follow-tables.md

Lines and amendments 7 to 9: research_topics_3/review/follow-ups.md in claude-scratch. Game: goofspiel:6:order=fixed, 2.7 million nodes, at most 5,000 iterations. Rules, binary,
checkpoints (every 250 and `lab run`'s own) and the end at the first one with a NashConv under 1e-12 in payoff units are t42_uc.py's `large`; copy k is the game scaled by
1 + k 1e-10, as in t33_large.py. The old copies are 0, 1 and -1: rep2-bigsix.csv.gz for 1 and -1, e18-uc-big and e19-free-bigsix for 0.

SOLVED: the better of the answer's and the last iterate's NashConv is under 1e-12 where the run ends. The old runs had no stop and are scored at 5,000.

HOW MANY PAIRS. Copies 11 to 20 at most. A pair starts only if it fits into 3 core-hours at full length: the processor time so far, open runs at full length, two runs of
5,000 iterations at the slowest seconds an iteration seen here, and 9 minutes kept for `check`. If it doesn't fit while runs are open, it waits until they have ended and is
decided then, so two at a time give as many pairs as one. No outcome enters.

VERDICT (amendment 8). At least 3 fewer solved by UC than by UCF, the three old copies counted (UC 2 of 3, UCF 3 of 3): "say so and bring it to the user". If UC solves at
least as many of the new copies as UCF: "drop the warning". Otherwise: "the warning stays, with the new counts".
WHAT IT COULD MISS (asked for by the analysis session before the runs): the chance of the first outcome if UC really solves two thirds of its runs and UCF all of them.

t42-follow.csv.gz, a row a run and checkpoint: game, copy, rule, steps, touches, seconds, nash_conv (the answer), nash_conv_last (the last iterate), cpu (of the whole run).
"""

import io
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t42_uc as U
from t33_large import scaled
from t36_games import NODE, idle
from t37_rare import processor

GAME, STEPS, HOURS, KEEP, STOP = "goofspiel:6:order=fixed", 5000, 3, 9 * 60, 1e-12
COPIES, OLD = range(11, 21), (0, 1, -1)
RULES = {r: U.T.RULES[r] for r in ("UC", "UCF")}
RESULTS, HOME = U.RESULTS, U.HOME / "follow"
JOBS = [(r, k) for k in COPIES for r in ("UC", "UCF")]
KEY = ["steps", "touches", "nash_conv", "nash_conv_last"]
FAR, DROP, STAY = "say so and bring it to the user", "drop the warning", "the warning stays, with the new counts"


# ---------------------------------------------------------------- runs


def training():
    """The ML session's training wrote its log in the last 3 minutes"""
    return any(time.time() - p.stat().st_mtime < 180 for p in U.t34_runs.LOGS.glob("*/log.jsonl"))


def spent():
    f = HOME / "cost.jsonl"
    return sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0.0


def lab(what, game, rule, steps, *more):
    """One process at idle priority: its rows as text, its processor seconds"""
    if training():
        raise SystemExit("a training of the ML session is running: nothing started")
    start = time.time()
    p = subprocess.Popen([U.T.LAB, "run", "--jobs", "1", "--games", game, "--algos", rule, "--est", "full", "--steps", str(steps), *more], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, creationflags=0x40)
    out, err = p.communicate()
    cpu = processor(p)
    with open(HOME / "cost.jsonl", "a") as f:
        f.write(json.dumps(dict(what=what, began=start, wall=round(time.time() - start, 1), cpu=round(cpu, 1))) + "\n")
    if p.returncode:
        raise RuntimeError(f"{what}: {err[-400:]}")
    return out, cpu


def marks(steps):
    return "--at", ",".join(map(str, range(250, steps + 1, 250))), "--stop", "1e-12"


def part(job):
    return HOME / f"{job[0]}-{job[1]}.csv"


def one(job):
    rule, k = job
    text, cpu = lab(f"{rule} {k}", scaled(GAME, k), RULES[rule], STEPS, *marks(STEPS))
    part(job).with_suffix(".cpu").write_text(str(cpu))
    part(job).with_suffix(".tmp").write_text(text, newline="\n")
    part(job).with_suffix(".tmp").replace(part(job))
    print(f"{time.strftime('%H:%M:%S')} {rule} {k} is done: {cpu / 60:.1f} minutes of processor time, {spent() / 60:.1f} in all", flush=True)


def pace(job):
    """Processor seconds an iteration, the building of the tree included"""
    return float(part(job).with_suffix(".cpu").read_text()) / pd.read_csv(part(job), comment="#").steps.max()


def length():
    """A full run's processor seconds, at the slowest pace seen here"""
    return STEPS * max(pace(j) for j in JOBS if part(j).exists())


def fits(used, open_runs, full):
    return used + (open_runs + 2) * full + KEEP <= 3600 * HOURS


def run():
    todo, going, first = [j for j in JOBS if not part(j).exists()], {}, JOBS[0]
    with ThreadPoolExecutor(2) as pool:
        while todo or going:
            for f in [f for f in going if f.done()]:
                del going[f]
                f.result()
            if todo and len(going) < (2 if part(first).exists() else 1):
                job = todo[0]
                if training():
                    print("stopped: a training of the ML session is running", flush=True)
                    todo = []
                elif job[0] == "UCF" or job == first or fits(spent(), len(going), length()):
                    going[pool.submit(one, todo.pop(0))] = job
                    print(f"{time.strftime('%H:%M:%S')} {job[0]} {job[1]} starts", flush=True)
                elif not going:
                    print(f"no new pair from copy {job[1]} on: {spent() / 60:.1f} minutes used, a full run takes {length() / 60:.1f}", flush=True)
                    (HOME / "pairs.txt").write_text(str(job[1] - COPIES[0]))
                    todo = []
            time.sleep(1)
    if part(JOBS[-1]).exists():
        (HOME / "pairs.txt").write_text(str(len(COPIES)))


# ---------------------------------------------------------------- checks


def payoffs(k):
    """The game's nodes and different payoffs, from the exported tree"""
    tree = HOME / "copy.tree"
    subprocess.run([U.T.LAB, "export", scaled(GAME, k), str(tree)], check=True, capture_output=True, creationflags=0x40)
    with open(tree, "rb") as f:
        name, nodes, *_ = (int(x) for x in np.frombuffer(f.read(40)[8:], "<u8"))
        f.seek(40 + name)
        v = np.unique(np.frombuffer(f.read(nodes * NODE.itemsize), NODE)["v"])
    tree.unlink()
    return nodes, v


def before():
    names, found = {scaled(GAME, k) for k in COPIES}, []
    files = [*RESULTS.rglob("*.csv"), *RESULTS.rglob("*.csv.gz"), *U.HOME.glob("large/*.csv")]
    for p in files:
        try:
            d = pd.read_csv(p, nrows=0, comment="#").columns
        except pd.errors.EmptyDataError:
            continue
        if "game" not in d or p.name.startswith("t42-follow"):
            continue
        d = pd.read_csv(p, usecols=[c for c in ("game", "scale", "copy") if c in d], comment="#", dtype=str).drop_duplicates()
        d = d[d.game.astype(str).str.fullmatch(r"goofspiel:6:order=fixed(\+.*)?")]
        found += [(p.name, *(f"{c} {v}" for c, v in r.items())) for r in d.to_dict("records")]
    new = names | {n.split(":")[-1] for n in names} | {str(k) for k in COPIES}
    bad = [f for f in found if any(x.split(" ", 1)[1] in new for x in f[1:])]
    print(f"{len(files)} files, {len({f[0] for f in found})} with this game; runs of a new copy: {bad or 'none'}; seen: {sorted({f[1:] for f in found})}")
    scale = {k: float(scaled(GAME, k).partition("+scale:")[2] or 1) for k in (*OLD, *COPIES)}
    assert not bad and found and len(set(scale.values())) == len(scale) == 13
    (nodes, v), (_, w) = payoffs(0), payoffs(11)
    x = v[v != 0]
    apart = all(((x * scale[k]) != (x * scale[o])).all() for k in COPIES for o in scale if o != k)
    same = np.array_equal(w, np.unique(v * scale[11]))
    print(f"{nodes:,} nodes, payoffs {v.tolist()}; copy 11 as exported has these times {scale[11]!r}: {same}; every payoff but 0 is another number in each of the 13 copies: {apart}")
    assert apart and same


def check():
    ok = []
    table = lambda text: pd.read_csv(io.StringIO(text), comment="#", dtype=str)                                                     # noqa: E731
    new, old = table(lab("check, UC 11 again", scaled(GAME, 11), RULES["UC"], 1000, *marks(1000))[0]), pd.read_csv(part(("UC", 11)), comment="#", dtype=str)
    n = len(new)
    ok.append(n >= 12 and (new[KEY].values == old[KEY][:n].values).all())
    print(f"UC 11 again up to {new.steps.iloc[-1]}: {n} checkpoints, the same bit for bit: {ok[-1]}", flush=True)
    new = table(lab("check, UC's old run on copy 0", GAME, RULES["UC"], 562, "--nc", "plain")[0]).astype({c: float for c in KEY}).drop_duplicates("steps").set_index("steps")
    old = pd.read_csv(RESULTS / "e18-uc-big.csv.gz", dtype=str)
    old = old[old.game == GAME].astype({c: float for c in KEY}).drop_duplicates("steps").set_index("steps")
    old = old[old.index <= 562]
    a, b = new.loc[old.index, KEY[1:]].values, old[KEY[1:]].values
    ok.append(len(old) >= 9 and (a == b).all())
    print(f"UC on copy 0 up to 562 with today's binary against e18's stored run: {len(old)} checkpoints, the same bit for bit: {ok[-1]}; largest difference {np.abs(a - b).max():.1e}")
    (HOME / "check.txt").write_text("holds" if all(ok) else "fails")


# ---------------------------------------------------------------- the verdict


def verdict(uc, ucf, old=(2, 3)):
    """Solved new copies by rule, and the three old ones"""
    behind = ucf + old[1] - uc - old[0]
    return FAR if behind >= 3 else DROP if uc >= ucf else STAY


def chance(pairs, solves, wanted):
    """How likely `wanted` is if UC solves a run with the chance `solves` and UCF always"""
    return sum(math.comb(pairs, k) * solves ** k * (1 - solves) ** (pairs - k) for k in range(pairs + 1) if verdict(k, pairs) == wanted)


def selftest():
    cases = (((4, 4), DROP), ((3, 4), STAY), ((2, 4), FAR), ((0, 4), FAR), ((4, 3), DROP), ((0, 0), DROP), ((2, 3), STAY), ((1, 3), FAR), ((3, 3), DROP), ((3, 5), FAR), ((4, 5), STAY))
    for x, want in cases:
        assert verdict(*x) == want, (x, want)
    assert verdict(3, 5, old=(3, 3)) == STAY                                # 2 behind
    assert abs(chance(4, 2 / 3, FAR) - 33 / 81) < 1e-12 and abs(chance(4, 2 / 3, DROP) - 16 / 81) < 1e-12 and abs(sum(chance(5, 0.6, x) for x in (FAR, DROP, STAY)) - 1) < 1e-12
    assert abs(chance(3, 2 / 3, FAR) - 7 / 27) < 1e-12 and chance(3, 1.0, FAR) == 0
    full = 25 * 60                                                          # 180 minutes: 50 for the pair and 9 kept leave 121
    assert fits(121 * 60, 0, full) and not fits(121 * 60 + 1, 0, full) and fits(96 * 60, 1, full) and not fits(97 * 60, 1, full)
    print(f"the verdict is right on {len(cases) + 1} made-up cases, the chances on 5 (4 pairs: {chance(4, 2 / 3, FAR):.0%}), the rule for a new pair on 4")


# ---------------------------------------------------------------- tables


def stored():
    """The old copies: {(rule, copy): (iteration it is scored at, answer, last iterate, wall seconds)}, and the checkpoints of the two recorded runs"""
    d, out, way = pd.read_csv(RESULTS / "rep2-bigsix.csv.gz"), {}, {}
    for r, name in (("UC", "e18-uc-big"), ("UCF", "e19-free-bigsix")):
        x = pd.read_csv(RESULTS / f"{name}.csv.gz")
        x = way[r] = x[(x.game == GAME) & (x.rule == RULES[r])].drop_duplicates("steps").sort_values("steps")
        e = x.iloc[-1]
        out[r, 0] = e.steps, e.nash_conv, e.nash_conv_last, e.seconds
        for k, s in ((1, 1.0000000001), (-1, 0.9999999999)):
            y = d[(d.game == GAME) & (d.rule == r.lower()) & (d.scale == s)]
            assert len(y) == 1
            y = y.iloc[0]
            out[r, k] = y.steps, y.nash_conv, y.nash_conv_last, y.wall
    return out, way


def alone():
    """{run: the share of its time with another run of ours beside it}"""
    x = [json.loads(v) for v in (HOME / "cost.jsonl").read_text().splitlines()]
    return {a["what"]: sum(max(0, min(a["began"] + a["wall"], b["began"] + b["wall"]) - max(a["began"], b["began"])) for b in x if b is not a) / a["wall"] for a in x}


def tables():
    assert (HOME / "check.txt").read_text() == "holds", "the check comes first"
    n = int((HOME / "pairs.txt").read_text())
    copies = COPIES[:n]
    assert all(part((r, k)).exists() == (k in copies) for r, k in JOBS), "an open pair"
    d = pd.concat([pd.read_csv(part((r, k)), comment="#").assign(game=GAME, copy=k, rule=r, cpu=float(part((r, k)).with_suffix(".cpu").read_text())) for r, k in JOBS if k in copies], ignore_index=True)
    d["best"] = d[["nash_conv", "nash_conv_last"]].min(axis=1)
    for _, x in d.groupby(["rule", "copy"]):
        assert (x.best.values[:-1] >= STOP).all() and (x.best.values[-1] < STOP or x.steps.max() >= STEPS)
    d[["game", "copy", "rule", "steps", "touches", "seconds", "nash_conv", "nash_conv_last", "cpu"]].to_csv(RESULTS / "t42-follow.csv.gz", index=False, compression=dict(method="gzip", mtime=0),
                                                                                                       lineterminator="\n")
    e = d.groupby(["rule", "copy"]).last()
    e["solved"] = e.best < STOP
    solved = {r: int(e.solved[r].sum()) for r in RULES}
    old, way = stored()
    was = {r: sum(min(old[r, k][1:3]) < STOP for k in OLD) for r in RULES}
    said = verdict(solved["UC"], solved["UCF"], (was["UC"], was["UCF"]))
    out = ["# Topic 42, follow-up F5: UC against UCF on large Goofspiel", "", f"Made by `python experiments/t42_follow.py tables`; the words and the lines are explained in that script. `{GAME}`, at most {STEPS:,} iterations.", "",
           f"**Verdict, by rule: \"{said}\".** New copies {copies[0]} to {copies[-1]}: UC solves {solved['UC']} of {n}, UCF {solved['UCF']} of {n}. With the three old copies: UC {solved['UC'] + was['UC']} of {n + 3}, "
           f"UCF {solved['UCF'] + was['UCF']} of {n + 3}.", "",
           f"**What the test could have missed.** The chance of each outcome with {n} pairs, if UCF solves every run:", ""]
    row = lambda *x: out.append("| " + " | ".join(map(str, x)) + " |")                                                              # noqa: E731
    row("UC really solves", *(f"\"{x}\"" for x in (FAR, STAY, DROP)))
    row(*["---"] * 4)
    for name, q in (("two thirds of its runs", 2 / 3), ("half", .5), ("90%", .9)):
        row(name, *(f"{chance(n, q, x):.0%}" for x in (FAR, STAY, DROP)))
    out += ["", "## Every run", ""]
    row("Copy", *(f"{r}: {x}" for r in RULES for x in ("solved", "ended at", "NashConv there", "processor seconds")))
    row(*["---"] * 9)
    for k in copies:
        row(k, *(x for r in RULES for x in ("yes" if e.solved[r, k] else "**no**", f"{e.steps[r, k]:,}", f"{e.best[r, k]:.1e}", f"{e.cpu[r, k]:.0f}")))
    for k in OLD:
        row(f"{k} (old)", *(x for r in RULES for x in ("yes" if min(old[r, k][1:3]) < STOP else "**no**", f"{int(old[r, k][0]):,}, no stop", f"{min(old[r, k][1:3]):.1e}", f"{old[r, k][3]:.0f}, wall")))
    both = [k for k in copies if e.solved["UC", k] and e.solved["UCF", k]]
    if both:
        t = np.array([[e.steps[r, k] for r in RULES] for k in both], float)
        out += ["", f"Where both solve ({len(both)} copies): UC ends earlier {(t[:, 0] < t[:, 1]).sum()} times, at the same checkpoint {(t[:, 0] == t[:, 1]).sum()}, later {(t[:, 0] > t[:, 1]).sum()}; "
                f"iterations to the end, UC over UCF, {np.exp(np.log(t[:, 0] / t[:, 1]).mean()):.2f} (geometric mean)."]
    out += ["", "## The new runs on the way", "", "The better of the answer's and the last iterate's NashConv, every 500 iterations.", ""]
    row("Copy", "Rule", *(f"{s:,}" for s in range(500, STEPS + 1, 500)))
    row(*["---"] * 12)
    for k in copies:
        for r in RULES:
            x = d[(d["copy"] == k) & (d.rule == r)]
            row(k, r, *(f"{x[x.steps >= s].best.iloc[0]:.0e}" if x.steps.max() >= s else "" for s in range(500, STEPS + 1, 500)))
    out += ["", "## The two recorded old runs on the way (copy 0)", "", "The same at every stored checkpoint from 100 on.", ""]
    row("Iteration", *RULES)
    row("---", "---", "---")
    x, y = ([(int(v.steps), min(v.nash_conv, v.nash_conv_last)) for v in way[r].itertuples() if v.steps >= 100] for r in RULES)
    for (s, u), (t, w) in zip(x, y):
        row(f"{s:,}" if s == t else f"{s:,} and {t:,}", f"{u:.1e}", f"{w:.1e}")
    out += ["", "## Price", "", f"{spent() / 3600:.2f} core-hours, `check` included.", ""]
    row("Run", "Processor seconds an iteration", "Share of its time with another run of ours beside it")
    row(*["---"] * 3)
    for r, k in JOBS:
        if k in copies:
            row(f"{r} {k}", f"{pace((r, k)):.3f}", f"{alone()[f'{r} {k}']:.0%}")
    (RESULTS / "t42-follow-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    idle()
    HOME.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("selftest", "before", "run", "check", "tables"):
        sys.exit(__doc__)
    {"selftest": selftest, "before": before, "run": run, "check": check, "tables": tables}[what]()
