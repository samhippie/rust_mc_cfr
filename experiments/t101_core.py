"""Topic 101, "Who decides where a shared move goes?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_15/101-who-decides-where-a-shared-move-goes.md in claude-scratch. Topic 96's thin poker and recipe; the reading (t101_recount.py, t101_law.py) is the coordinator's.

PHASE 1  topic 96's One: 300 passes in which every raise costs 0.3. Seeds 1 and 2 side by side, as everywhere
THE DRAW (t101_draw.py)  for each bet and seed, from phase 1's last player: the winning places of four arms
           FewHeavy      drawn by weight until they hold 85% of it          ManyLight     every other place with a raise
           FewRandom     as many, drawn evenly                              ManyRandom    every other place with a raise
PHASE 2  200 passes from phase 1's last weights with empty optimizers. A raise earns 0.15 at a winning place and costs 0.45 at any other, taken from or given to the other seat, in the old units (the old range is 2). ARMS below: set, pull, even share, loudness
THE SEEDS HAVE THEIR OWN SETS, so each has a game file of its own (games/thin_1_6-FewHeavy-1.json; Loud, Pull and PullNoShare play FewRandom's) and in phase 2 parts of its own. t101_learn.py trains both side by side all the same, at the price of one, and takes them apart at the end.

HOME (t101): bin/96/bin (topic 96's pinned files, this file and t101_learn.py), sets.json (the draw), plain, games, parts, tests, work-20 and work-22, cpu.jsonl, GO-t101-1 and GO-t101-2 (made by the coordinator alone), STOP.
The machine part is batch 14's (b14_core.py and b14_run.py with HOME and the lists moved here, in this process alone).
A PART'S FILES: parts/thin-1_6-One (both seeds), parts/thin-1_6-FewHeavy-1 and -2 and so on (one seed), as t96_learn.py writes them (.f64 play, -seen.i64 visits, .pt weights, .json, .csv last) and -steps.csv (t,seed,rms,longest: how far a step moves the weights in units of the rate, root mean square over all weights and the
pass's 32 steps, and the longest at any single weight). No error is worked out in these runs: where the trainer would write one in .csv, it says nan. In phase 2's .json also `winning` (the places), `loud` (9 or 1) and `sets`.
"""

import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True
import b14_core as K                                                        # its machine part; everything of batch 14's own is replaced below
import t96_core as K96

M = K.M
HOME, T96 = M.DATA / "t101", M.DATA / "t96"
K.HOME, K.MOST, K.TESTS = HOME, 1_800, 600                                  # core-seconds: everything, and of it games, tests, draws and checks
M.BUDGET["t101"] = K.MOST
M.use("t101")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
OLD, BETS, SEEDS = "1-2", ("1-6", "3-6", "4-4", "4-5", "5-3", "6-2"), (1, 2)
FEE, EARN, COST, HELD, POWER = 0.3, 0.15, 0.45, 0.85, 1.5
FOUR = {"FewHeavy": ("heavy", False), "FewRandom": ("random", False), "ManyLight": ("heavy", True), "ManyRandom": ("random", True)}      # which few places of sets.json; do they win or all others
SETTINGS = "x=alpha:{},share:{},games:2000,end:1,touch:1"                   # topic 96's
ONE, TWO = "t101-1", "t101-2"                                               # the two trainings and the end of their GO files
#        whose winning places, pull, even share, how many times gain and pull count there (None: once, with the pinned loss)
ARMS = {"FewHeavy": ("FewHeavy", 0.1, 0.05, None), "FewRandom": ("FewRandom", 0.1, 0.05, None), "ManyLight": ("ManyLight", 0.1, 0.05, None), "ManyRandom": ("ManyRandom", 0.1, 0.05, None),
        "Loud": ("FewRandom", 0.1, 0.05, 9), "Pull": ("FewRandom", 0.2, 0.05, None), "PullNoShare": ("FewRandom", 0.2, 0, None)}
KEPT = {ONE: list(range(0, 301, 50)), TWO: [0, 25, 50, 100, 150, 200]}
_ = K96._


def plain(bet):
    return HOME / "games" / f"thin_{_(bet)}.json"


def fee(bet):
    return HOME / "games" / f"thin_{_(bet)}-{K96.tag(FEE)}-fee.json"


def game(bet, four, seed):
    return HOME / "games" / f"thin_{_(bet)}-{four}-{seed}.json"


def sets(bet):
    """{bet: {seed: {heavy, random: the few places; share_of_places, share_of_weight by arm; more}}}, all six bets in one file"""
    return HOME / ("tests/sets.json" if bet == OLD else "sets.json")


def winning(sets_of_seed, four, raises):
    """The places at which a raise earns, in their order; `raises`: all places with one"""
    which, others = FOUR[four]
    few = set(sets_of_seed[which])
    return [i for i in raises if (i in few) != others]


def stem(bet, arm, folder="parts"):
    return HOME / folder / f"thin-{_(bet)}-{arm}"


def first(bet):
    """Phase 1's part. The old bet has topic 96's"""
    return T96 / "parts" / K96.name(OLD, "One", FEE) if bet == OLD else stem(bet, "One")


def by_seed(stem):
    """The stems under which a part's files lie at the end: phase 1's as it is, phase 2's one for each seed"""
    return [stem] if stem.name.endswith("-One") else [K.with_end(stem, f"-{s}") for s in SEEDS]


def there(stem, family=None):
    return all(K.with_end(x, ".csv").exists() for x in by_seed(stem))


def key(path):
    """A file's name in the list of hashes: its place under HOME"""
    return K.text(path.relative_to(HOME))


def listed():
    """{key: hash} of every game file and draw, as they were when they were made"""
    f = HOME / "games" / "sha256.txt"
    return {x[66:]: x[:64] for x in f.read_text().splitlines()} if f.exists() else {}


def job(bet, arm):
    text, sha = K.text, listed()
    more = dict(arm=arm, bet=bet, seeds=list(SEEDS), forced=False)
    if arm == "One":
        files = [fee(bet)]
        more |= dict(game=text(fee(bet)), games=None, sets=None, four=None, loud=None, variant=SETTINGS.format(0.1, 0.05), passes=300, keep=KEPT[ONE], start=None)
    else:
        four, pull, share, loud = ARMS[arm]
        files = [*(game(bet, four, s) for s in SEEDS), sets(bet)]
        more |= dict(game=text(files[0]), games=[text(f) for f in files[:-1]], sets=text(files[-1]), four=four, which=list(FOUR[four]), loud=loud, variant=SETTINGS.format(pull, share), passes=200, keep=KEPT[TWO], start=text(first(bet)))
    return more | dict(sha={text(f): sha.get(key(f)) for f in files})


def differs(m, job, r):
    """What a part's .json has otherwise than its job; r: its number among `by_seed`'s"""
    want = {k: job[k] for k in ("arm", "variant", "passes", "start")} | dict(start_off=0 if job["start"] else None) | {"lambda": 0.95}
    if job["games"]:
        want |= dict(file=job["games"][r], seeds=[SEEDS[r]], sets=job["sets"], bet=job["bet"], loud=job["loud"] or 1, winning=winning(read(sets(job["bet"]))[job["bet"]][str(SEEDS[r])], job["four"], [i for i, x in enumerate(read(plain(job["bet"]))["legal"]) if K96.RAISE in x]))
    else:
        want |= dict(file=job["game"], seeds=list(SEEDS))
    want["index"] = [["net", s, t] for t in job["keep"] for s in want["seeds"]]
    return [k for k, v in want.items() if m.get(k) != v]


def parts(what):
    return [dict(stem=stem(b, a), job=job(b, a), price=K.PRICE[a]) for b in BETS for a in K.ARMS[what]]


K.parts, K.there = parts, there
K.FAMILY, K.ARMS = {ONE: "96", TWO: "96"}, {ONE: ("One",), TWO: tuple(ARMS)}
K.PRICE = {"One": 22} | {a: 16 for a in ARMS}                               # topic 96's One took 19 to 22 core-seconds for as many passes
K.SOURCES = {"96": (T96 / "bin", None, ("t101_learn.py", "t101_core.py"))}


# ---------------------------------------------------------------- the draw


def even(text):
    """A number over 0 and under 1 from the whole SHA-256 digest"""
    return (int(hashlib.sha256(text.encode()).hexdigest(), 16) + 0.5) / 2 ** 256


def in_order(label, odds):
    """{place: odds} -> the places as they come out if one after the other is drawn, each time with these odds among those that are left. Done with one number a place: the order of -ln(u) / odds has the same chances (Efraimidis and Spirakis). Without odds a place comes last"""
    late = lambda i: -math.log(even(f"{label} {i}")) / odds[i] if odds[i] > 0 else math.inf      # noqa: E731
    return sorted(odds, key=lambda i: (late(i), i))


def drawn(bet, seed, weight):
    """{place with a raise: weight} -> the few heavy and the few random places"""
    whole, held, heavy = math.fsum(weight.values()), 0.0, []
    for i in in_order(f"t101 {bet} {seed} heavy", {i: w ** POWER for i, w in weight.items()}):
        if held >= HELD * whole:
            break
        heavy.append(i)
        held += weight[i]
    some = in_order(f"t101 {bet} {seed} random", dict.fromkeys(weight, 1.0))[:len(heavy)]
    return dict(heavy=sorted(heavy), random=sorted(some))


def pay(wins):
    wins = set(wins)
    return lambda i: EARN if i in wins else -COST


def read(path):
    return json.loads(path.read_text())
