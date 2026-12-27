"""Topic 87, "Few games or many places?": what its scripts share. Plain Python, so that both environments can import it

Plan: research_topics_12/87-few-games-or-many-places.md in claude-scratch. Topic 64's thick game (5 ranks, 320 places) with follow-up F14's six bet sizes, networks only, every setting as topic 64's stored network parts have it.

  few-BET-P, few-BET-S      2,000 games a pass, only what was drawn is touched (touch:1); pull 0.045 (P) and 0.1 (S), six bet sizes
  many-BET-P, many-BET-S    50,000 games a pass, touch 0: t64/parts/thick-BET-net-0p045 and -0p1 for the three bet sizes these lack

FOLDERS in HOME (t87): bin (pinned files), games, plain, two-suits, exact (the three new bet sizes), looked, tests, parts. A part is seeds 1 and 2 side by side: STEM.csv (the trainer's readings, errors among them, written last),
.f64 and .json (kept policies, places x moves as doubles, in the order of `index`), -seen.i64 (visits so far: kept passes x seeds x places), .pt (`weights` and `avg` at the end). No scores are made.
"""

import sys

sys.dont_write_bytecode = True
import t64_core as C

OLDER, F14 = C.DATA / "t64", C.DATA / "b11-f14"
HOME, CORE = C.DATA / "t87", 20


def here():
    """Every path and the processor that t64_core.py's callers use from here on: HOME, 20 and its lock. b11_f14_core.py moves them to b11-f14 when it is imported, so once more after that"""
    C.HOME, C.BIN, C.CORE, C.LOCK = HOME, HOME / "bin", CORE, C.DATA / f"lock{CORE}"
    C.ENVIRON["T51_CORE"] = str(CORE)


here()
OLD, NEW = ("1-1", "1-2", "2-4"), ("1-4", "3-3", "2-2")
PULL, GAMES = {"P": 0.045, "S": 0.1}, {"few": 2_000, "many": 50_000}
PARTS = [("few", b, a) for b in OLD + NEW for a in PULL] + [("many", b, a) for b in NEW for a in PULL]


def text(kind, arm, touch=None):
    """The trainer's settings: topic 64's words, with 2,000 games and touch:1 for `few`"""
    return C.variant("thick", "net", PULL[arm], kind == "few" if touch is None else touch).replace(f"games:{C.KINDS['thick'][2]}", f"games:{GAMES[kind]}")


def plan(kind, arm):
    """What the trainer has to have understood, setting by setting, written out here and not taken from anywhere"""
    pull = {"P": 0.045, "S": 0.1}[arm]
    return dict(kind="net", rate=0.001, end=0.1, noise=1, noisy="all", value="shared", layers="shared", games={"few": 2_000, "many": 50_000}[kind], scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99, window=50, double=0,
                alpha=pull, every=100, share=0.05, alpha_end=pull, share_end=0.05, fall=0, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch={"few": 1, "many": 0}[kind], turned=0.0, brake=0.0)


def _file(bet, folder, end):
    return (OLDER if bet in OLD else HOME) / folder / f"thick_{bet.replace('-', '_')}{end}"


def game(bet):
    return _file(bet, "games", ".json")


def exact(bet):
    return _file(bet, "exact", ".pt")


def name(kind, bet, arm):
    return f"{kind}-{bet.replace('-', '_')}-{arm}"


def older(bet, arm):
    """Topic 64's part with 50,000 games"""
    return OLDER / "parts" / f"thick-{bet.replace('-', '_')}-net-{str(PULL[arm]).replace('.', 'p')}"
